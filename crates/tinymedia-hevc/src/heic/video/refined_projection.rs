use super::*;

use crate::heic::forecast_motion::{self, LumaRaster, RefinementGradient};
use crate::heic::motion::Vector;

pub(super) fn reconstructed_luma(reference: &Reference, stride: usize, size: [usize; 2]) -> LumaRaster<'_> {
    LumaRaster { samples: reference.luma(), stride, size }
}

#[derive(Clone, Copy)]
pub(super) struct RefinedProjection {
    pub(super) scale: usize,
    pub(super) fractional: bool,
    pub(super) actual_references: bool,
    pub(super) floor: i32,
    pub(super) bands: Option<TemporalQp>,
    pub(super) bands_only: bool,
}

pub(super) fn refined_projection() -> Option<RefinedProjection> {
    crate::scoped_once!(Option<RefinedProjection>, || {
        let input = crate::preset::tuning_var("R147_REFINE").ok()?;
        let mut values = input.split(',');
        let mode = values.next()?.parse::<u8>().ok()?;
        let scale = values.next()?.parse::<usize>().ok()?;
        let floor = values.next()?.parse::<i32>().ok()?.clamp(40,250);
        let actual_references = values.next() != Some("source");
        (matches!(mode,1 | 2) && matches!(scale,1 | 2 | 4)).then_some(RefinedProjection {
            scale, fractional: mode==2, actual_references, floor,
            bands: crate::preset::tuning_var("R147_QP").ok().and_then(|value| temporal_qp_setting(&value)),
            bands_only: crate::preset::tuning_var("R147_ONLY_BANDS").as_deref() == Ok("1"),
        })
    })
}

pub(super) struct RefinedProjectionPlan<'a> {
    pub(super) options: RefinedProjection,
    pub(super) projection: ReferenceProjection,
    pub(super) rasters: Vec<LumaRaster<'a>>,
    pub(super) proxies: Vec<ProxyPicture>,
    pub(super) order: Vec<LookaheadPicture>,
}

pub(super) struct RefinedTargets {
    pub(super) map: Option<Vec<i8>>,
    pub(super) offsets: Option<Vec<i8>>,
}

impl<'a> RefinedProjectionPlan<'a> {
    pub(super) fn new(
        options: RefinedProjection, projection: ReferenceProjection, current: &[&'a [u8]],
        following: &[&'a [u8]], past: LumaRaster<'a>, second: bool, older: bool,
        plan: Option<&BHierarchyPlan>,
    ) -> Self {
        let last = current.len();
        let following = if projection.extend { following } else { &[] };
        let rasters = std::iter::once(past)
            .chain(current.iter().chain(following).map(|bytes| LumaRaster {
                samples: &bytes[..past.size[0]*past.size[1]], stride: past.size[0], size: past.size,
            })).collect::<Vec<_>>();
        let proxies = rasters.iter().map(|p| ProxyPicture::new(p.samples,p.stride,p.size)).collect();
        let mut order = Vec::with_capacity(rasters.len());
        lookahead_pictures(0,last,&mut vec![0,last],second,&mut order,plan);
        if !following.is_empty() {
            let end = rasters.len() - 1;
            order.push(LookaheadPicture { index:end, lists:[[Some(last),older.then_some(0)],[None;2]] });
            let mut held = vec![last,end];
            if older && second { held.push(0); }
            lookahead_pictures(last,end,&mut held,second,&mut order,None);
        }
        Self { options, projection, rasters, proxies, order }
    }

    pub(super) fn map(
        &self, target: usize, role: u8, known: &[(usize,LumaRaster<'_>)],
    ) -> Option<RefinedTargets> {
        let band_roles = self.options.bands.map_or(0,|bands| bands.roles);
        let correction_roles = if self.options.bands_only {0} else {self.projection.roles};
        if (band_roles | correction_roles) & role == 0 { return None; }
        let dependents = self.order.iter().filter(|picture| picture.lists.iter().flatten().any(|p| *p==Some(target)));
        let known = if self.options.actual_references { known } else { &[] };
        let local_proxies = known.iter().filter(|&&(id,_)| id != target && id < self.rasters.len()).map(|&(id,raster)| {
            (id, raster, ProxyPicture::new(raster.samples,raster.stride,raster.size))
        }).collect::<Vec<_>>();
        let resolved = self.rasters.iter().enumerate().map(|(id,&raster)| {
            local_proxies.iter().find(|(other,_,_)| *other==id).map_or(
                (raster,&self.proxies[id]), |(_,decoded,proxy)| (*decoded,proxy))
        }).collect::<Vec<_>>();
        let size = self.rasters[target].size;
        let [width,height] = size;
        const SIDE: usize = forecast_motion::SIDE;
        if width < SIDE || height < SIDE { return None; }
        let mut gradient = None;
        let limit = self.projection.maximum_error.pow(2) * 16;
        let mut tested = 0;
        let mut used = 0;
        for picture in dependents {
            let source = self.rasters[picture.index];
            let proxy = &self.proxies[picture.index];
            for y in (0..=height - SIDE).step_by(SIDE) {
                for x in (0..=width - SIDE).step_by(SIDE) {
                    let pos = [(x/PROXY_SCALE) as i32,(y/PROXY_SCALE) as i32];
                    let coarse_source = proxy.block(pos[0],pos[1]);
                    let rank = |list: [Option<usize>; 2]| {
                        list.into_iter().flatten().enumerate().map(|(i,id)| {
                            let mut motion = proxy_match(resolved[id].1, &coarse_source, pos,
                                picture.index.abs_diff(id), id);
                            motion.score += 6*i as u32;
                            motion
                        }).min_by_key(|m| m.score)
                    };
                    let seeds = picture.lists.map(rank);
                    if seeds.iter().flatten().all(|seed| seed.frame != target) { continue; }
                    let grid = source.grid([x,y]);
                    let candidates = seeds.map(|seed| {
                        let seed = seed?;
                        let vector = Vector {
                            x: (seed.vector[0] * 16) as i16, y: (seed.vector[1] * 16) as i16,
                        };
                        let found = forecast_motion::refine(resolved[seed.frame].0,
                            [x,y], &grid, vector, self.options.fractional)?;
                        Some((seed.frame,found))
                    });
                    tested += 1;
                    let (choices,error) = forecast_motion::select(&grid,candidates);
                    if error > limit || choices.iter().flatten().all(|(frame,_)| *frame != target) {
                        continue;
                    }
                    let count = choices.iter().flatten().count();
                    let pixels = (!self.options.bands_only && self.projection.usage.is_none()).then(|| {
                        let mut pixels = source.block([x,y]);
                        let prediction = |(frame,motion): (usize,forecast_motion::Match)| {
                            let reference = resolved[frame].0;
                            motion.filter.predict_internal::<SIDE>(reference.samples,reference.stride)
                        };
                        let primary = prediction(choices[0].unwrap());
                        let other = choices[1].map(prediction);
                        for (dy,row) in pixels.iter_mut().enumerate() {
                            for (dx,value) in row.iter_mut().enumerate() {
                                let a = primary[dy][dx];
                                let predicted = other.as_ref().map_or((a+32)>>6,|b| (a+b[dy][dx]+64)>>7);
                                *value = (*value-predicted.clamp(0,255)).clamp(-8,8);
                            }
                        }
                        pixels
                    });
                    let scale = if self.options.bands_only {CTU} else {self.options.scale};
                    let gradient = gradient.get_or_insert_with(|| RefinementGradient::new(size,scale));
                    for (_,trial) in choices.into_iter().flatten().filter(|(frame,_)| *frame==target) {
                        gradient.add(trial.filter,pixels.as_ref(),if count==1 {2} else {1});
                    }
                    used += 1;
                }
            }
        }
        if self.projection.trace {
            eprintln!("R147_PROJECTION\t{target}\t{tested}\t{used}\t{}",self.options.scale);
        }
        let gradient = gradient?;
        let offsets = self.options.bands.filter(|b| b.roles & role != 0).map(|bands| {
            let measures = gradient.tile_support(CTU).into_iter().map(|n| [n;5]).collect::<Vec<_>>();
            temporal_qp_bands(&measures,bands)
        });
        let map = (correction_roles & role != 0).then(|| gradient.targets(self.projection.strength,
            self.projection.prior,self.options.floor,self.projection.usage))
            .filter(|values| values.iter().any(|&v| v!=0));
        (map.is_some() || offsets.is_some()).then_some(RefinedTargets { map, offsets })
    }
}
