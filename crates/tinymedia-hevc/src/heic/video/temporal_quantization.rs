use super::*;

pub(super) const PROXY_SCALE: usize = 4;
pub(super) const PROXY_SIDE: usize = 4;
pub(super) const LOOKAHEAD_CELL: usize = PROXY_SCALE * PROXY_SIDE;
pub(super) const CREDIT: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::heic) enum QpAdjustment {
    Quantizer,
    Guarded,
    BitPrice,
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct QpMap<'a> {
    pub offsets: &'a [i8],
    pub adjustment: QpAdjustment,
}

#[derive(Clone, Copy)]
pub(super) struct TemporalQp {
    pub(super) roles: u8,
    pub(super) lower_percent: usize,
    pub(super) upper_percent: usize,
    pub(super) coarser: i8,
    pub(super) finer: i8,
    pub(super) metric: usize,
    pub(super) adjustment: QpAdjustment,
}

pub(super) fn temporal_qp_setting(args: &str) -> Option<TemporalQp> {
    let mut values = args.split(',');
    let roles = values.next()?.parse::<u8>().ok()? & 6;
    let lower_percent = values.next()?.parse::<usize>().ok()?.min(90);
    let upper_percent = values
        .next()?
        .parse::<usize>()
        .ok()?
        .min(90 - lower_percent);
    let coarser = values.next()?.parse::<i8>().ok()?.clamp(0, 3);
    let finer = values.next()?.parse::<i8>().ok()?.clamp(0, 3);
    let metric = values
        .next()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2)
        .min(4);
    let adjustment = match values.next() {
        Some("guarded") => QpAdjustment::Guarded,
        Some("rate") => QpAdjustment::BitPrice,
        _ => QpAdjustment::Quantizer,
    };
    (roles != 0).then_some(TemporalQp {
        roles,
        lower_percent,
        upper_percent,
        coarser,
        finer,
        metric,
        adjustment,
    })
}

pub(super) fn temporal_qp(span: u8, short_anchor: bool) -> [Option<TemporalQp>; 2] {
    let mut policies = crate::scoped_once!([Option<TemporalQp>; 2], || {
        let primary = crate::preset::tuning_var("R138_TEMPORAL_QP")
            .ok()
            .and_then(|s| temporal_qp_setting(&s));
        let retained = crate::preset::tuning_var("R138_RETAINED_QP")
            .ok()
            .and_then(|s| temporal_qp_setting(&s));
        [
            primary.filter(|settings| settings.roles & 2 != 0),
            retained
                .or(primary)
                .filter(|settings| settings.roles & 4 != 0),
        ]
    });
    if let Some((_, override_policy)) = (&crate::scoped_once!(Option<(u8, TemporalQp)>, || {
        let value = crate::preset::tuning_var("R163_P_BANDS").ok()?;
        let (span, quantizer) = value.split_once(',')?;
        let policy = temporal_qp_setting(quantizer)?;
        (policy.roles & 2 != 0).then_some((span.parse::<u8>().ok()?, policy))
    })).filter(|(minimum, _)| span >= *minimum) {
        policies[0] = Some(override_policy);
    }
    if short_anchor {
        if let Some(policy) = crate::scoped_once!(Option<TemporalQp>, || {
            crate::preset::tuning_var("R165_SHORT_P_BANDS")
                .ok()
                .and_then(|value| temporal_qp_setting(&value))
                .filter(|policy| policy.roles & 2 != 0)
        }) {
            policies[0] = Some(policy);
        }
    }
    policies
}

pub(super) fn trace_temporal_qp() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R138_LOOKAHEAD_TRACE").as_deref() == Ok("1"))
}

pub(super) struct ProxyPicture {
    pub(super) samples: Vec<u8>,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl ProxyPicture {
    pub(super) fn new(source: &[u8], stride: usize, [width, height]: [usize; 2]) -> Self {
        let w = width.div_ceil(PROXY_SCALE);
        let h = height.div_ceil(PROXY_SCALE);
        let mut samples = Vec::with_capacity(w * h);
        if width % PROXY_SCALE == 0 && height % PROXY_SCALE == 0 {
            for y in (0..height).step_by(PROXY_SCALE) {
                let [a, b, c, d] =
                    [0, 1, 2, 3].map(|dy| &source[(y + dy) * stride..(y + dy) * stride + width]);
                #[cfg(all(target_arch = "aarch64", r146_proxy_neon))]
                let reduced = downsample_proxy_rows([a, b, c, d], &mut samples);
                #[cfg(not(all(target_arch = "aarch64", r146_proxy_neon)))]
                let reduced = 0;
                for x in (reduced..width).step_by(PROXY_SCALE) {
                    let end = x + PROXY_SCALE;
                    let sum = [a, b, c, d]
                        .into_iter()
                        .flat_map(|row| &row[x..end])
                        .map(|&value| u16::from(value))
                        .sum::<u16>();
                    samples.push(((sum + 8) >> 4) as u8);
                }
            }
            return Self {
                samples,
                width: w,
                height: h,
            };
        }

        for (iy, y) in (0..height).step_by(PROXY_SCALE).enumerate() {
            for (ix, x) in (0..width).step_by(PROXY_SCALE).enumerate() {
                debug_assert_eq!(iy * w + ix, samples.len());
                let hh = height.min(y + PROXY_SCALE) - y;
                let ww = width.min(x + PROXY_SCALE) - x;
                let mut sum = 0u32;
                for py in y..y + hh {
                    sum += source[py * stride + x..py * stride + x + ww]
                        .iter()
                        .map(|&sample| u32::from(sample))
                        .sum::<u32>();
                }
                let area = (hh * ww) as u32;
                samples.push(((sum + area / 2) / area) as u8);
            }
        }
        Self {
            samples,
            width: w,
            height: h,
        }
    }

    pub(super) fn block(&self, x: i32, y: i32) -> [u8; 16] {
        if x >= 0
            && y >= 0
            && x as usize + PROXY_SIDE <= self.width
            && y as usize + PROXY_SIDE <= self.height
        {
            let mut out = [0; 16];
            for (dy, row) in out.chunks_exact_mut(PROXY_SIDE).enumerate() {
                let at = (y as usize + dy) * self.width + x as usize;
                row.copy_from_slice(&self.samples[at..at + PROXY_SIDE]);
            }
            return out;
        }
        std::array::from_fn(|i| {
            let px = (x + (i % PROXY_SIDE) as i32).clamp(0, self.width as i32 - 1) as usize;
            let py = (y + (i / PROXY_SIDE) as i32).clamp(0, self.height as i32 - 1) as usize;
            self.samples[py * self.width + px]
        })
    }
}

#[cfg(all(target_arch = "aarch64", r146_proxy_neon))]
pub(super) fn downsample_proxy_rows(rows: [&[u8]; 4], output: &mut Vec<u8>) -> usize {
    use std::arch::aarch64::*;
    let limit = (rows[0].len() / 16) * 16;
    for x in (0..limit).step_by(16) {
        // Each lane spans two pixels after the first reduction. The
        // four-row sum and second reduction form four 4×4 tiles.
        let packed = unsafe {
            let [a,b,c,d] = rows.map(|row| vpaddlq_u8(vld1q_u8(row.as_ptr().add(x))));
            let summed = vaddq_u16(vaddq_u16(a,b),vaddq_u16(c,d));
            let rounded = vrshrn_n_u32::<4>(vpaddlq_u16(summed));
            let bytes = vmovn_u16(vcombine_u16(rounded,rounded));
            vget_lane_u32::<0>(vreinterpret_u32_u8(bytes)).to_le_bytes()
        };
        output.extend_from_slice(&packed);
    }
    limit
}

pub(super) fn proxy_sad(source: &[u8; 16], reference: [u8; 16]) -> u32 {
    #[cfg(all(target_arch = "aarch64", r146_proxy_neon))]
    {
        use std::arch::aarch64::*;
        unsafe {
            let [a,b] = [source, &reference].map(|samples| vld1q_u8(samples.as_ptr()));
            u32::from(vaddlvq_u8(vabdq_u8(a,b)))
        }
    }
    #[cfg(not(all(target_arch = "aarch64", r146_proxy_neon)))]
    source
        .iter()
        .zip(reference)
        .map(|(&a, b)| u32::from(a.abs_diff(b)))
        .sum()
}

#[cfg(all(test, target_arch = "aarch64", r146_proxy_neon))]
#[test]
fn forecast_simd_tiles_and_sad_match_the_scalar_pixels() {
    let [width, height] = [36, 12];
    let raster = (0..width * height).map(|i| ((i*97+(i/width)*31)%256) as u8).collect::<Vec<_>>();
    let forecast = ProxyPicture::new(&raster, width, [width, height]);
    let scalar = (0..height).step_by(4).flat_map(|y| {
        let plane = &raster;
        (0..width).step_by(4).map(move |x| {
            let samples = (y..y+4).flat_map(|row| &plane[row*width+x..row*width+x+4]);
            ((samples.map(|&v| u32::from(v)).sum::<u32>()+8)/16) as u8
        })
    }).collect::<Vec<_>>();
    assert_eq!(forecast.samples, scalar);
    for delta in 0..16 {
        let a = std::array::from_fn(|i| raster[i + delta]);
        let b = std::array::from_fn(|i| raster[i + delta * 17]);
        let expected = a.into_iter().zip(b).map(|(p,q)| u32::from(p.abs_diff(q))).sum::<u32>();
        assert_eq!(proxy_sad(&a,b), expected);
    }
}

#[derive(Clone, Copy)]
pub(super) struct ProxyMatch {
    pub(super) frame: usize,
    pub(super) vector: [i32; 2],
    pub(super) error: u32,
    pub(super) score: u32,
}

pub(super) fn proxy_match(
    image: &ProxyPicture,
    source: &[u8; 16],
    [x, y]: [i32; 2],
    dt: usize,
    frame: usize,
) -> ProxyMatch {
    let radius = dt.div_ceil(2).clamp(2, 7) as i32;
    let candidate = |[dx, dy]: [i32; 2]| {
        let error = proxy_sad(source, image.block(x + dx, y + dy));
        let score = error + (dx.abs() + dy.abs()) as u32;
        ProxyMatch {
            frame,
            vector: [dx, dy],
            error,
            score,
        }
    };
    let mut best = candidate([0, 0]);
    pub(super) const DIRECTIONS: [[i32; 2]; 8] = [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
        [-1, -1],
        [1, -1],
        [-1, 1],
        [1, 1],
    ];
    let mut visited = [0u16; 15];
    visited[7] = 1 << 7;
    for step in [radius / 2, 1] {
        let [ox, oy] = best.vector;
        for [dx, dy] in DIRECTIONS {
            let [dx, dy] = [ox + step * dx, oy + step * dy];
            if dx.abs().max(dy.abs()) > radius {
                continue;
            }
            let bit = 1 << (dx + 7);
            let row = &mut visited[(dy + 7) as usize];
            // A repeated candidate cannot beat the current strict minimum.
            if *row & bit != 0 {
                continue;
            }
            *row |= bit;
            let trial = candidate([dx, dy]);
            if trial.score < best.score {
                best = trial;
            }
        }
    }
    best
}

pub(super) fn best_proxy_prediction(
    images: &[ProxyPicture],
    source: &[u8; 16],
    pos: [i32; 2],
    center: usize,
    lists: [[Option<usize>; 2]; 2],
) -> ([Option<ProxyMatch>; 2], u32) {
    let best_reference = |list: [Option<usize>; 2]| {
        list.into_iter()
            .flatten()
            .map(|frame| {
                let mut trial =
                    proxy_match(&images[frame], source, pos, center.abs_diff(frame), frame);
                if Some(frame) != list[0] {
                    trial.score += 6;
                }
                trial
            })
            .min_by_key(|entry| entry.score)
            .unwrap()
    };
    let first = best_reference(lists[0]);
    if lists[1][0].is_none() {
        return ([Some(first), None], first.error);
    }
    let second = best_reference(lists[1]);
    let matches = [first, second];
    let single = if first.score <= second.score {
        first
    } else {
        second
    };
    let [a, b] = matches
        .map(|entry| images[entry.frame].block(pos[0] + entry.vector[0], pos[1] + entry.vector[1]));
    let blend = std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8);
    let error = proxy_sad(source, blend);
    if error + 2 + matches.iter().map(|m| m.score - m.error).sum::<u32>() <= single.score {
        ([Some(first), Some(second)], error)
    } else {
        ([Some(single), None], single.error)
    }
}

pub(super) struct LookaheadPicture {
    pub(super) index: usize,
    pub(super) lists: [[Option<usize>; 2]; 2],
}

pub(super) fn hierarchy_midpoint(distance: usize) -> usize {
    let mode = (&crate::scoped_once!(Option<usize>, || {
        let value = crate::preset::tuning_var("R149_B_MIDPOINT").ok()?;
        if value == "ceil" { Some(0) } else {
            value.parse::<usize>().ok().filter(|&n| (3..=31).contains(&n) && n % 2 == 1)
        }
    }));
    if mode.is_some_and(|n| n == 0 || n == distance) {
        distance.div_ceil(2)
    } else {
        distance / 2
    }
}

pub(super) fn lookahead_pictures(
    from: usize,
    to: usize,
    ancestors: &mut Vec<usize>,
    include_second: bool,
    out: &mut Vec<LookaheadPicture>,
    plan: Option<&BHierarchyPlan>,
) {
    if to - from < 2 {
        return;
    }
    let index = from + selected_b_midpoint(from, to, plan);
    let entry = |index, from, to, ancestors: &[usize]| {
        let secondary = |left| {
        include_second
            .then(|| {
                if left {
                    ancestors.iter().copied().filter(|&i| i < from).max()
                } else {
                    ancestors.iter().copied().filter(|&i| i > to).min()
                }
            })
            .flatten()
        };
        LookaheadPicture { index, lists: [[Some(from), secondary(true)], [Some(to), secondary(false)]] }
    };
    out.push(entry(index, from, to, ancestors));
    ancestors.push(index);
    let flat = plan.filter(|plan| from == 0 && to + 1 == plan.pictures)
        .map_or([false; 2], |p| p.flat_branches);
    for ((left, right), flatten) in [(from, index), (index, to)].into_iter().zip(flat) {
        if flatten {
            out.extend((left+1..right).map(|position| entry(position, left, right, ancestors)));
        } else {
            lookahead_pictures(left, right, ancestors, include_second, out, plan);
        }
    }
    ancestors.pop();
}

#[derive(Clone, Copy, Default)]
pub(super) struct LookaheadCredit {
    pub(super) direct: u32,
    pub(super) all: u32,
    pub(super) useful: u32,
    pub(super) precision: u32,
    pub(super) spatial: u32,
}

pub(super) fn pass_credit(
    parent: &mut [LookaheadCredit],
    [columns, rows]: [usize; 2],
    [x, y]: [i32; 2],
    candidate: ProxyMatch,
    [direct, all, useful, precision]: [u32; 4],
) {
    let [px, py] = [x + candidate.vector[0], y + candidate.vector[1]];
    let quantum = PROXY_SIDE as i32;
    let [column, row] = [px.div_euclid(quantum), py.div_euclid(quantum)];
    let [fx, fy] = [px.rem_euclid(quantum), py.rem_euclid(quantum)];
    let weights = [
        (quantum - fx) * (quantum - fy),
        fx * (quantum - fy),
        (quantum - fx) * fy,
        fx * fy,
    ];
    for (i, w) in weights.into_iter().enumerate() {
        if w == 0 {
            continue;
        }
        let tx = (column + (i & 1) as i32).clamp(0, columns as i32 - 1) as usize;
        let ty = (row + (i >> 1) as i32).clamp(0, rows as i32 - 1) as usize;
        let cell = &mut parent[ty * columns + tx];
        let share = |v: u32| (v * w as u32) / (PROXY_SIDE * PROXY_SIDE) as u32;
        cell.direct += share(direct);
        cell.all += share(all);
        cell.useful += share(useful);
        cell.precision += share(precision);
    }
}

pub(in crate::heic) fn coarse_luma_cache() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R138_COARSE_CACHE").as_deref() == Ok("1"))
}

pub(super) struct TemporalForecast {
    pub(super) offsets: Vec<Option<Vec<i8>>>,
    pub(super) regional_offsets: Vec<Option<Vec<i8>>>,
    pub(super) source_planes: Option<Vec<ProxyPicture>>,
    pub(super) reference_targets: Option<Vec<Option<Vec<i8>>>>,
    pub(super) dependent_tiles: Option<Vec<Option<crate::heic::dependent_rate::DependentTiles>>>,
}

use crate::heic::dependent_rate::{DependencyPatch, DependentPolicy, DependentTiles};

pub(super) struct DependencyBuilder<'a> {
    pub(super) size: [usize; 2],
    pub(super) frames: &'a [&'a [u8]],
    pub(super) following: &'a [&'a [u8]],
    pub(super) past: (&'a [u8], usize),
    pub(super) tiles: Vec<Option<DependentTiles>>,
    pub(super) policy: DependentPolicy,
}

impl<'a> DependencyBuilder<'a> {
    pub(super) fn new(size: [usize; 2], frames: &'a [&'a [u8]], following: &'a [&'a [u8]],
           past: (&'a [u8], usize), qp: u8, policy: DependentPolicy) -> Self {
        let mut tiles = Vec::with_capacity(frames.len() + 1);
        tiles.push(None);
        for index in 1..=frames.len() {
            let closing = index == frames.len();
            tiles.push((closing == policy.closing_only).then(|| DependentTiles::new(size, policy, qp)));
        }
        Self { size, frames, following, past, tiles, policy }
    }

    pub(super) fn patch(&self, picture: usize, [x,y]: [i32; 2]) -> Option<DependencyPatch> {
        let [x,y] = [usize::try_from(x).ok()?, usize::try_from(y).ok()?];
        if x + 4 > self.size[0] || y + 4 > self.size[1] {
            return None;
        }
        let (pixels, stride) = match picture {
            0 => self.past,
            i if i <= self.frames.len() => (self.frames[i - 1], self.size[0]),
            i => (*self.following.get(i - 1 - self.frames.len())?, self.size[0]),
        };
        Some(std::array::from_fn(|row| {
            let start = (y + row) * stride + x;
            pixels[start..start + 4].try_into().unwrap()
        }))
    }

    pub(super) fn record(&mut self, picture: usize, pos: [i32; 2], choices: [Option<ProxyMatch>; 2], error: u32) {
        if error > self.policy.maximum_proxy_error * 16 {
            return;
        }
        // Pick disjoint 4x4 patches at full resolution, distributed across
        // the 16x16 support of one coarse motion decision.
        const OFFSETS: [[i32; 2]; 16] = [
            [4,4], [12,12], [4,12], [12,4], [0,0], [8,8], [0,8], [8,0],
            [0,4], [8,12], [0,12], [8,4], [4,0], [12,8], [4,8], [12,0],
        ];
        for (list, entry) in choices.into_iter().enumerate() {
            let Some(reference) = entry else { continue; };
            if !self.tiles.get(reference.frame).is_some_and(Option::is_some) {
                continue;
            }
            let second = choices[1-list];
            for offset in &OFFSETS[..self.policy.checks] {
                let point = |vector: [i32;2]| {
                    std::array::from_fn(|a| (pos[a] + vector[a]) * PROXY_SCALE as i32 + offset[a])
                };
                let location = point(reference.vector);
                let [x,y] = location;
                if x < 0 || y < 0 || x + 4 > self.size[0] as i32 || y + 4 > self.size[1] as i32 {
                    continue;
                }
                let Some(source) = self.patch(picture, point([0; 2])) else { continue; };
                let other = if let Some(second) = second {
                    let Some(pixels) = self.patch(second.frame, point(second.vector)) else { continue; };
                    Some(pixels)
                } else { None };
                self.tiles[reference.frame].as_mut().unwrap().add([x as usize,y as usize], source, other);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReferenceProjection {
    pub(super) roles: u8,
    pub(super) strength: i32,
    pub(super) prior: i32,
    pub(super) maximum_error: u32,
    pub(super) maximum_edge: u8,
    pub(super) usage: Option<i32>,
    pub(super) extend: bool,
    pub(super) trace: bool,
}

pub(super) fn reference_projection() -> Option<ReferenceProjection> {
    crate::scoped_once!(Option<ReferenceProjection>, || {
        let value = crate::preset::tuning_var("R146_FORECAST_TARGET").ok()?;
        let mut fields = value.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 6;
        let strength = fields.next()?.parse::<i32>().ok()?.clamp(1, 250);
        let prior = fields.next()?.parse::<i32>().ok()?.clamp(1, 15);
        let maximum_error = fields.next()?.parse::<u32>().ok()?.clamp(1, 16);
        let maximum_edge = fields.next()?.parse::<u8>().ok()?.clamp(1, 64);
        let usage = crate::preset::tuning_var("R146_RECON_WEIGHTS").ok()
            .and_then(|s| s.parse::<i32>().ok()).filter(|&v| v > 0).map(|v| v.min(64));
        (roles != 0).then_some(ReferenceProjection {
            roles, strength, prior, maximum_error, maximum_edge, usage,
            extend: crate::preset::tuning_var("R146_PROJECT_FOLLOWING").as_deref() != Ok("0"),
            trace: crate::preset::tuning_var("R146_FORECAST_TRACE").as_deref() == Ok("1"),
        })
    })
}

pub(super) struct ReferenceErrors {
    pub(super) policy: ReferenceProjection,
    pub(super) gradient: Vec<Option<Vec<[i32; 2]>>>,
}

impl ReferenceErrors {
    pub(super) fn sample(&mut self, images: &[ProxyPicture], source: &[u8; 16], pos: [i32; 2],
              choices: [Option<ProxyMatch>; 2], error: u32) {
        if error > self.policy.maximum_error * 16
            || choices.iter().flatten().all(|list| self.gradient.get(list.frame).is_none_or(Option::is_none))
        {
            return;
        }
        let difference: [i32; 16] = if self.policy.usage.is_some() {
            [0; 16]
        } else {
            let reference = |entry: ProxyMatch| {
                images[entry.frame].block(pos[0] + entry.vector[0], pos[1] + entry.vector[1])
            };
            let first = reference(choices[0].unwrap());
            let second = choices[1].map(reference);
            std::array::from_fn(|i| {
                let a = i32::from(first[i]);
                let pred = second.map_or(a, |other| (a + i32::from(other[i]) + 1) / 2);
                (i32::from(source[i]) - pred).clamp(-6, 6)
            })
        };
        let strength = if choices[1].is_some() { 1 } else { 2 };
        let [x, y] = pos;
        for choice in choices.into_iter().flatten() {
            let Some(Some(gradient)) = self.gradient.get_mut(choice.frame) else { continue; };
            let image = &images[choice.frame];
            let [px, py] = [x + choice.vector[0], y + choice.vector[1]];
            for (i, loss) in difference.into_iter().enumerate() {
                let target_x = px + (i % PROXY_SIDE) as i32;
                let target_y = py + (i / PROXY_SIDE) as i32;
                if target_x < 0 || target_y < 0 || target_x as usize >= image.width || target_y as usize >= image.height {
                    continue;
                }
                let [sum, count] = &mut gradient[target_y as usize * image.width + target_x as usize];
                *sum += strength * loss;
                *count += strength * strength;
            }
        }
    }

    pub(super) fn targets(self, images: &[ProxyPicture]) -> Vec<Option<Vec<i8>>> {
        self.gradient.into_iter().zip(images).map(|(field, image)| {
            let field = field?;
            let target = field.into_iter().enumerate().map(|(i, [sum, weight])| {
                if let Some(threshold) = self.policy.usage {
                    // Each full single-reference match contributes four.
                    // Preserve more precision where several reliable
                    // predictions depend on the same sample.
                    return (weight / threshold).clamp(0, 4) as i8;
                }
                // An integer decision with a prior on retaining the source.
                let denominator = 100 * (4 * self.policy.prior + weight);
                if (4 * sum.abs() * self.policy.strength) < denominator {
                    return 0;
                }
                let value = image.samples[i];
                let [x,y] = [i % image.width, i / image.width];
                let beside = [(x.saturating_sub(1),y), ((x+1).min(image.width-1),y),
                    (x,y.saturating_sub(1)), (x,(y+1).min(image.height-1))];
                if beside.into_iter().any(|(x, y)| image.samples[y * image.width + x].abs_diff(value) > self.policy.maximum_edge) {
                    return 0;
                }
                sum.signum() as i8
            }).collect::<Vec<_>>();
            target.iter().any(|&v| v != 0).then_some(target)
        }).collect()
    }
}

pub(super) fn corrected_reference_luma(y: &[u8], size: [usize; 2], target: &[i8], scale: usize) -> Vec<u8> {
    let [width, height] = size;
    let stride = width.div_ceil(scale);
    debug_assert_eq!(y.len(), width * height);
    debug_assert_eq!(target.len(), stride * height.div_ceil(scale));
    let mut output = y.to_vec();
    for (row, values) in output.chunks_exact_mut(width).enumerate() {
        let base = row / scale * stride;
        for (column, pixels) in values.chunks_mut(scale).enumerate() {
            let bias = target[base + column];
            if bias != 0 {
                pixels.iter_mut().for_each(|value| *value = value.saturating_add_signed(bias));
            }
        }
    }
    output
}

pub(super) fn trace_projection_targets(plan: &TemporalForecast, [width,height]: [usize; 2], start: u8) {
    use std::io::Write;
    let Some(path) = crate::preset::tuning_var_os("R146_TARGET_DUMP") else { return; };
    let Some(maps) = &plan.reference_targets else { return; };
    let mut output = std::io::BufWriter::new(std::fs::OpenOptions::new()
        .create(true).append(true).open(path).expect("open projected luma trace"));
    for (index, map) in maps.iter().enumerate() {
        let Some(values) = map else { continue; };
        let poc = usize::from(start) + index;
        for n in [width, height, poc] {
            output.write_all(&(n as u32).to_le_bytes()).expect("write target header");
        }
        let data = values.iter().map(|&value| value as u8).collect::<Vec<_>>();
        output.write_all(&data).expect("write luma target map");
    }
}

pub(super) fn forecast_workers() -> usize {
    // Cap to 3 (caller + the 2 cached `b_fork_pool` threads already used by `encode_b_range`)
    // so GOP lookahead parallelizes 3-way without inflating thread-local allocator arenas.
    crate::scoped_once!(usize, || {
        crate::preset::tuning_var("R147_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    })
}

pub(super) fn fill_forecast_slices<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    chunk_unit: usize,
    workers: usize,
    fill: &F,
) {
    debug_assert!(chunk_unit > 0 && out.len().is_multiple_of(chunk_unit));
    let units = out.len() / chunk_unit;
    if units == 0 {
        return;
    }
    pub(super) fn recur<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        base_unit: usize,
        chunk_unit: usize,
        slots: usize,
        out: &mut [T],
        fill: &F,
    ) {
        let units = out.len() / chunk_unit;
        if slots <= 1 || units <= 1 {
            fill(base_unit, out);
            return;
        }
        let left_slots = slots / 2;
        let right_slots = slots - left_slots;
        let mid_units = (units * left_slots / slots).clamp(1, units - 1);
        let (left, right) = out.split_at_mut(mid_units * chunk_unit);
        b_fork_pool::join(
            || recur(base_unit, chunk_unit, left_slots, left, fill),
            || recur(base_unit + mid_units, chunk_unit, right_slots, right, fill),
        );
    }
    recur(0, chunk_unit, workers.min(units), out, fill);
}

#[derive(Clone, Copy)]
pub(super) struct LookaheadCell {
    pub(super) source: [u8; 16],
    pub(super) choices: [Option<ProxyMatch>; 2],
    pub(super) error: u32,
    pub(super) spatial: u32,
}

pub(super) fn propagate_lookahead(
    images: &[ProxyPicture],
    order: &[LookaheadPicture],
    [columns, rows]: [usize; 2],
    predict_precision: bool,
    mut corrections: Option<&mut ReferenceErrors>,
    mut dependencies: Option<&mut DependencyBuilder<'_>>,
    mut budget: Option<&mut ReferenceBudget<'_>>,
) -> Vec<Vec<LookaheadCredit>> {
    let mut credit = vec![vec![LookaheadCredit::default(); columns * rows]; images.len()];
    let workers = forecast_workers();
    let parallel_rows = workers > 1 && rows >= 2 && columns > 0;
    let mut cells = if parallel_rows && !order.is_empty() {
        vec![
            LookaheadCell {
                source: [0; 16],
                choices: [None; 2],
                error: 0,
                spatial: 0,
            };
            columns * rows
        ]
    } else {
        Vec::new()
    };

    let mut apply_cell = |index: usize, row: usize, column: usize, cell: &LookaheadCell| {
        let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
        let choices = cell.choices;
        let error = cell.error;
        let spatial = cell.spatial;
        if let Some(builder) = &mut dependencies {
            builder.record(index, pos, choices, error);
        }
        if let Some(corrections) = &mut corrections {
            corrections.sample(images, &cell.source, pos, choices, error);
        }
        let slot = &mut credit[index][row * columns + column];
        slot.spatial = spatial;
        let inherited = *slot;
        if let Some(budget) = &mut budget {
            budget.observe(index, pos, choices, inherited);
        }
        let lists = 1 + u32::from(choices[1].is_some());
        let reliability = spatial.saturating_sub(error);
        let useful = (u64::from(CREDIT + inherited.useful) * u64::from(reliability)
            / u64::from(spatial)) as u32;
        let precision = if predict_precision {
            // In a closely matched region the additional error from
            // (re)quantizing an anchor forms a larger share of the
            // following residual. Discount existing prediction error.
            let reliability = u64::from(reliability) * (PROXY_SIDE * PROXY_SIDE) as u64;
            let denominator =
                u64::from(spatial) * ((PROXY_SIDE * PROXY_SIDE) as u64 + u64::from(error));
            (u64::from(CREDIT + inherited.precision) * reliability / denominator) as u32
        } else {
            0
        };
        for choice in choices.into_iter().flatten() {
            pass_credit(
                &mut credit[choice.frame],
                [columns, rows],
                pos,
                choice,
                [
                    CREDIT / lists,
                    (CREDIT + inherited.all) / lists,
                    useful / lists,
                    precision / lists,
                ],
            );
        }
    };

    for &LookaheadPicture { index, lists } in order.iter().rev() {
        if parallel_rows {
            fill_forecast_slices(&mut cells, columns, workers, &|base_row, strip| {
                for (r_off, row_cells) in strip.chunks_exact_mut(columns).enumerate() {
                    let row = base_row + r_off;
                    for (column, out) in row_cells.iter_mut().enumerate() {
                        let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
                        let source = images[index].block(pos[0], pos[1]);
                        let (choices, error) =
                            best_proxy_prediction(images, &source, pos, index, lists);
                        let mean =
                            ((source.iter().map(|&p| u32::from(p)).sum::<u32>() + 8) / 16) as u8;
                        let spatial = proxy_sad(&source, [mean; 16]) + 16;
                        *out = LookaheadCell { source, choices, error, spatial };
                    }
                }
            });
            for row in 0..rows {
                for column in 0..columns {
                    apply_cell(index, row, column, &cells[row * columns + column]);
                }
            }
        } else {
            for row in 0..rows {
                for column in 0..columns {
                    let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
                    let source = images[index].block(pos[0], pos[1]);
                    let (choices, error) =
                        best_proxy_prediction(images, &source, pos, index, lists);
                    let mean =
                        ((source.iter().map(|&p| u32::from(p)).sum::<u32>() + 8) / 16) as u8;
                    let spatial = proxy_sad(&source, [mean; 16]) + 16;
                    let cell = LookaheadCell { source, choices, error, spatial };
                    apply_cell(index, row, column, &cell);
                }
            }
        }
    }
    credit
}

pub(super) fn forward_weight() -> u32 {
    crate::scoped_once!(u32, || crate::preset::tuning_var("R139_FORWARD_WEIGHT").ok()
        .and_then(|value| value.parse::<u32>().ok()).unwrap_or(100).min(200))
}

pub(super) fn temporal_forecast(
    frames: &[&[u8]],
    following: &[&[u8]],
    previous: ForecastRaster<'_>,
    size: [usize; 2],
    previous_poc: u8,
    b_mode: u8,
    retain_older: bool,
    policy: [Option<TemporalQp>; 2],
    trace: bool,
    projection: Option<ReferenceProjection>,
    dependent_rate: Option<(DependentPolicy,u8)>,
    plan: Option<&BHierarchyPlan>,
    images: Option<Vec<ProxyPicture>>,
    regional_qp: Option<RegionalBudgetPlan<'_>>,
) -> TemporalForecast {
    let [past, _, _] = previous.planes;
    let past_stride = previous.stride;
    let started = (trace && regional_qp.is_some()).then(std::time::Instant::now);
    let last = frames.len();
    let columns = size[0].div_ceil(LOOKAHEAD_CELL);
    let rows = size[1].div_ceil(LOOKAHEAD_CELL);
    let workers = forecast_workers();
    let mut motion_order = Vec::with_capacity(last.saturating_sub(1));
    lookahead_pictures(0, last, &mut vec![0, last], b_mode != 0, &mut motion_order, plan);
    let mut images = if let Some(mut images) = images {
        if previous.from_bank {
            images[0] = ProxyPicture::new(past, past_stride, size);
        }
        images
    } else if workers > 1 && !frames.is_empty() {
        let total = 1 + frames.len();
        let mut slots: Vec<Option<ProxyPicture>> = (0..total).map(|_| None).collect();
        fill_forecast_slices(&mut slots, 1, workers, &|base, chunk| {
            for (off, slot) in chunk.iter_mut().enumerate() {
                let idx = base + off;
                *slot = Some(if idx == 0 {
                    ProxyPicture::new(past, past_stride, size)
                } else {
                    ProxyPicture::new(frames[idx - 1], size[0], size)
                });
            }
        });
        slots.into_iter().map(|slot| slot.unwrap()).collect()
    } else {
        std::iter::once(ProxyPicture::new(past, past_stride, size))
            .chain(frames.iter().map(|bytes| ProxyPicture::new(bytes, size[0], size)))
            .collect()
    };
    let predict_precision = policy.iter().flatten().any(|policy| policy.metric == 4)
        || regional_qp.is_some_and(|plan| plan.model == ReferenceBudgetModel::Propagated);
    let mut corrections = projection.map(|policy| {
        let mut used = vec![false; last + 1];
        for entry in &motion_order {
            for parent in entry.lists.iter().flatten().flatten().copied() {
                used[parent] = true;
            }
        }
        let gradient = (0..=last).map(|index| {
            let role = if index == last { 2 } else { 4 };
            (index != 0 && used[index] && role & policy.roles != 0)
                .then(|| vec![[0; 2]; images[index].samples.len()])
        }).collect();
        ReferenceErrors { policy, gradient }
    });
    let mut dependencies = dependent_rate.map(|(policy,qp)| {
        DependencyBuilder::new(size, frames, following, (past,past_stride), qp, policy)
    });
    let mut budget = regional_qp.map(|plan| {
        ReferenceBudget::new(size, frames, previous, plan)
    });
    let mut credit = propagate_lookahead(&images, &motion_order, [columns, rows], predict_precision,
        corrections.as_mut(), dependencies.as_mut(), budget.as_mut());
    let weight = forward_weight();
    let extend_projection = projection.is_some_and(|policy| policy.extend && policy.roles & 2 != 0);
    let extend_dependencies = dependent_rate.is_some_and(|(policy, _)| policy.closing_only);
    if !following.is_empty() && ((weight != 0 && (policy[0].is_some() || trace || extend_projection))
        || extend_dependencies || budget.is_some())
    {
        if workers > 1 && following.len() >= 2 {
            let mut slots: Vec<Option<ProxyPicture>> = (0..following.len()).map(|_| None).collect();
            fill_forecast_slices(&mut slots, 1, workers, &|base, chunk| {
                for (off, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(ProxyPicture::new(following[base + off], size[0], size));
                }
            });
            images.extend(slots.into_iter().map(|slot| slot.unwrap()));
        } else {
            images.extend(following.iter().map(|bytes| ProxyPicture::new(bytes, size[0], size)));
        }
        let end = images.len() - 1;
        motion_order.clear();
        motion_order.push(LookaheadPicture {
            index: end,
            lists: [[Some(last), retain_older.then_some(0)], [None; 2]],
        });
        let mut anchors = vec![last, end];
        if retain_older && b_mode == 2 {
            anchors.push(0);
        }
        lookahead_pictures(last, end, &mut anchors, b_mode != 0, &mut motion_order, None);
        let next_projection = if extend_projection && weight != 0 { corrections.as_mut() } else { None };
        let next_dependencies = if extend_dependencies { dependencies.as_mut() } else { None };
        let mut future = propagate_lookahead(&images, &motion_order, [columns, rows],
            predict_precision, next_projection, next_dependencies, None);
        for (current, next) in credit[last].iter_mut().zip(future.swap_remove(last)) {
            let weighted = |value| ((u64::from(weight) * u64::from(value) + 50) / 100) as u32;
            current.direct += weighted(next.direct);
            current.all += weighted(next.all);
            current.useful += weighted(next.useful);
            current.precision += weighted(next.precision);
        }
        images.truncate(last + 1);
    }
    if let Some(budget) = &mut budget {
        if workers > 1 && rows >= 2 && columns > 0 {
            let mut anchor_choices = vec![[None; 2]; columns * rows];
            {
                let budget_ref: &ReferenceBudget<'_> = &*budget;
                fill_forecast_slices(&mut anchor_choices, columns, workers, &|base_row, strip| {
                    for (r_off, row_choices) in strip.chunks_exact_mut(columns).enumerate() {
                        let row = base_row + r_off;
                        for (column, out) in row_choices.iter_mut().enumerate() {
                            let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
                            let source = images[last].block(pos[0], pos[1]);
                            *out = budget_ref.anchor_matches(&images[0], &source, pos);
                        }
                    }
                });
            }
            for row in 0..rows {
                for column in 0..columns {
                    let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
                    let idx = row * columns + column;
                    budget.observe(last, pos, anchor_choices[idx], credit[last][idx]);
                }
            }
        } else {
            for row in 0..rows {
                for column in 0..columns {
                    let pos = [(column * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32];
                    let source = images[last].block(pos[0], pos[1]);
                    let choices = budget.anchor_matches(&images[0], &source, pos);
                    budget.observe(last, pos, choices, credit[last][row * columns + column]);
                }
            }
        }
    }
    let ctu_columns = size[0].div_ceil(CTU);
    let ctu_rows = size[1].div_ceil(CTU);
    let offsets = (0..=last)
        .map(|index| {
            if index == 0 || index != last && credit[index].iter().all(|cell| cell.all == 0) {
                return None;
            }
            let policy = policy[usize::from(index != last)];
            if policy.is_none() && !trace {
                return None;
            }
            let measures: Vec<[u32; 5]> = (0..ctu_rows)
                .flat_map(|y| (0..ctu_columns).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let mut metrics = [0; 5];
                    let mut count = 0;
                    for row in y * 2..(y * 2 + 2).min(rows) {
                        for col in x * 2..(x * 2 + 2).min(columns) {
                            let c = credit[index][row * columns + col];
                            let spatial = if c.spatial == 0 {
                                let block = images[index]
                                    .block((col * PROXY_SIDE) as i32, (row * PROXY_SIDE) as i32);
                                let mean = ((block.iter().map(|&p| u32::from(p)).sum::<u32>() + 8)
                                    / 16) as u8;
                                proxy_sad(&block, [mean; 16]) + 16
                            } else {
                                c.spatial
                            };
                            metrics[0] += c.direct;
                            metrics[1] += c.all;
                            metrics[2] += c.useful;
                            metrics[3] += c.useful * 32 / spatial.max(16);
                            metrics[4] += c.precision;
                            count += 1;
                        }
                    }
                    metrics.map(|m| (m + count / 2) / count)
                })
                .collect();
            if trace {
                eprintln!(
                    "R138_LOOKAHEAD\t{}\t{}\t{:?}",
                    previous_poc,
                    usize::from(previous_poc) + index,
                    measures.iter().map(|row| &row[..if predict_precision { 5 } else { 4 }]).collect::<Vec<_>>()
                );
            }
            policy.map(|policy| temporal_qp_bands(&measures, policy))
        })
        .collect();
    let reference_targets = corrections.map(|errors| errors.targets(&images));
    let source_planes =
        (coarse_luma_cache() && size.iter().all(|&n| n % PROXY_SCALE == 0)).then_some(images);
    let regional_offsets = budget.map_or_else(Vec::new, ReferenceBudget::offsets);
    if let Some(started) = started {
        let counts = |maps: &[Option<Vec<i8>>]| {
            maps.iter().flatten().flatten().fold([0, 0], |[finer, coarser], step| {
                [finer + usize::from(*step < 0), coarser + usize::from(*step > 0)]
            })
        };
        eprintln!("REFERENCE_BUDGET {} anchor {:?} retained {:?} forecast_us {}", previous_poc,
            counts(&regional_offsets[last..]), counts(&regional_offsets[..last]),
            started.elapsed().as_micros());
    }
    TemporalForecast {
        offsets,
        regional_offsets,
        source_planes,
        reference_targets,
        dependent_tiles: dependencies.map(|builder| builder.tiles),
    }
}

pub(super) fn temporal_qp_bands(measures: &[[u32; 5]], policy: TemporalQp) -> Vec<i8> {
    let mut offsets = vec![0; measures.len()];
    let mut ranking: Vec<_> = (0..measures.len()).collect();
    ranking.sort_unstable_by_key(|&i| (measures[i][policy.metric], i));
    let n = ranking.len();
    let low = n * policy.lower_percent / 100;
    let high = n - n * policy.upper_percent / 100;
    let score = |i: usize| measures[ranking[i]][policy.metric];
    if n == 0 || score(0) == score(n - 1) {
        return offsets;
    }
    if low != 0 {
        let limit = score(low);
        for i in 0..low {
            if score(i) < limit {
                offsets[ranking[i]] = policy.coarser;
            }
        }
    }
    if high < n {
        let limit = score(high - 1);
        for i in high..n {
            if score(i) > limit {
                offsets[ranking[i]] = -policy.finer;
            }
        }
    }
    offsets
}
