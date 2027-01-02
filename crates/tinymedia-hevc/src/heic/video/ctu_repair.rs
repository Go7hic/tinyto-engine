use super::*;

#[derive(Clone, Copy)]
pub(super) enum RepairRanking {
    Activity,
    Curvature,
    PredictionError,
    NormalizedError,
    Structure,
}

#[derive(Clone, Copy)]
pub(super) struct BRepairRegions {
    pub(super) percent: usize,
    pub(super) ranking: RepairRanking,
}

#[derive(Clone, Copy)]
pub(super) struct PreviewRepair {
    pub(super) cap: usize,
    pub(super) influence: u64,
    pub(super) structure: u64,
    pub(super) transition: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PreviewCoarsening {
    pub(super) cap: usize,
    pub(super) thresholds: [u32; 2],
    pub(super) headroom: u32,
    pub(super) minimum_span: u8,
}

#[derive(Clone, Copy)]
pub(super) struct PreviewNearRepair {
    pub(super) cap: usize,
    pub(super) minimum_other: u64,
    pub(super) recovery: u64,
    pub(super) ranking: RepairRanking,
}

impl PreviewNearRepair {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<PreviewNearRepair>, || {
            let input = crate::preset::tuning_var("R297_NEAR_REPAIR").ok()?;
            let mut fields = input.split(',');
            let cap = fields.next()?.parse::<usize>().ok()?.clamp(1, 50);
            let minimum_other = fields.next()?.parse::<u64>().ok()?.clamp(800, 1000);
            let recovery = fields.next()?.parse::<u64>().ok()?.clamp(1, 1000);
            let ranking = match fields.next() {
                None => RepairRanking::NormalizedError,
                Some("structure") => RepairRanking::Structure,
                Some("curvature") => RepairRanking::Curvature,
                _ => return None,
            };
            fields.next().is_none().then_some(Self { cap, minimum_other, recovery, ranking })
        })
    }

    pub(super) fn coverage(self, scores: [u32; 2], limits: [u32; 2]) -> Option<usize> {
        if limits.contains(&0) { return None; }
        let [a, b] = std::array::from_fn(|i| u64::from(scores[i]) * 1000 / u64::from(limits[i]));
        let smaller = a.min(b);
        let deficit = a.max(b).saturating_sub(1000);
        (deficit != 0 && (self.minimum_other..1000).contains(&smaller))
            .then(|| self.cap.min((deficit * 100).div_ceil(self.recovery) as usize))
    }
}

#[cfg(test)]
#[test]
fn near_repair_requires_one_crossing_and_one_nearby_measurement() {
    let policy = PreviewNearRepair { cap: 12, minimum_other: 950, recovery: 900, ranking: RepairRanking::NormalizedError };
    assert_eq!(policy.coverage([2878, 8495], [2800, 8750]), Some(3));
    assert_eq!(policy.coverage([2878, 8200], [2800, 8750]), None);
    assert_eq!(policy.coverage([2878, 8800], [2800, 8750]), None);
}

impl PreviewCoarsening {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<PreviewCoarsening>, || {
            let input = crate::preset::tuning_var("R297_COARSE_PREVIEW").ok()?;
            let mut fields = input.split(',');
            let cap = fields.next()?.parse::<usize>().ok()?.clamp(1, 50);
            let error = fields.next()?.parse::<u32>().ok()?.clamp(50, 130);
            let structure = fields.next()?.parse::<u32>().ok()?.clamp(50, 130);
            let headroom = fields.next()?.parse::<u32>().ok()?.clamp(1, 50);
            let minimum_span = fields.next().map_or(Some(0), |span| span.parse::<u8>().ok().map(|v| v.min(32)))?;
            fields.next().is_none().then_some(Self { cap, thresholds: [error, structure], headroom, minimum_span })
        })
    }

    pub(super) fn for_span(span: u8) -> Option<Self> {
        Self::read().filter(|policy| span >= policy.minimum_span)
    }

    pub(super) fn coverage(self, scores: [u32; 2], limits: [u32; 2]) -> Option<i8> {
        let remaining = scores.into_iter().zip(limits).zip(self.thresholds).map(|((score, limit), percent)| {
            let ceiling = u64::from(limit) * u64::from(percent) / 100;
            ceiling.saturating_sub(u64::from(score)) * 100 / ceiling.max(1)
        }).min()?;
        let percent = self.cap * remaining.min(u64::from(self.headroom)) as usize / self.headroom as usize;
        (percent != 0).then_some(percent as i8)
    }
}

#[cfg(test)]
#[test]
fn coarsening_uses_the_smaller_preview_margin() {
    let policy = PreviewCoarsening { cap: 20, thresholds: [100, 100], headroom: 10, minimum_span: 0 };
    assert_eq!(policy.coverage([80, 94], [100, 100]), Some(12));
    assert_eq!(policy.coverage([80, 100], [100, 100]), None);
    assert_eq!(policy.coverage([80, 80], [100, 100]), Some(20));
}

#[cfg(r294_preview_allocation)]
#[derive(Clone, Copy)]
pub(super) struct LocalPreviewRepair {
    pub(super) forced: Option<usize>,
    pub(super) floor: usize,
    pub(super) cap: usize,
    pub(super) recovery: u32,
    pub(super) weights: PreviewRepair,
}

#[cfg(r294_preview_allocation)]
pub(super) fn picture_repair_percentages(key: &str) -> [Option<usize>; 256] {
    let mut values = [None; 256];
    if let Ok(settings) = crate::preset::tuning_var(key) {
        for item in settings.split(',').filter(|row| !row.is_empty()) {
            let (picture, fraction) = item.split_once('=').expect("picture and repair coverage");
            let index = picture.parse::<u8>().expect("repair picture order count");
            values[usize::from(index)] = Some(fraction.parse::<usize>().expect("repair percentage").min(100));
        }
    }
    values
}

#[cfg(r294_preview_allocation)]
impl LocalPreviewRepair {
    pub(super) fn for_picture(poc: u8) -> Option<Self> {
        let (global, pictures) = (&crate::scoped_once!((Option<LocalPreviewRepair>, [Option<usize>; 256]), || {
            let read = || {
                let raw = crate::preset::tuning_var("R294_PREVIEW_REPAIR").ok()?;
                let mut fields = raw.split(',');
                let recovery = fields.next()?.parse::<u32>().ok()?.clamp(1, 1000);
                let floor = fields.next()?.parse::<usize>().ok()?.min(100);
                let cap = fields.next()?.parse::<usize>().ok()?.clamp(floor, 100);
                let influence = fields.next()?.parse::<u64>().ok()?.min(100);
                let structure = fields.next()?.parse::<u64>().ok()?.min(100);
                Some(Self {
                    forced: None, floor, cap, recovery,
                    weights: PreviewRepair { cap: 0, influence, structure, transition: 0 },
                })
            };
            (read(), picture_repair_percentages("R294_PICTURE_REPAIR"))
        }));
        let forced = pictures[usize::from(poc)];
        if let Some(percent) = forced {
            Some(Self {
                forced: Some(percent), floor: 0, cap: 100, recovery: 1000,
                weights: global.map_or(PreviewRepair {
                    cap: 0, influence: 75, structure: 65, transition: 0,
                }, |rule| rule.weights),
            })
        } else {
            *global
        }
    }

    pub(super) fn percent(self, scores: [u32; 2], limits: [u32; 2]) -> Option<usize> {
        if let Some(percent) = self.forced {
            return Some(percent);
        }
        if limits.contains(&0) {
            return None;
        }
        let deficit = scores.into_iter().zip(limits).map(|(score, limit)| {
            (u64::from(score.saturating_sub(limit)) * 1000).div_ceil(u64::from(score.max(1)))
        }).max()?;
        let coverage = (deficit * 100).div_ceil(u64::from(self.recovery)) as usize;
        (coverage <= self.cap).then_some(coverage.max(self.floor))
    }
}

#[cfg(r294_preview_allocation)]
pub(super) fn carry_repair_percent(picture: u8, gap: u32, margin: u32, original: usize) -> usize {
    let (taper, pictures) = (&crate::scoped_once!((bool, [Option<usize>; 256]), || (
        crate::preset::tuning_var("R294_CARRY_TAPER").as_deref() == Ok("1"),
        picture_repair_percentages("R294_CARRY_PERCENT"),
    )));
    pictures[usize::from(picture)].unwrap_or_else(|| {
        if *taper { original * (margin - gap) as usize / margin as usize } else { original }
    })
}

#[cfg(all(test, r294_preview_allocation))]
#[test]
fn local_preview_coverage_follows_the_stricter_deficit() {
    let budget = LocalPreviewRepair {
        forced: None, floor: 12, cap: 55, recovery: 180,
        weights: PreviewRepair { cap: 0, influence: 75, structure: 65, transition: 0 },
    };
    assert_eq!(budget.percent([1480, 9800], [1480, 9800]), Some(12));
    assert_eq!(budget.percent([1513, 10047], [1480, 9800]), Some(14));
    assert_eq!(budget.percent([2000, 10047], [1480, 9800]), None);
}

impl PreviewRepair {
    pub(super) fn for_coarsening(poc: u8) -> Option<Self> {
        let (default, pictures) = (&crate::scoped_once!((Option<PreviewRepair>, [Option<PreviewRepair>; 256]), || {
            let parse = |value: &str, separator| {
                let (influence, structure) = value.split_once(separator)?;
                Some(Self {
                    cap: 0,
                    influence: influence.parse::<u64>().ok()?.min(100),
                    structure: structure.parse::<u64>().ok()?.min(100),
                    transition: 0,
                })
            };
            let default = crate::preset::tuning_var("R262_COARSE_REGIONS").ok().and_then(|raw| parse(&raw, ','));
            let mut pictures = [None; 256];
            if let Ok(input) = crate::preset::tuning_var("R262_COARSE_PICTURES") {
                for entry in input.split(',').filter(|entry| !entry.is_empty()) {
                    let (poc, parameters) = entry.split_once(':').expect("coarsening picture and weights");
                    pictures[usize::from(poc.parse::<u8>().expect("coarsening picture number"))] =
                        parse(parameters, ':');
                }
            }
            (default, pictures)
        }));
        pictures[usize::from(poc)].or(*default).filter(|policy| policy.influence != 0)
    }

    pub(super) fn for_picture(retained: bool) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, PreviewRepair)>, || {
            let input = crate::preset::tuning_var("R262_PREVIEW_REGIONS").ok()?;
            let mut fields = input.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 12;
            let cap = fields.next()?.parse::<usize>().ok()?.min(100);
            let influence = fields.next()?.parse::<u64>().ok()?.min(100);
            let structure = fields.next()?.parse::<u64>().ok()?.min(100);
            let transition = match fields.next() {
                Some(value) => value.parse::<u32>().ok()?.min(250),
                None => 0,
            };
            (roles != 0 && fields.next().is_none()).then_some((roles, Self { cap, influence, structure, transition }))
        }))?;
        let role = if retained { 4 } else { 8 };
        (roles & role != 0).then_some(policy)
    }

    pub(super) fn cap_regions(self, original: Option<BRepairRegions>) -> Option<BRepairRegions> {
        if self.cap == 0 {
            return original;
        }
        let mut regions = original.unwrap_or(BRepairRegions {
            percent: 100,
            ranking: RepairRanking::Curvature,
        });
        regions.percent = regions.percent.min(self.cap);
        Some(regions)
    }

    pub(super) fn transition_percent(self, scores: [u32; 2], limits: [u32; 2], cap: usize) -> Option<usize> {
        if self.transition == 0 || limits.contains(&0) {
            return None;
        }
        let normalized = |score: u32, limit: u32| u64::from(score) * 1000 / u64::from(limit);
        let pressure = normalized(scores[0], limits[0]).min(normalized(scores[1], limits[1]));
        let half = u64::from(self.transition);
        let progress = pressure.saturating_sub(1000 - half).min(2 * half);
        Some((progress * cap as u64 / (2 * half)) as usize)
    }

    pub(super) fn weights(self, [width, height]: [usize; 2], preview: &adaptive::BPreviewMeasurements)
        -> Option<Vec<u32>>
    {
        const CELL: usize = 4;
        const BASE: u64 = 1024;
        if self.influence == 0 || preview.regions.is_empty() {
            return None;
        }
        let [columns, rows] = [width.div_ceil(CTU), height.div_ceil(CTU)];
        let [nx, ny] = [columns.div_ceil(CELL), rows.div_ceil(CELL)];
        let mut samples = vec![(0u64, 0u64); nx * ny];
        let mut observed = vec![None; columns * rows];
        let [error, structure, _, _] = preview.scores;
        for sample in &preview.regions {
            let [x, y] = sample.position;
            let normalize = |value: u32, average: u32| {
                (BASE * u64::from(value) / u64::from(average.max(1))).clamp(BASE / 4, 4 * BASE)
            };
            let error = normalize(sample.error, error);
            let structure = sample.structure.map_or(error, |value| normalize(value, structure));
            let severity = (error * (100 - self.structure) + structure * self.structure) / 100;
            let (sum, count) = &mut samples[y / CELL * nx + x / CELL];
            *sum += severity;
            *count += 1;
            observed[y * columns + x] = Some(severity);
        }
        let regional: Vec<_> = (0..ny * nx).map(|index| {
            let [x, y] = [index % nx, index / nx];
            let mut total = 0;
            let mut count = 0;
            for j in y.saturating_sub(1)..=(y + 1).min(ny - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(nx - 1) {
                    let (sum, n) = samples[j * nx + i];
                    let scale = if i == x && j == y { 4 } else { 1 };
                    total += sum * scale;
                    count += n * scale;
                }
            }
            total.checked_div(count).unwrap_or(BASE)
        }).collect();
        Some(observed.into_iter().enumerate().map(|(index, sample)| {
            let [x, y] = [index % columns, index / columns];
            let predicted = regional[y / CELL * nx + x / CELL];
            let severity = sample.map_or(predicted, |actual| (3 * predicted + actual) / 4);
            ((BASE * (100 - self.influence) + severity * self.influence) / 100) as u32
        }).collect())
    }
}

#[cfg(test)]
#[test]
fn preview_repair_tapers_through_both_quality_thresholds() {
    let policy = PreviewRepair { cap: 42, influence: 0, structure: 50, transition: 40 };
    let limits = [1000, 2000];
    assert_eq!(policy.transition_percent([960, 2200], limits, 42), Some(0));
    assert_eq!(policy.transition_percent([1000, 2000], limits, 42), Some(21));
    assert_eq!(policy.transition_percent([1050, 2080], limits, 42), Some(42));
    assert_eq!(policy.transition_percent([1100, 0], [1000, 0], 42), None);
}

#[cfg(test)]
#[test]
fn sampled_preview_weights_cover_partial_grids() {
    let policy = PreviewRepair { cap: 42, influence: 100, structure: 0, transition: 0 };
    let scores = [1000, 0, 0, 0];
    let preview = adaptive::BPreviewMeasurements {
        scores,
        regions: vec![
            adaptive::BPreviewRegion { position: [0, 0], error: 2000, structure: None },
            adaptive::BPreviewRegion { position: [4, 0], error: 500, structure: None },
        ],
    };
    let weights = policy.weights([4 * CTU + 8, 2 * CTU + 8], &preview).unwrap();
    assert_eq!(weights.len(), 15);
    assert!(weights[0] > weights[1]);
    assert!(weights[1] > weights[4]);
    assert!(weights[4] < weights[9]);
    assert!(policy.weights([8, 8], &adaptive::BPreviewMeasurements {
        scores, regions: Vec::new(),
    }).is_none());
}

impl BRepairRegions {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        let (percent, metric) = raw.split_once(',')?;
        let percent = percent.parse::<usize>().ok()?.clamp(1, 100);
        let ranking = match metric {
            "activity" => RepairRanking::Activity,
            "curvature" => RepairRanking::Curvature,
            "prediction" => RepairRanking::PredictionError,
            "normalized" => RepairRanking::NormalizedError,
            "structure" => RepairRanking::Structure,
            _ => return None,
        };
        Some(Self { percent, ranking })
    }

    pub(super) fn read(retained: bool) -> Option<Self> {
        (&crate::scoped_once!([Option<BRepairRegions>; 2], || {
            ["R166_LEAF_CTU_REPAIR", "R160_CTU_REPAIR"]
                .map(|key| crate::preset::tuning_var(key).ok().as_deref().and_then(Self::parse))
        }))[usize::from(retained)]
    }

    pub(super) fn short_reference() -> Option<Self> {
        crate::scoped_once!(Option<BRepairRegions>, || {
            crate::preset::tuning_var("R166_SHORT_LEAF_REPAIR").ok().as_deref().and_then(Self::parse)
        })
    }

    pub(super) fn select(
        self,
        source: &[u8],
        references: [&Reference; 2],
        [width, height]: [usize; 2],
        padded_stride: usize,
        step: u8,
        measured_weights: Option<&[u32]>,
    ) -> Vec<i8> {
        let [left, right] = references.map(Reference::luma);
        let mut blocks = Vec::with_capacity(width.div_ceil(CTU) * height.div_ceil(CTU));
        for y in (0..height).step_by(CTU) {
            for x in (0..width).step_by(CTU) {
                let bottom = (y + CTU).min(height);
                let end = (x + CTU).min(width);
                let mut activity = 0u64;
                let mut error = [0u64; 3];
                let mut count = 0;
                for row in (y..bottom).step_by(4) {
                    for column in (x..end).step_by(4) {
                        let current = source[row * width + column];
                        let across = source[row * width + (column + 2).min(end - 1)];
                        let down = source[(row + 2).min(bottom - 1) * width + column];
                        if matches!(self.ranking, RepairRanking::Curvature) {
                            let east = source[row * width + (column + 4).min(end - 1)];
                            let south = source[(row + 4).min(bottom - 1) * width + column];
                            let curvature = |b, c| i16::from(current) + i16::from(c) - 2 * i16::from(b);
                            activity += u64::from(curvature(across, east).unsigned_abs())
                                + u64::from(curvature(down, south).unsigned_abs());
                        } else {
                            activity += u64::from(current.abs_diff(across)) + u64::from(current.abs_diff(down));
                        }
                        if matches!(self.ranking, RepairRanking::PredictionError | RepairRanking::NormalizedError) {
                            let offset = row * padded_stride + column;
                            let (a, b) = (left[offset], right[offset]);
                            let blend = ((u16::from(a) + u16::from(b) + 1) / 2) as u8;
                            let predictors = [a, b, blend];
                            for (sum, predictor) in error.iter_mut().zip(predictors) {
                                *sum += u64::from(current.abs_diff(predictor));
                            }
                        }
                        if matches!(self.ranking, RepairRanking::Structure) {
                            let at = row * padded_stride + column;
                            let east = row * padded_stride + (column + 2).min(end - 1);
                            let south = (row + 2).min(bottom - 1) * padded_stride + column;
                            let target = [i16::from(across) - i16::from(current),
                                          i16::from(down) - i16::from(current)];
                            let gradients = |plane: &[u8]| {
                                let base = i16::from(plane[at]);
                                [i16::from(plane[east]) - base, i16::from(plane[south]) - base]
                            };
                            let a = gradients(left);
                            let b = gradients(right);
                            let blend = |where_| (i16::from(left[where_]) + i16::from(right[where_]) + 1) / 2;
                            let center = blend(at);
                            let average = [blend(east) - center, blend(south) - center];
                            for (sum, prediction) in error.iter_mut().zip([a, b, average]) {
                                *sum += u64::from(target[0].abs_diff(prediction[0]))
                                      + u64::from(target[1].abs_diff(prediction[1]));
                            }
                        }
                        count += 1;
                    }
                }
                let error = error.into_iter().min().unwrap();
                let score = match self.ranking {
                    RepairRanking::Activity | RepairRanking::Curvature => activity * 65_536 / count,
                    RepairRanking::PredictionError => error * 65_536 / count,
                    RepairRanking::NormalizedError | RepairRanking::Structure =>
                        error * 65_536 / (2 * count + activity),
                };
                let weight = measured_weights.map_or(1024, |weights| weights[blocks.len()]);
                blocks.push((std::cmp::Reverse(score * u64::from(weight)), blocks.len()));
            }
        }
        let mut offsets = vec![0; blocks.len()];
        let keep = (blocks.len() * self.percent / 100).max(1);
        if keep < blocks.len() {
            blocks.select_nth_unstable(keep);
        }
        for &(_, index) in &blocks[..keep] {
            offsets[index] = -(step as i8);
        }
        offsets
    }
}

#[derive(Clone, Copy)]
pub(super) struct LeafPreviewTransition {
    pub(super) error_width: u32,
    pub(super) structure_width: u32,
    pub(super) regions: BRepairRegions,
    pub(super) quadratic: bool,
}

impl LeafPreviewTransition {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<LeafPreviewTransition>, || {
            let value = crate::preset::tuning_var("R227_LEAF_TRANSITION").ok()?;
            let mut fields = value.splitn(3, ',');
            Some(Self {
                error_width: fields.next()?.parse::<u32>().ok()?.clamp(1, 1000),
                structure_width: fields.next()?.parse::<u32>().ok()?.clamp(1, 2000),
                regions: BRepairRegions::parse(fields.next()?)?,
                quadratic: crate::preset::tuning_var("R227_LEAF_TRANSITION_CURVE").as_deref() == Ok("quadratic"),
            })
        })
    }

    pub(super) fn regions(self, [error, structure]: [u32; 2], (error_limit, structure_limit): (u32, u32))
        -> Option<BRepairRegions>
    {
        let error_excess = error.checked_sub(error_limit)?;
        let structure_excess = structure.checked_sub(structure_limit)?;
        if error_excess >= self.error_width || structure_excess >= self.structure_width {
            return None;
        }
        let pressure = (100 * error_excess / self.error_width)
            .max(100 * structure_excess / self.structure_width) as usize;
        let pressure = if self.quadratic { pressure * pressure / 100 } else { pressure };
        let percent = self.regions.percent + (100 - self.regions.percent) * pressure / 100;
        Some(BRepairRegions { percent, ..self.regions })
    }
}

#[cfg(test)]
#[test]
fn preview_transition_bounds_the_fraction_of_leaf_repairs() {
    let transition = LeafPreviewTransition {
        error_width: 200,
        structure_width: 400,
        regions: BRepairRegions { percent: 20, ranking: RepairRanking::Curvature },
        quadratic: false,
    };
    let limits = (1480, 9650);
    assert!(transition.regions([1480, 9649], limits).is_none());
    assert_eq!(transition.regions([1480, 9650], limits).unwrap().percent, 20);
    assert_eq!(transition.regions([1580, 9750], limits).unwrap().percent, 60);
    assert_eq!(transition.regions([1530, 9950], limits).unwrap().percent, 80);
    assert!(transition.regions([1680, 9650], limits).is_none());
    assert!(transition.regions([1480, 10050], limits).is_none());
    let curved = LeafPreviewTransition { quadratic: true, ..transition };
    assert_eq!(curved.regions([1580, 9750], limits).unwrap().percent, 40);
}

#[derive(Clone, Copy)]
pub(super) struct RetainedPreviewMargin {
    pub(super) max_span: u8,
    pub(super) error_margin: u32,
    pub(super) structure_margin: u32,
    pub(super) regions: BRepairRegions,
}

impl RetainedPreviewMargin {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<RetainedPreviewMargin>, || {
            let value = crate::preset::tuning_var("R175_RETAINED_MARGIN").ok()?;
            let mut parts = value.splitn(4, ',');
            Some(Self {
                max_span: parts.next()?.parse::<u8>().ok()?.clamp(3, 32),
                error_margin: parts.next()?.parse::<u32>().ok()?.clamp(1, 1000),
                structure_margin: parts.next()?.parse::<u32>().ok()?.clamp(1, 1000),
                regions: BRepairRegions::parse(parts.next()?)?,
            })
        })
    }

    pub(super) fn near(self, span: u8, scores: [u32; 2], limits: [u32; 2]) -> Option<BRepairRegions> {
        let [mse, structure] = scores;
        let [error_floor, structure_floor] = limits;
        (span <= self.max_span
            && mse < error_floor
            && error_floor - mse <= self.error_margin
            && structure.abs_diff(structure_floor) <= self.structure_margin)
            .then_some(self.regions)
    }
}

pub(super) fn replay_repair_map(poc: u8, size: [usize; 2], retained: bool) -> Option<Vec<i8>> {
    replay_picture_map(poc, size, usize::from(retained))
}

pub(super) fn replay_picture_map(poc: u8, [width, height]: [usize; 2], role: usize) -> Option<Vec<i8>> {
    type Locations = std::collections::BTreeMap<u8, Vec<([usize; 2], i8)>>;
    let maps = crate::scoped_once!([Locations; 4], || [
        "R166_LEAF_CTU_MAP", "R160_CTU_MAP", "R223_ANCHOR_MAP", "R240_LEAF_QP_DELTA_MAP",
    ].map(|key| {
        let Some(path) = crate::preset::tuning_var_os(key) else { return Locations::new(); };
        let mut locations = Locations::new();
        let rows = std::fs::read_to_string(path).expect("read CTU repair map");
        for row in rows.lines() {
            let mut fields = row.split_ascii_whitespace();
            let poc = fields.next().unwrap().parse::<u8>().unwrap();
            let position = std::array::from_fn(|_| fields.next().unwrap().parse::<usize>().unwrap());
            let step = fields.next().unwrap().parse::<i8>().unwrap();
            assert!(fields.next().is_none() && step != 0 && (-3..=3).contains(&step));
            locations.entry(poc).or_default().push((position, step));
        }
        locations
    }));
    let locations = maps[role].get(&poc)?;
    let stride = width.div_ceil(CTU);
    let mut offsets = vec![0; stride * height.div_ceil(CTU)];
    for &([x, y], offset) in locations {
        assert!(x % CTU == 0 && x < width && y % CTU == 0 && y < height);
        offsets[y / CTU * stride + x / CTU] = offset;
    }
    Some(offsets)
}


pub(super) fn leaf_coarse_regions(poc: u8) -> Option<i8> {
    let (valid, area) = (&crate::scoped_once!([(bool, i8); 256], || {
        let mut choices = [(false, 0); 256];
        if let Ok(input) = crate::preset::tuning_var("R210_LEAF_REGION") {
            for entry in input.split(',') {
                let Some((picture, area)) = entry.split_once(':') else { continue; };
                if let (Ok(picture), Ok(area)) = (picture.parse::<u8>(), area.parse::<i8>()) {
                    let area = area.clamp(-99, 99);
                    choices[usize::from(picture)] = (area != 0, area);
                }
            }
        }
        choices
    }))[usize::from(poc)];
    valid.then_some(area)
}

pub(super) fn coarsen_leaf_regions(
    area: i8, source: &[u8], references: [&Reference; 2], size: [usize; 2], stride: usize,
    repairs: &mut Option<Vec<i8>>, measured_weights: Option<&[u32]>,
) {
    let (percent, high) = if area > 0 {
        (usize::from(area.unsigned_abs()), true)
    } else {
        (100 - usize::from(area.unsigned_abs()), false)
    };
    let ranking = BRepairRegions { percent, ranking: RepairRanking::Curvature };
    let chosen = ranking.select(source, references, size, stride, 1, measured_weights);
    let offsets = repairs.get_or_insert_with(|| vec![0; chosen.len()]);
    for (offset, selected) in offsets.iter_mut().zip(chosen) {
        if (selected != 0) == high {
            *offset += 1;
        }
    }
}
