use super::*;

#[derive(Clone, Copy)]
pub(super) struct PastSearch {
    pub(super) mode: u8,
    pub(super) early_percent: i64,
    pub(super) early_bias_divisor: i64,
    pub(super) sample_slack: i32,
    pub(super) distortion_slack: i64,
    pub(super) residual_guard: SameMotionPolicy,
}

pub(super) fn past_search() -> PastSearch {
    crate::scoped_once!(PastSearch, || {
        let knob = |key, default| crate::preset::tuning_var(key).ok()
            .and_then(|value| value.parse::<i64>().ok()).unwrap_or(default);
        let policy = same_motion_policy();
        PastSearch {
            mode: knob("R119_P_MERGE_SEARCH", 0).clamp(0, 7) as u8,
            early_percent: knob("R119_P_EARLY", 65).clamp(0, 200),
            early_bias_divisor: knob("R119_P_EARLY_DC", 2).clamp(0, 10),
            sample_slack: knob("R119_P_MERGE_SLACK", 15).clamp(0, 80) as i32,
            distortion_slack: knob("R119_P_MERGE_GUARD", 14).clamp(0, 80),
            residual_guard: SameMotionPolicy {
                luma: knob("R119_P_MERGE_Y", policy.luma).clamp(0, 180),
                chroma: knob("R119_P_MERGE_C", policy.chroma).clamp(0, 90),
                chroma_bias: knob("R119_P_MERGE_DC", policy.chroma_bias).clamp(0, 20),
                structure: knob("R119_P_MERGE_STRUCTURE", policy.structure).clamp(0, 60),
                rate_percent: knob("R119_P_MERGE_RATE", policy.rate_percent).clamp(0, 100),
                ..policy
            },
        }
    })
}

pub(super) fn p_amvp_rate() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R135_P_AMVP").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(3))
}

pub(super) fn p_seed_mode() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R119_P_SEEDS").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(3))
}

pub(super) fn p_exact_search() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R119_P_EXACT").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(3))
}

pub(super) fn p_local_threshold() -> i32 {
    crate::scoped_once!(i32, || crate::preset::tuning_var("R119_P_LOCAL").ok()
        .and_then(|value| value.parse::<i32>().ok()).unwrap_or(0).clamp(0, 1000))
}

pub(super) fn p_rate_scale() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R119_P_RATE").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or_else(inter_rate_scale).clamp(50, 400))
}

pub(super) fn b_anchor_seed() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R119_B_P_SEED").as_deref() == Ok("1"))
}

pub(super) fn p_zero_limits() -> [i64; 3] {
    crate::scoped_once!([i64; 3], || {
        let mut values = [0; 3];
        let raw = crate::preset::tuning_var("R119_P_TU_ZERO").unwrap_or_default();
        for (out, value) in values.iter_mut().zip(raw.split(',')) { *out = value.parse::<i64>().unwrap_or(0).clamp(0, 60); }
        values
    })
}

pub(super) fn protect_zero_residual<const N: usize>(source: &[[i32; N]; N], predicted: &[[i32; N]; N],
                                         coded: &SolvedBlock<N>, chroma: bool, lambda: i64) -> Option<SolvedBlock<N>> {
    let [luma, chroma_sse, structure] = p_zero_limits();
    let allowance = if chroma { chroma_sse } else { luma };
    consider_zero_residual(source, predicted, coded, lambda, allowance,
                           (!chroma).then_some(structure),
                           local_omission_milli().filter(|_| !chroma))
}

pub(super) fn consider_zero_residual<const N: usize>(
    source: &[[i32; N]; N], predicted: &[[i32; N]; N], coded: &SolvedBlock<N>,
    lambda: i64, allowance: i64, structure: Option<i64>, local_mean_milli: Option<i64>,
) -> Option<SolvedBlock<N>> {
    if allowance == 0 { return None; }
    let area = (N * N) as i64;
    let gain = coded.cost - coded.distortion - lambda;
    let limit = coded.distortion + (gain * 3 / 4).min(area * allowance / 10);
    let mut error = 0;
    let mut bias = 0;
    for (row, prediction) in source.iter().zip(predicted) {
        for (&a, &b) in row.iter().zip(prediction) {
            let diff = i64::from(a - b);
            error += diff * diff;
            bias += diff;
        }
        if error > limit { return None; }
    }
    if bias.abs() > area || structure.is_some_and(|guard|
        !texture_permits(source, &coded.reconstructed, predicted, guard, 8)) {
        return None;
    }
    if !local_omission_preserves_mean(source, predicted, &coded.reconstructed, local_mean_milli) {
        return None;
    }
    Some(SolvedBlock { cost: error + lambda, distortion: error, reconstructed: *predicted,
        block: Block { coefficients: None, scan: Scan::Diagonal, skip: false } })
}

pub(super) fn past_skip(motion: PastMotion, samples: [Vec<u8>; 3], errors: [i64; 3], cost: i64) -> TemporalUnit {
    TemporalUnit {
        b_rectangles: None,
        vector: motion.vector, older: motion.older, future: Vector::ZERO, lists: 1,
        b_indices: [0; 2], errors, cost, partition: None, transform: None, samples,
        blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refine_p_subpel(&self, reference: &Reference, existing: &MotionProbe,
                       seeds: [Vector; 6], vectors: &mut [Vector]) {
        let Some(&center) = vectors.first() else { return; };
        let mode = p_exact_search();
        let probe = MotionProbe::new(&self.planes[0], existing.position, existing.side, 1);
        let cost = |vector: Vector, max: u32| {
            let [filter, _] = self.motion_filters(reference, probe.position, probe.side, vector)?;
            let rate = seeds.into_iter().filter(|&seed| seed != Vector::ZERO)
                .map(|seed| vector.estimated_difference_bits(seed))
                .fold(vector.estimated_bits(), i64::min) as u32;
            if rate >= max { return None; }
            probe.exact_luma_score(&reference.planes[0], filter, max - rate).map(|error| error + rate)
        };
        let Some(initial) = cost(center, u32::MAX) else { return; };
        let mut best = (initial, center);
        let steps: &[(i16,i16)] = if mode == 3 {
            &[(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
        } else { &[(1,0),(-1,0),(0,1),(0,-1)] };
        for &(dx, dy) in steps {
            let vector = Vector { x: center.x + dx, y: center.y + dy };
            if vector == Vector::ZERO || vectors.contains(&vector) { continue; }
            if let Some(score) = cost(vector, best.0) { best = (score, vector); }
        }
        if best.1 != center {
            // Keep the original strongest bilinear vector when another
            // shortlist slot exists. Full residual coding elects the winner.
            vectors.rotate_right(1);
            vectors[0] = best.1;
        }
    }

    pub(super) fn p_spatial_at(&self, x: isize, y: isize) -> Option<PastMotion> {
        let plane = &self.planes[0];
        let [x,y] = [usize::try_from(x).ok()?, usize::try_from(y).ok()?];
        if x >= plane.stride || y >= plane.rows { return None; }
        self.p_spatial.get(self.index(x, y)).copied().flatten()
            .map(|pair| pair[usize::from(y % MIN_CU >= MIN_CU / 2)])
    }

    pub(super) fn past_merges(&self, [x, y]: [usize; 2], side: usize) -> [PastMotion; MAX_P_MERGE_CANDIDATES] {
        PastMotion::spatial_merge(x, y, side, self.p_merge_count, self.older_reference.is_some(),
            |px,py| self.p_spatial_at(px,py))
    }

    pub(super) fn p_spatial_predictors(&self, [x, y]: [usize; 2], side: usize, older: bool) -> [Option<Vector>; 2] {
        let [x, y, n] = [x,y,side].map(|value| value as isize);
        let left = [self.p_spatial_at(x-1,y+n), self.p_spatial_at(x-1,y+n-1)];
        let above = [self.p_spatial_at(x+n,y-1), self.p_spatial_at(x+n-1,y-1), self.p_spatial_at(x-1,y-1)];
        crate::heic::motion::past_vector_predictors(older, (self.p_distances[1] != 0).then_some(self.p_distances), left, above)
    }

    pub(super) fn p_motion_bits(&self, xy: [usize; 2], side: usize, vector: Vector, older: bool) -> i64 {
        if self.p_distances[0] == 0 || p_amvp_rate() & 1 == 0 { return vector.estimated_bits(); }
        crate::heic::motion::past_vector_bins(vector, self.p_spatial_predictors(xy, side, older))
    }

    pub(super) fn past_reference(&self, motion: PastMotion) -> Option<&Reference> {
        if motion.older { self.older_reference } else { self.reference }
    }

    pub(super) fn try_early_p_skip(&self, position: [usize; 2], side: usize, q: Quantization) -> Option<TemporalUnit> {
        let search = past_search();
        let [luma_budget, _, color_budget, _] = skip_error_budgets();
        if luma_budget <= 0 || color_budget <= 0 || search.early_percent == 0 { return None; }
        let merges = self.past_merges(position, side);
        merges.into_iter().enumerate().take(self.p_merge_count).filter(|(i, candidate)|
            *candidate != PastMotion::default() && !merges[..*i].contains(candidate))
            .filter_map(|(index, candidate)| {
                let reference = self.past_reference(candidate)?;
                let filters = self.motion_filters(reference, position, side, candidate.vector)?;
                let check = |component: usize| {
                    if component != 0 && self.neutral_chroma { return Some((Vec::new(), 0)); }
                    let chroma = usize::from(component != 0);
                    let n = side >> chroma;
                    let pos = position.map(|value| value >> chroma);
                    let plane = &self.planes[component];
                    let pixels = &reference.planes[component];
                    let budget = if chroma == 0 { luma_budget } else { color_budget };
                    let scale = i64::from(q.scale[component]);
                    let limit = (n * n) as i64 * scale * scale * search.early_percent / (409_600 * budget.min(10_000));
                    macro_rules! predict {
                        ($n:literal) => {{
                            let samples = filters[chroma].predict::<$n>(pixels, plane.stride);
                            precheck_skip_samples(plane, pos, samples, limit, search.early_bias_divisor,
                                self.skip_distortion.map(|policy| (policy, chroma != 0)))
                        }};
                    }
                    match n { 4 => predict!(4), 8 => predict!(8), 16 => predict!(16), 32 => predict!(32), _ => None }
                };
                let (luma, y) = check(0)?;
                let (cb, u) = check(1)?;
                let (cr, v) = check(2)?;
                Some(past_skip(candidate, [luma, cb, cr], [y, u, v],
                    y + u + v + q.lambda * (1 + index as i64)))
            }).min_by_key(|unit| unit.cost)
    }

    pub(super) fn consider_p_merge(&self, position: [usize; 2], side: usize, q: Quantization, mut best: TemporalUnit) -> TemporalUnit {
        let search = past_search();
        if search.mode & 3 == 0 { return best; }
        let mergers = self.past_merges(position, side);
        let estimate = |unit: &mut TemporalUnit, slot: usize| {
            if unit.partition.as_ref().is_some_and(|part| part.motion_partition) { return; }
            if unit.coded() {
                let penalty = 3 + i64::from(unit.older) + self.p_motion_bits(position, side, unit.vector, unit.older);
                unit.cost += (2 + slot as i64 - penalty) * q.lambda;
            } else {
                unit.cost = unit.errors.iter().sum::<i64>() + (1 + slot as i64) * q.lambda;
            }
        };
        let current = PastMotion { vector: best.vector, older: best.older };
        if let Some(slot) = mergers[..self.p_merge_count].iter().position(|&motion| motion == current) {
            estimate(&mut best, slot);
        }
        let weighted = |[y, u, v]: [i64; 3]| 2 * y + u + v;
        let original = best.errors;
        let probe = MotionProbe::new(&self.planes[0], position, side, 1);
        let sampled = self.past_reference(current)
            .and_then(|reference| probe.score(&reference.planes[0], current.vector, i32::MAX));
        let cutoff = sampled.map_or(i32::MAX, |score| score * (100 + search.sample_slack) / 100 + 1);
        for (index, candidate) in mergers.into_iter().enumerate().take(self.p_merge_count) {
            if mergers[..index].contains(&candidate) { continue; }
            let Some(reference) = self.past_reference(candidate) else { continue; };
            if candidate != current
                && probe.score(&reference.planes[0], candidate.vector, cutoff).is_none() { continue; }
            if search.mode & 2 != 0 && best.coded() {
                let rate_units = 1 + index as i64;
                let rate_gain = best.cost - best.errors.iter().sum::<i64>() - rate_units * q.lambda;
                let predictions = if candidate.vector == Vector::ZERO {
                    Some(GuardedPrediction::CoLocated)
                } else {
                    self.motion_filters(reference, position, side, candidate.vector).map(GuardedPrediction::Filtered)
                };
                if let Some(predictions) = predictions.filter(|_| rate_gain > 0) {
                    let decision = SameMotionDecision {
                        policy: search.residual_guard, old: &best, predictions, rate_units, rate_gain,
                        cost_ceiling: best.cost,
                    };
                    if let Some((samples, errors, cost)) = self.guard_skip_samples(reference, position, side, q, decision) {
                        best = past_skip(candidate, samples, errors, cost);
                    }
                }
            }
            if search.mode & 1 == 0 || candidate == current { continue; }
            if let Some(mut unit) = self.make_temporal(reference, position, side, candidate.vector, q) {
                unit.older = candidate.older;
                unit.cost += i64::from(unit.older) * q.lambda;
                estimate(&mut unit, index);
                let slack = 100 + search.distortion_slack;
                if unit.cost < best.cost && unit.errors[0] * 100 <= original[0] * slack
                    && weighted(unit.errors) * 100 <= weighted(original) * slack
                {
                    best = unit;
                }
            }
        }
        best
    }
}
