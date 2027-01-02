use super::*;

#[derive(Clone, Copy)]
pub(super) struct SecondaryBSearch {
    pub(super) finalists: usize,
    pub(super) radius: i16,
    pub(super) slack_percent: u32,
    pub(super) carry_selected: bool,
}

pub(super) fn secondary_b_search() -> SecondaryBSearch {
    crate::scoped_once!(SecondaryBSearch, || {
        let get = |key, default| {
            crate::preset::tuning_var(key).ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(default)
        };
        SecondaryBSearch {
            finalists: get("R118_B_TRIALS", 2).min(4) as usize,
            radius: get("R118_B_RADIUS", 32).clamp(2, 64) as i16,
            slack_percent: get("R118_B_SLACK", 10).min(50),
            carry_selected: get("R152_SECONDARY_FRONTIER", 0) != 0,
        }
    })
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn consider_secondary_b(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        stationary: &TemporalUnit,
        mut winner: Option<TemporalUnit>,
        sampled_score: impl Fn([&Reference; 2], u8, [Vector; 2], u32) -> Option<u32>,
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        if self.extra_b.iter().all(Option::is_none) {
            return winner;
        }
        let search = secondary_b_search();
        if search.finalists == 0 {
            return winner;
        }
        let best = winner.as_ref().unwrap_or(stationary).b_motion();
        let (_, _, motion_rate, _) = bsearch_options();
        let overhead = |motion: BMotion| {
            let bits = motion.vectors.into_iter().map(Vector::estimated_bits).sum::<i64>();
            (bits * motion_rate / 8) as u32 + u32::from(motion.indices[0] + motion.indices[1])
        };
        let incumbent_refs = if search.carry_selected {
            self.selected_b_references(primary, best.indices)
        } else {
            primary
        };
        let Some(error) = sampled_score(incumbent_refs, best.lists, best.vectors, u32::MAX) else {
            return winner;
        };
        let max_score = (error + overhead(best)) * (100 + search.slack_percent) / 100 + 2;
        let probe = MotionProbe::new(&self.planes[0], position, side, 2);
        let distances = self.bi_distance.unwrap();
        let mut finalists: Vec<(u32, BMotion)> = Vec::with_capacity(search.finalists + 1);
        let mut rank = |references, motion: BMotion| {
            mark_b_search(audit, motion, 1);
            if finalists.iter().any(|(_, old)| *old == motion) {
                return;
            }
            let cutoff = if finalists.len() == search.finalists { finalists.last().unwrap().0 }
                         else { max_score };
            let penalty = overhead(motion);
            if cutoff <= penalty {
                return;
            }
            let Some(error) = sampled_score(references, motion.lists, motion.vectors, cutoff - penalty) else { return; };
            let score = error + penalty;
            if score < cutoff {
                let at = finalists.partition_point(|row| row.0 <= score);
                finalists.insert(at, (score, motion));
                finalists.truncate(search.finalists);
            }
        };
        let mut nearest = [None; 2];
        for (list, extra) in self.extra_b.into_iter().enumerate() {
            let Some(extra) = extra else { continue; };
            let from = usize::from(if search.carry_selected { best.indices[list] } else { 0 });
            let seed = best.vectors[list].scale_distance(distances[list][from], distances[list][1]);
            let near = self.rank_dense_motion(extra, &probe, 2, search.radius, i32::MAX,
                                              [seed, Vector::ZERO, Vector::ZERO, Vector::ZERO,
                                               Vector::ZERO, Vector::ZERO], None);
            nearest[list] = near.first().copied().or(Some(Vector::ZERO));
            let mut indices = [0; 2];
            indices[list] = 1;
            let single_references = self.selected_b_references(primary, indices);
            let mut pair_indices = indices;
            if search.carry_selected {
                pair_indices[list ^ 1] = best.indices[list ^ 1];
            }
            let pair_references = self.selected_b_references(primary, pair_indices);
            for vector in [Vector::ZERO, seed].into_iter().chain(near) {
                let mut vectors = [Vector::ZERO; 2];
                vectors[list] = vector;
                rank(single_references, BMotion { lists: 1 << list, indices, vectors });
                vectors[list ^ 1] = best.vectors[list ^ 1];
                rank(pair_references, BMotion { lists: 3, indices: pair_indices, vectors });
            }
        }
        if search.carry_selected {
            if let [Some(left), Some(right)] = nearest {
                let indices = [1; 2];
                let references = self.selected_b_references(primary, indices);
                rank(references, BMotion { lists: 3, indices, vectors: [left, right] });
            }
        }
        for (_, motion) in finalists {
            mark_b_search(audit,motion,2);
            let refs = self.selected_b_references(primary, motion.indices);
            let base = winner.as_ref().unwrap_or(stationary);
            if let Some(candidate) = self.solve_b_motion(refs, position, side, q,
                base, motion, false, base.cost)
            {
                winner = Some(candidate);
            }
        }
        winner
    }
}

pub(super) fn b_split_finalists(side: usize) -> usize {
    if side < 16 || bsplit_options().0 & (1 << (side.ilog2() - 3)) == 0 {
        return 0;
    }
    crate::scoped_once!(usize, || crate::preset::tuning_var("R118_B_RD_SPLIT").ok()
        .and_then(|value| value.parse::<usize>().ok()).unwrap_or(0).min(3))
}

#[inline(always)]
pub(super) fn b_spatial_search() -> u8 {
    crate::preset::hot_tuning().b_spatial_search()
}

pub(super) fn b_joint_steps() -> &'static [i16] {
    static STEPS: std::sync::OnceLock<&[i16]> = std::sync::OnceLock::new();
    STEPS.get_or_init(|| match crate::preset::tuning_var("R118_B_JOINT").as_deref() {
        Ok("1") => &[2, 1],
        Ok("2") => &[4, 2, 1],
        _ => &[],
    })
}

pub(super) fn b_fixed_satd() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R118_FAST_SATD").as_deref() == Ok("1"))
}

#[inline(always)]
pub(super) fn b_prune_finalists() -> bool {
    crate::preset::hot_tuning().b_prune_finalists()
}

pub(super) fn skip_error_budgets() -> [i64; 4] {
    crate::scoped_once!([i64; 4], || {
        ["R108_SKIP_P", "R108_SKIP_B", "R108_COLOR", "R108_BIAS"].map(|name|
            crate::preset::tuning_var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(0))
    })
}

pub(super) fn b_skip_luma_budget(role: u8, fallback: i64) -> i64 {
    let budgets = (&crate::scoped_once!(Option<[i64; 3]>, || {
        let value = crate::preset::tuning_var("R403_B_SKIP_LUMA").ok()?;
        let mut fields = value.split(',');
        let mut budgets = [0; 3];
        for slot in &mut budgets {
            let value = fields.next()?.parse::<i64>().ok()?;
            if !(1..=1000).contains(&value) {
                return None;
            }
            *slot = value;
        }
        fields.next().is_none().then_some(budgets)
    }));
    match (role, budgets) {
        (2, Some(values)) => values[0],
        (4, Some(values)) => values[1],
        (8, Some(values)) => values[2],
        _ => fallback,
    }
}

pub(super) fn b_skip_chroma_caps(role: u8) -> Option<[i64; 2]> {
    let caps = (&crate::scoped_once!([Option<[i64; 2]>; 3], || {
        fn parse(value: &str) -> Option<[i64; 2]> {
            let (cb, cr) = value.split_once(',')?;
            let cap = |value: &str| value.parse::<i64>().ok()
                .filter(|value| (1..=10_000).contains(value));
            Some([cap(cb)?, cap(cr)?])
        }
        let shared = crate::preset::tuning_var("R400_B_SKIP_CHROMA_CAP").ok().and_then(|value| parse(&value));
        let mut caps = [shared; 3];
        if let Ok(setting) = crate::preset::tuning_var("R402_B_CHROMA_CAPS") {
            // Opening/low-delay anchors, retained B pictures, and disposable B pictures.
            for (cap, value) in caps.iter_mut().zip(setting.split(';')) {
                *cap = if value == "off" { None } else { parse(value).or(shared) };
            }
        }
        caps
    }));
    match role {
        2 => caps[0],
        4 => caps[1],
        8 => caps[2],
        _ => None,
    }
}

pub(super) fn b_skip_cb_first() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R402_B_CHECK_CB_FIRST").as_deref() == Ok("1"))
}

pub(super) fn b_early_skip_percent() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R118_B_EARLY_SKIP").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(0).clamp(0, 200))
}

pub(super) fn precheck_merge_plane<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, [x, y]: [usize; 2], references: [&[u8]; 2],
    filters: [Interpolation; 2], lists: u8, weight: i32, limit: i64,
    guard: Option<(SkipDistortion, bool)>,
) -> Option<(Vec<u8>, i64)> {
    #[cfg(r386_merge_rate)]
    if N >= 16 && use_merge_prefix()
        && filters.into_iter().enumerate().any(|(i, filter)| lists & (1 << i) != 0 && filter.is_fractional())
    {
        const TILE: usize = 8;
        let threshold = guard.map_or(limit, |(policy, chroma)| {
            let tile = if chroma { 4 } else { TILE };
            let tile_limit = (tile * tile) as i64 * policy.tile_milli[usize::from(chroma)] / 1000;
            policy.limit(limit, N, chroma).min(tile_limit * (TILE / tile).pow(2) as i64)
        });
        let prefix = predict_b_samples::<TILE>(|i| {
            filters[i].predict_internal(references[i], plane.stride)
        }, lists, weight);
        let mut error = 0;
        for (dy, row) in prefix.into_iter().enumerate() {
            for (dx, value) in row.into_iter().enumerate() {
                error += i64::from(plane.original(x + dx, y + dy) - value).pow(2);
            }
            if error > threshold { return None; }
        }
    }
    let prediction = predict_b_samples::<N>(|i| filters[i].predict_internal(&references[i], plane.stride), lists, weight);
    precheck_skip_samples(plane, [x, y], prediction, limit, 2, guard)
}

#[cfg(r386_merge_rate)]
pub(super) fn use_merge_prefix() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R386_SKIP_PREFIX").as_deref() == Ok("1"))
}

pub(super) fn precheck_skip_samples<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, [x, y]: [usize; 2], prediction: [[i32; N]; N], limit: i64, dc_divisor: i64,
    guard: Option<(SkipDistortion, bool)>,
) -> Option<(Vec<u8>, i64)> {
    let (error, dc) = if let Some((policy, chroma)) = guard {
        policy.measure(N, chroma, limit, |dx, dy| plane.original(x + dx, y + dy) - prediction[dy][dx])?
    } else {
        let mut error = 0i64;
        let mut dc = 0i64;
        if x + N <= plane.width && y + N <= plane.height {
            for (dy, line) in prediction.iter().enumerate() {
                let row = &plane.source[(y + dy) * plane.width + x..][..N];
                for (&orig, &sample) in row.iter().zip(line.iter()) {
                    let orig: i32 = orig.into();
                    let difference = i64::from(orig - sample);
                    dc += difference;
                    error += difference * difference;
                }
                if error > limit { return None; }
            }
        } else {
            for (dy, line) in prediction.iter().enumerate() {
                for (dx, sample) in line.iter().enumerate() {
                    let difference = i64::from(plane.original(x + dx, y + dy) - sample);
                    dc += difference;
                    error += difference * difference;
                }
                if error > limit { return None; }
            }
        }
        (error, dc)
    };
    if dc.abs() * dc_divisor > (N * N) as i64 { return None; }
    Some((prediction.into_iter().flatten().map(|sample| sample as u8).collect(), error))
}

#[inline]
pub(super) fn fixed_grid_satd(source: &[[i32; 8]; 8], step: usize, count: usize,
                   prediction: impl Fn(usize, usize) -> i32) -> u32 {
    let inset = step / 2;
    let tile = |row: usize, column: usize| {
        satd4_local(std::array::from_fn(|j| std::array::from_fn(|i| {
            let (y, x) = (row + j, column + i);
            source[y][x] - prediction(y * step + inset, x * step + inset).clamp(0, 255)
        })))
    };
    let first = tile(0, 0);
    if count == 8 { first + tile(0, 4) + tile(4, 0) + tile(4, 4) } else { first }
}

#[inline(always)]
pub(super) fn b_vector_bits(motion: BMotion, seed: Option<BMotion>) -> i64 {
    let mut sum = 0i64;
    if motion.uses(0) {
        let v = motion.vectors[0];
        if v != Vector::ZERO {
            let abs = v.estimated_bits();
            sum += match seed {
                Some(n) if n.uses(0) && n.indices[0] == motion.indices[0]
                    && n.vectors[0] != Vector::ZERO =>
                {
                    abs.min(v.estimated_difference_bits(n.vectors[0]))
                }
                _ => abs,
            };
        }
    }
    if motion.uses(1) {
        let v = motion.vectors[1];
        if v != Vector::ZERO {
            let abs = v.estimated_bits();
            sum += match seed {
                Some(n) if n.uses(1) && n.indices[1] == motion.indices[1]
                    && n.vectors[1] != Vector::ZERO =>
                {
                    abs.min(v.estimated_difference_bits(n.vectors[1]))
                }
                _ => abs,
            };
        }
    }
    sum
}

pub(super) type BMotionPredictors = [[[Option<Vector>; 2]; 2]; 2];

#[inline(always)]
pub(super) fn b_mvd_search() -> u8 {
    crate::preset::hot_tuning().b_mvd_search()
}

#[inline(always)]
pub(super) fn b_mvd_cost(motion: BMotion, predictors: &BMotionPredictors) -> i64 {
    let mut sum = 0i64;
    if motion.uses(0) {
        sum += BMotionNeighbours::difference_cost(
            motion.vectors[0],
            predictors[0][usize::from(motion.indices[0])],
        );
    }
    if motion.uses(1) {
        sum += BMotionNeighbours::difference_cost(
            motion.vectors[1],
            predictors[1][usize::from(motion.indices[1])],
        );
    }
    sum
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn b_skip_plane_limit(&self, limit: i64, side: usize, component: usize) -> i64 {
        match (component, self.b_skip_chroma_caps) {
            (1 | 2, Some(caps)) => limit.min((side * side) as i64 * caps[component - 1] / 1000),
            _ => limit,
        }
    }

    pub(super) fn try_b_merge_skip(&self, position: [usize; 2], side: usize, q: Quantization) -> Option<TemporalUnit> {
        let mut motions = self.b_spatial_merge(position, side)?.into_iter().take(self.b_merge_count)
            .filter(|&motion| motion != BMotion::COLOCATED);
        let first = motions.next()?;
        let original = self.test_b_merge_skip(position, side, q, first);
        #[cfg(r345_b_skip_pool)]
        {
            BSkipTrace::note(side, BSkipEvent::Early);
            if original.is_some() {
                BSkipTrace::note(side, BSkipEvent::EarlyWon);
            } else if self.b_skip_policy.second && let Some(second) = motions.next().filter(|&m| m != first) {
                BSkipTrace::note(side, BSkipEvent::Second);
                let alternative = self.test_b_merge_skip(position, side, q, second);
                if alternative.is_some() {
                    BSkipTrace::note(side, BSkipEvent::SecondWon);
                }
                return alternative;
            }
        }
        original
    }

    pub(super) fn test_b_merge_skip(&self, position: [usize; 2], side: usize, q: Quantization,
                         motion: BMotion) -> Option<TemporalUnit> {
        let [luma_budget, chroma_budget, _] = self.skip_error_budget;
        if luma_budget <= 0 || chroma_budget <= 0 { return None; }
        let references = self.selected_b_references(self.bi?, motion.indices);
        let [a, b] = motion.vectors;
        let filtered = [self.motion_filters(references[0], position, side, a)?,
                        self.motion_filters(references[1], position, side, b)?];
        let check = |component: usize| {
            let plane = &self.planes[component];
            let chroma = usize::from(component != 0);
            let side = side >> chroma;
            let position = position.map(|coordinate| coordinate >> chroma);
            let references = references.map(|reference| self.motion_reference(reference).planes[component].as_slice());
            let filters = filtered.map(|item| item[chroma]);
            let weight = if component == 0 { self.b_weight } else { 8 };
            let budget = if component == 0 { luma_budget } else { chroma_budget };
            let scale = i64::from(q.scale[component]);
            let limit = (side * side) as i64 * scale * scale * b_early_skip_percent() / (409_600 * budget);
            let limit = self.b_skip_plane_limit(limit, side, component);
            let guard = self.skip_distortion.map(|policy| (policy, chroma != 0));
            macro_rules! candidate {
                ($n:literal) => { precheck_merge_plane::<$n, _>(plane, position, references, filters, motion.lists, weight, limit, guard) };
            }
            match side { 4 => candidate!(4), 8 => candidate!(8), 16 => candidate!(16), 32 => candidate!(32), _ => None }
        };
        let early_cb = if self.b_skip_cb_first { Some(check(1)?) } else { None };
        let (luma, y) = check(0)?;
        let (cb, u) = match early_cb {
            Some(result) => result,
            None => check(1)?,
        };
        let (cr, v) = check(2)?;
        Some(TemporalUnit {
            b_rectangles: None,
            vector: a, older: false, future: b, lists: motion.lists, b_indices: motion.indices,
            blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
            partition: None, transform: None, samples: [luma, cb, cr], errors: [y, u, v],
            cost: y + u + v + q.lambda * self.b_signal_bits(position, side, motion),
        })
    }

    pub(super) fn b_spatial_merge(&self, [x, y]: [usize; 2], side: usize) -> Option<crate::heic::motion::BMergeCandidates> {
        if self.b_spatial.is_empty() {
            return None;
        }
        let luma = &self.planes[0];
        let limit = self.b_merge_count;
        let temporal = self.temporal_merge_candidate([x, y], side);
        Some(BMotion::merge_candidates(x, y, side, limit, self.bi_distance?, temporal, |px, py| {
            let (px, py) = (usize::try_from(px).ok()?, usize::try_from(py).ok()?);
            if px >= luma.stride || py >= luma.rows { return None; }
            self.b_spatial[self.index(px, py)]
        }))
    }

    pub(super) fn temporal_merge_candidate(&self, position: [usize; 2], side: usize) -> Option<BMotion> {
        let source = self.colocated_motion.filter(|source| source.search)?;
        source.block(position, [side; 2])?.merge(self.bi_distance?)
    }

    pub(super) fn b_predictors(&self, position: [usize; 2], side: usize) -> BMotionPredictors {
        let neighbours = BMotionNeighbours::new(position, side, |px, py| {
            let (px, py) = (usize::try_from(px).ok()?, usize::try_from(py).ok()?);
            let luma = &self.planes[0];
            if px >= luma.stride || py >= luma.rows || self.b_spatial.is_empty() { return None; }
            self.b_spatial[self.index(px, py)]
        });
        let distances = self.bi_distance.unwrap();
        std::array::from_fn(|list| std::array::from_fn(|index| {
            neighbours.predictors(distances, list, index)
        }))
    }

    pub(super) fn b_signal_model(&self, position: [usize; 2], side: usize) -> impl Fn(BMotion) -> i64 {
        let merge = self.b_spatial_merge(position, side);
        let predictors = (b_mvd_search() & 1 != 0).then(|| self.b_predictors(position, side));
        let limit = self.b_merge_count;
        move |motion| b_signal_bits_with_merge(motion, merge.as_ref(), predictors.as_ref(), limit)
    }

    pub(super) fn b_signal_bits(&self, position: [usize; 2], side: usize, motion: BMotion) -> i64 {
        self.b_signal_model(position, side)(motion)
    }
}

pub(super) fn b_signal_bits_with_merge(
    motion: BMotion, merge: Option<&crate::heic::motion::BMergeCandidates>, predictors: Option<&BMotionPredictors>, limit: usize,
) -> i64 {
    if let Some(index) = merge.and_then(|m| m[..limit].iter().position(|&candidate| candidate == motion)) {
        return 1 + index as i64 + i64::from(limit > 2 && index + 1 < limit);
    }
    let difference = predictors.map_or_else(
        || b_vector_bits(motion, merge.filter(|_| b_spatial_search() >= 2).map(|m| m[0])),
        |p| b_mvd_cost(motion, p),
    );
    5 + i64::from(motion.indices[0] + motion.indices[1]) + difference
}

#[cfg(test)]
#[test]
fn b_vector_bits_fast_zero_paths_match_reference() {
    let reference = |motion: BMotion, seed: Option<BMotion>| -> i64 {
        let mut sum = 0i64;
        for list in 0..2 {
            if motion.uses(list) {
                let v = motion.vectors[list];
                let abs = v.estimated_bits();
                sum += match seed {
                    Some(n) if n.uses(list) && n.indices[list] == motion.indices[list] => {
                        abs.min(v.estimated_difference_bits(n.vectors[list]))
                    }
                    _ => abs,
                };
            }
        }
        sum
    };
    let vectors = [
        Vector::ZERO,
        Vector { x: 1, y: 0 },
        Vector { x: -4, y: 7 },
        Vector { x: 19, y: -23 },
    ];
    for lists in 1u8..=3 {
        for &a in &vectors {
            for &b in &vectors {
                let motion = BMotion { lists, indices: [0, 1], vectors: [a, b] };
                assert_eq!(b_vector_bits(motion, None), reference(motion, None));
                for seed_lists in 1u8..=3 {
                    for &sa in &vectors {
                        for &sb in &vectors {
                            let seed = Some(BMotion { lists: seed_lists, indices: [0, 0], vectors: [sa, sb] });
                            assert_eq!(b_vector_bits(motion, seed), reference(motion, seed));
                        }
                    }
                }
            }
        }
    }
}
