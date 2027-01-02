use super::*;

pub(in crate::heic) struct ResidualGroupSearch {
    pub contexts: ResidualContexts,
    pub range: u16,
    pub luma: bool,
    pub strength: i64,
    pub lambda: i64,
}

impl ResidualGroupSearch {
    pub fn refine<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
    ) -> Option<[[i32; N]; N]> {
        self.search(transformed, baseline, step, scaling, scan, false, 0)
    }

    pub fn fit_groups_and_tail<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
    ) -> Option<[[i32; N]; N]> {
        let price = (self.lambda * self.strength / 100).max(1);
        let distortion_unit = (4096 * N as i64).pow(2) / 256;
        let cost = |levels: &[[i32; N]; N]| {
            let delta = levels.iter().zip(baseline).zip(transformed).enumerate()
                .flat_map(|(y, ((row, before), target))| {
                    row.iter().zip(before).zip(target).enumerate()
                        .filter_map(move |(x, ((&new, &old), &value))| {
                            (new != old).then(|| {
                                let q = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                                (level_error(new, (value, q)) - level_error(old, (value, q)))
                                    / distortion_unit
                            })
                        })
                }).sum::<i64>();
            let mut contexts = self.contexts;
            let mut coder = Cabac::counter(self.range);
            contexts.write_block(&mut coder, levels, self.luma, scan, None, false);
            delta + price * coder.bits_q8(self.range)
        };
        let fitted = self.fit_levels(transformed, baseline, step, scaling, scan);
        let start = fitted.as_ref().unwrap_or(baseline);
        let mut best_cost = cost(baseline);
        let mut best = None;
        let mut offer = |levels: &[[i32; N]; N]| {
            let score = cost(levels);
            if score < best_cost {
                best_cost = score;
                best = Some(*levels);
            }
        };
        if let Some(levels) = &fitted {
            offer(levels);
        }
        self.trim_tail(transformed, start, step, scaling, scan, 8, offer);
        best
    }

    pub fn fit_levels<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
    ) -> Option<[[i32; N]; N]> {
        self.search(transformed, baseline, step, scaling, scan, true, 0)
    }

    pub fn fit_levels_with_context<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        passes: usize,
    ) -> Option<[[i32; N]; N]> {
        self.search(transformed, baseline, step, scaling, scan, true, passes)
    }

    pub fn trim_tail<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        candidate_count: usize,
        mut offer: impl FnMut(&[[i32; N]; N]),
    ) {
        let points = scan.points();
        let mut levels = *baseline;
        let mut remaining = levels.iter().flatten().filter(|&&level| level != 0).count();
        let weight = (self.lambda * self.strength / 100).max(1) * (4096 * N as i64).pow(2);
        let mut removed = 0;
        for &(gx, gy) in scan.groups(N / 4).iter().rev() {
            let mut group = points.map(|(x, y)| baseline[4 * gy + y][4 * gx + x]);
            if group == [0; 16] {
                continue;
            }
            let coefficients = points.map(|(x, y)| {
                let [x, y] = [4 * gx + x, 4 * gy + y];
                (transformed[y][x], step * i64::from(scaling.factor::<N>(x, y)) / 16)
            });
            let start = usize::from(gx + gy == 0);
            for i in (start..16).rev() {
                if group[i] == 0 {
                    continue;
                }
                if remaining <= 1 || level_error(0, coefficients[i]) - level_error(group[i], coefficients[i]) > 24 * weight {
                    return;
                }
                remaining -= 1;
                removed += 1;
                group[i] = 0;
                let mut trial = group;
                if self.contexts.hide_signs && !group_sign_valid(&trial) {
                    repair_group_sign(&mut trial, &coefficients, (start, None), weight);
                }
                if !self.contexts.hide_signs || group_sign_valid(&trial) {
                    for ((x, y), level) in points.into_iter().zip(trial) {
                        levels[4 * gy + y][4 * gx + x] = level;
                    }
                    offer(&levels);
                }
                if removed == candidate_count {
                    return;
                }
            }
            for (x, y) in points {
                levels[4 * gy + y][4 * gx + x] = 0;
            }
        }
    }

    pub(super) fn search<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        fit_levels: bool,
        live_passes: usize,
    ) -> Option<[[i32; N]; N]> {
        let mut contexts = self.contexts;
        let points = scan.points();
        let groups = N / 4;
        let order = scan.groups(groups);
        let read = |gx: usize, gy: usize| points.map(|(x, y)| baseline[4 * gy + y][4 * gx + x]);
        let last_group = order.iter().rposition(|&(x, y)| {
            baseline[4*y..4*y+4].iter().any(|row| row[4*x..4*x+4] != [0; 4])
        })?;
        let (gx, gy) = order[last_group];
        let end = read(gx, gy).iter().rposition(|&level| level != 0).unwrap();
        let (x, y) = points[end];
        let last = [x + 4 * gx, y + 4 * gy];
        let mut prefix = Cabac::counter(self.range);
        contexts.write_prefix::<N, true>(&mut prefix, self.luma, None, last);
        let mut range = prefix.range();
        let weight = (self.lambda * self.strength / 100).max(1) * (4096 * N as i64).pow(2);
        let mut levels = *baseline;
        let mut coded = [[false; 8]; 8];
        let mut greater = 1;
        let mut changed = false;
        for index in (0..=last_group).rev() {
            let (gx, gy) = order[index];
            let before = read(gx, gy);
            let group = CoefficientGroup {
                index,
                last: (index == last_group).then_some(end),
                neighbors: (gx + 1 < groups && coded[gy][gx + 1],
                            gy + 1 < groups && coded[gy + 1][gx]),
                luma: self.luma,
                scan,
            };
            let count = |levels: &[i32; 16]| {
                let mut ctx = contexts;
                let mut bits = Cabac::counter(range);
                let state = ctx.write_group::<N, true>(&mut bits, levels, scan_mask(levels), group, greater);
                (bits.rounded_bits(range), ctx, bits.range(), state)
            };
            let original = count(&before);
            let mut best = before;
            let mut next = original;
            let mut gain = 0;
            let mut offer = |trial: [i32; 16], distortion: i64| {
                if contexts.hide_signs && !group_sign_valid(&trial) {
                    return;
                }
                let r = count(&trial);
                let saved = original.0 - r.0;
                let improvement = weight * saved - distortion;
                if (fit_levels || saved > 0) && improvement > gain {
                    gain = improvement;
                    best = trial;
                    next = r;
                }
            };
            let mut shortlist = [(i64::MAX, 0); 3];
            let mut clear_cost = 0;
            for (i, (x, y)) in points.into_iter().enumerate() {
                let level = before[i];
                if level == 0 || index == 0 && x + y == 0 { continue; }
                let [x, y] = [4 * gx + x, 4 * gy + y];
                let step = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                let target = transformed[y][x];
                let error = target - i64::from(level) * step;
                clear_cost += target.pow(2) - error.pow(2);
                if group.last == Some(i) && level.abs() == 1 { continue; }
                let lowered = error + i64::from(level.signum()) * step;
                let extra = lowered.pow(2) - error.pow(2);
                if extra < weight * 6 {
                    if let Some(at) = shortlist.iter().position(|&(cost, _)| extra < cost) {
                        shortlist.copy_within(at..2, at + 1);
                        shortlist[at] = (extra, i);
                    }
                }
            }
            if before != [0; 16] && index != 0 && group.last.is_none() && clear_cost < weight * 24 {
                offer([0; 16], clear_cost);
            }
            if fit_levels && before != [0; 16] {
                let coefficients = points.map(|(x, y)| {
                    let [x, y] = [4 * gx + x, 4 * gy + y];
                    (transformed[y][x], step * i64::from(scaling.factor::<N>(x, y)) / 16)
                });
                let limits = (usize::from(index == 0), group.last);
                let prior_error = group_error(&before, &coefficients);
                let mut previous = before;
                let weights = [50, 100, 175].map(|percent| weight * percent / 100);
                let trials = if cfg!(r171_group_projection) {
                    fit_group_variants(&before, &coefficients, limits, weights)
                } else {
                    weights.map(|weight| fit_group(&before, &coefficients, limits, weight))
                };
                for (mut trial, weight) in trials.into_iter().zip(weights) {
                    if contexts.hide_signs && !group_sign_valid(&trial) {
                        repair_group_sign(&mut trial, &coefficients, limits, weight);
                    }
                    if trial != before && trial != previous {
                        offer(trial, group_error(&trial, &coefficients) - prior_error);
                        previous = trial;
                    }
                }
                if live_passes != 0 {
                    let live = fit_with_group_context(
                        before, &coefficients, limits, weight, contexts.hide_signs,
                        live_passes, |levels| {
                            let mut state = contexts;
                            let mut coder = Cabac::counter(range);
                            state.write_group::<N, true>(
                                &mut coder, levels, scan_mask(levels), group, greater,
                            );
                            coder.bits_q8(range)
                        },
                    );
                    if live != before {
                        offer(live, group_error(&live, &coefficients) - prior_error);
                    }
                }
            } else {
                for (slot, &(cost, i)) in shortlist.iter().enumerate() {
                    if cost == i64::MAX { break; }
                    let mut trial = before;
                    trial[i] -= trial[i].signum();
                    offer(trial, cost);
                    for &(extra, j) in &shortlist[slot+1..] {
                        if extra == i64::MAX { break; }
                        let mut pair = trial;
                        pair[j] -= pair[j].signum();
                        offer(pair, cost + extra);
                    }
                }
            }
            if best != before {
                changed = true;
                for ((x, y), level) in points.into_iter().zip(best) {
                    levels[4 * gy + y][4 * gx + x] = level;
                }
            }
            let (_, state, new_range, (next_greater, active)) = next;
            contexts = state;
            range = new_range;
            greater = next_greater;
            coded[gy][gx] = active;
        }
        changed.then_some(levels)
    }
}

pub(super) fn fit_with_group_context(
    mut levels: [i32; 16],
    coefficients: &[(i64, i64); 16],
    limits: (usize, Option<usize>),
    weight: i64,
    hide_signs: bool,
    passes: usize,
    count: impl Fn(&[i32; 16]) -> i64,
) -> [i32; 16] {
    // Compare each proposed change with the same arithmetic state,
    // including the significance and magnitude context transitions.
    let score = |trial: &[i32; 16]| {
        i128::from(group_error(trial, coefficients)) * 256 + i128::from(weight) * i128::from(count(trial))
    };
    let mut incumbent = score(&levels);
    for _ in 0..passes {
        let mut winner = levels;
        for i in limits.0..limits.1.map_or(16, |last| last + 1) {
            let coefficient @ (target, step) = coefficients[i];
            let nearest = ((target.abs() + step / 2) / step) as i32 * target.signum() as i32;
            let old = levels[i];
            let proposed = [0, old - old.signum(), nearest];
            for (j, alternative) in proposed.into_iter().enumerate() {
                if alternative == old || proposed[..j].contains(&alternative)
                    || alternative == 0 && limits.1 == Some(i)
                    || level_error(alternative, coefficient) - level_error(old, coefficient) > 8 * weight
                {
                    continue;
                }
                let mut trial = levels;
                trial[i] = alternative;
                if hide_signs && !group_sign_valid(&trial) {
                    repair_group_sign(&mut trial, coefficients, limits, weight);
                    if trial[i] != alternative || !group_sign_valid(&trial) {
                        continue;
                    }
                }
                let cost = score(&trial);
                if cost < incumbent {
                    incumbent = cost;
                    winner = trial;
                }
            }
        }
        if winner == levels {
            break;
        }
        levels = winner;
    }
    levels
}

pub(super) fn level_error(level: i32, (target, step): (i64, i64)) -> i64 {
    (target - i64::from(level) * step).pow(2)
}

pub(super) fn group_error(levels: &[i32; 16], coefficients: &[(i64, i64); 16]) -> i64 {
    levels.iter().zip(coefficients).map(|(&level, &coefficient)| {
        level_error(level, coefficient)
    }).sum()
}

pub(super) fn level_cost(level: i32, coefficient: (i64, i64), weight: i64) -> i64 {
    level_error(level, coefficient) + weight * level_bits(level)
}

pub(super) fn level_bits(level: i32) -> i64 {
    i64::from(level.unsigned_abs().checked_ilog2().map_or(0, |extra| 2 + extra))
}

pub(super) fn fit_group_variants<const M: usize>(
    before: &[i32; 16],
    coefficients: &[(i64, i64); 16],
    (start, last): (usize, Option<usize>),
    weights: [i64; M],
) -> [[i32; 16]; M] {
    let mut variants = [*before; M];
    for i in start..last.map_or(16, |end| end + 1) {
        let coefficient @ (target, step) = coefficients[i];
        let magnitude = ((target.abs() + step / 2) / step) as i32;
        let sign = if target < 0 { -1 } else { 1 };
        let (error, bits) = (level_error(before[i], coefficient), level_bits(before[i]));
        let mut best = weights.map(|weight| error + weight * bits);
        for level in [0, magnitude * sign, magnitude.saturating_sub(1).max(0) * sign] {
            if level == 0 && last == Some(i) {
                continue;
            }
            let (error, bits) = (level_error(level, coefficient), level_bits(level));
            for (index, weight) in weights.into_iter().enumerate() {
                let cost = error + weight * bits;
                if cost < best[index] {
                    best[index] = cost;
                    variants[index][i] = level;
                }
            }
        }
    }
    variants
}

pub(super) fn fit_group(
    before: &[i32; 16],
    coefficients: &[(i64, i64); 16],
    (start, last): (usize, Option<usize>),
    weight: i64,
) -> [i32; 16] {
    std::array::from_fn(|i| {
        if i < start || last.is_some_and(|end| i > end) {
            return before[i];
        }
        let (target, step) = coefficients[i];
        let magnitude = ((target.abs() + step / 2) / step) as i32;
        let sign = if target < 0 { -1 } else { 1 };
        let mut best = before[i];
        let mut cost = level_cost(best, coefficients[i], weight);
        for trial in [0, magnitude * sign, magnitude.saturating_sub(1).max(0) * sign] {
            if trial == 0 && last == Some(i) {
                continue;
            }
            let next = level_cost(trial, coefficients[i], weight);
            if next < cost {
                best = trial;
                cost = next;
            }
        }
        best
    })
}

pub(super) fn repair_group_sign(
    levels: &mut [i32; 16],
    coefficients: &[(i64, i64); 16],
    (start, last): (usize, Option<usize>),
    weight: i64,
) {
    let mut best: Option<(i64, usize, i32)> = None;
    for i in start..last.map_or(16, |end| end + 1) {
        let old = levels[i];
        if old == 0 {
            continue;
        }
        for trial in [old - old.signum(), old + old.signum()] {
            if trial == 0 && last == Some(i) {
                continue;
            }
            levels[i] = trial;
            let cost = level_cost(trial, coefficients[i], weight) - level_cost(old, coefficients[i], weight);
            if best.is_none_or(|(lowest, ..)| cost < lowest) && group_sign_valid(levels) {
                best = Some((cost, i, trial));
            }
        }
        levels[i] = old;
    }
    if let Some((_, i, trial)) = best {
        levels[i] = trial;
    }
}

pub(super) fn group_sign_valid(levels: &[i32; 16]) -> bool {
    let Some((first, _)) = sign_span(levels) else { return true; };
    let parity = levels.iter().fold(0, |parity, &level| parity ^ level) & 1;
    parity == i32::from(levels[first] < 0)
}

#[cfg(test)]
mod residual_group_search_tests {
    use super::*;

    #[test]
    fn shared_projection_keeps_level_ties_and_scan_limits() {
        for group in 0..64 {
            let coefficients = std::array::from_fn(|i| {
                let step = 128 + ((i * 19 + group * 7) % 16) as i64 * 32;
                let target = ((i * 43 + group * 17) % 2049) as i64 - 1024;
                (target, step)
            });
            let before = coefficients.map(|(target, step)| (target / step) as i32);
            let weights = [0, 16_384, 130_560];
            for limits in [(0, None), (1, Some(group % 16)), (1, None)] {
                let baseline = weights.map(|weight| fit_group(&before, &coefficients, limits, weight));
                assert_eq!(fit_group_variants(&before, &coefficients, limits, weights), baseline);
            }
        }
    }

    #[test]
    fn trims_the_scan_end_without_changing_the_dc_or_inferred_sign() {
        let scan = Scan::Diagonal;
        let points = scan.points();
        let mut original = [[0; 8]; 8];
        original[0][0] = 7;
        for (index, level) in [(0, -2), (2, 1), (7, 1), (14, 1)] {
            let (x, y) = points[index];
            original[4 + y][4 + x] = level;
        }
        let step = 32_768;
        let target = original.map(|row| row.map(|level| i64::from(level) * step));
        let search = ResidualGroupSearch {
            contexts: ResidualContexts::new(24, true, true),
            range: 384, luma: true, strength: 100, lambda: 64,
        };
        let mut offers = 0;
        search.trim_tail(&target, &original, step, crate::heic::transform::ScalingList::FLAT, scan, 3, |trial| {
            offers += 1;
            assert_eq!(trial[0][0], 7);
            let group = points.map(|(x, y)| trial[4 + y][4 + x]);
            assert_eq!(group[14], 0);
            assert!(group_sign_valid(&group));
        });
        assert_eq!(offers, 3);
    }

    #[test]
    fn clears_an_intermediate_group_without_moving_the_last_coefficient() {
        let mut baseline = [[0; 16]; 16];
        baseline[0][0] = 5;
        baseline[0][4] = -1;
        baseline[12][12] = 1;
        let step = 32768;
        let mut target = baseline.map(|row| row.map(|level| i64::from(level) * step));
        target[0][4] = 0;
        let start = ResidualContexts::new(22, true, true);
        let search = ResidualGroupSearch {
            contexts: start, range: 384, luma: true, strength: 100, lambda: 8,
        };
        let levels = search.refine(&target, &baseline, step,
            crate::heic::transform::ScalingList::FLAT, Scan::Diagonal).unwrap();
        assert_eq!(levels[0][0], 5);
        assert_eq!(levels[0][4], 0);
        assert_eq!(levels[12][12], 1);
        let bits = |levels: &[[i32; 16]; 16]| {
            let mut contexts = start;
            let mut counter = Cabac::counter(384);
            contexts.write_block(&mut counter, levels, true, Scan::Diagonal, None, false);
            counter.rounded_bits(384)
        };
        assert!(bits(&levels) < bits(&baseline));
    }
}
