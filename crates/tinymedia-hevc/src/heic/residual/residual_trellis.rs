use super::*;

#[derive(Clone, Copy)]
pub(super) struct ResidualPath {
    pub(super) contexts: ResidualContexts,
    pub(super) range: u16,
    pub(super) greater: usize,
    pub(super) coded: u64,
    pub(super) started: bool,
    pub(super) score: i64,
    pub(super) rate: i64,
    pub(super) error: i64,
    pub(super) choices: [u8; 64],
}

#[derive(Clone, Copy)]
pub(super) struct GroupChoice {
    pub(super) levels: [i32; 16],
    pub(super) mask: u16,
    pub(super) error: i64,
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct LiveTrellis {
    pub(super) width: usize,
    pub(super) tails: usize,
    pub(super) sparse_limit: u32,
    pub(super) allow_empty: bool,
    pub(super) error_budget: Option<i64>,
}

impl LiveTrellis {
    pub(in crate::heic) fn chroma() -> Self {
        Self { width: 2, tails: 2, sparse_limit: 6, allow_empty: false, error_budget: None }
    }

    pub(in crate::heic) fn still() -> Self {
        Self { width: 3, tails: 2, sparse_limit: 8, allow_empty: true, error_budget: None }
    }

    pub fn setting() -> Option<Self> {
        crate::scoped_once!(Option<LiveTrellis>, || {
            let raw = crate::preset::tuning_var("R233_TRELLIS").ok()?;
            let mut values = raw.split(',');
            Some(Self {
                width: values.next()?.parse::<usize>().ok()?.clamp(1, 4),
                tails: values.next()?.parse::<usize>().ok()?.min(3),
                sparse_limit: values.next()?.parse::<u32>().ok()?.min(12),
                allow_empty: values.next() == Some("empty"),
                error_budget: None,
            })
        })
    }

    pub(in crate::heic) fn with_error_budget(mut self, per_sample_q10: i64) -> Self {
        self.error_budget = Some(per_sample_q10);
        self
    }
}

impl ResidualGroupSearch {
    /// Keep several feasible coding paths through the coefficient groups.
    /// Each path carries its significance neighbours and coding state.
    pub fn trellis<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        base_step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        width: usize,
    ) -> Option<[[i32; N]; N]> {
        self.trellis_paths(transformed, baseline, base_step, scaling, scan, width, None)
    }

    pub fn live_trellis<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        base_step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        policy: LiveTrellis,
    ) -> Option<[[i32; N]; N]> {
        self.trellis_paths(transformed, baseline, base_step, scaling, scan, policy.width, Some(policy))
    }

    pub(super) fn trellis_paths<const N: usize>(
        &self,
        transformed: &[[i64; N]; N],
        baseline: &[[i32; N]; N],
        base_step: i64,
        scaling: crate::heic::transform::ScalingList,
        scan: Scan,
        width: usize,
        live: Option<LiveTrellis>,
    ) -> Option<[[i32; N]; N]> {
        let points = scan.points();
        let sides = N / 4;
        let order = scan.groups(sides);
        let last_group = order.iter().rposition(|&(x, y)| {
            baseline[4 * y..4 * y + 4]
                .iter()
                .any(|row| row[4 * x..4 * x + 4] != [0; 4])
        })?;
        let unit = (4096 * N as i64).pow(2);
        let price = (self.lambda * self.strength / 100).max(1);
        let budget = live.and_then(|policy| policy.error_budget)
            .map(|per_sample_q10| per_sample_q10 * (N * N) as i64 / 4);
        let mut error_floor = [0; 64];
        if budget.is_some() {
            // A preceding group can recover some error by rounding closer
            // to the source. Its unconstrained minimum is a lower bound.
            for (index, &(gx, gy)) in order[..last_group].iter().enumerate() {
                let change = points.into_iter().map(|(x, y)| {
                    let [x, y] = [4 * gx + x, 4 * gy + y];
                    let target = transformed[y][x];
                    let step = base_step * i64::from(scaling.factor::<N>(x, y)) / 16;
                    let nearest = ((target.abs() + step / 2) / step) as i32 * target.signum() as i32;
                    let coefficient = (target, step);
                    level_error(nearest, coefficient) - level_error(baseline[y][x], coefficient)
                }).sum::<i64>() / (unit / 256);
                error_floor[index + 1] = error_floor[index] + change;
            }
        }
        let mut path = vec![ResidualPath {
            contexts: self.contexts,
            range: self.range,
            greater: 1,
            coded: 0,
            started: false,
            score: 0,
            rate: 0,
            error: 0,
            choices: [0; 64],
        }];
        let mut next = Vec::with_capacity(width + 2);
        let mut trials = Vec::with_capacity(last_group + 1);
        for index in (0..=last_group).rev() {
            let (gx, gy) = order[index];
            let before = points.map(|(x, y)| baseline[4 * gy + y][4 * gx + x]);
            let values = points.map(|(x, y)| {
                let [x, y] = [4 * gx + x, 4 * gy + y];
                (
                    transformed[y][x],
                    base_step * i64::from(scaling.factor::<N>(x, y)) / 16,
                )
            });
            let original_error = group_error(&before, &values);
            let make = |levels| GroupChoice {
                levels,
                mask: scan_mask(&levels),
                error: (group_error(&levels, &values) - original_error) / (unit / 256),
            };
            let mut options = [make(before); 9];
            let mut count = 1;
            if before != [0; 16] {
                let limits = (usize::from(index == 0), None);
                let repair = |mut levels, weight| {
                    if self.contexts.hide_signs && !group_sign_valid(&levels) {
                        repair_group_sign(&mut levels, &values, limits, weight);
                    }
                    levels
                };
                let mut add = |levels| {
                    if !options[..count].iter().any(|r| r.levels == levels)
                        && (!self.contexts.hide_signs || group_sign_valid(&levels))
                    {
                        options[count] = make(levels);
                        count += 1;
                    }
                };
                if index != 0 || live.is_some_and(|policy| policy.allow_empty) {
                    add([0; 16]);
                }
                let weights = [60, 110, 190].map(|percent| price * unit / 100 * percent);
                let trials = if cfg!(r171_group_projection) {
                    fit_group_variants(&before, &values, limits, weights)
                } else {
                    weights.map(|weight| fit_group(&before, &values, limits, weight))
                };
                for (levels, weight) in trials.into_iter().zip(weights) {
                    add(repair(levels, weight));
                }
                if let Some(policy) = live {
                    let mut suffix = before;
                    let mut mask = scan_mask(&before) & (u16::MAX << limits.0);
                    for _ in 0..policy.tails {
                        if mask == 0 { break; }
                        let end = 15 - mask.leading_zeros() as usize;
                        mask ^= 1 << end;
                        if level_error(0, values[end]) - level_error(before[end], values[end]) > 16 * price * unit {
                            break;
                        }
                        suffix[end] = 0;
                        add(repair(suffix, price * unit));
                    }
                    let active = scan_mask(&before).count_ones();
                    let seed = &path[0];
                    if seed.started && active <= policy.sparse_limit {
                        let position = gy * sides + gx;
                        let group = CoefficientGroup {
                            index,
                            last: None,
                            neighbors: (
                                gx + 1 < sides && seed.coded & (1 << (position + 1)) != 0,
                                gy + 1 < sides && seed.coded & (1 << (position + sides)) != 0,
                            ),
                            luma: self.luma,
                            scan,
                        };
                        let cost = |levels: &[i32; 16]| {
                            let mut contexts = seed.contexts;
                            let mut coder = Cabac::counter(seed.range);
                            contexts.write_group::<N, true>(&mut coder, levels, scan_mask(levels),
                                                            group, seed.greater);
                            coder.bits_q8(seed.range)
                        };
                        add(fit_with_group_context(before, &values, limits, price * unit,
                                                   self.contexts.hide_signs, 1, cost));
                    }
                }
            }
            let mut lowest_error: Option<ResidualPath> = None;
            for prefix in &path {
                for (choice, &option) in options[..count].iter().enumerate() {
                    let error = prefix.error + option.error;
                    if budget.is_some_and(|limit| error + error_floor[index] > limit) {
                        continue;
                    }
                    let mut contexts = prefix.contexts;
                    let mut cabac = Cabac::counter(prefix.range);
                    let mut coded = prefix.coded;
                    let mut greater = prefix.greater;
                    let mut started = prefix.started;
                    if started || option.mask != 0 {
                        let last = (!started).then(|| {
                            let i = (15 - option.mask.leading_zeros()) as usize;
                            let (x, y) = points[i];
                            let coords = [4 * gx + x, 4 * gy + y];
                            let coords = if scan == Scan::Vertical {
                                [coords[1], coords[0]]
                            } else {
                                coords
                            };
                            contexts.write_prefix::<N, true>(&mut cabac, self.luma, None, coords);
                            i
                        });
                        let position = gy * sides + gx;
                        let group = CoefficientGroup {
                            index,
                            last,
                            neighbors: (
                                gx + 1 < sides && coded & (1 << (position + 1)) != 0,
                                gy + 1 < sides && coded & (1 << (position + sides)) != 0,
                            ),
                            luma: self.luma,
                            scan,
                        };
                        let (state, active) = contexts.write_group::<N, true>(
                            &mut cabac,
                            &option.levels,
                            option.mask,
                            group,
                            greater,
                        );
                        greater = state;
                        coded |= u64::from(active) << position;
                        started = true;
                    }
                    if index == 0 && !started && live.is_some_and(|policy| budget.is_some() && !policy.allow_empty) {
                        continue;
                    }
                    let group_rate = cabac.bits_q8(prefix.range);
                    let rate = prefix.rate + group_rate;
                    let score = prefix.score + option.error + price * group_rate;
                    let rank = |rate, error, score| {
                        if index == 0 && budget.is_some() { (rate, error) } else { (score, 0) }
                    };
                    let key = rank(rate, error, score);
                    let at = next.partition_point(|entry: &ResidualPath| rank(entry.rate, entry.error, entry.score) <= key);
                    let reserve = budget.is_some() && index != 0 && lowest_error.as_ref().is_none_or(|old|
                        (error, rate) < (old.error, old.rate));
                    if at >= width && !reserve {
                        continue;
                    }
                    let mut choices = prefix.choices;
                    choices[index] = choice as u8;
                    let candidate = ResidualPath {
                        contexts, range: cabac.range(), greater, coded, started, score, rate, error, choices,
                    };
                    if at < width {
                        next.insert(at, candidate);
                        next.truncate(width);
                    }
                    if reserve {
                        lowest_error = Some(candidate);
                    }
                }
            }
            if let Some(candidate) = lowest_error
                && !next.iter().any(|entry| entry.choices == candidate.choices)
            {
                next.push(candidate);
            }
            if next.is_empty() {
                return None;
            }
            trials.push(options);
            std::mem::swap(&mut path, &mut next);
            next.clear();
        }
        let best = path.iter().find(|p| p.started || live.is_some_and(|p| p.allow_empty))?;
        let mut levels = *baseline;
        for (index, &(gx, gy)) in order[..=last_group].iter().enumerate() {
            let options = &trials[last_group - index];
            let chosen = options[usize::from(best.choices[index])];
            for ((x, y), value) in points.into_iter().zip(chosen.levels) {
                levels[4 * gy + y][4 * gx + x] = value;
            }
        }
        (levels != *baseline).then_some(levels)
    }
}

#[cfg(test)]
#[test]
fn trellis_can_move_the_last_group_with_valid_signs() {
    let mut baseline = [[0; 8]; 8];
    baseline[0][0] = 9;
    baseline[7][7] = 1;
    let step = 32_768;
    let truth = [[0i64; 8]; 8];
    let search = ResidualGroupSearch {
        contexts: ResidualContexts::new(22, true, true),
        range: 371,
        luma: true,
        strength: 100,
        lambda: 40,
    };
    let levels = search
        .trellis(
            &truth,
            &baseline,
            step,
            crate::heic::transform::ScalingList::FLAT,
            Scan::Diagonal,
            2,
        )
        .unwrap();
    assert_eq!(levels[0][0], 9);
    assert_eq!(levels[7][7], 0);
    let bits = |levels| {
        let mut context = search.contexts;
        let mut counter = Cabac::counter(search.range);
        context.write_block(&mut counter, levels, true, Scan::Diagonal, None, false);
        counter.bits_q8(search.range)
    };
    assert!(bits(&levels) < bits(&baseline));
}

#[cfg(all(test, r293_residual_frontier))]
#[test]
fn zero_residual_error_budget_rejects_a_cheaper_damaging_tail() {
    let mut baseline = [[0; 8]; 8];
    baseline[0][0] = 9;
    baseline[7][7] = 1;
    let step = 32_768;
    let truth = baseline.map(|row| row.map(|level| i64::from(level) * step));
    let search = ResidualGroupSearch {
        contexts: ResidualContexts::new(22, true, true),
        range: 371,
        luma: true,
        strength: 100,
        lambda: 100,
    };
    let trial = |policy| search.live_trellis(
        &truth, &baseline, step, crate::heic::transform::ScalingList::FLAT, Scan::Diagonal, policy,
    );
    let policy = LiveTrellis::chroma();
    assert_eq!(trial(policy).unwrap()[7][7], 0);
    assert_eq!(trial(policy.with_error_budget(0)), None);
}
