use super::*;

#[derive(Clone, Copy)]
pub(super) struct LocalExactMotion {
    pub(super) radius: i16,
    pub(super) full_integer: bool,
    pub(super) finalists: usize,
    pub(super) rate_percent: i64,
    pub(super) minimum_mse_milli: i64,
    pub(super) loss_milli: i64,
    pub(super) dc_discount: i64,
    pub(super) shadow: bool,
    pub(super) trace: bool,
}

impl LocalExactMotion {
    pub(super) fn for_picture(role: u8, span: u32) -> Option<Self> {
        type Settings = (u8, [u32; 2], LocalExactMotion);
        let (roles, [first, last], policy) = (crate::scoped_once!(Option<Settings>, || {
            let value = crate::preset::tuning_var("R237_LOCAL_MOTION").ok()?;
            let mut parts = value.split(',');
            let roles = parts.next()?.parse::<u8>().ok()? & 14;
            let first = parts.next()?.parse::<u32>().ok()?;
            let last = parts.next()?.parse::<u32>().ok()?;
            let full_integer = parts.next()? == "full";
            let mut number = |min, max| parts.next()?.parse::<i64>().ok().map(|value| value.clamp(min, max));
            Some((roles, [first, last], Self {
                full_integer,
                radius: number(1, 8)? as i16,
                finalists: number(1, 4)? as usize,
                rate_percent: number(0, 200)?,
                minimum_mse_milli: number(0, 128_000)?,
                loss_milli: number(0, 1000)?,
                dc_discount: number(0, 100)?,
                shadow: crate::preset::tuning_var_os("R237_LOCAL_SHADOW").is_some(),
                trace: crate::preset::tuning_var_os("R237_LOCAL_TRACE").is_some(),
            }))
        }))?;
        (roles & role != 0 && (first..=last).contains(&span)).then_some(policy)
    }
}

pub(super) fn local_motion_picture_allowed(poc: u8) -> bool {
    (&crate::scoped_once!(Option<Vec<u8>>, || crate::preset::tuning_var("R237_LOCAL_PICTURES").ok().map(|fields| {
        fields.split(',').map(|poc| poc.parse().expect("motion picture position")).collect()
    }))).as_ref().is_none_or(|positions| positions.contains(&poc))
}

#[inline]
pub(super) fn exact_motion_error<const N: usize>(
    source: &[[i32; N]; N], first: &[[i32; N]; N], second: &[[i32; N]; N], lists: u8,
    dc_percent: i64,
) -> [i64; 2] {
    let mut squared = 0i64;
    let mut bias = 0i64;
    for ((target, a), b) in source.iter().zip(first).zip(second) {
        let mut row_square = 0i32;
        let mut row_bias = 0i32;
        for ((&target, &a), &b) in target.iter().zip(a).zip(b) {
            let weighted = match lists {
                1 => (a + 32) >> 6,
                2 => (b + 32) >> 6,
                _ => (a + b + 64) >> 7,
            };
            let error = target - weighted.clamp(0, 255);
            row_square += error * error;
            row_bias += error;
        }
        squared += i64::from(row_square);
        bias += i64::from(row_bias);
    }
    [squared - bias * bias * dc_percent / (100 * N * N) as i64, squared]
}

pub(super) fn retain_local_motion<const N: usize>(rank: &mut Vec<(i64, i64, BMotion)>, row: (i64, i64, BMotion)) {
    if rank.iter().any(|&(_, _, motion)| motion == row.2) { return; }
    let at = rank.partition_point(|p| p.0 <= row.0);
    if at < N {
        rank.insert(at, row);
        rank.truncate(N);
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn local_exact_motion_candidates(
        &self, xy: [usize; 2], q: Quantization, start: BMotion, refs: [&Reference; 2],
        signal: impl Fn(BMotion) -> i64, policy: LocalExactMotion,
    ) -> Option<(i64, Vec<(i64, i64, BMotion)>)> {
        const SIDE: usize = CTU;
        const GRID: usize = 8;
        const STEP: usize = SIDE / GRID;
        let plane = &self.planes[0];
        let [x, y] = xy;
        let source = plane.source_block::<SIDE>(x, y);
        let sample = std::array::from_fn(|y| std::array::from_fn(|x| source[y * STEP + STEP/2][x * STEP + STEP/2]));
        let filter = |list, vector| self.motion_filters(refs[list], xy, SIDE, vector).map(|f| f[0]);
        let pixels = refs.map(|r| self.motion_reference(r).luma());
        let full = |list: usize, vector| {
            Some(filter(list, vector)?.predict_internal::<SIDE>(pixels[list], plane.stride))
        };
        let mut center = [[[0; SIDE]; SIDE]; 2];
        for (list, prediction) in center.iter_mut().enumerate() {
            if start.uses(list) { *prediction = full(list, start.vectors[list])?; }
        }
        let [initial_error, initial_sse] = exact_motion_error(&source, &center[0], &center[1], start.lists, policy.dc_discount);
        if initial_sse * 1000 < (SIDE * SIDE) as i64 * policy.minimum_mse_milli { return None; }
        let rank_cost = |motion, error| error + q.lambda * policy.rate_percent * signal(motion) / 100;
        let original = rank_cost(start, initial_error);
        let mut rank = Vec::with_capacity(5);
        let mut axis_best = [start; 2];
        for (list, best) in axis_best.iter_mut().enumerate() {
            if !start.uses(list) { continue; }
            let zero = start.vectors[list];
            let other = &center[list ^ 1];
            let other_sample = std::array::from_fn(|y| std::array::from_fn(|x| other[y*STEP+STEP/2][x*STEP+STEP/2]));
            let motion = |vector| {
                let mut motion = start;
                motion.vectors[list] = vector;
                motion
            };
            let mut best_cost = original;
            let mut seen = Vec::with_capacity(128);
            let mut try_full = |v, cost: &mut i64, best: &mut BMotion| {
                if v == zero || seen.contains(&v) { return; }
                seen.push(v);
                let Some(block) = full(list, v) else { return; };
                let [first, second] = if list == 0 { [&block,other] } else { [other,&block] };
                let [error, raw] = exact_motion_error(&source, first, second, start.lists, policy.dc_discount);
                let trial = motion(v);
                let score = rank_cost(trial, error);
                if score < original {
                    retain_local_motion::<4>(&mut rank, (score, raw, trial));
                }
                if score < *cost {
                    *cost = score;
                    *best = trial;
                }
            };
            let integer = [zero.x, zero.y].map(|v| ((i32::from(v)+2).div_euclid(4)*4) as i16);
            let mut coarse = Vec::with_capacity(5);
            for dy in -policy.radius..=policy.radius {
                for dx in -policy.radius..=policy.radius {
                    let v = Vector { x: integer[0].saturating_add(dx*4), y: integer[1].saturating_add(dy*4) };
                    if policy.full_integer {
                        try_full(v, &mut best_cost, best);
                    } else if let Some(f) = filter(list, v) {
                        let block = f.predict_sparse_internal::<GRID>(pixels[list], plane.stride, STEP);
                        let refs = if list == 0 { [&block, &other_sample] } else { [&other_sample, &block] };
                        let [value, raw] = exact_motion_error(&sample, refs[0], refs[1], start.lists, policy.dc_discount);
                        let motion = motion(v);
                        retain_local_motion::<4>(&mut coarse, (rank_cost(motion, value * (STEP * STEP) as i64), raw, motion));
                    }
                }
            }
            for (_, _, candidate) in coarse {
                try_full(candidate.vectors[list], &mut best_cost, best);
            }
            for step in [2, 1] {
                for base in [zero, best.vectors[list]] {
                    for dy in [-step, 0, step] {
                        for dx in [-step, 0, step] {
                            let v = Vector { x: base.x.saturating_add(dx), y: base.y.saturating_add(dy) };
                            try_full(v, &mut best_cost, best);
                        }
                    }
                }
            }
        }
        if start.lists == 3 && axis_best[0] != start && axis_best[1] != start {
            let both = BMotion { vectors: [axis_best[0].vectors[0], axis_best[1].vectors[1]], ..start };
            let first = full(0, both.vectors[0])?;
            let second = full(1, both.vectors[1])?;
            let [value, raw] = exact_motion_error(&source, &first, &second, start.lists, policy.dc_discount);
            let score = rank_cost(both, value);
            if score < original {
                retain_local_motion::<4>(&mut rank, (score, raw, both));
            }
        }
        rank.truncate(policy.finalists);
        (!rank.is_empty()).then_some((initial_sse, rank))
    }

    pub(super) fn refit_local_exact_motion(
        &mut self, tree: &mut Tree, position: [usize;2], q: Quantization, contexts: &Contexts,
        range: u16, delta: Option<i32>, policy: LocalExactMotion, poc: u8,
    ) {
        let Tree::Temporal(unit) = tree else { return; };
        if self.b_weight != 8 || unit.partition.is_some() || !unit.coded() { return; }
        let spatial = self.bidirectional.then(|| self.b_signal_model(position, CTU));
        let past = self.past_reference(PastMotion { older: unit.older, vector: unit.vector });
        let (start, refs) = if self.bidirectional {
            let Some(primary) = self.bi else { return; };
            (unit.b_motion(), self.selected_b_references(primary, unit.b_indices))
        } else {
            let Some(reference) = past else { return; };
            (BMotion { lists: 1, vectors: [unit.vector, Vector::ZERO], indices: [0; 2] }, [reference; 2])
        };
        let signal = |motion: BMotion| spatial.as_ref().map_or_else(
            || self.p_motion_bits(position, CTU, motion.vectors[0], unit.older),
            |price| price(motion),
        );
        let Some((prediction_sse, proposals)) = self.local_exact_motion_candidates(position, q, start, refs, signal, policy) else { return; };
        drop(spatial);
        let mut trials = Vec::new();
        let [x, y] = position;
        let source = self.planes[0].source_block::<CTU>(x, y);
        for (_, raw, motion) in proposals {
            let candidate = if self.bidirectional {
                self.solve_b_motion(refs, position, CTU, q, unit, motion, unit.transform.is_some(), i64::MAX)
            } else {
                self.p_fixed_motion(refs[0], position, CTU, q, motion.vectors[0]).and_then(|mut trial| {
                    trial.older = unit.older;
                    let recurse = split_settings().inter_depth() > 1;
                    (unit.transform.is_none() || self.p_fixed_split(&mut trial, refs[0], position, CTU, q, recurse)).then_some(trial)
                })
            };
            let Some(candidate) = candidate.filter(|trial| trial.coded() || delta.is_none_or(|change| change == 0)) else { continue; };
            let loss: [i64; 3] = std::array::from_fn(|c| candidate.errors[c] - unit.errors[c]);
            let allowance = (CTU * CTU) as i64 * policy.loss_milli / 1000;
            if loss[0] > allowance || loss[1] > allowance / 4 || loss[2] > allowance / 4 { continue; }
            let [_, peak] = luma_structure_loss(&source, &unit.samples[0], &candidate.samples[0]);
            if peak > 7_200 { continue; }
            trials.push((raw, loss, Tree::Temporal(Box::new(candidate))));
        }
        if trials.is_empty() { return; }
        let before = contexts.count_inter_tree(range, self, position, CTU, tree, delta);
        let mut best = None;
        let mut best_cost = 0;
        for (raw, loss, mut candidate) in trials {
            let saved = before - contexts.count_inter_tree(range, self, position, CTU, &mut candidate, delta);
            let gain = 2 * saved * q.lambda - (2 * loss[0] + loss[1] + loss[2]);
            if saved > 0 && gain > best_cost {
                best_cost = gain;
                best = Some((raw, saved, loss, candidate));
            }
        }
        if let Some((raw, bits, loss, candidate)) = best {
            if policy.trace {
                eprintln!("R237_LOCAL\t{poc}\t{x}\t{y}\t{prediction_sse}\t{raw}\t{bits}\t{}\t{}\t{}", loss[0], loss[1], loss[2]);
            }
            if !policy.shadow {
                self.replace_whole_inter_motion(position, tree, candidate);
            }
        }
    }

}
