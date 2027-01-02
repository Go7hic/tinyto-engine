use super::*;

pub(super) fn b_exact_refinement() -> [usize; 4] {
    crate::scoped_once!([usize; 4], || {
        let read = |name, default| {
            crate::preset::tuning_var(name).ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(default)
        };
        [
            read("R120_B_EXACT", 0).min(3),
            read("R120_B_EXACT_MIN", 8).clamp(8, 32),
            read("R120_B_EXACT_RATE", 100).min(800),
            read("R120_B_EXACT_STAGE", 1).min(3),
        ]
    })
}

#[inline(always)]
pub(super) fn bounded_b_exact_rows() -> bool {
    crate::preset::hot_tuning().b_exact_bound()
}

#[cfg(r339_b_wide_offsets)]
pub(super) struct WiderBRefinement {
    pub(super) radius: i16,
    pub(super) minimum_error_milli: i64,
    pub(super) minimum_span: u32,
    pub(super) paired: bool,
}

#[cfg(r339_b_wide_offsets)]
impl WiderBRefinement {
    pub(super) fn read() -> Option<&'static Self> {
        static SETTINGS: std::sync::OnceLock<Option<WiderBRefinement>> = std::sync::OnceLock::new();
        SETTINGS.get_or_init(|| {
            let value = crate::preset::tuning_var("R339_B_EXACT_WIDE").ok()?;
            let mut fields = value.split(',');
            let radius = fields.next()?.parse::<i16>().ok()?.clamp(4, 24);
            let minimum_error_milli = fields.next()?.parse::<i64>().ok()?.clamp(0, 65_025_000);
            let minimum_span = fields.next()?.parse::<u32>().ok()?.clamp(2, 64);
            let paired = match fields.next() {
                None => false,
                Some("paired") => true,
                _ => return None,
            };
            fields.next().is_none().then_some(Self { radius, minimum_error_milli, minimum_span, paired })
        }).as_ref()
    }
}

#[derive(Clone, Copy)]
pub(super) struct CenteredBSearch {
    pub(super) minimum_span: u32,
    pub(super) minimum_side: usize,
    pub(super) minimum_error_milli: i64,
    pub(super) mean_discount_percent: i64,
    pub(super) rounds: usize,
    pub(super) maximum_luma_mse_increase_milli: Option<i64>,
}

impl CenteredBSearch {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<CenteredBSearch>, || {
            let value = crate::preset::tuning_var("R167_B_CENTERED").ok()?;
            let mut fields = value.split(',');
            Some(Self {
                minimum_span: fields.next()?.parse::<u32>().ok()?.max(3),
                minimum_side: fields.next()?.parse::<usize>().ok()?.clamp(8, 32),
                minimum_error_milli: fields.next()?.parse::<i64>().ok()?.clamp(0, 65_025_000),
                mean_discount_percent: fields.next()?.parse::<i64>().ok()?.clamp(0, 100),
                rounds: fields.next()?.parse::<usize>().ok()?.clamp(1, 3),
                maximum_luma_mse_increase_milli: fields.next()
                    .and_then(|field| field.parse::<i64>().ok())
                    .map(|limit| limit.clamp(0, 65_025_000)),
            })
        })
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refine_centered_b(
        &self, primary: [&Reference; 2], position: [usize; 2], side: usize,
        q: Quantization, base: &TemporalUnit, audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        let settings = CenteredBSearch::read()?;
        let [[past, _], [future, _]] = self.bi_distance?;
        if self.depth != 8 || past.unsigned_abs() + future.unsigned_abs() < settings.minimum_span
            || side < settings.minimum_side || base.partition.is_some() || base.transform.is_some()
        {
            return None;
        }
        let motion = self.refine_exact_motion_grid::<8, true>(
            primary, position, side, q, base.b_motion(), Some(settings),
        )?;
        mark_b_search(audit, motion, 2);
        let refs = self.selected_b_references(primary, motion.indices);
        let trial = self.solve_b_motion(refs, position, side, q, base, motion, false, base.cost)?;
        settings.maximum_luma_mse_increase_milli.is_none_or(|limit| {
            (trial.errors[0] - base.errors[0]) * 1000 <= limit * (side * side) as i64
        }).then_some(trial)
    }

    pub(super) fn refine_b_exact(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        base: &TemporalUnit,
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        let [rounds, min_side, _, stages] = b_exact_refinement();
        if rounds == 0 || side < min_side || stages & 1 == 0
            || base.partition.is_some() || base.transform.is_some()
            || !base.coded() || base.low_error_and_rate(side, q)
        {
            return None;
        }
        let motion = self.refine_exact_motion(primary, position, side, q, base.b_motion())?;
        mark_b_search(audit,motion,2);
        let refs = self.selected_b_references(primary, motion.indices);
        self.solve_b_motion(refs, position, side, q, base, motion, false, base.cost)
    }

    pub(super) fn refine_exact_motion(
        &self, primary: [&Reference; 2], position: [usize; 2], side: usize,
        q: Quantization, initial: BMotion,
    ) -> Option<BMotion> {
        if exact_b_sample_side() == 8 {
            self.refine_exact_motion_grid::<8, false>(primary, position, side, q, initial, None)
        } else {
            self.refine_exact_motion_grid::<4, false>(primary, position, side, q, initial, None)
        }
    }

    pub(super) fn refine_exact_motion_grid<const SAMPLES: usize, const CENTERED: bool>(
        &self, primary: [&Reference; 2], position: [usize; 2], side: usize,
        q: Quantization, initial: BMotion, centered: Option<CenteredBSearch>,
    ) -> Option<BMotion> {
        let [rounds, _, rate_scale, _] = b_exact_refinement();
        let rounds = centered.map_or(rounds, |settings| settings.rounds);
        let step = side / SAMPLES;
        let [x, y] = position;
        let mut motion = initial;
        let refs = self.selected_b_references(primary, motion.indices);
        let plane = &self.planes[0];
        let source: [[i32; SAMPLES]; SAMPLES] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| plane.original(x + dx * step + step / 2, y + dy * step + step / 2))
        });
        let samples = |list: usize, vector| {
            if !initial.uses(list) {
                return Some([[0; SAMPLES]; SAMPLES]);
            }
            let filter = self.reference_filter(position, side, vector, false)?;
            Some(self.motion_reference(refs[list]).predict_sparse_luma::<SAMPLES>(filter, plane.stride, step))
        };
        let mut blocks = [samples(0, motion.vectors[0])?, samples(1, motion.vectors[1])?];
        let weight = self.b_weight;
        let signal_bits = self.b_signal_model(position, side);
        #[cfg(all(r331_motion_rows, target_arch = "aarch64", target_feature = "neon"))]
        let vector_cost = self.depth == 8 && matches!(SAMPLES, 4 | 8) && exact_neon_rows();
        let row_error = |y: usize, a: &[i32; SAMPLES], b: &[i32; SAMPLES]| {
            #[cfg(all(r331_motion_rows, target_arch = "aarch64", target_feature = "neon"))]
            if vector_cost {
                return exact_row_cost_neon::<SAMPLES, CENTERED>(&source[y], a, b, weight, initial.lists == 3);
            }
            let mut sse = 0;
            let mut residual = 0;
            for x in 0..SAMPLES {
                let sum = weight * a[x] + (16 - weight) * b[x];
                let prediction = if initial.lists == 3 { (sum + 512) >> 10 } else { (sum + 256) >> 9 };
                let delta = i64::from(source[y][x] - prediction.clamp(0, 255));
                sse += delta * delta;
                if CENTERED { residual += delta; }
            }
            (sse, residual)
        };
        let rate_cost = |motion| {
            let rate = signal_bits(motion);
            q.lambda * rate * rate_scale as i64 / 100
        };
        let area = (step * step) as i64;
        let count = (SAMPLES * SAMPLES) as i64;
        let measure = |blocks: &[[[i32; SAMPLES]; SAMPLES]; 2]| {
            (0..SAMPLES).map(|y| row_error(y, &blocks[0][y], &blocks[1][y]))
                .fold((0, 0), |(sse, sum), (error, residual)| (sse + error, sum + residual))
        };
        let discount = centered.map_or(0, |settings| settings.mean_discount_percent);
        let error = |sse: i64, residual: i64| {
            let mean_error = if CENTERED { residual * residual / count } else { 0 };
            (sse - mean_error * discount / 100) * area
        };
        #[cfg(all(r323_b_local_mean, r338_b_refinement_dc))]
        let local = self.b_local_mean.filter(|p| {
            !CENTERED && p.rank_with_exact_motion && p.mean_weight > 0
                && matches!(side, 8 | 16) && measure(&blocks).0 * 1000 >= p.minimum_milli * count
        });
        let score = |blocks: &[[[i32; SAMPLES]; SAMPLES]; 2], motion: BMotion| {
            #[cfg(all(r323_b_local_mean, r338_b_refinement_dc))]
            if let Some(settings) = local {
                let tile = (4 / step).max(1);
                let (sse, means) = local_b_errors(&source, blocks, tile, weight, initial.lists == 3);
                let dc_cost = means * settings.mean_weight / (100 * (tile * tile) as i64);
                return (sse + dc_cost) * area + rate_cost(motion);
            }
            let (sse, residual) = measure(blocks);
            error(sse, residual) + rate_cost(motion)
        };
        if let Some(settings) = centered {
            let (sse, residual) = measure(&blocks);
            if sse * 1000 < settings.minimum_error_milli * count
                || residual * residual * 32 < sse * count
            {
                return None;
            }
        }
        let bounded = bounded_b_exact_rows();
        #[cfg(all(r323_b_local_mean, r338_b_refinement_dc))]
        let bounded = bounded && local.is_none();
        let shift_vector = |center: Vector, delta: Vector| {
            Some(Vector { x: center.x.checked_add(delta.x)?, y: center.y.checked_add(delta.y)? })
        };
        let mut best = score(&blocks, motion);
        let first_offsets: Option<[(i16, i16); 8]> = None;
        let first_count = 8;
        #[cfg(r339_b_wide_offsets)]
        let (first_offsets, first_count) = {
            let chosen = WiderBRefinement::read().zip(self.bi_distance).filter(|(policy, distances)| {
                let span = distances.iter().map(|list| list[0].unsigned_abs()).sum::<u32>();
                let valid_pair = !policy.paired || initial.lists == 3 && distances.iter().enumerate()
                    .all(|(list, refs)| refs[usize::from(initial.indices[list])] != 0);
                !CENTERED && span >= policy.minimum_span
                    && valid_pair
                    && measure(&blocks).0 * 1000 >= policy.minimum_error_milli * count
            });
            match chosen {
                Some((policy, distances)) if policy.paired && initial.lists == 3 => {
                    let ages = std::array::from_fn::<_, 2, _>(|list| distances[list][usize::from(initial.indices[list])]);
                    let longest = ages[0].unsigned_abs().max(ages[1].unsigned_abs()) as i32;
                    let r = policy.radius;
                    // Four paired probes replace four single-list probes on each reference.
                    for (x, y) in [(r, 0), (-r, 0), (0, r), (0, -r)] {
                        let delta = Vector { x, y };
                        let shifted = std::array::from_fn(|list| {
                            shift_vector(initial.vectors[list], delta.scale_distance(longest, ages[list]))
                        });
                        let [Some(a), Some(b)] = shifted else { continue; };
                        let (Some(left), Some(right)) = (samples(0, a), samples(1, b)) else { continue; };
                        let trial = BMotion { vectors: [a, b], ..initial };
                        let pair = [left, right];
                        let candidate = score(&pair, trial);
                        if candidate < best {
                            best = candidate;
                            motion = trial;
                            blocks = pair;
                        }
                    }
                    (None, 4)
                }
                Some((policy, _)) if !policy.paired => {
                    let r = policy.radius;
                    // Keep the nearby diagonal tests and move the four cardinal tests outward.
                    (Some([(r, 0), (-r, 0), (0, r), (0, -r), (1, 1), (1, -1), (-1, 1), (-1, -1)]), 8)
                }
                _ => (first_offsets, first_count),
            }
        };
        let compass = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];
        let steps = if CENTERED { [4, 2, 1] } else { [1, 2, 1] };
        for (i, &distance) in steps.iter().take(rounds).enumerate() {
            let offsets = if i == 0 { first_offsets } else { None }
                .unwrap_or_else(|| compass.map(|(dx, dy)| (dx * distance, dy * distance)));
            let probe_count = if i == 0 { first_count } else { 8 };
            let previous = motion;
            for list in 0..2 {
                if !initial.uses(list) { continue; }
                let center = motion.vectors[list];
                let mut best_block = blocks[list];
                for &(dx, dy) in &offsets[..probe_count] {
                    let Some(vector) = shift_vector(center, Vector { x: dx, y: dy }) else { continue; };
                    let mut trial = motion;
                    trial.vectors[list] = vector;
                    let (cost, candidate) = if bounded {
                        let rate = rate_cost(trial);
                        if rate >= best { continue; }
                        let Some(filter) = self.reference_filter(
                            position, side, vector, false,
                        ) else { continue; };
                        let (mut sse, mut sum) = (0, 0);
                        let candidate = self.motion_reference(refs[list]).predict_sparse_luma_until(
                            filter, plane.stride, step, |y, row| {
                                let other = &blocks[list ^ 1][y];
                                let [a, b] = if list == 0 { [row, other] } else { [other, row] };
                                let (squared, residual) = row_error(y, a, b);
                                sse += squared;
                                sum += residual;
                                let lower = if CENTERED && discount != 0 {
                                    // SSE and variance times sample count both increase as
                                    // rows are added. Round the discount up for the bound.
                                    let denominator = 100 * ((y + 1) * SAMPLES) as i64;
                                    sse - (sum * sum * discount + denominator - 1) / denominator
                                } else {
                                    sse
                                };
                                rate + lower * area < best
                            });
                        let Some(candidate) = candidate else { continue; };
                        (rate + error(sse, sum), candidate)
                    } else {
                        let Some(candidate) = samples(list, vector) else { continue; };
                        blocks[list] = candidate;
                        (score(&blocks, trial), candidate)
                    };
                    if cost < best {
                        best = cost;
                        motion = trial;
                        best_block = candidate;
                    }
                }
                blocks[list] = best_block;
            }
            if previous == motion && i > 0 {
                break;
            }
        }
        (motion != initial).then_some(motion)
    }

    pub(super) fn exact_b_single_candidate<const N: usize>(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        incumbent: BMotion,
        single_lists: [[Option<Vector>; 2]; 2],
        rounds: usize,
        rate_percent: i64,
    ) -> Option<BMotion> {
        let [x, y] = position;
        let plane = &self.planes[0];
        let step = side / N;
        let source: [[i32; N]; N] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| plane.original(x + dx * step + step / 2, y + dy * step + step / 2))
        });
        let refs = self.selected_b_references(primary, incumbent.indices);
        let sample = |reference: &Reference, vector| {
            let filter = self.reference_filter(position, side, vector, false)?;
            Some(filter.predict_sparse_internal::<N>(self.motion_reference(reference).luma(), plane.stride, step))
        };
        let b_weight = self.b_weight;
        let detail = exact_b_detail_weight();
        let signal_bits = self.b_signal_model(position, side);
        let merge = self.b_spatial_merge(position, side);
        let score = |motion, prediction: [[i32; N]; N]| {
            let mut error = 0i64;
            let mut edge_error = 0i64;
            let mut previous_row = [0i32; N];
            for (dy, row) in source.iter().enumerate() {
                let mut previous = 0;
                for (dx, &value) in row.iter().enumerate() {
                    let residual = value - prediction[dy][dx].clamp(0, 255);
                    error += i64::from(residual * residual);
                    if detail != 0 {
                        if dx > 0 { edge_error += i64::from((residual - previous).pow(2)); }
                        if dy > 0 { edge_error += i64::from((residual - previous_row[dx]).pow(2)); }
                        previous = residual;
                        previous_row[dx] = residual;
                    }
                }
            }
            error += edge_error * detail / 100;
            let bits = signal_bits(motion);
            error * (step * step) as i64 + q.lambda * bits * rate_percent / 100
        };
        let incumbent_a = if incumbent.uses(0) { sample(refs[0], incumbent.vectors[0])? } else { [[0; N]; N] };
        let incumbent_b = if incumbent.uses(1) { sample(refs[1], incumbent.vectors[1])? } else { [[0; N]; N] };
        let limit = score(incumbent, std::array::from_fn(|y| std::array::from_fn(|x| {
            let sum = b_weight * incumbent_a[y][x] + (16 - b_weight) * incumbent_b[y][x];
            if incumbent.lists == 3 { (sum + 512) >> 10 } else { (sum + 256) >> 9 }
        })));

        #[cfg(r356_single_reference)]
        if rounds == 0 {
            if b_weight != 8 || incumbent.lists != 3 {
                return None;
            }
            return [incumbent_a, incumbent_b].into_iter().enumerate()
                .filter_map(|(list, samples)| {
                    let mut motion = incumbent;
                    motion.lists = 1 << list;
                    motion.indices[1 - list] = 0;
                    motion.vectors[1 - list] = Vector::ZERO;
                    let cost = score(motion, samples.map(|row| row.map(|v| (v + 32) >> 6)));
                    #[cfg(r357_compound_refit)]
                    if early_reference_trace() {
                        eprintln!("R357_EARLY_SCORE\t{x}\t{y}\t{side}\t{list}\t{limit}\t{cost}");
                    }
                    (cost < limit).then_some((cost, motion))
                })
                .min_by_key(|(cost, _)| *cost)
                .map(|(_, motion)| motion);
        }

        let mut best = None;
        let mut bound = limit;
        let compass = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];
        for list in 0..2 {
            let mut indices = [0; 2];
            if incumbent.uses(list) { indices[list] = incumbent.indices[list]; }
            let reference = self.selected_b_references(primary, indices)[list];
            let lists = 1 << list;
            let weight = if list == 0 { b_weight } else { 16 - b_weight };
            let evaluate = |vector| {
                let mut vectors = [Vector::ZERO; 2];
                vectors[list] = vector;
                let motion = BMotion { lists, indices, vectors };
                let prediction = sample(reference, vector)?;
                let cost = score(motion, prediction.map(|row| row.map(|value| (weight * value + 256) >> 9)));
                Some((cost, motion))
            };
            let seed = merge.map(|candidates| candidates[0])
                .filter(|motion| motion.uses(list) && motion.indices[list] == indices[list])
                .map(|motion| motion.vectors[list]);
            let seeds = [
                Some(Vector::ZERO),
                incumbent.uses(list).then_some(incumbent.vectors[list]),
                single_lists[list][0].filter(|_| indices[list] == 0),
                single_lists[list][1].filter(|_| indices[list] == 0),
                seed,
            ];
            let mut local = None;
            for (index, vector) in seeds.into_iter().enumerate() {
                let Some(vector) = vector else { continue; };
                if seeds[..index].contains(&Some(vector)) { continue; }
                if let Some(candidate) = evaluate(vector).filter(|candidate| local.is_none_or(|old: (i64, BMotion)| candidate.0 < old.0)) {
                    local = Some(candidate);
                }
            }
            let Some(mut local) = local else { continue; };
            for &distance in [4, 2, 1][3 - rounds..].iter() {
                let center = local.1.vectors[list];
                for [dx, dy] in compass {
                    let vector = Vector { x: center.x + dx * distance, y: center.y + dy * distance };
                    if let Some(candidate) = evaluate(vector).filter(|candidate| candidate.0 < local.0) {
                        local = candidate;
                    }
                }
            }
            if local.0 < bound {
                bound = local.0;
                best = Some(local.1);
            }
        }
        best
    }
}

pub(super) fn exact_b_detail_weight() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R122_B_DETAIL").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(0).clamp(0, 100))
}

pub(super) fn quiet_b_range() -> u32 {
    crate::scoped_once!(u32, || crate::preset::tuning_var("R122_B_QUIET_RANGE").ok()
        .and_then(|value| value.parse::<u32>().ok()).unwrap_or(0).min(16))
}

pub(super) fn exact_b_sample_side() -> usize {
    crate::scoped_once!(usize, || if crate::preset::tuning_var("R122_B_EXACT_GRID").as_deref() == Ok("8") { 8 } else { 4 })
}

pub(super) fn exact_b_single_settings() -> [usize; 4] {
    crate::scoped_once!([usize; 4], || {
        let value = crate::preset::tuning_var("R122_B_UNI").unwrap_or_default();
        let mut fields = value.split(',').map(|field| field.parse::<usize>().ok());
        let rounds = fields.next().flatten().unwrap_or(0).min(3);
        let grid = if fields.next().flatten() == Some(4) { 4 } else { 8 };
        let rate = fields.next().flatten().unwrap_or(100).min(800);
        let min_side = fields.next().flatten().unwrap_or(8).clamp(8, 32);
        [rounds, grid, rate, min_side]
    })
}

#[inline(always)]
pub(super) fn deduplicate_b_probes() -> bool {
    crate::preset::hot_tuning().b_dedup()
}

#[inline(always)]
pub(super) fn defer_b_transform_search() -> bool {
    crate::preset::hot_tuning().b_tu_late()
}

#[inline(always)]
pub(super) fn bound_b_candidate_residuals() -> bool {
    crate::preset::hot_tuning().bound_b_candidate_residuals()
}

pub(super) struct BProbeVisited {
    pub(super) epoch: u32,
    pub(super) stamps: [u32; 256],
    pub(super) keys: [u64; 256],
}

impl Default for BProbeVisited {
    fn default() -> Self {
        Self {
            epoch: 0,
            stamps: [0; 256],
            keys: [0; 256],
        }
    }
}

impl BProbeVisited {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
    }

    #[inline(always)]
    pub(super) fn visit(&mut self, [a, b]: [Vector; 2]) -> bool {
        let halves = [a.x, a.y, b.x, b.y].map(|component| u64::from(component as u16));
        let id = (halves[0] | halves[1] << 16 | halves[2] << 32 | halves[3] << 48).wrapping_add(1);
        if id == 0 {
            return true;
        }
        let hash = id ^ id.rotate_right(15) ^ id.rotate_right(37);
        let mut index = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> 56) as usize;
        let epoch = self.epoch;
        for _ in 0..256 {
            if self.stamps[index] != epoch {
                self.stamps[index] = epoch;
                self.keys[index] = id;
                return true;
            }
            if self.keys[index] == id {
                return false;
            }
            index = (index + 1) & 255;
        }
        true
    }
}

#[cfg(test)]
#[inline(always)]
pub(super) fn visit_b_pair(visited: &mut [u64; 256], [a, b]: [Vector; 2]) -> bool {
    let halves = [a.x, a.y, b.x, b.y].map(|component| u64::from(component as u16));
    let id = (halves[0] | halves[1] << 16 | halves[2] << 32 | halves[3] << 48).wrapping_add(1);
    if id == 0 { return true; }
    let hash = id ^ id.rotate_right(15) ^ id.rotate_right(37);
    let mut index = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> 56) as usize;
    for _ in 0..256 {
        let entry = &mut visited[index];
        if *entry == id { return false; }
        if *entry == 0 {
            *entry = id;
            return true;
        }
        index = (index + 1) & 255;
    }
    true
}

#[cfg(all(r331_motion_rows, target_arch = "aarch64", target_feature = "neon"))]
pub(super) fn exact_neon_rows() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R331_EXACT_ROWS").as_deref() == Ok("1"))
}

#[cfg(all(r331_motion_rows, target_arch = "aarch64", target_feature = "neon"))]
#[inline]
pub(super) fn exact_row_cost_neon<const N: usize, const CENTERED: bool>(
    source: &[i32; N], a: &[i32; N], b: &[i32; N], weight: i32, compound: bool,
) -> (i64, i64) {
    use std::arch::aarch64::*;

    assert!(matches!(N, 4 | 8));
    // The source is eight-bit. Eight squared differences fit in one i32.
    // SAFETY: rows are made of four or eight i32 values and the target
    // provides NEON. Each four-lane load stays within its row.
    unsafe {
        let zero = vdupq_n_s32(0);
        let max255 = vdupq_n_s32(255);
        let other = 16 - weight;
        let mut squared = zero;
        let mut sum = zero;
        for x in (0..N).step_by(4) {
            let left = vld1q_s32(a.as_ptr().add(x));
            let right = vld1q_s32(b.as_ptr().add(x));
            let rounded = if weight == 8 {
                let s = vaddq_s32(left, right);
                if compound { vrshrq_n_s32::<7>(s) } else { vrshrq_n_s32::<6>(s) }
            } else {
                let blend = vmlaq_n_s32(vmulq_n_s32(left, weight), right, other);
                if compound { vrshrq_n_s32::<10>(blend) } else { vrshrq_n_s32::<9>(blend) }
            };
            let pixels = vminq_s32(vmaxq_s32(rounded, zero), max255);
            let delta = vsubq_s32(vld1q_s32(source.as_ptr().add(x)), pixels);
            squared = if x == 0 {
                vmulq_s32(delta, delta)
            } else {
                vmlaq_s32(squared, delta, delta)
            };
            if CENTERED {
                sum = vaddq_s32(sum, delta);
            }
        }
        (i64::from(vaddvq_s32(squared)), if CENTERED { i64::from(vaddvq_s32(sum)) } else { 0 })
    }
}

#[cfg(test)]
#[test]
fn visit_b_pair_deduplicates_and_wraps_cleanly() {
    let mut visited = [0u64; 256];
    let mut stamped = BProbeVisited::default();
    for round in 0..3 {
        visited.fill(0);
        stamped.clear();
        for x in -8i16..8 {
            for y in -8i16..8 {
                let pair = [Vector { x: x + round, y }, Vector { x: -x, y: -y - round }];
                assert_eq!(stamped.visit(pair), visit_b_pair(&mut visited, pair));
                assert_eq!(stamped.visit(pair), visit_b_pair(&mut visited, pair));
            }
        }
        // Table is now full (256 distinct entries); new pairs return true without hanging.
        let extra = [Vector { x: 100 + round, y: 100 }, Vector::ZERO];
        assert_eq!(stamped.visit(extra), visit_b_pair(&mut visited, extra));
    }
}

#[cfg(all(test, r331_motion_rows, target_arch = "aarch64", target_feature = "neon"))]
#[test]
fn vector_exact_motion_rows_match_weighting_rounding_and_clipping() {
    pub(super) fn verify<const N: usize>() {
        let source = std::array::from_fn(|i| [0, 255, 128, 14, 15, 1, 254, 129][i]);
        let values = [-10031, -65, -32, -1, 0, 31, 32, 63, 64, 65, 3222, 16351, 16352, 16383, 18000, 28765];
        for weight in 0..=16 {
            for compound in [false, true] {
                for start in 0..values.len() {
                    let a = std::array::from_fn(|i| values[(start + i) % values.len()]);
                    let b = std::array::from_fn(|i| values[(start + 3 * (N - i)) % values.len()]);
                    let errors = (0..N).map(|i| {
                        let blend = weight * a[i] + (16 - weight) * b[i];
                        let prediction = if compound { (blend + 512) >> 10 } else { (blend + 256) >> 9 };
                        i64::from(source[i] - prediction.clamp(0, 255))
                    });
                    let squared: i64 = errors.clone().map(|d| d * d).sum();
                    assert_eq!(exact_row_cost_neon::<N, true>(&source, &a, &b, weight, compound),
                        (squared, errors.sum()));
                    assert_eq!(exact_row_cost_neon::<N, false>(&source, &a, &b, weight, compound),
                        (squared, 0));
                }
            }
        }
    }
    verify::<4>();
    verify::<8>();
}

#[cfg(r356_single_reference)]
pub(super) fn existing_single_reference_price(role: u8, picture: u8) -> Option<i64> {
    crate::scoped_once_with!(
        Option<(u8, i64, Vec<u8>)>,
        || {
            let raw = crate::preset::tuning_var("R356_SINGLE_REFERENCE").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let percent = fields.next()?.parse::<i64>().ok()?.clamp(0, 200);
            let pictures = fields.map(str::parse).collect::<Result<Vec<u8>, _>>().ok()?;
            Some((roles, percent, pictures))
        },
        |cached| {
            let (roles, percent, pictures) = cached.as_ref()?;
            (role & *roles != 0 && (pictures.is_empty() || pictures.contains(&picture)))
                .then_some(*percent)
        }
    )
}

#[cfg(r357_compound_refit)]
pub(super) fn early_reference_trace() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R357_EARLY_TRACE").is_some())
}
#[cfg(r387_exact_leaders)]
pub(super) fn exact_refinement_proxy_slack(side: usize) -> Option<u64> {
    let (max_side, margin) = (crate::scoped_once!(Option<(usize, u64)>, || {
        let input = crate::preset::tuning_var("R387_EXACT_LEADERS").ok()?;
        let (size, slack) = input.split_once(',')?;
        let size = size.parse::<usize>().ok()?;
        matches!(size, 8 | 16 | 32).then_some((size, slack.parse::<u64>().ok()?.min(100)))
    }))?;
    (side <= max_side).then_some(margin)
}

