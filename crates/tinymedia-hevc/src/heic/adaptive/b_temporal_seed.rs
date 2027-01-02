use super::*;

#[derive(Clone, Copy)]
pub(super) struct BTemporalSeed {
    pub(super) approximate: bool,
    pub(super) finalist: bool,
    pub(super) roles: u8,
    pub(super) minimum_side: usize,
    pub(super) count: usize,
    pub(super) maximum_displacement: u16,
}

pub(super) fn b_temporal_settings() -> Option<BTemporalSeed> {
    crate::scoped_once!(Option<BTemporalSeed>, || {
        let raw = crate::preset::tuning_var("R152_TEMPORAL_B").ok()?;
        let mut fields = raw.split(',');
        let stage = fields.next()?;
        Some(BTemporalSeed {
            approximate: matches!(stage, "early" | "both"),
            finalist: matches!(stage, "late" | "both"),
            roles: fields.next()?.parse::<u8>().ok()?,
            minimum_side: fields.next()?.parse::<usize>().ok()?.clamp(8, 32),
            count: fields.next()?.parse::<usize>().ok()?.clamp(1, 8),
            maximum_displacement: fields.next()?.parse::<u16>().ok()?.clamp(16, 128),
        })
    })
}

pub(super) fn primary_b_motion_candidates(pair: [Vector; 2]) -> [BMotion; 3] {
    [
        (1, [pair[0], Vector::ZERO]),
        (2, [Vector::ZERO, pair[1]]),
        (3, pair),
    ]
    .map(|(lists, vectors)| BMotion {
        lists,
        vectors,
        indices: [0; 2],
    })
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn retained_b_seeds(
        &self,
        primary: [&Reference; 2],
        [x, y]: [usize; 2],
        side: usize,
        policy: BTemporalSeed,
    ) -> [Option<[Vector; 2]>; 8] {
        let center = [x + side / 2, y + side / 2];
        let stride = self.planes[0].stride / MIN_CU;
        let cell = center[1] / MIN_CU * stride + center[0] / MIN_CU;
        let distances = self.bi_distance.unwrap().map(|list| list[0]);
        let references = [
            Some(primary[0]),
            Some(primary[1]),
            self.extra_b[0],
            self.extra_b[1],
        ];
        let mut output = [None; 8];
        let mut count = 0;
        for reference in references.into_iter().flatten() {
            let Some(Some(motion)) = reference.b_motion_history.get(cell).copied() else {
                continue;
            };
            for list in 0..2 {
                if !motion.uses(list) || motion.vectors[list] == Vector::ZERO {
                    continue;
                }
                let age = reference.b_motion_distances[list][usize::from(motion.indices[list])];
                if age == 0 {
                    continue;
                }
                let vectors =
                    distances.map(|distance| motion.vectors[list].scale_distance(age, distance));
                let usable = vectors.into_iter().all(|v| {
                    v.x.unsigned_abs().max(v.y.unsigned_abs()) <= policy.maximum_displacement
                });
                if !usable
                    || vectors == [Vector::ZERO; 2]
                    || output[..count].contains(&Some(vectors))
                {
                    continue;
                }
                output[count] = Some(vectors);
                count += 1;
                if count == policy.count {
                    return output;
                }
            }
        }
        output
    }

    pub(super) fn temporal_b_finalist(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        base: &TemporalUnit,
        policy: BTemporalSeed,
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        if !policy.finalist
            || side < policy.minimum_side
            || base.partition.as_ref().is_some_and(|p| p.motion_partition)
        {
            return None;
        }
        let seeds = self.retained_b_seeds(primary, position, side, policy);
        if seeds[0].is_none() {
            return None;
        }
        self.choose_b_motion_seed::<4>(
            primary,
            position,
            side,
            q,
            base,
            seeds
                .into_iter()
                .flatten()
                .flat_map(primary_b_motion_candidates),
            0,
            audit,
        )
    }

    pub(super) fn choose_b_motion_seed<const GRID: usize>(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        base: &TemporalUnit,
        seeds: impl IntoIterator<Item = BMotion>,
        gain: u32,
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        let step = side / GRID;
        let [x, y] = position;
        let plane = &self.planes[0];
        let source: [[i32; GRID]; GRID] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| {
                plane.original(x + dx * step + step / 2, y + dy * step + step / 2)
            })
        });
        let signal = self.b_signal_model(position, side);
        let mut samples = [[None; 4]; 2];
        let mut score = |motion: BMotion, limit: i64| {
            let mut cost = q.lambda * signal(motion);
            if cost >= limit {
                return None;
            }
            let selected = self.selected_b_references(primary, motion.indices);
            let mut sample = |list: usize| {
                if motion.uses(list) {
                    let vector = motion.vectors[list];
                    let index = motion.indices[list];
                    if let Some(block) = samples[list].iter().flatten().find_map(
                        |&(reference, displacement, block)| {
                            (reference == index && displacement == vector).then_some(block)
                        },
                    ) {
                        return Some(block);
                    }
                    let interpolation = self.reference_filter(position, side, vector, false)?;
                    let block = interpolation.predict_sparse_internal::<GRID>(
                        self.motion_reference(selected[list]).luma(),
                        plane.stride,
                        step,
                    );
                    if let Some(slot) = samples[list].iter_mut().find(|slot| slot.is_none()) {
                        *slot = Some((index, vector, block));
                    }
                    Some(block)
                } else {
                    Some([[0; GRID]; GRID])
                }
            };
            let [a, b] = [sample(0)?, sample(1)?];
            let factor = (step * step) as i64;
            for (row, expected) in source.iter().enumerate() {
                for (col, &value) in expected.iter().enumerate() {
                    let sum = self.b_weight * a[row][col] + (16 - self.b_weight) * b[row][col];
                    let pred = if motion.lists == 3 {
                        (sum + 512) >> 10
                    } else {
                        (sum + 256) >> 9
                    };
                    let diff = i64::from(value - pred.clamp(0, 255));
                    cost += diff * diff * factor;
                }
                if cost >= limit {
                    return None;
                }
            }
            Some(cost)
        };
        let initial = base.b_motion();
        let mut ceiling = score(initial, i64::MAX)? * i64::from(100 - gain) / 100;
        let mut best = None;
        for motion in seeds {
            if motion == initial {
                continue;
            }
            mark_b_search(audit, motion, 1);
            if let Some(cost) = score(motion, ceiling) {
                ceiling = cost;
                best = Some(motion);
            }
        }
        let motion = best?;
        mark_b_search(audit, motion, 2);
        let refs = self.selected_b_references(primary, motion.indices);
        self.solve_b_motion(refs, position, side, q, base, motion, false, base.cost)
    }
}
