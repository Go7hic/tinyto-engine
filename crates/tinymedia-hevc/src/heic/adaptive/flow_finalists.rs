use super::*;

#[derive(Clone, Copy)]
pub(super) struct FlowFinalist {
    pub(super) minimum_side: usize,
    pub(super) grid: usize,
    pub(super) gain: u32,
    pub(super) radius: i16,
    pub(super) min_error: u32,
    pub(super) commit: bool,
    pub(super) preflight: bool,
}

impl FlowFinalist {
    pub(super) fn sample_side(self, side: usize) -> usize {
        match self.grid {
            0 if side == MIN_CU => 4,
            0 => 8,
            grid => grid,
        }
    }
}

pub(super) fn flow_finalist() -> Option<FlowFinalist> {
    crate::scoped_once!(Option<FlowFinalist>, || {
        let value = crate::preset::tuning_var("R154_VALIDATE").ok()?;
        let mut fields = value.split(',');
        let minimum_side = fields.next()?.parse::<usize>().ok()?.clamp(8, 32);
        let grid = match fields.next()? {
            "auto" => 0,
            "8" => 8,
            _ => 4,
        };
        let gain = fields.next()?.parse::<u32>().ok()?.min(40);
        let radius = fields.next()?.parse::<i16>().ok()?.clamp(1, 8);
        let min_error = fields.next()?.parse::<u32>().ok()?.min(64);
        let stage = fields.next();
        Some(FlowFinalist {
            minimum_side,
            grid,
            gain,
            radius,
            min_error,
            commit: stage == Some("commit"),
            preflight: stage == Some("preflight"),
        })
    })
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn commit_p_flow(
        &mut self,
        tree: &mut Tree,
        position: [usize; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        delta: Option<i32>,
    ) -> Option<i64> {
        let Tree::Temporal(unit) = tree else {
            return None;
        };
        if unit
            .partition
            .as_ref()
            .is_some_and(|part| part.motion_partition)
            || !unit.coded()
        {
            return None;
        }
        let reference = if unit.older {
            self.older_reference?
        } else {
            self.reference?
        };
        let probe = MotionProbe::new(&self.planes[0], position, CTU, 1);
        let selected = self.independent_p_flow(reference, &probe, &[unit.vector])?;
        let mut candidate = self.make_temporal(reference, position, CTU, selected, q)?;
        if candidate
            .errors
            .into_iter()
            .zip(unit.errors)
            .any(|(a, b)| a > b)
        {
            return None;
        }
        candidate.older = unit.older;
        let mut alternative = Tree::Temporal(Box::new(candidate));
        let original = contexts.count_inter_tree(range, self, position, CTU, tree, delta);
        let changed =
            contexts.count_inter_tree(range, self, position, CTU, &mut alternative, delta);
        if original < changed + 8 {
            return None;
        }
        self.replace_whole_inter_motion(position, tree, alternative);
        Some(original - changed)
    }

    pub(super) fn replace_whole_inter_motion(&mut self, position: [usize; 2], tree: &mut Tree, alternative: Tree) {
        let Tree::Temporal(candidate) = &alternative else {
            unreachable!()
        };
        self.write_inter_neighbours(position, CTU, Some(candidate));
        if !self.p_spatial.is_empty() {
            let motion = Some(
                [PastMotion {
                    vector: candidate.vector,
                    older: candidate.older,
                }; 2],
            );
            for row in (position[1]..position[1] + CTU).step_by(MIN_CU) {
                let start = self.index(position[0], row);
                self.p_spatial[start..start + CTU / MIN_CU].fill(motion);
            }
        }
        if !self.b_spatial.is_empty() {
            let motion = Some(candidate.b_motion());
            for row in (position[1]..position[1] + CTU).step_by(MIN_CU) {
                let start = self.index(position[0], row);
                self.b_spatial[start..start + CTU / MIN_CU].fill(motion);
            }
        }
        *tree = alternative;
    }

    pub(super) fn independent_p_flow(
        &self,
        reference: &Reference,
        probe: &MotionProbe,
        baseline: &[Vector],
    ) -> Option<Vector> {
        let policy = self
            .flow_finalist
            .filter(|p| probe.side >= p.minimum_side)?;
        let older = self
            .older_reference
            .is_some_and(|past| std::ptr::eq(past, reference));
        let field = self.motion_flow[usize::from(older)]?;
        let center = probe.position.map(|v| v + probe.side / 2);
        let seed = field.at(center);
        if seed == Vector::ZERO {
            return None;
        }
        let exact = MotionProbe::new(
            &self.planes[0],
            probe.position,
            probe.side,
            if policy.sample_side(probe.side) == 8 {
                2
            } else {
                1
            },
        );
        let pixels = &reference.planes[0];
        let rate_weight = exact_p_probe().map_or(2, |setting| setting.rate);
        let cost = |vector: Vector, limit: u32| {
            let rate = vector.estimated_bits() as u32 * rate_weight;
            if rate >= limit {
                return None;
            }
            let [filter, _] = self.motion_filters(reference, probe.position, probe.side, vector)?;
            let error = if policy.sample_side(probe.side) == 8 {
                exact.grid_luma_score::<8>(pixels, filter, limit - rate)
            } else {
                exact.grid_luma_score::<4>(pixels, filter, limit - rate)
            }?;
            Some(error + rate)
        };
        let mut existing = cost(Vector::ZERO, u32::MAX)?;
        for &vector in baseline {
            if let Some(s) = cost(vector, existing) {
                existing = s;
            }
        }
        if existing < policy.min_error * policy.sample_side(probe.side).pow(2) as u32 {
            return None;
        }
        let mut best = (cost(seed, u32::MAX).unwrap_or(u32::MAX), seed);
        let directions = [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
            [-1, -1],
            [1, -1],
            [-1, 1],
            [1, 1],
        ];
        for step in [policy.radius, (policy.radius / 2).max(1)] {
            let center = best.1;
            for [dx, dy] in directions {
                let candidate = Vector {
                    x: center.x + dx * step,
                    y: center.y + dy * step,
                };
                if let Some(s) = cost(candidate, best.0) {
                    best = (s, candidate);
                }
            }
        }
        (best.1 != Vector::ZERO
            && !baseline.contains(&best.1)
            && u64::from(best.0) * 100 < u64::from(existing) * u64::from(100 - policy.gain))
        .then_some(best.1)
    }

    pub(super) fn independent_b_flow(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        incumbent: &TemporalUnit,
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        let policy = self.flow_finalist.filter(|p| side >= p.minimum_side)?;
        if incumbent
            .partition
            .as_ref()
            .is_some_and(|part| part.motion_partition)
        {
            return None;
        }
        let center = position.map(|v| v + side / 2);
        let pair = self
            .motion_flow
            .map(|field| field.map_or(Vector::ZERO, |flow| flow.at(center)));
        let extra = self
            .extra_motion_flow
            .map(|field| field.map(|flow| flow.at(center)));
        if pair == [Vector::ZERO; 2] && extra == [None; 2] {
            return None;
        }
        let motion = incumbent.b_motion();
        let left = motion.vectors[0];
        let right = motion.vectors[1];
        let pairs = [
            (pair != [Vector::ZERO; 2]).then_some(pair),
            (pair[0] != Vector::ZERO
                && motion.uses(1)
                && motion.indices[1] == 0
                && pair[1] != right)
                .then_some([pair[0], right]),
            (pair[1] != Vector::ZERO
                && motion.uses(0)
                && motion.indices[0] == 0
                && pair[0] != left)
                .then_some([left, pair[1]]),
        ]
        .into_iter()
        .flatten();
        let secondary = extra.into_iter().enumerate().flat_map(|(list, vector)| {
            let mut indices = [0; 2];
            let mut vectors = [Vector::ZERO; 2];
            indices[list] = 1;
            let single = vector.map(|v| {
                vectors[list] = v;
                BMotion {
                    lists: 1 << list,
                    indices,
                    vectors,
                }
            });
            vectors[list ^ 1] = if motion.uses(list ^ 1) && motion.indices[list ^ 1] == 0 {
                motion.vectors[list ^ 1]
            } else {
                pair[list ^ 1]
            };
            let blend = vector.map(|_| BMotion {
                lists: 3,
                indices,
                vectors,
            });
            [single, blend].into_iter().flatten()
        });
        let two_extra = match extra {
            [Some(left), Some(right)] => Some(BMotion {
                lists: 3,
                indices: [1; 2],
                vectors: [left, right],
            }),
            _ => None,
        };
        let candidates = pairs
            .flat_map(primary_b_motion_candidates)
            .chain(secondary)
            .chain(two_extra);
        if policy.sample_side(side) == 8 {
            self.choose_b_motion_seed::<8>(
                primary,
                position,
                side,
                q,
                incumbent,
                candidates,
                policy.gain,
                audit,
            )
        } else {
            self.choose_b_motion_seed::<4>(
                primary,
                position,
                side,
                q,
                incumbent,
                candidates,
                policy.gain,
                audit,
            )
        }
    }
}
