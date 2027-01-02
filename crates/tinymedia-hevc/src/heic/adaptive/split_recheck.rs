use super::*;

#[derive(Clone, Copy)]
pub(super) struct SplitRecheck {
    pub(super) roles: u8,
    pub(super) modes: u8,
    pub(super) luma_milli: i64,
    pub(super) tile_ssim_loss: i64,
    pub(super) minimum_bits: i64,
    pub(super) motion_spread: u16,
    pub(super) trace: bool,
}

impl SplitRecheck {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        (crate::scoped_once!(Option<SplitRecheck>, || {
            let raw = crate::preset::tuning_var("R380_SPLIT_RECHECK").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 12;
            let modes = fields.next()?.parse::<u8>().ok()? & 3;
            let luma_milli = fields.next()?.parse::<i64>().ok()?.clamp(0, 1_600);
            let tile_ssim_loss = fields.next()?.parse::<i64>().ok()?.clamp(0, 6_000);
            let minimum_bits = fields.next()?.parse::<i64>().ok()?.clamp(1, 64);
            let motion_spread = fields.next()?.parse::<u16>().ok()?.min(32);
            let trace = crate::preset::tuning_var("R380_SPLIT_TRACE").as_deref() == Ok("1");
            fields.next().is_none().then_some(Self {
                roles, modes, luma_milli, tile_ssim_loss, minimum_bits, motion_spread, trace,
            })
        })).filter(|policy| policy.roles & role != 0 && policy.modes != 0)
    }
}

pub(super) fn common_parent_motion(motions: [BMotion; 4], spread: u16) -> Option<BMotion> {
    let first = motions[0];
    if motions.iter().any(|motion| motion.lists != first.lists || motion.indices != first.indices) {
        return None;
    }
    let distance = |a: BMotion, b: BMotion| {
        (0..2).filter(|&list| a.uses(list)).map(|list| {
            let (a, b) = (a.vectors[list], b.vectors[list]);
            a.x.abs_diff(b.x).max(a.y.abs_diff(b.y))
        }).max().unwrap_or(0)
    };
    motions.into_iter().filter_map(|motion| {
        let distances = motions.map(|other| distance(motion, other));
        distances.iter().all(|&n| n <= spread)
            .then(|| (distances.into_iter().map(u32::from).sum::<u32>(), motion))
    }).min_by_key(|&(distance, _)| distance).map(|(_, motion)| motion)
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn recheck_split_residual(
        &mut self, tree: &mut Tree, [x, y]: [usize; 2], q: Quantization, contexts: &Contexts,
        range: u16, delta: Option<i32>, policy: SplitRecheck, poc: u8,
    ) {
        let Tree::Split(children) = tree else { return; };
        let supported = |child: &Tree| match child {
            Tree::Temporal(unit) => unit.partition.is_none() && unit.b_rectangles.is_none(),
            Tree::Copy(0) => true,
            _ => false,
        };
        if !children.iter().all(|child| child.as_deref().is_some_and(supported)) {
            return;
        }
        let coded = children.iter().filter(|child| matches!(child.as_deref(),
            Some(Tree::Temporal(unit)) if matches!(unit.blocks[0].coefficients, Some(Coefficients::N16(_)))
                && unit.transform.is_none())).count();
        if coded == 0 {
            return;
        }
        let xy = [x, y];
        let count = |picture: &Self, tree: &mut Tree| contexts.count_inter_tree(range, picture, xy, CTU, tree, delta);
        let qualifies = |saved, added_error| {
            saved >= policy.minimum_bits && added_error <= saved * q.lambda
        };
        if policy.modes & 2 != 0 && coded >= 2 {
            let motions = children.each_ref().map(|child| match child.as_deref().unwrap() {
                Tree::Temporal(unit) => unit.b_motion(),
                Tree::Copy(_) => BMotion::COLOCATED,
                _ => unreachable!(),
            });
            if let Some(motion) = common_parent_motion(motions, policy.motion_spread) {
                let errors = self.tree_rate_errors(tree, xy, CTU);
                let ceiling = tree.cost() + tree.cost() / 8;
                if let Some(references) = self.bi {
                    let refs = self.selected_b_references(references, motion.indices);
                    if let Some(unit) = self.solve_b_motion_with_errors(refs, xy, CTU, q, errors,
                        motion, false, ceiling, None)
                    {
                        let loss = std::array::from_fn::<_, 3, _>(|i| unit.errors[i] - errors[i]);
                        if loss[0] <= (CTU * CTU) as i64 * policy.luma_milli / 1_000
                            && loss[1] <= 0 && loss[2] <= 0
                        {
                            let plane = &self.planes[0];
                            let old: [u8; CTU * CTU] = std::array::from_fn(|i| {
                                plane.reconstructed[(y + i / CTU) * plane.stride + x + i % CTU] as u8
                            });
                            let source = plane.source_block::<CTU>(x, y);
                            let [_, peak] = luma_structure_loss(&source, &old, &unit.samples[0]);
                            if peak <= policy.tile_ssim_loss {
                                let mut parent = Tree::Temporal(Box::new(unit));
                                let saved = count(self, tree) - count(self, &mut parent);
                                let accepted = qualifies(saved, 2 * loss[0] + loss[1] + loss[2]);
                                if policy.trace {
                                    eprintln!("R380_PARENT\t{poc}\t{x}\t{y}\t{coded}\t{saved}\t{}\t{peak}\t{}",
                                        loss[0], u8::from(accepted));
                                }
                                if accepted {
                                    let Tree::Temporal(ref unit) = parent else { unreachable!(); };
                                    self.write_inter_neighbours(xy, CTU, Some(unit));
                                    self.mark(x, y, CTU, [1; 4], 0);
                                    if !self.b_spatial.is_empty() {
                                        for row in (y..y + CTU).step_by(MIN_CU) {
                                            let at = self.index(x, row);
                                            self.b_spatial[at..at + CTU / MIN_CU].fill(Some(motion));
                                        }
                                    }
                                    *tree = parent;
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
        if policy.modes & 1 == 0 {
            return;
        }
        let Tree::Split(children) = tree else { return; };
        const SIDE: usize = CTU / 2;
        let omit = ResidualOmissionPolicy {
            planes: 1, allowance: [(policy.luma_milli + 99) / 100, 0], bias: 18, structure: 12,
            min_bits: policy.minimum_bits, rate_percent: 100, minimum_forecast_step: 0,
            split_transform: false,
        };
        let locations = CHILDREN.map(|(dx, dy)| [x + dx * SIDE, y + dy * SIDE]);
        let offered: [Option<PlaneOmission>; 4] = std::array::from_fn(|i| {
            let child = &children[i];
            let xy = locations[i];
            let Tree::Temporal(unit) = child.as_deref()? else { return None; };
            if unit.transform.is_some() || !matches!(unit.blocks[0].coefficients, Some(Coefficients::N16(_))) {
                return None;
            }
            let [trial, _, _] = self.residual_omission_test(xy, SIDE, unit, Some(omit))?;
            let trial = trial?;
            let source = self.planes[0].source_block::<SIDE>(xy[0], xy[1]);
            let [_, peak] = luma_structure_loss(&source, &unit.samples[0], &trial.samples);
            (peak <= policy.tile_ssim_loss
                && (trial.sse - unit.errors[0]) * 1_000 <= policy.luma_milli * (SIDE * SIDE) as i64)
                .then_some(trial)
        });
        if offered.iter().all(Option::is_none) {
            return;
        }
        let mut alternate = Tree::Split(children.clone());
        let Tree::Split(parts) = &mut alternate else { unreachable!(); };
        let mut error = 0;
        let mut mask = 0u8;
        for (i, (child, offer)) in parts.iter_mut().zip(offered).enumerate() {
            let Some(trial) = offer else { continue; };
            let Some(Tree::Temporal(unit)) = child.as_deref_mut() else { unreachable!(); };
            let loss = trial.sse - unit.errors[0];
            error += loss;
            mask |= 1 << i;
            unit.blocks[0].coefficients = None;
            unit.samples[0] = trial.samples;
            unit.errors[0] = trial.sse;
            unit.cost += loss;
        }
        let saved = count(self, tree) - count(self, &mut alternate);
        let accepted = qualifies(saved, 2 * error);
        if policy.trace {
            eprintln!("R380_OMIT\t{poc}\t{x}\t{y}\t{mask}\t{saved}\t{error}\t{}", u8::from(accepted));
        }
        if accepted {
            let Tree::Split(parts) = &alternate else { unreachable!(); };
            for (i, (child, xy)) in parts.iter().zip(locations).enumerate() {
                if mask & (1 << i) != 0 {
                    let Some(Tree::Temporal(unit)) = child.as_deref() else { unreachable!(); };
                    self.write_inter_neighbours(xy, SIDE, Some(unit));
                }
            }
            *tree = alternate;
        }
    }
}

#[test]
fn parent_motion_uses_a_child_vector_on_the_same_references() {
    let at = |x| BMotion { vectors: [Vector { x, y: 0 }; 2], ..BMotion::COLOCATED };
    let vectors = [at(-4), at(0), at(1), at(5)];
    assert!(common_parent_motion(vectors, 5).is_some_and(|v| v == at(0)));
    assert!(common_parent_motion(vectors, 4).is_none());
    let different = BMotion { lists: 1, ..at(0) };
    assert!(common_parent_motion([at(0), at(0), at(0), different], 32).is_none());
}
