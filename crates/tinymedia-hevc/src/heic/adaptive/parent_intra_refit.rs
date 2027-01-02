use super::*;

#[derive(Clone, Copy)]
pub(super) struct ParentIntraPolicy {
    pub(super) minimum_votes: u8,
    pub(super) minimum_bits: i64,
    pub(super) luma_mse_milli: i64,
    pub(super) chroma_mse_milli: i64,
    pub(super) tile_ssim_millionths: i64,
    pub(super) rate_percent: i64,
    pub(super) whole_transform: bool,
    pub(super) trace: bool,
}

impl ParentIntraPolicy {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, ParentIntraPolicy)>, || {
            let value = crate::preset::tuning_var("R370_INTRA_PARENT").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let minimum_votes = fields.next()?.parse::<u8>().ok()?.clamp(1, 4);
            let mut number = |max| fields.next()?.parse::<i64>().ok().filter(|n| (0..=max).contains(n));
            let minimum_bits = number(2000)?;
            let luma_mse_milli = number(2500)?;
            let chroma_mse_milli = number(2500)?;
            let tile_ssim_millionths = number(8000)?;
            let rate_percent = number(600)?;
            let whole_transform = match fields.next()? {
                "split" => false,
                "both" => true,
                _ => return None,
            };
            Some((roles, Self {
                minimum_votes, minimum_bits, luma_mse_milli, chroma_mse_milli,
                tile_ssim_millionths, rate_percent, whole_transform,
                trace: crate::preset::tuning_var_os("R370_PARENT_TRACE").is_some(),
            }))
        }))?;
        (roles & role != 0).then_some(policy)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_parent_intra(
        &mut self, tree: &mut Tree, xy @ [x, y]: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, policy: ParentIntraPolicy, poc: u8,
    ) {
        let Tree::Split(children) = tree else { return; };
        if x + CTU > self.planes[0].width || y + CTU > self.planes[0].height {
            return;
        }
        let mut votes = [0u8; 35];
        let mut previous_errors = [0i64; 3];
        for child in children {
            let Some(Tree::Leaf(unit)) = child.as_deref() else { return; };
            let LumaModes::Whole(mode) = unit.luma else { return; };
            votes[usize::from(mode.value)] += 1;
            for (sum, error) in previous_errors.iter_mut().zip(unit.errors) {
                *sum += error;
            }
        }
        let mut offered = (0u8..35).filter(|&mode| votes[usize::from(mode)] >= policy.minimum_votes)
            .collect::<Vec<_>>();
        if offered.is_empty() {
            return;
        }
        offered.sort_unstable_by_key(|&mode| (std::cmp::Reverse(votes[usize::from(mode)]), mode));
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, xy, CTU, tree, delta)
        };
        let previous_bits = count(self, tree);
        if previous_bits < policy.minimum_bits {
            return;
        }

        let neighbor_left = if x == 0 { 1 } else { self.intra_mode_at(x - 1, y) };
        let neighbor_top = if y % self.coding_side == 0 { 1 } else { self.intra_mode_at(x, y - 1) };
        let predicted = most_probable(neighbor_left, neighbor_top);
        let area = (CTU * CTU) as i64;
        let allow_luma = area * policy.luma_mse_milli / 1000;
        let allow_chroma = area * policy.chroma_mse_milli / 4000;
        let limits = [
            previous_errors[0] + allow_luma,
            previous_errors[1] + allow_chroma,
            previous_errors[2] + allow_chroma,
        ];
        let mut original = std::array::from_fn(|_| Vec::new());
        let mut selected_pixels = std::array::from_fn(|_| Vec::new());
        self.save(x, y, CTU, &mut original);
        let old = std::array::from_fn::<_, { CTU * CTU }, _>(|i| original[0][i] as u8);
        let source = self.planes[0].source_block::<CTU>(x, y);
        let mut selected = None;
        let mut best = 0;
        for mode in offered.into_iter().take(2) {
            let luma = IntraMode { value: mode, predicted };
            for whole in [false, true].into_iter().take(1 + usize::from(policy.whole_transform)) {
                self.clear(x, y, CTU);
                let explicit_chroma = self.choose_chroma_mode(x / 2, y / 2, CTU / 2, mode);
                let modes = [mode, chroma_mode(mode, explicit_chroma)];
                let trial = if whole {
                    self.transform(x, y, CTU, modes, q, [true; 3], None)
                } else {
                    let Some(trial) = self.split_transform(xy, CTU, modes, q, 0, i64::MAX, Some(limits))
                        else { continue; };
                    trial
                };
                if trial.errors.into_iter().zip(limits).any(|(error, limit)| error > limit)
                    || !(0..3).any(|c| trial.tree.coded(c))
                {
                    continue;
                }
                let mut alternative = Tree::Leaf(Box::new(CodingUnit {
                    luma: LumaModes::Whole(luma), explicit_chroma,
                    cost: trial.cost + q.lambda * (luma.bits() + 2 * i64::from(explicit_chroma.is_some())),
                    errors: trial.errors, transform: trial.tree,
                }));
                let saving = previous_bits - count(self, &mut alternative);
                let [dy, du, dv]: [i64; 3] = std::array::from_fn(|i| trial.errors[i] - previous_errors[i]);
                let score = saving * q.lambda * policy.rate_percent - 100 * (2 * dy + du + dv);
                if saving < 2 || score <= best {
                    continue;
                }
                let plane = &self.planes[0];
                let pixels = std::array::from_fn::<_, { CTU * CTU }, _>(|i| {
                    plane.reconstructed[(y + i / CTU) * plane.stride + x + i % CTU] as u8
                });
                let [_, worst] = luma_structure_loss(&source, &old, &pixels);
                if worst > policy.tile_ssim_millionths {
                    continue;
                }
                self.save(x, y, CTU, &mut selected_pixels);
                best = score;
                selected = Some((alternative, mode, whole, saving, [dy, du, dv]));
            }
        }
        if let Some((alternative, mode, whole, saving, loss)) = selected {
            self.restore(x, y, CTU, &selected_pixels);
            self.mark(x, y, CTU, [mode; 4], 0);
            *tree = alternative;
            if policy.trace {
                eprintln!("R370_PARENT\t{poc}\t{x}\t{y}\t{mode}\t{whole}\t{saving}\t{loss:?}");
            }
        } else {
            self.restore(x, y, CTU, &original);
        }
    }
}
