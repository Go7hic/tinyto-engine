use super::*;

#[derive(Clone, Copy)]
pub(super) struct TreeRatePolicy {
    pub(super) roles: u8,
    pub(super) search_slack_percent: i64,
    pub(super) loss_milli: i64,
    pub(super) rate_percent: i64,
    pub(super) shadow: bool,
    pub(super) trace: bool,
    pub(super) expanded: Option<ExpandedSplit>,
}

#[derive(Clone, Copy)]
pub(super) struct ExpandedSplit {
    pub(super) rate_divisor: i64,
    pub(super) tile_ssim_loss: i64,
    pub(super) bidirectional: bool,
}

impl TreeRatePolicy {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        (crate::scoped_once!(Option<TreeRatePolicy>, || {
            let expanded = crate::preset::tuning_var("R243_COMPOUND_SPLIT").ok().map(|raw| (raw, true))
                .or_else(|| crate::preset::tuning_var("R241_GUARDED_P_SPLIT").ok().map(|raw| (raw, false)));
            if let Some((raw, bidirectional)) = expanded {
                let mut fields = raw.split(',');
                let roles = if bidirectional { fields.next()?.parse::<u8>().ok()? & 6 } else { 2 };
                let mut number = |minimum, maximum| {
                    fields.next()?.parse::<i64>().ok().map(|value| value.clamp(minimum, maximum))
                };
                return Some(Self {
                    roles,
                    search_slack_percent: 12,
                    expanded: Some(ExpandedSplit {
                        rate_divisor: number(4, 16)?,
                        tile_ssim_loss: number(0, 5000)?,
                        bidirectional,
                    }),
                    loss_milli: number(0, 2000)?,
                    rate_percent: number(100, 300)?,
                    shadow: false,
                    trace: crate::preset::tuning_var_os("R235_TREE_TRACE").is_some(),
                });
            }
            let raw = crate::preset::tuning_var("R235_TREE_RATE").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let mut number = |minimum, maximum| {
                fields.next()?.parse::<i64>().ok().map(|value| value.clamp(minimum, maximum))
            };
            Some(Self {
                roles,
                search_slack_percent: number(0, 40)?,
                loss_milli: number(0, 4000)?,
                rate_percent: number(20, 600)?,
                shadow: fields.next() == Some("shadow"),
                trace: crate::preset::tuning_var_os("R235_TREE_TRACE").is_some(),
                expanded: None,
            })
        }))
        .filter(|policy| policy.roles & role != 0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct TreeRateComparison<'a> {
    pub(super) policy: TreeRatePolicy,
    pub(super) contexts: &'a Contexts,
    pub(super) range: u16,
    pub(super) delta: Option<i32>,
    pub(super) poc: u8,
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn compare_expanded_split(
        &self, origin: [usize; 2], q: Quantization, parent: &mut Tree, split: &mut Tree,
        trial: TreeRateComparison<'_>, unsplit_luma: &[i16],
    ) -> bool {
        let Some(guard) = trial.policy.expanded else { return false; };
        let before = self.tree_rate_errors(parent, origin, CTU);
        let after = self.tree_rate_errors(split, origin, CTU);
        let loss = std::array::from_fn(|component| after[component] - before[component]);
        let luma_allowance = (CTU * CTU) as i64 * trial.policy.loss_milli / 1000;
        if loss[0] > luma_allowance || loss[1] > luma_allowance / 4 || loss[2] > luma_allowance / 4 {
            return false;
        }
        let plane = &self.planes[0];
        let [x, y] = origin;
        let new_pixels = std::array::from_fn::<_, { CTU * CTU }, _>(|i| {
            plane.reconstructed[(y + i / CTU) * plane.stride + x + i % CTU] as u8
        });
        let old_pixels = std::array::from_fn::<_, { CTU * CTU }, _>(|i| unsplit_luma[i] as u8);
        let [sum, peak] = luma_structure_loss(&plane.source_block::<CTU>(x, y), &old_pixels, &new_pixels);
        if sum > guard.tile_ssim_loss * (CTU as i64 / 8).pow(2) || peak > 3 * guard.tile_ssim_loss {
            return false;
        }
        let count = |tree| trial.contexts.count_inter_tree(trial.range, self, origin, CTU, tree, trial.delta);
        let saved = count(parent) - count(split);
        let accepted = saved >= 3 && savings_cover_distortion(saved, loss, q.lambda, trial.policy.rate_percent);
        if trial.policy.trace {
            if guard.bidirectional {
                eprintln!("R243_B_SPLIT\t{}\t{x}\t{y}\t{saved}\t{}\t{}\t{}\t{sum}\t{peak}\t{}",
                    trial.poc, loss[0], loss[1], loss[2], u8::from(accepted));
            } else {
                eprintln!("R241_P_SPLIT\t{}\t{x}\t{y}\t{saved}\t{}\t{sum}\t{peak}\t{}",
                    trial.poc, loss[0], u8::from(accepted));
            }
        }
        accepted
    }

    pub(super) fn tree_rate_errors(&self, tree: &Tree, [x, y]: [usize; 2], side: usize) -> [i64; 3] {
        match tree {
            Tree::Temporal(unit) => unit.errors,
            Tree::Leaf(unit) => unit.errors,
            Tree::Copy(_) => std::array::from_fn(|component| {
                let shift = usize::from(component != 0);
                let (x, y, side) = (x >> shift, y >> shift, side >> shift);
                let plane = &self.planes[component];
                let mut error = 0;
                for row in y..y + side {
                    for col in x..x + side {
                        let value = i32::from(plane.reconstructed[row * plane.stride + col]);
                        error += i64::from(value - plane.original(col, row)).pow(2);
                    }
                }
                error
            }),
            Tree::Split(children) => {
                let half = side / 2;
                let mut errors = [0; 3];
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    let child = child.as_ref().expect("count complete candidate");
                    let xy = [x + dx * half, y + dy * half];
                    for (total, value) in errors.iter_mut().zip(self.tree_rate_errors(child, xy, half)) {
                        *total += value;
                    }
                }
                errors
            }
        }
    }

    pub(super) fn compare_tree_rate(
        &self, origin: [usize; 2], q: Quantization, parent: &mut Tree, split: &mut Tree,
        prefer_split: bool, trial: TreeRateComparison<'_>,
    ) -> bool {
        let policy = trial.policy;
        let parent_error = self.tree_rate_errors(parent, origin, CTU);
        let split_error = self.tree_rate_errors(split, origin, CTU);
        let loss = std::array::from_fn::<_, 3, _>(|i| {
            let loss = split_error[i] - parent_error[i];
            if prefer_split { -loss } else { loss }
        });
        let limit = (CTU * CTU) as i64 * policy.loss_milli / 1000;
        let bounded = loss[0] <= limit && loss[1] <= limit / 4 && loss[2] <= limit / 4;
        if !bounded && !policy.trace {
            return prefer_split;
        }
        let count = |tree| trial.contexts.count_inter_tree(
            trial.range, self, origin, CTU, tree, trial.delta,
        );
        let parent_bits = count(parent);
        let split_bits = count(split);
        let saving = if prefer_split { split_bits - parent_bits } else { parent_bits - split_bits };
        let gain = savings_cover_distortion(saving, loss, q.lambda, policy.rate_percent);
        let changed = bounded && gain;
        if policy.trace {
            eprintln!(
                "R235_TREE\t{}\t{}\t{}\t{}\t{parent_bits}\t{split_bits}\t{}\t{}\t{}\t{}",
                trial.poc, origin[0], origin[1], u8::from(prefer_split),
                loss[0], loss[1], loss[2], u8::from(changed),
            );
        }
        prefer_split ^ (changed && !policy.shadow)
    }
}

pub(super) fn savings_cover_distortion(saving: i64, [y, cb, cr]: [i64; 3], lambda: i64, rate: i64) -> bool {
    saving > 0 && 100 * (2 * y + cb + cr) < saving * lambda * rate
}

#[cfg(test)]
#[test]
fn tree_rate_respects_the_luma_cost_and_requires_a_saving() {
    assert!(savings_cover_distortion(2, [1, 2, 3], 5, 100));
    assert!(!savings_cover_distortion(2, [4, 2, 3], 5, 100));
    assert!(!savings_cover_distortion(0, [-5, -5, -5], 5, 100));
}
