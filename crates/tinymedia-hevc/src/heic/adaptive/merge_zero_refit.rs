use super::*;

#[derive(Clone, Copy)]
pub(super) struct MergeZeroRefit {
    pub(super) motion_policy: SameMotionPolicy,
    pub(super) minimum_bits: i64,
    pub(super) allow_qp_carry: bool,
    pub(super) trace: bool,
    pub(super) shadow: bool,
}

impl MergeZeroRefit {
    pub(super) fn for_picture(role: u8, span: u32) -> Option<Self> {
        type Settings = (u8, [u32; 2], MergeZeroRefit);
        let (roles, [first, last], policy) = (crate::scoped_once!(Option<Settings>, || {
            let setting = crate::preset::tuning_var("R237_ZERO_MERGE").ok()?;
            let mut fields = setting.split(',');
            let roles = fields.next()?.parse::<u8>().ok()?;
            let first = fields.next()?.parse::<u32>().ok()?;
            let last = fields.next()?.parse::<u32>().ok()?;
            let mut bounded = |min, max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(min,max));
            let minimum_bits = bounded(1, 256)?;
            let motion_policy = SameMotionPolicy {
                luma: bounded(0, 32)?, chroma: bounded(0, 16)?,
                chroma_bias: bounded(0, 10)?, structure: bounded(1, 20)?,
                rate_percent: bounded(1, 150)?, ..same_motion_policy()
            };
            Some((roles, [first,last], Self { minimum_bits, motion_policy,
                allow_qp_carry: fields.next() == Some("carry"),
                trace: crate::preset::tuning_var_os("R237_LOCAL_TRACE").is_some(),
                shadow: crate::preset::tuning_var_os("R237_ZERO_SHADOW").is_some(),
            }))
        }))?;
        (role & roles != 0 && (first..=last).contains(&span)).then_some(policy)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_zero_merge(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization, delta: Option<i32>,
        contexts: &Contexts, range: u16, policy: MergeZeroRefit, poc: u8,
    ) {
        let [x, y] = xy;
        let Some(motion) = contexts.predicted.as_ref().and_then(|context| context.motion.as_ref()) else { return; };
        let Tree::Temporal(incumbent) = tree else { return; };
        if incumbent.partition.is_some() || !incumbent.coded() || self.b_weight != 8
            || !policy.allow_qp_carry && delta.is_some_and(|value| value != 0)
        { return; }
        let motions = if self.bidirectional {
            let count = self.b_merge_count;
            let merges = motion.merge_b(x, y, CTU, count, self.bi_distance.unwrap(), self.temporal_merge_candidate(xy, CTU));
            merges[..count].iter().copied().map(|m| (PastMotion::default(),m)).collect::<Vec<_>>()
        } else {
            let count = self.p_merge_count;
            let merges = motion.merge_past(x, y, CTU, count);
            merges[..count].iter().copied().map(|m| (m,BMotion::COLOCATED)).collect::<Vec<_>>()
        };
        let before = contexts.count_inter_tree(range, self, xy, CTU, tree, delta);
        let Tree::Temporal(incumbent) = tree else { unreachable!() };
        let cap = incumbent.errors.iter().sum::<i64>() + before * q.lambda;
        let mut best = None;
        let mut best_gain = 0;
        for (idx,(past, between)) in motions.into_iter().enumerate() {
            let rate_units = 1 + idx as i64;
            if before - rate_units < policy.minimum_bits { continue; }
            let Some((reference, predictions)) = self.inter_prediction_for_motion(xy, CTU, past, between) else { continue; };
            let decision = SameMotionDecision { old: incumbent, predictions, rate_units,
                rate_gain: (before-rate_units) * q.lambda, policy: policy.motion_policy, cost_ceiling: cap,
            };
            let Some((samples, errors, cost)) = self.guard_skip_samples(reference, xy, CTU, q, decision) else { continue; };
            let mut unit = past_skip(past, samples, errors, cost);
            if self.bidirectional {
                unit.vector = between.vectors[0];
                unit.future = between.vectors[1];
                unit.lists = between.lists;
                unit.b_indices = between.indices;
            }
            let loss: [i64; 3] = std::array::from_fn(|c| unit.errors[c] - incumbent.errors[c]);
            let mut candidate = Tree::Temporal(Box::new(unit));
            let saved = before - contexts.count_inter_tree(range, self, xy, CTU, &mut candidate, delta);
            let gain = saved * q.lambda * policy.motion_policy.rate_percent - 100 * (2 * loss[0]+loss[1]+loss[2]);
            if saved >= policy.minimum_bits && gain > best_gain {
                best = Some((candidate,saved,loss));
                best_gain = gain;
            }
        }
        if let Some((candidate, saved, loss)) = best {
            if policy.trace {
                eprintln!("R237_ZERO\t{poc}\t{x}\t{y}\t{saved}\t{}\t{}\t{}", loss[0],loss[1],loss[2]);
            }
            if !policy.shadow { self.replace_whole_inter_motion(xy, tree, candidate); }
        }
    }
}
