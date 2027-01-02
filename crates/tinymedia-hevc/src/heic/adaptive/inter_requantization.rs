use super::*;

#[derive(Clone, Copy)]
pub(super) struct InterRequantization {
    pub(super) step: u8,
    pub(super) minimum_gain: i64,
    pub(super) error: [i64; 2],
    pub(super) structure: i64,
    pub(super) rate_percent: i64,
}

pub(super) fn inter_requantization(role: u8) -> Option<InterRequantization> {
    (&crate::scoped_once!(Option<(u8, InterRequantization)>, || {
        let value = crate::preset::tuning_var("R142_REQUANTIZE").ok()?;
        let mut fields = value.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        let step = fields.next()?.parse::<u8>().ok()?.clamp(1, 4);
        let mut limit = |min, max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(min, max));
        Some((roles, InterRequantization {
            step, minimum_gain: limit(1, 255)?,
            error: [limit(0, 100)?, limit(0, 100)?],
            structure: limit(0, 60)?,
            rate_percent: limit(0, 300)?,
        }))
    })).filter(|(roles, _)| roles & role != 0).map(|(_, policy)| policy)
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn requantize_inter_ctu(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization,
        [original_qp, new_qp, prev_qp]: [u8; 3],
        contexts: &Contexts, range: u16, policy: InterRequantization,
    ) -> bool {
        let Tree::Temporal(current) = tree else { return false; };
        if !current.coded() || current.partition.is_some() || current.transform.is_some()
            || current.cost < policy.minimum_gain * q.lambda {
            return false;
        }
        let delta = |qp| Some(i32::from(qp) - i32::from(prev_qp));
        // This cheaper estimate avoids solving another residual when even
        // removing every coefficient cannot pay the configured minimum.
        if contexts.inter_residual_bits(range, CTU, current, delta(original_qp), self.options.transform_skip)
            <= policy.minimum_gain {
            return false;
        }
        let errors = current.errors;
        let trial = if let Some(primary) = self.bi {
            let motion = current.b_motion();
            let refs = self.selected_b_references(primary, motion.indices);
            self.solve_b_motion(refs, xy, CTU, q, current, motion, false, i64::MAX)
        } else {
            self.past_reference(PastMotion { vector: current.vector, older: current.older })
                .and_then(|reference| self.p_fixed_motion(reference, xy, CTU, q, current.vector))
        };
        let Some(mut trial) = trial else { return false; };
        trial.older = current.older;
        if trial.errors.into_iter().zip(errors).enumerate().any(|(i, (next, old))| {
            let chroma = i != 0;
            let area = (CTU * CTU) as i64 >> if chroma { 2 } else { 0 };
            10 * (next - old) > area * policy.error[usize::from(chroma)]
        }) {
            return false;
        }
        let structure = policy.structure == 0 || {
            let source = self.planes[0].source_block::<CTU>(xy[0], xy[1]);
            let unpack = |samples: &[u8]| std::array::from_fn(|r| {
                std::array::from_fn(|c| i32::from(samples[r * CTU + c]))
            });
            texture_permits(&source, &unpack(&current.samples[0]), &unpack(&trial.samples[0]),
                policy.structure, 8)
        };
        if !structure {
            return false;
        }
        let distortion = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
        let error_delta = distortion(trial.errors) - distortion(errors);
        let mut candidate = Tree::Temporal(Box::new(trial));
        let previous_bits = contexts.count_inter_tree(range, self, xy, CTU, tree, delta(original_qp));
        let candidate_bits = contexts.count_inter_tree(range, self, xy, CTU, &mut candidate, delta(new_qp));
        let saved = previous_bits - candidate_bits;
        if saved < policy.minimum_gain || saved * q.lambda * policy.rate_percent / 100 <= error_delta {
            return false;
        }
        let Tree::Temporal(unit) = &candidate else { unreachable!(); };
        self.write_inter_neighbours(xy, CTU, Some(unit));
        *tree = candidate;
        true
    }
}
