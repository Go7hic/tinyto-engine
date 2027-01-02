use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorModePolicy {
    pub(super) minimum_bits: i64,
    pub(super) loss_per_hundred: i64,
    pub(super) spans: [u32; 2],
    pub(super) intra: bool,
    pub(super) check_coded: bool,
    pub(super) rate: i64,
    pub(super) trace: bool,
}

pub(super) fn anchor_mode_policy(span: u32, bidirectional: bool) -> Option<AnchorModePolicy> {
    let [p_inter, intra, b_inter] = (&crate::scoped_once!([Option<AnchorModePolicy>; 3], || [
        (false, "R299_P_MODE", "R299_P_MODE_TRACE"),
        (true, "R186_ANCHOR_INTRA", "R186_MODE_TRACE"),
        (false, "R184_ANCHOR_MODE", "R184_MODE_TRACE"),
    ].map(|(intra, key, trace_key)| {
        let value = crate::preset::tuning_var(key).ok()?;
        let mut fields = value.split(',');
        let minimum_bits = fields.next()?.parse::<i64>().ok()?.clamp(1, 256);
        let loss_per_hundred = fields.next()?.parse::<i64>().ok()?.clamp(0, 100);
        let spans = [fields.next()?.parse().ok()?, fields.next()?.parse().ok()?];
        let rate = fields.next().and_then(|v| v.parse::<i64>().ok()).unwrap_or(100).clamp(10, 400);
        Some(AnchorModePolicy {
            minimum_bits, loss_per_hundred, spans, intra,
            check_coded: intra && fields.next() == Some("coded"),
            rate, trace: crate::preset::tuning_var(trace_key).as_deref() == Ok("1"),
        })
    })));
    let choices = if bidirectional { [intra, b_inter] } else { [p_inter, intra] };
    choices.into_iter().flatten().find(|policy| (policy.spans[0]..=policy.spans[1]).contains(&span)).copied()
}

#[derive(Clone, Copy)]
pub(super) struct AnchorModeComparison<'a> {
    pub(super) policy: AnchorModePolicy,
    pub(super) contexts: &'a Contexts,
    pub(super) range: u16,
    pub(super) delta: Option<i32>,
    pub(super) poc: u8,
    pub(super) guard: Option<AnchorModeGuard>,
    pub(super) used_chroma: &'a std::cell::Cell<[i64; 2]>,
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn compare_anchor_mode(
        &self, xy: [usize; 2], side: usize, q: Quantization,
        temporal: &mut Option<TemporalUnit>, intra: &mut Option<CodingUnit>,
        prefer_temporal: bool, comparison: AnchorModeComparison<'_>,
    ) -> bool {
        debug_assert_eq!(side, CTU);
        let policy = comparison.policy;
        if prefer_temporal != policy.intra {
            return prefer_temporal;
        }
        let (Some(inter), Some(spatial)) = (temporal.as_ref(), intra.as_ref()) else {
            return prefer_temporal;
        };
        let loss: [i64; 3] = std::array::from_fn(|c| {
            let delta = inter.errors[c] - spatial.errors[c];
            if prefer_temporal { -delta } else { delta }
        });
        let allowance = (side * side) as i64 * policy.loss_per_hundred / 100;
        if loss[0] > allowance || loss[1] > allowance / 4 || loss[2] > allowance / 4 {
            return prefer_temporal;
        }

        let reserve = if let Some(guard) = comparison.guard {
            debug_assert!(!prefer_temporal);
            let Some(next) = self.anchor_mode_guard(
                xy, inter, loss, guard, comparison.used_chroma.get(),
            ) else {
                if policy.trace {
                    eprintln!("R381_ANCHOR_VETO\t{}\t{}\t{}\t{}\t{}\t{}",
                              comparison.poc, xy[0], xy[1], loss[0], loss[1], loss[2]);
                }
                return prefer_temporal;
            };
            Some(next)
        } else {
            None
        };

        let mut spatial = Tree::Leaf(Box::new(intra.take().unwrap()));
        let mut inter = Tree::Temporal(Box::new(temporal.take().unwrap()));
        let bits = |tree: &mut Tree| comparison.contexts.count_inter_tree(
            comparison.range, self, xy, side, tree, comparison.delta,
        );
        let saved = if prefer_temporal {
            let original = bits(&mut inter);
            original - bits(&mut spatial)
        } else {
            let original = bits(&mut spatial);
            original - bits(&mut inter)
        };
        let gain = anchor_mode_gain(saved, loss, q.lambda, policy);
        let eligible = gain.is_some();

        let Tree::Leaf(mut spatial) = spatial else { unreachable!() };
        let Tree::Temporal(mut inter) = inter else { unreachable!() };
        if let Some(gain) = gain {
            if let Some(chroma) = reserve {
                // Reserve against the frame even if subsequent split search
                // chooses another mode. Discarded trials cannot grant credit.
                comparison.used_chroma.set(chroma);
            }
            // Keep the split comparison in the same cost scale as the
            // provisional mode choice.
            if prefer_temporal {
                spatial.cost = (inter.cost - gain).max(spatial.errors.iter().sum::<i64>() + q.lambda);
            } else {
                inter.cost = (spatial.cost - gain).max(inter.errors.iter().sum::<i64>() + q.lambda);
            }
        }
        if policy.trace {
            let tag = if policy.intra { "R186_MODE" }
                else if self.bidirectional { "R184_MODE" } else { "R299_P_MODE" };
            eprintln!("{tag}\t{}\t{}\t{}\t{saved}\t{}\t{}\t{}\t{eligible}",
                comparison.poc, xy[0], xy[1], loss[0], loss[1], loss[2]);
        }
        *temporal = Some(*inter);
        *intra = Some(*spatial);
        prefer_temporal ^ eligible
    }
}


pub(super) fn anchor_mode_gain(saved_bits: i64, loss: [i64; 3], lambda: i64, policy: AnchorModePolicy) -> Option<i64> {
    let improvement = saved_bits * lambda * policy.rate / 100 - (2 * loss[0] + loss[1] + loss[2]);
    (saved_bits >= policy.minimum_bits && improvement > 0).then_some(improvement)
}

#[cfg(test)]
#[test]
fn anchor_mode_threshold_uses_rounded_cabac_bits() {
    let policy = AnchorModePolicy { minimum_bits: 4, loss_per_hundred: 5, spans: [3, 10],
        intra: true, check_coded: false, rate: 100, trace: false };
    assert_eq!(anchor_mode_gain(4, [5, 1, 0], 11, policy), Some(33));
    assert_eq!(anchor_mode_gain(3, [0; 3], 11, policy), None);
    assert_eq!(anchor_mode_gain(4, [30, 1, 0], 11, policy), None);
}
