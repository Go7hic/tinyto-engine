use super::*;

#[derive(Clone, Copy)]
pub(super) struct MergeRateFit {
    pub(super) mode: u8,
    pub(super) minimum_bits: i64,
    pub(super) guard: SameMotionPolicy,
    pub(super) trace: bool,
}

impl MergeRateFit {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, fit) = (crate::scoped_once!(Option<(u8, MergeRateFit)>, || {
            let value = crate::preset::tuning_var("R386_ZERO_MERGE").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()?;
            let mode = fields.next()?.parse::<u8>().ok()? & 3;
            let mut bounded = |min, max| fields.next()?.parse::<i64>().ok()
                .map(|value| value.clamp(min, max));
            let minimum_bits = bounded(1, 24)?;
            let guard = SameMotionPolicy {
                luma: bounded(0, 30)?,
                chroma: bounded(0, 20)?,
                chroma_bias: bounded(0, 8)?,
                structure: bounded(0, 60)?,
                rate_percent: bounded(10, 200)?,
                ..same_motion_policy()
            };
            Some((roles, Self { mode, minimum_bits, guard,
                trace: crate::preset::tuning_var_os("R386_ZERO_MERGE_TRACE").is_some() }))
        }))?;
        (role & roles != 0 && fit.mode != 0).then_some(fit)
    }
}

pub(super) struct ZeroMergeOffers {
    pub(super) motions: [BMotion; MAX_P_MERGE_CANDIDATES],
    pub(super) count: usize,
    pub(super) old_bits: i64,
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn zero_merge_offers(&self, xy: [usize; 2], side: usize, past: PastMotion,
        between: BMotion, fit: MergeRateFit,
    ) -> Option<ZeroMergeOffers> {
        if !matches!(side, 8 | 16 | 32) { return None; }
        let (motions, count, old_bits) = if self.bidirectional {
            let motions = self.b_spatial_merge(xy, side)?;
            let count = self.b_merge_count;
            if motions[..count].contains(&between) {
                return None;
            }
            let predictors = self.b_predictors(xy, side);
            let bits = b_signal_bits_with_merge(between, None, Some(&predictors), count);
            let mut offers = [BMotion::COLOCATED; MAX_P_MERGE_CANDIDATES];
            offers[..motions.len()].copy_from_slice(&motions);
            (offers, count, bits)
        } else {
            if self.p_spatial.is_empty() { return None; }
            let motions = self.past_merges(xy, side);
            let count = self.p_merge_count;
            if motions[..count].contains(&past) {
                return None;
            }
            let bits = 4 + i64::from(past.older)
                + crate::heic::motion::past_vector_bins(past.vector, self.p_spatial_predictors(xy, side, past.older));
            (motions.map(BMotion::from_past), count, bits)
        };
        if old_bits <= fit.minimum_bits {
            return None;
        }
        Some(ZeroMergeOffers { motions, count, old_bits })
    }

    pub(super) fn fit_zero_copy(&self, xy: [usize; 2], side: usize, q: Quantization,
        errors: [i64; 3], fit: MergeRateFit,
    ) -> Option<TemporalUnit> {
        let past = PastMotion::default();
        let offers = self.zero_merge_offers(xy, side, past, BMotion::COLOCATED, fit)?;
        let reference = self.reference?;
        let samples = std::array::from_fn(|component| {
            let sub = usize::from(component != 0);
            let [x, y] = xy.map(|coordinate| coordinate >> sub);
            let size = side >> sub;
            let stride = self.planes[component].stride;
            let mut samples = Vec::with_capacity(size * size);
            for row in y..y + size {
                let offset = row * stride + x;
                samples.extend_from_slice(&reference.planes[component][offset..offset + size]);
            }
            samples
        });
        let cost = errors.iter().sum::<i64>() + offers.old_bits * q.lambda;
        let mut old = past_skip(past, samples, errors, cost);
        if self.bidirectional { old.lists = BMotion::COLOCATED.lists; }
        self.fit_offered_zero_merge(xy, side, q, &old, offers, fit, true)
    }

    pub(super) fn fit_zero_motion(&self, xy: [usize; 2], side: usize, q: Quantization,
        old: &TemporalUnit, fit: MergeRateFit,
    ) -> Option<TemporalUnit> {
        if old.coded() || old.b_rectangles.is_some() { return None; }
        let past = PastMotion { vector: old.vector, older: old.older };
        let offers = self.zero_merge_offers(xy, side, past, old.b_motion(), fit)?;
        self.fit_offered_zero_merge(xy, side, q, old, offers, fit, false)
    }

    pub(super) fn fit_offered_zero_merge(&self, xy: [usize; 2], side: usize, q: Quantization,
        old: &TemporalUnit, offers: ZeroMergeOffers, fit: MergeRateFit, copy: bool,
    ) -> Option<TemporalUnit> {
        let old_error = old.errors.iter().sum::<i64>();
        let mut best = None;
        let mut best_gain = 0;
        for (index, between) in offers.motions.into_iter().take(offers.count).enumerate() {
            if offers.motions[..index].contains(&between) { continue; }
            let rate_units = 1 + index as i64;
            let saved = offers.old_bits - rate_units;
            if saved < fit.minimum_bits { continue; }
            let past = if self.bidirectional { PastMotion::default() } else { between.as_past() };
            let Some((reference, predictions)) = self.inter_prediction_for_motion(xy, side, past, between)
                else { continue; };
            let decision = SameMotionDecision {
                policy: fit.guard, old, predictions, rate_units, rate_gain: saved * q.lambda,
                cost_ceiling: old_error + offers.old_bits * q.lambda,
            };
            let Some((samples, errors, cost)) = self.guard_skip_samples(reference, xy, side, q, decision)
                else { continue; };
            let loss: [i64; 3] = std::array::from_fn(|component| errors[component] - old.errors[component]);
            let gain = saved * q.lambda * fit.guard.rate_percent - 100 * (2 * loss[0] + loss[1] + loss[2]);
            if gain <= best_gain { continue; }
            let mut unit = past_skip(past, samples, errors, cost);
            if self.bidirectional {
                unit.vector = between.vectors[0];
                unit.future = between.vectors[1];
                unit.lists = between.lists;
                unit.b_indices = between.indices;
            }
            best = Some((unit, saved, loss));
            best_gain = gain;
        }
        best.map(|(unit, saved, loss)| {
            if fit.trace {
                eprintln!("R386_ZERO_MERGE\t{side}\t{}\t{}\t{saved}\t{loss:?}",
                    u8::from(copy), u8::from(self.bidirectional));
            }
            unit
        })
    }
}

// Leave intra available in blocks whose decoded inter prediction exceeds a
// channel's error budget. B roles can be tested independently of P pictures.
#[derive(Clone, Copy)]
pub(super) struct GuardedBInter {
    pub(super) mse_milli: [i64; 3],
}

impl GuardedBInter {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let limits = (&crate::scoped_once!(Vec<(u8, GuardedBInter)>, || {
            let Ok(value) = crate::preset::tuning_var("R386_B_INTER_GUARD") else {
                return Vec::new();
            };
            value.split(';').filter_map(|entry| {
                let mut fields = entry.split(',');
                let roles = fields.next()?.parse::<u8>().ok()?;
                let mut mse_milli = [0; 3];
                for limit in &mut mse_milli {
                    *limit = fields.next()?.parse::<i64>().ok()?.clamp(0, 64_000);
                }
                Some((roles, Self { mse_milli }))
            }).collect()
        }));
        limits.iter().rev().find_map(|(roles, policy)| (*roles & role != 0).then_some(*policy))
    }

    pub(super) fn admits(self, side: usize, errors: [i64; 3]) -> bool {
        let samples = (side * side) as i64;
        let areas = [samples, samples / 4, samples / 4];
        errors.into_iter().zip(self.mse_milli).zip(areas).all(|((error, limit), area)| {
            error * 1000 <= limit * area
        })
    }
}
