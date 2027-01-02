use super::*;

#[derive(Clone, Copy)]
pub(super) struct SameMotionPolicy {
    pub(super) p: bool,
    pub(super) b: bool,
    pub(super) luma: i64,
    pub(super) chroma: i64,
    pub(super) chroma_bias: i64,
    pub(super) structure: i64,
    pub(super) rate_percent: i64,
}

pub(super) fn same_motion_policy() -> SameMotionPolicy {
    crate::scoped_once!(SameMotionPolicy, || {
        let param = |key, default: i64| {
            crate::preset::tuning_var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
        };
        let mode = param("R115_PB_SKIP", 0);
        SameMotionPolicy {
            p: mode & 1 != 0,
            b: mode & 2 != 0,
            luma: param("R114_Y", 16),
            chroma: param("R114_C", 6),
            chroma_bias: param("R114_DC", 2),
            structure: param("R114_STRUCTURE", 8),
            rate_percent: param("R114_RATE", 65),
        }
    })
}

pub(super) enum GuardedPrediction<'a> {
    CoLocated,
    Filtered([Interpolation; 2]),
    Between {
        references: [&'a Reference; 2],
        filters: [[Interpolation; 2]; 2],
        lists: u8,
        weight: i32,
    },
}

pub(super) struct SameMotionDecision<'a> {
    pub(super) policy: SameMotionPolicy,
    pub(super) old: &'a TemporalUnit,
    pub(super) predictions: GuardedPrediction<'a>,
    pub(super) rate_units: i64,
    pub(super) rate_gain: i64,
    pub(super) cost_ceiling: i64,
}

pub(super) fn reconstruct_inter_prediction<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    component: usize,
    prediction: &GuardedPrediction<'_>,
) -> [[i32; N]; N] {
    let chroma = component != 0;
    match prediction {
        GuardedPrediction::CoLocated => std::array::from_fn(|dy| {
            let at = (y + dy) * plane.stride + x;
            std::array::from_fn(|dx| i32::from(reference[at + dx]))
        }),
        GuardedPrediction::Filtered(filters) => {
            filters[usize::from(chroma)].predict::<N>(reference, plane.stride)
        }
        GuardedPrediction::Between { references, filters, lists, weight } => {
            predict_b_samples::<N>(
                |i| filters[i][usize::from(chroma)]
                    .predict_internal::<N>(&references[i].planes[component],plane.stride),
                *lists, if chroma {8} else {*weight},
            )
        }
    }
}

pub(super) fn guard_prediction<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    chroma: bool,
    component: usize,
    decision: &SameMotionDecision<'_>,
    remaining: i64,
    output: &mut [u8],
) -> Option<i64> {
    let samples = reconstruct_inter_prediction::<N, _>(
        plane, reference, [x, y], component, &decision.predictions,
    );
    let source = plane.source_block::<N>(x, y);
    guard_prepared_prediction(&source, &samples, chroma, component, decision, remaining, output)
}

pub(super) fn guard_prepared_prediction<const N: usize>(
    source: &[[i32; N]; N],
    samples: &[[i32; N]; N],
    chroma: bool,
    component: usize,
    decision: &SameMotionDecision<'_>,
    remaining: i64,
    output: &mut [u8],
) -> Option<i64> {
    let prior = &decision.old.samples[component];
    let allowance = if chroma { decision.policy.chroma } else { decision.policy.luma };
    let n = (N * N) as i64;
    let weight = if chroma { 1 } else { 2 };
    let limit = decision.old.errors[component] + (n * allowance / 10).min(remaining / weight);
    let (mut error, mut bias, mut old_bias) = (0i64, 0i64, 0i64);
    for r in 0..N {
        for c in 0..N {
            let residual = i64::from(source[r][c] - samples[r][c]);
            error += residual * residual;
            if chroma {
                bias += residual;
                old_bias += i64::from(source[r][c]) - i64::from(prior[r * N + c]);
            }
        }
        if error > limit {
            return None;
        }
    }
    if chroma {
        if bias.abs() > old_bias.abs() + n * decision.policy.chroma_bias / 10 {
            return None;
        }
    } else {
        let previous = std::array::from_fn(|r| {
            std::array::from_fn(|c| i32::from(prior[r * N + c]))
        });
        if !texture_permits(source, &previous, samples, decision.policy.structure, 8) {
            return None;
        }
    }
    for (dst, &sample) in output.iter_mut().zip(samples.iter().flatten()) {
        *dst = sample as u8;
    }
    Some(error)
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn inter_prediction_at(
        &self,
        xy: [usize; 2],
        side: usize,
        unit: &TemporalUnit,
    ) -> Option<(&Reference, GuardedPrediction<'_>)> {
        if unit.b_rectangles.is_some() {
            return None;
        }
        self.inter_prediction_for_motion(xy, side, PastMotion { vector: unit.vector, older: unit.older }, unit.b_motion())
    }

    pub(super) fn inter_prediction_for_motion(
        &self,
        xy: [usize; 2],
        side: usize,
        past: PastMotion,
        between: BMotion,
    ) -> Option<(&Reference, GuardedPrediction<'_>)> {
        let reference = if past.older { self.older_reference? } else { self.reference? };
        let vector = past.vector;
        let prediction = if let Some(references) = self.bi {
            let references = self.selected_b_references(references, between.indices);
            if between == BMotion::COLOCATED {
                GuardedPrediction::CoLocated
            } else {
                let filters = [
                    self.motion_filters(references[0], xy, side, between.vectors[0])?,
                    self.motion_filters(references[1], xy, side, between.vectors[1])?,
                ];
                GuardedPrediction::Between {
                    references: references.map(|reference| self.motion_reference(reference)),
                    filters, lists: between.lists, weight: self.b_weight,
                }
            }
        } else if vector == Vector::ZERO {
            GuardedPrediction::CoLocated
        } else {
            GuardedPrediction::Filtered(self.motion_filters(reference, xy, side, vector)?)
        };
        Some((reference, prediction))
    }

    pub(super) fn same_motion_skip(
        &self,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        old: &TemporalUnit,
    ) -> Option<TemporalUnit> {
        let policy = same_motion_policy();
        if !self.use_inter_neighbours || !(if self.bidirectional { policy.b } else { policy.p }) {
            return None;
        }
        if !old.coded() || old.partition.as_ref().is_some_and(|p| p.motion_partition) {
            return None;
        }
        let vector = old.vector;
        let rate_units = 5 + vector.estimated_bits() + i64::from(old.older)
            + i64::from(old.b_indices[0] + old.b_indices[1])
            + if self.bidirectional { old.future.estimated_bits() } else { 0 };
        let coded_distortion = old.errors.iter().sum::<i64>();
        let rate_gain = old.cost - coded_distortion - rate_units * q.lambda;
        if rate_gain <= 0 {
            return None;
        }
        let (reference, predictions) = self.inter_prediction_at([x, y], side, old)?;
        let decision = SameMotionDecision { policy, old, predictions, rate_units, rate_gain, cost_ceiling: old.cost };
        let (samples, errors, cost) = self.guard_skip_samples(reference, [x, y], side, q, decision)?;
        Some(TemporalUnit {
            b_rectangles: None,
            vector, older: old.older, future: old.future, lists: old.lists, b_indices: old.b_indices, errors, cost,
            partition: None, transform: None,
            samples,
            blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
        })
    }

    pub(super) fn guard_skip_samples(&self, reference: &Reference, [x, y]: [usize; 2], side: usize,
                          q: Quantization, decision: SameMotionDecision<'_>) -> Option<([Vec<u8>; 3], [i64; 3], i64)> {
        let choose = |component: usize, remaining: i64, output: &mut [u8]| {
            let chroma = component != 0;
            let shift = usize::from(chroma);
            let plane = &self.planes[component];
            let from = if matches!(decision.predictions, GuardedPrediction::Filtered(_)) {
                &self.motion_reference(reference).planes[component]
            } else {
                &reference.planes[component]
            };
            let pos = [x >> shift, y >> shift];
            match side >> shift {
                4 => guard_prediction::<4, _>(plane, from, pos, chroma, component, &decision, remaining, output),
                8 => guard_prediction::<8, _>(plane, from, pos, chroma, component, &decision, remaining, output),
                16 => guard_prediction::<16, _>(plane, from, pos, chroma, component, &decision, remaining, output),
                32 => guard_prediction::<32, _>(plane, from, pos, chroma, component, &decision, remaining, output),
                _ => None,
            }
        };
        let rate_budget = decision.rate_gain * decision.policy.rate_percent;
        if rate_budget < 0 {
            return None;
        }
        let mut remaining = rate_budget / 100;
        let mut luma = [0; CTU * CTU];
        let mut cb = [0; CTU * CTU / 4];
        let mut cr = [0; CTU * CTU / 4];
        let area = side * side;
        let mut planes = [&mut luma[..area], &mut cb[..area / 4], &mut cr[..area / 4]];
        let mut errors = [0; 3];
        for (component, output) in planes.iter_mut().enumerate() {
            if component != 0 && self.neutral_chroma { continue; }
            let error = choose(component, remaining, output)?;
            let weight = if component == 0 { 2 } else { 1 };
            remaining -= weight * (error - decision.old.errors[component]).max(0);
            errors[component] = error;
        }
        let cost = errors.iter().sum::<i64>() + decision.rate_units * q.lambda;
        (cost < decision.cost_ceiling).then(|| (planes.map(|samples| samples.to_vec()), errors, cost))
    }
}
