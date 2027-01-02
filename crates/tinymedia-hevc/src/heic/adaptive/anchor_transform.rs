use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorTransformRefit {
    pub(super) kinds: u8,
    pub(super) steps: u8,
    pub(super) minimum_bits: i64,
    pub(super) minimum_savings: i64,
    pub(super) error_percent: [i64; 3],
    pub(super) dc_percent: i64,
    pub(super) structure: i64,
    pub(super) minimum_span: u32,
    pub(super) position: Option<u8>,
    pub(super) trace: bool,
    pub(super) shadow: bool,
    pub(super) poc: u8,
}

impl AnchorTransformRefit {
    pub(super) fn for_picture(poc: u8, span: u32) -> Option<Self> {
        let policy = (crate::scoped_once!(Option<AnchorTransformRefit>, || {
            let value = crate::preset::tuning_var("R163_ANCHOR_TU").ok()?;
            let mut fields = value.split(',');
            let kinds = fields.next()?.parse::<u8>().ok()? & 3;
            let steps = fields.next()?.parse::<u8>().ok()? & 15;
            let mut number = |min, max| {
                fields
                    .next()?
                    .parse::<i64>()
                    .ok()
                    .map(|v| v.clamp(min, max))
            };
            let minimum_bits = number(16, 512)?;
            let minimum_savings = number(1, 64)?;
            let luma = number(90, 160)?;
            let chroma = number(90, 180)?;
            let dc_percent = number(90, 180)?;
            let structure = number(0, 100)?;
            let minimum_span = number(1, 32)? as u32;
            Some(Self {
                kinds,
                steps,
                minimum_bits,
                minimum_savings,
                error_percent: [luma, chroma, chroma],
                dc_percent,
                structure,
                minimum_span,
                position: crate::preset::tuning_var("R163_ANCHOR_POC")
                    .ok()
                    .and_then(|v| v.parse().ok()),
                trace: crate::preset::tuning_var("R163_ANCHOR_TU_TRACE").as_deref() == Ok("1"),
                shadow: crate::preset::tuning_var("R163_ANCHOR_TU_SHADOW").as_deref() == Ok("1"),
                poc: 0,
            })
        }))?;
        (policy.steps != 0
            && span >= policy.minimum_span
            && policy.position.is_none_or(|n| poc == n))
        .then_some(Self { poc, ..policy })
    }
}

#[derive(Clone, Copy)]
pub(super) enum AnchorPrediction {
    Intra {
        luma: IntraMode,
        explicit_chroma: Option<u8>,
    },
    Inter(BudgetMotion),
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_anchor_transform(
        &mut self,
        tree: &mut Tree,
        [x, y]: [usize; 2],
        [qp, previous_qp]: [u8; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        policy: AnchorTransformRefit,
    ) -> Option<(u8, Quantization)> {
        let (prediction, old_errors, was_split) = match tree {
            Tree::Leaf(unit) if policy.kinds & 1 != 0 => {
                let LumaModes::Whole(luma) = unit.luma else {
                    return None;
                };
                (
                    AnchorPrediction::Intra {
                        luma,
                        explicit_chroma: unit.explicit_chroma,
                    },
                    unit.errors,
                    matches!(unit.transform, TransformTree::Split { .. }),
                )
            }
            Tree::Temporal(unit)
                if policy.kinds & 2 != 0 && unit.coded() && unit.partition.is_none() =>
            {
                (
                    AnchorPrediction::Inter(BudgetMotion::new(unit)),
                    unit.errors,
                    unit.transform.is_some(),
                )
            }
            _ => return None,
        };
        let count = |picture: &Self, tree: &mut Tree, quantizer: u8| {
            let delta = Some(i32::from(quantizer) - i32::from(previous_qp));
            contexts.count_inter_tree(range, picture, [x, y], CTU, tree, delta)
        };
        let initial = count(self, tree, qp);
        if initial < policy.minimum_bits {
            return None;
        }
        let inter = match prediction {
            AnchorPrediction::Inter(motion) => {
                Some(self.budget_planes::<CTU, { CTU / 2 }>([x, y], motion)?)
            }
            _ => None,
        };
        let source = self.planes[0].source_block::<CTU>(x, y);
        let mut original = std::array::from_fn(|_| Vec::new());
        let mut pixels = std::array::from_fn(|_| Vec::new());
        let mut winner_pixels = std::array::from_fn(|_| Vec::new());
        self.save(x, y, CTU, &mut original);
        let old_luma: Vec<u8> = original[0].iter().map(|&sample| sample as u8).collect();
        let limits = std::array::from_fn(|c| old_errors[c] * policy.error_percent[c] / 100);
        let maximum_errors = (!policy.trace).then_some(limits);
        let mut new_luma = Vec::with_capacity(CTU * CTU);
        let mut winner = None;
        for (i, offset) in [-1i8, 0, 1, 2].into_iter().enumerate() {
            if policy.steps & (1 << i) == 0 {
                continue;
            }
            let trial_qp = qp.saturating_add_signed(offset).min(51);
            if offset != 0 && qp == trial_qp {
                continue;
            }
            let trial_q = Quantization {
                lambda: q.lambda,
                ..Quantization::new(trial_qp, 8, self.options.picture)
            };
            let (mut candidate, errors) = match prediction {
                AnchorPrediction::Intra {
                    luma,
                    explicit_chroma,
                } => {
                    let modes = [luma.value, chroma_mode(luma.value, explicit_chroma)];
                    let trial = if was_split {
                        self.clear(x, y, CTU);
                        self.transform(x, y, CTU, modes, trial_q, [true; 3], None)
                    } else {
                        let Some(half) = self.split_transform(
                            [x, y],
                            CTU,
                            modes,
                            trial_q,
                            q.lambda * 4,
                            i64::MAX,
                            maximum_errors,
                        ) else {
                            continue;
                        };
                        half
                    };
                    if !(0..3).any(|component| trial.tree.coded(component)) {
                        continue;
                    }
                    (
                        Tree::Leaf(Box::new(CodingUnit {
                            luma: LumaModes::Whole(luma),
                            explicit_chroma,
                            transform: trial.tree,
                            errors: trial.errors,
                            cost: trial.cost,
                        })),
                        trial.errors,
                    )
                }
                AnchorPrediction::Inter(motion) => {
                    let planes = inter.as_ref().unwrap();
                    let trial = if was_split {
                        let luma = planes.y.solve(trial_q, 0, self.options, Coefficients::N32);
                        if maximum_errors.is_some_and(|bounds| luma.2 > bounds[0]) {
                            continue;
                        }
                        planes.solve_from_luma(
                            trial_q,
                            self.options,
                            motion,
                            luma,
                            Coefficients::N16,
                        )
                    } else {
                        let Some(half) = planes.split_transform(
                            trial_q,
                            self.options,
                            motion,
                            Coefficients::N16,
                            Coefficients::N8,
                            maximum_errors,
                        ) else {
                            continue;
                        };
                        half
                    };
                    if !trial.coded() {
                        continue;
                    }
                    self.write_inter_neighbours([x, y], CTU, Some(&trial));
                    let errors = trial.errors;
                    (Tree::Temporal(Box::new(trial)), errors)
                }
            };
            let good_error = errors
                .into_iter()
                .zip(limits)
                .all(|(error, limit)| error <= limit);
            if !policy.trace && !good_error {
                continue;
            }
            let good_dc = self.anchor_dc_guard([x, y], &original[0], policy.dc_percent, 8);
            if !policy.trace && !(good_error && good_dc) {
                continue;
            }
            self.save(x, y, CTU, &mut pixels);
            new_luma.clear();
            new_luma.extend(pixels[0].iter().map(|&sample| sample as u8));
            let [loss_sum, loss_peak] = luma_structure_loss(&source, &old_luma, &new_luma);
            let cap = policy.structure * 200;
            let quality = good_error && good_dc && loss_sum <= cap * 16 && loss_peak <= cap * 3;
            if !quality && !policy.trace {
                continue;
            }
            let savings = initial - count(self, &mut candidate, trial_qp);
            let loss = std::array::from_fn::<_, 3, _>(|i| errors[i] - old_errors[i]);
            let score = savings * q.lambda - (2 * loss[0] + loss[1] + loss[2]);
            let allowed = quality && savings >= policy.minimum_savings && score > 0;
            if policy.trace {
                let kind = if inter.is_some() { "inter" } else { "intra" };
                eprintln!(
                    "R163_ANCHOR_TU\t{}\t{x}\t{y}\t{kind}\t{}\t{qp}\t{trial_qp}\t{initial}\t{savings}\t{}\t{}\t{}\t{loss_sum}\t{loss_peak}\t{}\t{}\t{}",
                    policy.poc,
                    u8::from(was_split),
                    loss[0],
                    loss[1],
                    loss[2],
                    u8::from(good_error),
                    u8::from(good_dc),
                    u8::from(allowed)
                );
            }
            if allowed
                && winner
                    .as_ref()
                    .is_none_or(|&(_, _, _, merit)| score > merit)
            {
                winner = Some((candidate, trial_qp, trial_q, score));
                std::mem::swap(&mut pixels, &mut winner_pixels);
            }
        }
        if let Some((candidate, trial_qp, trial_q, _)) = winner.filter(|_| !policy.shadow) {
            self.restore(x, y, CTU, &winner_pixels);
            *tree = candidate;
            if policy.trace {
                eprintln!("R163_COMMIT\t{}\t{x}\t{y}\t{qp}\t{trial_qp}", policy.poc);
            }
            Some((trial_qp, trial_q))
        } else {
            self.restore(x, y, CTU, &original);
            None
        }
    }
}
