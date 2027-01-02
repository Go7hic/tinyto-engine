use super::*;

#[derive(Clone, Copy)]
pub(super) struct PQuantizerFit {
    pub(super) step: u8,
    pub(super) luma_error_percent: i64,
    pub(super) chroma_error_percent: i64,
    pub(super) minimum_bits: i64,
    pub(super) reference_structure: Option<i64>,
    pub(super) low_frequency_error_percent: Option<i64>,
}

pub(super) fn quantizer_fit_setting(value: &str) -> Option<PQuantizerFit> {
    let mut fields = value.split(',');
    Some(PQuantizerFit {
        step: fields.next()?.parse::<u8>().ok()?.clamp(1, 4),
        luma_error_percent: fields.next()?.parse::<i64>().ok()?.clamp(0, 100),
        chroma_error_percent: fields.next()?.parse::<i64>().ok()?.clamp(0, 100),
        minimum_bits: fields.next()?.parse::<i64>().ok()?.clamp(1, 60),
        reference_structure: fields
            .next()
            .and_then(|v| v.parse::<i64>().ok())
            .map(|v| v.clamp(0, 20)),
        low_frequency_error_percent: fields
            .next()
            .and_then(|v| v.parse::<i64>().ok())
            .map(|v| v.clamp(0, 100)),
    })
}

pub(super) fn p_quantizer_fit() -> Option<PQuantizerFit> {
    crate::scoped_once!(Option<PQuantizerFit>, || quantizer_fit_setting(&crate::preset::tuning_var("R137_P_QFIT").ok()?))
}

pub(super) fn retained_quantizer_fit(span: u8) -> Option<PQuantizerFit> {
    (&crate::scoped_once!(Option<(u8, PQuantizerFit)>, || {
        let value = crate::preset::tuning_var("R161_B_QFIT").ok()?;
        let (minimum_span, setting) = value.split_once(',')?;
        Some((minimum_span.parse::<u8>().ok()?.max(3), quantizer_fit_setting(setting)?))
    })).filter(|&(minimum_span, _)| span >= minimum_span).map(|(_, policy)| policy)
}

pub(super) fn retained_tree_fit() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R161_B_FIT_TREE").as_deref() == Ok("1"))
}

pub(super) fn temporal_fit_policy() -> PQuantizerFit {
    crate::scoped_once!(PQuantizerFit, || {
        crate::preset::tuning_var("R138_TEMPORAL_FIT")
            .ok()
            .and_then(|s| quantizer_fit_setting(&s))
            .unwrap_or_else(|| quantizer_fit_setting("1,16,25,4").unwrap())
    })
}

pub(super) fn defer_p_transform() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R137_P_DEFER_TU").as_deref() == Ok("1"))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn try_p_inter_split(
        &self,
        unit: &mut TemporalUnit,
        reference: &Reference,
        xy: [usize; 2],
        side: usize,
        q: Quantization,
    ) {
        let policy = split_settings();
        if policy.min >= 16
            && side >= policy.min
            && self.use_inter_neighbours
            && !self.neutral_chroma
            && unit.coded()
            && unit.cost >= q.lambda * policy.threshold
            && unit.partition.is_none()
            && unit.transform.is_none()
        {
            self.split_inter_tu(unit, reference, xy, side, q, policy.inter_depth());
        }
    }

    pub(super) fn refit_inter_ctu(
        &mut self,
        tree: &mut Tree,
        xy: [usize; 2],
        q: Quantization,
        [previous_qp, refined_qp, predicted_qp]: [u8; 3],
        contexts: &Contexts,
        range: u16,
        policy: PQuantizerFit,
    ) -> bool {
        let Tree::Temporal(current) = tree else {
            return false;
        };
        if !current.coded() || current.partition.is_some() {
            return false;
        }
        let bits = |unit, qp| {
            contexts.inter_residual_bits(
                range,
                CTU,
                unit,
                Some(i32::from(qp) - i32::from(predicted_qp)),
                self.options.transform_skip,
            )
        };
        let current_bits = bits(current.as_ref(), previous_qp);
        if current_bits <= policy.minimum_bits {
            return false;
        }
        let mut alternate = if let Some(primary) = self.bi {
            if current.transform.is_some() {
                return false;
            }
            let motion = current.b_motion();
            let references = self.selected_b_references(primary, motion.indices);
            let Some(trial) =
                self.solve_b_motion(references, xy, CTU, q, current, motion, false, i64::MAX)
            else {
                return false;
            };
            trial
        } else {
            let Some(reference) = (if current.older {
                self.older_reference
            } else {
                self.reference
            }) else {
                return false;
            };
            let Some(mut trial) = self.p_fixed_motion(reference, xy, CTU, q, current.vector) else {
                return false;
            };
            if current.transform.is_some()
                && !self.p_fixed_split(
                    &mut trial,
                    reference,
                    xy,
                    CTU,
                    q,
                    split_settings().inter_depth() > 1,
                )
            {
                return false;
            }
            trial
        };
        let limits = [
            policy.luma_error_percent,
            policy.chroma_error_percent,
            policy.chroma_error_percent,
        ];
        if !alternate.coded()
            || alternate
                .errors
                .into_iter()
                .zip(current.errors)
                .zip(limits)
                .any(|((changed, original), limit)| 100 * changed > (100 + limit) * original)
            || bits(&alternate, refined_qp) + policy.minimum_bits > current_bits
        {
            return false;
        }
        if !self.preserves_reference_structure(xy, current, &alternate, policy) {
            return false;
        }
        alternate.older = current.older;
        self.write_inter_neighbours(xy, CTU, Some(&alternate));
        **current = alternate;
        true
    }

    pub(super) fn preserves_reference_structure(
        &self,
        [x, y]: [usize; 2],
        current: &TemporalUnit,
        alternate: &TemporalUnit,
        policy: PQuantizerFit,
    ) -> bool {
        self.preserves_refit_luma([x, y], &current.samples[0], &alternate.samples[0], policy)
    }

    pub(super) fn preserves_refit_luma(
        &self, [x, y]: [usize; 2], before: &[u8], after: &[u8], policy: PQuantizerFit,
    ) -> bool {
        if policy.reference_structure.is_none() && policy.low_frequency_error_percent.is_none() {
            return true;
        }
        let source = self.planes[0].source_block::<CTU>(x, y);
        let unpack = |pixels: &[u8]| -> [[i32; CTU]; CTU] {
            std::array::from_fn(|y| std::array::from_fn(|x| i32::from(pixels[y * CTU + x])))
        };
        let baseline = unpack(before);
        let candidate = unpack(after);
        if let Some(guard) = policy.reference_structure {
            if !texture_permits(&source, &baseline, &candidate, guard, 8) {
                return false;
            }
        }
        if let Some(percent) = policy.low_frequency_error_percent {
            // Fractional prediction and filtering can preserve coherent DC
            // errors after attenuating high-frequency quantization noise.
            let mut errors = [0i64; 2];
            for y in (0..CTU).step_by(4) {
                for x in (0..CTU).step_by(4) {
                    let area = |pixels: &[[i32; CTU]; CTU]| -> i64 {
                        pixels[y..y + 4]
                            .iter()
                            .flat_map(|row| &row[x..x + 4])
                            .map(|&p| i64::from(p))
                            .sum()
                    };
                    let original = area(&source);
                    errors[0] += (original - area(&baseline)).pow(2);
                    errors[1] += (original - area(&candidate)).pow(2);
                }
            }
            if 100 * errors[1] > (100 + percent) * errors[0] {
                return false;
            }
        }
        true
    }

    pub(super) fn refit_retained_tree(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization,
        [previous_qp, refined_qp, predicted_qp]: [u8; 3], contexts: &Contexts, range: u16,
        policy: PQuantizerFit,
    ) -> bool {
        let [x, y] = xy;
        let luma = &self.planes[0];
        if !matches!(tree, Tree::Split(_)) || !fixed_inter_tree(tree)
            || x + CTU > luma.stride || y + CTU > luma.rows
        {
            return false;
        }
        let count = |tree: &mut Tree, qp| {
            contexts.count_inter_tree(range, self, xy, CTU, tree, Some(i32::from(qp) - i32::from(predicted_qp)))
        };
        let original_bits = count(tree, previous_qp);
        if original_bits <= policy.minimum_bits {
            return false;
        }
        let mut quality = TreeQualityChange::default();
        let Some(mut trial) = self.rebuild_inter_tree(tree, xy, CTU, q, &mut quality, None, &mut None) else {
            return false;
        };
        let limits = [policy.luma_error_percent, policy.chroma_error_percent, policy.chroma_error_percent];
        if quality.coded_leaves == 0 || quality.errors.iter().zip(quality.baseline).zip(limits)
            .any(|((&change, base), limit)| 100 * change > base * limit)
            || count(&mut trial, refined_qp) + policy.minimum_bits > original_bits
        {
            return false;
        }
        if policy.reference_structure.is_some() || policy.low_frequency_error_percent.is_some() {
            let before = std::array::from_fn::<_, {CTU * CTU}, _>(|i| {
                luma.reconstructed[(y + i / CTU) * luma.stride + x + i % CTU] as u8
            });
            let mut after = before;
            copy_refit_luma(&trial, [0, 0], CTU, &mut after);
            if !self.preserves_refit_luma(xy, &before, &after, policy) {
                return false;
            }
        }
        self.write_budget_tree(&trial, xy, CTU);
        *tree = trial;
        true
    }
}

pub(super) fn copy_refit_luma(tree: &Tree, [x, y]: [usize; 2], side: usize, target: &mut [u8; CTU * CTU]) {
    match tree {
        Tree::Split(children) => {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children).filter_map(|(xy, child)| {
                child.as_deref().map(|child| (xy, child))
            }) {
                copy_refit_luma(child, [x + dx * half, y + dy * half], half, target);
            }
        }
        Tree::Temporal(unit) => {
            for (row, pixels) in unit.samples[0].chunks_exact(side).enumerate() {
                let start = (y + row) * CTU + x;
                target[start..start + side].copy_from_slice(pixels);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
pub(super) struct InterPlaneBound {
    pub(super) limit_search: bool,
    pub(super) cost: i64,
    pub(super) distortion: [i64; 3],
}

pub(super) fn p_transform_bound() -> u8 {
    crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R137_P_TU_BOUND")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
            .min(3)
    })
}
