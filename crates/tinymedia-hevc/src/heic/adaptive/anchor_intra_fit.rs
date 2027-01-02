use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorIntraFit {
    pub(super) step: u8,
    pub(super) maximum_qp: u8,
    pub(super) minimum_bits: i64,
    pub(super) minimum_savings: i64,
    pub(super) luma_percent: i64,
    pub(super) chroma_percent: i64,
    pub(super) dc_percent: i64,
    pub(super) fixed_transform: bool,
    pub(super) preserve_tree: bool,
    pub(super) split_units: bool,
    pub(super) residual: Option<IntraResidualPolicy>,
    pub(super) guard_cell: usize,
    #[cfg(r371_quant_guard)]
    pub(super) structure: Option<[i64; 2]>,
    #[cfg(r371_quant_guard)]
    pub(super) require_split: bool,
    pub(super) shadow: bool,
}

pub(super) fn intra_quantizer_fit(role: u8, anchor: bool) -> Option<AnchorIntraFit> {
    #[cfg(r371_quant_guard)]
    if let Some(policy) = guarded_intra_quantizer(role) {
        return Some(policy);
    }
    if role == 1 {
        return crate::scoped_once!(Option<AnchorIntraFit>, || {
            if let Ok(value) = crate::preset::tuning_var("R242_KEY_REFIT") {
                let mut fields = value.split(',');
                let mut policy = AnchorIntraFit::read(&mut fields, 0)?;
                policy.preserve_tree = true;
                policy.split_units = true;
                policy.guard_cell = 4;
                policy.residual = Some(IntraResidualPolicy::read(&mut fields)?);
                policy.shadow = crate::preset::tuning_var_os("R174_KEY_SHADOW").is_some();
                return Some(policy);
            }
            let value = crate::preset::tuning_var("R174_KEY_REFIT").ok()?;
            let mut fields = value.split(',');
            let mut policy = AnchorIntraFit::read(&mut fields, 1)?;
            policy.preserve_tree = true;
            policy.split_units = fields.next() == Some("split");
            policy.shadow = crate::preset::tuning_var("R174_KEY_SHADOW").as_deref() == Ok("1");
            Some(policy)
        });
    }
    if let Some((_, policy)) = (&crate::scoped_once!(Option<(u8, AnchorIntraFit)>, || {
        let value = crate::preset::tuning_var("R158_INTRA_QFIT").ok()?;
        let mut fields = value.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 15;
        let mut policy = AnchorIntraFit::read(&mut fields, 0)?;
        let geometry = fields.next();
        policy.fixed_transform = geometry == Some("fixed");
        policy.preserve_tree = geometry == Some("tree");
        if policy.step == 0 {
            if !policy.preserve_tree {
                return None;
            }
            policy.residual = Some(IntraResidualPolicy::read(&mut fields)?);
        }
        policy.shadow = crate::preset::tuning_var("R158_SHADOW").as_deref() == Ok("1");
        Some((roles, policy))
    })).filter(|(roles, _)| roles & role != 0) {
        return Some(policy);
    }
    if !anchor {
        return None;
    }
    crate::scoped_once!(Option<AnchorIntraFit>, || {
        let value = crate::preset::tuning_var("R153_INTRA_QFIT").ok()?;
        AnchorIntraFit::read(&mut value.split(','), 1)
    })
}

impl AnchorIntraFit {
    pub(super) fn read(fields: &mut std::str::Split<'_, char>, minimum_step: u8) -> Option<Self> {
        Some(Self {
            step: fields.next()?.parse::<u8>().ok()?.clamp(minimum_step, 3),
            maximum_qp: fields.next()?.parse::<u8>().ok()?.min(51),
            minimum_bits: fields.next()?.parse::<i64>().ok()?.max(32),
            minimum_savings: fields.next()?.parse::<i64>().ok()?.max(2),
            luma_percent: fields.next()?.parse::<i64>().ok()?.clamp(95, 130),
            chroma_percent: fields.next()?.parse::<i64>().ok()?.clamp(95, 140),
            dc_percent: fields.next()?.parse::<i64>().ok()?.clamp(95, 160),
            fixed_transform: false,
            preserve_tree: false,
            split_units: false,
            residual: None,
            guard_cell: 8,
            #[cfg(r371_quant_guard)]
            structure: None,
            #[cfg(r371_quant_guard)]
            require_split: false,
            shadow: false,
        })
    }
}

#[cfg(r371_quant_guard)]
pub(super) fn guarded_intra_quantizer(role: u8) -> Option<AnchorIntraFit> {
    let (roles, policy) = (crate::scoped_once!(Option<(u8, AnchorIntraFit)>, || {
        let config = crate::preset::tuning_var("R371_INTRA_QUANT").ok()?;
        let mut fields = config.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        let mut policy = AnchorIntraFit::read(&mut fields, 1)?;
        let mean = fields.next()?.parse::<i64>().ok()?.clamp(0, 1500);
        let worst = fields.next()?.parse::<i64>().ok()?.clamp(0, 9000);
        policy.structure = Some([mean, worst]);
        policy.require_split = match fields.next()? {
            "both" => false,
            "split" => true,
            _ => return None,
        };
        policy.preserve_tree = true;
        policy.split_units = true;
        Some((roles, policy))
    }))?;
    (roles & role != 0).then_some(policy)
}

pub(super) fn trace_anchor_intra() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R153_INTRA_TRACE").as_deref() == Ok("1"))
}

pub(super) fn anchor_intra_modes() -> Option<(usize, i64)> {
    crate::scoped_once!(Option<(usize, i64)>, || {
        let value = crate::preset::tuning_var("R153_INTRA_MODES").ok()?;
        let (limit, slack) = value.split_once(',')?;
        Some((
            limit.parse::<usize>().ok()?.clamp(2, 4),
            slack.parse::<i64>().ok()?.clamp(0, 100),
        ))
    })
}

#[derive(Clone, Copy)]
pub(super) struct CompoundIntraModes {
    pub(super) minimum_span: i32,
    pub(super) limit: usize,
    pub(super) slack: i64,
    pub(super) guard: bool,
}

pub(super) fn compound_intra_modes() -> Option<CompoundIntraModes> {
    crate::scoped_once!(Option<CompoundIntraModes>, || {
        let value = crate::preset::tuning_var("R184_COMPOUND_INTRA").ok()?;
        let mut fields = value.split(',');
        Some(CompoundIntraModes {
            minimum_span: fields.next()?.parse::<i32>().ok()?.clamp(1, 32),
            limit: fields.next()?.parse::<usize>().ok()?.clamp(2, 4),
            slack: fields.next()?.parse::<i64>().ok()?.clamp(0, 100),
            guard: fields.next() != Some("unguarded"),
        })
    })
}

pub(super) fn anchor_split_directions() -> Option<(i32, usize, usize)> {
    crate::scoped_once!(Option<(i32, usize, usize)>, || {
        let value = crate::preset::tuning_var("R184_ANCHOR_SPLIT_INTRA").ok()?;
        let mut fields = value.split(',');
        let span = fields.next()?.parse::<i32>().ok()?.clamp(1, 32);
        let side = fields.next()?.parse::<usize>().ok()?;
        if !matches!(side, 16 | 32) {
            return None;
        }
        let count = fields.next()?.parse::<usize>().ok()?.clamp(2, 4);
        Some((span, side, count))
    })
}

pub(super) fn key_intra_modes() -> Option<(usize, i64)> {
    crate::scoped_once!(Option<(usize, i64)>, || {
        let value = crate::preset::tuning_var("R174_KEY_MODES").ok()?;
        let (limit, slack) = value.split_once(',')?;
        Some((limit.parse::<usize>().ok()?.clamp(2, 4), slack.parse::<i64>().ok()?.clamp(0, 100)))
    })
}

pub(super) fn retained_intra_modes(span: i32) -> Option<(usize, i64)> {
    let (minimum_span, limit, slack) = crate::scoped_once!(Option<(i32, usize, i64)>, || {
        let value = crate::preset::tuning_var("R175_RETAINED_INTRA").ok()?;
        let mut fields = value.split(',');
        let minimum_span = fields.next()?.parse::<i32>().ok()?.clamp(3, 32);
        let limit = fields.next()?.parse::<usize>().ok()?.clamp(2, 4);
        let slack = fields.next()?.parse::<i64>().ok()?.clamp(0, 100);
        Some((minimum_span, limit, slack))
    })?;
    (span >= minimum_span).then_some((limit, slack))
}

pub(super) fn guard_retained_intra_modes() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R175_RETAINED_GUARD").as_deref() == Ok("1"))
}

pub(super) fn key_activity_delta() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R174_KEY_AQ").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(2).min(2))
}

impl Tree {
    pub(super) fn intra_fit_errors(&self, policy: AnchorIntraFit) -> Option<[i64; 3]> {
        match self {
            Self::Leaf(unit) if matches!(unit.luma, LumaModes::Whole(_))
                && (!policy.fixed_transform || matches!(unit.transform, TransformTree::Leaf(_))) => Some(unit.errors),
            Self::Split(children) if policy.split_units => {
                let mut errors = [0; 3];
                for child in children.iter().flatten() {
                    let candidate = child.intra_fit_errors(policy)?;
                    for (sum, error) in errors.iter_mut().zip(candidate) {
                        *sum += error;
                    }
                }
                Some(errors)
            }
            _ => None,
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_anchor_intra(
        &mut self,
        tree: &mut Tree,
        [x, y]: [usize; 2],
        q: Quantization,
        [original_qp, trial_qp, previous_qp]: [u8; 3],
        contexts: &Contexts,
        range: u16,
        policy: AnchorIntraFit,
        totals: &mut [i64; 4],
    ) -> Option<i64> {
        let luma = &self.planes[0];
        if x + CTU > luma.stride || y + CTU > luma.rows {
            return None;
        }
        #[cfg(r371_quant_guard)]
        if policy.structure.is_some() && (x + CTU > luma.width || y + CTU > luma.height
            || policy.require_split && !matches!(tree, Tree::Split(_)))
        {
            return None;
        }
        let original_errors = tree.intra_fit_errors(policy)?;
        let mut saved = std::array::from_fn(|_| Vec::new());
        let original_delta = Some(i32::from(original_qp) - i32::from(previous_qp));
        let original_bits =
            contexts.count_inter_tree(range, self, [x, y], CTU, tree, original_delta);
        if original_bits < policy.minimum_bits {
            return None;
        }
        totals[0] += 1;
        self.save(x, y, CTU, &mut saved);
        // Keep the chosen angular predictors. Search the residual tree at the
        // new quantizer using the same already reconstructed outside samples.
        let original_policy = self.options.intra_residual;
        if let Some(residual) = policy.residual {
            self.options.intra_residual = Some(residual);
        }
        if policy.preserve_tree {
            self.clear(x, y, CTU);
        }
        let (mut alternative, refined_errors, coded) =
            self.refit_intra_coding_tree(tree, [x, y], CTU, q, policy.preserve_tree);
        self.options.intra_residual = original_policy;
        let limits = [
            policy.luma_percent,
            policy.chroma_percent,
            policy.chroma_percent,
        ];
        if refined_errors
            .into_iter()
            .zip(original_errors)
            .zip(limits)
            .any(|((new, old), limit)| new * 100 > old * limit)
            || !self.anchor_dc_guard([x, y], &saved[0], policy.dc_percent, policy.guard_cell)
        {
            self.restore(x, y, CTU, &saved);
            return None;
        }
        #[cfg(r371_quant_guard)]
        if let Some([mean_limit, worst_limit]) = policy.structure {
            let plane = &self.planes[0];
            let old = std::array::from_fn::<_, {CTU * CTU}, _>(|i| saved[0][i] as u8);
            let new = std::array::from_fn::<_, {CTU * CTU}, _>(|i| {
                plane.reconstructed[(y + i / CTU) * plane.stride + x + i % CTU] as u8
            });
            let [sum, worst] = luma_structure_loss(&plane.source_block::<CTU>(x, y), &old, &new);
            let windows = (CTU * CTU / 64) as i64;
            if sum > mean_limit * windows || worst > worst_limit {
                self.restore(x, y, CTU, &saved);
                return None;
            }
        }
        totals[1] += 1;
        if !coded {
            self.restore(x, y, CTU, &saved);
            return None;
        }
        let trial_delta = Some(i32::from(trial_qp) - i32::from(previous_qp));
        let trial_bits =
            contexts.count_inter_tree(range, self, [x, y], CTU, &mut alternative, trial_delta);
        let saved_bits = original_bits - trial_bits;
        if policy.shadow || crate::preset::tuning_var_os("R158_TRACE").is_some() {
            eprintln!("R158_QFIT\t{x}\t{y}\t{original_qp}\t{trial_qp}\t{original_bits}\t{saved_bits}");
        }
        if saved_bits < policy.minimum_savings || policy.shadow {
            self.restore(x, y, CTU, &saved);
            return None;
        }
        totals[2] += 1;
        *tree = alternative;
        Some(saved_bits)
    }

    pub(super) fn refit_intra_coding_tree(
        &mut self,
        tree: &Tree,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        preserve_tree: bool,
    ) -> (Tree, [i64; 3], bool) {
        if let Tree::Split(children) = tree {
            let half = side / 2;
            let mut errors = [0; 3];
            let mut coded = false;
            let refined = std::array::from_fn(|i| {
                let source = children[i].as_deref()?;
                let (dx, dy) = CHILDREN[i];
                let (child, distortion, residual) = self.refit_intra_coding_tree(
                    source, [x + dx * half, y + dy * half], half, q, preserve_tree,
                );
                for (sum, error) in errors.iter_mut().zip(distortion) {
                    *sum += error;
                }
                coded |= residual;
                Some(Box::new(child))
            });
            return (Tree::Split(refined), errors, coded);
        }
        let Tree::Leaf(unit) = tree else { unreachable!() };
        let LumaModes::Whole(mode) = unit.luma else { unreachable!() };
        let modes = [mode.value, chroma_mode(mode.value, unit.explicit_chroma)];
        let candidate = if preserve_tree {
            self.refit_intra_shape(&unit.transform, [x, y], side, modes, q, true)
        } else {
            self.transform(x, y, side, modes, q, [true; 3], None)
        };
        let coded = (0..3).any(|plane| candidate.tree.coded(plane));
        (Tree::Leaf(Box::new(CodingUnit {
            luma: LumaModes::Whole(mode),
            explicit_chroma: unit.explicit_chroma,
            transform: candidate.tree,
            cost: candidate.cost,
            errors: candidate.errors,
        })), candidate.errors, coded)
    }

    pub(super) fn refit_intra_shape(
        &mut self, shape: &TransformTree, [x, y]: [usize; 2], side: usize,
        modes: [u8; 2], q: Quantization, reencode_luma: bool,
    ) -> TransformCandidate {
        let TransformTree::Split { children, chroma } = shape else {
            let TransformTree::Leaf(blocks) = shape else { unreachable!() };
            let mut active = blocks.each_ref().map(Option::is_some);
            active[0] &= reencode_luma;
            let mut fitted = self.transform(x, y, side, modes, q, active, None);
            if !reencode_luma && let TransformTree::Leaf(result) = &mut fitted.tree {
                result[0] = blocks[0].clone();
            }
            return fitted;
        };
        let half = side / 2;
        let mut cost = 0;
        let mut errors = [0; 3];
        let children = Box::new(std::array::from_fn(|i| {
            let (dx, dy) = CHILDREN[i];
            let child = self.refit_intra_shape(
                &children[i], [x + dx * half, y + dy * half], half, modes, q, reencode_luma,
            );
            cost += child.cost;
            for (sum, error) in errors.iter_mut().zip(child.errors) {
                *sum += error;
            }
            child.tree
        }));
        let chroma = std::array::from_fn(|i| {
            chroma[i].as_ref()?;
            let (rate, error, block) = self.block(i + 1, x / 2, y / 2, half, modes[1], q, None);
            cost += rate;
            errors[i + 1] += error;
            Some(block)
        });
        TransformCandidate { cost, errors, tree: TransformTree::Split { children, chroma } }
    }

    pub(super) fn anchor_dc_guard(&self, [x, y]: [usize; 2], old: &[i16], limit: i64, cell: usize) -> bool {
        let luma = &self.planes[0];
        let mut dc = [0i64; 2];
        for dy in (0..CTU).step_by(cell) {
            for dx in (0..CTU).step_by(cell) {
                let mut sum = [0i64; 2];
                for yy in dy..dy + cell {
                    for xx in dx..dx + cell {
                        let source = luma.original(x + xx, y + yy);
                        let previous = i32::from(old[yy * CTU + xx]);
                        let current =
                            i32::from(luma.reconstructed[(y + yy) * luma.stride + x + xx]);
                        sum[0] += i64::from(source - previous);
                        sum[1] += i64::from(source - current);
                    }
                }
                dc[0] += sum[0] * sum[0];
                dc[1] += sum[1] * sum[1];
            }
        }
        dc[1] * 100 <= dc[0] * limit
    }
}
