use super::*;

#[derive(Clone, Copy)]
pub(super) struct SmallLumaSplit {
    pub(super) sizes: u8,
    pub(super) loss_per_k: i64,
    pub(super) mixed: bool,
    pub(super) chroma: bool,
    pub(super) frontier: bool,
    pub(super) shadow: bool,
    pub(super) trace: bool,
    pub(super) preserve_structure: bool,
    pub(super) ac_bias: Option<u16>,
    #[cfg(r356_residual_shapes)]
    pub(super) split_ac_bias: Option<u16>,
}

impl SmallLumaSplit {
    pub(super) fn read(role: u8, _poc: u8) -> Option<Self> {
        if split_settings().inter_depth() == 0 {
            return None;
        }
        #[cfg(r356_residual_shapes)]
        if let Some(trial) = Self::measured_trial(role, _poc) {
            return Some(trial);
        }
        #[cfg(r332_p_luma_split)]
        if role == 2 {
            return Self::for_p();
        }
        if role != 4 {
            return None;
        }
        crate::scoped_once!(Option<SmallLumaSplit>, || {
            let value = crate::preset::tuning_var("R307_LUMA_SPLIT").ok()?;
            let (sizes, loss) = value.split_once(',')?;
            let sizes = match sizes {
                "8" => 1,
                "16" => 2,
                "both" => 3,
                _ => return None,
            };
            let frontier = crate::preset::tuning_var_os("R307_GEOMETRY_FRONTIER").is_some();
            Some(Self {
                sizes,
                loss_per_k: loss.parse::<i64>().ok()?.clamp(0, 192),
                mixed: crate::preset::tuning_var_os("R307_GEOMETRY_MIXED").is_some(),
                chroma: !frontier && crate::preset::tuning_var_os("R307_GEOMETRY_CHROMA").is_some(),
                frontier,
                shadow: frontier || crate::preset::tuning_var_os("R307_LUMA_SPLIT_SHADOW").is_some(),
                trace: frontier || crate::preset::tuning_var_os("R307_LUMA_SPLIT_TRACE").is_some(),
                preserve_structure: true,
                ac_bias: None,
                #[cfg(r356_residual_shapes)]
                split_ac_bias: None,
            })
        })
    }

    #[cfg(r356_residual_shapes)]
    pub(super) fn measured_trial(role: u8, poc: u8) -> Option<Self> {
        let (roles, policy, positions) = crate::scoped_once!(Option<(u8, SmallLumaSplit, Vec<u8>)>, || {
            let setting = crate::preset::tuning_var("R356_LUMA").ok()?;
            let mut fields = setting.split(',');
            let mode = fields.next()?;
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let loss = fields.next()?.parse::<i64>().ok()?.clamp(0, 1500);
            let bias = fields.next()?.parse::<u16>().ok()?.min(171);
            let sizes = fields.next()?.parse::<u8>().ok()? & 3;
            let (ac_bias, split_ac_bias) = match mode {
                "levels" => (Some(bias), None),
                "split" => (None, Some(bias)),
                _ => return None,
            };
            let positions = crate::preset::tuning_var("R356_LUMA_PICTURES").ok()
                .map(|raw| raw.split(',').map(str::parse).collect::<Result<Vec<u8>, _>>())
                .transpose().ok()?.unwrap_or_default();
            Some((roles, Self {
                sizes,
                loss_per_k: loss,
                mixed: true,
                chroma: true,
                frontier: false,
                shadow: crate::preset::tuning_var_os("R356_LUMA_SHADOW").is_some(),
                trace: crate::preset::tuning_var_os("R356_LUMA_TRACE").is_some(),
                preserve_structure: fields.next() != Some("sse"),
                ac_bias,
                split_ac_bias,
            }, positions))
        })?;
        (roles & role != 0 && (positions.is_empty() || positions.contains(&poc))).then_some(policy)
    }

    #[cfg(r332_p_luma_split)]
    pub(super) fn for_p() -> Option<Self> {
        crate::scoped_once!(Option<SmallLumaSplit>, || {
            if cfg!(r335_p_ac_refit) && let Ok(value) = crate::preset::tuning_var("R335_P_AC_REFIT") {
                let mut fields = value.split(',');
                let bias = fields.next()?.parse::<u16>().ok()?.min(171);
                let loss = fields.next()?.parse::<i64>().ok()?.clamp(0, 1024);
                return Some(Self {
                    sizes: 7,
                    loss_per_k: loss,
                    mixed: true,
                    chroma: false,
                    frontier: false,
                    shadow: crate::preset::tuning_var_os("R335_P_AC_SHADOW").is_some(),
                    trace: crate::preset::tuning_var_os("R335_P_AC_TRACE").is_some(),
                    preserve_structure: fields.next() != Some("sse"),
                    ac_bias: Some(bias),
                    #[cfg(r356_residual_shapes)]
                    split_ac_bias: None,
                });
            }
            let value = crate::preset::tuning_var("R332_P_TU4").ok()?;
            let (loss, structure) = value.split_once(',').unwrap_or((&value, "structured"));
            Some(Self {
                sizes: 1,
                loss_per_k: loss.parse::<i64>().ok()?.clamp(0, 1024),
                mixed: true,
                chroma: false,
                frontier: false,
                shadow: crate::preset::tuning_var_os("R332_P_TU4_SHADOW").is_some(),
                trace: crate::preset::tuning_var_os("R332_P_TU4_TRACE").is_some(),
                preserve_structure: structure != "sse",
                ac_bias: None,
                #[cfg(r356_residual_shapes)]
                split_ac_bias: None,
            })
        })
    }
}

pub(super) struct SmallLumaCandidate {
    pub(super) path: Vec<usize>,
    pub(super) side: usize,
    pub(super) xy: [usize; 2],
    pub(super) unit: Box<TemporalUnit>,
    pub(super) loss: [i64; 3],
}

pub(super) fn visit_small_inter(
    tree: &Tree, xy: [usize; 2], side: usize, path: &mut Vec<usize>,
    visit: &mut impl FnMut(&TemporalUnit, [usize; 2], usize, &[usize]),
) {
    match tree {
        Tree::Temporal(unit) => visit(unit, xy, side, path),
        Tree::Split(children) => {
            let half = side / 2;
            for (i, (child, (dx, dy))) in children.iter().zip(CHILDREN).enumerate() {
                if let Some(child) = child {
                    path.push(i);
                    visit_small_inter(child, [xy[0] + dx * half, xy[1] + dy * half], half, path, visit);
                    path.pop();
                }
            }
        }
        _ => (),
    }
}

pub(super) fn small_inter_at<'a>(mut tree: &'a mut Tree, path: &[usize]) -> &'a mut Box<TemporalUnit> {
    for &index in path {
        let Tree::Split(children) = tree else { unreachable!("measured coding tree") };
        tree = children[index].as_deref_mut().unwrap();
    }
    let Tree::Temporal(unit) = tree else { unreachable!("measured inter unit") };
    unit
}

pub(super) fn later_intra_in_tree(tree: &Tree, path: &[usize]) -> bool {
    let Some((&index, rest)) = path.split_first() else { return false; };
    let Tree::Split(children) = tree else { unreachable!("measured coding tree") };
    children[index + 1..].iter().flatten().any(|child| contains_intra(child))
        || later_intra_in_tree(children[index].as_deref().unwrap(), rest)
}

pub(super) fn geometry_preserves_luma<const N: usize>(
    source: &[[i32; N]; N], before: &[u8], after: &[u8], loss: i64, loss_per_k: i64,
) -> bool {
    let structure = luma_structure_loss(source, before, after);
    loss <= (N * N) as i64 * loss_per_k / 1024
        && structure[0] <= 2400 * (N * N) as i64 / 64 && structure[1] <= 7200
        && luma_low_pass_loss(source, before, after) <= 0
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_ac_at_fixed_motion<const N: usize>(
        &self, unit: &TemporalUnit, origin: [usize; 2], q: Quantization,
        original: &[[i32; N]; N], wrap: fn(CoeffBuf<N>) -> Coefficients,
        policy: SmallLumaSplit, bias: u16,
    ) -> Option<Box<TemporalUnit>> {
        if !original.iter().enumerate().any(|(v, row)| {
            row.iter().enumerate().any(|(u, &level)| u + v >= 3 && level.unsigned_abs() == 1)
        }) {
            return None;
        }
        let (reference, motion) = self.inter_prediction_at(origin, N, unit)?;
        let luma = self.budget_plane::<N>(origin, 0, reference, &motion);
        let transformed = transform::forward_inter_dct::<N>(std::array::from_fn(|v| {
            std::array::from_fn(|u| luma.source[v][u] - luma.predicted[v][u])
        }));
        let scale = q.scale[0];
        let scaling = self.options.video_scaling.list(false, false);
        let step = 64 * N as i64 * i64::from(scale);
        let mut levels = *original;
        let mut changed = 0u64;
        // Drop weak high-frequency levels before repairing the signs in
        // the affected coefficient groups.
        for (v, row) in levels.iter_mut().enumerate() {
            for (u, level) in row.iter_mut().enumerate() {
                if u + v < 3 || level.unsigned_abs() != 1 {
                    continue;
                }
                let step = step * i64::from(scaling.factor::<N>(u, v)) / 16;
                if transformed[v][u].abs() + step / 512 * i64::from(bias) < step {
                    *level = 0;
                    changed |= 1 << (v / 4 * (N / 4) + u / 4);
                }
            }
        }
        if changed == 0 || !self.matches_geometry_luma(&luma, unit, q, original) {
            return None;
        }
        if self.options.picture.hide_signs {
            crate::heic::residual::hide_signs_in(&transformed, &mut levels, step, unit.blocks[0].scan, scaling, changed);
        }
        if levels == *original {
            return None;
        }
        let active = approximate_coefficient_bits(&levels);
        if active == 0 && !unit.blocks[1..].iter().any(Block::coded) {
            return None;
        }
        let inverse = transform::inverse_candidate(&levels, scale, Kind::Dct, 8, scaling,
            active, self.options.inverse_search);
        let samples: Vec<u8> = inverse.iter().flatten().zip(luma.predicted.iter().flatten())
            .map(|(&r, &p)| (r + p).clamp(0, 255) as u8).collect();
        let error = luma.source.iter().flatten().zip(&samples)
            .map(|(&src, &dst)| i64::from(src - i32::from(dst)).pow(2)).sum::<i64>();
        let loss = error - unit.errors[0];
        let permits = if policy.preserve_structure {
            geometry_preserves_luma(&luma.source, &unit.samples[0], &samples, loss, policy.loss_per_k)
        } else {
            loss <= (N * N) as i64 * policy.loss_per_k / 1024
        };
        if policy.trace {
            let [x, y] = origin;
            eprintln!("R335_AC_QUALITY\t{x}\t{y}\t{N}\t{loss}\t{permits}");
        }
        if !permits {
            return None;
        }
        let mut candidate = Box::new(unit.clone());
        candidate.blocks[0].coefficients = (active != 0).then(|| wrap(CoeffBuf::new(levels)));
        candidate.samples[0] = samples;
        candidate.errors[0] = error;
        candidate.cost += loss;
        Some(candidate)
    }

    pub(super) fn matches_geometry_luma<const N: usize>(
        &self, luma: &BudgetPlane<N>, unit: &TemporalUnit, q: Quantization, levels: &[[i32; N]; N],
    ) -> bool {
        let scale = self.options.video_scaling.list(false, false);
        let active = levels.iter().flatten()
            .filter_map(|level| level.unsigned_abs().checked_ilog2())
            .map(|log| i64::from(log + 3)).sum();
        let inverse = transform::inverse_candidate(levels, q.scale[0], Kind::Dct, 8, scale,
            active, self.options.inverse_search);
        inverse.iter().flatten().zip(luma.predicted.iter().flatten()).zip(&unit.samples[0])
            .all(|((&residual, &prediction), &pixel)| (residual + prediction).clamp(0, 255) == i32::from(pixel))
    }

    pub(super) fn small_luma_candidate<const N: usize, const H: usize>(
        &self, unit: &TemporalUnit, origin: [usize; 2], q: Quantization,
        levels: &[[i32; N]; N], wrap: fn(CoeffBuf<H>) -> Coefficients,
        policy: SmallLumaSplit,
    ) -> Option<Box<TemporalUnit>> {
        let (reference, motion) = self.inter_prediction_at(origin, N, unit)?;
        let luma = self.budget_plane::<N>(origin, 0, reference, &motion);
        if !self.matches_geometry_luma(&luma, unit, q, levels) {
            return None;
        }

        let mut changed = vec![0_u8; N * N];
        let mut error = 0;
        let options = self.options;
        #[cfg(r356_residual_shapes)]
        let options = AdaptiveOptions {
            temporal_ac_bias: policy.split_ac_bias.or(options.temporal_ac_bias),
            ..options
        };
        let children = CHILDREN.map(|(dx, dy)| {
            let part = luma.quadrant::<H>(dx, dy);
            let (block, samples, loss, _) = part.solve(q, 0, options, wrap);
            for (row, pixels) in samples.chunks_exact(H).enumerate() {
                let offset = (dy * H + row) * N + dx * H;
                changed[offset..offset + H].copy_from_slice(pixels);
            }
            error += loss;
            TransformTree::Leaf([Some(block), None, None])
        });
        let loss = error - unit.errors[0];
        if !policy.frontier {
            if policy.preserve_structure {
                if !geometry_preserves_luma(&luma.source, &unit.samples[0], &changed, loss, policy.loss_per_k) {
                    return None;
                }
            } else if loss > (N * N) as i64 * policy.loss_per_k / 1024 {
                return None;
            }
        }
        let mut trial = Box::new(unit.clone());
        let chroma = if N == 8 { [Some(unit.blocks[1].clone()), Some(unit.blocks[2].clone())] }
                     else { [None, None] };
        let transform = TransformTree::Split { children: Box::new(children), chroma };
        if !(0..3).any(|plane| transform.coded(plane)) {
            return None;
        }
        for block in &mut trial.blocks {
            block.coefficients = None;
        }
        trial.transform = Some(Box::new(transform));
        trial.samples[0] = changed;
        trial.errors[0] = error;
        trial.cost += loss;
        Some(trial)
    }

    pub(super) fn joint_geometry_candidate(
        &self, unit: &TemporalUnit, origin: [usize; 2], q: Quantization,
        levels: &[[i32; 16]; 16], policy: SmallLumaSplit,
    ) -> Option<Box<TemporalUnit>> {
        let loss_per_k = policy.loss_per_k;
        let motion = BudgetMotion::new(unit);
        let planes = self.budget_planes::<16, 8>(origin, motion)?;
        if !self.matches_geometry_luma(&planes.y, unit, q, levels) {
            return None;
        }
        let mut limits = unit.errors;
        limits[0] += 256 * loss_per_k / 1024;
        #[cfg(r356_residual_shapes)]
        let trial = if let Some(bias) = policy.split_ac_bias {
            planes.split_transform_with(q, self.options, motion, Coefficients::N8,
                Coefficients::N4, Some(limits), |part, unit| {
                    if !unit.blocks[0].coded() {
                        return unit;
                    }
                    let (y, samples, error, cost) = part.y.solve(q, 0, AdaptiveOptions {
                        temporal_ac_bias: Some(bias), ..self.options
                    }, Coefficients::N8);
                    let previous = &unit.samples[0];
                    let delta = error - unit.errors[0];
                    if (policy.preserve_structure
                        && luma_low_pass_loss(&part.y.source, previous, &samples) > 0)
                        || delta > 64 * loss_per_k / 1024
                    {
                        return unit;
                    }
                    let (_, _, _, old_cost) = part.y.solve(q, 0, self.options, Coefficients::N8);
                    let mut unit = unit;
                    unit.blocks[0] = y;
                    unit.samples[0] = samples;
                    unit.errors[0] = error;
                    unit.cost += cost - old_cost;
                    unit
                })?
        } else {
            planes.split_transform(q, self.options, motion, Coefficients::N8,
                Coefficients::N4, Some(limits))?
        };
        #[cfg(not(r356_residual_shapes))]
        let trial = planes.split_transform(q, self.options, motion, Coefficients::N8,
                                           Coefficients::N4, Some(limits))?;
        let loss = trial.errors[0] - unit.errors[0];
        geometry_preserves_luma(&planes.y.source, &unit.samples[0], &trial.samples[0], loss, loss_per_k)
            .then(|| Box::new(trial))
    }

    pub(super) fn refit_small_luma(
        &self, tree: &mut Tree, origin: [usize; 2], q: Quantization, delta: Option<i32>,
        contexts: &Contexts, range: u16, policy: SmallLumaSplit, poc: u8,
    ) {
        // The selected prediction of a following intra CU can depend on
        // changed pixels even when every motion vector stays the same.
        #[cfg(r356_residual_shapes)]
        let allow_b_levels = crate::preset::tuning_var_os("R356_LUMA").is_some();
        #[cfg(not(r356_residual_shapes))]
        let allow_b_levels = false;
        if policy.ac_bias.is_some() && self.bidirectional && !allow_b_levels {
            return;
        }
        let has_intra = contains_intra(tree);
        if has_intra && !policy.mixed {
            return;
        }
        let mut candidates = Vec::new();
        visit_small_inter(tree, origin, CTU, &mut Vec::new(), &mut |unit, xy, side, path| {
            if unit.transform.is_some() || unit.partition.is_some() || unit.b_rectangles.is_some()
                || unit.blocks[0].skip || xy[0] + side > self.planes[0].width || xy[1] + side > self.planes[0].height
            {
                return;
            }
            let candidate = if let Some(bias) = policy.ac_bias {
                match unit.blocks[0].coefficients.as_ref() {
                    Some(Coefficients::N8(levels)) if side == 8 && policy.sizes & 1 != 0 =>
                        self.refit_ac_at_fixed_motion(unit, xy, q, levels, Coefficients::N8, policy, bias),
                    Some(Coefficients::N16(levels)) if side == 16 && policy.sizes & 2 != 0 =>
                        self.refit_ac_at_fixed_motion(unit, xy, q, levels, Coefficients::N16, policy, bias),
                    Some(Coefficients::N32(levels)) if side == 32 && policy.sizes & 4 != 0 =>
                        self.refit_ac_at_fixed_motion(unit, xy, q, levels, Coefficients::N32, policy, bias),
                    _ => None,
                }
            } else {
                match unit.blocks[0].coefficients.as_ref() {
                    Some(Coefficients::N8(levels)) if side == 8 && policy.sizes & 1 != 0 => {
                        self.small_luma_candidate(unit, xy, q, levels, Coefficients::N4, policy)
                    }
                    Some(Coefficients::N16(levels)) if side == 16 && policy.sizes & 2 != 0 => {
                        if !unit.blocks[1..].iter().any(Block::coded) {
                            self.small_luma_candidate(unit, xy, q, levels, Coefficients::N8, policy)
                        } else if policy.chroma {
                            self.joint_geometry_candidate(unit, xy, q, levels, policy)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            if let Some(updated) = candidate {
                if has_intra && later_intra_in_tree(tree, path)
                    && !preserves_intra_boundary(unit, &updated, side)
                {
                    return;
                }
                let loss = std::array::from_fn(|i| updated.errors[i] - unit.errors[i]);
                candidates.push(SmallLumaCandidate { path: path.to_vec(), side, xy, unit: updated, loss });
            }
        });
        if candidates.is_empty() {
            return;
        }
        let count = |tree: &mut Tree| {
            let mut state = contexts.snapshot_inter_tree(origin, CTU);
            let mut coder = Cabac::counter(range);
            let mut qp_delta = delta;
            state.tree(&mut coder, self, origin[0], origin[1], CTU, tree, &mut qp_delta);
            coder.bits_q8(range)
        };
        let mut baseline = count(tree);
        for candidate in candidates {
            let slot = small_inter_at(tree, &candidate.path);
            let previous = std::mem::replace(slot, candidate.unit);
            let bits = count(tree);
            let saved = baseline - bits;
            let [y_loss, cb_loss, cr_loss] = candidate.loss;
            let accepted = saved >= 256 && saved * q.lambda > 256 * (2 * y_loss + cb_loss + cr_loss);
            if policy.trace {
                let [x, y] = candidate.xy;
                let tag = if policy.ac_bias.is_some() { "R335_P_AC" } else { "R307_LUMA_TU" };
                eprintln!("{tag}\t{poc}\t{x}\t{y}\t{}\t{saved}\t{}\t{accepted}",
                          candidate.side, y_loss);
            }
            if accepted && !policy.shadow {
                baseline = bits;
            } else {
                *small_inter_at(tree, &candidate.path) = previous;
            }
        }
    }
}
