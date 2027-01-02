use super::*;

#[derive(Clone, Copy)]
pub(super) struct IntraLumaTreeFit {
    pub(super) min_bits: i64,
    pub(super) lambda_percent: i64,
    pub(super) loss_milli: i64,
    pub(super) structure: i64,
    pub(super) edge_percent: i64,
    pub(super) split8: bool,
    pub(super) nested8: bool,
    pub(super) angular: bool,
    pub(super) filter_shape: bool,
    pub(super) trace: bool,
}

impl IntraLumaTreeFit {
    pub(super) fn parse(raw: &str) -> Option<(u8, Self)> {
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse().ok()?;
        let mut number = || fields.next()?.parse::<i64>().ok().filter(|&value| value >= 0);
        let mut policy = Self {
            min_bits: number()?.clamp(20, 2_000),
            lambda_percent: number()?.clamp(60, 250),
            loss_milli: number()?.min(1_500),
            structure: number()?.min(8_000),
            edge_percent: number()?.min(400),
            split8: false,
            nested8: false,
            angular: false,
            filter_shape: crate::preset::tuning_var_os("R287_INTRA_LUMA_SHAPE_FILTER").is_some(),
            trace: crate::preset::tuning_var_os("R287_INTRA_LUMA_TRACE").is_some(),
        };
        let variant = fields.next();
        policy.split8 = variant == Some("split8");
        policy.nested8 = variant == Some("nested8");
        policy.angular = variant == Some("angular");
        Some((roles, policy))
    }

    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        if let Some((_, _, policy)) = (&crate::scoped_once!(Vec<(u8, u8, IntraLumaTreeFit)>, || {
            let Ok(raw) = crate::preset::tuning_var("R287_INTRA_LUMA_OVERRIDE") else { return Vec::new(); };
            raw.split(';').filter_map(|entry| {
                let (picture, settings) = entry.split_once(':')?;
                let (roles, policy) = Self::parse(settings)?;
                Some((picture.parse().ok()?, roles, policy))
            }).collect()
        })).iter().find(|(picture, roles, _)| *picture == poc && roles & role != 0) {
            return Some(*policy);
        }
        let (roles, policy, pictures) = crate::scoped_once!(Option<(u8, IntraLumaTreeFit, Vec<u8>)>, || {
            let raw = crate::preset::tuning_var("R287_INTRA_LUMA_TREE").ok()?;
            let (roles, policy) = Self::parse(&raw)?;
            let pictures = crate::preset::tuning_var("R287_INTRA_LUMA_PICTURES").map_or_else(
                |_| Some(Vec::new()),
                |pocs| pocs.split(',').map(|v| v.parse().ok()).collect(),
            )?;
            Some((roles, policy, pictures))
        })?;
        (roles & role != 0 && (pictures.is_empty() || pictures.contains(&poc))).then_some(policy)
    }
}

pub(super) type IntraModePatch = [[[u8; 4]; CTU / MIN_CU]; CTU / MIN_CU];

pub(super) fn contains_whole_intra8(tree: &Tree, side: usize) -> bool {
    match tree {
        Tree::Split(children) => children.iter().flatten().any(|child| contains_whole_intra8(child, side / 2)),
        Tree::Leaf(unit) => side == 8 && matches!(unit.luma, LumaModes::Whole(_)),
        _ => false,
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_intra_luma_tree(
        &mut self, tree: &mut Tree, origin @ [x, y]: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, policy: IntraLumaTreeFit,
        forecast: Option<&DependentTiles>, poc: u8,
    ) {
        let plane = &self.planes[0];
        if x + CTU > plane.width || y + CTU > plane.height || !contains_intra(tree) {
            return;
        }
        if policy.split8 && policy.filter_shape && !contains_whole_intra8(tree, CTU) {
            return;
        }
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        let before = count(self, tree);
        if before < policy.min_bits { return; }

        let original: [[i16; CTU]; CTU] = std::array::from_fn(|dy| {
            let start = (y + dy) * plane.stride + x;
            plane.reconstructed[start..start + CTU].try_into().unwrap()
        });
        if original.iter().flatten().any(|&v| v < 0) { return; }
        let original_pixels = original.map(|row| row.map(|sample| sample as u8));
        let original_modes: Option<IntraModePatch> = policy.angular.then(|| {
            std::array::from_fn(|dy| {
                let start = self.index(x, y + dy * MIN_CU);
                self.modes[start..start + CTU / MIN_CU].try_into().unwrap()
            })
        });
        let mut alternate = tree.clone();
        self.clear_luma_square(origin, CTU);
        let mut trial_q = q;
        trial_q.lambda = (q.lambda * policy.lambda_percent / 100).max(1);
        if !self.rebuild_luma_cus(&mut alternate, origin, CTU, origin, &original, trial_q, policy) {
            self.restore_luma_trial(origin, &original, original_modes.as_ref());
            return;
        }
        let plane = &self.planes[0];
        let reconstructed: [[i16; CTU]; CTU] = std::array::from_fn(|dy| {
            let start = (y + dy) * plane.stride + x;
            plane.reconstructed[start..start + CTU].try_into().unwrap()
        });
        if reconstructed.iter().flatten().any(|&v| v < 0) {
            self.restore_luma_trial(origin, &original, original_modes.as_ref());
            return;
        }
        let source = plane.source_block::<CTU>(x, y);
        let loss = source.iter().flatten().zip(original.iter().flatten()).zip(reconstructed.iter().flatten())
            .map(|((&src, &old), &new)| i64::from(src - i32::from(new)).pow(2)
                - i64::from(src - i32::from(old)).pow(2)).sum::<i64>();
        if loss * 1000 > (CTU * CTU) as i64 * policy.loss_milli {
            self.restore_luma_trial(origin, &original, original_modes.as_ref());
            return;
        }
        let current_pixels = reconstructed.map(|row| row.map(|sample| sample as u8));
        let [structure, future] = compare_intra_reconstruction(
            &source, original_pixels.as_flattened(), current_pixels.as_flattened(), origin, forecast,
        );
        let old_edge = original[CTU - 1].iter().zip(reconstructed[CTU - 1].iter());
        let right_edge = original[..CTU - 1].iter().zip(&reconstructed[..CTU - 1])
            .map(|(old, new)| (&old[CTU - 1], &new[CTU - 1]));
        let movement: i64 = old_edge.chain(right_edge)
            .map(|(&old, &new)| i64::from(i32::from(old) - i32::from(new)).pow(2)).sum();
        let saving = before - count(self, &mut alternate);
        let total = 256 * saving + future;
        let better = saving >= 2 && structure <= policy.structure
            && total * q.lambda * 100 > 256 * (200 * loss + policy.edge_percent * movement);
        if better {
            *tree = alternate;
            if policy.trace {
                eprintln!("R287_INTRA_LUMA\t{poc}\t{x}\t{y}\t{saving}\t{loss}\t{structure}\t{movement}\t{future}");
            }
        } else {
            self.restore_luma_trial(origin, &original, original_modes.as_ref());
        }
    }

    pub(super) fn rebuild_luma_cus(
        &mut self, tree: &mut Tree, xy @ [x, y]: [usize; 2], side: usize,
        origin: [usize; 2], original: &[[i16; CTU]; CTU], q: Quantization, policy: IntraLumaTreeFit,
    ) -> bool {
        match tree {
            Tree::Split(children) => {
                let half = side / 2;
                CHILDREN.into_iter().zip(children.iter_mut()).all(|((dx, dy), child)| {
                    child.as_deref_mut().is_none_or(|child| self.rebuild_luma_cus(
                        child, [x + dx * half, y + dy * half], half, origin, original, q, policy,
                    ))
                })
            }
            Tree::Leaf(unit) => {
                if policy.angular {
                    self.refresh_intra_predictions(unit, xy);
                }
                let parts = match unit.luma {
                    LumaModes::Parts(modes) => Some(modes.map(|mode| mode.value)),
                    LumaModes::Whole(_) => None,
                };
                let mode = unit.luma.first();
                let depth = if policy.nested8 { self.intra_transform_depth } else { u8::from(policy.split8 && side == 8) };
                let Some((cost, error)) = self.refit_luma_transform(&mut unit.transform, xy, side, mode, parts, q, depth) else {
                    return false;
                };
                unit.errors[0] = error;
                if policy.angular && parts.is_none() {
                    self.try_intra_luma_angle(unit, xy, side, q, cost, policy.loss_milli);
                }
                true
            }
            Tree::Temporal(_) | Tree::Copy(_) => {
                self.restore_luma_square(xy, side, origin, original);
                true
            }
        }
    }

    pub(super) fn refresh_intra_predictions(&self, unit: &mut CodingUnit, [x, y]: [usize; 2]) {
        let left = |x, y| if x == 0 { 1 } else { self.intra_mode_at(x - 1, y) };
        let top = |x, y| if y % self.coding_side == 0 { 1 } else { self.intra_mode_at(x, y - 1) };
        match &mut unit.luma {
            LumaModes::Whole(mode) => mode.predicted = most_probable(left(x, y), top(x, y)),
            LumaModes::Parts(modes) => {
                for (i, (dx, dy)) in CHILDREN.into_iter().enumerate() {
                    let [x, y] = [x + 4 * dx, y + 4 * dy];
                    let l = if dx == 0 { left(x, y) } else { modes[i - 1].value };
                    let t = if dy == 0 { top(x, y) } else { modes[i - 2].value };
                    modes[i].predicted = most_probable(l, t);
                }
            }
        }
    }

    pub(super) fn try_intra_luma_angle(
        &mut self, unit: &mut CodingUnit, xy @ [x, y]: [usize; 2], side: usize,
        q: Quantization, cost: i64, loss_milli: i64,
    ) {
        let LumaModes::Whole(current) = unit.luma else { return; };
        let chroma = chroma_mode(current.value, unit.explicit_chroma);
        let signal = |luma: IntraMode, chroma| q.lambda * (luma.bits() + 2 * i64::from(chroma));
        let refs = self.planes[0].references(x, y, side, self.depth);
        let approximate = |mode: IntraMode, explicit: Option<u8>| {
            let prediction = refs.prediction(mode.value, true, self.depth);
            let mut score = signal(mode, explicit.is_some()) / 4;
            for row in (0..side).step_by(2) {
                for col in (0..side).step_by(2) {
                    score += i64::from((self.planes[0].original(x + col, y + row)
                        - prediction.sample(col, row)).abs());
                }
            }
            score
        };
        let plan = current.predicted.into_iter().filter(|&angle| angle != current.value).filter_map(|value| {
            let explicit = [unit.explicit_chroma, None, Some(0), Some(1), Some(2), Some(3)]
                .into_iter().find(|&mode| chroma_mode(value, mode) == chroma)?;
            let direction = IntraMode { value, ..current };
            Some((approximate(direction, explicit), direction, explicit))
        }).min_by_key(|(score, direction, _)| (*score, direction.value));
        let Some((score, alternate, explicit)) = plan else { return; };
        if 100 * score > 120 * approximate(current, unit.explicit_chroma) { return; }

        let luma = &self.planes[0];
        let mut saved = [[0; CTU]; CTU];
        for (dy, row) in saved.iter_mut().take(side).enumerate() {
            let start = (y + dy) * luma.stride + x;
            row[..side].copy_from_slice(&luma.reconstructed[start..start + side]);
        }
        self.clear_luma_square(xy, side);
        let mut changed = unit.transform.clone();
        let fitted = self.refit_luma_transform(&mut changed, xy, side, alternate.value, None, q, 0);
        if let Some((rate, error)) = fitted {
            let cap = (side * side) as i64 * loss_milli / 1000;
            if error <= unit.errors[0] + cap
                && rate + signal(alternate, explicit.is_some()) < cost + signal(current, unit.explicit_chroma.is_some())
            {
                unit.luma = LumaModes::Whole(alternate);
                unit.explicit_chroma = explicit;
                unit.transform = changed;
                unit.errors[0] = error;
                for row in (y..y + side).step_by(MIN_CU) {
                    let index = self.index(x, row);
                    self.modes[index..index + side / MIN_CU].fill([alternate.value; 4]);
                }
                return;
            }
        }
        self.restore_luma_square(xy, side, xy, &saved);
    }

    pub(super) fn restore_luma_trial(&mut self, origin @ [x, y]: [usize; 2], saved: &[[i16; CTU]; CTU],
                          modes: Option<&IntraModePatch>) {
        self.restore_luma_square(origin, CTU, origin, saved);
        if let Some(modes) = modes {
            for (dy, row) in modes.iter().enumerate() {
                let start = self.index(x, y + dy * MIN_CU);
                self.modes[start..start + CTU / MIN_CU].copy_from_slice(row);
            }
        }
    }

    pub(super) fn refit_luma_transform(
        &mut self, tree: &mut TransformTree, [x, y]: [usize; 2], side: usize,
        mode: u8, parts: Option<[u8; 4]>, q: Quantization, remaining_splits: u8,
    ) -> Option<(i64, i64)> {
        let fitted = match tree {
            TransformTree::Leaf(blocks) => {
                blocks[0].as_ref()?;
                let (cost, error, block) = self.block(0, x, y, side, mode, q, None);
                blocks[0] = Some(block);
                (cost, error)
            }
            TransformTree::Split { children, .. } => {
                let half = side / 2;
                let mut totals = (0, 0);
                for (i, ((dx, dy), child)) in CHILDREN.into_iter().zip(children.iter_mut()).enumerate() {
                    let choice = parts.map_or(mode, |modes| modes[i]);
                    let (cost, error) = self.refit_luma_transform(
                        child, [x + dx * half, y + dy * half], half, choice, None, q,
                        remaining_splits.saturating_sub(1),
                    )?;
                    totals.0 += cost;
                    totals.1 += error;
                }
                totals
            }
        };
        if remaining_splits != 0 && side == 8 && parts.is_none() {
            return Some(self.pick_luma8_transform(tree, [x, y], mode, q, fitted));
        }
        Some(fitted)
    }

    pub(super) fn pick_luma8_transform(&mut self, incumbent: &mut TransformTree, xy @ [x, y]: [usize; 2], mode: u8,
        q: Quantization, before: (i64, i64),
    ) -> (i64, i64) {
        let plane = &self.planes[0];
        let saved: [[i16; 8]; 8] = std::array::from_fn(|dy| {
            let start = (y + dy) * plane.stride + x;
            plane.reconstructed[start..start + 8].try_into().unwrap()
        });
        self.clear_luma_square(xy, 8);
        let (cost, error, tree) = match incumbent {
            TransformTree::Split { chroma, .. } => {
                let (cost, error, block) = self.block(0, x, y, 8, mode, q, None);
                (cost, error, TransformTree::Leaf([Some(block), chroma[0].clone(), chroma[1].clone()]))
            }
            TransformTree::Leaf(blocks) => {
                let (mut cost, mut error) = (q.lambda, 0);
                let children = Box::new(CHILDREN.map(|(dx, dy)| {
                    let (child_cost, child_error, block) = self.block(0, x + dx * 4, y + dy * 4, 4, mode, q, None);
                    cost += child_cost;
                    error += child_error;
                    TransformTree::Leaf([Some(block), None, None])
                }));
                let chroma = [blocks[1].clone(), blocks[2].clone()];
                (cost, error, TransformTree::Split { children, chroma })
            }
        };
        if cost < before.0 {
            *incumbent = tree;
            (cost, error)
        } else {
            self.restore_luma_square(xy, 8, xy, &saved);
            before
        }
    }

    pub(super) fn clear_luma_square(&mut self, [x, y]: [usize; 2], side: usize) {
        let plane = &mut self.planes[0];
        for row in y..y + side {
            let offset = row * plane.stride + x;
            plane.reconstructed[offset..offset + side].fill(-1);
        }
    }

    pub(super) fn restore_luma_square<const N: usize>(
        &mut self, [x, y]: [usize; 2], side: usize, [base_x, base_y]: [usize; 2], saved: &[[i16; N]; N],
    ) {
        let plane = &mut self.planes[0];
        let dx = x - base_x;
        for (dy, pixels) in saved[y - base_y..y - base_y + side].iter().enumerate() {
            let start = (y + dy) * plane.stride + x;
            plane.reconstructed[start..start + side].copy_from_slice(&pixels[dx..dx + side]);
        }
    }
}
