use super::*;

#[derive(Clone, Copy)]
pub(super) struct IntraTransformRate {
    pub(super) min_bits: i64,
    pub(super) loss_milli: i64,
    pub(super) structure: i64,
    pub(super) rate_percent: i64,
    pub(super) extra_mode: bool,
    pub(super) lambda_percent: i64,
    pub(super) trace: bool,
}

impl IntraTransformRate {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let (roles, policy, pictures) = crate::scoped_once!(Option<(u8, IntraTransformRate, Vec<u8>)>, || {
            let raw = crate::preset::tuning_var("R279_INTRA_RATE").ok()?;
            let mut fields = raw.split(',');
            let roles: u8 = fields.next()?.parse().ok()?;
            let mut number = || fields.next()?.parse::<i64>().ok().filter(|&n| n >= 0);
            let policy = Self {
                min_bits: number()?.clamp(16, 2_000),
                loss_milli: number()?.min(2_000),
                structure: number()?.min(10_000),
                rate_percent: number()?.clamp(20, 300),
                extra_mode: fields.next() == Some("mpm"),
                lambda_percent: crate::preset::tuning_var("R280_INTRA_LAMBDA").ok()
                    .and_then(|v| v.parse::<i64>().ok()).unwrap_or(100).clamp(45, 250),
                trace: crate::preset::tuning_var("R279_INTRA_TRACE").as_deref() == Ok("1"),
            };
            let pictures = crate::preset::tuning_var("R279_INTRA_PICTURES").map_or_else(
                |_| Some(Vec::new()),
                |pocs| pocs.split(',').map(|value| value.parse().ok()).collect(),
            )?;
            Some((roles, policy, pictures))
        })?;
        (roles & role != 0 && (pictures.is_empty() || pictures.contains(&poc))).then_some(policy)
    }
}

pub(super) fn last_intra_unit(
    tree: &mut Tree, xy: [usize; 2], side: usize,
) -> Option<(&mut Box<CodingUnit>, [usize; 2], usize)> {
    match tree {
        Tree::Leaf(unit) => Some((unit, xy, side)),
        Tree::Split(children) => {
            let (i, child) = children.iter_mut().enumerate().rev()
                .find_map(|(i, child)| Some((i, child.as_deref_mut()?)))?;
            let half = side / 2;
            let (dx, dy) = CHILDREN[i];
            last_intra_unit(child, [xy[0] + dx * half, xy[1] + dy * half], half)
        }
        _ => None,
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_intra_transform_rate(
        &mut self, tree: &mut Tree, origin: [usize; 2], q: Quantization, contexts: &Contexts,
        range: u16, delta: Option<i32>, policy: IntraTransformRate,
        forecast: Option<&DependentTiles>, poc: u8,
    ) {
        // A later CU in this subtree may already predict from an earlier CU.
        // Only the last CU can change its reconstruction after tree selection.
        let Some((unit, xy @ [x, y], side)) = last_intra_unit(tree, origin, CTU) else { return; };
        let LumaModes::Whole(mode) = unit.luma else { return; };
        if x + side > self.planes[0].width || y + side > self.planes[0].height
            || !(0..3).any(|c| unit.transform.coded(c))
        {
            return;
        }
        let initial_split = matches!(unit.transform, TransformTree::Split { .. });
        let before = unit.errors;
        let explicit_chroma = unit.explicit_chroma;
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        let initial_bits = count(self, tree);
        if initial_bits < policy.min_bits { return; }

        let mut original = std::array::from_fn(|_| Vec::new());
        self.save(x, y, side, &mut original);
        let mut selected_pixels = std::array::from_fn(|_| Vec::new());
        let mut selected = None;
        let mut best = 0;
        let limits = std::array::from_fn(|c| {
            before[c] + (side * side >> (2 * usize::from(c != 0))) as i64 * policy.loss_milli / 1000
        });
        let alternate = mode.predicted.into_iter().find(|&value| value != mode.value)
            .filter(|_| policy.extra_mode);
        for (value, split, rate_price) in std::iter::once((mode.value, !initial_split, 100))
            .chain(alternate.map(|value| (value, initial_split, 100)))
            .chain((policy.lambda_percent != 100).then_some((mode.value, initial_split, policy.lambda_percent)))
        {
            let mut trial_q = q;
            trial_q.lambda = (q.lambda * rate_price / 100).max(1);
            self.clear(x, y, side);
            let explicit = if value == mode.value { explicit_chroma }
                else { self.choose_chroma_mode(x / 2, y / 2, side / 2, value) };
            let modes = [value, chroma_mode(value, explicit)];
            let trial = if split {
                let Some(trial) = self.split_transform(xy, side, modes, trial_q, 0, i64::MAX, Some(limits))
                else { continue; };
                trial
            } else {
                self.transform(x, y, side, modes, trial_q, [true; 3], None)
            };
            if trial.errors.into_iter().zip(limits).any(|(trial, limit)| trial > limit)
                || !(0..3).any(|c| trial.tree.coded(c))
            {
                continue;
            }
            let luma = IntraMode { value, ..mode };
            let errors = std::array::from_fn::<_, 3, _>(|c| trial.errors[c] - before[c]);
            let unit = Box::new(CodingUnit {
                luma: LumaModes::Whole(luma),
                explicit_chroma: explicit,
                transform: trial.tree,
                cost: trial.cost + q.lambda * (luma.bits() + 2 * i64::from(explicit.is_some())),
                errors: trial.errors,
            });
            let replace = |tree: &mut Tree, node| {
                std::mem::replace(last_intra_unit(tree, origin, CTU).unwrap().0, node)
            };
            let prior = replace(tree, unit);
            let saved = initial_bits - count(self, tree);
            let candidate = replace(tree, prior);
            if forecast.is_none() && saved < 2 { continue; }
            let old_luma: Vec<_> = original[0].iter().map(|&sample| sample as u8).collect();
            let plane = &self.planes[0];
            let mut new_luma = Vec::with_capacity(side * side);
            for row in y..y + side {
                let offset = row * plane.stride + x;
                new_luma.extend(plane.reconstructed[offset..offset + side].iter().map(|&sample| sample as u8));
            }
            let [structure_loss, future_q8] = match side {
                8 => compare_intra_reconstruction(&plane.source_block::<8>(x, y), &old_luma, &new_luma, xy, forecast),
                16 => compare_intra_reconstruction(&plane.source_block::<16>(x, y), &old_luma, &new_luma, xy, forecast),
                32 => compare_intra_reconstruction(&plane.source_block::<32>(x, y), &old_luma, &new_luma, xy, forecast),
                _ => unreachable!(),
            };
            let saved_q8 = 256 * saved + future_q8;
            let score = saved_q8 * q.lambda * policy.rate_percent
                - 25_600 * (2 * errors[0] + errors[1] + errors[2]);
            if structure_loss > policy.structure || saved_q8 < 512 || score <= best { continue; }
            best = score;
            selected = Some((candidate, saved, errors, structure_loss, future_q8));
            self.save(x, y, side, &mut selected_pixels);
        }
        if let Some((unit, saved, errors, structure_loss, future_q8)) = selected {
            if policy.trace {
                eprintln!("R280_INTRA_RATE\t{poc}\t{x}\t{y}\t{side}\t{saved}\t{errors:?}\t{structure_loss}\t{future_q8}");
            }
            self.restore(x, y, side, &selected_pixels);
            if unit.luma.first() != mode.value {
                let depth = self.depths[self.index(x, y)] - u8::from(self.coding_side == WIDE_CTU);
                self.mark(x, y, side, unit.luma.corners(), depth);
            }
            *last_intra_unit(tree, origin, CTU).unwrap().0 = unit;
        } else {
            self.restore(x, y, side, &original);
        }
    }
}

pub(super) fn compare_intra_reconstruction<const N: usize>(
    source: &[[i32; N]; N], old: &[u8], new: &[u8], xy: [usize; 2], forecast: Option<&DependentTiles>,
) -> [i64; 2] {
    let structure = luma_structure_loss(source, old, new)[1];
    let rate = forecast.map_or(0, |forecast| {
        let matrix = |samples: &[u8]| std::array::from_fn(|row| {
            std::array::from_fn(|col| i32::from(samples[row * N + col]))
        });
        forecast.savings::<N>(xy, &matrix(old), &matrix(new))
    });
    [structure, rate]
}
