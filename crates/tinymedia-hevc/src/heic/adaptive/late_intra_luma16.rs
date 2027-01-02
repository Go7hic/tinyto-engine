use super::*;

pub(super) struct LateIntraLuma16 {
    pub(super) minimum_bits: i64,
    pub(super) rate_percent: i64,
    pub(super) block_mse_milli: i64,
    pub(super) worst_ssim_millionths: i64,
    pub(super) picture_mse_milli: i64,
    pub(super) fit_groups: bool,
    pub(super) used: i64,
}

impl LateIntraLuma16 {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let config = crate::preset::tuning_var("R368_LATE_INTRA_LUMA").ok()?;
        let mut fields = config.split(',');
        let roles: u8 = fields.next()?.parse().ok()?;
        if roles & role == 0 {
            return None;
        }
        let mut number = |limit| fields.next()?.parse::<i64>().ok()
            .filter(|value| (0..=limit).contains(value));
        Some(Self {
            minimum_bits: number(4096)?,
            rate_percent: number(400)?,
            block_mse_milli: number(1000)?,
            worst_ssim_millionths: number(4000)?,
            picture_mse_milli: number(500)?,
            fit_groups: number(1)? != 0,
            used: 0,
        })
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_intra_luma16(
        &mut self, tree: &mut Tree, origin: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, fit: &mut LateIntraLuma16,
    ) {
        let [left, top] = origin;
        let [width, height] = [self.planes[0].width, self.planes[0].height];
        if left + CTU > width || top + CTU > height {
            return;
        }
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        for (index, (dx, dy)) in CHILDREN.into_iter().enumerate() {
            let Tree::Split(children) = tree else { return; };
            let preserve_edge = children[index + 1..].iter().flatten().any(|child| contains_intra(child));
            let child = Some(index);
            let Some((unit, mode)) = intra_transform_leaf(tree, child) else { continue; };
            let TransformTree::Leaf(blocks) = &unit.transform else { unreachable!(); };
            let Some(Block { coefficients: Some(Coefficients::N16(baseline)), scan, skip: false }) = &blocks[0]
                else { continue; };
            let baseline = baseline.as_ref();
            if approximate_coefficient_bits(baseline) < fit.minimum_bits {
                continue;
            }
            let scan = *scan;
            let [x, y] = [left + 16 * dx, top + 16 * dy];
            let plane = &self.planes[0];
            let source = plane.source_block::<16>(x, y);
            let old = std::array::from_fn(|dy| std::array::from_fn(|dx| {
                i32::from(plane.reconstructed[(y + dy) * plane.stride + x + dx])
            }));
            let predicted = plane.references(x, y, 16, 8).prediction(mode, true, 8).block::<16>();
            let scaling = self.options.video_scaling.list(true, false);
            let inverse = |levels: &[[i32; 16]; 16]| {
                transform::inverse_candidate(levels, q.scale[0], Kind::Dct, 8, scaling,
                    approximate_coefficient_bits(levels), self.options.inverse_search)
            };
            let mut check = inverse(baseline);
            let distortion = reconstruct_distortion(&mut check, &predicted, &source, 8);
            if check != old || distortion != unit.errors[0] {
                continue;
            }
            let remaining = (top * width + (left + CTU) * CTU) as i64 * fit.picture_mse_milli / 1000
                - fit.used;
            let maximum_error = remaining.min(fit.block_mse_milli * 256 / 1000);
            let residual = std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - predicted[y][x]));
            let transformed = transform::forward_inter_dct(residual);
            let step = 64 * 16 * i64::from(q.scale[0]);
            let search = crate::heic::residual::ResidualGroupSearch {
                contexts: contexts.residuals[1], range, luma: true, strength: fit.rate_percent, lambda: q.lambda,
            };
            let samples = |pixels: &[[i32; 16]; 16]| -> [u8; 256] {
                std::array::from_fn(|i| pixels[i / 16][i % 16] as u8)
            };
            let previous = samples(&old);
            let mut best = None;
            let mut best_cost = 0;
            let baseline_rate = |residual: &[[i32; 16]; 16]| {
                let mut context = contexts.residuals[1];
                let mut counter = Cabac::counter(range);
                context.write_block(&mut counter, residual, true, scan, None, false);
                counter.bits_q8(range)
            };
            let previous_rate = baseline_rate(baseline);
            let mut offer = |levels: &[[i32; 16]; 16]| {
                if levels == baseline || levels.iter().flatten().all(|&level| level == 0) {
                    return;
                }
                let mut pixels = inverse(levels);
                let error = reconstruct_distortion(&mut pixels, &predicted, &source, 8) - distortion;
                if error > maximum_error
                    || (preserve_edge && (pixels[15] != old[15] || (0..16).any(|row| pixels[row][15] != old[row][15])))
                    || luma_structure_loss(&source, &previous, &samples(&pixels))[1] > fit.worst_ssim_millionths
                {
                    return;
                }
                let saving = previous_rate - baseline_rate(levels);
                let cost = 100 * 256 * error - saving * q.lambda * fit.rate_percent;
                if saving > 0 && cost < best_cost {
                    best_cost = cost;
                    best = Some((*levels, pixels, error));
                }
            };
            if fit.fit_groups {
                if let Some(levels) = search.fit_groups_and_tail(&transformed, baseline, step, scaling, scan) {
                    offer(&levels);
                }
            }
            search.trim_tail(&transformed, baseline, step, scaling, scan, 3, offer);
            let Some((levels, pixels, error)) = best else { continue; };
            let initial = count(self, tree);
            let replace = |tree: &mut Tree, block| {
                let (unit, _) = intra_transform_leaf(tree, child).unwrap();
                let TransformTree::Leaf(blocks) = &mut unit.transform else { unreachable!(); };
                blocks[0].replace(block).unwrap()
            };
            let old = replace(tree, Block {
                coefficients: Some(Coefficients::N16(CoeffBuf::new(levels))), scan, skip: false,
            });
            let trial_bits = count(self, tree);
            let saving = initial - trial_bits;
            if saving > 0 && 100 * error < saving * q.lambda * fit.rate_percent {
                fit.used += error;
                intra_transform_leaf(tree, child).unwrap().0.errors[0] = distortion + error;
                self.planes[0].set_block(x, y, &pixels);
            } else {
                replace(tree, old);
            }
        }
    }
}
