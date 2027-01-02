use super::*;

#[derive(Clone, Copy)]
pub(super) struct InterLevelRefit {
    pub(super) role: u8,
    pub(super) strength: i64,
    pub(super) error: i64,
    pub(super) structure: i64,
    pub(super) minimum_bits: i64,
    pub(super) variants: u8,
    pub(super) beam: usize,
    pub(super) trace: bool,
    pub(super) apply: bool,
}

pub(super) fn inter_level_refit(role: u8) -> Option<InterLevelRefit> {
    (&crate::scoped_once!(Option<InterLevelRefit>, || {
        let value = crate::preset::tuning_var("R144_LEVEL_REFIT").ok()?;
        let mut fields = value.split(',');
        let role = fields.next()?.parse::<u8>().ok()? & 14;
        let mut limit = |min, max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(min, max));
        Some(InterLevelRefit {
            role,
            strength: limit(1, 400)?,
            error: limit(0, 200)?,
            structure: limit(1, 60)?,
            minimum_bits: limit(1, 128)?,
            variants: crate::preset::tuning_var("R144_LEVEL_VARIANTS").ok()
                .and_then(|v| v.parse::<u8>().ok()).unwrap_or(1) & 15,
            beam: crate::preset::tuning_var("R148_LEVEL_BEAM").ok()
                .and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1,4),
            trace: crate::preset::tuning_var("R144_LEVEL_TRACE").as_deref() == Ok("1"),
            apply: crate::preset::tuning_var("R144_LEVEL_SHADOW").as_deref() != Ok("1"),
        })
    })).filter(|fit| fit.role & role != 0).map(|fit| InterLevelRefit { role, ..fit })
}

pub(super) struct InterLevelInputs {
    pub(super) source: [[i32; CTU]; CTU],
    pub(super) predicted: [[i32; CTU]; CTU],
    pub(super) previous: [[i32; CTU]; CTU],
}

pub(super) struct LevelTrial<const N: usize> {
    pub(super) levels: [[i32; N]; N],
    pub(super) pixels: [[i32; N]; N],
    pub(super) loss: i64,
    pub(super) merit: i64,
}

pub(super) struct InterLevelSearch {
    pub(super) inputs: InterLevelInputs,
    pub(super) search: crate::heic::residual::ResidualGroupSearch,
    pub(super) options: AdaptiveOptions,
    pub(super) scale: i32,
    pub(super) fit: InterLevelRefit,
    pub(super) origin: [usize; 2],
}

impl InterLevelSearch {
    pub(super) fn candidate<const N: usize>(
        &self, original: &[[i32; N]; N], scan: Scan, [ox, oy]: [usize; 2],
    ) -> Option<LevelTrial<N>> {
        let active = |levels: &[[i32; N]; N]| levels.iter().flatten()
            .filter_map(|level| level.unsigned_abs().checked_ilog2())
            .map(|bits| i64::from(bits + 3)).sum::<i64>();
        if active(original) <= 12 {
            return None;
        }
        let step = 64 * N as i64 * i64::from(self.scale);
        let scaling = self.options.scaling;
        let crop = |matrix: &[[i32; CTU]; CTU]| -> [[i32; N]; N] {
            std::array::from_fn(|y| std::array::from_fn(|x| matrix[oy + y][ox + x]))
        };
        let source = crop(&self.inputs.source);
        let predicted = crop(&self.inputs.predicted);
        let previous = crop(&self.inputs.previous);
        let reconstruct = |levels: &[[i32; N]; N]| {
            let inverse = transform::inverse_candidate(levels, self.scale, Kind::Dct, 8, scaling,
                active(levels), self.options.inverse_search);
            std::array::from_fn(|y| std::array::from_fn(|x| (inverse[y][x] + predicted[y][x]).clamp(0, 255)))
        };
        if reconstruct(original) != previous {
            if self.fit.trace {
                eprintln!("R144_LEVEL_MISMATCH {} {} {} {N}", self.fit.role, self.origin[0] + ox, self.origin[1] + oy);
            }
            return None;
        }
        let residual = std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - predicted[y][x]));
        let transformed = transform::forward_inter_dct(residual);
        let count = |levels: &[[i32; N]; N]| {
            let mut state = self.search.contexts;
            let mut coder = Cabac::counter(self.search.range);
            state.write_block(&mut coder, levels, true, scan, None, false);
            coder.rounded_bits(self.search.range)
        };
        let before = count(original);
        let error = |pixels: &[[i32; N]; N]| source.iter().flatten().zip(pixels.iter().flatten())
            .map(|(&s, &t)| i64::from(s - t).pow(2)).sum::<i64>();
        let previous_error = error(&previous);
        let mut best: Option<LevelTrial<N>> = None;
        let mut offer = |levels: &[[i32; N]; N], family| {
            let saved = before - count(levels);
            if !self.fit.trace && saved < self.fit.minimum_bits {
                return;
            }
            let pixels = reconstruct(levels);
            let loss = error(&pixels) - previous_error;
            let quality = 10 * loss <= (N * N) as i64 * self.fit.error
                && texture_permits(&source, &previous, &pixels, self.fit.structure, 8);
            let merit = saved * self.search.lambda * self.fit.strength - 100 * loss;
            let accept = quality && saved >= self.fit.minimum_bits && merit > 0;
            if self.fit.trace {
                eprintln!("R144_LEVEL_TU {} {} {} {N} {family} {saved} {loss} {} {}", self.fit.role,
                    self.origin[0] + ox, self.origin[1] + oy, u8::from(quality), u8::from(accept));
            }
            if accept && best.as_ref().is_none_or(|current| merit > current.merit) {
                best = Some(LevelTrial { levels: *levels, pixels, loss, merit });
            }
        };
        if self.fit.variants & 1 != 0 {
            if let Some(levels) = self.search.fit_levels(&transformed, original, step, scaling, scan) {
                offer(&levels, "group");
            }
        }
        if self.fit.variants & 2 != 0 {
            self.search.trim_tail(&transformed, original, step, scaling, scan, 3, |levels| offer(levels, "tail"));
        }
        if self.fit.variants & 8 != 0 {
            if let Some(levels) = self.search.trellis(
                &transformed, original, step, scaling, scan, self.fit.beam,
            ) {
                offer(&levels, "trellis");
            }
        }
        best
    }

    pub(super) fn split(
        &self, tree: &mut TransformTree, [x, y]: [usize; 2], side: usize,
        pixels: &mut [u8; CTU * CTU], loss: &mut i64,
    ) -> bool {
        match tree {
            TransformTree::Split { children, .. } => {
                let mut changed = false;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter_mut()) {
                    let half = side / 2;
                    changed |= self.split(child, [x + dx * half, y + dy * half], half, pixels, loss);
                }
                changed
            }
            TransformTree::Leaf(blocks) => {
                let Some(block) = &mut blocks[0] else { return false; };
                macro_rules! revise {
                    ($levels:ident, $variant:ident) => {{
                        let Some(candidate) = self.candidate($levels, block.scan, [x, y]) else { return false; };
                        block.coefficients = Some(Coefficients::$variant(CoeffBuf::new(candidate.levels)));
                        *loss += candidate.loss;
                        for (dy, row) in candidate.pixels.into_iter().enumerate() {
                            let offset = (y + dy) * CTU + x;
                            pixels[offset..offset + side].copy_from_slice(&row.map(|sample| sample as u8));
                        }
                        true
                    }};
                }
                match &block.coefficients {
                    Some(Coefficients::N16(levels)) => revise!(levels, N16),
                    Some(Coefficients::N8(levels)) => revise!(levels, N8),
                    _ => false,
                }
            }
        }
    }
}

pub(super) enum InterLumaSyntax {
    Block(Coefficients),
    Transform(Box<TransformTree>),
}

impl InterLumaSyntax {
    pub(super) fn exchange(self, unit: &mut TemporalUnit) -> Self {
        match self {
            Self::Block(coefficients) => Self::Block(unit.blocks[0].coefficients.replace(coefficients).unwrap()),
            Self::Transform(transform) => Self::Transform(unit.transform.replace(transform).unwrap()),
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_inter_levels(
        &mut self,
        tree: &mut Tree,
        xy: [usize; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        delta: Option<i32>,
        fit: InterLevelRefit,
    ) {
        let Tree::Temporal(unit) = tree else { return; };
        if unit.partition.is_some() || fit.variants == 0
            || (unit.transform.is_some() && fit.variants & 4 == 0)
        {
            return;
        }
        if unit.transform.is_none() && !matches!(unit.blocks[0].coefficients, Some(Coefficients::N32(_))) {
            return;
        }
        let Some((reference, motion)) = self.inter_prediction_at(xy, CTU, unit) else { return; };
        let plane = &self.planes[0];
        let search = InterLevelSearch {
            inputs: InterLevelInputs {
                source: plane.source_block::<CTU>(xy[0], xy[1]),
                predicted: reconstruct_inter_prediction::<CTU, _>(plane, &reference.planes[0], xy, 0, &motion),
                previous: std::array::from_fn(|y| std::array::from_fn(|x| i32::from(unit.samples[0][y * CTU + x]))),
            },
            search: crate::heic::residual::ResidualGroupSearch {
                contexts: contexts.residuals[0], range, luma: true, strength: fit.strength, lambda: q.lambda,
            },
            options: self.options,
            scale: q.scale[0],
            fit,
            origin: xy,
        };
        let mut pixels = [0u8; CTU * CTU];
        let (candidate, loss) = if let Some(original) = &unit.transform {
            pixels.copy_from_slice(&unit.samples[0]);
            let mut syntax = original.clone();
            let mut loss = 0;
            if !search.split(&mut syntax, [0, 0], CTU, &mut pixels, &mut loss) {
                return;
            }
            (InterLumaSyntax::Transform(syntax), loss)
        } else {
            let Some(Coefficients::N32(original)) = &unit.blocks[0].coefficients else { unreachable!(); };
            let Some(candidate) = search.candidate(original, unit.blocks[0].scan, [0, 0]) else { return; };
            for (byte, sample) in pixels.iter_mut().zip(candidate.pixels.into_iter().flatten()) {
                *byte = sample as u8;
            }
            (InterLumaSyntax::Block(Coefficients::N32(CoeffBuf::new(candidate.levels))), candidate.loss)
        };
        let before = contexts.inter_residual_bits(range, CTU, unit, delta, self.options.transform_skip);
        let previous = candidate.exchange(unit);
        let after = contexts.inter_residual_bits(range, CTU, unit, delta, self.options.transform_skip);
        let saved = before - after;
        let accept = saved >= fit.minimum_bits && 100 * loss < saved * q.lambda * fit.strength;
        if fit.trace {
            eprintln!("R144_LEVEL {} {} {} {saved} {loss} 1 {}", fit.role, xy[0], xy[1], u8::from(accept));
        }
        if accept && fit.apply {
            unit.errors[0] += loss;
            unit.cost += loss - saved * q.lambda;
            unit.samples[0].copy_from_slice(&pixels);
            self.write_inter_neighbours(xy, CTU, Some(unit));
        } else {
            previous.exchange(unit);
        }
    }
}
