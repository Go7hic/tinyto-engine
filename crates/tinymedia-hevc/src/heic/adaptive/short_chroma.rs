use super::*;

#[derive(Clone, Copy)]
pub(super) struct ShortChromaPolicy {
    pub(super) span: i32,
    pub(super) short_rate: i64,
    pub(super) chroma_weight: i64,
    pub(super) luma_loss_q8: i64,
    pub(super) nearest: bool,
    pub(super) trace: bool,
}

pub(super) fn short_chroma_policy() -> Option<ShortChromaPolicy> {
    crate::scoped_once!(Option<ShortChromaPolicy>, || {
        let raw = crate::preset::tuning_var("R232_SHORT_CHROMA").ok()?;
        let mut fields = raw.split(',');
        Some(ShortChromaPolicy {
            span: fields.next()?.parse::<i32>().ok()?.clamp(2, 16),
            short_rate: fields.next()?.parse::<i64>().ok()?.clamp(1, 100),
            chroma_weight: fields.next()?.parse::<i64>().ok()?.clamp(100, 800),
            luma_loss_q8: fields.next()?.parse::<i64>().ok()?.clamp(0, 256),
            nearest: fields.next() == Some("nearest"),
            trace: crate::preset::tuning_var_os("R232_CHROMA_TRACE").is_some(),
        })
    })
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn temporal_plane_options(&self, component: usize) -> AdaptiveOptions {
        let mut options = self.options;
        if cfg!(r334_p_ac_bias) && component == 0 && self.depth == 8 && !self.bidirectional && self.p_distances[0] > 0 {
            options.temporal_ac_bias = crate::scoped_once!(Option<u16>, || crate::preset::tuning_var("R334_P_AC_BIAS")
                .ok().and_then(|value| value.parse::<u16>().ok()).filter(|&bias| bias <= 171));
        }
        if component != 0 {
            if options.residual_trial.anchor {
                options.residual_trial = residual_trial(false);
            }
            options.residual_trial.ac = options.residual_trial.chroma_ac;
            options.scaling = options.video_scaling.list(false, true);
            options.residual_rate = options.residual_rate.map(|rate| rate.for_plane(true));
        }
        if self.options.residual_trial.zero_plane != 0 {
            options.residual_trial.zero_plane = 1 + u8::from(component != 0);
        }
        options
    }

    pub(super) fn short_chroma_policy(&self) -> Option<ShortChromaPolicy> {
        if self.bidirectional || self.depth != 8 || !self.use_inter_neighbours || self.neutral_chroma
            || self.p_distances[0] < 2
        {
            return None;
        }
        short_chroma_policy().filter(|policy| self.p_distances[0] <= policy.span)
    }

    pub(super) fn refit_short_chroma(&self, xy: [usize; 2], side: usize, q: Quantization, unit: &mut TemporalUnit) {
        let Some(policy) = self.short_chroma_policy() else { return };
        if side < 16 || unit.partition.is_some() || unit.transform.is_some() {
            return;
        }
        let Some(reference) = self.past_reference(PastMotion { vector: unit.vector, older: unit.older })
            else { return };
        let filters = if unit.vector == Vector::ZERO {
            None
        } else {
            let Some(filters) = self.motion_filters(reference, xy, side, unit.vector) else { return };
            Some(filters)
        };
        let mut options = self.temporal_plane_options(1);
        if policy.nearest {
            options.rdoq = false;
            options.picture.dead_zone = false;
            options.residual_trial.ac = 0;
            options.residual_trial.group = 0;
        }
        let color_lambda = (q.lambda * policy.short_rate / 100).max(1);
        let chroma_xy = xy.map(|v| v / 2);
        let chroma_prediction = filters.map_or(TemporalPrediction::CoLocated,
                                               |[_, filter]| TemporalPrediction::Filtered(filter));
        let solve_color = |component: usize| {
            let plane = &self.planes[component];
            let pixels = &reference.planes[component];
            macro_rules! solve {
                ($wrap:path) => {
                    solve_temporal(plane, pixels, chroma_xy, chroma_prediction, options,
                                   q.scale[component], color_lambda, i64::MAX, $wrap)
                };
            }
            let (_, error, block, pixels) = if side == 16 {
                solve!(Coefficients::N8)
            } else {
                solve!(Coefficients::N16)
            }?;
            (error < unit.errors[component]).then_some((error, block, pixels))
        };
        let color = [solve_color(1), solve_color(2)];
        if color.iter().all(Option::is_none) {
            return;
        }

        let Some((luma_context, range)) = live_residual_seed(false) else { return };
        let Some((color_context, _)) = live_residual_seed(true) else { return };
        let count = |trial: &TemporalUnit| {
            let mut contexts = [luma_context, color_context];
            let mut coder = Cabac::counter(range);
            for (c, block) in trial.blocks.iter().enumerate() {
                let luma = c == 0;
                block.write(&mut coder, &mut contexts[usize::from(!luma)], luma, self.options.transform_skip);
            }
            // Account for the change from a zero-residual merge to a
            // coded prediction separately from the coefficient contexts.
            coder.bits_q8(range) + i64::from(trial.coded()) * 1024
        };
        let original_bits = count(unit);
        let original_error = unit.errors;
        let quality_cost = |[y, cb, cr]: [i64; 3]| 200 * y + policy.chroma_weight * (cb + cr);
        let original_quality = quality_cost(original_error);
        let zero_luma = (policy.luma_loss_q8 > 0 && unit.blocks[0].coded()).then(|| {
            let plane = &self.planes[0];
            let predict = |row: usize, col: usize| {
                i32::from(reference.planes[0][(xy[1] + row) * plane.stride + xy[0] + col])
            };
            fn check<const N: usize, T: Copy + Into<i32>>(
                plane: &Plane<'_, T>, xy: [usize; 2], samples: [[i32; N]; N], limit: i64,
            ) -> Option<(i64, Vec<u8>)> {
                let source = plane.source_block::<N>(xy[0], xy[1]);
                let mut error = 0i64;
                for (p, s) in samples.iter().flatten().zip(source.iter().flatten()) {
                    error += i64::from(p - s).pow(2);
                    if error > limit {
                        return None;
                    }
                }
                Some((error, samples.into_iter().flatten().map(|v| v as u8).collect()))
            }
            let limit = original_error[0] + policy.luma_loss_q8 * (side * side) as i64 / 256;
            macro_rules! offer_luma {
                ($n:literal) => {
                    check::<$n, _>(plane, xy, filters.map_or_else(
                        || std::array::from_fn(|y| std::array::from_fn(|x| predict(y, x))),
                        |[filter, _]| filter.predict(&reference.planes[0], plane.stride),
                    ), limit)
                };
            }
            if side == 16 { offer_luma!(16) } else { offer_luma!(32) }
        }).flatten();
        let mut best = None;
        let mut best_value = 0;
        for mask in [1, 2, 3] {
            let mut trial = unit.clone();
            let mut changed = false;
            for (i, alt) in color.iter().enumerate() {
                if let Some((error, block, pixels)) = alt.as_ref().filter(|_| mask & (1 << i) != 0) {
                    trial.errors[i + 1] = *error;
                    trial.blocks[i + 1] = block.clone();
                    trial.samples[i + 1].clone_from(pixels);
                    changed = true;
                }
            }
            if !changed {
                continue;
            }
            let mut offer = |trial: &TemporalUnit| {
                let rate = count(trial) - original_bits;
                let value = (original_quality - quality_cost(trial.errors)) * 256 - 100 * q.lambda * rate;
                if value > best_value {
                    best_value = value;
                    best = Some((trial.clone(), rate));
                }
            };
            offer(&trial);
            if let Some((error, pixels)) = &zero_luma {
                trial.errors[0] = *error;
                trial.blocks[0].coefficients = None;
                trial.samples[0].clone_from(pixels);
                offer(&trial);
            }
        }
        if let Some((mut trial, rate)) = best {
            let error = std::array::from_fn::<_, 3, _>(|i| trial.errors[i] - original_error[i]);
            trial.cost = unit.cost + error.iter().sum::<i64>() + q.lambda * rate / 256;
            if policy.trace {
                let poc = RESIDUAL_FRAME.with_borrow(|frame| frame.as_ref().map_or(0, |frame| frame.poc));
                eprintln!("R232_CHROMA\t{poc}\t{}\t{}\t{side}\t{rate}\t{}\t{}\t{}\t{}",
                          xy[0], xy[1], error[0], error[1], error[2], u8::from(!trial.blocks[0].coded()));
            }
            *unit = trial;
        }
    }
}
