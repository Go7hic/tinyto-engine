use super::*;

#[derive(Clone, Copy)]
pub(super) struct ReferenceLevelPolicy {
    pub(super) price: i64,
    pub(super) boost: i32,
    pub(super) bits_per_picture: i64,
    pub(super) structure: i64,
    pub(super) minimum_side: usize,
    pub(super) absolute_weight: i64,
    pub(super) maximum_bias_error: i32,
    pub(super) local_levels: usize,
    pub(super) guide_only: bool,
    pub(super) trace: bool,
}

impl ReferenceLevelPolicy {
    pub(super) fn get(role: u8) -> Option<Self> {
        (&crate::scoped_once!(Option<(u8, ReferenceLevelPolicy)>, || {
                let raw = crate::preset::tuning_var("R150_REFERENCE_LEVELS").ok()?;
                let mut fields = raw.split(',');
                let roles = fields.next()?.parse::<u8>().ok()? & 6;
                let mut next = |maximum| {
                    fields
                        .next()?
                        .parse::<i64>()
                        .ok()
                        .map(|v| v.clamp(0, maximum))
                };
                Some((
                    roles,
                    Self {
                        price: next(600)?,
                        boost: next(3)? as i32,
                        bits_per_picture: next(200_000)?,
                        structure: next(50)?.max(1),
                        minimum_side: next(32)?.max(8) as usize,
                        absolute_weight: next(64).unwrap_or(0),
                        maximum_bias_error: next(255).unwrap_or(255) as i32,
                        local_levels: crate::preset::tuning_var("R151_LOCAL_LEVELS")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(0)
                            .min(6),
                        guide_only: false,
                        trace: crate::preset::tuning_var("R150_REFERENCE_TRACE").as_deref() == Ok("1"),
                    },
                ))
            }))
            .filter(|(roles, _)| roles & role != 0)
            .map(|(_, policy)| policy)
    }

    pub(super) fn temporal() -> Option<Self> {
        crate::scoped_once!(Option<ReferenceLevelPolicy>, || {
            let raw = crate::preset::tuning_var("R230_GUIDE").ok()?;
            let values: Vec<i64> = raw.split(',').map(str::parse).collect::<Result<_,_>>().ok()?;
            let [price, bits, structure, minimum_side] = <[i64;4]>::try_from(values).ok()?;
            if !(1..=600).contains(&price) || !(0..=8192).contains(&bits)
                || !(1..=50).contains(&structure) || !matches!(minimum_side, 8 | 16 | 32)
            {
                return None;
            }
            Some(Self { price, boost: 0, bits_per_picture: bits, structure,
                minimum_side: minimum_side as usize, absolute_weight: 0, maximum_bias_error: 255,
                local_levels: 0, guide_only: true, trace: crate::heic::video::temporal_source_trace() })
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReferenceLevelSearch<'a> {
    pub(super) policy: ReferenceLevelPolicy,
    pub(super) q: Quantization,
    pub(super) contexts: &'a Contexts,
    pub(super) range: u16,
    pub(super) delta: Option<i32>,
    pub(super) origin: [usize; 2],
    pub(super) protected: &'a IntraReferenceSamples,
    pub(super) options: AdaptiveOptions,
    pub(super) dependents: Option<&'a DependentTiles>,
    pub(super) target: Option<(&'a [u8], [usize; 2])>,
}

impl ReferenceLevelSearch<'_> {
    pub(super) fn trial<const N: usize>(
        &self,
        source: [[i32; N]; N],
        predicted: [[i32; N]; N],
        previous: [[i32; N]; N],
        original: &Block,
        at: [usize; 2],
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> Option<(Block, [[i32; N]; N], [i64; 3])> {
        if N < self.policy.minimum_side || !original.coded() || original.skip {
            return None;
        }
        let scale = self.q.scale[0];
        let scaling = self.options.video_scaling.list(false, false);
        let scan = original.scan;
        let old_levels = match original.coefficients.as_ref()? {
            Coefficients::N4(levels) => levels.as_flattened(),
            Coefficients::N8(levels) => levels.as_flattened(),
            Coefficients::N16(levels) => levels.as_flattened(),
            Coefficients::N32(levels) => levels.as_flattened(),
        };
        let coefficient_options = EncodeOptions {
            dead_zone: false,
            ..self.options.picture
        };
        let encode = |block: &Block| {
            let mut residual = self.contexts.residuals[0];
            let mut count = Cabac::counter(self.range);
            block.write(&mut count, &mut residual, true, self.options.transform_skip);
            count.bits_q8(self.range)
        };
        let original_bits = std::cell::OnceCell::new();
        let error = |pixels: &[[i32; N]; N]| {
            pixels.iter().flatten().zip(source.iter().flatten()).fold(
                [0i64; 2],
                |[squared, absolute], (&a, &b)| {
                    let e = i64::from(a - b);
                    [squared + e * e, absolute + e.abs()]
                },
            )
        };
        let previous_error = error(&previous);
        let mut winner = None;
        let mut best_profit = 0;
        let mut offer = |levels: [[i32; N]; N]| {
            if levels.as_flattened() == old_levels {
                return;
            }
            let active = levels
                .iter()
                .flatten()
                .filter_map(|level| level.unsigned_abs().checked_ilog2())
                .map(|bits| i64::from(bits + 3))
                .sum();
            if active == 0 {
                return;
            }
            let inverse = transform::inverse_candidate(
                &levels,
                scale,
                Kind::Dct,
                8,
                scaling,
                active,
                self.options.inverse_search,
            );
            let pixels = std::array::from_fn(|y| {
                std::array::from_fn(|x| (inverse[y][x] + predicted[y][x]).clamp(0, 255))
            });
            let [squared, absolute] = error(&pixels);
            let gain = previous_error[0] - squared;
            let merit = gain + self.policy.absolute_weight * (previous_error[1] - absolute);
            if gain <= 0
                || !self.protected.permits(at, &previous, &pixels)
                || !texture_permits(&source, &previous, &pixels, self.policy.structure, 8)
            {
                return;
            }
            let block = Block {
                coefficients: Some(wrap(CoeffBuf::new(levels))),
                scan,
                skip: false,
            };
            let extra = encode(&block) - *original_bits.get_or_init(|| encode(original));
            let savings = self
                .dependents
                .map_or(0, |tiles| tiles.savings(at, &previous, &pixels));
            let profit = merit * 256 * 100 - (extra - savings) * self.q.lambda * self.policy.price;
            if profit > best_profit {
                best_profit = profit;
                winner = Some((block, pixels, [gain, merit, savings]));
            }
        };
        let quantize = |residual, quantization, rdoq| {
            let mut levels = [[0; N]; N];
            transform::quantize_variants(
                &residual,
                scale,
                quantization,
                Kind::Dct,
                8,
                rdoq,
                scan,
                0,
                0,
                false,
                false,
                scaling,
                0,
                0,
                0,
                None,
                0,
                None,
                &mut levels,
                None,
                None,
            );
            levels
        };
        if !self.policy.guide_only {
            let boosts = [0, self.policy.boost];
            for &boost in &boosts[..1 + usize::from(self.policy.boost != 0)] {
                let residual = std::array::from_fn(|y| {
                    std::array::from_fn(|x| {
                        let s = source[y][x];
                        let error = s - previous[y][x];
                        let direction = if error.abs() <= self.policy.maximum_bias_error {
                            error.signum()
                        } else {
                            0
                        };
                        let target = (s + boost * direction).clamp(0, 255);
                        target - predicted[y][x]
                    })
                });
                offer(quantize(residual, coefficient_options, false));
            }
        }
        let guide: Option<[[i32; N]; N]> = self
            .target
            .map(|(pixels, [width, height])| {
                std::array::from_fn(|y| {
                    std::array::from_fn(|x| {
                        i32::from(
                            pixels
                                [(at[1] + y).min(height - 1) * width + (at[0] + x).min(width - 1)],
                        )
                    })
                })
            })
            .or_else(|| {
                self.dependents
                    .and_then(|tiles| tiles.projected(at, &source))
            });
        if let Some(reference) = guide.filter(|guide| *guide != source) {
            let residual =
                std::array::from_fn(|y| std::array::from_fn(|x| reference[y][x] - predicted[y][x]));
            offer(quantize(residual, self.options.picture, self.options.rdoq));
            offer(quantize(residual, coefficient_options, false));
        }
        if self.policy.local_levels != 0 {
            const LEADING: [(usize, usize); 6] = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)];
            let residual =
                std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - predicted[y][x]));
            let transformed = transform::forward_inter_dct(residual);
            let base_step = 64 * N as i64 * i64::from(scale);
            let current: [[i32; N]; N] =
                std::array::from_fn(|y| std::array::from_fn(|x| old_levels[y * N + x]));
            for &(x, y) in &LEADING[..self.policy.local_levels] {
                let step = base_step * i64::from(scaling.factor::<N>(x, y)) / 16;
                let previous = i64::from(current[y][x]) * step;
                let residual = transformed[y][x] - previous;
                // A change by one level can only be closer after crossing
                // the center of the adjacent quantization interval.
                if residual.abs() * 2 < step {
                    continue;
                }
                let mut levels = current;
                levels[y][x] += residual.signum() as i32;
                if coefficient_options.hide_signs {
                    crate::heic::residual::hide_signs(
                        &transformed,
                        &mut levels,
                        base_step,
                        scan,
                        scaling,
                    );
                }
                offer(levels);
            }
        }
        winner
    }
}

pub(super) struct ReferenceLevelInput<'a, const N: usize> {
    pub(super) source: [[i32; N]; N],
    pub(super) prediction: [[i32; N]; N],
    pub(super) old: &'a [u8],
}

impl<const N: usize> ReferenceLevelInput<'_, N> {
    pub(super) fn selected<const S: usize>(
        &self,
        search: &ReferenceLevelSearch<'_>,
        block: &Block,
        [x, y]: [usize; 2],
        wrap: fn(CoeffBuf<S>) -> Coefficients,
    ) -> Option<(Block, [[i32; S]; S], [i64; 3])> {
        debug_assert!(x + S <= N && y + S <= N);
        let crop = |matrix: &[[i32; N]; N]| {
            std::array::from_fn(|dy| std::array::from_fn(|dx| matrix[y + dy][x + dx]))
        };
        let before = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| i32::from(self.old[(y + dy) * N + x + dx]))
        });
        let at = [search.origin[0] + x, search.origin[1] + y];
        search.trial(
            crop(&self.source),
            crop(&self.prediction),
            before,
            block,
            at,
            wrap,
        )
    }

    pub(super) fn transform(
        &self,
        search: &ReferenceLevelSearch<'_>,
        tree: &mut TransformTree,
        [x, y]: [usize; 2],
        side: usize,
        samples: &mut [u8],
        gain: &mut [i64; 3],
    ) {
        match tree {
            TransformTree::Split { children, .. } => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter_mut()) {
                    self.transform(
                        search,
                        child,
                        [x + dx * half, y + dy * half],
                        half,
                        samples,
                        gain,
                    );
                }
            }
            TransformTree::Leaf(blocks) => {
                let Some(block) = &mut blocks[0] else {
                    return;
                };
                macro_rules! apply {
                    ($side:literal, $kind:ident) => {
                        if let Some((candidate, pixels, saved)) =
                            self.selected::<$side>(search, block, [x, y], Coefficients::$kind)
                        {
                            *block = candidate;
                            for (total, change) in gain.iter_mut().zip(saved) {
                                *total += change;
                            }
                            for (dy, row) in pixels.into_iter().enumerate() {
                                let at = (y + dy) * N + x;
                                samples[at..at + $side].copy_from_slice(&row.map(|p| p as u8));
                            }
                        }
                    };
                }
                match side {
                    8 => apply!(8, N8),
                    16 => apply!(16, N16),
                    32 => apply!(32, N32),
                    _ => {}
                }
            }
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_reference_tree(
        &mut self,
        tree: &mut Tree,
        xy: [usize; 2],
        side: usize,
        search: &ReferenceLevelSearch<'_>,
        protected: &mut IntraReferenceSamples,
        spent: &mut i64,
        poc: u8,
    ) {
        match tree {
            Tree::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children).rev() {
                    if let Some(child) = child {
                        self.refit_reference_tree(
                            child,
                            [xy[0] + dx * half, xy[1] + dy * half],
                            half,
                            search,
                            protected,
                            spent,
                            poc,
                        );
                    }
                }
            }
            Tree::Leaf(unit) => protected.protect(&unit.transform, xy, side),
            Tree::Temporal(unit) if unit.coded() && unit.partition.is_none() => {
                let leaf = ReferenceLevelSearch {
                    origin: xy,
                    protected,
                    ..*search
                };
                match side {
                    8 => {
                        self.refit_reference_levels::<8>(unit, &leaf, spent, poc, Coefficients::N8)
                    }
                    16 => self.refit_reference_levels::<16>(
                        unit,
                        &leaf,
                        spent,
                        poc,
                        Coefficients::N16,
                    ),
                    32 => self.refit_reference_levels::<32>(
                        unit,
                        &leaf,
                        spent,
                        poc,
                        Coefficients::N32,
                    ),
                    _ => unreachable!(),
                }
            }
            _ => {}
        }
    }

    pub(super) fn refit_reference_levels<const N: usize>(
        &mut self,
        unit: &mut TemporalUnit,
        search: &ReferenceLevelSearch<'_>,
        spent: &mut i64,
        poc: u8,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) {
        let xy = search.origin;
        if N < search.policy.minimum_side {
            return;
        }
        let Some((reference, motion)) = self.inter_prediction_at(xy, N, unit) else {
            return;
        };
        let plane = &self.planes[0];
        let input = ReferenceLevelInput {
            source: plane.source_block::<N>(xy[0], xy[1]),
            prediction: reconstruct_inter_prediction(plane, &reference.planes[0], xy, 0, &motion),
            old: &unit.samples[0],
        };
        let (candidate, samples, [gain, merit, savings]) = if let Some(tree) = &unit.transform {
            let mut trial = tree.clone();
            let mut gain = [0; 3];
            let mut samples = input.old.to_vec();
            input.transform(search, &mut trial, [0, 0], N, &mut samples, &mut gain);
            if gain[0] == 0 {
                return;
            }
            (InterLumaSyntax::Transform(trial), samples, gain)
        } else {
            let Some((block, pixels, gain)) =
                input.selected::<N>(search, &unit.blocks[0], [0, 0], wrap)
            else {
                return;
            };
            let samples = pixels
                .into_iter()
                .flatten()
                .map(|sample| sample as u8)
                .collect();
            (
                InterLumaSyntax::Block(block.coefficients.unwrap()),
                samples,
                gain,
            )
        };
        let bits = |u: &TemporalUnit| {
            search.contexts.inter_residual_bits(
                search.range,
                N,
                u,
                search.delta,
                self.options.transform_skip,
            )
        };
        let before = bits(unit);
        let original = candidate.exchange(unit);
        let extra = bits(unit) - before;
        let gain_value =
            256 * 100 * merit - (256 * extra - savings) * search.q.lambda * search.policy.price;
        if gain_value <= 0 || *spent + extra > search.policy.bits_per_picture {
            original.exchange(unit);
            return;
        }
        *spent += extra;
        unit.errors[0] -= gain;
        unit.cost += extra * search.q.lambda - gain;
        unit.samples[0] = samples;
        self.write_inter_neighbours(xy, N, Some(unit));
        if search.policy.trace {
            eprintln!(
                "R150_REFERENCE\t{poc}\t{}\t{}\t{N}\t{extra}\t{gain}\t{spent}",
                xy[0], xy[1]
            );
            if search.dependents.is_some() {
                eprintln!(
                    "R151_DEPENDENT\t{poc}\t{}\t{}\t{N}\t{extra}\t{savings}",
                    xy[0], xy[1]
                );
            }
        }
    }
}
