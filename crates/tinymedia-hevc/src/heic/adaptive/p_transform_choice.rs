use super::*;

#[derive(Clone, Copy)]
pub(super) struct PTransformProbe {
    pub(super) q: Quantization,
    pub(super) qp: u8,
    pub(super) poc: u8,
}

pub(super) fn p_transform_trace() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R137_P_TRACE").as_deref() == Ok("1"))
}

#[derive(Clone, Copy)]
pub(super) struct PResidualTreeRefit {
    pub(super) minimum_bits: i64,
    pub(super) minimum_saving: i64,
    pub(super) error_allowance: [i64; 3],
    pub(super) structure_allowance: i64,
}

impl PResidualTreeRefit {
    pub(super) fn configured() -> Option<Self> {
        crate::scoped_once!(Option<PResidualTreeRefit>, || {
            let raw = crate::preset::tuning_var("R259_P_RESIDUAL_TREE").ok()?;
            let [minimum_bits, minimum_saving, luma, chroma, structure] = raw
                .split(',')
                .map(str::parse::<i64>)
                .collect::<Result<Vec<_>, _>>()
                .ok()?
                .try_into()
                .ok()?;
            Some(Self {
                minimum_bits: minimum_bits.clamp(16, 512),
                minimum_saving: minimum_saving.clamp(1, 40),
                error_allowance: [luma, chroma, chroma].map(|allowance| allowance.clamp(0, 250)),
                structure_allowance: structure.clamp(0, 20_000),
            })
        })
    }
}

impl Contexts {
    pub(super) fn residual_snapshot(&self) -> Self {
        // Preserve the live residual probabilities without cloning the motion map.
        Self {
            split_cu: self.split_cu,
            split_transform: self.split_transform,
            part: self.part,
            luma_mode: self.luma_mode,
            chroma_mode: self.chroma_mode,
            cbf_y: self.cbf_y,
            cbf_c: self.cbf_c,
            delta_qp: self.delta_qp,
            sao_merge: self.sao_merge,
            sao_type: self.sao_type,
            residuals: self.residuals,
            predicted: None,
        }
    }

    pub(super) fn inter_residual_bits(
        &self,
        range: u16,
        side: usize,
        unit: &TemporalUnit,
        mut delta: Option<i32>,
        transform_skip: bool,
    ) -> i64 {
        let mut contexts = self.residual_snapshot();
        let mut counter = Cabac::counter(range);
        contexts.write_inter_residual(&mut counter, side, unit, &mut delta, transform_skip);
        counter.rounded_bits(range)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_p_residual_tree(
        &mut self,
        tree: &mut Tree,
        xy: [usize; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        delta: Option<i32>,
        policy: PResidualTreeRefit,
    ) -> Option<i64> {
        let Tree::Temporal(original) = tree else { return None; };
        if !original.coded() || original.partition.is_some() {
            return None;
        }
        let bits = |unit: &TemporalUnit| contexts.inter_residual_bits(
            range, CTU, unit, delta, self.options.transform_skip,
        );
        let original_bits = bits(original);
        if original_bits < policy.minimum_bits {
            return None;
        }
        let motion = BudgetMotion::new(original);
        let planes = self.budget_planes::<CTU, { CTU / 2 }>(xy, motion)?;
        // Both split levels use crops of this one motion-compensated predictor.
        let mut candidate = planes.split_transform_with(
            q, self.options, motion, Coefficients::N16, Coefficients::N8, None,
            |planes, part| {
                let residual = part.cost - part.errors.iter().sum::<i64>();
                if !part.coded() || residual < q.lambda * 22 {
                    return part;
                }
                let limits = std::array::from_fn(|c| {
                    part.errors[c] + part.errors[c] * policy.error_allowance[c] / 1_000
                });
                planes.split_transform(
                    q, self.options, motion, Coefficients::N8, Coefficients::N4, Some(limits),
                ).filter(|split| split.cost + 6 * q.lambda < part.cost).unwrap_or(part)
            },
        )?;
        let limits = std::array::from_fn::<_, 3, _>(|c| {
            original.errors[c] + original.errors[c] * policy.error_allowance[c] / 1_000
        });
        if candidate.errors.into_iter().zip(limits).any(|(error, limit)| error > limit) {
            return None;
        }
        let saved = original_bits - bits(&candidate);
        if saved < policy.minimum_saving {
            return None;
        }
        let [sum, peak] = luma_structure_loss(&planes.y.source, &original.samples[0], &candidate.samples[0]);
        if sum > 16 * policy.structure_allowance || peak > 3 * policy.structure_allowance {
            return None;
        }
        let error_change = candidate.errors.iter().sum::<i64>() - original.errors.iter().sum::<i64>();
        if error_change >= saved * q.lambda {
            return None;
        }
        candidate.cost = original.cost + error_change - saved * q.lambda;
        self.write_inter_neighbours(xy, CTU, Some(&candidate));
        **original = candidate;
        Some(saved)
    }

    pub(super) fn p_fixed_motion(
        &self,
        reference: &Reference,
        xy: [usize; 2],
        side: usize,
        q: Quantization,
        vector: Vector,
    ) -> Option<TemporalUnit> {
        let predictions = if vector == Vector::ZERO {
            [TemporalPrediction::CoLocated; 3]
        } else {
            let [y, c] = self.motion_filters(reference, xy, side, vector)?;
            [y, c, c].map(TemporalPrediction::Filtered)
        };
        Some(
            self.solve_temporal_unit(reference, xy, side, vector, q, predictions)
                .0,
        )
    }

    pub(super) fn p_fixed_split(
        &self,
        unit: &mut TemporalUnit,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        allow_recursion: bool,
    ) -> bool {
        let half = side / 2;
        let vector = unit.vector;
        let mut parts = [None, None, None, None];
        for ((dx, dy), slot) in CHILDREN.into_iter().zip(&mut parts) {
            let xy = [x + dx * half, y + dy * half];
            let Some(mut part) = self.p_fixed_motion(reference, xy, half, q, vector) else {
                return false;
            };
            if allow_recursion && half >= 16 && part.coded() {
                self.split_inter_tu(&mut part, reference, xy, half, q, 1);
            }
            *slot = Some(part);
        }
        let parts = parts.map(Option::unwrap);
        if !parts.iter().any(TemporalUnit::coded) {
            return false;
        }
        let mut errors = [0; 3];
        for (a, part) in errors.iter_mut().enumerate() {
            *part = parts.iter().map(|b| b.errors[a]).sum();
        }
        let mut parts = parts.into_iter();
        let children = Box::new(CHILDREN.map(|(dx, dy)| {
            let part = parts.next().unwrap();
            for (component, pixels) in part.samples.iter().enumerate() {
                let shift = usize::from(component != 0);
                let stride = side >> shift;
                let width = half >> shift;
                let origin = (dy * stride + dx) * width;
                for (row, samples) in pixels.chunks_exact(width).enumerate() {
                    let at = origin + row * stride;
                    unit.samples[component][at..at + width].copy_from_slice(samples);
                }
            }
            part.transform
                .map_or_else(|| TransformTree::Leaf(part.blocks.map(Some)), |tree| *tree)
        }));
        unit.transform = Some(Box::new(TransformTree::Split {
            children,
            chroma: [None, None],
        }));
        unit.errors = errors;
        true
    }

    pub(super) fn trace_p_transform(
        &self,
        contexts: &Contexts,
        range: u16,
        xy: [usize; 2],
        side: usize,
        unit: &TemporalUnit,
        delta: Option<i32>,
        probe: PTransformProbe,
    ) {
        if side < 16
            || !unit.coded()
            || unit.partition.is_some()
            || split_settings().inter_depth() == 0
        {
            return;
        }
        let reference = if unit.older {
            self.older_reference
        } else {
            self.reference
        };
        let Some(reference) = reference else {
            return;
        };
        let bits = |trial: &TemporalUnit| {
            contexts.inter_residual_bits(range, side, trial, delta, self.options.transform_skip)
        };
        let Some(mut trial) = self.p_fixed_motion(reference, xy, side, probe.q, unit.vector) else {
            return;
        };
        let baseline = [bits(unit), unit.errors[0], unit.errors[1], unit.errors[2]];
        let whole = [
            bits(&trial),
            trial.errors[0],
            trial.errors[1],
            trial.errors[2],
        ];
        let split = self
            .p_fixed_split(&mut trial, reference, xy, side, probe.q, false)
            .then(|| {
                [
                    bits(&trial),
                    trial.errors[0],
                    trial.errors[1],
                    trial.errors[2],
                ]
            });
        let mut hardware_quantizer = Quantization::new(23, self.depth, self.options.picture);
        let native_lambda = (i64::from(probe.q.scale[0]).pow(2) / (32 * 64)).max(1);
        hardware_quantizer.lambda =
            (hardware_quantizer.lambda * probe.q.lambda / native_lambda).max(1);
        let coarser = self
            .p_fixed_motion(reference, xy, side, hardware_quantizer, unit.vector)
            .map(|p| [bits(&p), p.errors[0], p.errors[1], p.errors[2]]);
        eprintln!(
            "P_TRANSFORM\t{:?}",
            (
                probe.poc,
                xy,
                side,
                probe.qp,
                unit.older,
                unit.transform.is_some(),
                baseline,
                whole,
                split,
                coarser
            ),
        );
    }
}
