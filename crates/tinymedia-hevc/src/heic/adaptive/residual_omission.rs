use super::*;

#[derive(Clone, Copy)]
pub(super) struct ResidualOmissionPolicy {
    pub(super) planes: u8,
    pub(super) allowance: [i64; 2],
    pub(super) bias: i64,
    pub(super) structure: i64,
    pub(super) min_bits: i64,
    pub(super) rate_percent: i64,
    pub(super) minimum_forecast_step: i8,
    pub(super) split_transform: bool,
}

pub(super) fn read_omission_policy(value: &str) -> Option<ResidualOmissionPolicy> {
    let mut fields = value.split(',');
    let planes = fields.next()?.parse::<u8>().ok()? & 7;
    let mut limit = |high| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(0, high));
    Some(ResidualOmissionPolicy {
        planes,
        allowance: [limit(100)?, limit(100)?],
        bias: limit(200)?,
        structure: limit(60)?,
        min_bits: limit(4096)?.max(1),
        rate_percent: limit(300)?,
        minimum_forecast_step: fields.next().and_then(|v| v.parse().ok()).unwrap_or(-3),
        split_transform: false,
    })
}

pub(super) fn split_omission_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R275_SPLIT_OMISSION").ok()
        .and_then(|v| v.parse::<u8>().ok()).unwrap_or(0) & 14)
}

impl TransformTree {
    pub(super) fn clear_residual_planes(&mut self, mask: u8) {
        match self {
            Self::Leaf(blocks) => {
                for (component, block) in blocks.iter_mut().enumerate() {
                    if mask & (1 << component) != 0 {
                        if let Some(block) = block {
                            block.coefficients = None;
                        }
                    }
                }
            }
            Self::Split { children, chroma } => {
                for child in children.iter_mut() {
                    child.clear_residual_planes(mask);
                }
                for (index, block) in chroma.iter_mut().enumerate() {
                    if mask & (2 << index) != 0 {
                        if let Some(block) = block {
                            block.coefficients = None;
                        }
                    }
                }
            }
        }
    }
}

impl TemporalUnit {
    pub(super) fn omit_split_residual(&mut self, mask: u8) {
        let tree = self.transform.as_mut().unwrap();
        tree.clear_residual_planes(mask);
        if (0..3).all(|i| !tree.coded(i)) {
            self.transform = None;
            for block in &mut self.blocks {
                block.coefficients = None;
            }
        }
    }
}

#[test]
fn split_omission_clears_only_selected_planes_and_removes_empty_transform() {
    let block = Block {
        coefficients: Some(Coefficients::N4(CoeffBuf::new([
            [1, 0, 0, 0], [0; 4], [0; 4], [0; 4],
        ]))),
        scan: Scan::Diagonal,
        skip: false,
    };
    let children = Box::new(std::array::from_fn(|_| TransformTree::Leaf([Some(block.clone()), None, None])));
    let mut unit = past_skip(PastMotion::default(), [Vec::new(), Vec::new(), Vec::new()], [0; 3], 0);
    unit.blocks[0] = block.clone();
    unit.transform = Some(Box::new(TransformTree::Split { children, chroma: [Some(block), None] }));
    unit.omit_split_residual(1);
    let remaining = unit.transform.as_ref().unwrap();
    assert!(!remaining.coded(0) && remaining.coded(1));
    unit.omit_split_residual(2);
    assert!(!unit.coded() && unit.transform.is_none());
}

pub(super) fn residual_omission_policy(role: u8) -> Option<ResidualOmissionPolicy> {
    if role == 2 {
        return crate::scoped_once!(Option<ResidualOmissionPolicy>, || read_omission_policy(&crate::preset::tuning_var("R141_P_OMIT").ok()?));
    }
    if role & 12 == 0 { return None; }
    (&crate::scoped_once!(Option<(u8, ResidualOmissionPolicy)>, || {
        let value = crate::preset::tuning_var("R141_B_OMIT").ok()?;
        let (roles, policy) = value.split_once(',')?;
        Some((roles.parse::<u8>().ok()? & 12, read_omission_policy(policy)?))
    })).filter(|(roles, _)| roles & role != 0).map(|(_, policy)| policy)
}

pub(super) fn p_omission_trace() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R141_P_OMIT_TRACE").as_deref() == Ok("1"))
}

pub(super) struct PlaneOmission {
    pub(super) samples: Vec<u8>,
    pub(super) sse: i64,
    pub(super) bias_change: i64,
    pub(super) mean_error_change: i64,
    pub(super) preserves_structure: bool,
}

pub(super) fn test_plane_omission<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    [x, y]: [usize; 2],
    prediction: [[i32; N]; N],
    current: &[u8],
    current_error: i64,
    chroma: bool,
    policy: Option<ResidualOmissionPolicy>,
) -> Option<PlaneOmission> {
    let source = plane.source_block::<N>(x, y);
    let limit = policy.map_or(i64::MAX, |p| current_error + (N * N) as i64 * p.allowance[usize::from(chroma)] / 10);
    let mut error = 0;
    let mut bias = [0i64; 2];
    let mut local_mean = [[[0i64; 8]; 8]; 2];
    let tracing = policy.is_none();
    let local = local_omission_milli().filter(|_| !chroma && !tracing);
    let track_local = tracing || local.is_some();
    for (row, (original, predicted)) in source.iter().zip(&prediction).enumerate() {
        for (column, (&a, &b)) in original.iter().zip(predicted).enumerate() {
            let z = i64::from(a - b);
            let r = i64::from(a - i32::from(current[row * N + column]));
            error += z * z;
            bias[0] += r;
            bias[1] += z;
            if track_local {
                local_mean[0][row / 4][column / 4] += r;
                local_mean[1][row / 4][column / 4] += z;
            }
        }
        if error > limit { return None; }
    }
    let bias_change = bias[1].abs() - bias[0].abs();
    if policy.is_some_and(|p| 100 * bias_change > (N * N) as i64 * p.bias) {
        return None;
    }
    let structure = policy.map_or(12, |p| p.structure);
    let preserves_structure = chroma || structure == 0 || {
        let previous = std::array::from_fn(|y| std::array::from_fn(|x| i32::from(current[y * N + x])));
        texture_permits(&source, &previous, &prediction, structure, 8)
    };
    if policy.is_some() && !preserves_structure {
        return None;
    }
    let mean_error_change = if track_local {
        let [old, new] = local_mean.map(|grid| grid.into_iter().flatten().map(|n| n * n).sum::<i64>());
        new - old
    } else {
        0
    };
    if local.is_some_and(|milli| mean_error_change * 1000 > milli * (N * N * 16) as i64) {
        return None;
    }
    Some(PlaneOmission {
        samples: prediction.into_iter().flatten().map(|p| p as u8).collect(),
        sse: error, bias_change, mean_error_change, preserves_structure,
    })
}

impl Contexts {
    pub(super) fn omitted_residual_bits(
        &self,
        range: u16,
        side: usize,
        unit: &mut TemporalUnit,
        delta: Option<i32>,
        skip: bool,
        omit: u8,
    ) -> i64 {
        let saved: [_; 3] = std::array::from_fn(|i| {
            if omit & (1 << i) == 0 { None } else { unit.blocks[i].coefficients.take() }
        });
        let bits = self.inter_residual_bits(range, side, unit, delta, skip);
        for (i, coefficients) in saved.into_iter().enumerate() {
            if omit & (1 << i) != 0 {
                unit.blocks[i].coefficients = coefficients;
            }
        }
        bits
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn residual_omission_test(
        &self,
        xy: [usize; 2],
        side: usize,
        unit: &TemporalUnit,
        policy: Option<ResidualOmissionPolicy>,
    ) -> Option<[Option<PlaneOmission>; 3]> {
        if unit.partition.is_some() || unit.b_rectangles.is_some()
            || unit.transform.is_some() && policy.is_none_or(|p| !p.split_transform)
            || !unit.coded() || side < 16
        {
            return None;
        }
        let (reference, predictor) = self.inter_prediction_at(xy, side, unit)?;
        Some(std::array::from_fn(|component| {
            let coded = unit.transform.as_ref().map_or_else(
                || unit.blocks[component].coded(), |tree| tree.coded(component),
            );
            if !coded
                || policy.is_some_and(|p| p.planes & (1 << component) == 0) {
                return None;
            }
            let chroma = component != 0;
            let shift = usize::from(chroma);
            let plane = &self.planes[component];
            let from = &reference.planes[component];
            let pos = xy.map(|p| p >> shift);
            let current = &unit.samples[component];
            let error = unit.errors[component];
            macro_rules! test {
                ($size:literal) => {
                    test_plane_omission(plane, pos, reconstruct_inter_prediction::<$size, _>(
                        plane, from, pos, component, &predictor,
                    ), current, error, chroma, policy)
                };
            }
            match side >> shift {
                8 => test!(8),
                16 => test!(16),
                32 => test!(32),
                _ => None,
            }
        }))
    }

    pub(super) fn trace_p_omission(
        &self, contexts: &Contexts, range: u16, xy: [usize; 2], side: usize,
        unit: &mut TemporalUnit, delta: Option<i32>, probe: PTransformProbe,
    ) {
        let Some(probes) = self.residual_omission_test(xy, side, unit, None) else { return; };
        let stats = probes.map(|p| p.map_or([-1, 0, 0, 0], |p| [
            p.sse, p.bias_change, p.mean_error_change, i64::from(p.preserves_structure),
        ]));
        let omit = (0..3).fold(0, |mask, i| if stats[i][0] >= 0 { mask | (1 << i) } else { mask });
        let bits: [i64; 8] = std::array::from_fn(|m| {
            if m as u8 & !omit != 0 { return -1; }
            contexts.omitted_residual_bits(range, side, unit, delta, self.options.transform_skip, m as u8)
        });
        eprintln!("P_OMISSION\t{:?}", (probe.poc, xy, side, probe.qp,
            [unit.vector.x, unit.vector.y], u8::from(unit.older), unit.errors, stats, bits));
    }

    pub(super) fn refit_residual_omission(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization, contexts: &Contexts,
        range: u16, delta: Option<i32>, policy: ResidualOmissionPolicy,
        forecast: Option<&DependentTiles>,
    ) {
        let Tree::Temporal(unit) = tree else { return; };
        let Some(mut candidates) = self.residual_omission_test(xy, CTU, unit, Some(policy)) else { return; };
        if let (Some(tiles), Some(luma)) = (forecast, &candidates[0]) {
            let matrix = |samples: &[u8]| -> [[i32; CTU]; CTU] {
                std::array::from_fn(|y| std::array::from_fn(|x| i32::from(samples[y * CTU + x])))
            };
            let savings = tiles.savings(xy, &matrix(&unit.samples[0]), &matrix(&luma.samples));
            if savings < 0 {
                candidates[0] = None;
            }
        }
        let available = (0..3).fold(0, |mask, i| {
            if candidates[i].is_some() { mask | (1 << i) } else { mask }
        });
        if available == 0 { return; }
        let split = unit.transform.is_some();
        let count = |candidate: Box<TemporalUnit>| contexts.count_inter_tree(
            range, self, xy, CTU, &mut Tree::Temporal(candidate), delta,
        );
        let original = if split {
            count(unit.clone())
        } else {
            contexts.inter_residual_bits(range, CTU, unit, delta, self.options.transform_skip)
        };
        let base_errors = unit.errors;
        let gain = |mask: u8| {
            (0..3).filter(|&i| mask & (1 << i) != 0).map(|i| {
                let extra = candidates[i].as_ref().unwrap().sse - base_errors[i];
                extra * if i == 0 { 2 } else { 1 }
            }).sum::<i64>()
        };
        let mut mask = available;
        let mut best = (0, 0);
        while mask != 0 {
            let remaining = if split {
                let mut trial = unit.clone();
                trial.omit_split_residual(mask);
                count(trial)
            } else {
                contexts.omitted_residual_bits(range, CTU, unit, delta, self.options.transform_skip, mask)
            };
            let bits = original - remaining;
            let score = bits * q.lambda * policy.rate_percent / 100 - gain(mask);
            if bits >= policy.min_bits && score > best.0 {
                best = (score, mask);
            }
            mask = (mask - 1) & available;
        }
        if best.1 == 0 { return; }
        if split {
            unit.omit_split_residual(best.1);
        }
        for (i, plane) in candidates.into_iter().enumerate() {
            if best.1 & (1 << i) == 0 { continue; }
            let plane = plane.unwrap();
            if !split {
                unit.blocks[i].coefficients = None;
            }
            unit.samples[i] = plane.samples;
            unit.errors[i] = plane.sse;
        }
        self.write_inter_neighbours(xy, CTU, Some(unit));
    }
}
