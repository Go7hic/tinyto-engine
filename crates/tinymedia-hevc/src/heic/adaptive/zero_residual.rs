use super::*;

#[derive(Clone, Copy)]
pub(super) struct TransformOmission {
    pub(super) planes: u8,
    pub(super) rate: i64,
}

impl TransformRefit {
    pub(super) fn for_zero_residual(role: u8, poc: u8, width: usize) -> Option<Self> {
        let &(policy, zero) = (&crate::scoped_once!(Option<(TransformRefitPolicy, TransformOmission)>, || {
                let value = crate::preset::tuning_var("R157_ZERO").ok()?;
                let mut fields = value.split(',');
                let roles = fields.next()?.parse::<u8>().ok()? & 14;
                let planes = fields.next()?.parse::<u8>().ok()? & 7;
                let mut number = |limit| {
                    fields
                        .next()?
                        .parse::<i64>()
                        .ok()
                        .map(|v| v.clamp(0, limit))
                };
                let policy = TransformRefitPolicy {
                    roles,
                    shapes: 0,
                    minimum_bits: number(512)?.max(1),
                    local_loss: number(4096)?,
                    structure: number(50)?.max(1),
                    picture_loss: number(512)?,
                };
                let zero = TransformOmission {
                    planes,
                    rate: number(400)?.max(1),
                };
                Some((policy, zero))
            }))
            .as_ref()
            .filter(|(policy, zero)| role & policy.roles != 0 && zero.planes != 0)?;
        Some(Self {
            policy,
            zero: Some(zero),
            levels: None,
            used: [0; 3],
            width,
            trace: crate::preset::tuning_var("R157_ZERO_TRACE").as_deref() == Ok("1"),
            shadow: crate::preset::tuning_var("R157_ZERO_SHADOW").as_deref() == Ok("1"),
            poc,
        })
    }
}

impl<const N: usize> BudgetPlane<N> {
    pub(super) fn remove_residual(
        &self,
        block: &mut Block,
        samples: &mut [u8],
        [x, y]: [usize; 2],
        side: usize,
        allowance: i64,
    ) -> Option<i64> {
        if !block.coded() {
            return None;
        }
        let mut loss = 0;
        let mut bias = [0i64; 2];
        for row in y..y + side {
            for col in x..x + side {
                let source = self.source[row][col];
                let before = i64::from(source - i32::from(samples[row * N + col]));
                let after = i64::from(source - self.predicted[row][col]);
                loss += after * after - before * before;
                bias[0] += before;
                bias[1] += after;
            }
        }
        let area = (side * side) as i64;
        if loss > area * allowance / 1024 || 4 * (bias[1].abs() - bias[0].abs()) > area {
            return None;
        }
        block.coefficients = None;
        for row in y..y + side {
            for col in x..x + side {
                samples[row * N + col] = self.predicted[row][col] as u8;
            }
        }
        Some(loss)
    }

    pub(super) fn remove_split_residual(
        &self,
        tree: &mut TransformTree,
        samples: &mut [u8],
        component: usize,
        [x, y]: [usize; 2],
        side: usize,
        allowance: i64,
    ) -> (usize, i64) {
        match tree {
            TransformTree::Leaf(blocks) => blocks[component]
                .as_mut()
                .and_then(|block| self.remove_residual(block, samples, [x, y], side, allowance))
                .map_or((0, 0), |loss| (1, loss)),
            TransformTree::Split { children, chroma } => {
                if component != 0
                    && let Some(block) = &mut chroma[component - 1]
                {
                    return self
                        .remove_residual(block, samples, [x, y], side, allowance)
                        .map_or((0, 0), |loss| (1, loss));
                }
                let mut result = (0, 0);
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter_mut()) {
                    let (count, loss) = self.remove_split_residual(
                        child,
                        samples,
                        component,
                        [x + dx * half, y + dy * half],
                        half,
                        allowance,
                    );
                    result.0 += count;
                    result.1 += loss;
                }
                result
            }
        }
    }

    pub(super) fn zero_unit_plane(&self, unit: &mut TemporalUnit, component: usize, allowance: i64) -> usize {
        let samples = &mut unit.samples[component];
        let (removed, loss) = if let Some(tree) = &mut unit.transform {
            self.remove_split_residual(tree, samples, component, [0, 0], N, allowance)
        } else {
            self.remove_residual(&mut unit.blocks[component], samples, [0, 0], N, allowance)
                .map_or((0, 0), |loss| (1, loss))
        };
        unit.errors[component] += loss;
        removed
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn zero_residual_candidate<const N: usize, const C: usize>(
        &self,
        original: &TemporalUnit,
        xy: [usize; 2],
        qp: u8,
        planes: u8,
        allowance: i64,
    ) -> Option<TransformRefitCandidate> {
        let is_coded = |c: usize| {
            planes & (1 << c) != 0
                && original
                    .transform
                    .as_ref()
                    .map_or_else(|| original.blocks[c].coded(), |tree| tree.coded(c))
        };
        if !(0..3).any(is_coded) {
            return None;
        }
        let (reference, prediction) = self.inter_prediction_at(xy, N, original)?;
        let mut unit = Box::new(original.clone());
        let mut removed = 0;
        let mut structure = [0; 2];
        if is_coded(0) {
            let luma = self.budget_plane::<N>(xy, 0, reference, &prediction);
            removed = luma.zero_unit_plane(&mut unit, 0, allowance);
            if removed != 0 {
                structure =
                    luma_structure_loss(&luma.source, &original.samples[0], &unit.samples[0]);
            }
        }
        for component in 1..3 {
            if is_coded(component) {
                let chroma = self.budget_plane::<C>(xy, component, reference, &prediction);
                removed += chroma.zero_unit_plane(&mut unit, component, allowance);
            }
        }
        if removed == 0 {
            return None;
        }
        if unit
            .transform
            .as_ref()
            .is_some_and(|tree| !(0..3).any(|c| tree.coded(c)))
        {
            unit.transform = None;
            for block in &mut unit.blocks {
                block.coefficients = None;
            }
        }
        Some(TransformRefitCandidate {
            unit,
            qp,
            structure,
        })
    }
}

#[cfg(test)]
#[test]
fn split_residual_omission_preserves_the_other_transform_blocks() {
    let block = || Block {
        coefficients: Some(Coefficients::N4(CoeffBuf::new([[1; 4]; 4]))),
        scan: Scan::Diagonal,
        skip: false,
    };
    let mut tree = TransformTree::Split {
        children: Box::new(std::array::from_fn(|_| {
            TransformTree::Leaf([Some(block()), None, None])
        })),
        chroma: [Some(block()), None],
    };
    let luma = BudgetPlane::new([[128; 8]; 8], std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let magnitude = if x < 4 && y < 4 { 1 } else { 8 };
                128 + if (x + y) % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
        }));
    let mut samples = [128; 64];
    assert_eq!(
        luma.remove_split_residual(&mut tree, &mut samples, 0, [0, 0], 8, 1024),
        (1, 16)
    );
    assert_eq!(&samples[..8], &[129, 127, 129, 127, 128, 128, 128, 128]);
    assert!(tree.coded(0) && tree.coded(1));
    let chroma = BudgetPlane::new([[128; 4]; 4], [[128; 4]; 4]);
    let mut samples = [128; 16];
    assert_eq!(
        chroma.remove_split_residual(&mut tree, &mut samples, 1, [0, 0], 4, 0),
        (1, 0)
    );
    assert!(tree.coded(0) && !tree.coded(1));
}
