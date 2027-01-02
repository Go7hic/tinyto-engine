use super::*;

#[derive(Clone, Copy)]
pub(super) struct SplitPlanePolicy {
    pub(super) share_prediction: bool,
    pub(super) check_prediction: bool,
    pub(super) bound: bool,
}

impl SplitPlanePolicy {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<SplitPlanePolicy>, || {
            let value = crate::preset::tuning_var("R328_SPLIT").ok()?;
            let (share_prediction, bound) = match value.as_str() {
                "defer" => (false, false),
                "share" => (true, false),
                "bound" => (false, true),
                "both" => (true, true),
                _ => return None,
            };
            Some(Self {
                share_prediction,
                bound,
                check_prediction: crate::preset::tuning_var("R328_SPLIT_CHECK").as_deref() == Ok("1"),
            })
        })
    }
}

pub(super) fn b_prediction_quadrant<const N: usize, const P: usize>(
    parent: &[[i32; P]; P], [x, y]: [usize; 2],
) -> [[i32; N]; N] {
    std::array::from_fn(|dy| parent[y + dy][x..x + N].try_into().unwrap())
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn split_b_children<const Y: usize, const C: usize, const PY: usize, const PC: usize>(
        &self, references: [&Reference; 2], [x, y]: [usize; 2], q: Quantization,
        unit: &mut TemporalUnit, penalty: i64, error: i64, policy: SplitPlanePolicy,
        wrap_y: fn(CoeffBuf<Y>) -> Coefficients,
        wrap_c: fn(CoeffBuf<C>) -> Coefficients,
    ) {
        debug_assert_eq!(PY, 2 * Y);
        debug_assert_eq!(PC, 2 * C);
        let motion = unit.b_motion();
        let mut cost = q.lambda * (penalty + self.b_signal_bits([x, y], PY, motion));
        let mut errors = [0; 3];
        let limits = unit.errors.map(|distortion| distortion + distortion * error / 100);
        let mut luma = [const { None }; 4];
        let mut color = [const { [None, None] }; 4];
        let mut parent_luma = None;
        let mut parent_color = [None, None];
        let mut pending = 12;
        let mut any_coded = false;
        macro_rules! solve {
            ($c:expr, $n:ident, $parent_n:ident, $wrap:expr, $parent:expr, $index:expr, $dx:expr, $dy:expr) => {{
                let component = $c;
                if policy.bound && cost + pending * q.lambda >= unit.cost {
                    return;
                }
                let shift = usize::from(component != 0);
                let origin = [x >> shift, y >> shift];
                let offset = [$dx * $n, $dy * $n];
                let position = [origin[0] + offset[0], origin[1] + offset[1]];
                let before = || self.b_plane_prediction::<$n>(component, position, references,
                    motion.vectors, motion.lists);
                let prediction = if policy.share_prediction && $index != 0 {
                    let parent = $parent.get_or_insert_with(|| {
                        self.b_plane_prediction::<$parent_n>(component, origin, references,
                            motion.vectors, motion.lists)
                    });
                    if let Some(parent) = parent {
                        let cropped = b_prediction_quadrant::<$n, $parent_n>(parent, offset);
                        if policy.check_prediction {
                            assert!(before().is_some_and(|direct| direct == cropped));
                        }
                        Some(cropped)
                    } else {
                        before()
                    }
                } else {
                    before()
                };
                let Some(prediction) = prediction else { return; };
                let Some(part) = self.solve_b_plane_prediction(component, position, &prediction, q, $wrap)
                    else { return; };
                cost += part.cost;
                errors[component] += part.distortion;
                pending -= 1;
                if cost >= unit.cost || errors[component] > limits[component] {
                    return;
                }
                any_coded |= part.block.coded();
                part
            }};
        }
        for (i, (dx, dy)) in CHILDREN.into_iter().enumerate() {
            luma[i] = Some(solve!(0, Y, PY, wrap_y, parent_luma, i, dx, dy));
            for c in 0..2 {
                color[i][c] = Some(solve!(c + 1, C, PC, wrap_c, parent_color[c], i, dx, dy));
            }
        }
        if !any_coded {
            return;
        }
        let children = Box::new(std::array::from_fn(|i| {
            let [dx, dy] = [CHILDREN[i].0, CHILDREN[i].1];
            let y = luma[i].take().unwrap();
            let cb = color[i][0].take().unwrap();
            let cr = color[i][1].take().unwrap();
            Self::copy_b_split_plane(&mut unit.samples[0], [dx, dy], &y.reconstructed);
            Self::copy_b_split_plane(&mut unit.samples[1], [dx, dy], &cb.reconstructed);
            Self::copy_b_split_plane(&mut unit.samples[2], [dx, dy], &cr.reconstructed);
            TransformTree::Leaf([Some(y.block), Some(cb.block), Some(cr.block)])
        }));
        unit.transform = Some(Box::new(TransformTree::Split {children, chroma: [None, None]}));
        unit.cost = cost;
        unit.errors = errors;
    }

    pub(super) fn copy_b_split_plane<const N: usize>(
        samples: &mut Vec<u8>, [x, y]: [usize; 2], part: &[[i32; N]; N],
    ) {
        let stride = 2 * N;
        if samples.len() < stride * stride {
            samples.resize(stride * stride, 0);
        }
        let start = y * N * stride + x * N;
        for (row, pixels) in part.iter().enumerate() {
            let at = start + row * stride;
            for (target, &sample) in samples[at..at + N].iter_mut().zip(pixels) {
                *target = sample as u8;
            }
        }
    }
}
