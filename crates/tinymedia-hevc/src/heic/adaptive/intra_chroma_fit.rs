use super::*;

#[derive(Clone, Copy)]
pub(super) struct IntraChromaFit {
    pub(super) minimum_side: usize,
    pub(super) maximum_loss: i64,
}

impl IntraChromaFit {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, IntraChromaFit)>, || {
            let value = crate::preset::tuning_var("R158_INTRA_CHROMA").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 15;
            let minimum_side = fields.next()?.parse::<usize>().ok()?;
            if !matches!(minimum_side, 8 | 16 | 32) {
                return None;
            }
            let maximum_loss = fields.next()?.parse::<i64>().ok()?.clamp(0, 32);
            Some((
                roles,
                Self {
                    minimum_side,
                    maximum_loss,
                },
            ))
        }))?;
        (roles & role != 0).then_some(policy)
    }

    pub(super) fn alternative(
        luma: u8, initial: Option<u8>, side: usize, q: Quantization,
        mut samples: impl FnMut(u8) -> i64,
    ) -> Option<Option<u8>> {
        let mut score = |choice: Option<u8>| {
            i64::from(choice.is_some()) * q.lambda + samples(chroma_mode(luma, choice))
        };
        [None, Some(0), Some(1), Some(2), Some(3)].into_iter()
            .filter(|&choice| choice != initial)
            .map(|choice| (score(choice), choice))
            .min()
            .filter(|(cost, _)| *cost + (side * side) as i64 / 64 < score(initial))
            .map(|(_, choice)| choice)
    }

    pub(super) fn accepts(
        self, base: &[(i64, i64, Block); 2], trial: &[(i64, i64, Block); 2],
        base_mode: Option<u8>, trial_mode: Option<u8>, side: usize, q: Quantization,
    ) -> bool {
        let ceiling = (side * side) as i64 * self.maximum_loss / 256;
        let cost = |blocks: &[(i64, i64, Block); 2], choice: Option<u8>| {
            blocks[0].0 + blocks[1].0 + i64::from(choice.is_some()) * 2 * q.lambda
        };
        trial.iter().zip(base).all(|(new, old)| new.1 <= old.1 + ceiling)
            && cost(trial, trial_mode) < cost(base, base_mode)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn intra_with_chroma_fit(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        mode: u8,
        initial: Option<u8>,
        q: Quantization,
        refs: &References,
    ) -> (Option<u8>, TransformCandidate) {
        let fallback = |picture: &mut Self| {
            (
                initial,
                picture.transform(
                    x,
                    y,
                    side,
                    [mode, chroma_mode(mode, initial)],
                    q,
                    [true; 3],
                    Some(refs),
                ),
            )
        };
        let Some(policy) = self.intra_chroma_fit.filter(|p| side >= p.minimum_side) else {
            return fallback(self);
        };
        let [cx, cy, size] = [x / 2, y / 2, side / 2];
        let chroma_refs = [1, 2].map(|c| self.planes[c].references(cx, cy, size, self.depth));
        let Some(alternative) = IntraChromaFit::alternative(mode, initial, size, q, |direction| {
            self.intra_chroma_sample_cost(cx, cy, size, direction, &chroma_refs)
        }) else {
            return fallback(self);
        };

        let mut candidate =
            self.transform(x, y, side, [mode; 2], q, [true, false, false], Some(refs));
        let color = |picture: &mut Self, choice| {
            [1, 2].map(|component| {
                picture.block(
                    component,
                    cx,
                    cy,
                    size,
                    chroma_mode(mode, choice),
                    q,
                    Some(&chroma_refs[component - 1]),
                )
            })
        };
        let baseline = color(self, initial);
        let backup = [1, 2].map(|component| {
            let plane = &self.planes[component];
            (cy..cy + size)
                .flat_map(|row| {
                    let at = row * plane.stride + cx;
                    plane.reconstructed[at..at + size].iter().copied()
                })
                .collect::<Vec<_>>()
        });
        let trial = color(self, alternative);
        let improved = policy.accepts(&baseline, &trial, initial, alternative, size, q);
        let (choice, colors) = if improved {
            (alternative, trial)
        } else {
            for (plane, pixels) in self.planes[1..].iter_mut().zip(backup) {
                for (row, values) in pixels.chunks_exact(size).enumerate() {
                    let at = (cy + row) * plane.stride + cx;
                    plane.reconstructed[at..at + size].copy_from_slice(values);
                }
            }
            (initial, baseline)
        };
        let TransformTree::Leaf(blocks) = &mut candidate.tree else {
            unreachable!("unsplit intra transform");
        };
        for (i, (cost, error, block)) in colors.into_iter().enumerate() {
            candidate.cost += cost;
            candidate.errors[i + 1] = error;
            blocks[i + 1] = Some(block);
        }
        (choice, candidate)
    }
}
