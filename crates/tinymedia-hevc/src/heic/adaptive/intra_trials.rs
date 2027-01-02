use super::*;

#[derive(Clone, Copy)]
pub(super) struct IntraTrialPolicy {
    pub(super) luma_bound: bool,
    pub(super) reuse_chroma: bool,
    pub(super) explicit_penalty: Option<i64>,
}

impl IntraTrialPolicy {
    pub(super) fn setting() -> Option<Self> {
        crate::scoped_once!(Option<IntraTrialPolicy>, || {
            let mode = crate::preset::tuning_var("R365_INTRA_TRIALS").ok()?;
            let luma_bound = matches!(mode.as_str(), "bound" | "both");
            let reuse_chroma = matches!(mode.as_str(), "reuse" | "both");
            let explicit_penalty = crate::preset::tuning_var("R365_CHROMA_EXPLICIT").ok()
                .and_then(|value| value.parse::<i64>().ok())
                .filter(|&value| (0..=100).contains(&value) && reuse_chroma);
            (luma_bound || reuse_chroma).then_some(Self { luma_bound, reuse_chroma, explicit_penalty })
        })
    }

    pub(super) fn for_side(side: usize) -> Option<Self> {
        if side == CTU {
            return Self::setting();
        }
        #[cfg(r387_small_intra)]
        if matches!(side, 8 | 16) {
            return crate::scoped_once!(Option<IntraTrialPolicy>, || {
                let mode = crate::preset::tuning_var("R387_SMALL_INTRA").ok()?;
                match mode.as_str() {
                    "bound" | "both" => Some(Self { luma_bound: true,
                        reuse_chroma: mode == "both", explicit_penalty: None }),
                    _ => None,
                }
            });
        }
        None
    }
}

pub(super) const TRIAL_CHROMA_SIDE: usize = CTU / 2;

pub(super) struct ChromaTrial {
    pub(super) mode: u8,
    pub(super) blocks: [(i64, i64, Block); 2],
    pub(super) pixels: [[[i16; TRIAL_CHROMA_SIDE]; TRIAL_CHROMA_SIDE]; 2],
}

pub(super) struct IntraTrials {
    pub(super) policy: IntraTrialPolicy,
    pub(super) origin: [usize; 2],
    pub(super) side: usize,
    pub(super) chroma_refs: Option<[References; 2]>,
    pub(super) sampled: [Option<i64>; 35],
    pub(super) chroma: Vec<ChromaTrial>,
}

impl IntraTrials {
    pub(super) fn new<T: Copy + Into<i32>>(
        picture: &Picture<'_, T>, origin: [usize; 2], side: usize, mut policy: IntraTrialPolicy,
    ) -> Option<Self> {
        let [x, y] = origin.map(|value| value / 2);
        policy.reuse_chroma &= picture.options.search_chroma || picture.intra_chroma_fit.is_some()
            || policy.explicit_penalty.is_some();
        if !policy.reuse_chroma && (picture.intra_chroma_fit.is_some() || !policy.luma_bound) {
            return None;
        }
        let chroma_refs = policy.reuse_chroma.then(|| {
            [1, 2].map(|c| picture.planes[c].references(x, y, side / 2, picture.depth))
        });
        Some(Self { policy, origin, side, chroma_refs, sampled: [None; 35], chroma: Vec::new() })
    }

    // Every whole-block luma trial has the same reconstructed top and left
    // chroma neighbors. The actual chroma direction fixes both chroma residuals.
    pub(super) fn color<T: Copy + Into<i32>>(
        &mut self, picture: &mut Picture<'_, T>, luma: u8, q: Quantization,
    ) -> (Option<u8>, [(i64, i64, Block); 2]) {
        let [x, y] = self.origin.map(|value| value / 2);
        let side = self.side / 2;
        let Some(refs) = self.chroma_refs.as_ref() else {
            let choice = picture.choose_chroma_mode(x, y, side, luma);
            let mode = chroma_mode(luma, choice);
            return (choice, [1, 2].map(|c| picture.block(c, x, y, side, mode, q, None)));
        };
        let fit = picture.intra_chroma_fit.filter(|policy| self.side >= policy.minimum_side);
        let mut sample = |direction| {
            *self.sampled[usize::from(direction)].get_or_insert_with(|| {
                picture.intra_chroma_sample_cost(x, y, side, direction, refs)
            })
        };
        let explicit = self.policy.explicit_penalty;
        let choice = if picture.options.search_chroma || explicit.is_some() {
            best_intra_chroma(luma, (side * side) as i64 * explicit.unwrap_or(100) / 100, &mut sample)
        } else {
            None
        };
        let alternate = fit.and_then(|fit| {
            IntraChromaFit::alternative(luma, choice, side, q, &mut sample).map(|mode| (fit, mode))
        });
        let initial = self.solve_color(picture, chroma_mode(luma, choice), q, [x, y]);
        let (selected, choice) = if let Some((fit, alternate)) = alternate {
            let trial = self.solve_color(picture, chroma_mode(luma, alternate), q, [x, y]);
            if fit.accepts(&self.chroma[initial].blocks, &self.chroma[trial].blocks, choice, alternate, side, q) {
                (trial, alternate)
            } else {
                (initial, choice)
            }
        } else {
            (initial, choice)
        };
        let cached = &self.chroma[selected];
        for (plane, samples) in picture.planes[1..].iter_mut().zip(&cached.pixels) {
            for (row, pixels) in samples[..side].iter().enumerate() {
                let start = (y + row) * plane.stride + x;
                plane.reconstructed[start..start + side].copy_from_slice(&pixels[..side]);
            }
        }
        (choice, cached.blocks.clone())
    }

    pub(super) fn solve_color<T: Copy + Into<i32>>(
        &mut self, picture: &mut Picture<'_, T>, mode: u8, q: Quantization, [x, y]: [usize; 2],
    ) -> usize {
        if let Some(index) = self.chroma.iter().position(|trial| trial.mode == mode) {
            return index;
        }
        let refs = self.chroma_refs.as_ref().unwrap();
        let side = self.side / 2;
        let blocks = [1, 2].map(|c| picture.block(c, x, y, side, mode, q, Some(&refs[c - 1])));
        let pixels = [1, 2].map(|c| {
            let plane = &picture.planes[c];
            let mut rows = [[0; TRIAL_CHROMA_SIDE]; TRIAL_CHROMA_SIDE];
            for (row, pixels) in rows[..side].iter_mut().enumerate() {
                let start = (y + row) * plane.stride + x;
                pixels[..side].copy_from_slice(&plane.reconstructed[start..start + side]);
            }
            rows
        });
        let index = self.chroma.len();
        self.chroma.push(ChromaTrial { mode, blocks, pixels });
        index
    }

    pub(super) fn evaluate<T: Copy + Into<i32>>(
        &mut self, picture: &mut Picture<'_, T>, mode: u8, q: Quantization,
        refs: &References, limit: i64,
    ) -> Option<(Option<u8>, TransformCandidate)> {
        let [x, y] = self.origin;
        let (mut cost, error, luma) = picture.block(0, x, y, self.side, mode, q, Some(refs));
        if self.policy.luma_bound && cost >= limit {
            // Distortion and the chroma coefficients add nonnegative cost.
            return None;
        }
        let (explicit, chroma) = self.color(picture, mode, q);
        let mut errors = [error, 0, 0];
        let mut blocks = [Some(luma), None, None];
        for (index, (rate_distortion, distortion, block)) in chroma.into_iter().enumerate() {
            cost += rate_distortion;
            errors[index + 1] = distortion;
            blocks[index + 1] = Some(block);
        }
        Some((explicit, TransformCandidate { cost, errors, tree: TransformTree::Leaf(blocks) }))
    }
}
