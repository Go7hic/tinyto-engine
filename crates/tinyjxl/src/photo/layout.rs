//! Estimate whether the context trainer's four patches represent a single 512 group.
use super::super::gradient_residual;
use super::{entropy, Image, Transform, Uint, ALPHABET, GROUP};

pub(super) const SMALL_PATCH: (usize, usize) = (40, 20);
pub(super) const SINGLE_PATCH: (usize, usize) = (64, 32);

pub(super) fn patch_starts(span: usize, patch: usize) -> [usize; 2] {
    let slack = span - patch;
    [slack / 4, slack * 3 / 4]
}

fn covered(position: usize, span: usize, group: usize, patch: usize) -> bool {
    let local = position % group;
    let span = group.min(span - (position - local));
    let patch = patch.min(span);
    patch_starts(span, patch)
        .into_iter()
        .any(|start| (start..start + patch).contains(&local))
}

#[derive(Default)]
struct Activity {
    samples: usize,
    nonzero: [usize; 4],
}

impl Activity {
    fn add(&mut self, residuals: &[usize]) {
        self.samples += 1;
        for (count, &residual) in self.nonzero.iter_mut().zip(residuals) {
            *count += usize::from(residual != 0);
        }
    }

    fn error(&self, whole: &Self) -> f64 {
        self.nonzero
            .iter()
            .zip(whole.nonzero)
            .map(|(&a, b)| (a as f64 / self.samples as f64 - b as f64 / whole.samples as f64).abs())
            .sum()
    }
}

struct Estimate {
    whole: Activity,
    fine: Activity,
    coarse: Activity,
    luma: [u32; ALPHABET],
    chroma: [[[u32; ALPHABET]; 5]; 2],
    extra: usize,
}

impl Estimate {
    fn new() -> Self {
        Self {
            whole: Activity::default(),
            fine: Activity::default(),
            coarse: Activity::default(),
            luma: [0; ALPHABET],
            chroma: [[[0; ALPHABET]; 5]; 2],
            extra: 0,
        }
    }

    fn add(&mut self, residuals: [usize; 4], fine: bool, coarse: bool) {
        self.whole.add(&residuals);
        if fine {
            self.fine.add(&residuals);
        }
        if coarse {
            self.coarse.add(&residuals);
        }
        // The context trees can code chroma conditioned on luma prediction error.
        let magnitude = residuals[0].div_ceil(2);
        let bucket = (usize::BITS - magnitude.leading_zeros()).min(4) as usize;
        for (histogram, residual) in std::iter::once(&mut self.luma)
            .chain(self.chroma.iter_mut().map(|chroma| &mut chroma[bucket]))
            .zip(residuals)
        {
            let (symbol, _, width) = Uint(4, 1, 0).token(residual);
            histogram[symbol] += 1;
            self.extra += usize::from(width);
        }
    }

    fn small_group_bits(&self) -> Option<f64> {
        // Require at least 32 sampled pixels per layout, each scored twice.
        if self.fine.samples < 64
            || self.coarse.samples < 64
            || self.coarse.error(&self.whole) - self.fine.error(&self.whole) <= 0.125
        {
            return None;
        }
        Some(
            self.extra as f64
                + entropy(&self.luma)
                + self
                    .chroma
                    .iter()
                    .flatten()
                    .map(|h| entropy(h))
                    .sum::<f64>(),
        )
    }
}

pub(super) fn small_group_transform(image: &Image<'_>) -> Option<Transform> {
    // Only compare one 512 group with four 256 groups. Larger layouts have
    // their own boundary and entropy tests and a different training budget.
    let span = GROUP + 1..=2 * GROUP;
    if !span.contains(&image.width) || !span.contains(&image.height) {
        return None;
    }
    let mut estimates = [Estimate::new(), Estimate::new()];
    let pixel = |x: usize, y: usize| {
        let at = (y * image.width + x) * image.channels;
        &image.samples[at..at + image.channels]
    };
    // Change column phase on successive rows and pair each position with its
    // reflection. Scoring both horizontal predictors keeps the color decision
    // invariant under mirroring a 512-wide raster.
    let step = 4;
    for (row, y) in (1..image.height - 1).step_by(step).enumerate() {
        let fine_y = covered(y, image.height, GROUP, SMALL_PATCH.1);
        let coarse_y = covered(y, image.height, 2 * GROUP, SINGLE_PATCH.1);
        let phase = (row * 3) % step;
        for left_x in (1 + phase..image.width / 2).step_by(step) {
            for x in [left_x, image.width - 1 - left_x] {
                let fine = fine_y && covered(x, image.width, GROUP, SMALL_PATCH.0);
                let coarse = coarse_y && covered(x, image.width, 2 * GROUP, SINGLE_PATCH.0);
                let pixels = [
                    pixel(x, y),
                    pixel(x, y - 1),
                    pixel(x - 1, y),
                    pixel(x - 1, y - 1),
                    pixel(x + 1, y),
                    pixel(x + 1, y - 1),
                ];
                for (estimate, transform) in estimates
                    .iter_mut()
                    .zip([Transform::YCoCg, Transform::Green])
                {
                    let [value, top, left, top_left, right, top_right] =
                        pixels.map(|pixel| transform.samples(pixel));
                    for (side, diagonal) in [(left, top_left), (right, top_right)] {
                        let residuals = std::array::from_fn(|c| {
                            usize::from(gradient_residual(value[c], side[c], top[c], diagonal[c]))
                        });
                        estimate.add(residuals, fine, coarse);
                    }
                }
            }
        }
    }
    match estimates.map(|estimate| estimate.small_group_bits()) {
        [Some(ycocg), Some(green)] if ycocg <= green => Some(Transform::YCoCg),
        [_, Some(_)] => Some(Transform::Green),
        [Some(_), None] => Some(Transform::YCoCg),
        [None, None] => None,
    }
}

pub(super) fn rgb_candidate(image: &Image<'_>, transform: Transform) -> bool {
    let span = GROUP + 1..=4 * GROUP;
    if !span.contains(&image.width)
        || !span.contains(&image.height)
        || image.width * image.height > 1_000_000
    {
        return false;
    }

    // Local contrast separates flat regions from edges in the residual model.
    let mut histograms = [[[[0u32; ALPHABET]; 6]; 3]; 2];
    let mut extra_bits = [0; 2];
    let mut samples = 0;
    let pixel = |x: usize, y: usize| {
        let at = (y * image.width + x) * image.channels;
        &image.samples[at..at + image.channels]
    };
    for (row, y) in (1..image.height).step_by(8).enumerate() {
        for left_x in (1 + row * 3 % 8..image.width / 2).step_by(8) {
            for x in [left_x, image.width - 1 - left_x] {
                for side in [x - 1, x + 1] {
                    let pixels = [
                        pixel(x, y),
                        pixel(x, y - 1),
                        pixel(side, y),
                        pixel(side, y - 1),
                    ];
                    for (index, transform) in [Transform::Rgb, transform].into_iter().enumerate() {
                        let [value, top, left, diagonal] =
                            pixels.map(|pixel| transform.samples(pixel));
                        for channel in 0..3 {
                            let (l, t, d) = (left[channel], top[channel], diagonal[channel]);
                            let span = l.max(t).max(d).abs_diff(l.min(t).min(d));
                            let activity = (u16::BITS - span.leading_zeros()).min(5) as usize;
                            let residual = gradient_residual(value[channel], l, t, d);
                            let (symbol, _, width) = Uint(4, 1, 0).token(usize::from(residual));
                            histograms[index][channel][activity][symbol] += 1;
                            extra_bits[index] += usize::from(width);
                        }
                    }
                    samples += 1;
                }
            }
        }
    }
    let [rgb, transformed] = std::array::from_fn(|i| {
        extra_bits[i] as f64
            + histograms[i]
                .iter()
                .flatten()
                .map(|counts| entropy(counts))
                .sum::<f64>()
    });
    // Ignore gains too small to pay for a second training pass.
    transformed - rgb > (0.06 * samples as f64).max(0.02 * transformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finer_groups_require_a_more_representative_training_grid() {
        for banded in [false, true] {
            for (width, height) in [(512, 512), (499, 505)] {
                let mut pixels = vec![0; width * height * 3];
                for (index, rgb) in pixels.chunks_exact_mut(3).enumerate() {
                    let (x, y) = (index % width, index / width);
                    if !banded || (112..160).contains(&y) || (352..400).contains(&y) {
                        rgb.fill(((x ^ y) & 1) as u8 * 255);
                    }
                }
                let image = Image {
                    width,
                    height,
                    channels: 3,
                    samples: &pixels,
                };
                assert_eq!(small_group_transform(&image).is_some(), banded);
            }
        }
    }

    #[test]
    fn group_and_color_decision_survive_horizontal_reflection() {
        let (width, height) = (512, 512);
        let mut pixels = vec![0; width * height * 3];
        let mut reflected = pixels.clone();
        for (index, rgb) in pixels.chunks_exact_mut(3).enumerate() {
            let (x, y) = (index % width, index / width);
            if (112..160).contains(&y) || (352..400).contains(&y) {
                let value = ((x ^ y) & 1) as u8 * 240;
                rgb.copy_from_slice(&[value + (x % 13) as u8, value, value / 2]);
            }
            let mirror = (y * width + width - 1 - x) * 3;
            reflected[mirror..mirror + 3].copy_from_slice(rgb);
        }
        let select = |samples| {
            small_group_transform(&Image {
                width,
                height,
                channels: 3,
                samples,
            })
            .map(|transform| std::mem::discriminant(&transform))
        };
        let original = select(&pixels);
        assert!(original.is_some());
        assert_eq!(original, select(&reflected));
    }
}
