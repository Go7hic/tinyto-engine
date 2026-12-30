//! Native closed-loop encoding of 8-bit VP8 stills.

mod color;
mod entropy;
pub(super) mod repack;
mod search;

use super::{pixels::Plane, Context, Quant, AC_QUANT, COEFF_DEFAULT, COEFF_UPDATE};
use crate::{alpha, riff, EncodeError, MAX_PIXELS};
use color::Source;
use entropy::{coefficients, Probabilities, Rate, Writer, COEFF_SIZE};
use search::{chroma_mode_path, large_mode_path, mode_path, small_mode_probs, Block, Search};

/// Controls the rate and reconstructed detail of the experimental VP8 encoder.
#[derive(Clone, Copy, Debug)]
pub struct LossyOptions {
    /// Base VP8 quantizer. Lower values retain more detail.
    pub quantizer: u8,
    /// Range of the adaptive per-macroblock quantizer.
    pub adaptation: u8,
    /// Chroma AC quantizer offset relative to luma.
    pub chroma_delta: i8,
    /// Change luma DC precision independently of texture coefficients.
    pub luma_dc_delta: i8,
    /// Chroma refinement passes before 4:2:0 subsampling.
    pub sharp_chroma: u8,
    /// Preserve linear-light luminance after chroma reconstruction.
    pub lightness: u8,
    /// Normal deblocking strength.
    pub filter_level: u8,
    /// Rate penalty as a percentage of the default.
    pub rate_bias: u16,
    /// Fraction of one AC quantizer step rounded to zero, in percent.
    pub deadzone: u8,
    /// Relative distortion weight for the two chroma planes.
    pub chroma_weight: u16,
    /// Select a filter strength distribution over segments.
    pub filter_shape: u8,
    /// Constrain filtering away from edges.
    pub filter_sharpness: u8,
    /// Choose which local activity receives the highest refinement.
    pub refinement: u8,
    /// Weight edges in luma mode and residual selection.
    pub texture_bias: i8,
    /// Rate weight used to choose the intra prediction mode.
    pub mode_bias: u16,
    /// Use the simpler luma-only loop filter.
    pub simple_filter: bool,
}

impl Default for LossyOptions {
    fn default() -> Self {
        Self {
            quantizer: 16,
            adaptation: 12,
            chroma_delta: -4,
            luma_dc_delta: -3,
            sharp_chroma: 4,
            lightness: 0,
            filter_level: 6,
            rate_bias: 100,
            deadzone: 55,
            chroma_weight: 210,
            filter_shape: 0,
            filter_sharpness: 1,
            refinement: 0,
            texture_bias: 0,
            mode_bias: 100,
            simple_filter: false,
        }
    }
}

/// Encode tightly packed 8-bit RGBA as a VP8 WebP still with an exact alpha plane.
pub fn encode_lossy(
    samples: &[u8],
    width: u32,
    height: u32,
    options: LossyOptions,
) -> Result<Vec<u8>, EncodeError> {
    if !(1..=16383).contains(&width) || !(1..=16383).contains(&height) {
        return Err(EncodeError::Dimensions);
    }
    let dims = (width as usize, height as usize);
    if samples.len() != 4 * dims.0 * dims.1 {
        return Err(EncodeError::SampleCount);
    }
    if dims.0 * dims.1 > MAX_PIXELS {
        return Err(EncodeError::ResourceLimit);
    }
    if options.quantizer > 127
        || options.adaptation > 40
        || !(-15..=15).contains(&options.chroma_delta)
        || !(-15..=15).contains(&options.luma_dc_delta)
        || options.sharp_chroma > 12
        || !(50..=450).contains(&options.chroma_weight)
        || options.filter_shape > 5
        || options.filter_sharpness > 7
        || options.refinement > 8
        || !(40..=230).contains(&options.mode_bias)
        || options.lightness > 100
        || options.filter_level > 63
        || options.rate_bias > 600
        || !(50..=150).contains(&options.deadzone)
    {
        return Err(EncodeError::LossyOptions);
    }
    let src = Source::new(
        samples,
        dims.0,
        dims.1,
        options.sharp_chroma,
        options.lightness,
    );
    let codec = Encoder::new(&src, options);
    let initial = codec.search(&COEFF_DEFAULT, None)?;
    let probability = codec.rate.train(&codec.counts(&initial), &COEFF_DEFAULT);
    let skip_prob = skip_probability_of(&initial);
    drop(initial);
    let blocks = codec.search(&probability, skip_prob)?;
    let probability = codec.rate.train(&codec.counts(&blocks), &COEFF_DEFAULT);
    let alpha = src
        .alpha
        .iter()
        .any(|&a| a != 255)
        .then(|| alpha::encode_vp8_alpha(&src.alpha, dims.0, dims.1));
    let bitstream = codec.encode(&blocks, &probability)?;
    Ok(container(width, height, alpha.as_deref(), &bitstream))
}

fn skip_probability_of(blocks: &[Block]) -> Option<u8> {
    let skip = blocks.iter().filter(|b| b.skip()).count();
    if skip == 0 {
        None
    } else {
        Some(((blocks.len() - skip) * 256 / blocks.len()).clamp(1, 255) as u8)
    }
}

fn container(width: u32, height: u32, alpha: Option<&[u8]>, bitstream: &[u8]) -> Vec<u8> {
    let mut file = Vec::new();
    file.extend_from_slice(b"RIFF\x00\x00\x00\x00WEBP");
    if let Some(alpha) = alpha {
        riff::write_header(&mut file, b"VP8X", 10);
        file.extend_from_slice(&[riff::ALPHA_FLAG, 0, 0, 0]);
        file.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
        file.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
        write_chunk(&mut file, b"ALPH", &alpha);
    }
    write_chunk(&mut file, b"VP8 ", &bitstream);
    riff::set_riff_size(&mut file);
    file
}

fn write_chunk(output: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    riff::write_header(output, tag, payload.len());
    output.extend_from_slice(payload);
    if payload.len() % 2 != 0 {
        output.push(0);
    }
}

struct Encoder<'a> {
    source: &'a Source,
    options: LossyOptions,
    rate: Rate,
    weights: Vec<f32>,
    u_weights: Vec<f32>,
    v_weights: Vec<f32>,
    cols: usize,
    rows: usize,
    segmented: bool,
    segment: Vec<usize>,
    levels: [u8; 4],
    filter_levels: [u8; 4],
    segmentation: [u8; 3],
}

impl<'a> Encoder<'a> {
    fn new(source: &'a Source, options: LossyOptions) -> Self {
        let cols = source.width.div_ceil(16);
        let rows = source.height.div_ceil(16);
        let weights = ssim_pixel_weights(source, options.texture_bias);
        let u_weights = ssim_chroma_weights(&source.u, &source.uv_weight, source.width.div_ceil(2), source.height.div_ceil(2), 1.18);
        let v_weights = ssim_chroma_weights(&source.v, &source.uv_weight, source.width.div_ceil(2), source.height.div_ceil(2), 0.96);
        let (segment, levels) = if options.adaptation != 0 && cols * rows >= 4 {
            sns_segments(source, cols, rows, options.quantizer, options.adaptation)
        } else {
            (vec![0; cols * rows], [options.quantizer; 4])
        };
        let segmented = options.adaptation != 0 && levels.iter().any(|&q| q != levels[0]);
        let filter_levels = std::array::from_fn(|i| {
            if options.filter_level == 0 {
                0
            } else {
                let scale = f32::from(options.filter_level) / 6.0;
                let ac = AC_QUANT[usize::from(levels[i])] as f32;
                ((ac * 0.30 * scale).round() as i32).clamp(1, 63) as u8
            }
        });
        let mut counts = [0; 4];
        for &class in &segment {
            counts[class] += 1;
        }
        let proportion = |zero: u32, one: u32| {
            let total = zero + one;
            if total == 0 {
                255
            } else {
                ((256 * zero + total / 2) / total).clamp(1, 255) as u8
            }
        };
        let segmentation = [
            proportion(counts[0] + counts[1], counts[2] + counts[3]),
            proportion(counts[0], counts[1]),
            proportion(counts[2], counts[3]),
        ];
        Self {
            source,
            options,
            rate: Rate::new(),
            weights,
            u_weights,
            v_weights,
            cols,
            rows,
            segmented,
            segment,
            levels,
            filter_levels,
            segmentation,
        }
    }

    fn quant(&self, segment: usize) -> Quant {
        Quant::new(
            i32::from(self.levels[segment]),
            [
                i32::from(self.options.luma_dc_delta),
                i32::from(self.options.luma_dc_delta),
                -4,
                -6,
                i32::from(self.options.chroma_delta),
            ],
        )
    }

    fn search(
        &self,
        probabilities: &Probabilities,
        skip_probability: Option<u8>,
    ) -> Result<Vec<Block>, EncodeError> {
        let alloc =
            |side| Plane::new(self.cols * side, self.rows * side).ok_or(EncodeError::ResourceLimit);
        let mut y = alloc(16)?;
        let mut u = alloc(8)?;
        let mut v = alloc(8)?;
        let mut above: Vec<_> = (0..self.cols).map(|_| Context::default()).collect();
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(self.cols * self.rows)
            .map_err(|_| EncodeError::ResourceLimit)?;
        for row in 0..self.rows {
            let mut left = Context::default();
            for (col, above) in above.iter_mut().enumerate() {
                let segment = if self.segmented {
                    self.segment[row * self.cols + col]
                } else {
                    0
                };
                let quant = self.quant(segment);
                let lambda = (quant.y[1] * quant.y[1]) as f32 / 52.0
                    * f32::from(self.options.rate_bias)
                    * 0.01;
                let search = Search {
                    probabilities,
                    rate: &self.rate,
                    lambda,
                    deadzone: f32::from(self.options.deadzone) * 0.01,
                    mode_bias: f32::from(self.options.mode_bias) * 0.01,
                    chroma_weight: f32::from(self.options.chroma_weight) * 0.01,
                    skip_probability,
                };
                let block = search.choose(
                    self.source,
                    &self.weights,
                    &self.u_weights,
                    &self.v_weights,
                    [&mut y, &mut u, &mut v],
                    col * 16,
                    row * 16,
                    segment,
                    quant,
                    above,
                    &left,
                );
                modes(&block, above, &mut left, |_, _| {});
                residuals(&block, above, &mut left, |_, _| {}, |_, _| {});
                blocks.push(block);
            }
        }
        Ok(blocks)
    }

    fn counts(&self, blocks: &[Block]) -> [[u32; 2]; COEFF_SIZE] {
        let mut counts = [[0; 2]; COEFF_SIZE];
        let mut above: Vec<_> = (0..self.cols).map(|_| Context::default()).collect();
        for row in blocks.chunks_exact(self.cols) {
            let mut left = Context::default();
            for (block, above) in row.iter().zip(&mut above) {
                residuals(
                    block,
                    above,
                    &mut left,
                    |i, value| counts[i][usize::from(value)] += 1,
                    |_, _| {},
                );
            }
        }
        counts
    }

    fn encode(
        &self,
        blocks: &[Block],
        probabilities: &Probabilities,
    ) -> Result<Vec<u8>, EncodeError> {
        let skip_probability = skip_probability_of(blocks);
        let mut flags = Writer::new();
        flags.value(0, 2); // BT.601 space with legal-range clipping.
        let segmented = self.segmented;
        flags.bit(128, segmented);
        if segmented {
            flags.value(0b111, 3); // Segment map and absolute segment values.
            for q in self.levels {
                flags.delta(i32::from(q), 7);
            }
            for f in self.filter_levels {
                flags.delta(i32::from(f), 6);
            }
            for p in self.segmentation {
                flags.bit(128, true);
                flags.value(u32::from(p), 8);
            }
        }
        let header_filter = if segmented {
            self.filter_levels.into_iter().max().unwrap_or(0)
        } else {
            self.filter_levels[0]
        };
        flags.bit(128, self.options.simple_filter);
        flags.value(u32::from(header_filter), 6);
        flags.value(u32::from(self.options.filter_sharpness), 3);
        flags.value(0, 3); // No filter deltas. One token partition.
        flags.value(u32::from(self.levels[0]), 7);
        flags.delta(i32::from(self.options.luma_dc_delta), 4);
        flags.delta(i32::from(self.options.luma_dc_delta), 4);
        flags.delta(-4, 4);
        flags.delta(-6, 4);
        flags.delta(i32::from(self.options.chroma_delta), 4);
        flags.bit(128, false); // Progressive entropy refresh is irrelevant for a still.
        for (i, &p) in probabilities.iter().enumerate() {
            flags.bit(COEFF_UPDATE[i], p != COEFF_DEFAULT[i]);
            if p != COEFF_DEFAULT[i] {
                flags.value(u32::from(p), 8);
            }
        }
        if let Some(p) = skip_probability {
            flags.bit(128, true);
            flags.value(u32::from(p), 8);
        } else {
            flags.bit(128, false);
        }
        let stream = std::cell::RefCell::new(Writer::new());
        let mut above: Vec<_> = (0..self.cols).map(|_| Context::default()).collect();
        for row in blocks.chunks_exact(self.cols) {
            let mut left = Context::default();
            for (block, above) in row.iter().zip(&mut above) {
                if segmented {
                    let right = block.segment >= 2;
                    flags.bit(self.segmentation[0], right);
                    flags.bit(
                        self.segmentation[1 + usize::from(right)],
                        block.segment % 2 == 1,
                    );
                }
                if let Some(p) = skip_probability {
                    flags.bit(p, block.skip());
                }
                modes(block, above, &mut left, |p, value| flags.bit(p, value));
                residuals(
                    block,
                    above,
                    &mut left,
                    |index, value| stream.borrow_mut().bit(probabilities[index], value),
                    |p, value| stream.borrow_mut().bit(p, value),
                );
            }
        }
        let flags = flags.finish();
        if flags.len() >= (1 << 19) {
            return Err(EncodeError::ResourceLimit);
        }
        let tokens = stream.into_inner().finish();
        let mut payload = Vec::with_capacity(10 + flags.len() + tokens.len());
        let tag = ((flags.len() as u32) << 5) | 0x10 | (u32::from(self.options.simple_filter) << 1);
        payload.extend_from_slice(&tag.to_le_bytes()[..3]);
        payload.extend_from_slice(&[0x9d, 0x01, 0x2a]);
        payload.extend_from_slice(&(self.source.width as u16).to_le_bytes());
        payload.extend_from_slice(&(self.source.height as u16).to_le_bytes());
        payload.extend(flags);
        payload.extend(tokens);
        Ok(payload)
    }
}

fn modes(block: &Block, above: &mut Context, left: &mut Context, mut emit: impl FnMut(u8, bool)) {
    emit(145, block.y_mode.is_some());
    if let Some(mode) = block.y_mode {
        for &(p, bit) in large_mode_path(mode) {
            emit(p, bit);
        }
        above.modes.fill(mode);
        left.modes.fill(mode);
    } else {
        for (i, &mode) in block.y_small.iter().enumerate() {
            let (r, c) = (i / 4, i % 4);
            let probabilities = small_mode_probs(above.modes[c], left.modes[r]);
            for &(p, bit) in mode_path(mode) {
                emit(probabilities[p], bit);
            }
            above.modes[c] = mode;
            left.modes[r] = mode;
        }
    }
    for &(p, bit) in chroma_mode_path(block.uv_mode) {
        emit(p, bit);
    }
}

fn residuals(
    block: &Block,
    above: &mut Context,
    left: &mut Context,
    mut branch: impl FnMut(usize, bool),
    mut literal: impl FnMut(u8, bool),
) {
    let separate_dc = block.y_mode.is_some();
    if block.skip() {
        above.nz.fill(false);
        left.nz.fill(false);
        if separate_dc {
            above.y_dc = false;
            left.y_dc = false;
        }
        return;
    }
    if separate_dc {
        let ctx = usize::from(above.y_dc) + usize::from(left.y_dc);
        let v = coefficients(&block.y_dc, 1, 0, ctx, &mut branch, &mut literal);
        above.y_dc = v;
        left.y_dc = v;
    }
    let luma = if separate_dc { 0 } else { 3 };
    let mut offset = 0;
    for (begin, side, kind, first) in [
        (0, 4, luma, usize::from(separate_dc)),
        (4, 2, 2, 0),
        (6, 2, 2, 0),
    ] {
        for row in 0..side {
            for col in 0..side {
                let ctx = usize::from(above.nz[begin + col]) + usize::from(left.nz[begin + row]);
                let v = coefficients(
                    &block.levels[offset],
                    kind,
                    first,
                    ctx,
                    &mut branch,
                    &mut literal,
                );
                above.nz[begin + col] = v;
                left.nz[begin + row] = v;
                offset += 1;
            }
        }
    }
}

fn plane_block4_variance(
    data: &[u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut sum2 = 0.0f32;
    for dy in 0..4 {
        let y = (y0 + dy).min(height - 1);
        let row = y * width;
        for dx in 0..4 {
            let x = (x0 + dx).min(width - 1);
            let v = f32::from(data[row + x]);
            sum += v;
            sum2 += v * v;
        }
    }
    (sum2 - sum * sum * (1.0 / 16.0)).max(0.0) * (1.0 / 16.0)
}

fn block4_variance(source: &Source, x0: usize, y0: usize) -> f32 {
    plane_block4_variance(&source.y, source.width, source.height, x0, y0)
}

/// Per-pixel SSIM-sensitivity weight for chroma planes, protecting flat chroma
/// gradients (which dominate RGB B/R SSIM) and weighting U vs V by BT.601 RGB gain.
fn ssim_chroma_weights(
    plane: &[u8],
    alpha_weight: &[f32],
    cw: usize,
    ch: usize,
    channel_gain: f32,
) -> Vec<f32> {
    let bw = cw.div_ceil(4);
    let bh = ch.div_ceil(4);
    let mut block_w = vec![1.0f32; bw * bh];
    let mut mean_w = 0.0f32;
    for by in 0..bh {
        for bx in 0..bw {
            let var = plane_block4_variance(plane, cw, ch, bx * 4, by * 4);
            let w = (var + 14.0).powf(-0.22);
            block_w[by * bw + bx] = w;
            mean_w += w;
        }
    }
    let inv_mean = if mean_w > 0.0 {
        (bw * bh) as f32 / mean_w
    } else {
        1.0
    };
    for w in &mut block_w {
        *w = (*w * inv_mean).clamp(0.55, 2.10) * channel_gain;
    }
    alpha_weight
        .iter()
        .enumerate()
        .map(|(i, &aw)| {
            let (x, y) = (i % cw, i / cw);
            aw * block_w[(y / 4) * bw + (x / 4)]
        })
        .collect()
}

/// Per-pixel SSIM-sensitivity weight for luma: gently weights low-variance 4x4
/// blocks across the frame (sweet spot between PSNR and SSIM).
fn ssim_pixel_weights(source: &Source, texture_bias: i8) -> Vec<f32> {
    let bw = source.width.div_ceil(4);
    let bh = source.height.div_ceil(4);
    let mut block_w = vec![1.0f32; bw * bh];
    let mut mean_w = 0.0f32;
    for by in 0..bh {
        for bx in 0..bw {
            let var = block4_variance(source, bx * 4, by * 4);
            let w = (var + 58.5).powf(-0.17);
            block_w[by * bw + bx] = w;
            mean_w += w;
        }
    }
    let inv_mean = if mean_w > 0.0 {
        (bw * bh) as f32 / mean_w
    } else {
        1.0
    };
    for w in &mut block_w {
        *w = (*w * inv_mean).clamp(0.55, 1.85);
    }
    source
        .alpha
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let (x, y) = (i % source.width, i / source.width);
            let base = block_w[(y / 4) * bw + (x / 4)];
            let alpha_w = 0.025 + 0.975 * (f32::from(a) / 255.0).powi(2);
            if texture_bias == 0 {
                alpha_w * base
            } else {
                let light = i32::from(source.y[i]);
                let change = (light - i32::from(source.y[i - usize::from(x > 0)])).abs()
                    + (light - i32::from(source.y[i - usize::from(y > 0) * source.width])).abs();
                let activity = (change as f32 / 38.0).min(2.2) - 0.2;
                alpha_w
                    * base
                    * (1.0 + 0.009 * f32::from(texture_bias) * activity).clamp(0.24, 3.0)
            }
        })
        .collect()
}

fn nearest_quant_index(target_ac: f32) -> u8 {
    let mut best_i = 0usize;
    let mut best_err = f32::INFINITY;
    for (i, &q) in AC_QUANT.iter().enumerate() {
        let err = (q as f32 - target_ac).abs();
        if err < best_err {
            best_err = err;
            best_i = i;
        }
    }
    best_i as u8
}

/// Spatial Noise Shaping (SNS): clusters macroblocks by log local 4x4 variance
/// into 4 segments via 1D K-means, assigning LOWER quantizers to flat/smooth
/// blocks (high SSIM sensitivity) and HIGHER quantizers to textured blocks.
fn sns_segments(
    source: &Source,
    cols: usize,
    rows: usize,
    base_q: u8,
    adaptation: u8,
) -> (Vec<usize>, [u8; 4]) {
    let n = cols * rows;
    let mut complexity = Vec::with_capacity(n);
    for row in 0..rows {
        for col in 0..cols {
            let mut log_sum = 0.0f32;
            for by in 0..4 {
                for bx in 0..4 {
                    let var = block4_variance(source, col * 16 + bx * 4, row * 16 + by * 4);
                    log_sum += (var + 36.0).ln();
                }
            }
            complexity.push(log_sum * (1.0 / 16.0));
        }
    }

    let mut sorted = complexity.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let mut centers = [
        sorted[n / 8],
        sorted[3 * n / 8],
        sorted[5 * n / 8],
        sorted[7 * n / 8],
    ];
    let mut assign = vec![0usize; n];
    for _ in 0..12 {
        let mut sums = [0.0f32; 4];
        let mut counts = [0u32; 4];
        for (i, &c) in complexity.iter().enumerate() {
            let mut best = 0;
            let mut best_d = (c - centers[0]).abs();
            for s in 1..4 {
                let d = (c - centers[s]).abs();
                if d < best_d {
                    best_d = d;
                    best = s;
                }
            }
            assign[i] = best;
            sums[best] += c;
            counts[best] += 1;
        }
        for s in 0..4 {
            if counts[s] > 0 {
                centers[s] = sums[s] / counts[s] as f32;
            }
        }
        centers.sort_unstable_by(f32::total_cmp);
    }

    let mean_c = complexity.iter().sum::<f32>() / n as f32;
    // Anchor complexity floor at moderate texture (~var 55) so ultra-smooth images
    // (e.g. gradients) automatically receive finer quantization via spatial noise shaping.
    let ref_c = mean_c.max(4.5);
    // Preserve quality-to-bitrate calibration relative to baseline average QP (base_q - 4).
    let ref_q = base_q.saturating_sub(4);
    let base_ac = AC_QUANT[usize::from(ref_q)] as f32;
    // Strength scales with `adaptation` (default 12 -> gamma ~ 0.23).
    let gamma = (f32::from(adaptation) / 12.0) * 0.25;
    let levels = std::array::from_fn(|s| {
        let delta = centers[s] - ref_c;
        let factor = (gamma * delta).exp().clamp(0.50, 1.55);
        nearest_quant_index(base_ac * factor)
    });
    (assign, levels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_odd_sized_stills_with_exact_alpha() {
        let (width, height) = (19, 21);
        let input: Vec<_> = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        (9 * x + 3 * y) as u8,
                        (2 * x + 8 * y) as u8,
                        108u8,
                        (32 * x + 9 * y) as u8,
                    ]
                })
            })
            .collect();
        for simple_filter in [false, true] {
            let options = LossyOptions {
                simple_filter,
                ..LossyOptions::default()
            };
            let data = encode_lossy(&input, width, height, options).unwrap();
            let raster = crate::decode_lossy(&data).unwrap();
            assert_eq!((raster.width, raster.height), (width, height));
            assert_eq!(
                raster.samples.iter().skip(3).step_by(4).collect::<Vec<_>>(),
                input.iter().skip(3).step_by(4).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn encodes_smooth_and_textured_stills_with_sns_and_skip() {
        // Textured + smooth split image exercises 4-segment SNS and skip RDO.
        let (width, height) = (96u32, 64u32);
        let mut input = Vec::with_capacity((width * height * 4) as usize);
        let mut state = 0x2468_ace1u32;
        for y in 0..height {
            for x in 0..width {
                let (r, g, b) = if x < width / 2 {
                    // Smooth gradient half.
                    ((40 + x * 2) as u8, (60 + y * 2) as u8, (120 + x) as u8)
                } else {
                    // High-frequency textured half.
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let n = (state >> 24) as u8;
                    (n, n.wrapping_add(47), n.wrapping_mul(3))
                };
                input.extend_from_slice(&[r, g, b, 255]);
            }
        }
        for quantizer in [18u8, 45, 70] {
            let options = LossyOptions {
                quantizer,
                ..LossyOptions::default()
            };
            let data = encode_lossy(&input, width, height, options).unwrap();
            let raster = crate::decode_lossy(&data).unwrap();
            assert_eq!((raster.width, raster.height), (width, height));
            assert_eq!(raster.samples.len(), input.len());
        }
        // Flat image exercises unsegmented fallback + skip RDO.
        let flat = [90u8, 120, 150, 255].repeat((width * height) as usize);
        let data = encode_lossy(
            &flat,
            width,
            height,
            LossyOptions {
                quantizer: 50,
                ..LossyOptions::default()
            },
        )
        .unwrap();
        let raster = crate::decode_lossy(&data).unwrap();
        assert_eq!((raster.width, raster.height), (width, height));
    }
}
