//! Native closed-loop encoding of 8-bit VP8 stills.

mod color;
mod entropy;
pub(super) mod repack;
mod search;

use super::{pixels::Plane, Context, Quant, COEFF_DEFAULT, COEFF_UPDATE};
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
            adaptation: 8,
            chroma_delta: -4,
            luma_dc_delta: -3,
            sharp_chroma: 4,
            lightness: 100,
            filter_level: 6,
            rate_bias: 100,
            deadzone: 65,
            chroma_weight: 165,
            filter_shape: 0,
            filter_sharpness: 0,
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
    let initial = codec.search(&COEFF_DEFAULT)?;
    let probability = codec.rate.train(&codec.counts(&initial), &COEFF_DEFAULT);
    drop(initial);
    let blocks = codec.search(&probability)?;
    let probability = codec.rate.train(&codec.counts(&blocks), &COEFF_DEFAULT);
    let alpha = src
        .alpha
        .iter()
        .any(|&a| a != 255)
        .then(|| alpha::encode_vp8_alpha(&src.alpha, dims.0, dims.1));
    let bitstream = codec.encode(&blocks, &probability)?;
    Ok(container(width, height, alpha.as_deref(), &bitstream))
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
    cols: usize,
    rows: usize,
    segment: Vec<usize>,
    levels: [u8; 4],
    segmentation: [u8; 3],
}

impl<'a> Encoder<'a> {
    fn new(source: &'a Source, options: LossyOptions) -> Self {
        let cols = source.width.div_ceil(16);
        let rows = source.height.div_ceil(16);
        let weights = source
            .alpha
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let (x, y) = (i % source.width, i / source.width);
                let light = i32::from(source.y[i]);
                let change = (light - i32::from(source.y[i - usize::from(x > 0)])).abs()
                    + (light - i32::from(source.y[i - usize::from(y > 0) * source.width])).abs();
                let activity = (change as f32 / 38.0).min(2.2) - 0.2;
                (0.025 + 0.975 * (f32::from(v) / 255.0).powi(2))
                    * (1.0 + 0.009 * f32::from(options.texture_bias) * activity).clamp(0.24, 3.0)
            })
            .collect();
        let levels = std::array::from_fn(|i| {
            options
                .quantizer
                .saturating_sub(((u32::from(options.adaptation) * i as u32 + 1) / 3) as u8)
        });
        let segment = if options.adaptation != 0 {
            segment_classes(source, cols, rows, options.refinement)
        } else {
            vec![0; cols * rows]
        };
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
            cols,
            rows,
            segment,
            levels,
            segmentation,
        }
    }

    fn quant(&self, segment: usize) -> Quant {
        Quant::new(
            i32::from(self.levels[segment]),
            [
                i32::from(self.options.luma_dc_delta),
                i32::from(self.options.luma_dc_delta),
                0,
                -3,
                i32::from(self.options.chroma_delta),
            ],
        )
    }

    fn search(&self, probabilities: &Probabilities) -> Result<Vec<Block>, EncodeError> {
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
                let segment = self.segment[row * self.cols + col];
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
                };
                let block = search.choose(
                    self.source,
                    &self.weights,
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
        let skip = blocks.iter().filter(|b| b.skip()).count();
        let skip_probability = ((blocks.len() - skip) * 256 / blocks.len()).clamp(1, 255) as u8;
        let mut flags = Writer::new();
        flags.value(0, 2); // BT.601 space with legal-range clipping.
        let segmented = self.options.adaptation != 0;
        flags.bit(128, segmented);
        if segmented {
            flags.value(0b111, 3); // Segment map and absolute segment values.
            for q in self.levels {
                flags.delta(i32::from(q), 7);
            }
            let scales = match self.options.filter_shape {
                0 => [4, 3, 2, 1],
                1 => [4; 4],
                2 => [1, 4, 4, 1],
                3 => [1, 3, 4, 2],
                4 => [0, 1, 3, 4],
                _ => [1, 1, 2, 4],
            };
            for scale in scales {
                let level = u32::from(self.options.filter_level);
                flags.delta(((level * scale + 2) / 4) as i32, 6);
            }
            for p in self.segmentation {
                flags.bit(128, true);
                flags.value(u32::from(p), 8);
            }
        }
        flags.bit(128, self.options.simple_filter);
        flags.value(u32::from(self.options.filter_level), 6);
        flags.value(u32::from(self.options.filter_sharpness), 3);
        flags.value(0, 3); // No filter deltas. One token partition.
        flags.value(u32::from(self.options.quantizer), 7);
        flags.delta(i32::from(self.options.luma_dc_delta), 4);
        flags.delta(i32::from(self.options.luma_dc_delta), 4);
        flags.bit(128, false);
        flags.delta(-3, 4);
        flags.delta(i32::from(self.options.chroma_delta), 4);
        flags.bit(128, false); // Progressive entropy refresh is irrelevant for a still.
        for (i, &p) in probabilities.iter().enumerate() {
            flags.bit(COEFF_UPDATE[i], p != COEFF_DEFAULT[i]);
            if p != COEFF_DEFAULT[i] {
                flags.value(u32::from(p), 8);
            }
        }
        flags.bit(128, true);
        flags.value(u32::from(skip_probability), 8);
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
                flags.bit(skip_probability, block.skip());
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

fn segment_classes(source: &Source, cols: usize, rows: usize, strategy: u8) -> Vec<usize> {
    let mut activity = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0u32;
            let mut coverage = 0u32;
            let mut curvature = 0u32;
            for y in (row * 16)..((row + 1) * 16).min(source.height) {
                for x in (col * 16)..((col + 1) * 16).min(source.width) {
                    let at = y * source.width + x;
                    let a = u32::from(source.alpha[at]);
                    let value = i32::from(source.y[at]);
                    let dx = (value - i32::from(source.y[at - usize::from(x > 0)])).unsigned_abs();
                    let dy = (value - i32::from(source.y[at - usize::from(y > 0) * source.width]))
                        .unsigned_abs();
                    let right = i32::from(source.y[at + usize::from(x + 1 < source.width)]);
                    let down =
                        i32::from(source.y[at + usize::from(y + 1 < source.height) * source.width]);
                    let l = i32::from(source.y[at - usize::from(x > 0)]);
                    let t = i32::from(source.y[at - usize::from(y > 0) * source.width]);
                    curvature += a * (4 * value - l - t - right - down).unsigned_abs();
                    sum += a * (dx + dy);
                    coverage += a;
                }
            }
            let metric = if coverage == 0 {
                0.0
            } else {
                let gradient = sum as f32 / coverage as f32;
                let bend = curvature as f32 / coverage as f32;
                match strategy {
                    1 if gradient > 0.6 => 25.0 / (1.0 + gradient),
                    2 => gradient / (1.0 + bend * 0.4),
                    3 => (gradient + 0.25) / (1.0 + bend * 0.65),
                    _ => gradient,
                }
            };
            activity.push(metric);
        }
    }
    let mut sorted = activity.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let thresholds = [
        sorted[sorted.len() / 4],
        sorted[sorted.len() / 2],
        sorted[3 * sorted.len() / 4],
    ];
    activity
        .into_iter()
        .map(|value| match strategy {
            4 => 3 * usize::from(value > thresholds[1]),
            5 => 3 * usize::from(value > thresholds[2]),
            6 => 3 * usize::from(value > thresholds[0]),
            7 => 2 * usize::from(value > thresholds[0]) + usize::from(value > thresholds[2]),
            8 => usize::from(value > thresholds[0]) + 2 * usize::from(value > thresholds[1]),
            _ => thresholds.partition_point(|&threshold| value > threshold),
        })
        .collect()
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
}
