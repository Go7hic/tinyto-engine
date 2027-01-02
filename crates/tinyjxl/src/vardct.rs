//! JPEG XL VarDCT stills using square XYB transforms.

pub(super) mod filter;
pub(super) mod matrix;
mod model;
pub(super) mod order;
pub(super) mod transform;
mod prepare;
mod rdo;

use prepare::*;
use rdo::*;

use super::{
    ans, photo, toc_entry, wide, write_image_header, write_placed_frame_tail, xyb, BitWriter,
    EncodeError, Pixels, Placement, COPY, MAX_PIXELS, MAX_SIDE, SYMBOLS,
};
use matrix::{from_half, to_half, Matrices};
use order::Orders;
use transform::{Block, Kind, Tables};

pub(super) const GROUP_BLOCKS: usize = 32;
const LF_GROUP_BLOCKS: usize = 8 * GROUP_BLOCKS;
pub(super) const BAND_COUNT: usize = 3;
pub(super) const LUMA_FIRST: [usize; BAND_COUNT] = [1, 0, 2];
pub(super) const DC_SCALE: [f32; BAND_COUNT] = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];
pub(super) const GLOBAL_SCALE: u16 = 4096;
pub(super) const ORDER_COUNT: usize = 13;
pub(super) const DEFAULT_COLOR_FACTOR: f32 = 84.0;

type Tokens = Vec<(usize, u16)>;

/// Parameters for the experimental VarDCT still encoder.
#[derive(Clone, Copy, Debug)]
pub struct VarDctOptions {
    /// Base precision in the range 1 through 256. Larger values retain more detail.
    pub precision: u16,
    /// Relative precision for the X and B channels. Each step multiplies it by 1.25.
    pub chroma: [u8; 2],
    /// Precision for each block's average. The default JPEG XL value is 16.
    pub dc_precision: u8,
    /// Amount of inverse Gaborish preprocessing. Zero disables the filter.
    pub prefilter: u8,
    /// Modifies precision in textured blocks. Positive values preserve more texture.
    pub texture: i8,
    /// Fit chroma-from-luma prediction separately for each 64×64 tile.
    pub local_chroma: bool,
    /// Maximum transform width, one of 8, 16 or 32.
    pub max_transform: u8,
    /// Texture tolerance for merging adjacent blocks, in 1/4096 of local brightness.
    pub merge_tolerance: u8,
    /// AC precision of 16×16 and 32×32 transforms as a percentage of the base.
    pub large_precision: u8,
    /// Try a coefficient scan fitted to the block statistics.
    pub reorder: bool,
    /// Number of standardized edge-preserving filter passes, from zero to three.
    pub epf: u8,
    /// Edge-preserving filter sharpness index.
    pub sharpness: u8,
    /// Smooth quantization plateaus on the low-frequency grid.
    pub smooth_dc: bool,
    /// Changes high-frequency luma precision relative to low frequencies.
    pub spectral_bias: i8,
    /// Scales the base AC precision, in percent.
    pub scale_percent: u8,
    /// Relative precision of the DC chroma channels, in percent.
    pub dc_chroma_percent: [u8; 2],
    /// Relative precision of the AC chroma channels, in percent.
    pub ac_chroma_percent: u8,
}

impl Default for VarDctOptions {
    fn default() -> Self {
        Self {
            precision: 42,
            chroma: [5, 4],
            dc_precision: 16,
            prefilter: 100,
            texture: -40,
            local_chroma: true,
            max_transform: 32,
            merge_tolerance: 70,
            large_precision: 85,
            reorder: true,
            epf: 2,
            sharpness: 4,
            smooth_dc: true,
            spectral_bias: 0,
            scale_percent: 60,
            dc_chroma_percent: [110, 140],
            ac_chroma_percent: 100,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FrameOptions {
    pub(super) chroma: [u8; 2],
    pub(super) gaborish: bool,
    pub(super) epf: u8,
    pub(super) smooth_dc: bool,
}

/// Optional rate controls for the native VarDCT still encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct VarDctTuning {
    /// Train the alpha predictor and select runs by their estimated coding cost.
    pub adaptive_alpha: bool,
    /// Retain this margin on the left, top, right and bottom of the visible bounds.
    pub transparent_padding: Option<[u8; 4]>,
    /// Relative low-frequency matrix weight for luma and chroma.
    pub low_band_bias: [i16; 2],
    /// Rate penalty for predictive DC quantization in X, Y and B order.
    pub dc_rate: [f32; 3],
}

/// Precomputed XYB, prefiltered, and variance state for a still image.
///
/// Reusing a `PreparedVarDct` across multiple quality tiers avoids repeating XYB conversion,
/// prefiltering, variance analysis, and (for 8x8 mode) forward 2D DCTs.
pub struct PreparedVarDct {
    width: usize,
    height: usize,
    channels: usize,
    placement: Option<Placement>,
    grid: Grid,
    prefilter: u8,
    max_transform: u8,
    merge_tolerance: u8,
    prefiltered: Vec<[f32; 3]>,
    blocks: Vec<Block>,
    locations: Vec<usize>,
    offsets: Vec<usize>,
    transforms: Vec<f32>,
    dc_averages: Vec<[f32; 3]>,
    cell_var: Vec<f32>,
    local_chroma: bool,
    correlation: Vec<[i16; 2]>,
    lf_blocks: Vec<Vec<usize>>,
    alpha_planes: Vec<photo::NumericPlanes>,
    alpha_only: Vec<u8>,
}

/// Write a single-pass 8-bit RGB VarDCT codestream with exact straight alpha when supplied.
pub fn encode_vardct(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    options: VarDctOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode(pixels, width, height, options, None)
}

/// Encode a still with explicit rate controls and its original canvas dimensions.
pub fn encode_vardct_tuned(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    options: VarDctOptions,
    tuning: VarDctTuning,
) -> Result<Vec<u8>, EncodeError> {
    validate_tuning(tuning)?;
    encode(pixels, width, height, options, Some(tuning))
}

fn validate_tuning(tuning: VarDctTuning) -> Result<(), EncodeError> {
    if tuning
        .low_band_bias
        .iter()
        .any(|x| !(-200..=200).contains(x))
        || tuning.dc_rate.iter().any(|p| !(0.0..=8.0).contains(p))
    {
        return Err(EncodeError::Quantization);
    }
    Ok(())
}

fn validate_options(options: VarDctOptions) -> Result<(), EncodeError> {
    if !(1..=256).contains(&options.precision)
        || options.chroma.iter().any(|&v| v > 7)
        || !(1..=64).contains(&options.dc_precision)
        || options.prefilter > 100
        || !(-60..=60).contains(&options.texture)
        || !matches!(options.max_transform, 8 | 16 | 32)
        || !(25..=150).contains(&options.large_precision)
        || options.epf > 3
        || options.sharpness > 7
        || !(-100..=100).contains(&options.spectral_bias)
        || !(50..=150).contains(&options.scale_percent)
        || options
            .dc_chroma_percent
            .iter()
            .any(|value| !(20..=150).contains(value))
        || !(20..=150).contains(&options.ac_chroma_percent)
    {
        return Err(EncodeError::Quantization);
    }
    Ok(())
}


#[derive(Clone, Copy)]
struct GlobalColorCorrelation {
    dc: [i16; 2],
}

impl GlobalColorCorrelation {
    const DEFAULT: Self = Self { dc: [0, 0] };

    fn is_default(self) -> bool {
        self.dc == [0, 0]
    }

    fn dc_ratios(self) -> [f32; 2] {
        [
            f32::from(self.dc[0]) / DEFAULT_COLOR_FACTOR,
            1.0 + f32::from(self.dc[1]) / DEFAULT_COLOR_FACTOR,
        ]
    }

    fn write(self, out: &mut BitWriter) {
        if self.is_default() {
            out.put(1, 1);
            return;
        }
        out.put(0, 1);
        out.put(0, 2); // factor = DEFAULT_COLOR_FACTOR (84).
        out.put(to_half(0.0), 16);
        out.put(to_half(1.0), 16);
        out.put((self.dc[0] + 128) as u16, 8);
        out.put((self.dc[1] + 128) as u16, 8);
    }
}

fn fit_dc_correlation(
    dc_averages: &[[f32; 3]],
    grid: Grid,
    enabled: bool,
) -> GlobalColorCorrelation {
    if !enabled || grid.len() < 64 {
        return GlobalColorCorrelation::DEFAULT;
    }
    // Regress spatial DC differences of X and (B - Y) on Y differences so Modular
    // gradient prediction residuals shrink directly.
    let mut sy2 = 0.0f64;
    let mut syx = 0.0f64;
    let mut syb = 0.0f64;
    for y in 0..grid.height {
        for x in 0..grid.width {
            let i = y * grid.width + x;
            let cur = dc_averages[i];
            if x > 0 {
                let l = dc_averages[i - 1];
                let dy = f64::from(cur[1] - l[1]);
                let dx = f64::from(cur[0] - l[0]);
                let db = f64::from(cur[2] - l[2]) - dy;
                sy2 += dy * dy;
                syx += dy * dx;
                syb += dy * db;
            }
            if y > 0 {
                let t = dc_averages[i - grid.width];
                let dy = f64::from(cur[1] - t[1]);
                let dx = f64::from(cur[0] - t[0]);
                let db = f64::from(cur[2] - t[2]) - dy;
                sy2 += dy * dy;
                syx += dy * dx;
                syb += dy * db;
            }
        }
    }
    if sy2 < 0.05 {
        return GlobalColorCorrelation::DEFAULT;
    }
    let factor = f64::from(DEFAULT_COLOR_FACTOR) / (sy2 + 0.25);
    let dx = (syx * factor).round().clamp(-32.0, 32.0) as i16;
    let db = (syb * factor).round().clamp(-48.0, 48.0) as i16;
    if dx.abs() <= 1 && db.abs() <= 1 {
        GlobalColorCorrelation::DEFAULT
    } else {
        GlobalColorCorrelation { dc: [dx, db] }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_dc_prediction(
    dc: &mut [[i16; 3]],
    target: &[[f32; 3]],
    grid: Grid,
    dimensions: (usize, usize),
    alpha: Option<&[u8]>,
    step: [f32; 3],
    dc_ratios: [f32; 2],
    penalty: [f32; 3],
) {
    for y in 0..grid.height {
        for x in 0..grid.width {
            let i = y * grid.width + x;
            let opacity = alpha.map_or(1.0, |a| {
                let (w, h) = dimensions;
                let (px, py) = ((8 * x + 4).min(w - 1), (8 * y + 4).min(h - 1));
                0.45 + 0.55 * f32::from(a[py * w + px]) / 255.0
            });
            for c in [1, 0, 2] {
                let l = if x > 0 {
                    dc[i - 1][c]
                } else if y > 0 {
                    dc[i - grid.width][c]
                } else {
                    0
                };
                let t = if y > 0 { dc[i - grid.width][c] } else { l };
                let d = if x > 0 && y > 0 {
                    dc[i - grid.width - 1][c]
                } else {
                    l
                };
                let predicted = (l + t - d).clamp(l.min(t), l.max(t));
                let desired = match c {
                    0 => target[i][0] - f32::from(dc[i][1]) * (dc_ratios[0] * step[1] / step[0]),
                    2 => target[i][2] - f32::from(dc[i][1]) * (dc_ratios[1] * step[1] / step[2]),
                    _ => target[i][1],
                };
                let round = desired.round_ties_even() as i16;
                let cost = |value: i16| {
                    let error = f32::from(value) - desired;
                    let r = value.abs_diff(predicted);
                    error * error
                        + if r == 0 {
                            0.0
                        } else {
                            penalty[c] / opacity * (0.75 + f32::from(r).log2())
                        }
                };
                dc[i][c] = [
                    round,
                    round - 1,
                    round + 1,
                    round - 2,
                    round + 2,
                    predicted.clamp(round - 3, round + 3),
                ]
                .into_iter()
                .filter(|v| (-2048..=2048).contains(v))
                .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                .unwrap_or(round.clamp(-2048, 2048));
            }
        }
    }
}

fn crop_transparency(
    samples: &[u8],
    width: usize,
    height: usize,
    margin: [usize; 4],
) -> Option<(Placement, usize, usize, Vec<u8>)> {
    let mut x0 = width;
    let mut y0 = height;
    let mut x1 = 0;
    let mut y1 = 0;
    for (index, pixel) in samples.chunks_exact(4).enumerate() {
        if pixel[3] != 0 {
            x0 = x0.min(index % width);
            y0 = y0.min(index / width);
            x1 = x1.max(index % width + 1);
            y1 = y1.max(index / width + 1);
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    x0 = x0.saturating_sub(margin[0]);
    y0 = y0.saturating_sub(margin[1]);
    x1 = width.min(x1 + margin[2]);
    y1 = height.min(y1 + margin[3]);
    if x1 - x0 == width && y1 - y0 == height {
        return None;
    }
    let placement = Placement {
        width,
        height,
        x: x0,
        y: y0,
    };
    let mut cropped = Vec::with_capacity(4 * (x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        cropped.extend_from_slice(&samples[4 * (y * width + x0)..4 * (y * width + x1)]);
    }
    Some((placement, x1 - x0, y1 - y0, cropped))
}

fn write_frame_header(
    out: &mut BitWriter,
    width: usize,
    height: usize,
    options: FrameOptions,
    alpha: bool,
    placement: Option<Placement>,
) {
    let (canvas_width, canvas_height) = placement.map_or((width, height), |p| (p.width, p.height));
    write_image_header(out, canvas_width, canvas_height, alpha, true);
    out.put(0, 1); // Explicit frame.
    out.put(0, 2); // Regular frame.
    out.put(0, 1); // VarDCT.
    if options.smooth_dc {
        out.put(0, 2); // Default flags.
    } else {
        out.put(2, 2);
        out.put(128 - 17, 8); // Skip adaptive DC smoothing.
    }
    out.put(0, 2); // No upsampling.
    if alpha {
        out.put(0, 2); // Alpha is coded at full resolution.
    }
    for chroma in options.chroma {
        out.put(u16::from(chroma), 3);
    }
    write_placed_frame_tail(
        out,
        alpha,
        options.gaborish,
        options.epf,
        placement.map(|p| (p, (width, height))),
    );
}


fn write_lf_global(
    out: &mut BitWriter,
    numeric: &photo::NumericCoding,
    global_scale: u16,
    dc_precision: u8,
    dc_matrix: Option<[u16; BAND_COUNT]>,
    bc_layout: &BlockContextLayout,
    dc_corr: GlobalColorCorrelation,
) {
    out.put(u16::from(dc_matrix.is_none()), 1);
    if let Some(matrix) = dc_matrix {
        for factor in matrix {
            out.put(factor, 16);
        }
    }
    let bucket = usize::from(global_scale >= 2049) + usize::from(global_scale >= 4097);
    out.put(bucket as u16, 2);
    out.put(global_scale - [1, 2049, 4097][bucket], [11, 11, 12][bucket]);
    if dc_precision == 16 {
        out.put(0, 2);
    } else {
        let selector = if dc_precision < 33 { 1 } else { 2 };
        out.put(selector, 2);
        out.put(
            u16::from(dc_precision - 1),
            if selector == 1 { 5 } else { 8 },
        );
    }
    bc_layout.write(out);
    dc_corr.write(out);
    out.put(1, 1); // Global Modular tree for DC and side information.
    numeric.header(out);
}

fn ac_tokens(
    grid: Grid,
    group: usize,
    blocks: &[Block],
    locations: &[usize],
    offsets: &[usize],
    quant: &[u16],
    spectra: &[i16],
    orders: &Orders,
    bc_layout: &BlockContextLayout,
) -> Tokens {
    let region = grid.group(group);
    let mut tokens = Vec::new();
    let mut nonzeros = vec![[0; BAND_COUNT]; region.width * region.height];
    for y in 0..region.height {
        for x in 0..region.width {
            let (ax, ay) = (region.x + x, region.y + y);
            let index = locations[ay * grid.width + ax];
            let block = blocks[index];
            if block.x != ax || block.y != ay {
                continue;
            }
            let cells = block.kind.cells();
            let low = cells * cells;
            let area = block.kind.side().pow(2);
            let base = 3 * offsets[index];
            for (class, channel) in LUMA_FIRST.into_iter().enumerate() {
                let block_ctx = bc_layout.at(class, block.kind, quant[index]);
                let coeffs = &spectra[base + channel * area..base + (channel + 1) * area];
                let scan = orders.order(block.kind, channel);
                let mut left = coeffs.iter().filter(|&&coeff| coeff != 0).count();
                let prediction = predict_count(&nonzeros, region.width, x, y, channel);
                store_count(
                    &mut nonzeros,
                    region.width,
                    x,
                    y,
                    (cells, cells),
                    channel,
                    left,
                );
                tokens.push((
                    count_context(bc_layout.count, block_ctx, prediction),
                    left as u16,
                ));
                let mut previous = usize::from(left <= scan.len() / 16);
                for (k, &at) in scan.iter().enumerate().skip(low) {
                    if left == 0 {
                        break;
                    }
                    let coeff = coeffs[at];
                    tokens.push((
                        ac_context(bc_layout.count, block_ctx, k, left, previous, low),
                        pack_signed(coeff),
                    ));
                    previous = usize::from(coeff != 0);
                    left -= previous;
                }
            }
        }
    }
    tokens
}

fn write_ac(out: &mut BitWriter, tokens: &Tokens, map: &[usize], models: &[photo::Histogram]) {
    let mut coder = ans::Encoder::new();
    for &(context, value) in tokens.iter().rev() {
        let histogram = &models[map[context]];
        let (symbol, extra, width) = histogram.uint.token(usize::from(value));
        coder.push(&histogram.ans, symbol, extra, width);
    }
    coder.finish(out);
}

pub(super) fn predict_count(
    counts: &[[usize; BAND_COUNT]],
    width: usize,
    x: usize,
    y: usize,
    channel: usize,
) -> usize {
    let index = y * width + x;
    match (x == 0, y == 0) {
        (true, true) => 32,
        (true, false) => counts[index - width][channel],
        (false, true) => counts[index - 1][channel],
        (false, false) => (counts[index - width][channel] + counts[index - 1][channel]).div_ceil(2),
    }
}

pub(super) fn count_context(contexts: usize, context: usize, prediction: usize) -> usize {
    let bucket = if prediction < 8 {
        prediction
    } else {
        4 + prediction.min(64) / 2
    };
    bucket * contexts + context
}

pub(super) fn store_count(
    counts: &mut [[usize; BAND_COUNT]],
    stride: usize,
    x: usize,
    y: usize,
    (width, height): (usize, usize),
    channel: usize,
    count: usize,
) {
    let count = count.div_ceil(width * height);
    for row in y..y + height {
        for column in x..x + width {
            counts[row * stride + column][channel] = count;
        }
    }
}

pub(super) fn ac_context(
    contexts: usize,
    context: usize,
    k: usize,
    left: usize,
    previous: usize,
    low: usize,
) -> usize {
    let k = k / low;
    let left = left.div_ceil(low);
    let freq = match k {
        1..=15 => k - 1,
        16..=31 => 15 + (k - 16) / 2,
        _ => 23 + (k - 32) / 4,
    };
    let count = match left {
        1 => 0,
        2 => 31,
        3..=4 => 62,
        5..=8 => 93,
        9..=12 => 123,
        13..=20 => 152,
        21..=32 => 180,
        _ => 206,
    };
    37 * contexts + 458 * context + (freq + count) * 2 + previous
}

pub(super) fn ceil_log2(length: usize) -> u8 {
    (usize::BITS - (length - 1).leading_zeros()) as u8
}

fn pack_signed(value: i16) -> u16 {
    ((value << 1) ^ (value >> 15)) as u16
}

fn quantize(value: f32, channel: usize) -> i16 {
    let magnitude = value.abs();
    let threshold = [0.63, 0.56, 0.63][channel];
    if magnitude < threshold {
        return 0;
    }
    (magnitude.round().clamp(1.0, 32767.0) * value.signum()) as i16
}

pub(super) fn dequantize(coeff: i16, channel: usize) -> f32 {
    let value = f32::from(coeff);
    match coeff {
        0 => 0.0,
        -1 | 1 => value * [0.945_349_93, 0.929_945_5, 0.950_064_9][channel],
        _ => value - 0.145 / value,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub(super) width: usize,
    pub(super) height: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Group {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Group {
    pub(super) fn len(self) -> usize {
        self.width * self.height
    }

    pub(super) fn color_tiles(self) -> Self {
        Self {
            x: self.x / 8,
            y: self.y / 8,
            width: self.width.div_ceil(8),
            height: self.height.div_ceil(8),
        }
    }

    pub(super) fn pixels(self, width: usize, height: usize) -> Self {
        let (x, y) = (self.x * 8, self.y * 8);
        Self {
            x,
            y,
            width: (self.width * 8).min(width - x),
            height: (self.height * 8).min(height - y),
        }
    }

    pub(super) fn indices(self, stride: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..self.height).flat_map(move |y| {
            (0..self.width).map(move |x| (y * self.width + x, (self.y + y) * stride + self.x + x))
        })
    }

    fn plane(self, sample: impl Fn(usize, usize) -> i16) -> (usize, Vec<i16>) {
        let mut values = Vec::with_capacity(self.len());
        for y in self.y..self.y + self.height {
            for x in self.x..self.x + self.width {
                values.push(sample(x, y));
            }
        }
        (self.width, values)
    }
}

pub(super) fn modular_ac_stream(lf_count: usize, index: usize) -> usize {
    // Stream IDs before Modular AC cover the global stream, three LF sets and the quant tables.
    1 + 3 * lf_count + matrix::TABLES + index
}

impl Grid {
    pub(super) fn new(width: usize, height: usize) -> Self {
        Self {
            width: width.div_ceil(8),
            height: height.div_ceil(8),
        }
    }

    pub(super) fn len(self) -> usize {
        self.width * self.height
    }

    pub(super) fn group_count(self) -> usize {
        self.width.div_ceil(GROUP_BLOCKS) * self.height.div_ceil(GROUP_BLOCKS)
    }

    pub(super) fn group(self, index: usize) -> Group {
        self.region(index, GROUP_BLOCKS)
    }

    pub(super) fn lf_group_count(self) -> usize {
        self.width.div_ceil(LF_GROUP_BLOCKS) * self.height.div_ceil(LF_GROUP_BLOCKS)
    }

    pub(super) fn lf_group(self, index: usize) -> Group {
        self.region(index, LF_GROUP_BLOCKS)
    }

    fn lf_group_index(self, x: usize, y: usize) -> usize {
        (y / LF_GROUP_BLOCKS) * self.width.div_ceil(LF_GROUP_BLOCKS) + x / LF_GROUP_BLOCKS
    }

    fn region(self, index: usize, side: usize) -> Group {
        let across = self.width.div_ceil(side);
        let x = (index % across) * side;
        let y = (index / across) * side;
        Group {
            x,
            y,
            width: (self.width - x).min(side),
            height: (self.height - y).min(side),
        }
    }
}

#[cfg(test)]
mod tuning_tests {
    use super::*;

    #[test]
    fn cropped_still_keeps_the_canvas_and_exact_alpha() {
        let (width, height) = (289, 33);
        let mut rgba = vec![0; 4 * width * height];
        for y in 4..29 {
            for x in 13..276 {
                let at = 4 * (y * width + x);
                rgba[at..at + 4].copy_from_slice(&[
                    135,
                    (x % 97) as u8,
                    240,
                    (1 + (x * y) % 255) as u8,
                ]);
            }
        }
        let data = encode_vardct_tuned(
            Pixels::Rgba(&rgba),
            width as u32,
            height as u32,
            VarDctOptions::default(),
            VarDctTuning {
                adaptive_alpha: true,
                transparent_padding: Some([0, 1, 0, 1]),
                low_band_bias: [12, 20],
                dc_rate: [0.2, 0.3, 0.2],
            },
        )
        .unwrap();
        let raster = crate::decode(&data).unwrap();
        assert_eq!(
            (
                raster.width as usize,
                raster.height as usize,
                raster.channels
            ),
            (width, height, 4)
        );
        assert!(rgba
            .chunks_exact(4)
            .zip(raster.samples.chunks_exact(4))
            .all(|(a, b)| a[3] == b[3]));
    }

    #[test]
    fn prepared_vardct_matches_direct_encode_across_tiers() {
        let (width, height) = (137, 99);
        let rgba: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [
                    ((x * 3 + y) % 256) as u8,
                    ((x + y * 5) % 256) as u8,
                    ((x * 7 ^ y * 11) % 256) as u8,
                    ((x + y * 3) % 256) as u8,
                ]
            })
            .collect();
        let base = VarDctOptions {
            precision: 32,
            prefilter: 40,
            max_transform: 32,
            merge_tolerance: 120,
            local_chroma: true,
            ..Default::default()
        };
        let prepared =
            PreparedVarDct::new(Pixels::Rgba(&rgba), width as u32, height as u32, base, None)
                .unwrap();
        for precision in [12, 24, 48] {
            let opts = VarDctOptions { precision, ..base };
            let via_prepared = prepared.encode(opts, None).unwrap();
            let direct = encode_vardct(Pixels::Rgba(&rgba), width as u32, height as u32, opts)
                .unwrap();
            assert_eq!(via_prepared, direct);
        }
    }
}
