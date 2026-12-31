//! JPEG XL VarDCT stills using square XYB transforms.

pub(super) mod filter;
pub(super) mod matrix;
mod model;
pub(super) mod order;
pub(super) mod transform;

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

impl PreparedVarDct {
    /// Prepare pixel XYB conversion, prefiltering, partitioning, and forward DCTs once.
    pub fn new(
        pixels: Pixels<'_>,
        width: u32,
        height: u32,
        options: VarDctOptions,
        tuning: Option<VarDctTuning>,
    ) -> Result<Self, EncodeError> {
        let (width, height) = (width as usize, height as usize);
        if !(1..=MAX_SIDE).contains(&width)
            || !(1..=MAX_SIDE).contains(&height)
            || width * height > MAX_PIXELS
        {
            return Err(EncodeError::Dimensions);
        }
        validate_options(options)?;
        if let Some(t) = tuning {
            validate_tuning(t)?;
        }
        let tuning = tuning.unwrap_or_default();
        let (samples, channels) = match pixels {
            Pixels::Rgb(samples) => (samples, 3),
            Pixels::Rgba(samples) => (samples, 4),
        };
        if samples.len() != width * height * channels {
            return Err(EncodeError::RasterLength);
        }
        let crop = tuning
            .transparent_padding
            .filter(|_| channels == 4)
            .and_then(|margin| crop_transparency(samples, width, height, margin.map(usize::from)));
        let width = crop.as_ref().map_or(width, |(_, width, _, _)| *width);
        let height = crop.as_ref().map_or(height, |(_, _, height, _)| *height);
        let samples = crop
            .as_ref()
            .map_or(samples, |(_, _, _, samples)| samples.as_slice());
        let placement = crop.as_ref().map(|(placement, _, _, _)| *placement);
        let grid = Grid::new(width, height);
        let converter = xyb::Encoder::new();
        let mut input = vec![[0.0f32; 3]; width * height];
        #[cfg(feature = "parallel")]
        if width * height >= 16_384 && height > 1 {
            use rayon::prelude::*;
            input
                .par_chunks_exact_mut(width)
                .zip(samples.par_chunks_exact(width * channels))
                .for_each(|(out_row, in_row)| converter.convert_slice(in_row, channels, out_row));
        } else {
            converter.convert_slice(samples, channels, &mut input);
        }
        #[cfg(not(feature = "parallel"))]
        converter.convert_slice(samples, channels, &mut input);

        if channels == 4 {
            filter::extend_transparent_colors(&mut input, samples, width);
        }
        let cell_var = compute_cell_variance(&input, (width, height), grid);
        let prefiltered = filter::prefilter(input, (width, height), options.prefilter);
        let (blocks, locations, offsets, transforms, dc_averages, correlation, lf_blocks) =
            if options.max_transform == 8 {
                let (blocks, locations) = partition_dct8(grid);
                let (offsets, transforms, dc_averages) =
                    forward_all_blocks(grid, (width, height), &prefiltered, &blocks, options);
                let base_options = FrameOptions {
                    chroma: options.chroma,
                    gaborish: options.prefilter != 0,
                    epf: options.epf,
                    smooth_dc: options.smooth_dc,
                };
                let base_tables = Tables::new(base_options, &Matrices::new());
                let tiles = (grid.width.div_ceil(8), grid.height.div_ceil(8));
                let correlation = chroma_map(
                    tiles,
                    &blocks,
                    &offsets,
                    &transforms,
                    &base_tables,
                    options.local_chroma,
                );
                let lf_count = grid.lf_group_count();
                let mut lf_blocks = vec![Vec::new(); lf_count];
                for (id, block) in blocks.iter().enumerate() {
                    lf_blocks[grid.lf_group_index(block.x, block.y)].push(id);
                }
                (
                    blocks,
                    locations,
                    offsets,
                    transforms,
                    dc_averages,
                    correlation,
                    lf_blocks,
                )
            } else {
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            };

        let group_count = grid.group_count();
        let alpha_planes: Vec<_> = if channels == 4 {
            (0..group_count)
                .map(|group| {
                    let pixels = grid.group(group).pixels(width, height);
                    vec![pixels.plane(|x, y| i16::from(samples[4 * (y * width + x) + 3]))]
                })
                .collect()
        } else {
            Vec::new()
        };
        let alpha_only: Vec<u8> = if channels == 4 {
            samples.chunks_exact(4).map(|p| p[3]).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            width,
            height,
            channels,
            placement,
            grid,
            prefilter: options.prefilter,
            max_transform: options.max_transform,
            merge_tolerance: options.merge_tolerance,
            prefiltered,
            blocks,
            locations,
            offsets,
            transforms,
            dc_averages,
            cell_var,
            local_chroma: options.local_chroma,
            correlation,
            lf_blocks,
            alpha_planes,
            alpha_only,
        })
    }

    /// Encode this prepared image using the given quantization and entropy options.
    ///
    /// `options.prefilter`, `options.max_transform`, and `options.merge_tolerance` must match
    /// the options passed to [`PreparedVarDct::new`].
    pub fn encode(
        &self,
        options: VarDctOptions,
        tuning: Option<VarDctTuning>,
    ) -> Result<Vec<u8>, EncodeError> {
        validate_options(options)?;
        if let Some(t) = tuning {
            validate_tuning(t)?;
        }
        if options.prefilter != self.prefilter
            || options.max_transform != self.max_transform
            || options.merge_tolerance != self.merge_tolerance
        {
            return Err(EncodeError::Quantization);
        }
        let has_tuning = tuning.is_some();
        let tuning = tuning.unwrap_or_default();
        let grid = self.grid;
        let width = self.width;
        let height = self.height;
        let channels = self.channels;
        let frame_options = FrameOptions {
            chroma: options.chroma,
            gaborish: options.prefilter != 0,
            epf: options.epf,
            smooth_dc: options.smooth_dc,
        };
        let matrices = Matrices::tuned(
            options.spectral_bias,
            options.ac_chroma_percent,
            tuning.low_band_bias,
            true,
        );
        let tables = Tables::new(frame_options, &matrices);
        let base_global_scale =
            (u32::from(GLOBAL_SCALE) * u32::from(options.scale_percent) + 50) / 100;
        let (global_scale, eff_precision) = if options.texture != 0 && options.precision < 32 {
            let boost = (32.0 / f32::from(options.precision))
                .min(base_global_scale as f32 / 512.0)
                .max(1.0);
            let gs = (base_global_scale as f32 / boost)
                .round()
                .clamp(512.0, 8192.0) as u16;
            let ep = f32::from(options.precision) * (base_global_scale as f32 / f32::from(gs));
            (gs, ep)
        } else {
            (base_global_scale as u16, f32::from(options.precision))
        };
        let base_dc = if options.dc_precision == 16 {
            // Keep default DC precision >= 16 at low bitrate, and scale smoothly with precision
            // so DC quantization never bottlenecks high-quality SSIM/SSIMULACRA2.
            let eff_ac = f32::from(options.precision) * f32::from(options.scale_percent) * 0.01;
            (13.0 + eff_ac * 0.85).round().clamp(16.0, 48.0) as u32
        } else {
            u32::from(options.dc_precision)
        };
        let dc_precision = ((base_dc * u32::from(GLOBAL_SCALE)
            + u32::from(global_scale) / 2)
            / u32::from(global_scale))
        .clamp(1, 255) as u8;
        let multiplier = f32::from(global_scale) * (1.0 / 65_536.0);
        let dc_matrix = (options.dc_chroma_percent != [100; 2]).then(|| {
            let [x, b] = options.dc_chroma_percent;
            let scale = [x, 100, b];
            std::array::from_fn(|c| to_half(12_800.0 * DC_SCALE[c] / f32::from(scale[c])))
        });
        let dc_base = dc_matrix.map_or(DC_SCALE, |weights| weights.map(|v| from_half(v) / 128.0));
        let dc_weights = dc_base.map(|value| value / (multiplier * f32::from(dc_precision)));

        let rdo_state = (options.max_transform > 8).then(|| {
            let (blocks, locations) = rdo_partition(
                grid,
                (width, height),
                &self.prefiltered,
                &self.cell_var,
                eff_precision,
                multiplier,
                &tables,
                options,
            );
            let (offsets, transforms, dc_averages) =
                forward_all_blocks(grid, (width, height), &self.prefiltered, &blocks, options);
            let lf_count = grid.lf_group_count();
            let mut lf_blocks = vec![Vec::new(); lf_count];
            for (id, block) in blocks.iter().enumerate() {
                lf_blocks[grid.lf_group_index(block.x, block.y)].push(id);
            }
            (blocks, locations, offsets, transforms, dc_averages, lf_blocks)
        });
        let blocks: &[Block] = rdo_state
            .as_ref()
            .map_or(self.blocks.as_slice(), |s| s.0.as_slice());
        let locations: &[usize] = rdo_state
            .as_ref()
            .map_or(self.locations.as_slice(), |s| s.1.as_slice());
        let offsets: &[usize] = rdo_state
            .as_ref()
            .map_or(self.offsets.as_slice(), |s| s.2.as_slice());
        let transforms: &[f32] = rdo_state
            .as_ref()
            .map_or(self.transforms.as_slice(), |s| s.3.as_slice());
        let dc_averages: &[[f32; 3]] = rdo_state
            .as_ref()
            .map_or(self.dc_averages.as_slice(), |s| s.4.as_slice());
        let lf_blocks: &[Vec<usize>] = rdo_state
            .as_ref()
            .map_or(self.lf_blocks.as_slice(), |s| s.5.as_slice());

        let dc_corr = fit_dc_correlation(dc_averages, grid, options.local_chroma);
        let [x_dc_ratio, b_dc_ratio] = dc_corr.dc_ratios();

        let dc_rate = if has_tuning {
            tuning.dc_rate
        } else {
            [0.16, 0.16, 0.16]
        };
        let want_targets = dc_rate.iter().any(|&rate| rate > 0.0);
        let mut dc = vec![[0i16; 3]; grid.len()];
        let mut targets = want_targets.then(|| vec![[0.0f32; 3]; grid.len()]);
        for (at_grid, &avg) in dc_averages.iter().enumerate() {
            let y_dc = (avg[1] / dc_weights[1]).round_ties_even() as i16;
            let y_val = f32::from(y_dc) * dc_weights[1];
            let x_dc = ((avg[0] - x_dc_ratio * y_val) / dc_weights[0]).round_ties_even() as i16;
            let b_dc = ((avg[2] - b_dc_ratio * y_val) / dc_weights[2]).round_ties_even() as i16;
            if [x_dc, y_dc, b_dc]
                .iter()
                .any(|&value| !(-2048..=2048).contains(&value))
            {
                return Err(EncodeError::Quantization);
            }
            dc[at_grid] = [x_dc, y_dc, b_dc];
            if let Some(target) = &mut targets {
                target[at_grid] = std::array::from_fn(|c| avg[c] / dc_weights[c]);
            }
        }
        if let Some(targets) = targets {
            fit_dc_prediction(
                &mut dc,
                &targets,
                grid,
                (width, height),
                (channels == 4).then_some(self.alpha_only.as_slice()),
                dc_weights,
                [x_dc_ratio, b_dc_ratio],
                dc_rate,
            );
        }

        let tiles = (grid.width.div_ceil(8), grid.height.div_ceil(8));
        let computed_correlation;
        let correlation: &[[i16; 2]] =
            if rdo_state.is_none() && options.local_chroma == self.local_chroma {
                &self.correlation
            } else {
                computed_correlation = chroma_map(
                    tiles,
                    blocks,
                    offsets,
                    transforms,
                    &tables,
                    options.local_chroma,
                );
                &computed_correlation
            };

        let quant: Vec<u16> = blocks
            .iter()
            .map(|block| {
                let var = block_variance(&self.cell_var, grid.width, *block);
                block_precision_from_variance(var, block.kind, eff_precision, options)
            })
            .collect();

        let total_coeffs = *offsets.last().unwrap_or(&0);
        let mut spectra = vec![0i16; 3 * total_coeffs];
        // Fused parallel quantization of luma + chroma AC into the flat spectra arena.
        let chunk_blocks = 128usize;
        let mut q_slices = Vec::with_capacity(blocks.len().div_ceil(chunk_blocks));
        let mut rem_spectra = spectra.as_mut_slice();
        let mut start = 0usize;
        while start < blocks.len() {
            let end = (start + chunk_blocks).min(blocks.len());
            let len = 3 * (offsets[end] - offsets[start]);
            let (s_chunk, s_rest) = rem_spectra.split_at_mut(len);
            rem_spectra = s_rest;
            q_slices.push((start, end, s_chunk));
            start = end;
        }
        let quantize_chunk = |start: usize, end: usize, s_chunk: &mut [i16]| {
            let base_offset = offsets[start];
            for idx in start..end {
                let block = blocks[idx];
                let kind = block.kind;
                let side = kind.side();
                let area = side * side;
                let low = kind.cells().pow(2);
                let tile = (block.y / 8) * tiles.0 + block.x / 8;
                let color = correlation[tile];
                let from_y = [
                    f32::from(color[0]) / DEFAULT_COLOR_FACTOR,
                    0.0,
                    1.0 + f32::from(color[1]) / DEFAULT_COLOR_FACTOR,
                ];
                let ac_scale = multiplier * f32::from(quant[idx]);
                let weights = tables.weights(kind);
                let t_base = 3 * offsets[idx];
                let s_base = 3 * (offsets[idx] - base_offset);
                let t0 = &transforms[t_base..t_base + area];
                let t1 = &transforms[t_base + area..t_base + 2 * area];
                let t2 = &transforms[t_base + 2 * area..t_base + 3 * area];
                let (s0_out, s_rest) = s_chunk[s_base..s_base + 3 * area].split_at_mut(area);
                let (s1_out, s2_out) = s_rest.split_at_mut(area);
                let w0 = &weights[0];
                let w1 = &weights[1];
                let w2 = &weights[2];
                for &k in &tables.order(kind)[low..] {
                    let w1_scale = w1[k] * ac_scale;
                    let q1 = quantize(t1[k] * w1_scale, 1);
                    s1_out[k] = q1;
                    let y = dequantize(q1, 1) / w1_scale;
                    s0_out[k] = quantize((t0[k] - y * from_y[0]) * w0[k] * ac_scale, 0);
                    s2_out[k] = quantize((t2[k] - y * from_y[2]) * w2[k] * ac_scale, 2);
                }
            }
        };
        #[cfg(feature = "parallel")]
        if q_slices.len() > 1 {
            use rayon::prelude::*;
            q_slices
                .into_par_iter()
                .for_each(|(s, e, chunk)| quantize_chunk(s, e, chunk));
        } else {
            for (s, e, chunk) in q_slices {
                quantize_chunk(s, e, chunk);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (s, e, chunk) in q_slices {
            quantize_chunk(s, e, chunk);
        }

        let bc_layout = BlockContextLayout::from_blocks(blocks, &quant);
        let natural_order = Orders::natural(&tables);
        let group_count = grid.group_count();

        // Pass 1: build initial AC models from scalar-quantized spectra to obtain
        // accurate per-context ANS bit costs for Pass-2 RDOQ.
        let extract_ac = |spec: &[i16], order: &Orders| -> Vec<Tokens> {
            #[cfg(feature = "parallel")]
            if group_count > 1 {
                use rayon::prelude::*;
                return (0..group_count)
                    .into_par_iter()
                    .map(|index| {
                        ac_tokens(
                            grid,
                            index,
                            blocks,
                            locations,
                            offsets,
                            &quant,
                            spec,
                            order,
                            &bc_layout,
                        )
                    })
                    .collect();
            }
            (0..group_count)
                .map(|index| {
                    ac_tokens(
                        grid,
                        index,
                        blocks,
                        locations,
                        offsets,
                        &quant,
                        spec,
                        order,
                        &bc_layout,
                    )
                })
                .collect()
        };

        let p1_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let rdoq_order = p1_order.as_ref().unwrap_or(&natural_order);
        let p1_tokens = extract_ac(&spectra, rdoq_order);
        let (p1_map, p1_models) = model::ac_models(&p1_tokens, bc_layout.ac_contexts());
        let bit_costs = model::BitCosts::from_models(&p1_map, &p1_models);
        drop(p1_tokens);

        // Pass 2 + Pass 3: closed-loop RDOQ per group (re-estimating ANS bit costs once
        // after initial RDOQ pruning so symbol probabilities match the pruned spectra).
        let run_rdoq_pass = |costs: &model::BitCosts, ord: &Orders, out_spec: &mut [i16]| {
            let run_group = |group: usize| -> Vec<(usize, Vec<i16>)> {
                rdoq_group(
                    grid,
                    group,
                    tiles,
                    blocks,
                    locations,
                    offsets,
                    transforms,
                    &quant,
                    correlation,
                    multiplier,
                    &tables,
                    ord,
                    &bc_layout,
                    costs,
                )
            };
            #[cfg(feature = "parallel")]
            let groups: Vec<Vec<(usize, Vec<i16>)>> = if group_count > 1 {
                use rayon::prelude::*;
                (0..group_count).into_par_iter().map(run_group).collect()
            } else {
                (0..group_count).map(run_group).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let groups: Vec<Vec<(usize, Vec<i16>)>> = (0..group_count).map(run_group).collect();
            for group_blocks in groups {
                for (block_idx, block_q) in group_blocks {
                    let base = 3 * offsets[block_idx];
                    out_spec[base..base + block_q.len()].copy_from_slice(&block_q);
                }
            }
        };
        run_rdoq_pass(&bit_costs, rdoq_order, &mut spectra);
        // Pass 3: refine RDOQ with updated post-RDOQ ANS probabilities.
        let p2_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let p2_ord = p2_order.as_ref().unwrap_or(&natural_order);
        let p2_tokens = extract_ac(&spectra, p2_ord);
        let (p2_map, p2_models) = model::ac_models(&p2_tokens, bc_layout.ac_contexts());
        let p2_costs = model::BitCosts::from_models(&p2_map, &p2_models);
        drop(p2_tokens);
        run_rdoq_pass(&p2_costs, p2_ord, &mut spectra);

        let lf_count = grid.lf_group_count();
        let single_group = group_count == 1;
        let alpha = channels == 4;
        let mut low = Vec::with_capacity(lf_count);
        let mut metadata = Vec::with_capacity(lf_count);
        let base_sharpness = if options.epf == 0 {
            0
        } else if options.sharpness == 4 && options.precision >= 18 {
            // Taper EPF sharpness smoothly at high quality so fine micro-texture is preserved.
            if options.precision >= 32 {
                1
            } else if options.precision >= 24 {
                2
            } else {
                3
            }
        } else {
            i16::from(options.sharpness)
        };
        for (group, ids) in lf_blocks.iter().enumerate() {
            let region = grid.lf_group(group);
            low.push(
                LUMA_FIRST
                    .map(|channel| region.plane(|x, y| dc[y * grid.width + x][channel]))
                    .into_iter()
                    .collect(),
            );
            let color_tiles = region.color_tiles();
            let y_to_x = color_tiles.plane(|x, y| correlation[y * tiles.0 + x][0]);
            let y_to_b = color_tiles.plane(|x, y| correlation[y * tiles.0 + x][1]);
            let transforms_and_quant = ids
                .iter()
                .map(|&i| blocks[i].kind.strategy())
                .chain(ids.iter().map(|&i| quant[i] as i16 - 1))
                .collect();
            metadata.push(vec![
                y_to_x,
                y_to_b,
                (ids.len(), transforms_and_quant),
                (region.width, vec![base_sharpness; region.len()]),
            ]);
        }
        let mut numeric_regions: Vec<&[photo::NumericPlanes]> = vec![&low, &metadata];
        let mut stream_cutoffs = vec![lf_count as i16];
        let first_region = usize::from(alpha && single_group);
        if alpha {
            if single_group {
                numeric_regions.insert(0, &self.alpha_planes);
                stream_cutoffs.insert(0, 0);
            } else {
                numeric_regions.push(&self.alpha_planes);
                stream_cutoffs.push((modular_ac_stream(lf_count, 0) - 1) as i16);
            }
        }
        let alpha_region = (alpha && tuning.adaptive_alpha).then_some(if single_group { 0 } else { 2 });
        let numeric = photo::NumericCoding::fit(&numeric_regions, &stream_cutoffs, alpha_region);

        // Pre-encode all shared frame/LF/metadata/alpha sections ONCE.
        let mut frame_header = BitWriter::default();
        write_frame_header(&mut frame_header, width, height, frame_options, alpha, self.placement);

        let mut base_global = BitWriter::default();
        write_lf_global(
            &mut base_global,
            &numeric,
            global_scale,
            dc_precision,
            dc_matrix,
            &bc_layout,
            dc_corr,
        );
        if alpha && single_group {
            numeric.write(&mut base_global, 0, 0);
        } else if alpha {
            // The untransformed alpha plane is stored in the AC groups.
            super::write_modular_header(&mut base_global, false, None);
        }

        let (shared_lf_groups, shared_alpha_bits) = if single_group {
            base_global.put(0, 2); // No extra DC precision bits.
            numeric.write(&mut base_global, first_region, 0);
            wide(
                &mut base_global,
                lf_blocks[0].len() - 1,
                ceil_log2(grid.lf_group(0).len()),
            );
            numeric.write(&mut base_global, first_region + 1, 0);
            (Vec::new(), Vec::new())
        } else {
            base_global.align();
            let encode_lf = |index: usize| {
                let ids = &lf_blocks[index];
                let mut lf = BitWriter::default();
                lf.put(0, 2); // No extra DC precision bits.
                numeric.write(&mut lf, first_region, index);
                wide(&mut lf, ids.len() - 1, ceil_log2(grid.lf_group(index).len()));
                numeric.write(&mut lf, first_region + 1, index);
                lf.align();
                lf.output
            };
            #[cfg(feature = "parallel")]
            let lf_groups: Vec<Vec<u8>> = if lf_count > 1 {
                use rayon::prelude::*;
                (0..lf_count).into_par_iter().map(encode_lf).collect()
            } else {
                (0..lf_count).map(encode_lf).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let lf_groups: Vec<Vec<u8>> = (0..lf_count).map(encode_lf).collect();

            let alpha_bits: Vec<BitWriter> = if alpha {
                let encode_alpha = |index: usize| {
                    let mut w = BitWriter::default();
                    numeric.write(&mut w, 2, index);
                    w
                };
                #[cfg(feature = "parallel")]
                if group_count > 1 {
                    use rayon::prelude::*;
                    (0..group_count).into_par_iter().map(encode_alpha).collect()
                } else {
                    (0..group_count).map(encode_alpha).collect()
                }
                #[cfg(not(feature = "parallel"))]
                (0..group_count).map(encode_alpha).collect()
            } else {
                Vec::new()
            };
            (lf_groups, alpha_bits)
        };

        let encode_ac_variant = |order: &Orders| -> (usize, Vec<Vec<u8>>) {
            let ac = extract_ac(&spectra, order);
            let (map, models) = model::ac_models(&ac, bc_layout.ac_contexts());
            if single_group {
                let mut global = base_global.clone();
                matrices.write(&mut global, Some(blocks));
                global.put(0, ceil_log2(group_count)); // One histogram set.
                order.write(&mut global, &tables);
                photo::config(&mut global, &map, &models, false);
                write_ac(&mut global, &ac[0], &map, &models);
                global.align();
                let mut h = frame_header.clone();
                toc_entry(&mut h, global.output.len());
                h.align();
                let total_len = h.output.len() + global.output.len();
                (total_len, vec![global.output])
            } else {
                let mut hf = BitWriter::default();
                matrices.write(&mut hf, Some(blocks));
                hf.put(0, ceil_log2(group_count)); // One histogram set.
                order.write(&mut hf, &tables);
                photo::config(&mut hf, &map, &models, false);
                hf.align();

                let write_group = |(index, tokens): (usize, Tokens)| {
                    let mut group = BitWriter::default();
                    write_ac(&mut group, &tokens, &map, &models);
                    if alpha {
                        append_bits(&mut group, &shared_alpha_bits[index]);
                    }
                    group.align();
                    group.output
                };
                #[cfg(feature = "parallel")]
                let ac_groups: Vec<Vec<u8>> = if group_count > 1 {
                    use rayon::prelude::*;
                    ac.into_par_iter().enumerate().map(write_group).collect()
                } else {
                    ac.into_iter().enumerate().map(write_group).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let ac_groups: Vec<Vec<u8>> = ac.into_iter().enumerate().map(write_group).collect();

                let mut h = frame_header.clone();
                toc_entry(&mut h, base_global.output.len());
                for lf in &shared_lf_groups {
                    toc_entry(&mut h, lf.len());
                }
                toc_entry(&mut h, hf.output.len());
                for g in &ac_groups {
                    toc_entry(&mut h, g.len());
                }
                h.align();
                let mut variant_groups = Vec::with_capacity(1 + ac_groups.len());
                let payload_len = base_global.output.len()
                    + shared_lf_groups.iter().map(Vec::len).sum::<usize>()
                    + hf.output.len()
                    + ac_groups.iter().map(Vec::len).sum::<usize>();
                variant_groups.push(hf.output);
                variant_groups.extend(ac_groups);
                (h.output.len() + payload_len, variant_groups)
            }
        };

        let trained_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let (_, chosen_groups) = if let Some(trained) = trained_order {
            #[cfg(feature = "parallel")]
            let (natural_res, trained_res) =
                rayon::join(|| encode_ac_variant(&natural_order), || encode_ac_variant(&trained));
            #[cfg(not(feature = "parallel"))]
            let (natural_res, trained_res) =
                (encode_ac_variant(&natural_order), encode_ac_variant(&trained));
            if trained_res.0 < natural_res.0 {
                trained_res
            } else {
                natural_res
            }
        } else {
            encode_ac_variant(&natural_order)
        };

        if single_group {
            toc_entry(&mut frame_header, chosen_groups[0].len());
            frame_header.align();
            frame_header.output.extend_from_slice(&chosen_groups[0]);
            Ok(frame_header.output)
        } else {
            toc_entry(&mut frame_header, base_global.output.len());
            for lf in &shared_lf_groups {
                toc_entry(&mut frame_header, lf.len());
            }
            for g in &chosen_groups {
                toc_entry(&mut frame_header, g.len());
            }
            frame_header.align();
            let total_payload = base_global.output.len()
                + shared_lf_groups.iter().map(Vec::len).sum::<usize>()
                + chosen_groups.iter().map(Vec::len).sum::<usize>();
            frame_header.output.reserve(total_payload);
            frame_header.output.extend_from_slice(&base_global.output);
            for lf in shared_lf_groups {
                frame_header.output.extend_from_slice(&lf);
            }
            for g in chosen_groups {
                frame_header.output.extend_from_slice(&g);
            }
            Ok(frame_header.output)
        }
    }
}

fn append_bits(dst: &mut BitWriter, src: &BitWriter) {
    while dst.bits >= 8 {
        dst.output.push(dst.pending as u8);
        dst.pending >>= 8;
        dst.bits -= 8;
    }
    if dst.bits == 0 {
        dst.output.extend_from_slice(&src.output);
        dst.pending = src.pending;
        dst.bits = src.bits;
    } else {
        let shift = dst.bits;
        let inv = 8 - shift;
        for &byte in &src.output {
            dst.output.push((dst.pending as u8) | (byte << shift));
            dst.pending = (byte >> inv).into();
        }
        let mut rem_bits = src.bits;
        let mut rem_val = src.pending;
        while rem_bits > 0 {
            let chunk = rem_bits.min(16);
            dst.put((rem_val & ((1 << chunk) - 1)) as u16, chunk);
            rem_val >>= chunk;
            rem_bits -= chunk;
        }
    }
}

fn encode(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    options: VarDctOptions,
    tuning: Option<VarDctTuning>,
) -> Result<Vec<u8>, EncodeError> {
    let prepared = PreparedVarDct::new(pixels, width, height, options, tuning)?;
    prepared.encode(options, tuning)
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

fn partition_dct8(grid: Grid) -> (Vec<Block>, Vec<usize>) {
    let mut locations = Vec::with_capacity(grid.len());
    let mut blocks = Vec::with_capacity(grid.len());
    for y in 0..grid.height {
        for x in 0..grid.width {
            locations.push(blocks.len());
            blocks.push(Block {
                x,
                y,
                kind: Kind::Dct8,
            });
        }
    }
    (blocks, locations)
}

fn forward_all_blocks(
    grid: Grid,
    (width, height): (usize, usize),
    input: &[[f32; 3]],
    blocks: &[Block],
    options: VarDctOptions,
) -> (Vec<usize>, Vec<f32>, Vec<[f32; 3]>) {
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    let mut total_coeffs = 0usize;
    offsets.push(0);
    for block in blocks {
        total_coeffs += block.kind.side().pow(2);
        offsets.push(total_coeffs);
    }

    let base_options = FrameOptions {
        chroma: options.chroma,
        gaborish: options.prefilter != 0,
        epf: options.epf,
        smooth_dc: options.smooth_dc,
    };
    let base_tables = Tables::new(base_options, &Matrices::new());
    let mut transforms = vec![0.0f32; 3 * total_coeffs];
    let mut dc_averages = vec![[0.0f32; 3]; grid.len()];

    let chunk_blocks = 64usize;
    let mut slices = Vec::with_capacity(blocks.len().div_ceil(chunk_blocks));
    let mut rem_transforms = transforms.as_mut_slice();
    let mut start = 0usize;
    while start < blocks.len() {
        let end = (start + chunk_blocks).min(blocks.len());
        let coeff_len = 3 * (offsets[end] - offsets[start]);
        let (t_chunk, t_rest) = rem_transforms.split_at_mut(coeff_len);
        rem_transforms = t_rest;
        slices.push((start, end, t_chunk));
        start = end;
    }

    let run_dct_chunk = |start: usize, end: usize, t_chunk: &mut [f32]| -> Vec<(usize, [f32; 3])> {
        let mut pixels_buf = [[0.0f32; 1024]; 3];
        let mut avg_buf = [[0.0f32; 16]; 3];
        let mut dc_out = Vec::with_capacity((end - start) * 4);
        let base_offset = offsets[start];
        for local_i in 0..(end - start) {
            let idx = start + local_i;
            let block = blocks[idx];
            let side = block.kind.side();
            let cells = block.kind.cells();
            let area = side * side;
            let mut pos = 0;
            for y in 0..side {
                let source_y = (block.y * 8 + y).min(height - 1);
                let row = &input[source_y * width..source_y * width + width];
                let bx = block.x * 8;
                if bx + side <= width {
                    for x in 0..side {
                        let color = row[bx + x];
                        pixels_buf[0][pos] = color[0];
                        pixels_buf[1][pos] = color[1];
                        pixels_buf[2][pos] = color[2];
                        pos += 1;
                    }
                } else {
                    for x in 0..side {
                        let color = row[(bx + x).min(width - 1)];
                        pixels_buf[0][pos] = color[0];
                        pixels_buf[1][pos] = color[1];
                        pixels_buf[2][pos] = color[2];
                        pos += 1;
                    }
                }
            }
            let local_base = 3 * (offsets[idx] - base_offset);
            for c in 0..3 {
                let dst = &mut t_chunk[local_base + c * area..local_base + (c + 1) * area];
                base_tables.forward_into(block.kind, &pixels_buf[c][..area], dst);
                base_tables.dc_samples_into(block.kind, dst, &mut avg_buf[c]);
            }
            for dy in 0..cells {
                for dx in 0..cells {
                    let at = dy * cells + dx;
                    let at_grid = (block.y + dy) * grid.width + block.x + dx;
                    dc_out.push((at_grid, [avg_buf[0][at], avg_buf[1][at], avg_buf[2][at]]));
                }
            }
        }
        dc_out
    };

    #[cfg(feature = "parallel")]
    let dc_chunks: Vec<Vec<(usize, [f32; 3])>> = if slices.len() > 1 {
        use rayon::prelude::*;
        slices
            .into_par_iter()
            .map(|(s, e, t)| run_dct_chunk(s, e, t))
            .collect()
    } else {
        slices
            .into_iter()
            .map(|(s, e, t)| run_dct_chunk(s, e, t))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let dc_chunks: Vec<Vec<(usize, [f32; 3])>> = slices
        .into_iter()
        .map(|(s, e, t)| run_dct_chunk(s, e, t))
        .collect();

    for chunk in dc_chunks {
        for (at_grid, avg) in chunk {
            dc_averages[at_grid] = avg;
        }
    }
    (offsets, transforms, dc_averages)
}

#[allow(clippy::too_many_arguments)]
fn rdo_block_rd(
    (width, height): (usize, usize),
    samples: &[[f32; 3]],
    bx: usize,
    by: usize,
    kind: Kind,
    qf: u16,
    ref_scale2: f32,
    ch_w2: [f32; 3],
    multiplier: f32,
    tables: &Tables,
    pixels_buf: &mut [[f32; 1024]; 3],
    coeff_buf: &mut [[f32; 1024]; 3],
) -> f32 {
    let side = kind.side();
    let low = kind.cells().pow(2);
    let area = side * side;
    let mut pos = 0;
    for y in 0..side {
        let sy = (by * 8 + y).min(height - 1);
        let row = &samples[sy * width..sy * width + width];
        let px0 = bx * 8;
        if px0 + side <= width {
            for x in 0..side {
                let c = row[px0 + x];
                pixels_buf[0][pos] = c[0];
                pixels_buf[1][pos] = c[1];
                pixels_buf[2][pos] = c[2];
                pos += 1;
            }
        } else {
            for x in 0..side {
                let c = row[(px0 + x).min(width - 1)];
                pixels_buf[0][pos] = c[0];
                pixels_buf[1][pos] = c[1];
                pixels_buf[2][pos] = c[2];
                pos += 1;
            }
        }
    }
    for c in 0..3 {
        tables.forward_into(kind, &pixels_buf[c][..area], &mut coeff_buf[c][..area]);
    }
    let ac_scale = multiplier * f32::from(qf);
    let weights = tables.weights(kind);
    let scan = tables.order(kind);
    let w0 = &weights[0];
    let w1 = &weights[1];
    let w2 = &weights[2];
    let mut sse = [0.0f32; 3];
    let mut nz = [0usize; 3];
    let mut last_nz = [low; 3];
    let mut mag_bits = [0.0f32; 3];

    for (pos_idx, &k) in scan.iter().enumerate().skip(low) {
        let s1 = w1[k] * ac_scale;
        let q1 = quantize(coeff_buf[1][k] * s1, 1);
        let y_rec = if q1 == 0 {
            0.0
        } else {
            nz[1] += 1;
            last_nz[1] = pos_idx;
            let a = q1.unsigned_abs();
            mag_bits[1] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q1, 1) / s1
        };
        let e1 = coeff_buf[1][k] - y_rec;
        sse[1] += e1 * e1;

        let s0 = w0[k] * ac_scale;
        let q0 = quantize(coeff_buf[0][k] * s0, 0);
        let x_rec = if q0 == 0 {
            0.0
        } else {
            nz[0] += 1;
            last_nz[0] = pos_idx;
            let a = q0.unsigned_abs();
            mag_bits[0] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q0, 0) / s0
        };
        let e0 = coeff_buf[0][k] - x_rec;
        sse[0] += e0 * e0;

        let s2 = w2[k] * ac_scale;
        let b_res = coeff_buf[2][k] - y_rec;
        let q2 = quantize(b_res * s2, 2);
        let b_rec = if q2 == 0 {
            0.0
        } else {
            nz[2] += 1;
            last_nz[2] = pos_idx;
            let a = q2.unsigned_abs();
            mag_bits[2] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q2, 2) / s2
        };
        let e2 = b_res - b_rec;
        sse[2] += e2 * e2;
    }

    let mut bits = 3.5f32; // Strategy + quant metadata overhead per block.
    for c in 0..3 {
        if nz[c] > 0 {
            let span = (last_nz[c] - low + 1).saturating_sub(nz[c]);
            bits += 2.0 + 0.5 * (nz[c] as f32).log2() + mag_bits[c] + 0.50 * span as f32;
        } else {
            bits += 0.65;
        }
    }
    let dist = (area as f32)
        * ref_scale2
        * (ch_w2[0] * sse[0] + ch_w2[1] * sse[1] + ch_w2[2] * sse[2]);
    dist + 0.08 * bits
}

#[allow(clippy::too_many_arguments)]
fn rdo_partition(
    grid: Grid,
    (width, height): (usize, usize),
    samples: &[[f32; 3]],
    cell_var: &[f32],
    eff_precision: f32,
    multiplier: f32,
    tables: &Tables,
    options: VarDctOptions,
) -> (Vec<Block>, Vec<usize>) {
    if options.merge_tolerance == 0 || options.max_transform <= 8 {
        return partition_dct8(grid);
    }
    let cx = 1.25f32.powi(i32::from(options.chroma[0]) - 2);
    let cb = 1.25f32.powi(i32::from(options.chroma[1]) - 2);
    let ch_w2 = [
        (1800.0 * cx).powi(2),
        380.0f32.powi(2),
        (180.0 * cb).powi(2),
    ];
    let sb_w = grid.width.div_ceil(4);
    let sb_h = grid.height.div_ceil(4);
    let sb_count = sb_w * sb_h;

    let eval_superblock = |sb_idx: usize| -> Vec<Block> {
        let sbx = (sb_idx % sb_w) * 4;
        let sby = (sb_idx / sb_w) * 4;
        let mut pixels_buf = [[0.0f32; 1024]; 3];
        let mut coeff_buf = [[0.0f32; 1024]; 3];
        let mut chosen_16: [Vec<Block>; 4] = std::array::from_fn(|_| Vec::new());
        let mut cost_16 = [0.0f32; 4];
        let mut all_dct16 = true;
        let full_32 = options.max_transform >= 32
            && sbx + 4 <= grid.width
            && sby + 4 <= grid.height;

        // Evaluate four 16x16 quadrants inside this 32x32 superblock.
        for qy in 0..2 {
            for qx in 0..2 {
                let bx0 = sbx + qx * 2;
                let by0 = sby + qy * 2;
                let qi = qy * 2 + qx;
                if bx0 >= grid.width || by0 >= grid.height {
                    all_dct16 = false;
                    continue;
                }
                let full_16 = bx0 + 2 <= grid.width && by0 + 2 <= grid.height;
                if !full_16 {
                    all_dct16 = false;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let cx = bx0 + dx;
                            let cy = by0 + dy;
                            if cx < grid.width && cy < grid.height {
                                chosen_16[qi].push(Block {
                                    x: cx,
                                    y: cy,
                                    kind: Kind::Dct8,
                                });
                            }
                        }
                    }
                    continue;
                }
                let blk16 = Block {
                    x: bx0,
                    y: by0,
                    kind: Kind::Dct16,
                };
                let mut min_v = f32::INFINITY;
                let mut max_v = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let v = cell_var[(by0 + dy) * grid.width + (bx0 + dx)];
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
                // Only merge spatially homogeneous, non-busy 16x16 regions so per-8x8-cell
                // spatial AQ is preserved across mixed smooth/textured boundaries.
                let homogeneous_16 = max_v <= 2.4 * (min_v + 0.0004) && max_v <= 0.012;
                if !homogeneous_16 {
                    all_dct16 = false;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            chosen_16[qi].push(Block {
                                x: bx0 + dx,
                                y: by0 + dy,
                                kind: Kind::Dct8,
                            });
                        }
                    }
                    continue;
                }
                let var16 = block_variance(cell_var, grid.width, blk16);
                let qf16 = block_precision_from_variance(var16, Kind::Dct16, eff_precision, options);
                let ref_scale2 = (multiplier * f32::from(qf16)).powi(2) / 64.0;

                let mut cost_4x8 = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let cx = bx0 + dx;
                        let cy = by0 + dy;
                        let qf8 = block_precision_from_variance(
                            cell_var[cy * grid.width + cx],
                            Kind::Dct8,
                            eff_precision,
                            options,
                        );
                        cost_4x8 += rdo_block_rd(
                            (width, height),
                            samples,
                            cx,
                            cy,
                            Kind::Dct8,
                            qf8,
                            ref_scale2,
                            ch_w2,
                            multiplier,
                            tables,
                            &mut pixels_buf,
                            &mut coeff_buf,
                        );
                    }
                }
                let c16 = rdo_block_rd(
                    (width, height),
                    samples,
                    bx0,
                    by0,
                    Kind::Dct16,
                    qf16,
                    ref_scale2,
                    ch_w2,
                    multiplier,
                    tables,
                    &mut pixels_buf,
                    &mut coeff_buf,
                );
                // Require a meaningful RD margin to cover strategy map & order overhead.
                if c16 + 0.40 < cost_4x8 {
                    chosen_16[qi].push(blk16);
                    cost_16[qi] = c16;
                } else {
                    all_dct16 = false;
                    cost_16[qi] = cost_4x8;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            chosen_16[qi].push(Block {
                                x: bx0 + dx,
                                y: by0 + dy,
                                kind: Kind::Dct8,
                            });
                        }
                    }
                }
            }
        }

        if full_32 && all_dct16 {
            let mut min_v32 = f32::INFINITY;
            let mut max_v32 = 0.0f32;
            for dy in 0..4 {
                for dx in 0..4 {
                    let v = cell_var[(sby + dy) * grid.width + (sbx + dx)];
                    min_v32 = min_v32.min(v);
                    max_v32 = max_v32.max(v);
                }
            }
            if max_v32 <= 2.2 * (min_v32 + 0.0003) && max_v32 <= 0.0045 {
                let blk32 = Block {
                    x: sbx,
                    y: sby,
                    kind: Kind::Dct32,
                };
                let var32 = block_variance(cell_var, grid.width, blk32);
                let qf32 =
                    block_precision_from_variance(var32, Kind::Dct32, eff_precision, options);
                let ref_scale2 = (multiplier * f32::from(qf32)).powi(2) / 64.0;
                // Re-score the 4 DCT16 children with the same ref_scale2 for exact comparison.
                let mut sum_16 = 0.0f32;
                for qy in 0..2 {
                    for qx in 0..2 {
                        let bx0 = sbx + qx * 2;
                        let by0 = sby + qy * 2;
                        let b16 = Block {
                            x: bx0,
                            y: by0,
                            kind: Kind::Dct16,
                        };
                        let qf16 = block_precision_from_variance(
                            block_variance(cell_var, grid.width, b16),
                            Kind::Dct16,
                            eff_precision,
                            options,
                        );
                        sum_16 += rdo_block_rd(
                            (width, height),
                            samples,
                            bx0,
                            by0,
                            Kind::Dct16,
                            qf16,
                            ref_scale2,
                            ch_w2,
                            multiplier,
                            tables,
                            &mut pixels_buf,
                            &mut coeff_buf,
                        );
                    }
                }
                let c32 = rdo_block_rd(
                    (width, height),
                    samples,
                    sbx,
                    sby,
                    Kind::Dct32,
                    qf32,
                    ref_scale2,
                    ch_w2,
                    multiplier,
                    tables,
                    &mut pixels_buf,
                    &mut coeff_buf,
                );
                if c32 + 0.60 < sum_16 {
                    return vec![blk32];
                }
            }
        }
        chosen_16.into_iter().flatten().collect()
    };

    #[cfg(feature = "parallel")]
    let sb_blocks: Vec<Vec<Block>> = if sb_count > 4 {
        use rayon::prelude::*;
        (0..sb_count).into_par_iter().map(eval_superblock).collect()
    } else {
        (0..sb_count).map(eval_superblock).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let sb_blocks: Vec<Vec<Block>> = (0..sb_count).map(eval_superblock).collect();

    // Place chosen block kinds at their top-left grid cell, then emit in strict raster order.
    let mut top_left: Vec<Option<Kind>> = vec![None; grid.len()];
    let mut cells_16 = 0usize;
    let mut cells_32 = 0usize;
    for list in sb_blocks {
        for block in list {
            match block.kind {
                Kind::Dct16 => cells_16 += 4,
                Kind::Dct32 => cells_32 += 16,
                Kind::Dct8 => {}
            }
            top_left[block.y * grid.width + block.x] = Some(block.kind);
        }
    }
    let large_cells = cells_16 + cells_32;
    // If very few blocks merged into DCT16/32, keep pure DCT8 to avoid strategy/context overhead.
    if large_cells * 16 < grid.len() {
        return partition_dct8(grid);
    }
    // If very few blocks used DCT32, demote them to 4xDCT16 to avoid extra matrix/order headers.
    if cells_32 > 0 && cells_32 * 24 < grid.len() {
        for y in (0..grid.height).step_by(4) {
            for x in (0..grid.width).step_by(4) {
                if top_left[y * grid.width + x] == Some(Kind::Dct32) {
                    for dy in [0, 2] {
                        for dx in [0, 2] {
                            top_left[(y + dy) * grid.width + (x + dx)] = Some(Kind::Dct16);
                        }
                    }
                }
            }
        }
    }
    let mut locations = vec![usize::MAX; grid.len()];
    let mut blocks = Vec::with_capacity(grid.len());
    for y in 0..grid.height {
        for x in 0..grid.width {
            if locations[y * grid.width + x] != usize::MAX {
                continue;
            }
            let kind = top_left[y * grid.width + x].unwrap_or(Kind::Dct8);
            let cells = kind.cells();
            for row in y..y + cells {
                let from = row * grid.width + x;
                locations[from..][..cells].fill(blocks.len());
            }
            blocks.push(Block { x, y, kind });
        }
    }
    (blocks, locations)
}

fn compute_cell_variance(
    samples: &[[f32; 3]],
    (width, height): (usize, usize),
    grid: Grid,
) -> Vec<f32> {
    let mut raw = vec![0.0f32; grid.len()];
    for by in 0..grid.height {
        for bx in 0..grid.width {
            let mut sum = [0.0f32; 3];
            let mut sum2 = [0.0f32; 3];
            for dy in 0..8 {
                let py = (by * 8 + dy).min(height - 1);
                let row = &samples[py * width..py * width + width];
                for dx in 0..8 {
                    let px = (bx * 8 + dx).min(width - 1);
                    let c = row[px];
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    sum2[0] += c[0] * c[0];
                    sum2[1] += c[1] * c[1];
                    sum2[2] += c[2] * c[2];
                }
            }
            let mx = sum[0] * (1.0 / 64.0);
            let my = sum[1] * (1.0 / 64.0);
            let mb = sum[2] * (1.0 / 64.0);
            let vx = (sum2[0] * (1.0 / 64.0) - mx * mx).max(0.0);
            let vy = (sum2[1] * (1.0 / 64.0) - my * my).max(0.0);
            let vb = (sum2[2] * (1.0 / 64.0) - mb * mb).max(0.0);
            // Combine luma variance with perceptually weighted chroma variance, and gently
            // lower effective variance in shadows where XYB's sRGB slope (dsRGB/dY) is steeper.
            let dark_scale = 1.0 - 0.18 * ((0.24 - my).max(0.0) / 0.24);
            raw[by * grid.width + bx] = (vy + 1.8 * vx + 0.18 * vb) * dark_scale;
        }
    }
    // Mild spatial smoothing in log-variance space for smooth raw_quant_field transitions.
    const C0: f32 = 0.0005;
    let logs: Vec<f32> = raw.iter().map(|&v| (v + C0).ln()).collect();
    let mut out = vec![0.0f32; grid.len()];
    for by in 0..grid.height {
        let y0 = by.saturating_sub(1);
        let y2 = (by + 1).min(grid.height - 1);
        for bx in 0..grid.width {
            let x0 = bx.saturating_sub(1);
            let x2 = (bx + 1).min(grid.width - 1);
            let c = logs[by * grid.width + bx];
            let avg4 = 0.25
                * (logs[by * grid.width + x0]
                    + logs[by * grid.width + x2]
                    + logs[y0 * grid.width + bx]
                    + logs[y2 * grid.width + bx]);
            out[by * grid.width + bx] = ((0.80 * c + 0.20 * avg4).exp() - C0).max(0.0);
        }
    }
    out
}

#[inline]
fn block_variance(cell_var: &[f32], stride: usize, block: Block) -> f32 {
    let cells = block.kind.cells();
    if cells == 1 {
        return cell_var[block.y * stride + block.x];
    }
    let mut sum = 0.0f32;
    let mut min_v = f32::INFINITY;
    for dy in 0..cells {
        for dx in 0..cells {
            let v = cell_var[(block.y + dy) * stride + block.x + dx];
            sum += v;
            min_v = min_v.min(v);
        }
    }
    let mean = sum / (cells * cells) as f32;
    0.70 * mean + 0.30 * min_v
}

#[inline]
fn block_precision_from_variance(
    var: f32,
    kind: Kind,
    eff_precision: f32,
    options: VarDctOptions,
) -> u16 {
    let size_scale = if kind == Kind::Dct8 {
        1.0
    } else {
        f32::from(options.large_precision) * 0.01
    };
    if options.texture == 0 {
        return (eff_precision * size_scale).round().clamp(1.0, 256.0) as u16;
    }
    // Optimal SSIM variance AQ: qf ~ ((REF_VAR + C0) / (var + C0))^alpha.
    // Negative options.texture boosts smooth blocks and coarsens high-variance textures.
    const C0: f32 = 0.0005;
    const REF_VAR: f32 = 0.0035;
    let alpha = -f32::from(options.texture) * 0.008; // texture = -50 -> alpha = 0.40
    let aq_scale = ((REF_VAR + C0) / (var + C0))
        .powf(alpha)
        .clamp(0.45, 1.65);
    let raw = (eff_precision * size_scale * aq_scale)
        .round()
        .clamp(1.0, 256.0) as u16;
    let step = (eff_precision as u16 / 12).clamp(1, 4);
    if step <= 1 {
        raw
    } else {
        (((raw + step / 2) / step) * step).clamp(1, 256)
    }
}

fn chroma_map(
    (columns, rows): (usize, usize),
    blocks: &[Block],
    offsets: &[usize],
    transforms: &[f32],
    tables: &Tables,
    enabled: bool,
) -> Vec<[i16; 2]> {
    let mut correlations = vec![[0; 2]; columns * rows];
    if !enabled {
        return correlations;
    }
    let tile_count = correlations.len();
    let accumulate_range = |range: std::ops::Range<usize>| -> Vec<[f32; 4]> {
        let mut sums = vec![[0.0f32; 4]; tile_count];
        for idx in range {
            let block = blocks[idx];
            let area = block.kind.side().pow(2);
            let base = 3 * offsets[idx];
            let t0 = &transforms[base..base + area];
            let t1 = &transforms[base + area..base + 2 * area];
            let t2 = &transforms[base + 2 * area..base + 3 * area];
            let weights = tables.weights(block.kind);
            let w0 = &weights[0];
            let w2 = &weights[2];
            let tile = (block.y / 8) * columns + block.x / 8;
            let statistics = &mut sums[tile];
            for &k in &tables.order(block.kind)[block.kind.cells().pow(2)..] {
                let y = t1[k];
                let wx2 = w0[k] * w0[k];
                let wb2 = w2[k] * w2[k];
                statistics[0] += wx2 * y * y;
                statistics[1] += wx2 * y * t0[k];
                statistics[2] += wb2 * y * y;
                statistics[3] += wb2 * y * (t2[k] - y);
            }
        }
        sums
    };

    #[cfg(feature = "parallel")]
    let sums = if blocks.len() >= 1024 {
        use rayon::prelude::*;
        let chunk = (blocks.len() / rayon::current_num_threads().max(1)).max(256);
        let parts: Vec<Vec<[f32; 4]>> = (0..blocks.len())
            .step_by(chunk)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|start| accumulate_range(start..(start + chunk).min(blocks.len())))
            .collect();
        let mut total = vec![[0.0f32; 4]; tile_count];
        for part in parts {
            for (dst, src) in total.iter_mut().zip(part) {
                for c in 0..4 {
                    dst[c] += src[c];
                }
            }
        }
        total
    } else {
        accumulate_range(0..blocks.len())
    };
    #[cfg(not(feature = "parallel"))]
    let sums = accumulate_range(0..blocks.len());

    // Regularize strongly in weighted-energy space so noisy tiles stay near zero
    // without amplifying Y quantization error into X/B.
    for (correlation, [ex, yx, eb, yb]) in correlations.iter_mut().zip(sums) {
        let cx = (yx * DEFAULT_COLOR_FACTOR / (ex + 1_500_000.0))
            .round()
            .clamp(-48.0, 48.0) as i16;
        let cb = (yb * DEFAULT_COLOR_FACTOR / (eb + 40_000.0))
            .round()
            .clamp(-48.0, 48.0) as i16;
        *correlation = [
            if cx.abs() <= 1 { 0 } else { cx },
            if cb.abs() <= 1 { 0 } else { cb },
        ];
    }
    correlations
}

struct BlockContextLayout {
    count: usize,
    qf_thresholds: Vec<u16>,
    ctx: [[[usize; 3]; 3]; BAND_COUNT],
}

impl BlockContextLayout {
    fn from_blocks(blocks: &[Block], quant: &[u16]) -> Self {
        let mut used = [false; 3];
        for block in blocks {
            used[block.kind as usize] = true;
        }
        let kind_count = used.iter().filter(|&&u| u).count();

        // Split AC contexts by raw_quant_field quantiles when AQ spans a meaningful range.
        // For single-kind DCT8 frames, use 3 qf buckets (smooth/mid/busy) on luma and 2 on chroma.
        // For multi-size frames (including DCT8+DCT16+DCT32), share one large-transform context
        // pair between DCT16 and DCT32 so qf_thresholds stay active within <= 8 contexts.
        let has_large = used[1] || used[2];
        let mut qf_thresholds = Vec::new();
        if blocks.len() >= 256 {
            let mut sorted_q = quant.to_vec();
            sorted_q.sort_unstable();
            let n = sorted_q.len();
            if kind_count == 1 {
                let t1 = sorted_q[n / 3];
                let t2 = sorted_q[2 * n / 3];
                if t2 >= t1 + 3 && t1 >= 1 && t2 < 256 {
                    qf_thresholds.push(t1);
                    qf_thresholds.push(t2);
                } else {
                    let lo = sorted_q[n / 5];
                    let med = sorted_q[n / 2];
                    let hi = sorted_q[n * 4 / 5];
                    if hi >= lo + 3 && med >= 1 && med < 256 {
                        qf_thresholds.push(med);
                    }
                }
            } else {
                let lo = sorted_q[n / 5];
                let med = sorted_q[n / 2];
                let hi = sorted_q[n * 4 / 5];
                if hi >= lo + 3 && med >= 1 && med < 256 {
                    qf_thresholds.push(med);
                }
            }
        }
        let qf_buckets = qf_thresholds.len() + 1;

        let mut ctx = [[[0; 3]; 3]; BAND_COUNT];
        let mut next = 0usize;
        // Luma (class 0): dedicated contexts per (DCT8 vs large, qf_bucket).
        if used[0] {
            for qb in 0..qf_buckets {
                ctx[0][0][qb] = next;
                next += 1;
            }
        }
        if has_large {
            for qb in 0..qf_buckets {
                let id = next;
                next += 1;
                if used[1] {
                    ctx[0][1][qb] = id;
                }
                if used[2] {
                    ctx[0][2][qb] = id;
                }
            }
        }
        // Chroma (classes 1 and 2): for single-kind with 3 qf buckets, split low vs high qf (2 ctx each).
        for class in 1..BAND_COUNT {
            if kind_count == 1 && qf_buckets == 3 && used[0] {
                let lo_id = next;
                let hi_id = next + 1;
                next += 2;
                ctx[class][0][0] = lo_id;
                ctx[class][0][1] = lo_id;
                ctx[class][0][2] = hi_id;
            } else {
                if used[0] {
                    let id = next;
                    next += 1;
                    for qb in 0..qf_buckets {
                        ctx[class][0][qb] = id;
                    }
                }
                if has_large {
                    let id = next;
                    next += 1;
                    for qb in 0..qf_buckets {
                        if used[1] {
                            ctx[class][1][qb] = id;
                        }
                        if used[2] {
                            ctx[class][2][qb] = id;
                        }
                    }
                }
            }
        }
        if next > 8 {
            return Self::without_qf(used);
        }
        Self {
            count: next.max(1),
            qf_thresholds,
            ctx,
        }
    }

    fn without_qf(used: [bool; 3]) -> Self {
        let mut ctx = [[[0; 3]; 3]; BAND_COUNT];
        let mut next = 0usize;
        for k in 0..3 {
            if used[k] {
                ctx[0][k] = [next; 3];
                next += 1;
            }
        }
        for class in 1..BAND_COUNT {
            if used[0] {
                ctx[class][0] = [next; 3];
                next += 1;
            }
            if used[1] || used[2] {
                let id = next;
                next += 1;
                if used[1] {
                    ctx[class][1] = [id; 3];
                }
                if used[2] {
                    ctx[class][2] = [id; 3];
                }
            }
        }
        Self {
            count: next.max(1),
            qf_thresholds: Vec::new(),
            ctx,
        }
    }

    #[inline]
    fn at(&self, class: usize, kind: Kind, qf: u16) -> usize {
        let mut qb = 0usize;
        for &t in &self.qf_thresholds {
            qb += usize::from(qf > t);
        }
        self.ctx[class][kind as usize][qb]
    }

    #[inline]
    fn ac_contexts(&self) -> usize {
        self.count * (37 + 458)
    }

    fn write(&self, out: &mut BitWriter) {
        out.put(0, 1); // Explicit block context map.
        out.put(0, 12); // No DC thresholds (3 x 4 bits).
        out.put(self.qf_thresholds.len() as u16, 4);
        for &t in &self.qf_thresholds {
            let v = t - 1;
            if v < 4 {
                out.put(0, 2);
                out.put(v, 2);
            } else if v < 12 {
                out.put(1, 2);
                out.put(v - 4, 3);
            } else if v < 44 {
                out.put(2, 2);
                out.put(v - 12, 5);
            } else {
                out.put(3, 2);
                out.put(v - 44, 8);
            }
        }
        out.put(1, 1); // Simple context map (count <= 8).
        let bits = if self.count <= 1 {
            0
        } else {
            (self.count - 1).ilog2() as u8 + 1
        };
        out.put(u16::from(bits), 2);
        let qf_buckets = self.qf_thresholds.len() + 1;
        for class in 0..BAND_COUNT {
            for order in 0..ORDER_COUNT {
                for qb in 0..qf_buckets {
                    let entry = match order {
                        0 => self.ctx[class][0][qb],
                        2 => self.ctx[class][1][qb],
                        3 => self.ctx[class][2][qb],
                        _ => 0,
                    };
                    out.put(entry as u16, bits);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rdoq_group(
    grid: Grid,
    group: usize,
    tiles: (usize, usize),
    blocks: &[Block],
    locations: &[usize],
    offsets: &[usize],
    transforms: &[f32],
    quant: &[u16],
    correlation: &[[i16; 2]],
    multiplier: f32,
    tables: &Tables,
    order: &Orders,
    bc_layout: &BlockContextLayout,
    bit_costs: &model::BitCosts,
) -> Vec<(usize, Vec<i16>)> {
    let region = grid.group(group);
    let mut nonzeros = vec![[0; BAND_COUNT]; region.width * region.height];
    let mut out = Vec::new();
    let mut raw = [0.0f32; 1024];
    let mut q_scan = [0i16; 1024];
    let mut nz_pos = Vec::with_capacity(1024);

    for by in 0..region.height {
        for bx in 0..region.width {
            let (ax, ay) = (region.x + bx, region.y + by);
            let block_idx = locations[ay * grid.width + ax];
            let block = blocks[block_idx];
            if block.x != ax || block.y != ay {
                continue;
            }
            let kind = block.kind;
            let side = kind.side();
            let cells = kind.cells();
            let low = cells * cells;
            let area = side * side;
            let tile = (block.y / 8) * tiles.0 + block.x / 8;
            let color = correlation[tile];
            let from_y = [
                f32::from(color[0]) / DEFAULT_COLOR_FACTOR,
                0.0,
                1.0 + f32::from(color[1]) / DEFAULT_COLOR_FACTOR,
            ];
            let ac_scale = multiplier * f32::from(quant[block_idx]);
            let weights = tables.weights(kind);
            let t_base = 3 * offsets[block_idx];
            let mut block_q = vec![0i16; 3 * area];

            for (class, channel) in LUMA_FIRST.into_iter().enumerate() {
                let scan = order.order(kind, channel);
                let w_c = &weights[channel];
                let w1 = &weights[1];
                let t_c = &transforms[t_base + channel * area..t_base + (channel + 1) * area];
                let bc = bc_layout.at(class, kind, quant[block_idx]);
                let prediction = predict_count(&nonzeros, region.width, bx, by, channel);
                let count_ctx = count_context(bc_layout.count, bc, prediction);
                let lambda = [0.080f32, 0.076, 0.080][channel];
                let init_thresh = [0.55f32, 0.52, 0.55][channel];

                // Compute scaled raw coefficients and initial candidates.
                let mut nz = 0usize;
                for pos in low..area {
                    let at = scan[pos];
                    let val = if channel == 1 {
                        t_c[at] * (w_c[at] * ac_scale)
                    } else {
                        let y_q = block_q[area + at];
                        let y_rec = if y_q == 0 {
                            0.0
                        } else {
                            dequantize(y_q, 1) / (w1[at] * ac_scale)
                        };
                        (t_c[at] - y_rec * from_y[channel]) * (w_c[at] * ac_scale)
                    };
                    raw[pos] = val;
                    let mag = val.abs();
                    let q = if mag < init_thresh {
                        0
                    } else {
                        (mag.round().clamp(1.0, 32767.0) * val.signum()) as i16
                    };
                    q_scan[pos] = q;
                    nz += usize::from(q != 0);
                }

                // Step 1: full RDOQ interior level refinement (including |q| >= 2 on all channels
                // and exact next-token prev-flag delta when dropping interior ±1s).
                if nz > 0 {
                    let mut left = nz;
                    let mut prev = usize::from(left <= area / 16);
                    for pos in low..area {
                        if left == 0 {
                            break;
                        }
                        let q = q_scan[pos];
                        if q != 0 {
                            let ac_ctx = ac_context(bc_layout.count, bc, pos, left, prev, low);
                            let r = raw[pos];
                            let cur_err = dequantize(q, channel) - r;
                            let cur_cost = cur_err * cur_err
                                + lambda * bit_costs.token_bits(ac_ctx, pack_signed(q));
                            if q.abs() >= 2 {
                                let alt = q - q.signum();
                                let alt_err = dequantize(alt, channel) - r;
                                let alt_cost = alt_err * alt_err
                                    + lambda * bit_costs.token_bits(ac_ctx, pack_signed(alt));
                                if alt_cost < cur_cost {
                                    q_scan[pos] = alt;
                                }
                                prev = 1;
                                left -= 1;
                            } else if left > 1 {
                                let next_delta = if pos + 1 < area {
                                    let next_tok = pack_signed(q_scan[pos + 1]);
                                    let ctx_keep =
                                        ac_context(bc_layout.count, bc, pos + 1, left - 1, 1, low);
                                    let ctx_drop =
                                        ac_context(bc_layout.count, bc, pos + 1, left - 1, 0, low);
                                    bit_costs.token_bits(ctx_drop, next_tok)
                                        - bit_costs.token_bits(ctx_keep, next_tok)
                                } else {
                                    0.0
                                };
                                let ac_ctx_drop =
                                    ac_context(bc_layout.count, bc, pos, left - 1, prev, low);
                                let zero_cost = r * r
                                    + lambda
                                        * (bit_costs.token_bits(ac_ctx_drop, 0)
                                            + next_delta
                                            + bit_costs.token_bits(count_ctx, (nz - 1) as u16)
                                            - bit_costs.token_bits(count_ctx, nz as u16));
                                if zero_cost < cur_cost {
                                    q_scan[pos] = 0;
                                    nz -= 1;
                                    left -= 1;
                                    prev = 0;
                                } else {
                                    prev = 1;
                                    left -= 1;
                                }
                            } else {
                                prev = 1;
                                left -= 1;
                            }
                        } else {
                            prev = 0;
                        }
                    }
                }

                // Step 2: exact backward trailing-zero truncation.
                if nz > 0 {
                    nz_pos.clear();
                    for pos in low..area {
                        if q_scan[pos] != 0 {
                            nz_pos.push(pos);
                        }
                    }
                    let mut cum_delta = 0.0f32;
                    let mut best_delta = 0.0f32;
                    let mut best_drop = 0usize;
                    for drop in 1..=nz {
                        let m = nz - drop + 1;
                        let pos_last = nz_pos[m - 1];
                        let prev_nz = if m > 1 { nz_pos[m - 2] } else { low - 1 };
                        let r = raw[pos_last];
                        let err = dequantize(q_scan[pos_last], channel) - r;
                        let delta_d = r * r - err * err;

                        let mut saved_bits = bit_costs.token_bits(count_ctx, m as u16)
                            - bit_costs.token_bits(count_ctx, (m - 1) as u16);
                        let start_prev = usize::from(prev_nz >= low || m <= area / 16);
                        for z in (prev_nz + 1)..pos_last {
                            let p_flag = if z == prev_nz + 1 { start_prev } else { 0 };
                            let ctx = ac_context(bc_layout.count, bc, z, 1, p_flag, low);
                            saved_bits += bit_costs.token_bits(ctx, 0);
                        }
                        let p_last = if pos_last == prev_nz + 1 {
                            start_prev
                        } else {
                            0
                        };
                        let last_ctx = ac_context(bc_layout.count, bc, pos_last, 1, p_last, low);
                        saved_bits += bit_costs.token_bits(last_ctx, pack_signed(q_scan[pos_last]));

                        cum_delta += delta_d - lambda * saved_bits;
                        if cum_delta < best_delta {
                            best_delta = cum_delta;
                            best_drop = drop;
                        }
                    }
                    if best_drop > 0 {
                        for &pos in &nz_pos[nz - best_drop..] {
                            q_scan[pos] = 0;
                        }
                        nz -= best_drop;
                    }
                }

                store_count(
                    &mut nonzeros,
                    region.width,
                    bx,
                    by,
                    (cells, cells),
                    channel,
                    nz,
                );
                let dst = &mut block_q[channel * area..(channel + 1) * area];
                for pos in low..area {
                    dst[scan[pos]] = q_scan[pos];
                }
            }
            out.push((block_idx, block_q));
        }
    }
    out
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
