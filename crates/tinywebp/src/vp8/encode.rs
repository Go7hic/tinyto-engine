//! Native closed-loop encoding of 8-bit VP8 stills.

mod color;
mod entropy;
pub(super) mod repack;
mod search;

use super::{
    filter::{Filter, MacroblockFilter},
    pixels::{chroma_position, inverse, rgb, walsh, Plane, Yuv},
    Context, Quant, AC_QUANT, COEFF_DEFAULT, COEFF_UPDATE,
};
use crate::{alpha, riff, EncodeError, MAX_PIXELS};
use color::Source;
use entropy::{coefficients, Probabilities, Rate, Writer, COEFF_SIZE};
use search::{
    chroma_mode_path, large_mode_path, mode_path, plane_copy, plane_restore, small_mode_probs,
    Block, Search,
};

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
            chroma_weight: 200,
            filter_shape: 0,
            filter_sharpness: 1,
            refinement: 0,
            texture_bias: 0,
            mode_bias: 116,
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
    // Pass 1: fast seed with default probabilities and open-loop SNS segments.
    let (pass1, _) = codec.search(&COEFF_DEFAULT, None, codec.segmentation, None, false, 4, false)?;
    let probability = codec.rate.train(&codec.counts(&pass1, true), &COEFF_DEFAULT);
    let skip_prob = codec.effective_skip_prob(&pass1, &probability);
    drop(pass1);
    // Pass 2: full 4-segment closed-loop RDO-QP with trained token probabilities.
    let (pass2, _) = codec.search(&probability, skip_prob, codec.segmentation, None, true, 5, false)?;
    let probability = codec.rate.train(&codec.counts(&pass2, true), &COEFF_DEFAULT);
    let skip_prob = codec.effective_skip_prob(&pass2, &probability);
    let seg_probs = segment_probs_of(&pass2);
    // Pass 3: converged refinement around Pass 2 segments with pixel-domain polish.
    let (blocks, recon) = codec.search(
        &probability,
        skip_prob,
        seg_probs,
        Some(&pass2),
        true,
        5,
        true,
    )?;
    drop(pass2);
    let mut probability = codec.rate.train(&codec.counts(&blocks, true), &COEFF_DEFAULT);
    let final_skip = codec.effective_skip_prob(&blocks, &probability);
    if final_skip.is_none() && blocks.iter().any(Block::skip) {
        probability = codec.rate.train(&codec.counts(&blocks, false), &COEFF_DEFAULT);
    }
    let final_seg_probs = segment_probs_of(&blocks);
    let filter = codec.optimize_loop_filter(&blocks, &recon);
    let alpha = src
        .alpha
        .iter()
        .any(|&a| a != 255)
        .then(|| alpha::encode_vp8_alpha(&src.alpha, dims.0, dims.1));
    let bitstream = codec.encode(&blocks, &probability, final_skip, final_seg_probs, filter)?;
    Ok(container(width, height, alpha.as_deref(), &bitstream))
}

fn segment_probs_of(blocks: &[Block]) -> [u8; 3] {
    let mut counts = [0u32; 4];
    for b in blocks {
        counts[b.segment] += 1;
    }
    let proportion = |zero: u32, one: u32| {
        let total = zero + one;
        if total == 0 {
            255
        } else {
            ((256 * zero + total / 2) / total).clamp(1, 255) as u8
        }
    };
    [
        proportion(counts[0] + counts[1], counts[2] + counts[3]),
        proportion(counts[0], counts[1]),
        proportion(counts[2], counts[3]),
    ]
}

#[derive(Clone, Copy)]
struct LoopFilterConfig {
    simple: bool,
    sharpness: u8,
    levels: [u8; 4],
    b_mode_delta: i32,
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

    fn frame_lambda(&self) -> f32 {
        let avg_ac = if self.segmented && !self.segment.is_empty() {
            let sum: f32 = self
                .segment
                .iter()
                .map(|&s| AC_QUANT[usize::from(self.levels[s])] as f32)
                .sum();
            sum / self.segment.len() as f32
        } else {
            AC_QUANT[usize::from(self.levels[0])] as f32
        };
        (avg_ac * avg_ac) / 96.0 * f32::from(self.options.rate_bias) * 0.01
    }

    fn seg_bits(&self, seg_probs: [u8; 3], s: usize) -> f32 {
        let right = s >= 2;
        self.rate.bit(seg_probs[0], right)
            + self.rate.bit(seg_probs[1 + usize::from(right)], s % 2 == 1)
    }

    fn search(
        &self,
        probabilities: &Probabilities,
        skip_probability: Option<u8>,
        seg_probs: [u8; 3],
        prev_blocks: Option<&[Block]>,
        rdo_segment: bool,
        max_i4_modes: usize,
        polish: bool,
    ) -> Result<(Vec<Block>, Yuv), EncodeError> {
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
        let frame_lambda = self.frame_lambda();
        let quants: [Quant; 4] = std::array::from_fn(|s| self.quant(s));
        // Deduplicate identical quantizer levels so RDO-QP never evaluates duplicate QPs.
        let mut unique_segs = [0usize; 4];
        let mut n_unique = 0usize;
        for s in 0..4 {
            if !unique_segs[..n_unique]
                .iter()
                .any(|&u| self.levels[u] == self.levels[s])
            {
                unique_segs[n_unique] = s;
                n_unique += 1;
            }
        }
        let mode_bias = f32::from(self.options.mode_bias) * 0.01;
        let search_fast = Search {
            probabilities,
            rate: &self.rate,
            lambda: frame_lambda,
            deadzone: f32::from(self.options.deadzone) * 0.01,
            mode_bias,
            chroma_weight: f32::from(self.options.chroma_weight) * 0.01,
            skip_probability,
            max_i4_modes,
            polish: false,
        };
        let search_polish = Search {
            polish,
            max_i4_modes: if polish { 7 } else { max_i4_modes },
            ..search_fast
        };
        for row in 0..self.rows {
            let mut left = Context::default();
            for (col, above) in above.iter_mut().enumerate() {
                let idx = row * self.cols + col;
                let block = if self.segmented && rdo_segment && n_unique > 1 {
                    let mut cands = [0usize; 4];
                    let mut n_cands;
                    if let Some(prev) = prev_blocks {
                        let ps = prev[idx].segment;
                        n_cands = 0;
                        for &s in &unique_segs[..n_unique] {
                            if s.abs_diff(ps) <= 1 {
                                cands[n_cands] = s;
                                n_cands += 1;
                            }
                        }
                    } else {
                        cands[..n_unique].copy_from_slice(&unique_segs[..n_unique]);
                        n_cands = n_unique;
                    }
                    let mut best_cost = f32::INFINITY;
                    let mut best_seg = cands[0];
                    let mut best_block = None;
                    let mut best_y = [0u8; 256];
                    let mut best_u = [0u8; 64];
                    let mut best_v = [0u8; 64];
                    for &s in &cands[..n_cands] {
                        let (cand_block, mb_cost) = search_fast.choose(
                            self.source,
                            &self.weights,
                            &self.u_weights,
                            &self.v_weights,
                            [&mut y, &mut u, &mut v],
                            col * 16,
                            row * 16,
                            s,
                            quants[s],
                            above,
                            &left,
                        );
                        let cost = mb_cost + frame_lambda * mode_bias * self.seg_bits(seg_probs, s);
                        if cost < best_cost {
                            best_cost = cost;
                            best_seg = s;
                            best_block = Some(cand_block);
                            best_y = plane_copy(&y, col * 16, row * 16, 16);
                            best_u = plane_copy(&u, col * 8, row * 8, 8);
                            best_v = plane_copy(&v, col * 8, row * 8, 8);
                        }
                    }
                    if polish {
                        let (polished, _) = search_polish.choose(
                            self.source,
                            &self.weights,
                            &self.u_weights,
                            &self.v_weights,
                            [&mut y, &mut u, &mut v],
                            col * 16,
                            row * 16,
                            best_seg,
                            quants[best_seg],
                            above,
                            &left,
                        );
                        polished
                    } else {
                        plane_restore(&mut y, col * 16, row * 16, 16, &best_y);
                        plane_restore(&mut u, col * 8, row * 8, 8, &best_u);
                        plane_restore(&mut v, col * 8, row * 8, 8, &best_v);
                        best_block.unwrap()
                    }
                } else {
                    let segment = if self.segmented { self.segment[idx] } else { 0 };
                    let (b, _) = search_polish.choose(
                        self.source,
                        &self.weights,
                        &self.u_weights,
                        &self.v_weights,
                        [&mut y, &mut u, &mut v],
                        col * 16,
                        row * 16,
                        segment,
                        quants[segment],
                        above,
                        &left,
                    );
                    b
                };
                modes(&block, above, &mut left, |_, _| {});
                residuals(&block, true, above, &mut left, |_, _| {}, |_, _| {});
                blocks.push(block);
            }
        }
        Ok((
            blocks,
            Yuv {
                width: self.source.width,
                height: self.source.height,
                y,
                u,
                v,
            },
        ))
    }

    /// Only enable `mb_no_skip_coeff` when signaling skip saves total frame bits.
    fn effective_skip_prob(&self, blocks: &[Block], probabilities: &Probabilities) -> Option<u8> {
        let p = skip_probability_of(blocks)?;
        let n = blocks.len();
        let skip_count = blocks.iter().filter(|b| b.skip()).count();
        let skip_overhead = 8.0
            + (n - skip_count) as f32 * self.rate.bit(p, false)
            + skip_count as f32 * self.rate.bit(p, true);
        // Compute exact EOB bits saved for skipped blocks if encoded without skip flag.
        let mut eob_saved = 0.0f32;
        let mut above: Vec<_> = (0..self.cols).map(|_| Context::default()).collect();
        for row in blocks.chunks_exact(self.cols) {
            let mut left = Context::default();
            for (block, above) in row.iter().zip(&mut above) {
                if block.skip() {
                    let separate_dc = block.y_mode.is_some();
                    if separate_dc {
                        let ctx = usize::from(above.y_dc) + usize::from(left.y_dc);
                        eob_saved += self
                            .rate
                            .block(&block.y_dc, 1, 0, ctx, probabilities);
                        above.y_dc = false;
                        left.y_dc = false;
                    }
                    let luma = if separate_dc { 0 } else { 3 };
                    let mut offset = 0;
                    for (begin, side, kind, first) in [
                        (0, 4, luma, usize::from(separate_dc)),
                        (4, 2, 2, 0),
                        (6, 2, 2, 0),
                    ] {
                        for r in 0..side {
                            for c in 0..side {
                                let ctx = usize::from(above.nz[begin + c])
                                    + usize::from(left.nz[begin + r]);
                                eob_saved += self.rate.block(
                                    &block.levels[offset],
                                    kind,
                                    first,
                                    ctx,
                                    probabilities,
                                );
                                above.nz[begin + c] = false;
                                left.nz[begin + r] = false;
                                offset += 1;
                            }
                        }
                    }
                } else {
                    residuals(block, true, above, &mut left, |_, _| {}, |_, _| {});
                }
            }
        }
        (eob_saved > skip_overhead).then_some(p)
    }

    fn rgb_ssim_mse_error(
        &self,
        frame: &Yuv,
        src_stats: &[([f32; 3], [f32; 3])],
        ssim_scale: f64,
    ) -> f64 {
        let w = self.source.width;
        let h = self.source.height;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let bw = w / 8;
        let bh = h / 8;
        let mut sse_rgb = 0.0f64;
        let mut ssim_loss = 0.0f64;
        const C1: f32 = 6.5025;
        const C2: f32 = 58.5225;
        for by in 0..bh {
            let y0 = by * 8;
            for bx in 0..bw {
                let x0 = bx * 8;
                let mut sum_r = [0.0f32; 3];
                let mut sum_r2 = [0.0f32; 3];
                let mut sum_sr = [0.0f32; 3];
                let mut blk_sse = 0.0f32;
                for dy in 0..8 {
                    let y = y0 + dy;
                    let (cy, ny) = chroma_position(y, ch);
                    let u_row0 = &frame.u.pixels[cy * frame.u.stride..];
                    let u_row1 = &frame.u.pixels[ny * frame.u.stride..];
                    let v_row0 = &frame.v.pixels[cy * frame.v.stride..];
                    let v_row1 = &frame.v.pixels[ny * frame.v.stride..];
                    let y_row = &frame.y.pixels[y * frame.y.stride + x0..][..8];
                    let s_row = &self.source.rgb[y * w + x0..][..8];
                    for dx in 0..8 {
                        let x = x0 + dx;
                        let (cx, nx) = chroma_position(x, cw);
                        let u_up = (9 * i32::from(u_row0[cx])
                            + 3 * i32::from(u_row0[nx])
                            + 3 * i32::from(u_row1[cx])
                            + i32::from(u_row1[nx])
                            + 8)
                            >> 4;
                        let v_up = (9 * i32::from(v_row0[cx])
                            + 3 * i32::from(v_row0[nx])
                            + 3 * i32::from(v_row1[cx])
                            + i32::from(v_row1[nx])
                            + 8)
                            >> 4;
                        let rec = rgb(i32::from(y_row[dx]), u_up, v_up);
                        let src = s_row[dx];
                        for c in 0..3 {
                            let s = f32::from(src[c]);
                            let r = f32::from(rec[c]);
                            let d = s - r;
                            blk_sse += d * d;
                            sum_r[c] += r;
                            sum_r2[c] += r * r;
                            sum_sr[c] += s * r;
                        }
                    }
                }
                sse_rgb += f64::from(blk_sse);
                let (mean_s, var_s) = src_stats[by * bw + bx];
                for c in 0..3 {
                    let mean_r = sum_r[c] * (1.0 / 64.0);
                    let var_r = (sum_r2[c] * (1.0 / 64.0) - mean_r * mean_r).max(0.0);
                    let cov = sum_sr[c] * (1.0 / 64.0) - mean_s[c] * mean_r;
                    let num = (2.0 * mean_s[c] * mean_r + C1) * (2.0 * cov + C2);
                    let den =
                        (mean_s[c] * mean_s[c] + mean_r * mean_r + C1) * (var_s[c] + var_r + C2);
                    ssim_loss += f64::from(1.0 - num / den);
                }
            }
        }
        sse_rgb + ssim_scale * ssim_loss
    }

    fn optimize_loop_filter(&self, blocks: &[Block], raw: &Yuv) -> LoopFilterConfig {
        let default_cfg = LoopFilterConfig {
            simple: self.options.simple_filter,
            sharpness: self.options.filter_sharpness,
            levels: self.filter_levels,
            b_mode_delta: 0,
        };
        if self.options.filter_level == 0 || self.cols * self.rows < 2 {
            return default_cfg;
        }
        let w = self.source.width;
        let h = self.source.height;
        let bw = w / 8;
        let bh = h / 8;
        if bw == 0 || bh == 0 {
            return default_cfg;
        }
        let mut src_stats = vec![([0.0f32; 3], [0.0f32; 3]); bw * bh];
        for by in 0..bh {
            let y0 = by * 8;
            for bx in 0..bw {
                let x0 = bx * 8;
                let mut sum_s = [0.0f32; 3];
                let mut sum_s2 = [0.0f32; 3];
                for dy in 0..8 {
                    let y = y0 + dy;
                    let s_row = &self.source.rgb[y * w + x0..][..8];
                    for dx in 0..8 {
                        let px = s_row[dx];
                        for c in 0..3 {
                            let s = f32::from(px[c]);
                            sum_s[c] += s;
                            sum_s2[c] += s * s;
                        }
                    }
                }
                let mut mean_s = [0.0f32; 3];
                let mut var_s = [0.0f32; 3];
                for c in 0..3 {
                    mean_s[c] = sum_s[c] * (1.0 / 64.0);
                    var_s[c] = (sum_s2[c] * (1.0 / 64.0) - mean_s[c] * mean_s[c]).max(0.0);
                }
                src_stats[by * bw + bx] = (mean_s, var_s);
            }
        }
        // Balance exact RGB MSE and exact 8x8 RGB SSIM loss equally.
        let ssim_scale = 64.0 * 900.0;

        let mb_filters: Vec<MacroblockFilter> = blocks
            .iter()
            .map(|block| {
                let seg = if self.segmented { block.segment } else { 0 };
                let has_residual = if block.skip() {
                    false
                } else if block.y_mode.is_some() {
                    let quant = self.quant(seg);
                    let dc = inverse(
                        std::array::from_fn(|i| {
                            i32::from(block.y_dc[i]) * quant.y_dc[usize::from(i != 0)]
                        }),
                        walsh,
                        3,
                    );
                    dc.iter().any(|&v| v != 0)
                        || block
                            .levels
                            .iter()
                            .enumerate()
                            .any(|(idx, lv)| lv[usize::from(idx < 16)..].iter().any(|&v| v != 0))
                } else {
                    true
                };
                MacroblockFilter {
                    segment: seg,
                    small_luma: block.y_mode.is_none(),
                    has_residual,
                }
            })
            .collect();

        let mut scratch = Yuv {
            width: raw.width,
            height: raw.height,
            y: Plane {
                stride: raw.y.stride,
                pixels: raw.y.pixels.clone(),
            },
            u: Plane {
                stride: raw.u.stride,
                pixels: raw.u.pixels.clone(),
            },
            v: Plane {
                stride: raw.v.stride,
                pixels: raw.v.pixels.clone(),
            },
        };
        let raw_err = self.rgb_ssim_mse_error(raw, &src_stats, ssim_scale);
        let mut eval = |cfg: LoopFilterConfig| -> f64 {
            let max_lvl = if self.segmented {
                cfg.levels.into_iter().max().unwrap_or(0)
            } else {
                cfg.levels[0]
            };
            if max_lvl == 0 {
                return raw_err;
            }
            scratch.y.pixels.copy_from_slice(&raw.y.pixels);
            scratch.u.pixels.copy_from_slice(&raw.u.pixels);
            scratch.v.pixels.copy_from_slice(&raw.v.pixels);
            let f = Filter {
                enabled: true,
                simple: cfg.simple,
                sharpness: i32::from(cfg.sharpness),
                levels: cfg.levels.map(i32::from),
                reference_delta: 0,
                b_mode_delta: cfg.b_mode_delta,
            };
            f.apply(&mut scratch, self.cols, &mb_filters);
            self.rgb_ssim_mse_error(&scratch, &src_stats, ssim_scale)
        };

        let mut best_cfg = LoopFilterConfig {
            simple: self.options.simple_filter,
            sharpness: 0,
            levels: [0; 4],
            b_mode_delta: 0,
        };
        let mut best_err = raw_err;

        // Coarse search over filter type (normal vs simple), sharpness, and strength in parallel.
        let simple_list: &[bool] = if self.options.simple_filter {
            &[true]
        } else {
            &[false, true]
        };
        let mut coarse_cands = Vec::with_capacity(32);
        for &simple in simple_list {
            let sharp_list: &[u8] = if simple { &[0, 3, 6] } else { &[0, 1, 2, 4, 6] };
            for &sharpness in sharp_list {
                for &scale in &[0.35f32, 0.70, 1.0, 1.45] {
                    let levels = std::array::from_fn(|s| {
                        ((f32::from(self.filter_levels[s]) * scale).round() as i32)
                            .clamp(0, 63) as u8
                    });
                    coarse_cands.push(LoopFilterConfig {
                        simple,
                        sharpness,
                        levels,
                        b_mode_delta: 0,
                    });
                }
            }
        }
        let coarse_results: Vec<(f64, LoopFilterConfig)> = crate::par_map(coarse_cands, |cfg| {
            let max_lvl = if self.segmented {
                cfg.levels.into_iter().max().unwrap_or(0)
            } else {
                cfg.levels[0]
            };
            if max_lvl == 0 {
                return (raw_err, cfg);
            }
            let mut local = Yuv {
                width: raw.width,
                height: raw.height,
                y: Plane {
                    stride: raw.y.stride,
                    pixels: raw.y.pixels.clone(),
                },
                u: Plane {
                    stride: raw.u.stride,
                    pixels: raw.u.pixels.clone(),
                },
                v: Plane {
                    stride: raw.v.stride,
                    pixels: raw.v.pixels.clone(),
                },
            };
            let f = Filter {
                enabled: true,
                simple: cfg.simple,
                sharpness: i32::from(cfg.sharpness),
                levels: cfg.levels.map(i32::from),
                reference_delta: 0,
                b_mode_delta: 0,
            };
            f.apply(&mut local, self.cols, &mb_filters);
            (self.rgb_ssim_mse_error(&local, &src_stats, ssim_scale), cfg)
        });
        for (err, cfg) in coarse_results {
            if err < best_err {
                best_err = err;
                best_cfg = cfg;
            }
        }

        // Coordinate-descent refinement of per-segment filter levels.
        let seg_count = if self.segmented { 4 } else { 1 };
        let mut seg_used = [false; 4];
        for f in &mb_filters {
            seg_used[f.segment] = true;
        }
        for step in [8i32, 4, 2, 1] {
            for s in 0..seg_count {
                if !seg_used[s] {
                    continue;
                }
                for dir in [-1i32, 1] {
                    let cur = i32::from(best_cfg.levels[s]);
                    let next = (cur + dir * step).clamp(0, 63) as u8;
                    if next == best_cfg.levels[s] {
                        continue;
                    }
                    let mut cand = best_cfg;
                    cand.levels[s] = next;
                    if !self.segmented {
                        cand.levels = [next; 4];
                    }
                    let err = eval(cand);
                    if err < best_err {
                        best_err = err;
                        best_cfg = cand;
                    }
                }
            }
        }

        // Refine sharpness around best.
        for d in [-1i8, 1] {
            let s = (best_cfg.sharpness as i8 + d).clamp(0, 7) as u8;
            if s != best_cfg.sharpness {
                let cand = LoopFilterConfig {
                    sharpness: s,
                    ..best_cfg
                };
                let err = eval(cand);
                if err < best_err {
                    best_err = err;
                    best_cfg = cand;
                }
            }
        }

        // Refine b_mode_delta (separate deblocking delta for I4x4 blocks) if filter is enabled.
        let max_lvl = if self.segmented {
            best_cfg.levels.into_iter().max().unwrap_or(0)
        } else {
            best_cfg.levels[0]
        };
        if max_lvl > 0 {
            let base_q = self.quant(0);
            let delta_bit_cost =
                f64::from(base_q.y[1] * base_q.y[1]) / 52.0 * 14.0;
            let mut best_delta_score = best_err;
            for delta in [-8, -4, -2, 2, 4] {
                let cand = LoopFilterConfig {
                    b_mode_delta: delta,
                    ..best_cfg
                };
                let score = eval(cand) + delta_bit_cost;
                if score < best_delta_score {
                    best_delta_score = score;
                    best_cfg = cand;
                }
            }
        }
        best_cfg
    }

    fn counts(&self, blocks: &[Block], skip_enabled: bool) -> [[u32; 2]; COEFF_SIZE] {
        let mut counts = [[0; 2]; COEFF_SIZE];
        let mut above: Vec<_> = (0..self.cols).map(|_| Context::default()).collect();
        for row in blocks.chunks_exact(self.cols) {
            let mut left = Context::default();
            for (block, above) in row.iter().zip(&mut above) {
                residuals(
                    block,
                    skip_enabled,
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
        skip_probability: Option<u8>,
        seg_probs: [u8; 3],
        filter: LoopFilterConfig,
    ) -> Result<Vec<u8>, EncodeError> {
        let skip_enabled = skip_probability.is_some();
        let mut flags = Writer::new();
        flags.value(0, 2); // BT.601 space with legal-range clipping.
        let segmented = self.segmented;
        flags.bit(128, segmented);
        if segmented {
            flags.value(0b111, 3); // Segment map and absolute segment values.
            for q in self.levels {
                flags.delta(i32::from(q), 7);
            }
            for f in filter.levels {
                flags.delta(i32::from(f), 6);
            }
            for p in seg_probs {
                flags.bit(128, true);
                flags.value(u32::from(p), 8);
            }
        }
        let header_filter = if segmented {
            filter.levels.into_iter().max().unwrap_or(0)
        } else {
            filter.levels[0]
        };
        flags.bit(128, filter.simple);
        flags.value(u32::from(header_filter), 6);
        flags.value(u32::from(filter.sharpness), 3);
        if filter.b_mode_delta != 0 && header_filter > 0 {
            flags.bit(128, true); // loop_filter_adj_enable
            flags.bit(128, true); // mode_ref_lf_delta_update
            for _ in 0..4 {
                flags.delta(0, 6);
            }
            flags.delta(filter.b_mode_delta, 6);
            for _ in 1..4 {
                flags.delta(0, 6);
            }
            flags.value(0, 2); // One token partition.
        } else {
            flags.value(0, 3); // No filter deltas. One token partition.
        }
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
                    flags.bit(seg_probs[0], right);
                    flags.bit(
                        seg_probs[1 + usize::from(right)],
                        block.segment % 2 == 1,
                    );
                }
                if let Some(p) = skip_probability {
                    flags.bit(p, block.skip());
                }
                modes(block, above, &mut left, |p, value| flags.bit(p, value));
                residuals(
                    block,
                    skip_enabled,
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
        let tag = ((flags.len() as u32) << 5) | 0x10 | (u32::from(filter.simple) << 1);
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
    skip_enabled: bool,
    above: &mut Context,
    left: &mut Context,
    mut branch: impl FnMut(usize, bool),
    mut literal: impl FnMut(u8, bool),
) {
    let separate_dc = block.y_mode.is_some();
    if skip_enabled && block.skip() {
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

fn plane_block8_variance(
    data: &[u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut sum2 = 0.0f32;
    for dy in 0..8 {
        let y = (y0 + dy).min(height - 1);
        let row = y * width;
        for dx in 0..8 {
            let x = (x0 + dx).min(width - 1);
            let v = f32::from(data[row + x]);
            sum += v;
            sum2 += v * v;
        }
    }
    (sum2 - sum * sum * (1.0 / 64.0)).max(0.0) * (1.0 / 64.0)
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
            let w = (var + 14.0).powf(-0.42);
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
        *w = (*w * inv_mean).clamp(0.32, 2.80) * channel_gain;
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
            let var4 = block4_variance(source, bx * 4, by * 4);
            let var8 = plane_block8_variance(
                &source.y,
                source.width,
                source.height,
                (bx * 4).saturating_sub(2),
                (by * 4).saturating_sub(2),
            );
            let var = 0.4 * var4 + 0.6 * var8;
            let w = (var + 58.5).powf(-0.54);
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
        *w = (*w * inv_mean).clamp(0.28, 3.20);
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
    // Strength scales with `adaptation` (default 12 -> gamma ~ 0.27).
    let gamma = (f32::from(adaptation) / 12.0) * 0.27;
    let mut levels = std::array::from_fn(|s| {
        let delta = centers[s] - ref_c;
        let factor = (gamma * delta).exp().clamp(0.45, 1.70);
        nearest_quant_index(base_ac * factor)
    });
    // Ensure distinct quantizer levels when base_q allows, maximizing 4-segment RDO-QP diversity.
    for s in 1..4 {
        if levels[s] <= levels[s - 1] && levels[s - 1] < 126 {
            levels[s] = (levels[s - 1] + 2).min(127);
        }
    }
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
