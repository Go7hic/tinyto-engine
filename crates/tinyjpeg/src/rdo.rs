//! Rate-distortion optimized progressive JPEG encoding:
//! - Full-precision RGB -> YCbCr conversion (no premature integer rounding)
//! - Perceptually calibrated 3-channel (Y, Cb, Cr) symmetric CSF quantization tables
//! - Two-pass progressive-aware band-split Viterbi AC + DC Trellis RDOQ
//! - Edge-preserving 4x4 sub-block variance adaptive quantization (AQ)
//! - Multi-candidate per-component optimal progressive scan & Huffman table selection

use super::{
    entropy::Table,
    file::{Scan, Selector},
    raster_samples,
    transform::{self, ZIGZAG},
    Block, EncodeError, Jpeg, Raster, ReadLimits, Sampling, Segment,
};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const JFIF: &[u8] = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00";

// Annex K.1 natural-order base matrices (used as perceptual CSF reference shape).
const BASE_LUMA: [f32; 64] = [
    16., 11., 10., 16., 24., 40., 51., 61.,
    12., 12., 14., 19., 26., 58., 60., 55.,
    14., 13., 16., 24., 40., 57., 69., 56.,
    14., 17., 22., 29., 51., 87., 80., 62.,
    18., 22., 37., 56., 68., 109., 103., 77.,
    24., 35., 55., 64., 81., 104., 113., 92.,
    49., 64., 78., 87., 103., 121., 120., 101.,
    72., 92., 95., 98., 112., 100., 103., 99.,
];

const BASE_CHROMA: [f32; 64] = [
    17., 18., 24., 47., 99., 99., 99., 99.,
    18., 21., 26., 66., 99., 99., 99., 99.,
    24., 26., 56., 99., 99., 99., 99., 99.,
    47., 66., 99., 99., 99., 99., 99., 99.,
    99., 99., 99., 99., 99., 99., 99., 99.,
    99., 99., 99., 99., 99., 99., 99., 99.,
    99., 99., 99., 99., 99., 99., 99., 99.,
    99., 99., 99., 99., 99., 99., 99., 99.,
];

/// Tunable encoder parameters.
#[derive(Clone, Copy)]
struct Params {
    luma_gamma: f32,
    luma_anchor: f32,
    luma_dc_scale: f32,
    chroma_gamma: f32,
    cb_scale: f32,
    cr_scale: f32,
    chroma_dc_scale: f32,
    lambda_luma: f32,
    lambda_chroma: f32,
    aq_alpha: f32,
    aq_floor: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            luma_gamma: 0.27,
            luma_anchor: 24.0,
            luma_dc_scale: 0.67,
            chroma_gamma: 0.44,
            cb_scale: 0.52,
            cr_scale: 0.56,
            chroma_dc_scale: 0.64,
            lambda_luma: 0.049,
            lambda_chroma: 0.046,
            aq_alpha: 0.72,
            aq_floor: 18.0,
        }
    }
}

/// Build perceptual 3-channel quantization tables `[Y, Cb, Cr]` in natural 8x8 order.
fn build_quant_tables(quality: u8, p: &Params, subsample: bool) -> [[u8; 64]; 3] {
    let q = f32::from(quality);
    let scale = if q < 50.0 {
        50.0 / q
    } else {
        2.0 - 0.02 * q
    };

    let mut y_tbl = [1u8; 64];
    for i in 0..64 {
        let u = i % 8;
        let v = i / 8;
        let sym_luma = 0.5 * (BASE_LUMA[v * 8 + u] + BASE_LUMA[u * 8 + v]);
        let base = if i == 0 {
            BASE_LUMA[0] * p.luma_dc_scale
        } else {
            p.luma_anchor * (sym_luma / p.luma_anchor).powf(p.luma_gamma)
        };
        y_tbl[i] = (base * scale).round().clamp(1.0, 255.0) as u8;
    }

    let chroma_sub_boost = if subsample { 1.0 } else { 1.18 };
    let build_chroma = |ch_scale: f32| -> [u8; 64] {
        let mut tbl = [1u8; 64];
        for i in 0..64 {
            let u = (i % 8) as f32;
            let v = (i / 8) as f32;
            let rad = (u * u + v * v).sqrt();
            let smooth_ref = 15.0 + 4.5 * rad + 0.65 * rad * rad;
            let blended = (BASE_CHROMA[i] * smooth_ref).sqrt();
            let high_rolloff = if (i % 8) + (i / 8) >= 9 { 1.25 } else { 1.0 };
            let base = if i == 0 {
                p.luma_anchor * p.chroma_dc_scale * ch_scale
            } else {
                p.luma_anchor
                    * (blended / p.luma_anchor).powf(p.chroma_gamma)
                    * ch_scale
                    * high_rolloff
            };
            tbl[i] = (base * scale * chroma_sub_boost).round().clamp(1.0, 255.0) as u8;
        }
        tbl
    };

    [y_tbl, build_chroma(p.cb_scale), build_chroma(p.cr_scale)]
}

#[derive(Clone)]
struct DctPlane {
    /// DCT coefficients stored in ZIGZAG order per block for linear Trellis traversal.
    blocks_zz: Vec<[f32; 64]>,
    /// Edge-preserving per-block texture activity (mean of 2 smallest 4x4 quadrant variances).
    activity: Vec<f32>,
    columns: usize,
    rows: usize,
    stride: usize,
}

fn srgb_to_gamma16_lut() -> [f32; 256] {
    std::array::from_fn(|i| (i as f32 * (1.0 / 255.0)).powf(1.6))
}

fn gamma16_to_srgb_lut() -> [f32; 1025] {
    std::array::from_fn(|i| (i as f32 * (1.0 / 1024.0)).powf(1.0 / 1.6) * 255.0)
}

#[inline(always)]
fn lookup_gamma16_to_srgb(x: f32, inv_lut: &[f32; 1025]) -> f32 {
    let scaled = x.clamp(0.0, 1.0) * 1024.0;
    let idx = (scaled as usize).min(1023);
    let frac = scaled - idx as f32;
    inv_lut[idx] + frac * (inv_lut[idx + 1] - inv_lut[idx])
}

fn prepare_color_planes(
    samples: &[u8],
    width: usize,
    height: usize,
    subsample: bool,
) -> Vec<DctPlane> {
    let npix = width * height;
    let mut y_plane = vec![0.0f32; npix];

    #[cfg(not(target_arch = "wasm32"))]
    {
        y_plane
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(row, yr)| {
                let src = &samples[row * width * 3..(row + 1) * width * 3];
                for x in 0..width {
                    let r = f32::from(src[x * 3]);
                    let g = f32::from(src[x * 3 + 1]);
                    let b = f32::from(src[x * 3 + 2]);
                    yr[x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                }
            });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for row in 0..height {
            let src = &samples[row * width * 3..(row + 1) * width * 3];
            let base = row * width;
            for x in 0..width {
                let r = f32::from(src[x * 3]);
                let g = f32::from(src[x * 3 + 1]);
                let b = f32::from(src[x * 3 + 2]);
                y_plane[base + x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
            }
        }
    }

    let (cb_plane, cr_plane, cw, ch) = if subsample {
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let lut = srgb_to_gamma16_lut();
        let inv_lut = gamma16_to_srgb_lut();
        let mut cb_sub = vec![0.0f32; cw * ch];
        let mut cr_sub = vec![0.0f32; cw * ch];
        let process_row = |(cy, (cb_dst, cr_dst)): (usize, (&mut [f32], &mut [f32]))| {
            let y0 = cy * 2;
            let y1 = (y0 + 1).min(height - 1);
            let row0 = &samples[y0 * width * 3..(y0 + 1) * width * 3];
            let row1 = &samples[y1 * width * 3..(y1 + 1) * width * 3];
            for cx in 0..cw {
                let x0 = cx * 2 * 3;
                let x1 = (cx * 2 + 1).min(width - 1) * 3;
                let rl = 0.25
                    * (lut[row0[x0] as usize]
                        + lut[row0[x1] as usize]
                        + lut[row1[x0] as usize]
                        + lut[row1[x1] as usize]);
                let gl = 0.25
                    * (lut[row0[x0 + 1] as usize]
                        + lut[row0[x1 + 1] as usize]
                        + lut[row1[x0 + 1] as usize]
                        + lut[row1[x1 + 1] as usize]);
                let bl = 0.25
                    * (lut[row0[x0 + 2] as usize]
                        + lut[row0[x1 + 2] as usize]
                        + lut[row1[x0 + 2] as usize]
                        + lut[row1[x1 + 2] as usize]);
                let r = lookup_gamma16_to_srgb(rl, &inv_lut);
                let g = lookup_gamma16_to_srgb(gl, &inv_lut);
                let b = lookup_gamma16_to_srgb(bl, &inv_lut);
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                cb_dst[cx] = ((b - y) * 0.564_334_1).clamp(-128.0, 127.0);
                cr_dst[cx] = ((r - y) * 0.713_266_76).clamp(-128.0, 127.0);
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            cb_sub
                .par_chunks_exact_mut(cw)
                .zip(cr_sub.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(process_row);
        }
        #[cfg(target_arch = "wasm32")]
        {
            cb_sub
                .chunks_exact_mut(cw)
                .zip(cr_sub.chunks_exact_mut(cw))
                .enumerate()
                .for_each(process_row);
        }
        (cb_sub, cr_sub, cw, ch)
    } else {
        let mut cb_full = vec![0.0f32; npix];
        let mut cr_full = vec![0.0f32; npix];
        for i in 0..npix {
            let r = f32::from(samples[i * 3]);
            let g = f32::from(samples[i * 3 + 1]);
            let b = f32::from(samples[i * 3 + 2]);
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            cb_full[i] = ((b - y) * 0.564_334_1).clamp(-128.0, 127.0);
            cr_full[i] = ((r - y) * 0.713_266_76).clamp(-128.0, 127.0);
        }
        (cb_full, cr_full, width, height)
    };

    let luma_sampling = if subsample { 2 } else { 1 };
    let mcu_cols = width.div_ceil(8 * luma_sampling);
    let mcu_rows = height.div_ceil(8 * luma_sampling);

    let y_dct = forward_dct_plane(
        &y_plane,
        width,
        height,
        width.div_ceil(8),
        height.div_ceil(8),
        mcu_cols * luma_sampling,
        mcu_rows * luma_sampling,
    );
    let cb_dct = forward_dct_plane(
        &cb_plane,
        cw,
        ch,
        cw.div_ceil(8),
        ch.div_ceil(8),
        mcu_cols,
        mcu_rows,
    );
    let cr_dct = forward_dct_plane(
        &cr_plane,
        cw,
        ch,
        cw.div_ceil(8),
        ch.div_ceil(8),
        mcu_cols,
        mcu_rows,
    );
    vec![y_dct, cb_dct, cr_dct]
}

fn prepare_gray_plane(samples: &[u8], width: usize, height: usize) -> Vec<DctPlane> {
    let plane: Vec<f32> = samples.iter().map(|&v| f32::from(v) - 128.0).collect();
    let cols = width.div_ceil(8);
    let rows = height.div_ceil(8);
    vec![forward_dct_plane(&plane, width, height, cols, rows, cols, rows)]
}

fn forward_dct_plane(
    plane: &[f32],
    width: usize,
    height: usize,
    columns: usize,
    rows: usize,
    stride: usize,
    total_rows: usize,
) -> DctPlane {
    let total = stride * total_rows;
    let mut blocks_zz = vec![[0.0f32; 64]; total];
    let mut activity = vec![0.0f32; total];

    let process_row = |(by, (row_zz, row_act)): (usize, (&mut [[f32; 64]], &mut [f32]))| {
        if by >= rows {
            return;
        }
        for bx in 0..columns {
            let mut block = [0.0f32; 64];
            for dy in 0..8 {
                let py = (by * 8 + dy).min(height - 1);
                let src_row = &plane[py * width..(py + 1) * width];
                for dx in 0..8 {
                    let px = (bx * 8 + dx).min(width - 1);
                    block[dy * 8 + dx] = src_row[px];
                }
            }
            // Four 4x4 sub-block variances: edges leave smooth quadrants protected.
            let mut qvars = [0.0f32; 4];
            for qy in 0..2 {
                for qx in 0..2 {
                    let mut sum = 0.0f32;
                    let mut sum2 = 0.0f32;
                    for dy in 0..4 {
                        let r = (qy * 4 + dy) * 8 + qx * 4;
                        for dx in 0..4 {
                            let v = block[r + dx];
                            sum += v;
                            sum2 += v * v;
                        }
                    }
                    let mean = sum * (1.0 / 16.0);
                    qvars[qy * 2 + qx] = (sum2 * (1.0 / 16.0) - mean * mean).max(0.0);
                }
            }
            qvars.sort_unstable_by(f32::total_cmp);
            let sub_act = 0.5 * (qvars[0] + qvars[1]);

            let nat = transform::forward(block);
            let mut zz = [0.0f32; 64];
            zz[0] = nat[0];
            for k in 1..64 {
                zz[k] = nat[ZIGZAG[k]];
            }
            row_zz[bx] = zz;
            row_act[bx] = sub_act;
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        blocks_zz
            .par_chunks_exact_mut(stride)
            .zip(activity.par_chunks_exact_mut(stride))
            .enumerate()
            .for_each(process_row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        blocks_zz
            .chunks_exact_mut(stride)
            .zip(activity.chunks_exact_mut(stride))
            .enumerate()
            .for_each(process_row);
    }

    DctPlane {
        blocks_zz,
        activity,
        columns,
        rows,
        stride,
    }
}

#[inline(always)]
fn category(abs: u16) -> usize {
    if abs == 0 {
        0
    } else {
        (u16::BITS - abs.leading_zeros()) as usize
    }
}

/// Progressive two-band bit-cost model matching `(1..=split, Al=0)` + `(split+1..=63, Al=1->0)`.
struct BandCosts {
    ac_costs: [f32; 256],
    eob_bits: f32,
    eob_zero_bits: f32,
    zrl_bits: f32,
}

fn initial_band_costs() -> (BandCosts, BandCosts) {
    let mut lo = [18.0f32; 256];
    let mut hi = [20.0f32; 256];
    for run in 0..16usize {
        for cat in 1..=10usize {
            let base_lo = 1.6 + 1.25 * (cat as f32) + 0.55 * (run as f32);
            lo[(run << 4) | cat] = base_lo + cat as f32;
            let base_hi = 1.9 + 1.35 * (cat as f32) + 0.60 * (run as f32).min(6.0)
                + if run > 6 { 0.35 * (run - 6) as f32 } else { 0.0 };
            hi[(run << 4) | cat] = base_hi + cat as f32;
        }
    }
    (
        BandCosts {
            ac_costs: lo,
            eob_bits: 1.5,
            eob_zero_bits: 0.7,
            zrl_bits: 8.0,
        },
        BandCosts {
            ac_costs: hi,
            eob_bits: 2.0,
            eob_zero_bits: 0.8,
            zrl_bits: 9.0,
        },
    )
}

/// Measure exact progressive Huffman bit costs for low band `(1..=split, Al=0)`,
/// high band `(split+1..=63, Al=1 -> Al=0)`, and DC differences.
fn measure_progressive_costs(
    blocks: &[Block],
    columns: usize,
    rows: usize,
    stride: usize,
    split: usize,
) -> (BandCosts, BandCosts, [f32; 12]) {
    let mut dc_counts = [0u32; 256];
    let mut lo_counts = [0u32; 256];
    let mut p1_counts = [0u32; 256];
    let mut ref_counts = [0u32; 256];

    let mut prev_dc = 0i32;
    let mut lo_eob_run = 0u32;
    let mut lo_eob_blocks = 0u32;
    let mut p1_eob_run = 0u32;
    let mut p1_eob_blocks = 0u32;
    let mut ref_eob_run = 0u32;
    let mut ref_eob_blocks = 0u32;
    let mut has_hi_ge2 = false;

    let flush_eob = |run: &mut u32, counts: &mut [u32; 256]| {
        if *run > 0 {
            let r = (*run).min(32767);
            let w = (u32::BITS - 1 - r.leading_zeros()) as usize;
            counts[w << 4] += 1;
            *run = 0;
        }
    };

    for by in 0..rows {
        let row = &blocks[by * stride..by * stride + columns];
        for block in row {
            // DC
            let dc = i32::from(block[0]);
            let diff = (dc - prev_dc).unsigned_abs() as u16;
            prev_dc = dc;
            dc_counts[category(diff).min(11)] += 1;

            // Low band (1..=split, Al=0)
            let mut next = 1usize;
            for k in 1..=split {
                let v = block[ZIGZAG[k]];
                if v != 0 {
                    flush_eob(&mut lo_eob_run, &mut lo_counts);
                    let mut run = k - next;
                    while run >= 16 {
                        lo_counts[0xf0] += 1;
                        run -= 16;
                    }
                    let cat = category(v.unsigned_abs()).min(10);
                    lo_counts[(run << 4) | cat] += 1;
                    next = k + 1;
                }
            }
            if next <= split {
                lo_eob_run += 1;
                lo_eob_blocks += 1;
                if lo_eob_run == 32767 {
                    flush_eob(&mut lo_eob_run, &mut lo_counts);
                }
            }

            // High band first pass (split+1..=63, Al=1) and refinement pass (Ah=1, Al=0)
            let mut next_p1 = split + 1;
            let mut zeros_ref = 0usize;
            let mut any_ref_new = false;
            for k in (split + 1)..64 {
                let abs = block[ZIGZAG[k]].unsigned_abs();
                let shifted = abs >> 1;
                if shifted != 0 {
                    has_hi_ge2 = true;
                    flush_eob(&mut p1_eob_run, &mut p1_counts);
                    let mut run = k - next_p1;
                    while run >= 16 {
                        p1_counts[0xf0] += 1;
                        run -= 16;
                    }
                    let cat = category(shifted).min(10);
                    p1_counts[(run << 4) | cat] += 1;
                    next_p1 = k + 1;
                } else if abs == 1 {
                    any_ref_new = true;
                    flush_eob(&mut ref_eob_run, &mut ref_counts);
                    while zeros_ref >= 16 {
                        ref_counts[0xf0] += 1;
                        zeros_ref -= 16;
                    }
                    ref_counts[(zeros_ref << 4) | 1] += 1;
                    zeros_ref = 0;
                } else {
                    zeros_ref += 1;
                }
            }
            if next_p1 <= 63 {
                p1_eob_run += 1;
                p1_eob_blocks += 1;
                if p1_eob_run == 32767 {
                    flush_eob(&mut p1_eob_run, &mut p1_counts);
                }
            }
            if !any_ref_new || zeros_ref > 0 {
                ref_eob_run += 1;
                ref_eob_blocks += 1;
                if ref_eob_run == 32767 {
                    flush_eob(&mut ref_eob_run, &mut ref_counts);
                }
            }
        }
    }
    flush_eob(&mut lo_eob_run, &mut lo_counts);
    flush_eob(&mut p1_eob_run, &mut p1_counts);
    flush_eob(&mut ref_eob_run, &mut ref_counts);

    let eob_avg = |tbl: &Table, counts: &[u32; 256], blocks_with_eob: u32| -> f32 {
        if blocks_with_eob == 0 {
            return 1.5;
        }
        let mut bits = 0.0f32;
        for w in 0..15usize {
            let c = counts[w << 4];
            if c > 0 {
                let len = tbl.codes[w << 4].1;
                bits += c as f32 * (f32::from(len) + w as f32);
            }
        }
        (bits / blocks_with_eob as f32).clamp(0.25, 4.0)
    };

    // Low band costs
    let lo_tbl = Table::build(&lo_counts);
    let max_lo = lo_tbl.codes.iter().map(|c| c.1).max().unwrap_or(10).max(6) as f32;
    let mut lo_ac = [0.0f32; 256];
    for sym in 0..256usize {
        let cat = sym & 0x0f;
        let len = lo_tbl.codes[sym].1;
        let cbits = if len > 0 { f32::from(len) } else { (max_lo + 2.0).min(16.0) };
        lo_ac[sym] = cbits + cat as f32;
    }
    let lo_eob_avg = eob_avg(&lo_tbl, &lo_counts, lo_eob_blocks);
    let lo_eob_single = if lo_tbl.codes[0x00].1 > 0 {
        f32::from(lo_tbl.codes[0x00].1)
    } else {
        2.0
    };
    let lo_band = BandCosts {
        ac_costs: lo_ac,
        eob_bits: 0.5 * (lo_eob_avg + lo_eob_single),
        eob_zero_bits: lo_eob_avg,
        zrl_bits: if lo_tbl.codes[0xf0].1 > 0 { f32::from(lo_tbl.codes[0xf0].1) } else { 10.0 },
    };

    // High band progressive costs: combine refinement pass (cat=1) & first pass Al=1 (cat>=2).
    let ref_tbl = Table::build(&ref_counts);
    let max_ref = ref_tbl.codes.iter().map(|c| c.1).max().unwrap_or(10).max(6) as f32;
    let p1_tbl = Table::build(&p1_counts);
    let max_p1 = p1_tbl.codes.iter().map(|c| c.1).max().unwrap_or(12).max(8) as f32;

    let mut hi_ac = [0.0f32; 256];
    for run in 0..16usize {
        // Magnitude 1 (cat = 1): coded solely in refinement scan (Al=0) as (run, 1) + 1 sign bit.
        let rsym = (run << 4) | 1;
        let rlen = ref_tbl.codes[rsym].1;
        let ref_cbits = if rlen > 0 {
            f32::from(rlen)
        } else {
            (max_ref + 2.0).min(16.0)
        };
        hi_ac[rsym] = ref_cbits + 1.0;

        // Magnitudes >= 2 (cat >= 2): coded in pass 1 (Al=1) as (run, cat-1) + (cat-1) bits + 1 refine bit.
        for cat in 2..=10usize {
            let p1_cat = cat - 1;
            let p1_sym = (run << 4) | p1_cat;
            let plen = if has_hi_ge2 { p1_tbl.codes[p1_sym].1 } else { 0 };
            let p1_cbits = if plen > 0 {
                f32::from(plen)
            } else {
                (max_p1 + 2.0).min(16.0)
            };
            hi_ac[(run << 4) | cat] = p1_cbits + cat as f32;
        }
    }
    let p1_eob = eob_avg(&p1_tbl, &p1_counts, p1_eob_blocks);
    let ref_eob = eob_avg(&ref_tbl, &ref_counts, ref_eob_blocks);
    let hi_zrl = if ref_tbl.codes[0xf0].1 > 0 && p1_tbl.codes[0xf0].1 > 0 {
        0.5 * (f32::from(ref_tbl.codes[0xf0].1) + f32::from(p1_tbl.codes[0xf0].1))
    } else if ref_tbl.codes[0xf0].1 > 0 {
        f32::from(ref_tbl.codes[0xf0].1)
    } else {
        10.0
    };
    let hi_band = BandCosts {
        ac_costs: hi_ac,
        eob_bits: (p1_eob + ref_eob).clamp(0.6, 4.5),
        eob_zero_bits: (0.65 * (p1_eob + ref_eob)).clamp(0.3, 3.0),
        zrl_bits: hi_zrl,
    };

    // DC costs
    let dc_tbl = Table::build(&dc_counts);
    let mut dc_costs = [0.0f32; 12];
    for cat in 0..12usize {
        let len = dc_tbl.codes[cat].1;
        let cbits = if len > 0 { f32::from(len) } else { 14.0 };
        dc_costs[cat] = cbits + cat as f32;
    }

    (lo_band, hi_band, dc_costs)
}

/// Gentle per-frequency distortion weighting for Trellis: preserves low-frequency structure
/// while pruning masked high-frequency noise for cleaner SSIMULACRA2 and longer EOB runs.
fn freq_weights_zz() -> [f32; 64] {
    std::array::from_fn(|k| {
        let nat = ZIGZAG[k];
        let diag = (nat % 8) + (nat / 8);
        match diag {
            0..=2 => 1.18,
            3..=4 => 1.06,
            5..=6 => 0.95,
            7..=9 => 0.84,
            _ => 0.74,
        }
    })
}

/// Exact Viterbi AC Trellis DP over a contiguous zigzag band `first..=last`.
fn trellis_ac_band(
    zz: &[f32; 64],
    inv_q_zz: &[f32; 64],
    freq_w: &[f32; 64],
    first: usize,
    last: usize,
    lambda: f32,
    costs: &BandCosts,
    out_block: &mut Block,
    out_mask: &mut u64,
) {
    let mut raw_abs = [0.0f32; 64];
    let mut sign_neg = [false; 64];
    let mut q_max = [0i16; 64];
    let mut zero_dist = [0.0f32; 64];
    let mut last_nz = 0usize;

    let mut acc_zero = 0.0f32;
    zero_dist[first - 1] = 0.0;
    for k in first..=last {
        let r = zz[k] * inv_q_zz[k];
        let a = r.abs();
        raw_abs[k] = a;
        sign_neg[k] = r < 0.0;
        let qm = a.round().min(1023.0) as i16;
        q_max[k] = qm;
        acc_zero += freq_w[k] * a * a;
        zero_dist[k] = acc_zero;
        if qm > 0 {
            last_nz = k;
        }
    }

    if last_nz == 0 {
        return;
    }

    let sentinel = first - 1;
    let mut dp_cost = [f32::INFINITY; 64];
    let mut dp_prev = [0u8; 64];
    let mut dp_val = [0i16; 64];
    dp_cost[sentinel] = 0.0;

    let mut active_prev = [0usize; 64];
    let mut n_active = 1usize;
    active_prev[0] = sentinel;

    for k in first..=last_nz {
        let qm = q_max[k];
        if qm == 0 {
            continue;
        }
        let a = raw_abs[k];
        let wk = freq_w[k];
        let max_cat = category(qm as u16).min(10);

        let mut cands = [(0i16, 0usize, 0.0f32); 10];
        let mut n_cands = 0usize;
        {
            let diff = a - f32::from(qm);
            cands[n_cands] = (qm, max_cat, wk * diff * diff);
            n_cands += 1;
        }
        for c in (1..max_cat).rev() {
            let m = ((1i16 << c) - 1).min(1023);
            let diff = a - f32::from(m);
            let dist = wk * diff * diff;
            if dist - cands[0].2 > lambda * 16.0 {
                break;
            }
            cands[n_cands] = (m, c, dist);
            n_cands += 1;
        }

        let z_before_k = zero_dist[k - 1];
        let mut best_cost = f32::INFINITY;
        let mut best_prev = sentinel as u8;
        let mut best_mag = 0i16;

        for idx in 0..n_active {
            let prev = active_prev[idx];
            let run = k - 1 - prev;
            let zrl_cnt = run >> 4;
            let rem_run = run & 15;
            let base = dp_cost[prev]
                + (z_before_k - zero_dist[prev])
                + lambda * (zrl_cnt as f32 * costs.zrl_bits);
            let sym_base = rem_run << 4;

            for &(mag, cat, dist) in &cands[..n_cands] {
                let cost = base + dist + lambda * costs.ac_costs[sym_base | cat];
                if cost < best_cost {
                    best_cost = cost;
                    best_prev = prev as u8;
                    best_mag = mag;
                }
            }
        }

        if best_cost < f32::INFINITY {
            dp_cost[k] = best_cost;
            dp_prev[k] = best_prev;
            dp_val[k] = if sign_neg[k] { -best_mag } else { best_mag };
            active_prev[n_active] = k;
            n_active += 1;
        }
    }

    let total_zero_d = zero_dist[last_nz];
    let mut best_end = sentinel;
    let mut best_total = total_zero_d + lambda * costs.eob_zero_bits;

    for idx in 1..n_active {
        let end = active_prev[idx];
        let tail_d = total_zero_d - zero_dist[end];
        let eob_c = if end < last { lambda * costs.eob_bits } else { 0.0 };
        let total = dp_cost[end] + tail_d + eob_c;
        if total < best_total {
            best_total = total;
            best_end = end;
        }
    }

    let mut cur = best_end;
    let mut mask = *out_mask;
    while cur > sentinel {
        out_block[ZIGZAG[cur]] = dp_val[cur];
        mask |= 1u64 << cur;
        cur = usize::from(dp_prev[cur]);
    }
    *out_mask = mask;
}

/// Optimize DC coefficients in raster order via exact 3-state Viterbi DP,
/// modulated by per-block AQ lambda to keep smooth areas free of 8x8 blocking.
fn trellis_dc_plane(
    plane: &DctPlane,
    inv_q_dc: f32,
    lambdas: &[f32],
    dc_scale: f32,
    dc_costs: &[f32; 12],
    blocks: &mut [Block],
) {
    let n = plane.rows * plane.columns;
    if n == 0 || dc_scale <= 0.0 {
        return;
    }
    const STATES: usize = 3;
    const OFFSETS: [i16; STATES] = [-1, 0, 1];

    let mut back = vec![[1u8; STATES]; n];
    let mut cand_dc = vec![[0i16; STATES]; n];
    let mut prev_cost = [0.0f32; STATES];
    let mut prev_vals = [0i16; STATES];

    let mut idx = 0usize;
    for by in 0..plane.rows {
        for bx in 0..plane.columns {
            let b_idx = by * plane.stride + bx;
            let lambda_dc = lambdas[b_idx] * dc_scale;
            let raw = plane.blocks_zz[b_idx][0] * inv_q_dc;
            let base = raw.round().clamp(-1024.0, 1023.0) as i16;

            let mut cur_vals = [0i16; STATES];
            let mut cur_dist = [0.0f32; STATES];
            for s in 0..STATES {
                let v = (base + OFFSETS[s]).clamp(-1024, 1023);
                cur_vals[s] = v;
                let err = raw - f32::from(v);
                cur_dist[s] = if s != 1 && err.abs() > 0.85 {
                    f32::INFINITY
                } else {
                    err * err
                };
            }
            cand_dc[idx] = cur_vals;

            let mut cur_cost = [f32::INFINITY; STATES];
            if idx == 0 {
                for s in 0..STATES {
                    if cur_dist[s].is_finite() {
                        let cat = category(cur_vals[s].unsigned_abs()).min(11);
                        cur_cost[s] = cur_dist[s] + lambda_dc * dc_costs[cat];
                        back[idx][s] = 1;
                    }
                }
            } else {
                for s in 0..STATES {
                    if !cur_dist[s].is_finite() {
                        continue;
                    }
                    let mut best = f32::INFINITY;
                    let mut best_p = 1u8;
                    for p in 0..STATES {
                        if !prev_cost[p].is_finite() {
                            continue;
                        }
                        let diff = (i32::from(cur_vals[s]) - i32::from(prev_vals[p])).unsigned_abs();
                        if diff > 2047 {
                            continue;
                        }
                        let cat = category(diff as u16).min(11);
                        let cost = prev_cost[p] + cur_dist[s] + lambda_dc * dc_costs[cat];
                        if cost < best {
                            best = cost;
                            best_p = p as u8;
                        }
                    }
                    cur_cost[s] = best;
                    back[idx][s] = best_p;
                }
            }
            prev_cost = cur_cost;
            prev_vals = cur_vals;
            idx += 1;
        }
    }

    let mut state = (0..STATES)
        .min_by(|&a, &b| prev_cost[a].total_cmp(&prev_cost[b]))
        .unwrap_or(1);
    for rev in (0..n).rev() {
        let by = rev / plane.columns;
        let bx = rev % plane.columns;
        blocks[by * plane.stride + bx][0] = cand_dc[rev][state];
        state = usize::from(back[rev][state]);
    }
}

/// Compute per-block AQ lambda multipliers normalized to geometric mean ~1.0.
/// Incorporates 3x3 spatial neighborhood smoothing (matching multi-scale SSIM/XYB windows)
/// and mild dark-luma sensitivity (XYB cube-root luminance derivative).
fn compute_aq_lambdas(plane: &DctPlane, base_lambda: f32, p: &Params, is_luma: bool) -> Vec<f32> {
    let total = plane.blocks_zz.len();
    if p.aq_alpha <= 0.0 || base_lambda <= 0.0 || plane.rows == 0 || plane.columns == 0 {
        return vec![base_lambda; total];
    }

    // 3x3 spatial smoothing of 4x4-min-2 activity (blends local block with 3x3 neighborhood).
    let mut smooth_act = vec![0.0f32; total];
    for by in 0..plane.rows {
        let y0 = by.saturating_sub(1);
        let y1 = (by + 1).min(plane.rows - 1);
        for bx in 0..plane.columns {
            let x0 = bx.saturating_sub(1);
            let x1 = (bx + 1).min(plane.columns - 1);
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            let mut min_nb = f32::INFINITY;
            for ny in y0..=y1 {
                let row = &plane.activity[ny * plane.stride..ny * plane.stride + plane.columns];
                for nx in x0..=x1 {
                    let a = row[nx];
                    sum += a;
                    cnt += 1.0;
                    if a < min_nb {
                        min_nb = a;
                    }
                }
            }
            let cur = plane.activity[by * plane.stride + bx];
            // Combine self, neighborhood mean, and neighborhood min to protect smooth boundaries.
            smooth_act[by * plane.stride + bx] = 0.55 * cur + 0.30 * (sum / cnt) + 0.15 * min_nb;
        }
    }

    let mut raw_mult = vec![1.0f32; total];
    let mut log_sum = 0.0f64;
    let mut count = 0usize;
    for by in 0..plane.rows {
        for bx in 0..plane.columns {
            let idx = by * plane.stride + bx;
            let mut m = (smooth_act[idx] + p.aq_floor).powf(p.aq_alpha);
            if is_luma {
                // Block mean luma in [0, 255]: XYB cbrt sensitivity is higher in darker regions.
                let mean_y = (plane.blocks_zz[idx][0] * 0.125 + 128.0).clamp(0.0, 255.0);
                m *= ((mean_y + 80.0) * (1.0 / 208.0)).powf(0.20);
            }
            raw_mult[idx] = m;
            log_sum += f64::from(m).ln();
            count += 1;
        }
    }
    let geo_ref = if count > 0 {
        (log_sum / count as f64).exp() as f32
    } else {
        1.0
    };
    let inv_ref = 1.0 / geo_ref.max(1e-6);

    let mut lambdas = vec![base_lambda; total];
    for by in 0..plane.rows {
        for bx in 0..plane.columns {
            let idx = by * plane.stride + bx;
            lambdas[idx] = base_lambda * (raw_mult[idx] * inv_ref).clamp(0.30, 2.55);
        }
    }
    lambdas
}

fn run_trellis_pass(
    plane: &DctPlane,
    inv_q_zz: &[f32; 64],
    freq_w: &[f32; 64],
    lambdas: &[f32],
    split: usize,
    lo_costs: &BandCosts,
    hi_costs: &BandCosts,
    blocks: &mut [Block],
    ac_masks: &mut [u64],
) {
    let stride = plane.stride;
    let columns = plane.columns;
    let rows = plane.rows;

    let process_row = |(by, (row_blk, row_mask)): (usize, (&mut [Block], &mut [u64]))| {
        if by >= rows {
            return;
        }
        let zz_row = &plane.blocks_zz[by * stride..by * stride + columns];
        let lam_row = &lambdas[by * stride..by * stride + columns];
        for bx in 0..columns {
            let zz = &zz_row[bx];
            let lam = lam_row[bx];
            let blk = &mut row_blk[bx];
            let mask = &mut row_mask[bx];
            *blk = [0i16; 64];
            blk[0] = (zz[0] * inv_q_zz[0]).round().clamp(-1024.0, 1023.0) as i16;
            *mask = 0;
            trellis_ac_band(zz, inv_q_zz, freq_w, 1, split, lam, lo_costs, blk, mask);
            trellis_ac_band(zz, inv_q_zz, freq_w, split + 1, 63, lam, hi_costs, blk, mask);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        blocks
            .par_chunks_exact_mut(stride)
            .zip(ac_masks.par_chunks_exact_mut(stride))
            .enumerate()
            .for_each(process_row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        blocks
            .chunks_exact_mut(stride)
            .zip(ac_masks.chunks_exact_mut(stride))
            .enumerate()
            .for_each(process_row);
    }
}

pub(super) fn encode_optimized(
    raster: Raster<'_>,
    quality: u8,
    sampling: Sampling,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height, color, samples) = raster_samples(&raster)?;
    if width * height > 32 * 1024 * 1024 {
        return Err(EncodeError::ResourceLimit);
    }
    if !(1..=100).contains(&quality) {
        return Err(EncodeError::Quality);
    }

    let p = Params::default();
    let subsample = color && sampling == Sampling::Yuv420;
    let n_comp = if color { 3 } else { 1 };

    let tables = build_quant_tables(quality, &p, subsample);
    let planes = if color {
        prepare_color_planes(samples, width, height, subsample)
    } else {
        prepare_gray_plane(samples, width, height)
    };

    let mut frame = vec![8];
    frame.extend_from_slice(&(height as u16).to_be_bytes());
    frame.extend_from_slice(&(width as u16).to_be_bytes());
    frame.push(n_comp as u8);
    frame.extend_from_slice(&[1, if subsample { 0x22 } else { 0x11 }, 0]);
    if color {
        let cr_tid = if tables[1] == tables[2] { 1 } else { 2 };
        frame.extend_from_slice(&[2, 0x11, 1, 3, 0x11, cr_tid]);
    }

    let mut jpeg = Jpeg::frame(&[], 0xc2, &frame, ReadLimits::default(), true, usize::MAX)
        .map_err(|_| EncodeError::ResourceLimit)?;
    jpeg.metadata.push(Segment {
        marker: 0xe0,
        data: JFIF,
    });

    let quality_taper = if quality >= 96 {
        f32::from(100 - quality) * 0.25
    } else {
        1.0
    };

    let (init_lo, init_hi) = initial_band_costs();
    let freq_w = freq_weights_zz();
    // Split at zigzag 2 (matches the dominant progressive scan boundary 1..2 / 3..63).
    const BAND_SPLIT: usize = 2;

    for (comp_idx, (component, plane)) in jpeg.components.iter_mut().zip(&planes).enumerate() {
        let tbl = tables[comp_idx];
        component.table = Some(tbl.map(u16::from));
        let inv_q_zz: [f32; 64] = std::array::from_fn(|k| 1.0 / f32::from(tbl[ZIGZAG[k]]));

        let base_lam = if comp_idx == 0 {
            p.lambda_luma
        } else {
            p.lambda_chroma
        } * quality_taper;

        let lambdas = if comp_idx == 0 {
            compute_aq_lambdas(plane, base_lam, &p, true)
        } else {
            let mut chroma_p = p;
            chroma_p.aq_alpha = p.aq_alpha * 0.45;
            compute_aq_lambdas(plane, base_lam, &chroma_p, false)
        };

        // Pass 1: initial band-split Trellis.
        run_trellis_pass(
            plane,
            &inv_q_zz,
            &freq_w,
            &lambdas,
            BAND_SPLIT,
            &init_lo,
            &init_hi,
            &mut component.blocks,
            &mut component.ac_masks,
        );

        // Pass 2 & 3: fixed-point progressive Huffman cost refinement + AQ DC Trellis.
        if base_lam > 0.0 && plane.rows * plane.columns > 4 {
            let mut dc_costs = [0.0f32; 12];
            for _ in 0..2 {
                let (lo_costs, hi_costs, measured_dc) = measure_progressive_costs(
                    &component.blocks,
                    plane.columns,
                    plane.rows,
                    plane.stride,
                    BAND_SPLIT,
                );
                dc_costs = measured_dc;
                run_trellis_pass(
                    plane,
                    &inv_q_zz,
                    &freq_w,
                    &lambdas,
                    BAND_SPLIT,
                    &lo_costs,
                    &hi_costs,
                    &mut component.blocks,
                    &mut component.ac_masks,
                );
            }
            trellis_dc_plane(
                plane,
                inv_q_zz[0],
                &lambdas,
                0.55,
                &dc_costs,
                &mut component.blocks,
            );
        }
    }

    let total_blocks: usize = jpeg.components.iter().map(|c| c.columns * c.rows).sum();
    if total_blocks <= 16 {
        let prog = jpeg.encode_optimal_progressive();
        jpeg.marker = 0xc0;
        let selectors = (0..jpeg.components.len())
            .map(|c| {
                let slot = usize::from(c != 0);
                Selector {
                    component: c,
                    dc: slot,
                    ac: 4 + slot,
                }
            })
            .collect();
        let seq = jpeg.recode_scans(&[Scan {
            selectors,
            first: 0,
            last: 63,
            high: 0,
            low: 0,
        }]);
        return match (prog, seq) {
            (Some(a), Some(b)) => Ok(if a.len() <= b.len() { a } else { b }),
            (Some(a), None) | (None, Some(a)) => Ok(a),
            (None, None) => Err(EncodeError::Entropy),
        };
    }

    jpeg.encode_optimal_progressive().ok_or(EncodeError::Entropy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode_pixels, encode, Options, Pixels};
    use jpeg_decoder::Decoder;
    use std::io::Cursor;

    #[test]
    fn rdo_roundtrip_all_modes_odd_dims_and_quality_range() {
        for &(w, h) in &[(1u32, 1u32), (7, 5), (17, 19), (65, 49)] {
            let rgb: Vec<u8> = (0..(w * h) as usize)
                .flat_map(|i| {
                    let (x, y) = (i % w as usize, i / w as usize);
                    [
                        ((x * 13 + y * 5 + 20) % 256) as u8,
                        ((x * 3 + y * 11 + 40) % 256) as u8,
                        ((x * 7 + y * 9 + 60) % 256) as u8,
                    ]
                })
                .collect();
            let gray: Vec<u8> = (0..(w * h) as usize)
                .map(|i| ((i * 17 + 31) % 256) as u8)
                .collect();

            for &quality in &[1u8, 55, 70, 82, 92, 100] {
                for sampling in [Sampling::Yuv420, Sampling::Yuv444] {
                    let bytes = encode(
                        Raster {
                            width: w,
                            height: h,
                            pixels: Pixels::Rgb8(&rgb),
                        },
                        &Options { quality, sampling },
                    )
                    .unwrap();
                    let parsed = Jpeg::read(&bytes, ReadLimits::default()).unwrap();
                    assert_eq!(parsed.dimensions(), (w as u16, h as u16));
                    let dec = decode_pixels(&bytes, 1_000_000).unwrap();
                    assert_eq!((dec.width, dec.height, dec.channels), (w, h, 3));
                    let mut jd = Decoder::new(Cursor::new(&bytes));
                    let ext = jd.decode().unwrap();
                    assert_eq!(ext.len(), rgb.len());
                }
                let gbytes = encode(
                    Raster {
                        width: w,
                        height: h,
                        pixels: Pixels::Gray8(&gray),
                    },
                    &Options {
                        quality,
                        sampling: Sampling::Yuv420,
                    },
                )
                .unwrap();
                let gparsed = Jpeg::read(&gbytes, ReadLimits::default()).unwrap();
                assert_eq!(gparsed.dimensions(), (w as u16, h as u16));
                let gdec = decode_pixels(&gbytes, 1_000_000).unwrap();
                assert_eq!((gdec.width, gdec.height, gdec.channels), (w, h, 1));
                let mut jd = Decoder::new(Cursor::new(&gbytes));
                let ext = jd.decode().unwrap();
                assert_eq!(ext.len(), gray.len());
            }
        }
    }

    #[test]
    fn rdo_trellis_preserves_high_quality_accuracy() {
        let (w, h) = (96u32, 64u32);
        let rgb: Vec<u8> = (0..(w * h) as usize)
            .flat_map(|i| {
                let (x, y) = (i % w as usize, i / w as usize);
                [
                    (x * 2 + 30) as u8,
                    (y * 3 + 25) as u8,
                    ((x + y) + 40) as u8,
                ]
            })
            .collect();
        let bytes = encode(
            Raster {
                width: w,
                height: h,
                pixels: Pixels::Rgb8(&rgb),
            },
            &Options {
                quality: 92,
                sampling: Sampling::Yuv420,
            },
        )
        .unwrap();
        let parsed = Jpeg::read(&bytes, ReadLimits::default()).unwrap();
        assert!(parsed.is_progressive());
        let decoded = decode_pixels(&bytes, 1_000_000).unwrap().pixels;
        let mse: f64 = decoded
            .iter()
            .zip(&rgb)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / rgb.len() as f64;
        assert!(mse < 4.0, "expected low MSE at q92, got {mse:.3}");
    }
}
