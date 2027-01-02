//! Reference-side SSIMULACRA2 cache for recurring screen content.
//! Adapted from ssimulacra2 0.5.1. Keep the upstream float operations,
//! scale boundaries, reduction order and weights bit-exact.
// BSD 2-Clause License
//
// Copyright (c) 2022-2022, the rav1e contributors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// - Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// - Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use ssimulacra2::{Blur, ColorPrimaries, LinearRgb, Rgb, TransferCharacteristic, Xyb};
use std::sync::{Arc, Mutex, OnceLock};

const NUM_SCALES: usize = 6;
const GAUSS_RADIUS: usize = 5;
const GAUSS_BIG_N: isize = GAUSS_RADIUS as isize;
type Planes = [Vec<f32>; 3];

// Weights for the 108 sub-scores (3 components x 6 scales x 2 norms x 3 error maps).
const WEIGHT: [f64; 108] = [
    0.0,
    0.000_737_660_670_740_658_6,
    0.0,
    0.0,
    0.000_779_348_168_286_730_9,
    0.0,
    0.0,
    0.000_437_115_573_010_737_9,
    0.0,
    1.104_172_642_665_734_6,
    0.000_662_848_341_292_71,
    0.000_152_316_327_837_187_52,
    0.0,
    0.001_640_643_745_659_975_4,
    0.0,
    1.842_245_552_053_929_8,
    11.441_172_603_757_666,
    0.0,
    0.000_798_910_943_601_516_3,
    0.000_176_816_438_078_653,
    0.0,
    1.878_759_497_954_638_7,
    10.949_069_906_051_42,
    0.0,
    0.000_728_934_699_150_807_2,
    0.967_793_708_062_683_3,
    0.0,
    0.000_140_034_242_854_358_84,
    0.998_176_697_785_496_7,
    0.000_319_497_559_344_350_53,
    0.000_455_099_211_379_206_3,
    0.0,
    0.0,
    0.001_364_876_616_324_339_8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    7.466_890_328_078_848,
    0.0,
    17.445_833_984_131_262,
    0.000_623_560_163_404_146_6,
    0.0,
    0.0,
    6.683_678_146_179_332,
    0.000_377_244_079_796_112_96,
    1.027_889_937_768_264,
    225.205_153_008_492_74,
    0.0,
    0.0,
    19.213_238_186_143_016,
    0.001_140_152_458_661_836_1,
    0.001_237_755_635_509_985,
    176.393_175_984_506_94,
    0.0,
    0.0,
    24.433_009_998_704_76,
    0.285_208_026_121_177_57,
    0.000_448_543_692_383_340_8,
    0.0,
    0.0,
    0.0,
    34.779_063_444_837_72,
    44.835_625_328_877_896,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_868_055_657_329_169_8,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_531_319_187_435_874_7,
    0.0,
    0.000_165_338_141_613_791_12,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.000_417_917_180_325_133_6,
    0.001_729_082_823_472_283_3,
    0.0,
    0.002_082_700_584_663_643_7,
    0.0,
    0.0,
    8.826_982_764_996_862,
    23.192_433_439_989_26,
    0.0,
    95.108_049_881_108_6,
    0.986_397_803_440_068_2,
    0.983_438_279_246_535_3,
    0.001_228_640_504_827_849_3,
    171.266_725_589_730_7,
    0.980_785_887_243_537_9,
    0.0,
    0.0,
    0.0,
    0.000_513_006_458_899_067_9,
    0.0,
    0.000_108_540_578_584_115_37,
];

mod cache;
#[cfg(target_arch = "aarch64")]
mod neon_yuv;
#[cfg(target_arch = "aarch64")]
mod neon_blur;
#[cfg(test)]
mod tests;

use cache::*;
pub(crate) use cache::ScoreCache;
pub(super) use cache::{score_pair, score_yuv420_pair, score_yuv420_pair_metal, Yuv420Frame};

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowDownscale {
    None,
    StoreEven,
    FinishOdd,
    DuplicateEven,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn yuv_pair_to_linear_and_xyb_scalar(
    y0: u8,
    y1: u8,
    cb_l: i32,
    cb_m: i32,
    cb_r: i32,
    cr_l: i32,
    cr_m: i32,
    cr_r: i32,
    y_lut: &[f32; 256],
    absorb: f32,
) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let srgb0 = yuv_pixel_to_srgb_scalar(
        y_lut[usize::from(y0)],
        3 * cb_m + cb_l - 2048,
        3 * cr_m + cr_l - 2048,
    );
    let srgb1 = yuv_pixel_to_srgb_scalar(
        y_lut[usize::from(y1)],
        3 * cb_m + cb_r - 2048,
        3 * cr_m + cr_r - 2048,
    );
    let lin0 = [
        srgb_eotf_scalar(srgb0[0]),
        srgb_eotf_scalar(srgb0[1]),
        srgb_eotf_scalar(srgb0[2]),
    ];
    let lin1 = [
        srgb_eotf_scalar(srgb1[0]),
        srgb_eotf_scalar(srgb1[1]),
        srgb_eotf_scalar(srgb1[2]),
    ];
    let xyb0 = linear_pixel_to_positive_xyb_scalar(lin0, absorb);
    let xyb1 = linear_pixel_to_positive_xyb_scalar(lin1, absorb);
    (lin0, lin1, xyb0, xyb1)
}



fn yuv420_to_scale0_xyb_and_next_fast(
    frame: Yuv420Frame<'_>,
    xyb_out: &mut Planes,
    need_next: bool,
    row0_sum: &mut [Vec<f32>; 3],
) -> Option<Option<LinearRgb>> {
    if !frame.is_valid() {
        return None;
    }
    let w = frame.width;
    let h = frame.height;
    let len = w * h;
    assert_eq!(xyb_out[0].len(), len);
    assert_eq!(xyb_out[1].len(), len);
    assert_eq!(xyb_out[2].len(), len);

    let cw = w >> 1;
    let ch = h >> 1;
    let odd_w = w & 1 != 0;
    let out_w = w.div_ceil(2);
    let out_h = h.div_ceil(2);
    let y_lut = yuv_y_lut();
    let absorb = -cbrtf_fast_scalar(K_B0);
    let zero_xyb = linear_pixel_to_positive_xyb_scalar([0.0, 0.0, 0.0], absorb);

    let mut next_data = if need_next {
        for s in row0_sum.iter_mut() {
            s.resize(out_w, 0.0f32);
        }
        vec![[0.0f32; 3]; out_w * out_h]
    } else {
        Vec::new()
    };

    for y in 0..h {
        let y_row = &frame.planes[0][y * frame.y_stride..y * frame.y_stride + w];
        let cy0 = (y >> 1).min(ch - 1);
        let cy1 = if y & 1 == 0 {
            cy0.saturating_sub(1)
        } else {
            (cy0 + 1).min(ch - 1)
        };
        let cb0 = &frame.planes[1][cy0 * frame.c_stride..cy0 * frame.c_stride + cw];
        let cb1 = &frame.planes[1][cy1 * frame.c_stride..cy1 * frame.c_stride + cw];
        let cr0 = &frame.planes[2][cy0 * frame.c_stride..cy0 * frame.c_stride + cw];
        let cr1 = &frame.planes[2][cy1 * frame.c_stride..cy1 * frame.c_stride + cw];

        let ds_mode = if !need_next {
            RowDownscale::None
        } else if y & 1 == 0 {
            if y + 1 < h {
                RowDownscale::StoreEven
            } else {
                RowDownscale::DuplicateEven
            }
        } else {
            RowDownscale::FinishOdd
        };

        let oy = y >> 1;
        let row_off = y * w;
        let next_row: &mut [[f32; 3]] = match ds_mode {
            RowDownscale::FinishOdd | RowDownscale::DuplicateEven => {
                &mut next_data[oy * out_w..oy * out_w + out_w]
            }
            RowDownscale::None | RowDownscale::StoreEven => &mut [],
        };

        macro_rules! emit_pair {
            ($cx:expr, $cb_l:expr, $cb_m:expr, $cb_r:expr, $cr_l:expr, $cr_m:expr, $cr_r:expr) => {{
                let cx = $cx;
                let x = cx << 1;
                let (lin0, lin1, xyb0, xyb1) = yuv_pair_to_linear_and_xyb_scalar(
                    y_row[x],
                    y_row[x + 1],
                    $cb_l,
                    $cb_m,
                    $cb_r,
                    $cr_l,
                    $cr_m,
                    $cr_r,
                    y_lut,
                    absorb,
                );
                xyb_out[0][row_off + x] = xyb0[0];
                xyb_out[1][row_off + x] = xyb0[1];
                xyb_out[2][row_off + x] = xyb0[2];
                xyb_out[0][row_off + x + 1] = xyb1[0];
                xyb_out[1][row_off + x + 1] = xyb1[1];
                xyb_out[2][row_off + x + 1] = xyb1[2];
                match ds_mode {
                    RowDownscale::None => {}
                    RowDownscale::StoreEven => {
                        row0_sum[0][cx] = (0.0f32 + lin0[0]) + lin1[0];
                        row0_sum[1][cx] = (0.0f32 + lin0[1]) + lin1[1];
                        row0_sum[2][cx] = (0.0f32 + lin0[2]) + lin1[2];
                    }
                    RowDownscale::FinishOdd => {
                        next_row[cx] = [
                            ((row0_sum[0][cx] + lin0[0]) + lin1[0]) * 0.25f32,
                            ((row0_sum[1][cx] + lin0[1]) + lin1[1]) * 0.25f32,
                            ((row0_sum[2][cx] + lin0[2]) + lin1[2]) * 0.25f32,
                        ];
                    }
                    RowDownscale::DuplicateEven => {
                        next_row[cx] = [
                            ((((0.0f32 + lin0[0]) + lin1[0]) + lin0[0]) + lin1[0]) * 0.25f32,
                            ((((0.0f32 + lin0[1]) + lin1[1]) + lin0[1]) + lin1[1]) * 0.25f32,
                            ((((0.0f32 + lin0[2]) + lin1[2]) + lin0[2]) + lin1[2]) * 0.25f32,
                        ];
                    }
                }
            }};
        }

        // Leading chroma column cx = 0 (clamps left neighbour to 0).
        {
            let cb_0 = 3 * i32::from(cb0[0]) + i32::from(cb1[0]);
            let cr_0 = 3 * i32::from(cr0[0]) + i32::from(cr1[0]);
            let next_cx = 1usize.min(cw - 1);
            let cb_r = 3 * i32::from(cb0[next_cx]) + i32::from(cb1[next_cx]);
            let cr_r = 3 * i32::from(cr0[next_cx]) + i32::from(cr1[next_cx]);
            emit_pair!(0, cb_0, cb_0, cb_r, cr_0, cr_0, cr_r);
        }

        let start_tail_cx: usize;
        #[cfg(target_arch = "aarch64")]
        {
            let (s0_ptr, s1_ptr, s2_ptr) = match ds_mode {
                RowDownscale::StoreEven | RowDownscale::FinishOdd => (
                    row0_sum[0].as_mut_ptr(),
                    row0_sum[1].as_mut_ptr(),
                    row0_sum[2].as_mut_ptr(),
                ),
                RowDownscale::None | RowDownscale::DuplicateEven => (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
            };
            let next_row_ptr = match ds_mode {
                RowDownscale::FinishOdd | RowDownscale::DuplicateEven => next_row.as_mut_ptr(),
                RowDownscale::None | RowDownscale::StoreEven => std::ptr::null_mut(),
            };
            // SAFETY: NEON is always available on aarch64. `y_row` has `w >= 2 * cw` bytes,
            // `cb0..cr1` each have `cw` bytes, `xyb_out[0..3]` each have `>= row_off + w`
            // elements, `row0_sum[0..3]` have `out_w >= cw` elements when `StoreEven`/`FinishOdd`,
            // and `next_row` has `out_w >= cw` elements when `FinishOdd`/`DuplicateEven`.
            // `process_interior_row` only reads/writes strictly within those bounds (`cx >= 1`,
            // `cx + 7 <= cw`).
            start_tail_cx = unsafe {
                let o0 = xyb_out[0].as_mut_ptr().add(row_off);
                let o1 = xyb_out[1].as_mut_ptr().add(row_off);
                let o2 = xyb_out[2].as_mut_ptr().add(row_off);
                match ds_mode {
                    RowDownscale::None => neon_yuv::process_interior_row::<{ neon_yuv::DS_NONE }>(
                        y_row.as_ptr(),
                        cb0.as_ptr(),
                        cb1.as_ptr(),
                        cr0.as_ptr(),
                        cr1.as_ptr(),
                        o0,
                        o1,
                        o2,
                        s0_ptr,
                        s1_ptr,
                        s2_ptr,
                        next_row_ptr,
                        cw,
                        absorb,
                    ),
                    RowDownscale::StoreEven => {
                        neon_yuv::process_interior_row::<{ neon_yuv::DS_STORE_EVEN }>(
                            y_row.as_ptr(),
                            cb0.as_ptr(),
                            cb1.as_ptr(),
                            cr0.as_ptr(),
                            cr1.as_ptr(),
                            o0,
                            o1,
                            o2,
                            s0_ptr,
                            s1_ptr,
                            s2_ptr,
                            next_row_ptr,
                            cw,
                            absorb,
                        )
                    }
                    RowDownscale::FinishOdd => {
                        neon_yuv::process_interior_row::<{ neon_yuv::DS_FINISH_ODD }>(
                            y_row.as_ptr(),
                            cb0.as_ptr(),
                            cb1.as_ptr(),
                            cr0.as_ptr(),
                            cr1.as_ptr(),
                            o0,
                            o1,
                            o2,
                            s0_ptr,
                            s1_ptr,
                            s2_ptr,
                            next_row_ptr,
                            cw,
                            absorb,
                        )
                    }
                    RowDownscale::DuplicateEven => {
                        neon_yuv::process_interior_row::<{ neon_yuv::DS_DUP_EVEN }>(
                            y_row.as_ptr(),
                            cb0.as_ptr(),
                            cb1.as_ptr(),
                            cr0.as_ptr(),
                            cr1.as_ptr(),
                            o0,
                            o1,
                            o2,
                            s0_ptr,
                            s1_ptr,
                            s2_ptr,
                            next_row_ptr,
                            cw,
                            absorb,
                        )
                    }
                }
            };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            start_tail_cx = 1;
        }

        if start_tail_cx < cw {
            let mut cb_l = 3 * i32::from(cb0[start_tail_cx - 1]) + i32::from(cb1[start_tail_cx - 1]);
            let mut cr_l = 3 * i32::from(cr0[start_tail_cx - 1]) + i32::from(cr1[start_tail_cx - 1]);
            let mut cb_m = 3 * i32::from(cb0[start_tail_cx]) + i32::from(cb1[start_tail_cx]);
            let mut cr_m = 3 * i32::from(cr0[start_tail_cx]) + i32::from(cr1[start_tail_cx]);
            for cx in start_tail_cx..cw {
                let next_cx = (cx + 1).min(cw - 1);
                let cb_r = 3 * i32::from(cb0[next_cx]) + i32::from(cb1[next_cx]);
                let cr_r = 3 * i32::from(cr0[next_cx]) + i32::from(cr1[next_cx]);
                emit_pair!(cx, cb_l, cb_m, cb_r, cr_l, cr_m, cr_r);
                cb_l = cb_m;
                cr_l = cr_m;
                cb_m = cb_r;
                cr_m = cr_r;
            }
        }

        if odd_w {
            // Matches reference `to_rgb` which leaves column `w - 1` at sRGB `[0.0; 3]`.
            xyb_out[0][row_off + w - 1] = zero_xyb[0];
            xyb_out[1][row_off + w - 1] = zero_xyb[1];
            xyb_out[2][row_off + w - 1] = zero_xyb[2];
            match ds_mode {
                RowDownscale::None => {}
                RowDownscale::StoreEven => {
                    row0_sum[0][cw] = 0.0f32;
                    row0_sum[1][cw] = 0.0f32;
                    row0_sum[2][cw] = 0.0f32;
                }
                RowDownscale::FinishOdd | RowDownscale::DuplicateEven => {
                    next_row[cw] = [0.0f32; 3];
                }
            }
        }
    }

    if need_next {
        Some(Some(LinearRgb::new(next_data, out_w, out_h).ok()?))
    } else {
        Some(None)
    }
}

fn yuv420_fused_matches_reference() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        if !srgb_eotf_matches_upstream() || !xyb_matches_upstream() {
            return false;
        }
        // Probe 1: 16x16 with padded stride covering all 256 luma values + chroma extremes.
        // Probe 2: 19x17 odd dimensions exercising NEON interior, odd-width tail, and odd-height row duplication.
        for &(w, h, y_stride, c_stride) in &[(16usize, 16usize, 24usize, 12usize), (19, 17, 19, 9)] {
            let cw = w >> 1;
            let ch = h >> 1;
            let mut y_plane = vec![0xAAu8; h * y_stride];
            for row in 0..h {
                for col in 0..w {
                    y_plane[row * y_stride + col] = ((row * w + col) % 256) as u8;
                }
            }
            const EXTREMES: [u8; 8] = [0, 16, 64, 128, 192, 240, 255, 137];
            let mut cb_plane = vec![0x55u8; ch * c_stride];
            let mut cr_plane = vec![0x33u8; ch * c_stride];
            for row in 0..ch {
                for col in 0..cw {
                    let idx = row * cw + col;
                    cb_plane[row * c_stride + col] = if idx < EXTREMES.len() {
                        EXTREMES[idx]
                    } else {
                        ((idx * 53 + 17) % 256) as u8
                    };
                    cr_plane[row * c_stride + col] = if idx < EXTREMES.len() {
                        EXTREMES[(idx + 3) % EXTREMES.len()]
                    } else {
                        ((idx * 97 + 211) % 256) as u8
                    };
                }
            }
            let frame = Yuv420Frame {
                planes: [&y_plane, &cb_plane, &cr_plane],
                width: w,
                height: h,
                y_stride,
                c_stride,
            };
            let Some(ref_rgb) = yuv420_to_rgb_reference(frame) else {
                return false;
            };
            let Ok(ref_lin) = LinearRgb::try_from(ref_rgb) else {
                return false;
            };
            let mut ref_xyb = Xyb::from(ref_lin.clone());
            make_positive_xyb(&mut ref_xyb);
            let expected_xyb = xyb_to_planar(&ref_xyb);
            let expected_next = downscale_by_2(&ref_lin);

            let mut actual_xyb: Planes = std::array::from_fn(|_| vec![0.0f32; w * h]);
            let mut row0_sum: [Vec<f32>; 3] = Default::default();
            let Some(Some(actual_next)) =
                yuv420_to_scale0_xyb_and_next_fast(frame, &mut actual_xyb, true, &mut row0_sum)
            else {
                return false;
            };
            for c in 0..3 {
                if expected_xyb[c]
                    .iter()
                    .zip(actual_xyb[c].iter())
                    .any(|(e, a)| e.to_bits() != a.to_bits())
                {
                    return false;
                }
            }
            if expected_next.width() != actual_next.width()
                || expected_next.height() != actual_next.height()
                || expected_next
                    .data()
                    .iter()
                    .zip(actual_next.data().iter())
                    .any(|(e, a)| (0..3).any(|c| e[c].to_bits() != a[c].to_bits()))
            {
                return false;
            }
        }
        true
    })
}

// Get all components in more or less 0..1 range
// Range of Rec2020 with these adjustments:
//  X: 0.017223..0.998838
//  Y: 0.010000..0.855303
//  B: 0.048759..0.989551
// Range of sRGB:
//  X: 0.204594..0.813402
//  Y: 0.010000..0.855308
//  B: 0.272295..0.938012
// The maximum pixel-wise difference has to be <= 1 for the ssim formula to make
// sense.
fn make_positive_xyb(xyb: &mut Xyb) {
    for pix in xyb.data_mut().iter_mut() {
        pix[2] = (pix[2] - pix[1]) + 0.55;
        pix[0] = (pix[0]).mul_add(14.0, 0.42);
        pix[1] += 0.01;
    }
}

fn xyb_to_planar(xyb: &Xyb) -> [Vec<f32>; 3] {
    let mut out1 = vec![0.0f32; xyb.width() * xyb.height()];
    let mut out2 = vec![0.0f32; xyb.width() * xyb.height()];
    let mut out3 = vec![0.0f32; xyb.width() * xyb.height()];
    for (((i, o1), o2), o3) in xyb
        .data()
        .iter()
        .copied()
        .zip(out1.iter_mut())
        .zip(out2.iter_mut())
        .zip(out3.iter_mut())
    {
        *o1 = i[0];
        *o2 = i[1];
        *o3 = i[2];
    }

    [out1, out2, out3]
}

// ============================================================================
// Bit-exact single-threaded NEON RecursiveGaussian Blur (Charalampidis 2016)
// ============================================================================

struct GaussianConsts {
    radius: usize,
    mul_in: [f32; 3],
    mul_prev: [f32; 3],
    vert_mul_prev: [f32; 3],
}

#[inline(always)]
fn fast_mul_add_f64(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

fn compute_gaussian_consts() -> GaussianConsts {
    // Exact port of ssimulacra2 0.5.1 build.rs + yuvxyb_math Matrix::invert/mul_vec.
    const SIGMA: f64 = 1.5_f64;
    let radius = 3.2795_f64.mul_add(SIGMA, 0.2546).round();
    let pi_div_2r = std::f64::consts::PI / (2.0_f64 * radius);
    let omega = [pi_div_2r, 3.0_f64 * pi_div_2r, 5.0_f64 * pi_div_2r];

    let p_1 = 1.0_f64 / (0.5 * omega[0]).tan();
    let p_3 = -1.0_f64 / (0.5 * omega[1]).tan();
    let p_5 = 1.0_f64 / (0.5 * omega[2]).tan();

    let r_1 = p_1 * p_1 / omega[0].sin();
    let r_3 = -p_3 * p_3 / omega[1].sin();
    let r_5 = p_5 * p_5 / omega[2].sin();

    let neg_half_sigma2 = -0.5_f64 * SIGMA * SIGMA;
    let recip_radius = 1.0_f64 / radius;
    let rho = [
        (neg_half_sigma2 * omega[0] * omega[0]).exp() * recip_radius,
        (neg_half_sigma2 * omega[1] * omega[1]).exp() * recip_radius,
        (neg_half_sigma2 * omega[2] * omega[2]).exp() * recip_radius,
    ];

    let d_13 = p_1.mul_add(r_3, -r_1 * p_3);
    let d_35 = p_3.mul_add(r_5, -r_3 * p_5);
    let d_51 = p_5.mul_add(r_1, -r_5 * p_1);

    let recip_d13 = 1.0_f64 / d_13;
    let zeta_15 = d_35 * recip_d13;
    let zeta_35 = d_51 * recip_d13;

    let (s11, s12, s13) = (p_1, p_3, p_5);
    let (s21, s22, s23) = (r_1, r_3, r_5);
    let (s31, s32, s33) = (zeta_15, zeta_35, 1.0);

    let minor_11 = fast_mul_add_f64(s22, s33, -(s32 * s23));
    let minor_12 = fast_mul_add_f64(s21, s33, -(s31 * s23));
    let minor_13 = fast_mul_add_f64(s21, s32, -(s31 * s22));

    let minor_21 = fast_mul_add_f64(s12, s33, -(s32 * s13));
    let minor_22 = fast_mul_add_f64(s11, s33, -(s31 * s13));
    let minor_23 = fast_mul_add_f64(s11, s32, -(s31 * s12));

    let minor_31 = fast_mul_add_f64(s12, s23, -(s22 * s13));
    let minor_32 = fast_mul_add_f64(s11, s23, -(s21 * s13));
    let minor_33 = fast_mul_add_f64(s11, s22, -(s21 * s12));

    let det = fast_mul_add_f64(
        s11,
        minor_11,
        -fast_mul_add_f64(s12, minor_12, -(s13 * minor_13)),
    );

    let inv = [
        [minor_11 / det, -minor_21 / det, minor_31 / det],
        [-minor_12 / det, minor_22 / det, -minor_32 / det],
        [minor_13 / det, -minor_23 / det, minor_33 / det],
    ];

    let gamma = [
        1.0,
        radius.mul_add(radius, -SIGMA * SIGMA),
        zeta_15.mul_add(rho[0], zeta_35 * rho[1]) + rho[2],
    ];

    let beta = [
        fast_mul_add_f64(
            inv[0][0],
            gamma[0],
            fast_mul_add_f64(inv[0][1], gamma[1], inv[0][2] * gamma[2]),
        ),
        fast_mul_add_f64(
            inv[1][0],
            gamma[0],
            fast_mul_add_f64(inv[1][1], gamma[1], inv[1][2] * gamma[2]),
        ),
        fast_mul_add_f64(
            inv[2][0],
            gamma[0],
            fast_mul_add_f64(inv[2][1], gamma[1], inv[2][2] * gamma[2]),
        ),
    ];

    let n2 = [
        -beta[0] * (omega[0] * (radius + 1.0)).cos(),
        -beta[1] * (omega[1] * (radius + 1.0)).cos(),
        -beta[2] * (omega[2] * (radius + 1.0)).cos(),
    ];
    let d1 = [
        -2.0_f64 * omega[0].cos(),
        -2.0_f64 * omega[1].cos(),
        -2.0_f64 * omega[2].cos(),
    ];

    GaussianConsts {
        radius: radius as usize,
        mul_in: [n2[0] as f32, n2[1] as f32, n2[2] as f32],
        mul_prev: [(-d1[0]) as f32, (-d1[1]) as f32, (-d1[2]) as f32],
        vert_mul_prev: [d1[0] as f32, d1[1] as f32, d1[2] as f32],
    }
}

fn fast_gaussian_consts() -> Option<&'static GaussianConsts> {
    static CONSTS: OnceLock<Option<GaussianConsts>> = OnceLock::new();
    CONSTS
        .get_or_init(|| {
            let consts = compute_gaussian_consts();
            if consts.radius != GAUSS_RADIUS {
                return None;
            }
            for (w, h) in [(4usize, 4usize), (9, 9), (39, 21)] {
                let len = w * h;
                let plane: Vec<f32> = (0..len)
                    .map(|i| ((i * 37 + 13) % 251) as f32 / 250.0)
                    .collect();
                let mut upstream = Blur::new(w, h);
                let expected = upstream.blur(&[plane.clone(), plane.clone(), plane.clone()]);
                let mut temp = vec![0.0f32; len];
                let mut actual = vec![0.0f32; len];
                horizontal_pass(&plane, &mut temp, w, h, &consts);
                vertical_pass(&temp, &mut actual, w, h, &consts);
                if expected[0]
                    .iter()
                    .zip(actual.iter())
                    .any(|(e, a)| e.to_bits() != a.to_bits())
                {
                    return None;
                }
            }
            Some(consts)
        })
        .as_ref()
}

enum BlurEngine {
    Fast {
        consts: &'static GaussianConsts,
        temp: Vec<f32>,
        width: usize,
        height: usize,
    },
    Upstream(Blur),
}

impl BlurEngine {
    #[inline]
    fn is_fast(&self) -> bool {
        matches!(self, Self::Fast { .. })
    }

    fn new(width: usize, height: usize) -> Self {
        if let Some(consts) = fast_gaussian_consts() {
            Self::Fast {
                consts,
                temp: vec![0.0f32; width * height],
                width,
                height,
            }
        } else {
            Self::Upstream(Blur::new(width, height))
        }
    }

    fn shrink_to(&mut self, width: usize, height: usize) {
        match self {
            Self::Fast {
                temp,
                width: w,
                height: h,
                ..
            } => {
                temp.truncate(width * height);
                *w = width;
                *h = height;
            }
            Self::Upstream(blur) => blur.shrink_to(width, height),
        }
    }

    fn blur_planes_into(&mut self, input: &Planes, output: &mut Planes, mask: [bool; 3]) {
        match self {
            Self::Fast {
                consts,
                temp,
                width,
                height,
            } => {
                for c in 0..3 {
                    if mask[c] {
                        horizontal_pass(&input[c], temp, *width, *height, consts);
                        vertical_pass(temp, &mut output[c], *width, *height, consts);
                    }
                }
            }
            Self::Upstream(blur) => {
                let res = blur.blur(input);
                for c in 0..3 {
                    if mask[c] {
                        output[c].copy_from_slice(&res[c]);
                    }
                }
            }
        }
    }

    fn blur_planes_in_place(&mut self, planes: &mut Planes, mask: [bool; 3]) {
        match self {
            Self::Fast {
                consts,
                temp,
                width,
                height,
            } => {
                for c in 0..3 {
                    if mask[c] {
                        horizontal_pass(&planes[c], temp, *width, *height, consts);
                        vertical_pass(temp, &mut planes[c], *width, *height, consts);
                    }
                }
            }
            Self::Upstream(blur) => {
                let res = blur.blur(planes);
                for c in 0..3 {
                    if mask[c] {
                        planes[c].copy_from_slice(&res[c]);
                    }
                }
            }
        }
    }

    fn blur_planes_alloc(&mut self, input: &Planes, mask: [bool; 3]) -> Planes {
        match self {
            Self::Fast {
                consts,
                temp,
                width,
                height,
            } => {
                let len = *width * *height;
                std::array::from_fn(|c| {
                    if mask[c] {
                        let mut out = vec![0.0f32; len];
                        horizontal_pass(&input[c], temp, *width, *height, consts);
                        vertical_pass(temp, &mut out, *width, *height, consts);
                        out
                    } else {
                        Vec::new()
                    }
                })
            }
            Self::Upstream(blur) => blur.blur(input),
        }
    }
}

fn horizontal_row_scalar(input: &[f32], output: &mut [f32], width: usize, c: &GaussianConsts) {
    debug_assert_eq!(input.len(), width);
    debug_assert_eq!(output.len(), width);
    let [mi1, mi3, mi5] = c.mul_in;
    let [mp1, mp3, mp5] = c.mul_prev;
    let mut prev_1 = 0.0f32;
    let mut prev_3 = 0.0f32;
    let mut prev_5 = 0.0f32;
    let mut prev2_1 = 0.0f32;
    let mut prev2_3 = 0.0f32;
    let mut prev2_5 = 0.0f32;

    macro_rules! step {
        ($sum:expr) => {{
            let sum = $sum;
            let mut out_1 = sum * mi1;
            let mut out_3 = sum * mi3;
            let mut out_5 = sum * mi5;

            out_1 = (-1.0f32).mul_add(prev2_1, out_1);
            out_3 = (-1.0f32).mul_add(prev2_3, out_3);
            out_5 = (-1.0f32).mul_add(prev2_5, out_5);
            prev2_1 = prev_1;
            prev2_3 = prev_3;
            prev2_5 = prev_5;

            out_1 = mp1.mul_add(prev_1, out_1);
            out_3 = mp3.mul_add(prev_3, out_3);
            out_5 = mp5.mul_add(prev_5, out_5);
            prev_1 = out_1;
            prev_3 = out_3;
            prev_5 = out_5;

            out_1 + out_3 + out_5
        }};
    }

    if width < 2 * GAUSS_RADIUS {
        let mut n = -GAUSS_BIG_N + 1;
        while n < width as isize {
            let left = n - GAUSS_BIG_N - 1;
            let right = n + GAUSS_BIG_N - 1;
            let left_val = if left >= 0 {
                input[left as usize]
            } else {
                0.0f32
            };
            let right_val = if right < width as isize {
                input[right as usize]
            } else {
                0.0f32
            };
            let out = step!(left_val + right_val);
            if n >= 0 {
                output[n as usize] = out;
            }
            n += 1;
        }
        return;
    }

    // Warmup: n = -4..0 -> right = 0..4
    for &rv in &input[..4] {
        let _ = step!(0.0f32 + rv);
    }
    // Left edge: n = 0..6 -> right = 4..10
    for n in 0..6 {
        output[n] = step!(0.0f32 + input[n + 4]);
    }
    // Interior: n = 6..width - 4
    for n in 6..width - 4 {
        output[n] = step!(input[n - 6] + input[n + 4]);
    }
    // Right edge: n = width - 4..width -> left = width - 10..width - 6
    for n in width - 4..width {
        output[n] = step!(input[n - 6] + 0.0f32);
    }
}



fn horizontal_pass(
    input: &[f32],
    output: &mut [f32],
    width: usize,
    height: usize,
    c: &GaussianConsts,
) {
    assert_eq!(input.len(), width * height);
    assert_eq!(output.len(), width * height);

    let mut row = 0usize;
    #[cfg(target_arch = "aarch64")]
    if width >= 2 * GAUSS_RADIUS {
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr();
        while row + 8 <= height {
            // SAFETY: `row + 8 <= height`, `input.len() == output.len() == width * height`,
            // and `width >= 2 * GAUSS_RADIUS`.
            unsafe {
                neon_blur::horizontal_rows_8(
                    in_ptr.add(row * width),
                    out_ptr.add(row * width),
                    width,
                    c,
                );
            }
            row += 8;
        }
        if row + 4 <= height {
            // SAFETY: `row + 4 <= height`, `input.len() == output.len() == width * height`,
            // and `width >= 2 * GAUSS_RADIUS`.
            unsafe {
                neon_blur::horizontal_rows_4(
                    in_ptr.add(row * width),
                    out_ptr.add(row * width),
                    width,
                    c,
                );
            }
            row += 4;
        }
    }

    while row < height {
        let off = row * width;
        horizontal_row_scalar(&input[off..off + width], &mut output[off..off + width], width, c);
        row += 1;
    }
}

fn vertical_strip_scalar<const COLS: usize>(
    input: &[f32],
    output: &mut [f32],
    x: usize,
    width: usize,
    height: usize,
    c: &GaussianConsts,
) {
    debug_assert!(x + COLS <= width);
    let [vi1, vi3, vi5] = c.mul_in;
    let [vp1, vp3, vp5] = c.vert_mul_prev;

    let mut prev1 = [0.0f32; COLS];
    let mut prev3 = [0.0f32; COLS];
    let mut prev5 = [0.0f32; COLS];
    let mut prev2_1 = [0.0f32; COLS];
    let mut prev2_3 = [0.0f32; COLS];
    let mut prev2_5 = [0.0f32; COLS];

    macro_rules! step_col {
        ($i:expr, $sum:expr) => {{
            let i = $i;
            let sum = $sum;
            let p1 = prev1[i];
            let p3 = prev3[i];
            let p5 = prev5[i];
            let o1 = sum.mul_add(vi1, -p1.mul_add(vp1, prev2_1[i]));
            let o3 = sum.mul_add(vi3, -p3.mul_add(vp3, prev2_3[i]));
            let o5 = sum.mul_add(vi5, -p5.mul_add(vp5, prev2_5[i]));
            prev2_1[i] = p1;
            prev2_3[i] = p3;
            prev2_5[i] = p5;
            prev1[i] = o1;
            prev3[i] = o3;
            prev5[i] = o5;
            o1 + o3 + o5
        }};
    }

    if height < 2 * GAUSS_RADIUS {
        let zeroes = [0.0f32; COLS];
        let mut n = -GAUSS_BIG_N + 1;
        while n < height as isize {
            let top = n - GAUSS_BIG_N - 1;
            let bottom = n + GAUSS_BIG_N - 1;
            let top_row = if top >= 0 {
                &input[top as usize * width + x..][..COLS]
            } else {
                &zeroes
            };
            let bot_row = if bottom < height as isize {
                &input[bottom as usize * width + x..][..COLS]
            } else {
                &zeroes
            };
            if n >= 0 {
                let out_row = &mut output[n as usize * width + x..][..COLS];
                for i in 0..COLS {
                    out_row[i] = step_col!(i, top_row[i] + bot_row[i]);
                }
            } else {
                for i in 0..COLS {
                    let _ = step_col!(i, top_row[i] + bot_row[i]);
                }
            }
            n += 1;
        }
        return;
    }

    for r in 0..4usize {
        let bot = &input[r * width + x..][..COLS];
        for i in 0..COLS {
            let _ = step_col!(i, 0.0f32 + bot[i]);
        }
    }
    for n in 0..6usize {
        let bot = &input[(n + 4) * width + x..][..COLS];
        let out = &mut output[n * width + x..][..COLS];
        for i in 0..COLS {
            out[i] = step_col!(i, 0.0f32 + bot[i]);
        }
    }
    for n in 6..height - 4 {
        let top = &input[(n - 6) * width + x..][..COLS];
        let bot = &input[(n + 4) * width + x..][..COLS];
        let out = &mut output[n * width + x..][..COLS];
        for i in 0..COLS {
            out[i] = step_col!(i, top[i] + bot[i]);
        }
    }
    for n in height - 4..height {
        let top = &input[(n - 6) * width + x..][..COLS];
        let out = &mut output[n * width + x..][..COLS];
        for i in 0..COLS {
            out[i] = step_col!(i, top[i] + 0.0f32);
        }
    }
}

fn vertical_pass(
    input: &[f32],
    output: &mut [f32],
    width: usize,
    height: usize,
    c: &GaussianConsts,
) {
    assert_eq!(input.len(), width * height);
    assert_eq!(output.len(), width * height);

    let mut x = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        while x + 16 <= width {
            // SAFETY: `x + 16 <= width` and `input.len() == output.len() == width * height`.
            unsafe {
                neon_blur::vertical_strip::<4>(input, output, x, width, height, c);
            }
            x += 16;
        }
        while x + 4 <= width {
            // SAFETY: `x + 4 <= width` and `input.len() == output.len() == width * height`.
            unsafe {
                neon_blur::vertical_strip::<1>(input, output, x, width, height, c);
            }
            x += 4;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        while x + 32 <= width {
            vertical_strip_scalar::<32>(input, output, x, width, height, c);
            x += 32;
        }
    }
    while x < width {
        vertical_strip_scalar::<1>(input, output, x, width, height, c);
        x += 1;
    }
}

// ============================================================================
// Downscale and Error Maps (exact upstream reduction order)
// ============================================================================

fn downscale_by_2(in_data: &LinearRgb) -> LinearRgb {
    let in_w = in_data.width();
    let in_h = in_data.height();
    let out_w = in_w.div_ceil(2);
    let out_h = in_h.div_ceil(2);
    let mut out_data = vec![[0.0f32; 3]; out_w * out_h];
    let src = in_data.data();
    let full_pairs = in_w / 2;
    let odd_w = in_w & 1 != 0;

    for oy in 0..out_h {
        let y0 = oy * 2;
        let y1 = (y0 + 1).min(in_h - 1);
        let row0 = &src[y0 * in_w..y0 * in_w + in_w];
        let row1 = &src[y1 * in_w..y1 * in_w + in_w];
        let dst = &mut out_data[oy * out_w..oy * out_w + out_w];

        for ox in 0..full_pairs {
            let x = ox * 2;
            let p00 = row0[x];
            let p01 = row0[x + 1];
            let p10 = row1[x];
            let p11 = row1[x + 1];
            dst[ox] = [
                ((((0.0f32 + p00[0]) + p01[0]) + p10[0]) + p11[0]) * 0.25f32,
                ((((0.0f32 + p00[1]) + p01[1]) + p10[1]) + p11[1]) * 0.25f32,
                ((((0.0f32 + p00[2]) + p01[2]) + p10[2]) + p11[2]) * 0.25f32,
            ];
        }
        if odd_w {
            let x = in_w - 1;
            let p0 = row0[x];
            let p1 = row1[x];
            dst[full_pairs] = [
                ((((0.0f32 + p0[0]) + p0[0]) + p1[0]) + p1[0]) * 0.25f32,
                ((((0.0f32 + p0[1]) + p0[1]) + p1[1]) + p1[1]) * 0.25f32,
                ((((0.0f32 + p0[2]) + p0[2]) + p1[2]) + p1[2]) * 0.25f32,
            ];
        }
    }

    LinearRgb::new(out_data, out_w, out_h).expect("Resolution and data size match")
}

fn ssim_map(
    width: usize,
    height: usize,
    m1: &[Vec<f32>; 3],
    m2: &[Vec<f32>; 3],
    s11: &[Vec<f32>; 3],
    s22: &[Vec<f32>; 3],
    s12: &[Vec<f32>; 3],
    needs: [ChannelNeeds; 3],
) -> [f64; 3 * 2] {
    const C2: f32 = 0.0009f32;

    let len = width * height;
    let one_per_pixels = 1.0f64 / len as f64;
    let mut plane_averages = [0f64; 3 * 2];

    for c in 0..3 {
        if !needs[c].ssim {
            continue;
        }
        let pm1 = &m1[c][..len];
        let pm2 = &m2[c][..len];
        let ps11 = &s11[c][..len];
        let ps22 = &s22[c][..len];
        let ps12 = &s12[c][..len];

        let mut sum1 = [0.0f64; 2];
        let mut i = 0usize;

        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let p_m1 = pm1.as_ptr();
            let p_m2 = pm2.as_ptr();
            let p_s11 = ps11.as_ptr();
            let p_s22 = ps22.as_ptr();
            let p_s12 = ps12.as_ptr();
            // SAFETY: NEON is always available on aarch64; `i + 4 <= len` stays within all 5 slices.
            unsafe {
                let one = vdupq_n_f32(1.0);
                let two = vdupq_n_f32(2.0);
                let c2 = vdupq_n_f32(C2);
                while i + 4 <= len {
                    let mu1 = vld1q_f32(p_m1.add(i));
                    let mu2 = vld1q_f32(p_m2.add(i));
                    let mu11 = vmulq_f32(mu1, mu1);
                    let mu22 = vmulq_f32(mu2, mu2);
                    let mu12 = vmulq_f32(mu1, mu2);
                    let mu_diff = vsubq_f32(mu1, mu2);
                    let num_m = vfmaq_f32(one, mu_diff, vnegq_f32(mu_diff));
                    let num_s = vfmaq_f32(c2, two, vsubq_f32(vld1q_f32(p_s12.add(i)), mu12));
                    let denom_s = vaddq_f32(
                        vaddq_f32(
                            vsubq_f32(vld1q_f32(p_s11.add(i)), mu11),
                            vsubq_f32(vld1q_f32(p_s22.add(i)), mu22),
                        ),
                        c2,
                    );
                    let ratio = vdivq_f32(vmulq_f32(num_m, num_s), denom_s);
                    let mut r_arr = [0.0f32; 4];
                    vst1q_f32(r_arr.as_mut_ptr(), ratio);
                    for r in r_arr {
                        let d = (1.0f64 - f64::from(r)).max(0.0);
                        sum1[0] += d;
                        sum1[1] += d.powi(4);
                    }
                    i += 4;
                }
            }
        }

        while i < len {
            let mu1 = pm1[i];
            let mu2 = pm2[i];
            let mu11 = mu1 * mu1;
            let mu22 = mu2 * mu2;
            let mu12 = mu1 * mu2;
            let mu_diff = mu1 - mu2;

            // Correction applied compared to the original SSIM formula, which has:
            //   luma_err = 2 * mu1 * mu2 / (mu1^2 + mu2^2)
            //            = 1 - (mu1 - mu2)^2 / (mu1^2 + mu2^2)
            let num_m = mu_diff.mul_add(-mu_diff, 1.0f32);
            let num_s = 2f32.mul_add(ps12[i] - mu12, C2);
            let denom_s = (ps11[i] - mu11) + (ps22[i] - mu22) + C2;
            // Use 1 - SSIM' so it becomes an error score instead of a quality
            // index. This makes it make sense to compute an L_4 norm.
            let mut d = 1.0f64 - f64::from((num_m * num_s) / denom_s);
            d = d.max(0.0);
            sum1[0] += d;
            sum1[1] += d.powi(4);
            i += 1;
        }
        plane_averages[c * 2] = one_per_pixels * sum1[0];
        plane_averages[c * 2 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
    }

    plane_averages
}

fn edge_diff_map(
    width: usize,
    height: usize,
    img1: &[Vec<f32>; 3],
    mu1: &[Vec<f32>; 3],
    img2: &[Vec<f32>; 3],
    mu2: &[Vec<f32>; 3],
    needs: [ChannelNeeds; 3],
) -> [f64; 3 * 4] {
    let len = width * height;
    let one_per_pixels = 1.0f64 / len as f64;
    let mut plane_averages = [0f64; 3 * 4];

    for c in 0..3 {
        if !needs[c].edge {
            continue;
        }
        let pi1 = &img1[c][..len];
        let pi2 = &img2[c][..len];
        let pm1 = &mu1[c][..len];
        let pm2 = &mu2[c][..len];

        let mut sum1 = [0.0f64; 4];
        let mut i = 0usize;

        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let p_i1 = pi1.as_ptr();
            let p_i2 = pi2.as_ptr();
            let p_m1 = pm1.as_ptr();
            let p_m2 = pm2.as_ptr();
            // SAFETY: NEON is always available on aarch64; `i + 4 <= len` stays within all 4 slices.
            unsafe {
                let one64 = vdupq_n_f64(1.0);
                while i + 4 <= len {
                    let a2 = vabsq_f32(vsubq_f32(vld1q_f32(p_i2.add(i)), vld1q_f32(p_m2.add(i))));
                    let a1 = vabsq_f32(vsubq_f32(vld1q_f32(p_i1.add(i)), vld1q_f32(p_m1.add(i))));
                    let d_lo = vsubq_f64(
                        vdivq_f64(
                            vaddq_f64(one64, vcvt_f64_f32(vget_low_f32(a2))),
                            vaddq_f64(one64, vcvt_f64_f32(vget_low_f32(a1))),
                        ),
                        one64,
                    );
                    let d_hi = vsubq_f64(
                        vdivq_f64(
                            vaddq_f64(one64, vcvt_high_f64_f32(a2)),
                            vaddq_f64(one64, vcvt_high_f64_f32(a1)),
                        ),
                        one64,
                    );
                    let mut d_arr = [0.0f64; 4];
                    vst1q_f64(d_arr.as_mut_ptr(), d_lo);
                    vst1q_f64(d_arr.as_mut_ptr().add(2), d_hi);
                    for d1 in d_arr {
                        let artifact = d1.max(0.0);
                        sum1[0] += artifact;
                        sum1[1] += artifact.powi(4);

                        let detail_lost = (-d1).max(0.0);
                        sum1[2] += detail_lost;
                        sum1[3] += detail_lost.powi(4);
                    }
                    i += 4;
                }
            }
        }

        while i < len {
            let d1: f64 = (1.0 + f64::from((pi2[i] - pm2[i]).abs()))
                / (1.0 + f64::from((pi1[i] - pm1[i]).abs()))
                - 1.0;

            // d1 > 0: distorted has an edge where original is smooth
            //         (indicating ringing, color banding, blockiness, etc)
            let artifact = d1.max(0.0);
            sum1[0] += artifact;
            sum1[1] += artifact.powi(4);

            // d1 < 0: original has an edge where distorted is smooth
            //         (indicating smoothing, blurring, smearing, etc)
            let detail_lost = (-d1).max(0.0);
            sum1[2] += detail_lost;
            sum1[3] += detail_lost.powi(4);
            i += 1;
        }
        plane_averages[c * 4] = one_per_pixels * sum1[0];
        plane_averages[c * 4 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
        plane_averages[c * 4 + 2] = one_per_pixels * sum1[2];
        plane_averages[c * 4 + 3] = (one_per_pixels * sum1[3]).sqrt().sqrt();
    }

    plane_averages
}

#[derive(Debug, Clone, Default)]
struct Msssim {
    pub scales: Vec<MsssimScale>,
}

#[derive(Debug, Clone, Copy, Default)]
struct MsssimScale {
    pub avg_ssim: [f64; 3 * 2],
    pub avg_edgediff: [f64; 3 * 4],
}

impl Msssim {
    // The final score is based on a weighted sum of 108 sub-scores:
    // - for 6 scales (1:1 to 1:32, downsampled in linear RGB)
    // - for 3 components (X, Y, B-Y, rescaled to 0..1 range)
    // - using 2 norms (the 1-norm and the 4-norm)
    // - over 3 error maps:
    //     - SSIM' (SSIM without the spurious gamma correction term)
    //     - "ringing" (distorted edges where there are no orig edges)
    //     - "blurring" (orig edges where there are no distorted edges)
    #[allow(clippy::too_many_lines)]
    pub fn score(&self) -> f64 {
        let mut ssim = 0.0f64;

        let mut i = 0usize;
        for c in 0..3 {
            for scale in &self.scales {
                for n in 0..2 {
                    ssim = WEIGHT[i].mul_add(scale.avg_ssim[c * 2 + n].abs(), ssim);
                    i += 1;
                    ssim = WEIGHT[i].mul_add(scale.avg_edgediff[c * 4 + n].abs(), ssim);
                    i += 1;
                    ssim = WEIGHT[i].mul_add(scale.avg_edgediff[c * 4 + n + 2].abs(), ssim);
                    i += 1;
                }
            }
        }

        ssim *= 0.956_238_261_683_484_4_f64;
        ssim = (6.248_496_625_763_138e-5 * ssim * ssim).mul_add(
            ssim,
            2.326_765_642_916_932f64.mul_add(ssim, -0.020_884_521_182_843_837 * ssim * ssim),
        );

        if ssim > 0.0f64 {
            ssim = ssim
                .powf(0.627_633_646_783_138_7)
                .mul_add(-10.0f64, 100.0f64);
        } else {
            ssim = 100.0f64;
        }

        ssim
    }
}

