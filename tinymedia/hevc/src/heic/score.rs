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

#[derive(Clone, Copy)]
struct ChannelNeeds {
    ssim: bool,
    edge: bool,
}

impl ChannelNeeds {
    #[inline(always)]
    const fn mean(self) -> bool {
        self.ssim || self.edge
    }
}

#[inline]
fn num_scales(mut w: usize, mut h: usize) -> usize {
    let mut count = 0;
    for level in 0..NUM_SCALES {
        if w < 8 || h < 8 {
            break;
        }
        if level > 0 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        count += 1;
    }
    count
}

#[inline]
fn scale_needs(total_scales: usize, level: usize) -> [ChannelNeeds; 3] {
    std::array::from_fn(|c| {
        let base = (c * total_scales + level) * 6;
        ChannelNeeds {
            ssim: WEIGHT[base] != 0.0 || WEIGHT[base + 3] != 0.0,
            edge: WEIGHT[base + 1] != 0.0
                || WEIGHT[base + 2] != 0.0
                || WEIGHT[base + 4] != 0.0
                || WEIGHT[base + 5] != 0.0,
        }
    })
}

#[inline]
fn max_channel_len(w0: usize, h0: usize, total_scales: usize, c: usize, ssim_only: bool) -> usize {
    let (mut w, mut h) = (w0, h0);
    for level in 0..total_scales {
        if level > 0 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let need = scale_needs(total_scales, level)[c];
        if if ssim_only { need.ssim } else { need.mean() } {
            return w * h;
        }
    }
    0
}

/// Non-owning view of an 8-bit 4:2:0 BT.709 limited-range picture.
#[derive(Clone, Copy)]
pub(super) struct Yuv420Frame<'a> {
    pub planes: [&'a [u8]; 3],
    pub width: usize,
    pub height: usize,
    pub y_stride: usize,
    pub c_stride: usize,
}

impl Yuv420Frame<'_> {
    #[inline]
    fn is_valid(&self) -> bool {
        if self.width < 8 || self.height < 8 {
            return false;
        }
        let cw = self.width >> 1;
        let ch = self.height >> 1;
        if self.y_stride < self.width || self.c_stride < cw {
            return false;
        }
        let y_needed = (self.height - 1) * self.y_stride + self.width;
        let c_needed = (ch - 1) * self.c_stride + cw;
        self.planes[0].len() >= y_needed
            && self.planes[1].len() >= c_needed
            && self.planes[2].len() >= c_needed
    }
}

struct Scale {
    xyb: Planes,
    mean: Planes,
    square: Planes,
}

struct Reference {
    input: [Vec<u8>; 3],
    scales: Vec<Scale>,
}

/// One cache per encode, shared across passes. Dimensions are fixed by
/// the Y4M header. Never key by frame number or by a lossy fingerprint.
#[derive(Default)]
pub(crate) struct ScoreCache {
    state: Mutex<References>,
}

#[derive(Default)]
struct References {
    entries: Vec<Arc<Reference>>,
    previous_miss: Option<[Vec<u8>; 3]>,
}

#[allow(clippy::too_many_arguments)]
fn score_pair_level(
    w: usize,
    h: usize,
    total_scales: usize,
    level: usize,
    blur: &mut BlurEngine,
    x: &mut Planes,
    y: &mut Planes,
    mx: &mut Planes,
    my: &mut Planes,
    xy: &mut Planes,
    result: &mut Msssim,
) {
    let needs = scale_needs(total_scales, level);
    let mean_mask = needs.map(ChannelNeeds::mean);
    let ssim_mask = needs.map(|n| n.ssim);

    blur.shrink_to(w, h);
    blur.blur_planes_into(x, mx, mean_mask);
    blur.blur_planes_into(y, my, mean_mask);
    let avg_edgediff = edge_diff_map(w, h, x, mx, y, my, needs);

    for c in 0..3 {
        if ssim_mask[c] {
            for ((u, v), uv) in x[c].iter_mut().zip(&mut y[c]).zip(&mut xy[c]) {
                *uv = *u * *v;
                *u *= *u;
                *v *= *v;
            }
        }
    }
    blur.blur_planes_in_place(x, ssim_mask);
    blur.blur_planes_in_place(y, ssim_mask);
    blur.blur_planes_in_place(xy, ssim_mask);

    result.scales.push(MsssimScale {
        avg_ssim: ssim_map(w, h, mx, my, x, y, xy, needs),
        avg_edgediff,
    });
}

#[allow(clippy::too_many_arguments)]
fn score_against_reference_level(
    w: usize,
    h: usize,
    total_scales: usize,
    level: usize,
    first: &Scale,
    blur: &mut BlurEngine,
    xyb: &mut Planes,
    mean: &mut Planes,
    square: &mut Planes,
    result: &mut Msssim,
) {
    let needs = scale_needs(total_scales, level);
    let mean_mask = needs.map(ChannelNeeds::mean);
    let ssim_mask = needs.map(|n| n.ssim);

    blur.shrink_to(w, h);
    blur.blur_planes_into(xyb, mean, mean_mask);
    let avg_edgediff = edge_diff_map(w, h, &first.xyb, &first.mean, xyb, mean, needs);

    for c in 0..3 {
        if ssim_mask[c] {
            for ((&f, u), sq) in first.xyb[c]
                .iter()
                .zip(&mut xyb[c])
                .zip(&mut square[c])
            {
                let v = *u;
                *sq = v * v;
                *u = f * v;
            }
        }
    }
    blur.blur_planes_in_place(square, ssim_mask);
    blur.blur_planes_in_place(xyb, ssim_mask);

    result.scales.push(MsssimScale {
        avg_ssim: ssim_map(
            w,
            h,
            &first.mean,
            mean,
            &first.square,
            square,
            xyb,
            needs,
        ),
        avg_edgediff,
    });
}

/// Camera frames rarely repeat. Keep only the next (quarter-size) linear
/// image while processing a scale, then recycle XYB storage for the moments.
/// Blur treats all three planes independently, including the cross product.
pub(super) fn score_pair(src: Rgb, rec: Rgb) -> Option<f64> {
    let mut a = Some(rgb_to_linear(src)?);
    let mut b = Some(rgb_to_linear(rec)?);
    let (w0, h0) = {
        let la = a.as_ref()?;
        let lb = b.as_ref()?;
        let (w, h) = (la.width(), la.height());
        if (w, h) != (lb.width(), lb.height()) || w < 8 || h < 8 {
            return None;
        }
        (w, h)
    };
    let total_scales = num_scales(w0, h0);
    let mut blur = BlurEngine::new(w0, h0);
    let mut x: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut y: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut mx: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut my: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut xy: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });
    let mut result = Msssim::default();

    for level in 0..total_scales {
        let cur_a = a.take()?;
        let cur_b = b.take()?;
        let (w, h) = (cur_a.width(), cur_a.height());
        let len = w * h;
        let more = level + 1 < total_scales;

        for p in &mut x {
            p.truncate(len);
        }
        for p in &mut y {
            p.truncate(len);
        }
        for p in &mut mx {
            p.truncate(len);
        }
        for p in &mut my {
            p.truncate(len);
        }
        for p in &mut xy {
            p.truncate(len);
        }

        linear_to_positive_planar_xyb(&cur_a, &mut x);
        let next_a = more.then(|| downscale_by_2(&cur_a));
        drop(cur_a);

        linear_to_positive_planar_xyb(&cur_b, &mut y);
        let next_b = more.then(|| downscale_by_2(&cur_b));
        drop(cur_b);

        score_pair_level(
            w,
            h,
            total_scales,
            level,
            &mut blur,
            &mut x,
            &mut y,
            &mut mx,
            &mut my,
            &mut xy,
            &mut result,
        );

        let (Some(na), Some(nb)) = (next_a, next_b) else {
            break;
        };
        a = Some(na);
        b = Some(nb);
    }
    Some(result.score())
}

/// GPU-accelerated SSIMULACRA2 scoring via Apple Metal compute shaders.
/// Returns `None` if Metal is unavailable or dimensions are invalid, allowing
/// callers to fall back transparently to CPU `score_yuv420_pair`.
pub(super) fn score_yuv420_pair_metal(
    src: Yuv420Frame<'_>,
    rec: Yuv420Frame<'_>,
) -> Option<f64> {
    if !src.is_valid()
        || !rec.is_valid()
        || src.width != rec.width
        || src.height != rec.height
    {
        return None;
    }
    let consts = fast_gaussian_consts()?;
    let total_scales = num_scales(src.width, src.height);
    if total_scales == 0 {
        return Some(Msssim::default().score());
    }
    let mut needs = [0u8; 18];
    for level in 0..total_scales {
        let sn = scale_needs(total_scales, level);
        for c in 0..3 {
            let mut mask = 0u8;
            if sn[c].edge {
                mask |= 1;
            }
            if sn[c].ssim {
                mask |= 2;
            }
            needs[level * 3 + c] = mask;
        }
    }
    let gauss9 = [
        consts.mul_in[0],
        consts.mul_in[1],
        consts.mul_in[2],
        consts.mul_prev[0],
        consts.mul_prev[1],
        consts.mul_prev[2],
        consts.vert_mul_prev[0],
        consts.vert_mul_prev[1],
        consts.vert_mul_prev[2],
    ];
    let absorb = -cbrtf_fast_scalar(K_B0);
    let (out_ssim, out_edge) = super::metal::ssimulacra2_yuv420_scales(
        src,
        rec,
        total_scales,
        &needs,
        &gauss9,
        absorb,
    )?;
    let mut result = Msssim {
        scales: Vec::with_capacity(total_scales),
    };
    for level in 0..total_scales {
        result.scales.push(MsssimScale {
            avg_ssim: out_ssim[level],
            avg_edgediff: out_edge[level],
        });
    }
    Some(result.score())
}

/// Zero-copy fused BT.709 limited-range YUV420 -> SSIMULACRA2 scoring.
/// Streams Scale 0 directly from YUV420 into positive planar XYB + quarter-size
/// Scale-1 LinearRgb without allocating either full-resolution `Rgb`/`LinearRgb` buffer.
pub(super) fn score_yuv420_pair(src: Yuv420Frame<'_>, rec: Yuv420Frame<'_>) -> Option<f64> {
    if !src.is_valid()
        || !rec.is_valid()
        || src.width != rec.width
        || src.height != rec.height
    {
        return None;
    }
    if !yuv420_fused_matches_reference() {
        return score_pair(
            yuv420_to_rgb_reference(src)?,
            yuv420_to_rgb_reference(rec)?,
        );
    }

    let (w0, h0) = (src.width, src.height);
    let total_scales = num_scales(w0, h0);
    if total_scales == 0 {
        return Some(Msssim::default().score());
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut x: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut y: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut mx: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut my: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut xy: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });
    let mut result = Msssim::default();

    let more0 = total_scales > 1;
    let mut row0_sum: [Vec<f32>; 3] = Default::default();
    let mut a = yuv420_to_scale0_xyb_and_next_fast(src, &mut x, more0, &mut row0_sum)?;
    let mut b = yuv420_to_scale0_xyb_and_next_fast(rec, &mut y, more0, &mut row0_sum)?;
    drop(row0_sum);

    score_pair_level(
        w0,
        h0,
        total_scales,
        0,
        &mut blur,
        &mut x,
        &mut y,
        &mut mx,
        &mut my,
        &mut xy,
        &mut result,
    );

    for level in 1..total_scales {
        let cur_a = a.take()?;
        let cur_b = b.take()?;
        let (w, h) = (cur_a.width(), cur_a.height());
        let len = w * h;
        let more = level + 1 < total_scales;

        for p in &mut x {
            p.truncate(len);
        }
        for p in &mut y {
            p.truncate(len);
        }
        for p in &mut mx {
            p.truncate(len);
        }
        for p in &mut my {
            p.truncate(len);
        }
        for p in &mut xy {
            p.truncate(len);
        }

        linear_to_positive_planar_xyb(&cur_a, &mut x);
        let next_a = more.then(|| downscale_by_2(&cur_a));
        drop(cur_a);

        linear_to_positive_planar_xyb(&cur_b, &mut y);
        let next_b = more.then(|| downscale_by_2(&cur_b));
        drop(cur_b);

        score_pair_level(
            w,
            h,
            total_scales,
            level,
            &mut blur,
            &mut x,
            &mut y,
            &mut mx,
            &mut my,
            &mut xy,
            &mut result,
        );

        let (Some(na), Some(nb)) = (next_a, next_b) else {
            break;
        };
        a = Some(na);
        b = Some(nb);
    }
    Some(result.score())
}

impl ScoreCache {
    pub(crate) fn score(
        &self,
        src: [&[u8]; 3],
        rgb: impl FnOnce() -> Option<Rgb>,
        rec: Rgb,
    ) -> Option<f64> {
        // A 720p source fits one six-scale reference. Keep an extra
        // source only to detect a transition from scrolling to a hold.
        const BUDGET: usize = 48 << 20;
        let (mut w, mut h) = (rec.width(), rec.height());
        let raw = src.iter().map(|p| p.len()).sum::<usize>();
        let mut bytes = raw;
        for level in 0..NUM_SCALES {
            if w < 8 || h < 8 {
                break;
            }
            if level > 0 {
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes += w * h * 36;
        }
        let limit = (BUDGET / bytes).min(8);
        let same = |planes: &[Vec<u8>; 3]| (0..3).all(|c| planes[c] == src[c]);
        // Never wait on another scoring task from a Rayon worker.
        let Ok(mut state) = self.state.try_lock() else {
            return score_pair(rgb()?, rec);
        };
        let reference = if let Some(entry) = state.entries.iter().find(|e| same(&e.input)) {
            entry.clone()
        } else {
            if limit == 1 && bytes + raw <= BUDGET && state.entries.len() == 1 {
                if state.previous_miss.as_ref().is_some_and(same)
                    && Arc::strong_count(&state.entries[0]) == 1
                {
                    state.entries.clear();
                    state.previous_miss = None;
                } else {
                    let last = state.previous_miss.get_or_insert_with(Default::default);
                    for (dst, plane) in last.iter_mut().zip(src) {
                        dst.clear();
                        dst.extend_from_slice(plane);
                    }
                }
            }
            if state.entries.len() >= limit {
                drop(state);
                return score_pair(rgb()?, rec);
            }
            let linear = rgb_to_linear(rgb()?)?;
            let scales = build_reference_scales(linear);
            let entry = Arc::new(Reference {
                input: src.map(<[u8]>::to_vec),
                scales,
            });
            state.entries.push(entry.clone());
            entry
        };
        drop(state);

        let mut linear = rgb_to_linear(rec)?;
        let (w0, h0) = (linear.width(), linear.height());
        let total_scales = num_scales(w0, h0);
        let mut result = Msssim::default();
        if total_scales == 0 {
            return Some(result.score());
        }
        let mut blur = BlurEngine::new(w0, h0);
        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut mean: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut square: Planes = std::array::from_fn(|c| {
            let cap = if blur.is_fast() {
                max_channel_len(w0, h0, total_scales, c, true)
            } else {
                w0 * h0
            };
            vec![0.0f32; cap]
        });

        for level in 0..total_scales {
            let (w, h) = (linear.width(), linear.height());
            let len = w * h;
            let more = level + 1 < total_scales;

            for p in &mut xyb {
                p.truncate(len);
            }
            for p in &mut mean {
                p.truncate(len);
            }
            for p in &mut square {
                p.truncate(len);
            }

            linear_to_positive_planar_xyb(&linear, &mut xyb);
            let next = more.then(|| downscale_by_2(&linear));

            score_against_reference_level(
                w,
                h,
                total_scales,
                level,
                &reference.scales[level],
                &mut blur,
                &mut xyb,
                &mut mean,
                &mut square,
                &mut result,
            );

            let Some(next_linear) = next else {
                break;
            };
            linear = next_linear;
        }
        Some(result.score())
    }

    pub(super) fn score_yuv420(
        &self,
        src: Yuv420Frame<'_>,
        rec: Yuv420Frame<'_>,
    ) -> Option<f64> {
        if !src.is_valid()
            || !rec.is_valid()
            || src.width != rec.width
            || src.height != rec.height
        {
            return None;
        }
        if !yuv420_fused_matches_reference() {
            return self.score(
                src.planes,
                || yuv420_to_rgb_reference(src),
                yuv420_to_rgb_reference(rec)?,
            );
        }
        // A 720p source fits one six-scale reference. Keep an extra
        // source only to detect a transition from scrolling to a hold.
        const BUDGET: usize = 48 << 20;
        let (mut w, mut h) = (rec.width, rec.height);
        let raw = src.planes.iter().map(|p| p.len()).sum::<usize>();
        let mut bytes = raw;
        for level in 0..NUM_SCALES {
            if w < 8 || h < 8 {
                break;
            }
            if level > 0 {
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes += w * h * 36;
        }
        let limit = (BUDGET / bytes).min(8);
        let same = |planes: &[Vec<u8>; 3]| (0..3).all(|c| planes[c] == src.planes[c]);
        // Never wait on another scoring task from a Rayon worker.
        let Ok(mut state) = self.state.try_lock() else {
            return score_yuv420_pair(src, rec);
        };
        let reference = if let Some(entry) = state.entries.iter().find(|e| same(&e.input)) {
            entry.clone()
        } else {
            if limit == 1 && bytes + raw <= BUDGET && state.entries.len() == 1 {
                if state.previous_miss.as_ref().is_some_and(same)
                    && Arc::strong_count(&state.entries[0]) == 1
                {
                    state.entries.clear();
                    state.previous_miss = None;
                } else {
                    let last = state.previous_miss.get_or_insert_with(Default::default);
                    for (dst, plane) in last.iter_mut().zip(src.planes) {
                        dst.clear();
                        dst.extend_from_slice(plane);
                    }
                }
            }
            if state.entries.len() >= limit {
                drop(state);
                return score_yuv420_pair(src, rec);
            }
            let scales = build_reference_scales_from_yuv420(src)?;
            let entry = Arc::new(Reference {
                input: src.planes.map(<[u8]>::to_vec),
                scales,
            });
            state.entries.push(entry.clone());
            entry
        };
        drop(state);

        let (w0, h0) = (rec.width, rec.height);
        let total_scales = num_scales(w0, h0);
        let mut result = Msssim::default();
        if total_scales == 0 {
            return Some(result.score());
        }
        let mut blur = BlurEngine::new(w0, h0);
        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut mean: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut square: Planes = std::array::from_fn(|c| {
            let cap = if blur.is_fast() {
                max_channel_len(w0, h0, total_scales, c, true)
            } else {
                w0 * h0
            };
            vec![0.0f32; cap]
        });

        let more0 = total_scales > 1;
        let mut row0_sum: [Vec<f32>; 3] = Default::default();
        let mut next = yuv420_to_scale0_xyb_and_next_fast(rec, &mut xyb, more0, &mut row0_sum)?;
        drop(row0_sum);

        score_against_reference_level(
            w0,
            h0,
            total_scales,
            0,
            &reference.scales[0],
            &mut blur,
            &mut xyb,
            &mut mean,
            &mut square,
            &mut result,
        );

        for level in 1..total_scales {
            let linear = next.take()?;
            let (w, h) = (linear.width(), linear.height());
            let len = w * h;
            let more = level + 1 < total_scales;

            for p in &mut xyb {
                p.truncate(len);
            }
            for p in &mut mean {
                p.truncate(len);
            }
            for p in &mut square {
                p.truncate(len);
            }

            linear_to_positive_planar_xyb(&linear, &mut xyb);
            next = more.then(|| downscale_by_2(&linear));
            drop(linear);

            score_against_reference_level(
                w,
                h,
                total_scales,
                level,
                &reference.scales[level],
                &mut blur,
                &mut xyb,
                &mut mean,
                &mut square,
                &mut result,
            );
        }
        Some(result.score())
    }
}

fn build_reference_scales(mut linear: LinearRgb) -> Vec<Scale> {
    let (w0, h0) = (linear.width(), linear.height());
    let total_scales = num_scales(w0, h0);
    let mut scales = Vec::with_capacity(total_scales);
    if total_scales == 0 {
        return scales;
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut mul: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });

    for level in 0..total_scales {
        let (w, h) = (linear.width(), linear.height());
        let len = w * h;
        let more = level + 1 < total_scales;
        for plane in &mut mul {
            plane.truncate(len);
        }
        blur.shrink_to(w, h);

        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; len]);
        linear_to_positive_planar_xyb(&linear, &mut xyb);
        let next = more.then(|| downscale_by_2(&linear));

        let needs = scale_needs(total_scales, level);
        let mean_mask = needs.map(ChannelNeeds::mean);
        let ssim_mask = needs.map(|n| n.ssim);

        for c in 0..3 {
            if ssim_mask[c] {
                for (&p, o) in xyb[c].iter().zip(&mut mul[c]) {
                    *o = p * p;
                }
            }
        }
        let square = blur.blur_planes_alloc(&mul, ssim_mask);
        let mean = blur.blur_planes_alloc(&xyb, mean_mask);
        scales.push(Scale { xyb, mean, square });

        let Some(next_linear) = next else {
            break;
        };
        linear = next_linear;
    }
    scales
}

fn build_reference_scales_from_yuv420(src: Yuv420Frame<'_>) -> Option<Vec<Scale>> {
    let (w0, h0) = (src.width, src.height);
    let total_scales = num_scales(w0, h0);
    let mut scales = Vec::with_capacity(total_scales);
    if total_scales == 0 {
        return Some(scales);
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut mul: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });

    let more0 = total_scales > 1;
    let mut xyb0: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut row0_sum: [Vec<f32>; 3] = Default::default();
    let mut next = yuv420_to_scale0_xyb_and_next_fast(src, &mut xyb0, more0, &mut row0_sum)?;
    drop(row0_sum);

    let needs0 = scale_needs(total_scales, 0);
    let mean_mask0 = needs0.map(ChannelNeeds::mean);
    let ssim_mask0 = needs0.map(|n| n.ssim);
    for c in 0..3 {
        if ssim_mask0[c] {
            for (&p, o) in xyb0[c].iter().zip(&mut mul[c]) {
                *o = p * p;
            }
        }
    }
    let square0 = blur.blur_planes_alloc(&mul, ssim_mask0);
    let mean0 = blur.blur_planes_alloc(&xyb0, mean_mask0);
    scales.push(Scale {
        xyb: xyb0,
        mean: mean0,
        square: square0,
    });

    for level in 1..total_scales {
        let linear = next.take()?;
        let (w, h) = (linear.width(), linear.height());
        let len = w * h;
        let more = level + 1 < total_scales;
        for plane in &mut mul {
            plane.truncate(len);
        }
        blur.shrink_to(w, h);

        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; len]);
        linear_to_positive_planar_xyb(&linear, &mut xyb);
        next = more.then(|| downscale_by_2(&linear));
        drop(linear);

        let needs = scale_needs(total_scales, level);
        let mean_mask = needs.map(ChannelNeeds::mean);
        let ssim_mask = needs.map(|n| n.ssim);

        for c in 0..3 {
            if ssim_mask[c] {
                for (&p, o) in xyb[c].iter().zip(&mut mul[c]) {
                    *o = p * p;
                }
            }
        }
        let square = blur.blur_planes_alloc(&mul, ssim_mask);
        let mean = blur.blur_planes_alloc(&xyb, mean_mask);
        scales.push(Scale { xyb, mean, square });
    }
    Some(scales)
}

// ============================================================================
// Bit-exact sRGB EOTF (Rgb -> LinearRgb)
// ============================================================================

const SRGB_ALPHA: f32 = 1.055_010_7;
const SRGB_BETA: f32 = 0.003_041_282_5;
const SRGB_THRESH: f32 = 12.92 * SRGB_BETA;
const SRGB_ALPHA_MINUS_1: f32 = SRGB_ALPHA - 1.0;

#[inline(always)]
fn yuvxyb_mul_add_f32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn yuvxyb_poly5_scalar(x: f32, c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32) -> f32 {
    let p = yuvxyb_mul_add_f32(x, c5, c4);
    let p = yuvxyb_mul_add_f32(x, p, c3);
    let p = yuvxyb_mul_add_f32(x, p, c2);
    let p = yuvxyb_mul_add_f32(x, p, c1);
    yuvxyb_mul_add_f32(x, p, c0)
}

#[inline(always)]
fn yuvxyb_powf_fast_scalar(x: f32, y: f32) -> f32 {
    // Matches yuvxyb_math::powf (default `fastmath` feature).
    let x_bits = x.to_bits() as i32;
    let exp = (((x_bits & 0x7F80_0000_i32) >> 23_i32) - 127_i32) as f32;
    let mant = f32::from_bits(((x_bits & 0x007F_FFFF_i32) | 0x3F80_0000_i32) as u32);
    let log2_poly = yuvxyb_poly5_scalar(
        mant,
        3.115_79,
        -3.324_199,
        2.598_845_2,
        -1.231_530_3,
        3.182_133_7E-1,
        -3.443_600_6E-2,
    );
    let z = (log2_poly * (mant - 1.0) + exp) * y;
    let z = z.clamp(-126.99999, 129.0);
    // SAFETY: `z` is clamped to `[-126.99999, 129.0]`, so `z - 0.5` is in `[-127.49999, 128.5]`.
    let ipart: i32 = unsafe { (z - 0.5).to_int_unchecked() };
    let fpart = z - ipart as f32;
    let expi = f32::from_bits(((ipart + 127_i32) << 23_i32) as u32);
    let expf = yuvxyb_poly5_scalar(
        fpart,
        9.999_999_4E-1,
        6.931_531E-1,
        2.401_536_1E-1,
        5.582_631_8E-2,
        8.989_34E-3,
        1.877_576_7E-3,
    );
    expi * expf
}

#[inline(always)]
fn srgb_eotf_scalar(x: f32) -> f32 {
    let x = x.max(0.0);
    if x < SRGB_THRESH {
        x / 12.92
    } else {
        yuvxyb_powf_fast_scalar((x + SRGB_ALPHA_MINUS_1) / SRGB_ALPHA, 2.4)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn neon_poly5_no_fma(
    x: std::arch::aarch64::float32x4_t,
    c0: std::arch::aarch64::float32x4_t,
    c1: std::arch::aarch64::float32x4_t,
    c2: std::arch::aarch64::float32x4_t,
    c3: std::arch::aarch64::float32x4_t,
    c4: std::arch::aarch64::float32x4_t,
    c5: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::{vaddq_f32, vmulq_f32};
    unsafe {
        // yuvxyb_math::multiply_add uses separate `a * b + c` on aarch64
        // (because `cfg!(target_feature = "fma")` is x86-only).
        let p = vaddq_f32(vmulq_f32(x, c5), c4);
        let p = vaddq_f32(vmulq_f32(x, p), c3);
        let p = vaddq_f32(vmulq_f32(x, p), c2);
        let p = vaddq_f32(vmulq_f32(x, p), c1);
        vaddq_f32(vmulq_f32(x, p), c0)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn srgb_eotf_neon(flat: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = flat.len();
    let ptr = flat.as_mut_ptr();
    let mut i = 0usize;

    // SAFETY: NEON is always available on aarch64; all pointer accesses stay within `0..len`.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let thresh = vdupq_n_f32(SRGB_THRESH);
        let c12_92 = vdupq_n_f32(12.92);
        let alpha_m1 = vdupq_n_f32(SRGB_ALPHA_MINUS_1);
        let alpha = vdupq_n_f32(SRGB_ALPHA);
        let c2_4 = vdupq_n_f32(2.4);
        let cmin = vdupq_n_f32(-126.99999);
        let cmax = vdupq_n_f32(129.0);
        let mantmask = vdupq_n_u32(0x007F_FFFF_u32);
        let one_bits = vdupq_n_u32(0x3F80_0000_u32);
        let c127 = vdupq_n_s32(127_i32);

        let l0 = vdupq_n_f32(3.115_79);
        let l1 = vdupq_n_f32(-3.324_199);
        let l2 = vdupq_n_f32(2.598_845_2);
        let l3 = vdupq_n_f32(-1.231_530_3);
        let l4 = vdupq_n_f32(3.182_133_7E-1);
        let l5 = vdupq_n_f32(-3.443_600_6E-2);

        let e0 = vdupq_n_f32(9.999_999_4E-1);
        let e1 = vdupq_n_f32(6.931_531E-1);
        let e2 = vdupq_n_f32(2.401_536_1E-1);
        let e3 = vdupq_n_f32(5.582_631_8E-2);
        let e4 = vdupq_n_f32(8.989_34E-3);
        let e5 = vdupq_n_f32(1.877_576_7E-3);

        macro_rules! eval_x4 {
            ($v:expr) => {{
                let x = vmaxnmq_f32($v, zero);
                let lin = vdivq_f32(x, c12_92);
                let base = vdivq_f32(vaddq_f32(x, alpha_m1), alpha);
                // `x >= 0.0` and `alpha_m1 > 0.0`, so `base > 0.0` and bit 31 is always 0.
                let x_bits = vreinterpretq_u32_f32(base);
                let exp = vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vshrq_n_u32::<23>(x_bits)),
                    c127,
                ));
                let mant = vreinterpretq_f32_u32(vbslq_u32(mantmask, x_bits, one_bits));
                let lp = neon_poly5_no_fma(mant, l0, l1, l2, l3, l4, l5);
                let z = vmulq_f32(vaddq_f32(vmulq_f32(lp, vsubq_f32(mant, one)), exp), c2_4);
                let z = vminnmq_f32(vmaxnmq_f32(z, cmin), cmax);
                let ipart = vcvtq_s32_f32(vsubq_f32(z, half));
                let fpart = vsubq_f32(z, vcvtq_f32_s32(ipart));
                let expi = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ipart, c127)));
                let expf = neon_poly5_no_fma(fpart, e0, e1, e2, e3, e4, e5);
                let pw = vmulq_f32(expi, expf);
                vbslq_f32(vcltq_f32(x, thresh), lin, pw)
            }};
        }

        while i + 8 <= len {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            let o0 = eval_x4!(v0);
            let o1 = eval_x4!(v1);
            vst1q_f32(ptr.add(i), o0);
            vst1q_f32(ptr.add(i + 4), o1);
            i += 8;
        }
        if i + 4 <= len {
            let v0 = vld1q_f32(ptr.add(i));
            let o0 = eval_x4!(v0);
            vst1q_f32(ptr.add(i), o0);
            i += 4;
        }
    }

    while i < len {
        flat[i] = srgb_eotf_scalar(flat[i]);
        i += 1;
    }
}

fn srgb_eotf_inplace(data: &mut [[f32; 3]]) {
    // SAFETY: `[f32; 3]` has the same alignment as `f32` and contiguous layout of 3 `f32`s.
    let flat = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len() * 3)
    };
    #[cfg(target_arch = "aarch64")]
    {
        srgb_eotf_neon(flat);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in flat {
            *v = srgb_eotf_scalar(*v);
        }
    }
}

fn srgb_eotf_matches_upstream() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        let probe: Vec<[f32; 3]> = vec![
            [0.0, -0.0, -0.1],
            [0.001, 0.01, 0.039],
            [0.039_28, 0.039_29, 0.04],
            [0.1, 0.25, 0.5],
            [0.73, 0.99, 1.0],
            [1.0 / 255.0, 10.0 / 255.0, 128.0 / 255.0],
        ];
        let Ok(rgb) = Rgb::new(
            probe.clone(),
            probe.len(),
            1,
            TransferCharacteristic::SRGB,
            ColorPrimaries::BT709,
        ) else {
            return false;
        };
        let Ok(expected) = LinearRgb::try_from(rgb) else {
            return false;
        };
        let mut actual = probe;
        srgb_eotf_inplace(&mut actual);
        expected
            .data()
            .iter()
            .zip(actual.iter())
            .all(|(e, a)| (0..3).all(|c| e[c].to_bits() == a[c].to_bits()))
    })
}

fn rgb_to_linear(rgb: Rgb) -> Option<LinearRgb> {
    if rgb.transfer() == TransferCharacteristic::SRGB
        && rgb.primaries() == ColorPrimaries::BT709
        && srgb_eotf_matches_upstream()
    {
        let width = rgb.width();
        let height = rgb.height();
        let mut data = rgb.into_data();
        srgb_eotf_inplace(&mut data);
        LinearRgb::new(data, width, height).ok()
    } else {
        LinearRgb::try_from(rgb).ok()
    }
}

// ============================================================================
// Bit-exact fused LinearRgb -> positive planar XYB
// ============================================================================

const K_M02: f32 = 0.078f32;
const K_M00: f32 = 0.30f32;
const K_M01: f32 = 1.0f32 - K_M02 - K_M00;

const K_M12: f32 = 0.078f32;
const K_M10: f32 = 0.23f32;
const K_M11: f32 = 1.0f32 - K_M12 - K_M10;

const K_M20: f32 = 0.243_422_69_f32;
const K_M21: f32 = 0.204_767_45_f32;
const K_M22: f32 = 1.0f32 - K_M20 - K_M21;

const K_B0: f32 = 0.003_793_073_4_f32;

#[inline(always)]
fn cbrtf_init_approx(x: f32) -> f32 {
    // Matches yuvxyb_math::cbrtf (default `fastmath` feature, FreeBSD s_cbrtf.c).
    const B1: u32 = 709_958_130;
    let ui = x.to_bits();
    let hx = (ui & 0x7FFF_FFFF) / 3 + B1;
    f32::from_bits((ui & 0x8000_0000) | hx)
}

#[inline(always)]
fn cbrtf_fast_scalar(x: f32) -> f32 {
    let mut t = f64::from(cbrtf_init_approx(x));
    let xf = f64::from(x);
    let mut r = t * t * t;
    t = t * (xf + xf + r) / (xf + r + r);
    r = t * t * t;
    t = t * (xf + xf + r) / (xf + r + r);
    t as f32
}

#[inline(always)]
fn linear_pixel_to_positive_xyb_scalar(rgb: [f32; 3], absorb: f32) -> [f32; 3] {
    let mut m0 = K_M00.mul_add(rgb[0], K_M01.mul_add(rgb[1], K_M02.mul_add(rgb[2], K_B0)));
    let mut m1 = K_M10.mul_add(rgb[0], K_M11.mul_add(rgb[1], K_M12.mul_add(rgb[2], K_B0)));
    let mut m2 = K_M20.mul_add(rgb[0], K_M21.mul_add(rgb[1], K_M22.mul_add(rgb[2], K_B0)));
    if m0 < 0.0 {
        m0 = 0.0;
    }
    if m1 < 0.0 {
        m1 = 0.0;
    }
    if m2 < 0.0 {
        m2 = 0.0;
    }
    m0 = cbrtf_fast_scalar(m0) + absorb;
    m1 = cbrtf_fast_scalar(m1) + absorb;
    m2 = cbrtf_fast_scalar(m2) + absorb;

    let x = 0.5f32 * (m0 - m1);
    let y = 0.5f32 * (m0 + m1);
    let b = m2;
    [x.mul_add(14.0, 0.42), y + 0.01, (b - y) + 0.55]
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn cbrtf_init_approx_x4_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let ui = vreinterpretq_u32_f32(x);
        let abs_ui = vreinterpretq_s32_u32(vandq_u32(ui, vdupq_n_u32(0x7FFF_FFFF)));
        // `0x2AAA_AAAB == (2^31 + 1) / 3`. For all `0 <= n <= 0x7FFF_FFFF`,
        // `SQDMULH(n, 0x2AAA_AAAB) == floor(2 * n * 0x2AAA_AAAB / 2^32) == n / 3` bit-exact.
        let q = vreinterpretq_u32_s32(vqdmulhq_s32(abs_ui, vdupq_n_s32(0x2AAA_AAAB)));
        let hx = vaddq_u32(q, vdupq_n_u32(709_958_130));
        let sign = vandq_u32(ui, vdupq_n_u32(0x8000_0000));
        vreinterpretq_f32_u32(vorrq_u32(sign, hx))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn cbrtf_fast_3x4_neon(
    x0: std::arch::aarch64::float32x4_t,
    x1: std::arch::aarch64::float32x4_t,
    x2: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let t0_v = cbrtf_init_approx_x4_neon(x0);
        let t1_v = cbrtf_init_approx_x4_neon(x1);
        let t2_v = cbrtf_init_approx_x4_neon(x2);

        let x0_lo = vcvt_f64_f32(vget_low_f32(x0));
        let x0_hi = vcvt_high_f64_f32(x0);
        let x1_lo = vcvt_f64_f32(vget_low_f32(x1));
        let x1_hi = vcvt_high_f64_f32(x1);
        let x2_lo = vcvt_f64_f32(vget_low_f32(x2));
        let x2_hi = vcvt_high_f64_f32(x2);

        let mut t0_lo = vcvt_f64_f32(vget_low_f32(t0_v));
        let mut t0_hi = vcvt_high_f64_f32(t0_v);
        let mut t1_lo = vcvt_f64_f32(vget_low_f32(t1_v));
        let mut t1_hi = vcvt_high_f64_f32(t1_v);
        let mut t2_lo = vcvt_f64_f32(vget_low_f32(t2_v));
        let mut t2_hi = vcvt_high_f64_f32(t2_v);

        let x0_2_lo = vaddq_f64(x0_lo, x0_lo);
        let x0_2_hi = vaddq_f64(x0_hi, x0_hi);
        let x1_2_lo = vaddq_f64(x1_lo, x1_lo);
        let x1_2_hi = vaddq_f64(x1_hi, x1_hi);
        let x2_2_lo = vaddq_f64(x2_lo, x2_lo);
        let x2_2_hi = vaddq_f64(x2_hi, x2_hi);

        macro_rules! halley_step {
            ($t:expr, $x:expr, $x2:expr) => {{
                let r = vmulq_f64(vmulq_f64($t, $t), $t);
                $t = vdivq_f64(
                    vmulq_f64($t, vaddq_f64($x2, r)),
                    vaddq_f64(vaddq_f64($x, r), r),
                );
            }};
        }

        // Interleave all 6 f64 lanes across 2 Halley iterations to saturate FP dividers.
        halley_step!(t0_lo, x0_lo, x0_2_lo);
        halley_step!(t0_hi, x0_hi, x0_2_hi);
        halley_step!(t1_lo, x1_lo, x1_2_lo);
        halley_step!(t1_hi, x1_hi, x1_2_hi);
        halley_step!(t2_lo, x2_lo, x2_2_lo);
        halley_step!(t2_hi, x2_hi, x2_2_hi);

        halley_step!(t0_lo, x0_lo, x0_2_lo);
        halley_step!(t0_hi, x0_hi, x0_2_hi);
        halley_step!(t1_lo, x1_lo, x1_2_lo);
        halley_step!(t1_hi, x1_hi, x1_2_hi);
        halley_step!(t2_lo, x2_lo, x2_2_lo);
        halley_step!(t2_hi, x2_hi, x2_2_hi);

        (
            vcvt_high_f32_f64(vcvt_f32_f64(t0_lo), t0_hi),
            vcvt_high_f32_f64(vcvt_f32_f64(t1_lo), t1_hi),
            vcvt_high_f32_f64(vcvt_f32_f64(t2_lo), t2_hi),
        )
    }
}

fn linear_to_positive_planar_xyb_fast(data: &[[f32; 3]], out: &mut Planes) {
    let len = data.len();
    assert_eq!(out[0].len(), len);
    assert_eq!(out[1].len(), len);
    assert_eq!(out[2].len(), len);
    let absorb = -cbrtf_fast_scalar(K_B0);

    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let src_ptr = data.as_ptr();
        let o0_ptr = out[0].as_mut_ptr();
        let o1_ptr = out[1].as_mut_ptr();
        let o2_ptr = out[2].as_mut_ptr();
        // SAFETY: NEON is always available on aarch64; `i + 4 <= len` ensures 12 `f32`s
        // in `data` and 4 `f32`s in each output plane are in bounds.
        unsafe {
            let km00 = vdupq_n_f32(K_M00);
            let km01 = vdupq_n_f32(K_M01);
            let km02 = vdupq_n_f32(K_M02);
            let km10 = vdupq_n_f32(K_M10);
            let km11 = vdupq_n_f32(K_M11);
            let km12 = vdupq_n_f32(K_M12);
            let km20 = vdupq_n_f32(K_M20);
            let km21 = vdupq_n_f32(K_M21);
            let km22 = vdupq_n_f32(K_M22);
            let kb0 = vdupq_n_f32(K_B0);
            let zero = vdupq_n_f32(0.0);
            let v_absorb = vdupq_n_f32(absorb);
            let half = vdupq_n_f32(0.5);
            let c14 = vdupq_n_f32(14.0);
            let c042 = vdupq_n_f32(0.42);
            let c001 = vdupq_n_f32(0.01);
            let c055 = vdupq_n_f32(0.55);

            while i + 4 <= len {
                let rgb = vld3q_f32(src_ptr.add(i).cast::<f32>());
                let (r, g, b) = (rgb.0, rgb.1, rgb.2);

                let m0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km02, b), km01, g), km00, r);
                let m1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km12, b), km11, g), km10, r);
                let m2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km22, b), km21, g), km20, r);

                // Exact match to `if m < 0.0 { m = 0.0; }` (preserving -0.0 semantics).
                let m0 = vbslq_f32(vcltq_f32(m0, zero), zero, m0);
                let m1 = vbslq_f32(vcltq_f32(m1, zero), zero, m1);
                let m2 = vbslq_f32(vcltq_f32(m2, zero), zero, m2);

                let (c0, c1, c2) = cbrtf_fast_3x4_neon(m0, m1, m2);
                let m0 = vaddq_f32(c0, v_absorb);
                let m1 = vaddq_f32(c1, v_absorb);
                let m2 = vaddq_f32(c2, v_absorb);

                let x = vmulq_f32(half, vsubq_f32(m0, m1));
                let y = vmulq_f32(half, vaddq_f32(m0, m1));

                let ox = vfmaq_f32(c042, x, c14);
                let oy = vaddq_f32(y, c001);
                let ob = vaddq_f32(vsubq_f32(m2, y), c055);

                vst1q_f32(o0_ptr.add(i), ox);
                vst1q_f32(o1_ptr.add(i), oy);
                vst1q_f32(o2_ptr.add(i), ob);
                i += 4;
            }
        }
    }

    while i < len {
        let [ox, oy, ob] = linear_pixel_to_positive_xyb_scalar(data[i], absorb);
        out[0][i] = ox;
        out[1][i] = oy;
        out[2][i] = ob;
        i += 1;
    }
}

fn xyb_matches_upstream() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        let probe: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.01, 0.5, 0.99],
            [-0.02, 0.0, 0.2],
            [0.3, 0.6, 0.1],
            [0.85, 0.12, 0.44],
            [0.001, 0.002, 0.003],
            [0.5, 0.5, 0.5],
            [0.21, 0.77, 0.09],
            [0.95, 0.05, 0.65],
        ];
        let Ok(lrgb) = LinearRgb::new(probe.clone(), probe.len(), 1) else {
            return false;
        };
        let mut xyb = Xyb::from(lrgb);
        make_positive_xyb(&mut xyb);
        let expected = xyb_to_planar(&xyb);

        let mut actual: Planes = std::array::from_fn(|_| vec![0.0f32; probe.len()]);
        linear_to_positive_planar_xyb_fast(&probe, &mut actual);
        (0..3).all(|c| {
            expected[c]
                .iter()
                .zip(actual[c].iter())
                .all(|(e, a)| e.to_bits() == a.to_bits())
        })
    })
}

fn linear_to_positive_planar_xyb(linear: &LinearRgb, out: &mut Planes) {
    if xyb_matches_upstream() {
        linear_to_positive_planar_xyb_fast(linear.data(), out);
    } else {
        let mut xyb = Xyb::from(linear.clone());
        make_positive_xyb(&mut xyb);
        for (i, pix) in xyb.data().iter().copied().enumerate() {
            out[0][i] = pix[0];
            out[1][i] = pix[1];
            out[2][i] = pix[2];
        }
    }
}

// ============================================================================
// Bit-exact fused YUV420 -> Scale-0 positive planar XYB + Scale-1 LinearRgb
// ============================================================================

// Pre-folded BT.709 limited-range YUV420 -> sRGB constants for 16x-scaled bilinear chroma.
const YUV_INV_219: f32 = 1.0 / 219.0;
const YUV_CR_R: f32 = 1.5748 / (16.0 * 224.0);
const YUV_CB_G: f32 = -0.187324 / (16.0 * 224.0);
const YUV_CR_G: f32 = -0.468124 / (16.0 * 224.0);
const YUV_CB_B: f32 = 1.8556 / (16.0 * 224.0);

#[inline(always)]
fn yuv_y_lut() -> &'static [f32; 256] {
    static Y_LUT: OnceLock<[f32; 256]> = OnceLock::new();
    Y_LUT.get_or_init(|| {
        std::array::from_fn(|i| ((i as f32 - 16.0) * YUV_INV_219).clamp(0.0, 1.0))
    })
}

#[inline(always)]
fn yuv_pixel_to_srgb_scalar(yf: f32, cb16: i32, cr16: i32) -> [f32; 3] {
    let cb = cb16 as f32;
    let cr = cr16 as f32;
    [
        (yf + YUV_CR_R * cr).clamp(0.0, 1.0),
        (yf + YUV_CB_G * cb + YUV_CR_G * cr).clamp(0.0, 1.0),
        (yf + YUV_CB_B * cb).clamp(0.0, 1.0),
    ]
}

fn yuv420_to_rgb_reference(frame: Yuv420Frame<'_>) -> Option<Rgb> {
    if !frame.is_valid() {
        return None;
    }
    let w = frame.width;
    let h = frame.height;
    let cw = w >> 1;
    let ch = h >> 1;
    let y_lut = yuv_y_lut();
    let mut rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let y_row = &frame.planes[0][y * frame.y_stride..y * frame.y_stride + w];
        let dst = &mut rgb[y * w..(y + 1) * w];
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

        let mut cb_l = 3 * i32::from(cb0[0]) + i32::from(cb1[0]);
        let mut cr_l = 3 * i32::from(cr0[0]) + i32::from(cr1[0]);
        let mut cb_m = cb_l;
        let mut cr_m = cr_l;
        for cx in 0..cw {
            let next_cx = (cx + 1).min(cw - 1);
            let cb_r = 3 * i32::from(cb0[next_cx]) + i32::from(cb1[next_cx]);
            let cr_r = 3 * i32::from(cr0[next_cx]) + i32::from(cr1[next_cx]);
            let x = cx << 1;
            dst[x] = yuv_pixel_to_srgb_scalar(
                y_lut[usize::from(y_row[x])],
                3 * cb_m + cb_l - 2048,
                3 * cr_m + cr_l - 2048,
            );
            if x + 1 < w {
                dst[x + 1] = yuv_pixel_to_srgb_scalar(
                    y_lut[usize::from(y_row[x + 1])],
                    3 * cb_m + cb_r - 2048,
                    3 * cr_m + cr_r - 2048,
                );
            }
            cb_l = cb_m;
            cr_l = cr_m;
            cb_m = cb_r;
            cr_m = cr_r;
        }
    }
    Rgb::new(
        rgb,
        w,
        h,
        TransferCharacteristic::SRGB,
        ColorPrimaries::BT709,
    )
    .ok()
}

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

#[cfg(target_arch = "aarch64")]
mod neon_yuv {
    use super::{
        cbrtf_fast_3x4_neon, srgb_eotf_neon, K_B0, K_M00, K_M01, K_M02, K_M10, K_M11, K_M12,
        K_M20, K_M21, K_M22, YUV_CB_B, YUV_CB_G, YUV_CR_G, YUV_CR_R, YUV_INV_219,
    };
    use std::arch::aarch64::*;

    pub(super) const DS_NONE: u8 = 0;
    pub(super) const DS_STORE_EVEN: u8 = 1;
    pub(super) const DS_FINISH_ODD: u8 = 2;
    pub(super) const DS_DUP_EVEN: u8 = 3;

    const TILE_BLOCKS: usize = 8; // 8 * 8 = 64 pixels per L1-resident tile (768 B)

    #[repr(align(16))]
    struct AlignedTile([f32; 3 * TILE_BLOCKS * 8]);

    #[inline(always)]
    #[allow(unused_unsafe)]
    unsafe fn upsample_chroma_8(
        c0_ptr: *const u8,
        c1_ptr: *const u8,
        c2048: int32x4_t,
    ) -> (float32x4_t, float32x4_t) {
        unsafe {
            let a = vmovl_u8(vld1_u8(c0_ptr));
            let b = vmovl_u8(vld1_u8(c1_ptr));
            // v[k] = 3 * c0[k] + c1[k], max = 1020 (fits in u16).
            let v = vaddq_u16(vaddq_u16(vaddq_u16(a, a), a), b);
            let v_l = vget_low_u16(v);
            let v_m = vget_low_u16(vextq_u16::<1>(v, v));
            let v_r = vget_low_u16(vextq_u16::<2>(v, v));
            // 3 * v_m + v_l and 3 * v_m + v_r, max = 4080 (fits in u16).
            let m3 = vadd_u16(vadd_u16(v_m, v_m), v_m);
            let even = vadd_u16(m3, v_l);
            let odd = vadd_u16(m3, v_r);
            let z0 = vzip1_u16(even, odd);
            let z1 = vzip2_u16(even, odd);
            let f0 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(z0)), c2048));
            let f1 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(z1)), c2048));
            (f0, f1)
        }
    }

    /// Stage 1: BT.709 bilinear YUV420 -> planar sRGB `[0, 1]` into an L1 stack tile.
    /// Uses only 11 NEON constants (zero register spills).
    #[inline(never)]
    #[allow(clippy::too_many_arguments, unused_unsafe)]
    unsafe fn yuv_to_srgb_tile(
        y_ptr: *const u8,
        cb0_ptr: *const u8,
        cb1_ptr: *const u8,
        cr0_ptr: *const u8,
        cr1_ptr: *const u8,
        r_out: *mut f32,
        g_out: *mut f32,
        b_out: *mut f32,
        blocks: usize,
    ) {
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let c16 = vdupq_n_f32(16.0);
            let inv_219 = vdupq_n_f32(YUV_INV_219);
            let cr_r = vdupq_n_f32(YUV_CR_R);
            let cb_g = vdupq_n_f32(YUV_CB_G);
            let cr_g = vdupq_n_f32(YUV_CR_G);
            let cb_b = vdupq_n_f32(YUV_CB_B);
            let c2048 = vdupq_n_s32(2048);

            for blk in 0..blocks {
                let c_off = blk * 4;
                let x_off = blk * 8;

                let y_u16 = vmovl_u8(vld1_u8(y_ptr.add(x_off)));
                let y0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(y_u16)));
                let y1_f = vcvtq_f32_u32(vmovl_u16(vget_high_u16(y_u16)));
                let yf0 = vminnmq_f32(
                    vmaxnmq_f32(vmulq_f32(vsubq_f32(y0_f, c16), inv_219), zero),
                    one,
                );
                let yf1 = vminnmq_f32(
                    vmaxnmq_f32(vmulq_f32(vsubq_f32(y1_f, c16), inv_219), zero),
                    one,
                );

                let (cb0_f, cb1_f) =
                    upsample_chroma_8(cb0_ptr.add(c_off), cb1_ptr.add(c_off), c2048);
                let (cr0_f, cr1_f) =
                    upsample_chroma_8(cr0_ptr.add(c_off), cr1_ptr.add(c_off), c2048);

                // Strict IEEE-754 non-FMA, exact left-to-right order matching scalar reference.
                let r0 = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(yf0, vmulq_f32(cr_r, cr0_f)), zero),
                    one,
                );
                let g0 = vminnmq_f32(
                    vmaxnmq_f32(
                        vaddq_f32(
                            vaddq_f32(yf0, vmulq_f32(cb_g, cb0_f)),
                            vmulq_f32(cr_g, cr0_f),
                        ),
                        zero,
                    ),
                    one,
                );
                let b0 = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(yf0, vmulq_f32(cb_b, cb0_f)), zero),
                    one,
                );

                let r1 = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(yf1, vmulq_f32(cr_r, cr1_f)), zero),
                    one,
                );
                let g1 = vminnmq_f32(
                    vmaxnmq_f32(
                        vaddq_f32(
                            vaddq_f32(yf1, vmulq_f32(cb_g, cb1_f)),
                            vmulq_f32(cr_g, cr1_f),
                        ),
                        zero,
                    ),
                    one,
                );
                let b1 = vminnmq_f32(
                    vmaxnmq_f32(vaddq_f32(yf1, vmulq_f32(cb_b, cb1_f)), zero),
                    one,
                );

                vst1q_f32(r_out.add(x_off), r0);
                vst1q_f32(r_out.add(x_off + 4), r1);
                vst1q_f32(g_out.add(x_off), g0);
                vst1q_f32(g_out.add(x_off + 4), g1);
                vst1q_f32(b_out.add(x_off), b0);
                vst1q_f32(b_out.add(x_off + 4), b1);
            }
        }
    }

    /// Stage 3: Planar LinearRGB tile -> optional 2x2 Scale-1 downscale + positive planar XYB.
    /// Keeps all XYB matrix constants in registers and interleaves 3-channel NEON `cbrtf`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, unused_unsafe)]
    unsafe fn lin_to_xyb_and_downscale_tile<const DS: u8>(
        r_in: *const f32,
        g_in: *const f32,
        b_in: *const f32,
        o0_ptr: *mut f32,
        o1_ptr: *mut f32,
        o2_ptr: *mut f32,
        s0_ptr: *mut f32,
        s1_ptr: *mut f32,
        s2_ptr: *mut f32,
        next_row_ptr: *mut [f32; 3],
        blocks: usize,
        absorb: f32,
    ) {
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let half = vdupq_n_f32(0.5);
            let quarter = vdupq_n_f32(0.25);

            let km00 = vdupq_n_f32(K_M00);
            let km01 = vdupq_n_f32(K_M01);
            let km02 = vdupq_n_f32(K_M02);
            let km10 = vdupq_n_f32(K_M10);
            let km11 = vdupq_n_f32(K_M11);
            let km12 = vdupq_n_f32(K_M12);
            let km20 = vdupq_n_f32(K_M20);
            let km21 = vdupq_n_f32(K_M21);
            let km22 = vdupq_n_f32(K_M22);
            let kb0 = vdupq_n_f32(K_B0);
            let v_absorb = vdupq_n_f32(absorb);
            let c14 = vdupq_n_f32(14.0);
            let c042 = vdupq_n_f32(0.42);
            let c001 = vdupq_n_f32(0.01);
            let c055 = vdupq_n_f32(0.55);

            macro_rules! store_xyb_x4 {
                ($r:expr, $g:expr, $b:expr, $off:expr) => {{
                    let off = $off;
                    let m0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km02, $b), km01, $g), km00, $r);
                    let m1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km12, $b), km11, $g), km10, $r);
                    let m2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km22, $b), km21, $g), km20, $r);

                    let m0 = vbslq_f32(vcltq_f32(m0, zero), zero, m0);
                    let m1 = vbslq_f32(vcltq_f32(m1, zero), zero, m1);
                    let m2 = vbslq_f32(vcltq_f32(m2, zero), zero, m2);

                    let (c0, c1, c2) = cbrtf_fast_3x4_neon(m0, m1, m2);
                    let m0 = vaddq_f32(c0, v_absorb);
                    let m1 = vaddq_f32(c1, v_absorb);
                    let m2 = vaddq_f32(c2, v_absorb);

                    let x_val = vmulq_f32(half, vsubq_f32(m0, m1));
                    let y_val = vmulq_f32(half, vaddq_f32(m0, m1));

                    let ox = vfmaq_f32(c042, x_val, c14);
                    let oy = vaddq_f32(y_val, c001);
                    let ob = vaddq_f32(vsubq_f32(m2, y_val), c055);

                    vst1q_f32(o0_ptr.add(off), ox);
                    vst1q_f32(o1_ptr.add(off), oy);
                    vst1q_f32(o2_ptr.add(off), ob);
                }};
            }

            for blk in 0..blocks {
                let c_off = blk * 4;
                let x_off = blk * 8;

                let r0_lin = vld1q_f32(r_in.add(x_off));
                let r1_lin = vld1q_f32(r_in.add(x_off + 4));
                let g0_lin = vld1q_f32(g_in.add(x_off));
                let g1_lin = vld1q_f32(g_in.add(x_off + 4));
                let b0_lin = vld1q_f32(b_in.add(x_off));
                let b1_lin = vld1q_f32(b_in.add(x_off + 4));

                if DS != DS_NONE {
                    let re = vuzp1q_f32(r0_lin, r1_lin);
                    let ro = vuzp2q_f32(r0_lin, r1_lin);
                    let ge = vuzp1q_f32(g0_lin, g1_lin);
                    let go = vuzp2q_f32(g0_lin, g1_lin);
                    let be = vuzp1q_f32(b0_lin, b1_lin);
                    let bo = vuzp2q_f32(b0_lin, b1_lin);

                    if DS == DS_STORE_EVEN {
                        vst1q_f32(s0_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, re), ro));
                        vst1q_f32(s1_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, ge), go));
                        vst1q_f32(s2_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, be), bo));
                    } else if DS == DS_FINISH_ODD {
                        let s0 = vld1q_f32(s0_ptr.add(c_off));
                        let s1 = vld1q_f32(s1_ptr.add(c_off));
                        let s2 = vld1q_f32(s2_ptr.add(c_off));
                        let dr = vmulq_f32(vaddq_f32(vaddq_f32(s0, re), ro), quarter);
                        let dg = vmulq_f32(vaddq_f32(vaddq_f32(s1, ge), go), quarter);
                        let db = vmulq_f32(vaddq_f32(vaddq_f32(s2, be), bo), quarter);
                        vst3q_f32(
                            next_row_ptr.add(c_off).cast::<f32>(),
                            float32x4x3_t(dr, dg, db),
                        );
                    } else if DS == DS_DUP_EVEN {
                        let sr = vaddq_f32(vaddq_f32(zero, re), ro);
                        let sg = vaddq_f32(vaddq_f32(zero, ge), go);
                        let sb = vaddq_f32(vaddq_f32(zero, be), bo);
                        let dr = vmulq_f32(vaddq_f32(vaddq_f32(sr, re), ro), quarter);
                        let dg = vmulq_f32(vaddq_f32(vaddq_f32(sg, ge), go), quarter);
                        let db = vmulq_f32(vaddq_f32(vaddq_f32(sb, be), bo), quarter);
                        vst3q_f32(
                            next_row_ptr.add(c_off).cast::<f32>(),
                            float32x4x3_t(dr, dg, db),
                        );
                    }
                }

                store_xyb_x4!(r0_lin, g0_lin, b0_lin, x_off);
                store_xyb_x4!(r1_lin, g1_lin, b1_lin, x_off + 4);
            }
        }
    }

    /// Fuses BT.709 bilinear YUV420 -> sRGB -> LinearRGB -> positive planar XYB
    /// and optional 2x2 Scale-1 LinearRGB downscaling over interior chroma columns
    /// `cx = 1, 5, 9, ...` while `cx + 7 <= cw` (8 luma pixels per block, up to 64
    /// pixels per L1-resident tile so each stage fits cleanly in 32 NEON registers).
    /// Returns the first `cx` not processed (`>= 1`, `<= cw`).
    #[allow(clippy::too_many_arguments, unused_unsafe)]
    pub(super) unsafe fn process_interior_row<const DS: u8>(
        y_ptr: *const u8,
        cb0_ptr: *const u8,
        cb1_ptr: *const u8,
        cr0_ptr: *const u8,
        cr1_ptr: *const u8,
        o0_ptr: *mut f32,
        o1_ptr: *mut f32,
        o2_ptr: *mut f32,
        s0_ptr: *mut f32,
        s1_ptr: *mut f32,
        s2_ptr: *mut f32,
        next_row_ptr: *mut [f32; 3],
        cw: usize,
        absorb: f32,
    ) -> usize {
        unsafe {
            let mut tile = AlignedTile([0.0f32; 3 * TILE_BLOCKS * 8]);
            let mut cx = 1usize;
            while cx + 7 <= cw {
                let blocks = ((cw - cx - 3) / 4).min(TILE_BLOCKS);
                let tile_px = blocks * 8;
                let x = cx << 1;
                // Stage 1: YUV420 -> planar sRGB [0, 1] into L1 tile.
                {
                    let base = tile.0.as_mut_ptr();
                    yuv_to_srgb_tile(
                        y_ptr.add(x),
                        cb0_ptr.add(cx - 1),
                        cb1_ptr.add(cx - 1),
                        cr0_ptr.add(cx - 1),
                        cr1_ptr.add(cx - 1),
                        base,
                        base.add(tile_px),
                        base.add(2 * tile_px),
                        blocks,
                    );
                }

                // Stage 2: In-place 2x4 unrolled NEON sRGB EOTF (zero register spills).
                srgb_eotf_neon(&mut tile.0[..3 * tile_px]);

                // Stage 3: LinearRGB -> Scale-1 downscale + positive planar XYB.
                // Re-derive raw pointers after the `&mut` slice borrow for strict provenance.
                let base_in = tile.0.as_ptr();
                let (s0_off, s1_off, s2_off) = if DS == DS_STORE_EVEN || DS == DS_FINISH_ODD {
                    (s0_ptr.add(cx), s1_ptr.add(cx), s2_ptr.add(cx))
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };
                let next_off = if DS == DS_FINISH_ODD || DS == DS_DUP_EVEN {
                    next_row_ptr.add(cx)
                } else {
                    std::ptr::null_mut()
                };
                lin_to_xyb_and_downscale_tile::<DS>(
                    base_in,
                    base_in.add(tile_px),
                    base_in.add(2 * tile_px),
                    o0_ptr.add(x),
                    o1_ptr.add(x),
                    o2_ptr.add(x),
                    s0_off,
                    s1_off,
                    s2_off,
                    next_off,
                    blocks,
                    absorb,
                );

                cx += blocks * 4;
            }
            cx
        }
    }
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

#[cfg(target_arch = "aarch64")]
mod neon_blur {
    use super::{GAUSS_BIG_N, GAUSS_RADIUS, GaussianConsts};
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    struct IirState4 {
        p1: float32x4_t,
        p3: float32x4_t,
        p5: float32x4_t,
        p2_1: float32x4_t,
        p2_3: float32x4_t,
        p2_5: float32x4_t,
    }

    impl IirState4 {
        #[inline(always)]
        #[allow(unused_unsafe)]
        unsafe fn zero() -> Self {
            unsafe {
                let z = vdupq_n_f32(0.0);
                Self {
                    p1: z,
                    p3: z,
                    p5: z,
                    p2_1: z,
                    p2_3: z,
                    p2_5: z,
                }
            }
        }

        #[inline(always)]
        #[allow(unused_unsafe)]
        unsafe fn step(
            &mut self,
            sum: float32x4_t,
            mi1: float32x4_t,
            mi3: float32x4_t,
            mi5: float32x4_t,
            mp1: float32x4_t,
            mp3: float32x4_t,
            mp5: float32x4_t,
        ) -> float32x4_t {
            unsafe {
                let mut o1 = vmulq_f32(sum, mi1);
                let mut o3 = vmulq_f32(sum, mi3);
                let mut o5 = vmulq_f32(sum, mi5);

                // MUL_PREV2_* is exactly -1.0_f32; (-1.0).mul_add(p2, o) == o - p2 bit-exact.
                o1 = vsubq_f32(o1, self.p2_1);
                o3 = vsubq_f32(o3, self.p2_3);
                o5 = vsubq_f32(o5, self.p2_5);
                self.p2_1 = self.p1;
                self.p2_3 = self.p3;
                self.p2_5 = self.p5;

                o1 = vfmaq_f32(o1, mp1, self.p1);
                o3 = vfmaq_f32(o3, mp3, self.p3);
                o5 = vfmaq_f32(o5, mp5, self.p5);
                self.p1 = o1;
                self.p3 = o3;
                self.p5 = o5;

                vaddq_f32(vaddq_f32(o1, o3), o5)
            }
        }
    }

    #[inline(always)]
    #[allow(unused_unsafe)]
    unsafe fn transpose4x4(
        r0: float32x4_t,
        r1: float32x4_t,
        r2: float32x4_t,
        r3: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        unsafe {
            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);
            let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));
            let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));
            (c0, c1, c2, c3)
        }
    }

    #[inline(always)]
    unsafe fn load_col4(
        p0: *const f32,
        p1: *const f32,
        p2: *const f32,
        p3: *const f32,
        x: usize,
    ) -> float32x4_t {
        unsafe {
            let arr = [*p0.add(x), *p1.add(x), *p2.add(x), *p3.add(x)];
            vld1q_f32(arr.as_ptr())
        }
    }

    #[inline(always)]
    unsafe fn store_col4(
        p0: *mut f32,
        p1: *mut f32,
        p2: *mut f32,
        p3: *mut f32,
        x: usize,
        v: float32x4_t,
    ) {
        unsafe {
            let mut arr = [0.0f32; 4];
            vst1q_f32(arr.as_mut_ptr(), v);
            *p0.add(x) = arr[0];
            *p1.add(x) = arr[1];
            *p2.add(x) = arr[2];
            *p3.add(x) = arr[3];
        }
    }

    /// Process 8 rows simultaneously (2 interleaved 4-row IIR groups to hide FMA latency).
    /// Preconditions: `width >= 2 * GAUSS_RADIUS`, `in_base` and `out_base` each point to
    /// at least `8 * width` contiguous `f32` elements.
    pub(super) unsafe fn horizontal_rows_8(
        in_base: *const f32,
        out_base: *mut f32,
        width: usize,
        c: &GaussianConsts,
    ) {
        debug_assert!(width >= 2 * GAUSS_RADIUS);
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mi1 = vdupq_n_f32(c.mul_in[0]);
            let mi3 = vdupq_n_f32(c.mul_in[1]);
            let mi5 = vdupq_n_f32(c.mul_in[2]);
            let mp1 = vdupq_n_f32(c.mul_prev[0]);
            let mp3 = vdupq_n_f32(c.mul_prev[1]);
            let mp5 = vdupq_n_f32(c.mul_prev[2]);

            let r0 = in_base;
            let r1 = in_base.add(width);
            let r2 = in_base.add(2 * width);
            let r3 = in_base.add(3 * width);
            let r4 = in_base.add(4 * width);
            let r5 = in_base.add(5 * width);
            let r6 = in_base.add(6 * width);
            let r7 = in_base.add(7 * width);

            let q0 = out_base;
            let q1 = out_base.add(width);
            let q2 = out_base.add(2 * width);
            let q3 = out_base.add(3 * width);
            let q4 = out_base.add(4 * width);
            let q5 = out_base.add(5 * width);
            let q6 = out_base.add(6 * width);
            let q7 = out_base.add(7 * width);

            let mut sa = IirState4::zero();
            let mut sb = IirState4::zero();

            // Warmup: n = -4..0 -> right = 0..4
            let (wa0, wa1, wa2, wa3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r0)),
                vaddq_f32(zero, vld1q_f32(r1)),
                vaddq_f32(zero, vld1q_f32(r2)),
                vaddq_f32(zero, vld1q_f32(r3)),
            );
            let (wb0, wb1, wb2, wb3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r4)),
                vaddq_f32(zero, vld1q_f32(r5)),
                vaddq_f32(zero, vld1q_f32(r6)),
                vaddq_f32(zero, vld1q_f32(r7)),
            );
            let _ = sa.step(wa0, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sb.step(wb0, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa1, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sb.step(wb1, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa2, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sb.step(wb2, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa3, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sb.step(wb3, mi1, mi3, mi5, mp1, mp3, mp5);

            // Left edge: n = 0..4 -> right = 4..8
            let (la0, la1, la2, la3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r0.add(4))),
                vaddq_f32(zero, vld1q_f32(r1.add(4))),
                vaddq_f32(zero, vld1q_f32(r2.add(4))),
                vaddq_f32(zero, vld1q_f32(r3.add(4))),
            );
            let (lb0, lb1, lb2, lb3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r4.add(4))),
                vaddq_f32(zero, vld1q_f32(r5.add(4))),
                vaddq_f32(zero, vld1q_f32(r6.add(4))),
                vaddq_f32(zero, vld1q_f32(r7.add(4))),
            );
            let oa0 = sa.step(la0, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob0 = sb.step(lb0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(la1, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob1 = sb.step(lb1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(la2, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob2 = sb.step(lb2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(la3, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob3 = sb.step(lb3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
            vst1q_f32(q0, or0);
            vst1q_f32(q1, or1);
            vst1q_f32(q2, or2);
            vst1q_f32(q3, or3);
            vst1q_f32(q4, or4);
            vst1q_f32(q5, or5);
            vst1q_f32(q6, or6);
            vst1q_f32(q7, or7);

            // Left edge: n = 4, 5 -> right = 8, 9
            for n in 4..6usize {
                let s_a = vaddq_f32(zero, load_col4(r0, r1, r2, r3, n + 4));
                let s_b = vaddq_f32(zero, load_col4(r4, r5, r6, r7, n + 4));
                let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
                let o_b = sb.step(s_b, mi1, mi3, mi5, mp1, mp3, mp5);
                store_col4(q0, q1, q2, q3, n, o_a);
                store_col4(q4, q5, q6, q7, n, o_b);
            }

            // Interior: n = 6..width - 4 (4 columns per iteration, 0 branches)
            let mut n = 6usize;
            let interior_end = width - 4;
            while n + 4 <= interior_end {
                let (sa0, sa1, sa2, sa3) = transpose4x4(
                    vaddq_f32(vld1q_f32(r0.add(n - 6)), vld1q_f32(r0.add(n + 4))),
                    vaddq_f32(vld1q_f32(r1.add(n - 6)), vld1q_f32(r1.add(n + 4))),
                    vaddq_f32(vld1q_f32(r2.add(n - 6)), vld1q_f32(r2.add(n + 4))),
                    vaddq_f32(vld1q_f32(r3.add(n - 6)), vld1q_f32(r3.add(n + 4))),
                );
                let (sb0, sb1, sb2, sb3) = transpose4x4(
                    vaddq_f32(vld1q_f32(r4.add(n - 6)), vld1q_f32(r4.add(n + 4))),
                    vaddq_f32(vld1q_f32(r5.add(n - 6)), vld1q_f32(r5.add(n + 4))),
                    vaddq_f32(vld1q_f32(r6.add(n - 6)), vld1q_f32(r6.add(n + 4))),
                    vaddq_f32(vld1q_f32(r7.add(n - 6)), vld1q_f32(r7.add(n + 4))),
                );
                let oa0 = sa.step(sa0, mi1, mi3, mi5, mp1, mp3, mp5);
                let ob0 = sb.step(sb0, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa1 = sa.step(sa1, mi1, mi3, mi5, mp1, mp3, mp5);
                let ob1 = sb.step(sb1, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa2 = sa.step(sa2, mi1, mi3, mi5, mp1, mp3, mp5);
                let ob2 = sb.step(sb2, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa3 = sa.step(sa3, mi1, mi3, mi5, mp1, mp3, mp5);
                let ob3 = sb.step(sb3, mi1, mi3, mi5, mp1, mp3, mp5);
                let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
                let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
                vst1q_f32(q0.add(n), or0);
                vst1q_f32(q1.add(n), or1);
                vst1q_f32(q2.add(n), or2);
                vst1q_f32(q3.add(n), or3);
                vst1q_f32(q4.add(n), or4);
                vst1q_f32(q5.add(n), or5);
                vst1q_f32(q6.add(n), or6);
                vst1q_f32(q7.add(n), or7);
                n += 4;
            }
            while n < interior_end {
                let s_a = vaddq_f32(
                    load_col4(r0, r1, r2, r3, n - 6),
                    load_col4(r0, r1, r2, r3, n + 4),
                );
                let s_b = vaddq_f32(
                    load_col4(r4, r5, r6, r7, n - 6),
                    load_col4(r4, r5, r6, r7, n + 4),
                );
                let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
                let o_b = sb.step(s_b, mi1, mi3, mi5, mp1, mp3, mp5);
                store_col4(q0, q1, q2, q3, n, o_a);
                store_col4(q4, q5, q6, q7, n, o_b);
                n += 1;
            }

            // Right edge: n = width - 4..width -> left = width - 10..width - 6
            let tail_in = width - 10;
            let tail_out = width - 4;
            let (ta0, ta1, ta2, ta3) = transpose4x4(
                vaddq_f32(vld1q_f32(r0.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r1.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r2.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r3.add(tail_in)), zero),
            );
            let (tb0, tb1, tb2, tb3) = transpose4x4(
                vaddq_f32(vld1q_f32(r4.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r5.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r6.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r7.add(tail_in)), zero),
            );
            let oa0 = sa.step(ta0, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob0 = sb.step(tb0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(ta1, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob1 = sb.step(tb1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(ta2, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob2 = sb.step(tb2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(ta3, mi1, mi3, mi5, mp1, mp3, mp5);
            let ob3 = sb.step(tb3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            let (or4, or5, or6, or7) = transpose4x4(ob0, ob1, ob2, ob3);
            vst1q_f32(q0.add(tail_out), or0);
            vst1q_f32(q1.add(tail_out), or1);
            vst1q_f32(q2.add(tail_out), or2);
            vst1q_f32(q3.add(tail_out), or3);
            vst1q_f32(q4.add(tail_out), or4);
            vst1q_f32(q5.add(tail_out), or5);
            vst1q_f32(q6.add(tail_out), or6);
            vst1q_f32(q7.add(tail_out), or7);
        }
    }

    /// Process 4 rows simultaneously.
    /// Preconditions: `width >= 2 * GAUSS_RADIUS`, `in_base` and `out_base` each point to
    /// at least `4 * width` contiguous `f32` elements.
    pub(super) unsafe fn horizontal_rows_4(
        in_base: *const f32,
        out_base: *mut f32,
        width: usize,
        c: &GaussianConsts,
    ) {
        debug_assert!(width >= 2 * GAUSS_RADIUS);
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mi1 = vdupq_n_f32(c.mul_in[0]);
            let mi3 = vdupq_n_f32(c.mul_in[1]);
            let mi5 = vdupq_n_f32(c.mul_in[2]);
            let mp1 = vdupq_n_f32(c.mul_prev[0]);
            let mp3 = vdupq_n_f32(c.mul_prev[1]);
            let mp5 = vdupq_n_f32(c.mul_prev[2]);

            let r0 = in_base;
            let r1 = in_base.add(width);
            let r2 = in_base.add(2 * width);
            let r3 = in_base.add(3 * width);

            let q0 = out_base;
            let q1 = out_base.add(width);
            let q2 = out_base.add(2 * width);
            let q3 = out_base.add(3 * width);

            let mut sa = IirState4::zero();

            let (wa0, wa1, wa2, wa3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r0)),
                vaddq_f32(zero, vld1q_f32(r1)),
                vaddq_f32(zero, vld1q_f32(r2)),
                vaddq_f32(zero, vld1q_f32(r3)),
            );
            let _ = sa.step(wa0, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa1, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa2, mi1, mi3, mi5, mp1, mp3, mp5);
            let _ = sa.step(wa3, mi1, mi3, mi5, mp1, mp3, mp5);

            let (la0, la1, la2, la3) = transpose4x4(
                vaddq_f32(zero, vld1q_f32(r0.add(4))),
                vaddq_f32(zero, vld1q_f32(r1.add(4))),
                vaddq_f32(zero, vld1q_f32(r2.add(4))),
                vaddq_f32(zero, vld1q_f32(r3.add(4))),
            );
            let oa0 = sa.step(la0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(la1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(la2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(la3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            vst1q_f32(q0, or0);
            vst1q_f32(q1, or1);
            vst1q_f32(q2, or2);
            vst1q_f32(q3, or3);

            for n in 4..6usize {
                let s_a = vaddq_f32(zero, load_col4(r0, r1, r2, r3, n + 4));
                let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
                store_col4(q0, q1, q2, q3, n, o_a);
            }

            let mut n = 6usize;
            let interior_end = width - 4;
            while n + 4 <= interior_end {
                let (sa0, sa1, sa2, sa3) = transpose4x4(
                    vaddq_f32(vld1q_f32(r0.add(n - 6)), vld1q_f32(r0.add(n + 4))),
                    vaddq_f32(vld1q_f32(r1.add(n - 6)), vld1q_f32(r1.add(n + 4))),
                    vaddq_f32(vld1q_f32(r2.add(n - 6)), vld1q_f32(r2.add(n + 4))),
                    vaddq_f32(vld1q_f32(r3.add(n - 6)), vld1q_f32(r3.add(n + 4))),
                );
                let oa0 = sa.step(sa0, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa1 = sa.step(sa1, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa2 = sa.step(sa2, mi1, mi3, mi5, mp1, mp3, mp5);
                let oa3 = sa.step(sa3, mi1, mi3, mi5, mp1, mp3, mp5);
                let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
                vst1q_f32(q0.add(n), or0);
                vst1q_f32(q1.add(n), or1);
                vst1q_f32(q2.add(n), or2);
                vst1q_f32(q3.add(n), or3);
                n += 4;
            }
            while n < interior_end {
                let s_a = vaddq_f32(
                    load_col4(r0, r1, r2, r3, n - 6),
                    load_col4(r0, r1, r2, r3, n + 4),
                );
                let o_a = sa.step(s_a, mi1, mi3, mi5, mp1, mp3, mp5);
                store_col4(q0, q1, q2, q3, n, o_a);
                n += 1;
            }

            let tail_in = width - 10;
            let tail_out = width - 4;
            let (ta0, ta1, ta2, ta3) = transpose4x4(
                vaddq_f32(vld1q_f32(r0.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r1.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r2.add(tail_in)), zero),
                vaddq_f32(vld1q_f32(r3.add(tail_in)), zero),
            );
            let oa0 = sa.step(ta0, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa1 = sa.step(ta1, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa2 = sa.step(ta2, mi1, mi3, mi5, mp1, mp3, mp5);
            let oa3 = sa.step(ta3, mi1, mi3, mi5, mp1, mp3, mp5);
            let (or0, or1, or2, or3) = transpose4x4(oa0, oa1, oa2, oa3);
            vst1q_f32(q0.add(tail_out), or0);
            vst1q_f32(q1.add(tail_out), or1);
            vst1q_f32(q2.add(tail_out), or2);
            vst1q_f32(q3.add(tail_out), or3);
        }
    }

    /// Process `VECS * 4` contiguous columns vertically with zero heap allocations.
    /// With `VECS <= 4` (16 columns), all 24 IIR state vectors + 2 packed coefficient
    /// vectors + 4 temporaries fit inside AArch64's 32 NEON registers without stack spills.
    /// Preconditions: `x + VECS * 4 <= width`, `input.len() == width * height`,
    /// `output.len() == width * height`.
    pub(super) unsafe fn vertical_strip<const VECS: usize>(
        input: &[f32],
        output: &mut [f32],
        x: usize,
        width: usize,
        height: usize,
        c: &GaussianConsts,
    ) {
        use std::arch::aarch64::{vdupq_laneq_f32, vfmaq_laneq_f32};

        debug_assert!(x + VECS * 4 <= width);
        debug_assert_eq!(input.len(), width * height);
        debug_assert_eq!(output.len(), width * height);
        unsafe {
            let c_in_arr = [c.mul_in[0], c.mul_in[1], c.mul_in[2], 0.0f32];
            let c_prev_arr = [c.vert_mul_prev[0], c.vert_mul_prev[1], c.vert_mul_prev[2], 0.0f32];
            let c_in = vld1q_f32(c_in_arr.as_ptr());
            let c_prev = vld1q_f32(c_prev_arr.as_ptr());
            let init_zero = vdupq_laneq_f32::<3>(c_in);

            let mut prev1 = [init_zero; VECS];
            let mut prev3 = [init_zero; VECS];
            let mut prev5 = [init_zero; VECS];
            let mut prev2_1 = [init_zero; VECS];
            let mut prev2_3 = [init_zero; VECS];
            let mut prev2_5 = [init_zero; VECS];

            let in_col = input.as_ptr().add(x);
            let out_col = output.as_mut_ptr().add(x);

            macro_rules! vstep {
                ($k:expr, $sum:expr) => {{
                    let k = $k;
                    let sum = $sum;
                    let p1 = prev1[k];
                    let p3 = prev3[k];
                    let p5 = prev5[k];
                    // Matches upstream vertical_pass exact FMA order:
                    // out = sum.mul_add(VERT_MUL_IN, -(prev.mul_add(VERT_MUL_PREV, prev2)))
                    let o1 = vfmaq_laneq_f32::<0>(
                        vnegq_f32(vfmaq_laneq_f32::<0>(prev2_1[k], p1, c_prev)),
                        sum,
                        c_in,
                    );
                    let o3 = vfmaq_laneq_f32::<1>(
                        vnegq_f32(vfmaq_laneq_f32::<1>(prev2_3[k], p3, c_prev)),
                        sum,
                        c_in,
                    );
                    let o5 = vfmaq_laneq_f32::<2>(
                        vnegq_f32(vfmaq_laneq_f32::<2>(prev2_5[k], p5, c_prev)),
                        sum,
                        c_in,
                    );
                    prev2_1[k] = p1;
                    prev2_3[k] = p3;
                    prev2_5[k] = p5;
                    prev1[k] = o1;
                    prev3[k] = o3;
                    prev5[k] = o5;
                    vaddq_f32(vaddq_f32(o1, o3), o5)
                }};
            }

            if height < 2 * GAUSS_RADIUS {
                let zero = vdupq_laneq_f32::<3>(c_in);
                let mut n = -GAUSS_BIG_N + 1;
                while n < height as isize {
                    let top = n - GAUSS_BIG_N - 1;
                    let bottom = n + GAUSS_BIG_N - 1;
                    let has_top = top >= 0;
                    let has_bot = bottom < height as isize;
                    let top_ptr = if has_top {
                        in_col.add(top as usize * width)
                    } else {
                        std::ptr::null()
                    };
                    let bot_ptr = if has_bot {
                        in_col.add(bottom as usize * width)
                    } else {
                        std::ptr::null()
                    };
                    let out_ptr = if n >= 0 {
                        out_col.add(n as usize * width)
                    } else {
                        std::ptr::null_mut()
                    };
                    for k in 0..VECS {
                        let tv = if has_top {
                            vld1q_f32(top_ptr.add(k * 4))
                        } else {
                            zero
                        };
                        let bv = if has_bot {
                            vld1q_f32(bot_ptr.add(k * 4))
                        } else {
                            zero
                        };
                        let out = vstep!(k, vaddq_f32(tv, bv));
                        if n >= 0 {
                            vst1q_f32(out_ptr.add(k * 4), out);
                        }
                    }
                    n += 1;
                }
                return;
            }

            // Warmup: n = -4..0 -> bottom = 0..4
            for r in 0..4usize {
                let zero = vdupq_laneq_f32::<3>(c_in);
                let bot_ptr = in_col.add(r * width);
                for k in 0..VECS {
                    let _ = vstep!(k, vaddq_f32(zero, vld1q_f32(bot_ptr.add(k * 4))));
                }
            }
            // Top edge: n = 0..6 -> bottom = 4..10
            for n in 0..6usize {
                let zero = vdupq_laneq_f32::<3>(c_in);
                let bot_ptr = in_col.add((n + 4) * width);
                let out_ptr = out_col.add(n * width);
                for k in 0..VECS {
                    let out = vstep!(k, vaddq_f32(zero, vld1q_f32(bot_ptr.add(k * 4))));
                    vst1q_f32(out_ptr.add(k * 4), out);
                }
            }
            // Interior: n = 6..height - 4 (0 branches, <= 30 live NEON registers for VECS = 4)
            for n in 6..height - 4 {
                let top_ptr = in_col.add((n - 6) * width);
                let bot_ptr = in_col.add((n + 4) * width);
                let out_ptr = out_col.add(n * width);
                for k in 0..VECS {
                    let sum = vaddq_f32(
                        vld1q_f32(top_ptr.add(k * 4)),
                        vld1q_f32(bot_ptr.add(k * 4)),
                    );
                    let out = vstep!(k, sum);
                    vst1q_f32(out_ptr.add(k * 4), out);
                }
            }
            // Bottom edge: n = height - 4..height -> top = height - 10..height - 6
            for n in height - 4..height {
                let zero = vdupq_laneq_f32::<3>(c_in);
                let top_ptr = in_col.add((n - 6) * width);
                let out_ptr = out_col.add(n * width);
                for k in 0..VECS {
                    let out = vstep!(k, vaddq_f32(vld1q_f32(top_ptr.add(k * 4)), zero));
                    vst1q_f32(out_ptr.add(k * 4), out);
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_kernels_match_upstream_bits() {
        assert!(srgb_eotf_matches_upstream());
        assert!(xyb_matches_upstream());
        let consts = fast_gaussian_consts().expect("fast Gaussian constants should match upstream");

        // Vectorized NEON cbrtf initial approximation bit-exactness across edge bit patterns.
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let samples: [f32; 12] = [
                0.0,
                -0.0,
                f32::from_bits(1),
                f32::from_bits(2),
                f32::from_bits(3),
                K_B0,
                0.5,
                1.0,
                -1.25,
                f32::from_bits(0x7FFF_FFFD),
                f32::from_bits(0x7FFF_FFFE),
                f32::from_bits(0x7FFF_FFFF),
            ];
            for chunk in samples.chunks_exact(4) {
                let mut got = [0.0f32; 4];
                unsafe {
                    let v = vld1q_f32(chunk.as_ptr());
                    vst1q_f32(got.as_mut_ptr(), cbrtf_init_approx_x4_neon(v));
                }
                for k in 0..4 {
                    assert_eq!(
                        got[k].to_bits(),
                        cbrtf_init_approx(chunk[k]).to_bits(),
                        "cbrtf_init_approx_x4_neon bits mismatch for 0x{:08x}",
                        chunk[k].to_bits()
                    );
                }
            }
        }

        // Dense sRGB EOTF sweep including the linear/power boundary.
        let mut srgb_pixels = Vec::with_capacity(515);
        for i in 0..515usize {
            let v = i as f32 / 514.0;
            srgb_pixels.push([v, (v * 0.1).min(1.0), (1.0 - v).max(0.0)]);
        }
        let upstream_lin = LinearRgb::try_from(
            Rgb::new(
                srgb_pixels.clone(),
                srgb_pixels.len(),
                1,
                TransferCharacteristic::SRGB,
                ColorPrimaries::BT709,
            )
            .unwrap(),
        )
        .unwrap();
        let fast_lin = rgb_to_linear(
            Rgb::new(
                srgb_pixels,
                515,
                1,
                TransferCharacteristic::SRGB,
                ColorPrimaries::BT709,
            )
            .unwrap(),
        )
        .unwrap();
        for (i, (e, a)) in upstream_lin
            .data()
            .iter()
            .zip(fast_lin.data().iter())
            .enumerate()
        {
            for c in 0..3 {
                assert_eq!(e[c].to_bits(), a[c].to_bits(), "srgb_eotf pixel {i} ch {c}");
            }
        }

        // Fused LinearRgb -> positive planar XYB bit-exactness check.
        let mut upstream_xyb = Xyb::from(upstream_lin.clone());
        make_positive_xyb(&mut upstream_xyb);
        let expected_planes = xyb_to_planar(&upstream_xyb);
        let mut actual_planes: Planes = std::array::from_fn(|_| vec![0.0f32; 515]);
        linear_to_positive_planar_xyb_fast(upstream_lin.data(), &mut actual_planes);
        for c in 0..3 {
            for i in 0..515 {
                assert_eq!(
                    expected_planes[c][i].to_bits(),
                    actual_planes[c][i].to_bits(),
                    "xyb pixel {i} ch {c}"
                );
            }
        }

        // Fast RecursiveGaussian blur bit-exactness across edge, small, and multi-strip sizes.
        for (w, h) in [(4, 4), (8, 8), (9, 10), (10, 9), (17, 13), (39, 21), (132, 98)] {
            let len = w * h;
            let plane: Vec<f32> = (0..len)
                .map(|i| ((i * 29 + 7) % 1021) as f32 / 1020.0)
                .collect();
            let mut upstream = Blur::new(w, h);
            let expected = upstream.blur(&[plane.clone(), plane.clone(), plane.clone()]);
            let mut temp = vec![0.0f32; len];
            let mut actual = vec![0.0f32; len];
            horizontal_pass(&plane, &mut temp, w, h, consts);
            vertical_pass(&temp, &mut actual, w, h, consts);
            for i in 0..len {
                assert_eq!(
                    expected[0][i].to_bits(),
                    actual[i].to_bits(),
                    "blur {w}x{h} idx {i}"
                );
            }
        }
    }

    #[test]
    fn cached_scores_match_upstream_bits_for_each_reconstruction() {
        for (w, h) in [
            (8, 8),
            (17, 13),
            (18, 30),
            (64, 36),
            (112, 112),
            (113, 113),
            (132, 98),
            (320, 192),
        ] {
            let cache = ScoreCache::default();
            let make = |seed: usize| {
                let pixels = (0..w * h)
                    .map(|i| {
                        std::array::from_fn(|c| {
                            ((i * 13 + c * 71 + seed * 31) % 1021) as f32 / 1020.0
                        })
                    })
                    .collect();
                Rgb::new(
                    pixels,
                    w,
                    h,
                    TransferCharacteristic::SRGB,
                    ColorPrimaries::BT709,
                )
                .unwrap()
            };
            for seed in 0..10 {
                let chroma = vec![seed as u8; w * h / 4];
                let luma = vec![0; w * h];
                for delta in 0..2 {
                    let expected =
                        ssimulacra2::compute_frame_ssimulacra2(make(seed), make(seed + delta))
                            .unwrap();
                    let pair = score_pair(make(seed), make(seed + delta)).unwrap();
                    assert_eq!(
                        pair.to_bits(),
                        expected.to_bits(),
                        "pair {w}x{h} {seed} + {delta}"
                    );
                    let actual = cache
                        .score(
                            [&luma, &chroma, &chroma],
                            || Some(make(seed)),
                            make(seed + delta),
                        )
                        .unwrap();
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{w}x{h} {seed} + {delta}"
                    );
                }
            }
        }
    }

    #[test]
    fn fused_yuv420_matches_reference_rgb_bits() {
        assert!(yuv420_fused_matches_reference());
        for &(w, h, pad_rec) in &[
            (8usize, 8usize, false),
            (16, 16, false),
            (16, 16, true),
            (19, 17, false),
            (17, 19, true),
            (18, 30, true),
            (64, 36, true),
            (128, 128, true),
            (132, 98, true),
            (196, 20, true),
        ] {
            let cw = w >> 1;
            let ch = h >> 1;
            let rec_stride = if pad_rec {
                w.next_multiple_of(16) + 16
            } else {
                w
            };
            let rec_c_stride = rec_stride >> 1;
            let cache = ScoreCache::default();

            let make_plane = |width: usize, height: usize, stride: usize, seed: usize, salt: usize| {
                let mut buf = vec![0xCCu8; height * stride];
                for y in 0..height {
                    for x in 0..width {
                        buf[y * stride + x] =
                            ((y * 37 + x * 19 + seed * 53 + salt * 97) % 256) as u8;
                    }
                }
                buf
            };

            for seed in 0..3usize {
                let src_y = make_plane(w, h, w, seed, 1);
                let src_cb = make_plane(cw, ch, cw, seed, 2);
                let src_cr = make_plane(cw, ch, cw, seed, 3);
                let src_frame = Yuv420Frame {
                    planes: [&src_y, &src_cb, &src_cr],
                    width: w,
                    height: h,
                    y_stride: w,
                    c_stride: cw,
                };
                for delta in 0..3usize {
                    let rec_y = make_plane(w, h, rec_stride, seed + delta, 1 + delta);
                    let rec_cb = make_plane(cw, ch, rec_c_stride, seed + delta, 2 + delta);
                    let rec_cr = make_plane(cw, ch, rec_c_stride, seed + delta, 3 + delta);
                    let rec_frame = Yuv420Frame {
                        planes: [&rec_y, &rec_cb, &rec_cr],
                        width: w,
                        height: h,
                        y_stride: rec_stride,
                        c_stride: rec_c_stride,
                    };

                    let ref_src = yuv420_to_rgb_reference(src_frame).unwrap();
                    let ref_rec = yuv420_to_rgb_reference(rec_frame).unwrap();
                    let expected_upstream =
                        ssimulacra2::compute_frame_ssimulacra2(ref_src.clone(), ref_rec.clone())
                            .unwrap();
                    let expected_pair = score_pair(ref_src, ref_rec).unwrap();
                    let fused_pair = score_yuv420_pair(src_frame, rec_frame).unwrap();
                    let fused_cached = cache.score_yuv420(src_frame, rec_frame).unwrap();

                    assert_eq!(
                        expected_pair.to_bits(),
                        expected_upstream.to_bits(),
                        "ref pair {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                    );
                    assert_eq!(
                        fused_pair.to_bits(),
                        expected_upstream.to_bits(),
                        "fused pair {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                    );
                    assert_eq!(
                        fused_cached.to_bits(),
                        expected_upstream.to_bits(),
                        "fused cached {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_ssimulacra2_matches_cpu_when_available() {
        if !super::super::metal::is_available() {
            return;
        }
        for &(w, h, pad_rec) in &[(128usize, 96usize, false), (1280, 720, true), (720, 1280, true), (1920, 1080, true)] {
            let cw = w >> 1;
            let ch = h >> 1;
            let rec_stride = if pad_rec { w.next_multiple_of(16) + 16 } else { w };
            let rec_c_stride = rec_stride >> 1;
            let mut src_y = vec![0u8; w * h];
            let mut src_cb = vec![0u8; cw * ch];
            let mut src_cr = vec![0u8; cw * ch];
            let mut rec_y = vec![0u8; rec_stride * h];
            let mut rec_cb = vec![0u8; rec_c_stride * ch];
            let mut rec_cr = vec![0u8; rec_c_stride * ch];
            for y in 0..h {
                for x in 0..w {
                    let v = (((x * 3 + y * 5) ^ ((x >> 2) * (y >> 2))) & 0xFF) as u8;
                    let clamped = v.clamp(16, 235);
                    src_y[y * w + x] = clamped;
                    let noise = (((x * 11 + y * 7) % 13) as i32) - 6;
                    rec_y[y * rec_stride + x] = (i32::from(clamped) + noise).clamp(16, 235) as u8;
                }
            }
            for y in 0..ch {
                for x in 0..cw {
                    let cb = (80 + ((x * 7 + y * 3) % 96)) as u8;
                    let cr = (84 + ((x * 5 + y * 9) % 88)) as u8;
                    src_cb[y * cw + x] = cb;
                    src_cr[y * cw + x] = cr;
                    rec_cb[y * rec_c_stride + x] = cb.saturating_add(((x + y) % 5) as u8).saturating_sub(2);
                    rec_cr[y * rec_c_stride + x] = cr.saturating_add(((x * 3 + y) % 5) as u8).saturating_sub(2);
                }
            }
            let src_frame = Yuv420Frame {
                planes: [&src_y, &src_cb, &src_cr],
                width: w,
                height: h,
                y_stride: w,
                c_stride: cw,
            };
            let rec_frame = Yuv420Frame {
                planes: [&rec_y, &rec_cb, &rec_cr],
                width: w,
                height: h,
                y_stride: rec_stride,
                c_stride: rec_c_stride,
            };
            let t0 = std::time::Instant::now();
            let cpu = score_yuv420_pair(src_frame, rec_frame).unwrap();
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            // Warmup + measure GPU
            let _ = score_yuv420_pair_metal(src_frame, rec_frame).unwrap();
            let t1 = std::time::Instant::now();
            let gpu = score_yuv420_pair_metal(src_frame, rec_frame).unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let diff = (cpu - gpu).abs();
            eprintln!("SSIM2 {w}x{h}: cpu={cpu:.6} ({cpu_ms:.2}ms) gpu={gpu:.6} ({gpu_ms:.2}ms) diff={diff:.6}");
            assert!(
                diff < 0.05,
                "Metal SSIMULACRA2 diverged on {w}x{h}: cpu={cpu:.6} gpu={gpu:.6} diff={diff:.6}"
            );
        }
    }
}
