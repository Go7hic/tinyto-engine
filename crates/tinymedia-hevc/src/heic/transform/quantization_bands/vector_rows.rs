use std::arch::aarch64::*;

use super::{LevelBounds, super::ScalingList};

#[inline(always)]
pub(in super::super) fn enabled(side: usize) -> bool {
    side >= crate::preset::hot_tuning().vector_rows_min_side()
}

trait SampleLoad: Copy {
    unsafe fn load4(ptr: *const Self) -> int32x4_t;
}

impl SampleLoad for i64 {
    #[inline(always)]
    unsafe fn load4(ptr: *const Self) -> int32x4_t {
        unsafe { vqmovn_high_s64(vqmovn_s64(vld1q_s64(ptr)), vld1q_s64(ptr.add(2))) }
    }
}

impl SampleLoad for i32 {
    #[inline(always)]
    unsafe fn load4(ptr: *const Self) -> int32x4_t {
        unsafe { vld1q_s32(ptr) }
    }
}

#[inline(always)]
unsafe fn load_and_abs4<T: SampleLoad>(src: *const T) -> (int32x4_t, uint32x4_t) {
    unsafe {
        let samples = T::load4(src);
        let magnitude = vreinterpretq_u32_s32(vabsq_s32(samples));
        (samples, magnitude)
    }
}

#[inline(always)]
unsafe fn classify_loaded4(
    samples: int32x4_t,
    magnitude: uint32x4_t,
    dst: *mut i32,
    one: uint32x4_t,
    adj: uint32x4_t,
    ones: int32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    unsafe {
        let nonzero = vcgeq_u32(magnitude, one);
        let large = vcgeq_u32(magnitude, adj);
        let single = vbicq_u32(nonzero, large);
        let sign = vorrq_s32(vshrq_n_s32::<31>(samples), ones);
        vst1q_s32(dst, vandq_s32(sign, vreinterpretq_s32_u32(single)));
        (single, large)
    }
}

#[inline(always)]
unsafe fn classify_chunk4<T: SampleLoad>(
    src: *const T,
    dst: *mut i32,
    one: uint32x4_t,
    adj: uint32x4_t,
    ones: int32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    unsafe {
        let (samples, magnitude) = load_and_abs4(src);
        classify_loaded4(samples, magnitude, dst, one, adj, ones)
    }
}

#[inline(always)]
unsafe fn any_ge_min4(
    a0: uint32x4_t,
    a1: uint32x4_t,
    a2: uint32x4_t,
    a3: uint32x4_t,
    min_bound: uint32x4_t,
) -> bool {
    unsafe {
        let m = vmaxq_u32(vmaxq_u32(a0, a1), vmaxq_u32(a2, a3));
        let hit = vreinterpretq_u64_u32(vcgeq_u32(m, min_bound));
        (vgetq_lane_u64::<0>(hit) | vgetq_lane_u64::<1>(hit)) != 0
    }
}

#[inline(always)]
unsafe fn zero_row16(dst: *mut i32) {
    unsafe {
        let z = vdupq_n_s32(0);
        vst1q_s32(dst, z);
        vst1q_s32(dst.add(4), z);
        vst1q_s32(dst.add(8), z);
        vst1q_s32(dst.add(12), z);
    }
}

#[inline(always)]
unsafe fn classify_row_flat<T: SampleLoad, const N: usize>(
    source: &[T; N],
    levels: &mut [i32; N],
    one: uint32x4_t,
    adj: uint32x4_t,
    ones: int32x4_t,
    y: usize,
) -> (u32, u32) {
    let src = source.as_ptr();
    let dst = levels.as_mut_ptr();
    let (mut completed, mut retry) = unsafe {
        let m0 = vld1q_u32([1, 2, 4, 8].as_ptr());
        if N == 4 {
            let (s0, l0) = classify_chunk4(src, dst, one, adj, ones);
            (vaddvq_u32(vandq_u32(s0, m0)), vaddvq_u32(vandq_u32(l0, m0)))
        } else {
            let m1 = vld1q_u32([16, 32, 64, 128].as_ptr());
            let (s0, l0) = classify_chunk4(src, dst, one, adj, ones);
            let (s1, l1) = classify_chunk4(src.add(4), dst.add(4), one, adj, ones);
            if N == 8 {
                let s01 = vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1));
                let l01 = vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1));
                (vaddvq_u32(s01), vaddvq_u32(l01))
            } else if N == 16 {
                let (v0, a0) = load_and_abs4(src);
                let (v1, a1) = load_and_abs4(src.add(4));
                let (v2, a2) = load_and_abs4(src.add(8));
                let (v3, a3) = load_and_abs4(src.add(12));
                if y != 0 && !any_ge_min4(a0, a1, a2, a3, one) {
                    zero_row16(dst);
                    return (0, 0);
                }
                let m2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
                let m3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
                let (s0, l0) = classify_loaded4(v0, a0, dst, one, adj, ones);
                let (s1, l1) = classify_loaded4(v1, a1, dst.add(4), one, adj, ones);
                let (s2, l2) = classify_loaded4(v2, a2, dst.add(8), one, adj, ones);
                let (s3, l3) = classify_loaded4(v3, a3, dst.add(12), one, adj, ones);
                let s_lo = vorrq_u32(
                    vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1)),
                    vorrq_u32(vandq_u32(s2, m2), vandq_u32(s3, m3)),
                );
                let l_lo = vorrq_u32(
                    vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1)),
                    vorrq_u32(vandq_u32(l2, m2), vandq_u32(l3, m3)),
                );
                (vaddvq_u32(s_lo), vaddvq_u32(l_lo))
            } else {
                let m2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
                let m3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
                let (v0, a0) = load_and_abs4(src);
                let (v1, a1) = load_and_abs4(src.add(4));
                let (v2, a2) = load_and_abs4(src.add(8));
                let (v3, a3) = load_and_abs4(src.add(12));
                let (lo_s, lo_l) = if y != 0 && !any_ge_min4(a0, a1, a2, a3, one) {
                    zero_row16(dst);
                    (0, 0)
                } else {
                    let (s0, l0) = classify_loaded4(v0, a0, dst, one, adj, ones);
                    let (s1, l1) = classify_loaded4(v1, a1, dst.add(4), one, adj, ones);
                    let (s2, l2) = classify_loaded4(v2, a2, dst.add(8), one, adj, ones);
                    let (s3, l3) = classify_loaded4(v3, a3, dst.add(12), one, adj, ones);
                    let s_lo = vorrq_u32(
                        vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1)),
                        vorrq_u32(vandq_u32(s2, m2), vandq_u32(s3, m3)),
                    );
                    let l_lo = vorrq_u32(
                        vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1)),
                        vorrq_u32(vandq_u32(l2, m2), vandq_u32(l3, m3)),
                    );
                    (vaddvq_u32(s_lo), vaddvq_u32(l_lo))
                };
                let (v4, a4) = load_and_abs4(src.add(16));
                let (v5, a5) = load_and_abs4(src.add(20));
                let (v6, a6) = load_and_abs4(src.add(24));
                let (v7, a7) = load_and_abs4(src.add(28));
                let (hi_s, hi_l) = if !any_ge_min4(a4, a5, a6, a7, one) {
                    zero_row16(dst.add(16));
                    (0, 0)
                } else {
                    let (s4, l4) = classify_loaded4(v4, a4, dst.add(16), one, adj, ones);
                    let (s5, l5) = classify_loaded4(v5, a5, dst.add(20), one, adj, ones);
                    let (s6, l6) = classify_loaded4(v6, a6, dst.add(24), one, adj, ones);
                    let (s7, l7) = classify_loaded4(v7, a7, dst.add(28), one, adj, ones);
                    let s_hi = vorrq_u32(
                        vorrq_u32(vandq_u32(s4, m0), vandq_u32(s5, m1)),
                        vorrq_u32(vandq_u32(s6, m2), vandq_u32(s7, m3)),
                    );
                    let l_hi = vorrq_u32(
                        vorrq_u32(vandq_u32(l4, m0), vandq_u32(l5, m1)),
                        vorrq_u32(vandq_u32(l6, m2), vandq_u32(l7, m3)),
                    );
                    (vaddvq_u32(s_hi) << 16, vaddvq_u32(l_hi) << 16)
                };
                (lo_s | hi_s, lo_l | hi_l)
            }
        }
    };
    if y == 0 {
        completed &= !1;
        retry |= 1;
        levels[0] = 0;
    }
    (completed, retry)
}

#[inline(always)]
unsafe fn classify_row_8<T: SampleLoad>(
    source: *const T,
    levels: *mut i32,
    one: [uint32x4_t; 2],
    adj: [uint32x4_t; 2],
    ones: int32x4_t,
    y: usize,
) -> (u32, u32) {
    let (mut completed, mut retry) = unsafe {
        let m0 = vld1q_u32([1, 2, 4, 8].as_ptr());
        let m1 = vld1q_u32([16, 32, 64, 128].as_ptr());
        let (s0, l0) = classify_chunk4(source, levels, one[0], adj[0], ones);
        let (s1, l1) = classify_chunk4(source.add(4), levels.add(4), one[1], adj[1], ones);
        (
            vaddvq_u32(vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1))),
            vaddvq_u32(vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1))),
        )
    };
    if y == 0 {
        completed &= !1;
        retry |= 1;
        unsafe { *levels = 0; }
    }
    (completed, retry)
}

#[inline(always)]
unsafe fn classify_row_16<T: SampleLoad>(
    source: *const T,
    levels: *mut i32,
    one: [uint32x4_t; 4],
    adj: [uint32x4_t; 4],
    min_one: uint32x4_t,
    ones: int32x4_t,
    y: usize,
) -> (u32, u32) {
    let (mut completed, mut retry) = unsafe {
        let (v0, a0) = load_and_abs4(source);
        let (v1, a1) = load_and_abs4(source.add(4));
        let (v2, a2) = load_and_abs4(source.add(8));
        let (v3, a3) = load_and_abs4(source.add(12));
        if y != 0 && !any_ge_min4(a0, a1, a2, a3, min_one) {
            zero_row16(levels);
            return (0, 0);
        }
        let m0 = vld1q_u32([1, 2, 4, 8].as_ptr());
        let m1 = vld1q_u32([16, 32, 64, 128].as_ptr());
        let m2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
        let m3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
        let (s0, l0) = classify_loaded4(v0, a0, levels, one[0], adj[0], ones);
        let (s1, l1) = classify_loaded4(v1, a1, levels.add(4), one[1], adj[1], ones);
        let (s2, l2) = classify_loaded4(v2, a2, levels.add(8), one[2], adj[2], ones);
        let (s3, l3) = classify_loaded4(v3, a3, levels.add(12), one[3], adj[3], ones);
        let s = vorrq_u32(
            vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1)),
            vorrq_u32(vandq_u32(s2, m2), vandq_u32(s3, m3)),
        );
        let l = vorrq_u32(
            vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1)),
            vorrq_u32(vandq_u32(l2, m2), vandq_u32(l3, m3)),
        );
        (vaddvq_u32(s), vaddvq_u32(l))
    };
    if y == 0 {
        completed &= !1;
        retry |= 1;
        unsafe { *levels = 0; }
    }
    (completed, retry)
}

#[inline(always)]
unsafe fn classify_row_32<T: SampleLoad>(
    source: *const T,
    levels: *mut i32,
    one: [uint32x4_t; 8],
    adj: [uint32x4_t; 8],
    min_lo: uint32x4_t,
    min_hi: uint32x4_t,
    ones: int32x4_t,
    y: usize,
) -> (u32, u32) {
    let (mut completed, mut retry) = unsafe {
        let m0 = vld1q_u32([1, 2, 4, 8].as_ptr());
        let m1 = vld1q_u32([16, 32, 64, 128].as_ptr());
        let m2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
        let m3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
        let (v0, a0) = load_and_abs4(source);
        let (v1, a1) = load_and_abs4(source.add(4));
        let (v2, a2) = load_and_abs4(source.add(8));
        let (v3, a3) = load_and_abs4(source.add(12));
        let (lo_s, lo_l) = if y != 0 && !any_ge_min4(a0, a1, a2, a3, min_lo) {
            zero_row16(levels);
            (0, 0)
        } else {
            let (s0, l0) = classify_loaded4(v0, a0, levels, one[0], adj[0], ones);
            let (s1, l1) = classify_loaded4(v1, a1, levels.add(4), one[1], adj[1], ones);
            let (s2, l2) = classify_loaded4(v2, a2, levels.add(8), one[2], adj[2], ones);
            let (s3, l3) = classify_loaded4(v3, a3, levels.add(12), one[3], adj[3], ones);
            let s_lo = vorrq_u32(
                vorrq_u32(vandq_u32(s0, m0), vandq_u32(s1, m1)),
                vorrq_u32(vandq_u32(s2, m2), vandq_u32(s3, m3)),
            );
            let l_lo = vorrq_u32(
                vorrq_u32(vandq_u32(l0, m0), vandq_u32(l1, m1)),
                vorrq_u32(vandq_u32(l2, m2), vandq_u32(l3, m3)),
            );
            (vaddvq_u32(s_lo), vaddvq_u32(l_lo))
        };
        let (v4, a4) = load_and_abs4(source.add(16));
        let (v5, a5) = load_and_abs4(source.add(20));
        let (v6, a6) = load_and_abs4(source.add(24));
        let (v7, a7) = load_and_abs4(source.add(28));
        let (hi_s, hi_l) = if !any_ge_min4(a4, a5, a6, a7, min_hi) {
            zero_row16(levels.add(16));
            (0, 0)
        } else {
            let (s4, l4) = classify_loaded4(v4, a4, levels.add(16), one[4], adj[4], ones);
            let (s5, l5) = classify_loaded4(v5, a5, levels.add(20), one[5], adj[5], ones);
            let (s6, l6) = classify_loaded4(v6, a6, levels.add(24), one[6], adj[6], ones);
            let (s7, l7) = classify_loaded4(v7, a7, levels.add(28), one[7], adj[7], ones);
            let s_hi = vorrq_u32(
                vorrq_u32(vandq_u32(s4, m0), vandq_u32(s5, m1)),
                vorrq_u32(vandq_u32(s6, m2), vandq_u32(s7, m3)),
            );
            let l_hi = vorrq_u32(
                vorrq_u32(vandq_u32(l4, m0), vandq_u32(l5, m1)),
                vorrq_u32(vandq_u32(l6, m2), vandq_u32(l7, m3)),
            );
            (vaddvq_u32(s_hi) << 16, vaddvq_u32(l_hi) << 16)
        };
        (lo_s | hi_s, lo_l | hi_l)
    };
    if y == 0 {
        completed &= !1;
        retry |= 1;
        unsafe { *levels = 0; }
    }
    (completed, retry)
}

#[inline(always)]
unsafe fn load_bounds_8(bands: &[LevelBounds; 256], f_row: &[u8; 8]) -> ([uint32x4_t; 2], [uint32x4_t; 2]) {
    let b: [LevelBounds; 8] = std::array::from_fn(|i| bands[usize::from(f_row[i])]);
    let one0 = [b[0].one, b[1].one, b[2].one, b[3].one];
    let one1 = [b[4].one, b[5].one, b[6].one, b[7].one];
    let adj0 = [b[0].check_adjacent, b[1].check_adjacent, b[2].check_adjacent, b[3].check_adjacent];
    let adj1 = [b[4].check_adjacent, b[5].check_adjacent, b[6].check_adjacent, b[7].check_adjacent];
    unsafe {
        (
            [vld1q_u32(one0.as_ptr()), vld1q_u32(one1.as_ptr())],
            [vld1q_u32(adj0.as_ptr()), vld1q_u32(adj1.as_ptr())],
        )
    }
}

#[inline(always)]
unsafe fn load_bounds_16(
    bands: &[LevelBounds; 256],
    f_row: &[u8; 8],
) -> ([uint32x4_t; 4], [uint32x4_t; 4], uint32x4_t) {
    let b: [LevelBounds; 8] = std::array::from_fn(|i| bands[usize::from(f_row[i])]);
    let min_one = b.iter().map(|x| x.one).min().unwrap();
    unsafe {
        let one: [uint32x4_t; 4] = std::array::from_fn(|k| {
            vcombine_u32(vdup_n_u32(b[2 * k].one), vdup_n_u32(b[2 * k + 1].one))
        });
        let adj: [uint32x4_t; 4] = std::array::from_fn(|k| {
            vcombine_u32(
                vdup_n_u32(b[2 * k].check_adjacent),
                vdup_n_u32(b[2 * k + 1].check_adjacent),
            )
        });
        (one, adj, vdupq_n_u32(min_one))
    }
}

#[inline(always)]
unsafe fn load_bounds_32(
    bands: &[LevelBounds; 256],
    f_row: &[u8; 8],
) -> ([uint32x4_t; 8], [uint32x4_t; 8], uint32x4_t, uint32x4_t) {
    let b: [LevelBounds; 8] = std::array::from_fn(|i| bands[usize::from(f_row[i])]);
    let min_lo = b[..4].iter().map(|x| x.one).min().unwrap();
    let min_hi = b[4..].iter().map(|x| x.one).min().unwrap();
    unsafe {
        let one: [uint32x4_t; 8] = std::array::from_fn(|k| vdupq_n_u32(b[k].one));
        let adj: [uint32x4_t; 8] = std::array::from_fn(|k| vdupq_n_u32(b[k].check_adjacent));
        (one, adj, vdupq_n_u32(min_lo), vdupq_n_u32(min_hi))
    }
}

#[inline(always)]
fn classify_block_impl<T: SampleLoad, const N: usize>(
    transformed: &[[T; N]; N],
    baseline: &mut [[i32; N]; N],
    bands: &[LevelBounds; 256],
    scaling: ScalingList,
    mut on_row: impl FnMut(usize, &mut [i32; N], u32, u32),
) {
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    // SAFETY: N is 4, 8, 16, or 32; every chunk load/store stays within its row.
    // for_step bounds check_adjacent below i32::MAX, so saturated lanes (and
    // i32::MIN with magnitude 2^31) always fall through to retry.
    unsafe {
        let ones = vdupq_n_s32(1);
        let Some(table) = (N > 4).then(|| scaling.factors()).flatten() else {
            let b = bands[16];
            let one = vdupq_n_u32(b.one);
            let adj = vdupq_n_u32(b.check_adjacent);
            for (v, (src, dst)) in transformed.iter().zip(baseline.iter_mut()).enumerate() {
                let (single, retry) = classify_row_flat(src, dst, one, adj, ones, v);
                on_row(v, dst, single, retry);
            }
            return;
        };
        if N == 32 {
            for (g, (src_rows, dst_rows)) in transformed
                .chunks_exact(4)
                .zip(baseline.chunks_exact_mut(4))
                .enumerate()
            {
                let (one, adj, min_lo, min_hi) = load_bounds_32(bands, &table[g]);
                for dv in 0..4 {
                    let v = 4 * g + dv;
                    let dst = &mut dst_rows[dv];
                    let (single, retry) = classify_row_32(
                        src_rows[dv].as_ptr(),
                        dst.as_mut_ptr(),
                        one,
                        adj,
                        min_lo,
                        min_hi,
                        ones,
                        v,
                    );
                    on_row(v, dst, single, retry);
                }
            }
        } else if N == 16 {
            for (g, (src_rows, dst_rows)) in transformed
                .chunks_exact(2)
                .zip(baseline.chunks_exact_mut(2))
                .enumerate()
            {
                let (one, adj, min_one) = load_bounds_16(bands, &table[g]);
                for dv in 0..2 {
                    let v = 2 * g + dv;
                    let dst = &mut dst_rows[dv];
                    let (single, retry) = classify_row_16(
                        src_rows[dv].as_ptr(),
                        dst.as_mut_ptr(),
                        one,
                        adj,
                        min_one,
                        ones,
                        v,
                    );
                    on_row(v, dst, single, retry);
                }
            }
        } else {
            for (v, (src, dst)) in transformed.iter().zip(baseline.iter_mut()).enumerate() {
                let (one, adj) = load_bounds_8(bands, &table[v]);
                let (single, retry) =
                    classify_row_8(src.as_ptr(), dst.as_mut_ptr(), one, adj, ones, v);
                on_row(v, dst, single, retry);
            }
        }
    }
}

/// Write the zero and signed-one bands across an entire block, hoisting
/// flat or per-scaling-row thresholds across shared rows.
#[inline(always)]
pub(in super::super) fn classify_block<const N: usize>(
    transformed: &[[i64; N]; N],
    baseline: &mut [[i32; N]; N],
    bands: &[LevelBounds; 256],
    scaling: ScalingList,
    on_row: impl FnMut(usize, &mut [i32; N], u32, u32),
) {
    classify_block_impl(transformed, baseline, bands, scaling, on_row);
}

/// Write the zero and signed-one bands across an entire 8-bit `i32` block,
/// loading four `i32` coefficients directly per NEON vector.
#[cfg_attr(not(r222_forward_neon), allow(dead_code))]
#[inline(always)]
pub(in super::super) fn classify_block_i32<const N: usize>(
    transformed: &[[i32; N]; N],
    baseline: &mut [[i32; N]; N],
    bands: &[LevelBounds; 256],
    scaling: ScalingList,
    on_row: impl FnMut(usize, &mut [i32; N], u32, u32),
) {
    classify_block_impl(transformed, baseline, bands, scaling, on_row);
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn classify_impl<T: SampleLoad, const N: usize>(
    source: &[T; N], levels: &mut [i32; N], bands: &[LevelBounds; 256], scaling: ScalingList,
    y: usize,
) -> (u32, u32) {
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    // SAFETY: each chunk has four initialized coefficients and four output
    // lanes. The narrowed magnitude is sufficient for the band comparisons.
    // for_step bounds the second threshold below i32::MAX, so saturated
    // lanes always fall through to the original, full-width quantizer.
    unsafe {
        let ones = vdupq_n_s32(1);
        let Some(table) = (N > 4).then(|| scaling.factors()).flatten() else {
            let b = bands[16];
            return classify_row_flat(
                source,
                levels,
                vdupq_n_u32(b.one),
                vdupq_n_u32(b.check_adjacent),
                ones,
                y,
            );
        };
        let f_row = &table[y / (N / 8).max(1)];
        if N == 32 {
            let (one, adj, min_lo, min_hi) = load_bounds_32(bands, f_row);
            classify_row_32(source.as_ptr(), levels.as_mut_ptr(), one, adj, min_lo, min_hi, ones, y)
        } else if N == 16 {
            let (one, adj, min_one) = load_bounds_16(bands, f_row);
            classify_row_16(source.as_ptr(), levels.as_mut_ptr(), one, adj, min_one, ones, y)
        } else {
            let (one, adj) = load_bounds_8(bands, f_row);
            classify_row_8(source.as_ptr(), levels.as_mut_ptr(), one, adj, ones, y)
        }
    }
}

/// Write the zero and signed-one bands. Return the masks of completed
/// nonzero levels and of coefficients requiring the full quantizer.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
pub(in super::super) fn classify<const N: usize>(
    source: &[i64; N], levels: &mut [i32; N], bands: &[LevelBounds; 256], scaling: ScalingList,
    y: usize,
) -> (u32, u32) {
    classify_impl(source, levels, bands, scaling, y)
}

#[cfg(test)]
#[inline(always)]
pub(in super::super) fn classify_i32<const N: usize>(
    source: &[i32; N], levels: &mut [i32; N], bands: &[LevelBounds; 256], scaling: ScalingList,
    y: usize,
) -> (u32, u32) {
    classify_impl(source, levels, bands, scaling, y)
}

#[cfg(test)]
#[test]
fn vector_levels_match_the_signed_bands_and_keep_dc_separate() {
    fn check<const N: usize>() {
        for qp in 0..=51 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            let step = 64 * N as i64 * scale;
            for (dead_zone, rdoq) in [(false, false), (true, false), (false, true), (true, true)] {
                let bands = super::for_step(step, dead_zone, rdoq).unwrap();
                for list in [ScalingList::FLAT, ScalingList { mix: 125, intra: false },
                             ScalingList { mix: 65, intra: true }] {
                    let mut zero_block = [[0i64; N]; N];
                    let mut zero_levels = [[7; N]; N];
                    classify_block(&zero_block, &mut zero_levels, bands, list, |y, row, s, r| {
                        assert_eq!(s, 0);
                        assert_eq!(r, u32::from(y == 0));
                        assert!(row.iter().all(|&v| v == 0));
                    });
                    zero_block[0][0] = i64::from(bands[16].one);
                    classify_block(&zero_block, &mut zero_levels, bands, list, |y, row, s, r| {
                        assert_eq!(s, 0);
                        assert_eq!(r, u32::from(y == 0));
                        assert!(row.iter().all(|&v| v == 0));
                    });
                    let block: [[i64; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                        let bound = bands[usize::from(list.factor::<N>(x, y))];
                        let one = i64::from(bound.one);
                        let adjacent = i64::from(bound.check_adjacent);
                        let value = [0, one - 1, one, adjacent - 1, adjacent, adjacent + 1,
                                     i64::from(i32::MAX) + 1, i64::from(i32::MAX) * 2][(x + y) % 8];
                        if (x + y) % 2 == 0 { value } else { -value }
                    }));
                    let mut block_levels = [[7; N]; N];
                    let mut block_masks = [(0u32, 0u32); N];
                    classify_block(&block, &mut block_levels, bands, list, |y, _, s, r| {
                        block_masks[y] = (s, r);
                    });
                    for y in 0..N {
                        let mut row_levels = [7; N];
                        assert_eq!(classify(&block[y], &mut row_levels, bands, list, y), block_masks[y]);
                        assert_eq!(row_levels, block_levels[y]);
                        for shift in 0..8 {
                            let row: [i64; N] = std::array::from_fn(|x| {
                                let bound = bands[usize::from(list.factor::<N>(x, y))];
                                let one = i64::from(bound.one);
                                let adjacent = i64::from(bound.check_adjacent);
                                let value = [0, one - 1, one, adjacent - 1, adjacent, adjacent + 1,
                                             i64::from(i32::MAX) + 1, i64::from(i32::MAX) * 2][(x + shift) % 8];
                                if (x + y) % 2 == 0 { value } else { -value }
                            });
                            let mut levels = [7; N];
                            let (completed, retry) = classify(&row, &mut levels, bands, list, y);
                            for (x, &value) in row.iter().enumerate() {
                                let bound = bands[usize::from(list.factor::<N>(x, y))];
                                let magnitude = value.unsigned_abs();
                                let full = x == 0 && y == 0 || magnitude >= u64::from(bound.check_adjacent);
                                let single = !full && magnitude >= u64::from(bound.one);
                                assert_eq!(retry >> x & 1 != 0, full);
                                assert_eq!(completed >> x & 1 != 0, single);
                                assert_eq!(levels[x], if single { value.signum() as i32 } else { 0 });
                            }
                        }
                    }
                }
            }
        }
    }
    check::<4>(); check::<8>(); check::<16>(); check::<32>();
}

#[cfg(test)]
#[test]
fn vector_levels_i32_match_i64_including_extremes_and_i32_min() {
    fn check<const N: usize>() {
        for qp in 0..=51 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            let step = 64 * N as i64 * scale;
            for (dead_zone, rdoq) in [(false, false), (true, false), (false, true), (true, true)] {
                let bands = super::for_step(step, dead_zone, rdoq).unwrap();
                for list in [
                    ScalingList::FLAT,
                    ScalingList { mix: 125, intra: false },
                    ScalingList { mix: 65, intra: true },
                ] {
                    let block_i32: [[i32; N]; N] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            let bound = bands[usize::from(list.factor::<N>(x, y))];
                            let one = bound.one as i32;
                            let adjacent = bound.check_adjacent as i32;
                            let raw = [
                                0,
                                one - 1,
                                one,
                                adjacent - 1,
                                adjacent,
                                adjacent.saturating_add(1),
                                i32::MAX,
                                i32::MIN,
                            ][(x + y) % 8];
                            if raw == i32::MIN || (x + y) % 2 == 0 {
                                raw
                            } else {
                                -raw
                            }
                        })
                    });
                    let block_i64: [[i64; N]; N] = block_i32.map(|row| row.map(i64::from));
                    let mut levels_i64 = [[7; N]; N];
                    let mut masks_i64 = [(0u32, 0u32); N];
                    classify_block(&block_i64, &mut levels_i64, bands, list, |y, _, s, r| {
                        masks_i64[y] = (s, r);
                    });
                    let mut levels_i32 = [[7; N]; N];
                    let mut masks_i32 = [(0u32, 0u32); N];
                    classify_block_i32(&block_i32, &mut levels_i32, bands, list, |y, _, s, r| {
                        masks_i32[y] = (s, r);
                    });
                    assert_eq!(levels_i32, levels_i64);
                    assert_eq!(masks_i32, masks_i64);
                    for y in 0..N {
                        let mut row_levels = [7; N];
                        assert_eq!(
                            classify_i32(&block_i32[y], &mut row_levels, bands, list, y),
                            masks_i64[y]
                        );
                        assert_eq!(row_levels, levels_i64[y]);
                    }
                }
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}
