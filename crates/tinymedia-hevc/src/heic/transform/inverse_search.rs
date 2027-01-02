use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::heic) struct InverseSearch {
    pub(super) sparse: u8,
    pub(super) folded: bool,
}

pub(in crate::heic) fn inverse_search() -> InverseSearch {
    crate::scoped_once!(InverseSearch, || InverseSearch {
        sparse: crate::preset::tuning_var("R121_SPARSE_IDCT").ok()
            .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(12),
        folded: crate::preset::tuning_var("R121_FOLD_IDCT").as_deref() == Ok("1"),
    })
}

pub(in crate::heic) fn inverse_candidate<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, kind: Kind, depth: u8, scaling: ScalingList, active: i64,
    settings: InverseSearch,
) -> [[i32; N]; N] {
    let mut output = [[0i32; N]; N];
    inverse_candidate_into(levels, scale, kind, depth, scaling, active, settings, &mut output);
    output
}

pub(in crate::heic) fn inverse_candidate_into<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, kind: Kind, depth: u8, scaling: ScalingList, active: i64,
    settings: InverseSearch, output: &mut [[i32; N]; N],
) {
    // SAFETY: output has N rows of length N.
    unsafe { inverse_candidate_ptr(levels, scale, kind, depth, scaling, active, settings, output.as_mut_ptr()) };
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
#[inline]
pub(in crate::heic) fn can_use_small_inverse<const N: usize>(
    scale: i32, kind: Kind, depth: u8, settings: InverseSearch,
) -> bool {
    depth == 8 && scale <= i32::from(i16::MAX) && (
        N == 4 && scale >= 2 ||
        N == 8 && kind == Kind::Dct && scale >= 64 && !settings.folded
    )
}

// Consume the final inverse pass directly. The caller may read the entire
// output on Some; None leaves the buffer untouched for the general path.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8))]
pub(in crate::heic) fn inverse_reconstruct_8<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, kind: Kind, scaling: ScalingList,
    active: i64, settings: InverseSearch,
    prediction: &[[i32; N]; N], source: &[[i32; N]; N],
    output: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<i64> {
    let small = can_use_small_inverse::<N>(scale, kind, 8, settings);
    let sparse_limit = {
        let configured = N as i64 * i64::from(settings.sparse);
        if settings.folded {
            configured
        } else {
            configured.min(if N == 16 { 16 } else { 20 })
        }
    };
    let sparse = matches!(N, 16 | 32) && kind == Kind::Dct && active <= sparse_limit;
    let dense = !small && !sparse && matches!(N, 8 | 16 | 32)
        && kind == Kind::Dct && !settings.folded;
    if !small && !sparse && !dense {
        return None;
    }
    // SAFETY: all three kernels emit each aligned group of four indices
    // exactly once. Inputs and destination contain N*N samples. The largest
    // total squared error, 32*32*255*255, fits in i32.
    unsafe {
        let mut sink = inverse_neon::ReconstructSink8::new(
            output.as_mut_ptr().cast::<i32>(),
            prediction.as_flattened().as_ptr(),
            source.as_flattened().as_ptr(),
        );
        if small {
            inverse_neon::small_inverse_sink(levels, scale, kind, scaling, &mut sink);
        } else if sparse {
            inverse_neon::sparse_inverse_sink(levels, scale, scaling, &mut sink);
        } else {
            inverse_neon::inverse_stream_8_sink(levels, scale, scaling, &mut sink);
        }
        Some(sink.finish())
    }
}

pub(in crate::heic) unsafe fn inverse_candidate_ptr<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, kind: Kind, depth: u8, scaling: ScalingList, active: i64,
    settings: InverseSearch, output: *mut [i32; N],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
    if can_use_small_inverse::<N>(scale, kind, depth, settings) {
        // SAFETY: small_inverse emits each complete group of four samples once.
        inverse_neon::small_inverse(levels, scale, kind, scaling, |i, v| unsafe {
            std::arch::aarch64::vst1q_s32(output.cast::<i32>().add(i), v)
        });
        return;
    }
    if N >= 8 && kind == Kind::Dct {
        let configured = N as i64 * i64::from(settings.sparse);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
        let sparse_limit = if !settings.folded && matches!(N, 8 | 16 | 32) {
            configured.min(match N { 8 => 8, 16 => 16, _ => 20 })
        } else {
            configured
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon)))]
        let sparse_limit = configured;
        if active <= sparse_limit {
            unsafe { inverse_sparse_dct_ptr(levels, scale, depth, scaling, output) };
            return;
        }
        if settings.folded {
            unsafe { output.cast::<[[i32; N]; N]>().write(inverse_folded_dct(levels, scale, depth, scaling)) };
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
        if matches!(N, 8 | 16 | 32) {
            unsafe { inverse_neon::inverse_into_ptr(levels, scale, depth, scaling, output) };
            return;
        }
    }
    unsafe { output.cast::<[[i32; N]; N]>().write(inverse_scaled_ref(levels, scale, kind, depth, scaling)) };
}

pub(super) fn scaled_level<const N: usize>(level: i32, scale: i32, shift: u32, scaling: ScalingList, x: usize, y: usize) -> i32 {
    if scaling.mix == 0 {
        dequantize(level, scale, shift)
    } else {
        let factor = i64::from(scaling.factor::<N>(x, y));
        ((i64::from(level) * i64::from(scale) * factor + (1 << (shift - 1))) >> shift)
            .clamp(-32768, 32767) as i32
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r243_inverse_mask))]
#[inline(always)]
pub(super) fn inverse_row_mask<const N: usize>(row: &[i32; N]) -> u32 {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 8 | 16 | 32));
    // SAFETY: N is 8, 16, or 32; every four-lane load stays inside row.
    // Disjoint bit weights let horizontal addition assemble the exact bitmask.
    unsafe {
        let any = |v: int32x4_t| {
            let u = vreinterpretq_u64_s32(v);
            (vgetq_lane_u64::<0>(u) | vgetq_lane_u64::<1>(u)) != 0
        };
        let ptr = row.as_ptr();
        if N == 8 {
            let v0 = vld1q_s32(ptr);
            let v1 = vld1q_s32(ptr.add(4));
            if !any(vorrq_s32(v0, v1)) {
                return 0;
            }
            let b0 = vld1q_u32([1, 2, 4, 8].as_ptr());
            let b1 = vld1q_u32([16, 32, 64, 128].as_ptr());
            return vaddvq_u32(vorrq_u32(
                vbicq_u32(b0, vceqzq_s32(v0)),
                vbicq_u32(b1, vceqzq_s32(v1)),
            ));
        }
        if N == 16 {
            let v0 = vld1q_s32(ptr);
            let v1 = vld1q_s32(ptr.add(4));
            let v2 = vld1q_s32(ptr.add(8));
            let v3 = vld1q_s32(ptr.add(12));
            let o01 = vorrq_s32(v0, v1);
            let o23 = vorrq_s32(v2, v3);
            if !any(vorrq_s32(o01, o23)) {
                return 0;
            }
            let b0 = vld1q_u32([1, 2, 4, 8].as_ptr());
            let b1 = vld1q_u32([16, 32, 64, 128].as_ptr());
            let mut acc = vorrq_u32(
                vbicq_u32(b0, vceqzq_s32(v0)),
                vbicq_u32(b1, vceqzq_s32(v1)),
            );
            if any(o23) {
                let b2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
                let b3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
                acc = vorrq_u32(
                    acc,
                    vorrq_u32(
                        vbicq_u32(b2, vceqzq_s32(v2)),
                        vbicq_u32(b3, vceqzq_s32(v3)),
                    ),
                );
            }
            return vaddvq_u32(acc);
        }
        let v0 = vld1q_s32(ptr);
        let v1 = vld1q_s32(ptr.add(4));
        let v2 = vld1q_s32(ptr.add(8));
        let v3 = vld1q_s32(ptr.add(12));
        let v4 = vld1q_s32(ptr.add(16));
        let v5 = vld1q_s32(ptr.add(20));
        let v6 = vld1q_s32(ptr.add(24));
        let v7 = vld1q_s32(ptr.add(28));
        let lo = vorrq_s32(vorrq_s32(v0, v1), vorrq_s32(v2, v3));
        let hi = vorrq_s32(vorrq_s32(v4, v5), vorrq_s32(v6, v7));
        if !any(vorrq_s32(lo, hi)) {
            return 0;
        }
        let b0 = vld1q_u32([1, 2, 4, 8].as_ptr());
        let b1 = vld1q_u32([16, 32, 64, 128].as_ptr());
        let b2 = vld1q_u32([256, 512, 1024, 2048].as_ptr());
        let b3 = vld1q_u32([4096, 8192, 16384, 32768].as_ptr());
        let mut mask = 0u32;
        if any(lo) {
            let m01 = vorrq_u32(vbicq_u32(b0, vceqzq_s32(v0)), vbicq_u32(b1, vceqzq_s32(v1)));
            let m23 = vorrq_u32(vbicq_u32(b2, vceqzq_s32(v2)), vbicq_u32(b3, vceqzq_s32(v3)));
            mask |= vaddvq_u32(vorrq_u32(m01, m23));
        }
        if any(hi) {
            let m45 = vorrq_u32(vbicq_u32(b0, vceqzq_s32(v4)), vbicq_u32(b1, vceqzq_s32(v5)));
            let m67 = vorrq_u32(vbicq_u32(b2, vceqzq_s32(v6)), vbicq_u32(b3, vceqzq_s32(v7)));
            mask |= vaddvq_u32(vorrq_u32(m45, m67)) << 16;
        }
        mask
    }
}

#[cfg(test)]
pub(super) fn inverse_sparse_dct<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
) -> [[i32; N]; N] {
    let mut output = [[0x5a5a; N]; N];
    inverse_sparse_dct_into(levels, scale, depth, scaling, &mut output);
    output
}

pub(super) fn inverse_sparse_dct_into<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
    output: &mut [[i32; N]; N],
) {
    // SAFETY: output has N rows of length N.
    unsafe { inverse_sparse_dct_ptr(levels, scale, depth, scaling, output.as_mut_ptr()) };
}

// Returns `(used_columns, used_rows)`. A set bit in `used_columns` means
// every entry in that column has been initialized.
pub(super) fn sparse_columns<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
    columns_buf: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> (u32, u32) {
    let shift = N.ilog2() + u32::from(depth) - 5;
    let half = 1i64 << (shift - 1);
    let factors = if N <= 4 { None } else { scaling.factors() };
    let scale_div = (N / 8).max(1);
    let columns_ptr = columns_buf.as_mut_ptr().cast::<[i32; N]>();
    let mut used = 0u32;
    let mut rows_used = 0u32;
    for (y, row) in levels.iter().enumerate() {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r243_inverse_mask))]
        let mut mask = {
            let m = inverse_row_mask(row);
            if m == 0 {
                continue;
            }
            m
        };
        let y_bit = 1u32 << y;
        let f_row = factors.map(|t| &t[y / scale_div]);
        let dequant_at = |level: i32, x: usize| -> i32 {
            if let Some(f_row) = f_row {
                let factor = i64::from(f_row[x / scale_div]);
                ((i64::from(level) * i64::from(scale) * factor + half) >> shift)
                    .clamp(-32768, 32767) as i32
            } else {
                dequantize(level, scale, shift)
            }
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r243_inverse_mask))]
        {
            use std::arch::aarch64::*;
            if y == 0 {
                // Row 0 has constant DCT weight 64 and every active column is
                // initialized for the first time. value is in [-32768, 32767],
                // so value << 6 == value * 64 without overflow.
                while mask != 0 {
                    let x = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let value = dequant_at(row[x], x);
                    if value == 0 {
                        continue;
                    }
                    used |= 1u32 << x;
                    rows_used |= y_bit;
                    // SAFETY: x < N and N is a multiple of 4.
                    unsafe {
                        let col_ptr = (*columns_ptr.add(x)).as_mut_ptr();
                        let v = vdupq_n_s32(value << 6);
                        for i in (0..N).step_by(4) {
                            vst1q_s32(col_ptr.add(i), v);
                        }
                    }
                }
                continue;
            }
            let w_ptr = basis::<N>(y, Kind::Dct).as_ptr();
            if N == 16 {
                // SAFETY: N == 16 so w_ptr and each column hold 16 i32 elements.
                unsafe {
                    let w0 = vld1q_s32(w_ptr);
                    let w1 = vld1q_s32(w_ptr.add(4));
                    let w2 = vld1q_s32(w_ptr.add(8));
                    let w3 = vld1q_s32(w_ptr.add(12));
                    while mask != 0 {
                        let x = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let value = dequant_at(row[x], x);
                        if value == 0 {
                            continue;
                        }
                        rows_used |= y_bit;
                        let bit = 1u32 << x;
                        let col_ptr = (*columns_ptr.add(x)).as_mut_ptr();
                        if used & bit == 0 {
                            used |= bit;
                            vst1q_s32(col_ptr, vmulq_n_s32(w0, value));
                            vst1q_s32(col_ptr.add(4), vmulq_n_s32(w1, value));
                            vst1q_s32(col_ptr.add(8), vmulq_n_s32(w2, value));
                            vst1q_s32(col_ptr.add(12), vmulq_n_s32(w3, value));
                        } else {
                            vst1q_s32(col_ptr, vmlaq_n_s32(vld1q_s32(col_ptr), w0, value));
                            vst1q_s32(col_ptr.add(4), vmlaq_n_s32(vld1q_s32(col_ptr.add(4)), w1, value));
                            vst1q_s32(col_ptr.add(8), vmlaq_n_s32(vld1q_s32(col_ptr.add(8)), w2, value));
                            vst1q_s32(col_ptr.add(12), vmlaq_n_s32(vld1q_s32(col_ptr.add(12)), w3, value));
                        }
                    }
                }
                continue;
            }
            if N == 8 {
                // SAFETY: N == 8 so w_ptr and each column hold 8 i32 elements.
                unsafe {
                    let w0 = vld1q_s32(w_ptr);
                    let w1 = vld1q_s32(w_ptr.add(4));
                    while mask != 0 {
                        let x = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let value = dequant_at(row[x], x);
                        if value == 0 {
                            continue;
                        }
                        rows_used |= y_bit;
                        let bit = 1u32 << x;
                        let col_ptr = (*columns_ptr.add(x)).as_mut_ptr();
                        if used & bit == 0 {
                            used |= bit;
                            vst1q_s32(col_ptr, vmulq_n_s32(w0, value));
                            vst1q_s32(col_ptr.add(4), vmulq_n_s32(w1, value));
                        } else {
                            vst1q_s32(col_ptr, vmlaq_n_s32(vld1q_s32(col_ptr), w0, value));
                            vst1q_s32(col_ptr.add(4), vmlaq_n_s32(vld1q_s32(col_ptr.add(4)), w1, value));
                        }
                    }
                }
                continue;
            }
            // N == 32: hoist all 8 weight vectors for the active row.
            // SAFETY: N == 32 so w_ptr and each column hold 32 i32 elements.
            unsafe {
                let w: [int32x4_t; 8] = std::array::from_fn(|k| vld1q_s32(w_ptr.add(4 * k)));
                while mask != 0 {
                    let x = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let value = dequant_at(row[x], x);
                    if value == 0 {
                        continue;
                    }
                    rows_used |= y_bit;
                    let bit = 1u32 << x;
                    let col_ptr = (*columns_ptr.add(x)).as_mut_ptr();
                    if used & bit == 0 {
                        used |= bit;
                        for (k, &wk) in w.iter().enumerate() {
                            vst1q_s32(col_ptr.add(4 * k), vmulq_n_s32(wk, value));
                        }
                    } else {
                        for (k, &wk) in w.iter().enumerate() {
                            let p = col_ptr.add(4 * k);
                            vst1q_s32(p, vmlaq_n_s32(vld1q_s32(p), wk, value));
                        }
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r243_inverse_mask)))]
        {
            let weights = basis::<N>(y, Kind::Dct);
            for (x, &level) in row.iter().enumerate() {
                if level == 0 {
                    continue;
                }
                let value = dequant_at(level, x);
                if value == 0 {
                    continue;
                }
                rows_used |= y_bit;
                let bit = 1u32 << x;
                // SAFETY: x < N and each column is initialized before any read.
                unsafe {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if N.is_multiple_of(4) {
                        use std::arch::aarch64::*;
                        let col_ptr = (*columns_ptr.add(x)).as_mut_ptr();
                        let w_ptr = weights.as_ptr();
                        if used & bit == 0 {
                            used |= bit;
                            for i in (0..N).step_by(4) {
                                vst1q_s32(col_ptr.add(i), vmulq_n_s32(vld1q_s32(w_ptr.add(i)), value));
                            }
                        } else {
                            for i in (0..N).step_by(4) {
                                let acc = vld1q_s32(col_ptr.add(i));
                                vst1q_s32(col_ptr.add(i), vmlaq_n_s32(acc, vld1q_s32(w_ptr.add(i)), value));
                            }
                        }
                        continue;
                    }
                    let col = &mut *columns_ptr.add(x);
                    if used & bit == 0 {
                        used |= bit;
                        for (out, &coefficient) in col.iter_mut().zip(weights) {
                            *out = value * coefficient;
                        }
                    } else {
                        for (out, &coefficient) in col.iter_mut().zip(weights) {
                            *out += value * coefficient;
                        }
                    }
                }
            }
        }
    }
    (used, rows_used)
}

pub(in crate::heic) unsafe fn inverse_sparse_dct_ptr<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
    output: *mut [i32; N],
) {
    let mut columns_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let (mut used, _) = sparse_columns(levels, scale, depth, scaling, &mut columns_buf);
    let columns_ptr = columns_buf.as_ptr().cast::<[i32; N]>();
    if used == 0 {
        // SAFETY: output points to N rows of [i32; N].
        unsafe {
            for r in 0..N {
                output.add(r).write([0; N]);
            }
        }
        return;
    }
    let out_shift = 20 - depth;
    let out_round = 1 << (out_shift - 1);
    let first_u = used.trailing_zeros() as usize;
    used &= used - 1;
    let first_weights = basis::<N>(first_u, Kind::Dct);
    // SAFETY: first_u was marked in `used`, so its column is fully initialized.
    let first_col = unsafe { &*columns_ptr.add(first_u) };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        unsafe {
            let w_ptr = first_weights.as_ptr();
            if used == 0 {
                let vround = vdupq_n_s32(out_round);
                let vshift = vdupq_n_s32(-(i32::from(out_shift)));
                let vzero = vdupq_n_s32(0);
                for (r, &sum) in first_col.iter().enumerate() {
                    let value = ((sum + 64) >> 7).clamp(-32768, 32767);
                    let dst = (*output.add(r)).as_mut_ptr();
                    if value == 0 {
                        for i in (0..N).step_by(4) {
                            vst1q_s32(dst.add(i), vzero);
                        }
                    } else {
                        for i in (0..N).step_by(4) {
                            let prod = vmulq_n_s32(vld1q_s32(w_ptr.add(i)), value);
                            vst1q_s32(dst.add(i), vshlq_s32(vaddq_s32(prod, vround), vshift));
                        }
                    }
                }
                return;
            }
            let vzero = vdupq_n_s32(0);
            for (r, &sum) in first_col.iter().enumerate() {
                let value = ((sum + 64) >> 7).clamp(-32768, 32767);
                let dst = (*output.add(r)).as_mut_ptr();
                if value == 0 {
                    for i in (0..N).step_by(4) {
                        vst1q_s32(dst.add(i), vzero);
                    }
                } else {
                    for i in (0..N).step_by(4) {
                        vst1q_s32(dst.add(i), vmulq_n_s32(vld1q_s32(w_ptr.add(i)), value));
                    }
                }
            }
            while used != 0 {
                let u = used.trailing_zeros() as usize;
                used &= used - 1;
                let w_ptr = basis::<N>(u, Kind::Dct).as_ptr();
                let col = &*columns_ptr.add(u);
                for (r, &sum) in col.iter().enumerate() {
                    let value = ((sum + 64) >> 7).clamp(-32768, 32767);
                    if value == 0 {
                        continue;
                    }
                    let dst = (*output.add(r)).as_mut_ptr();
                    for i in (0..N).step_by(4) {
                        let acc = vld1q_s32(dst.add(i));
                        vst1q_s32(dst.add(i), vmlaq_n_s32(acc, vld1q_s32(w_ptr.add(i)), value));
                    }
                }
            }
            let vround = vdupq_n_s32(out_round);
            let vshift = vdupq_n_s32(-(i32::from(out_shift)));
            for r in 0..N {
                let dst = (*output.add(r)).as_mut_ptr();
                for i in (0..N).step_by(4) {
                    let v = vld1q_s32(dst.add(i));
                    vst1q_s32(dst.add(i), vshlq_s32(vaddq_s32(v, vround), vshift));
                }
            }
            return;
        }
    }
    unsafe {
        if used == 0 {
            for (r, &sum) in first_col.iter().enumerate() {
                let value = ((sum + 64) >> 7).clamp(-32768, 32767);
                let row = &mut *output.add(r);
                for (out, &coefficient) in row.iter_mut().zip(first_weights) {
                    *out = (value * coefficient + out_round) >> out_shift;
                }
            }
            return;
        }
        for (r, &sum) in first_col.iter().enumerate() {
            let value = ((sum + 64) >> 7).clamp(-32768, 32767);
            let row = &mut *output.add(r);
            for (out, &coefficient) in row.iter_mut().zip(first_weights) {
                *out = value * coefficient;
            }
        }
        while used != 0 {
            let u = used.trailing_zeros() as usize;
            used &= used - 1;
            let weights = basis::<N>(u, Kind::Dct);
            let col = &*columns_ptr.add(u);
            for (r, &sum) in col.iter().enumerate() {
                let value = ((sum + 64) >> 7).clamp(-32768, 32767);
                if value == 0 { continue; }
                let row = &mut *output.add(r);
                for (out, &coefficient) in row.iter_mut().zip(weights) {
                    *out += value * coefficient;
                }
            }
        }
        for r in 0..N {
            for value in (&mut *output.add(r)).iter_mut() {
                *value = (*value + out_round) >> out_shift;
            }
        }
    }
}

pub(super) struct OddDct<const N: usize, const HALF: usize>;

impl<const N: usize, const HALF: usize> OddDct<N, HALF> {
    pub(super) const BASIS: [[i32; HALF]; HALF] = {
        let mut basis = [[0; HALF]; HALF];
        let mut x = 0;
        while x < HALF {
            let mut k = 0;
            while k < HALF {
                basis[x][k] = DCT[(2 * k + 1) * (32 / N)][x];
                k += 1;
            }
            x += 1;
        }
        basis
    };
}

// Odd basis rows change sign at the mirror position. The even rows use
// the basis of the next smaller transform and can be evaluated once.
#[inline(always)]
pub(super) fn folded_line<const N: usize, const HALF: usize>(
    values: [i32; N], even_line: impl FnOnce([i32; HALF]) -> [i32; HALF],
) -> [i32; N] {
    let even = even_line(std::array::from_fn(|k| values[2 * k]));
    let odd: [i32; HALF] = std::array::from_fn(|k| values[2 * k + 1]);
    let mut result = [0; N];
    for (x, weights) in OddDct::<N, HALF>::BASIS.iter().enumerate() {
        let contribution = odd.iter().zip(weights).map(|(v, w)| v * w).sum::<i32>();
        result[x] = even[x] + contribution;
        result[N - x - 1] = even[x] - contribution;
    }
    result
}

#[inline(always)]
pub(super) fn fold_4(values: [i32; 4]) -> [i32; 4] {
    folded_line::<4, 2>(values, |[a, b]| [64 * (a + b), 64 * (a - b)])
}

#[inline(always)]
pub(super) fn fold_8(values: [i32; 8]) -> [i32; 8] {
    folded_line::<8, 4>(values, fold_4)
}

#[inline(always)]
pub(super) fn fold_16(values: [i32; 16]) -> [i32; 16] {
    folded_line::<16, 8>(values, fold_8)
}

#[inline(always)]
pub(super) fn inverse_line<const N: usize>(values: [i32; N]) -> [i32; N] {
    let mut output = [0; N];
    match N {
        8 => output.copy_from_slice(&fold_8(values.as_slice().try_into().unwrap())),
        16 => output.copy_from_slice(&fold_16(values.as_slice().try_into().unwrap())),
        32 => output.copy_from_slice(&folded_line::<32, 16>(values.as_slice().try_into().unwrap(), fold_16)),
        _ => unreachable!(),
    }
    output
}

pub(super) fn inverse_folded_dct<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
) -> [[i32; N]; N] {
    let shift = N.ilog2() + u32::from(depth) - 5;
    let columns: [[i32; N]; N] = std::array::from_fn(|x| {
        let scaled = std::array::from_fn(|y| scaled_level::<N>(levels[y][x], scale, shift, scaling, x, y));
        inverse_line(scaled).map(|sum| ((sum + 64) >> 7).clamp(-32768, 32767))
    });
    let shift = 20 - depth;
    std::array::from_fn(|y| {
        let row = std::array::from_fn(|x| columns[x][y]);
        inverse_line(row).map(|value| (value + (1 << (shift - 1))) >> shift)
    })
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    target_feature = "neon",
    r243_inverse_mask
))]
#[test]
fn inverse_mask_keeps_each_position_and_high_bit() {
    pub(super) fn check<const N: usize>() {
        for mask in [
            0,
            1,
            0x80000000,
            0x55555555,
            0xaaaaaaaa,
            0x9182bdf7,
            u32::MAX,
        ] {
            let row: [i32; N] = std::array::from_fn(|i| {
                if mask & (1 << i) == 0 {
                    0
                } else if i % 2 == 0 {
                    1
                } else {
                    i32::MIN
                }
            });
            assert_eq!(inverse_row_mask(&row), mask & (u32::MAX >> (32 - N)));
        }
    }
    check::<8>();
    check::<16>();
    check::<32>();
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8))]
mod inverse_pixel_tests {
    use super::*;

    // Independent scalar reference with no sparse routing or SIMD calls.
    fn scalar<const N: usize>(
        levels: &[[i32; N]; N], scale: i32, kind: Kind, scaling: ScalingList,
    ) -> [[i32; N]; N] {
        let shift = N.ilog2() + 3;
        let scaled: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
            let product = i64::from(levels[y][x]) * i64::from(scale)
                * i64::from(scaling.factor::<N>(x, y));
            ((product + (1 << (shift - 1))) >> shift).clamp(-32768, 32767) as i32
        }));
        if kind == Kind::Skip {
            return scaled.map(|row| row.map(|v| (v + 16) >> 5));
        }
        let middle: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
            let sum: i32 = (0..N).map(|k| scaled[k][x] * basis::<N>(k, kind)[y]).sum();
            ((sum + 64) >> 7).clamp(-32768, 32767)
        }));
        std::array::from_fn(|y| std::array::from_fn(|x| horizontal(&middle[y], x, kind, 8)))
    }

    fn compare<const N: usize>(levels: &[[i32; N]; N], scale: i32, kind: Kind, scaling: ScalingList) {
        let settings = InverseSearch { sparse: 6, folded: false };
        let source = std::array::from_fn(|y| std::array::from_fn(|x| ((y * 93 + x * 47) & 255) as i32));
        let prediction = std::array::from_fn(|y| std::array::from_fn(|x| {
            [0, 1, 17, 127, 128, 239, 254, 255][(x + 3 * y) & 7]
        }));
        let residual = scalar(levels, scale, kind, scaling);
        let mut expected = residual;
        let mut sse = 0;
        for y in 0..N {
            for x in 0..N {
                let value = (prediction[y][x] + residual[y][x]).clamp(0, 255);
                expected[y][x] = value;
                sse += i64::from(value - source[y][x]).pow(2);
            }
        }
        let mut out = std::mem::MaybeUninit::new([[-1; N]; N]);
        let error = inverse_reconstruct_8(levels, scale, kind, scaling, 1, settings,
            &prediction, &source, &mut out);
        // SAFETY: initialized with a sentinel so missed stores also fail.
        assert_eq!(unsafe { out.assume_init() }, expected);
        assert_eq!(error, Some(sse));
        if N <= 8 {
            assert_eq!(inverse_candidate(levels, scale, kind, 8, scaling, 1, settings), residual);
        } else {
            let mut raw = [[i32::MIN; N]; N];
            inverse_neon::sparse_inverse(levels, scale, scaling, |i, v| {
                let dst = &mut raw.as_flattened_mut()[i..i + 4];
                unsafe { std::arch::aarch64::vst1q_s32(dst.as_mut_ptr(), v) };
            });
            assert_eq!(raw, residual);
        }
    }

    #[test]
    fn small_inverse_matches_scalar_before_and_after_clipping() {
        for qp in 0..=51 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            for scaling in [ScalingList::FLAT, ScalingList { mix: 65, intra: true },
                            ScalingList { mix: MAX_SCALING_MIX, intra: false }] {
                for seed in 0..16 {
                    let value = |x, y| {
                        let m = if scaling.mix == 0 { 511 } else { 65535 };
                        [-m, -127, -33, -16, -3, -2, -1, 0, 1, 2, 3, 15, 16, 31, 128, m]
                            [(seed + x + 5 * y + x * y) % 16]
                    };
                    let block = std::array::from_fn(|y| std::array::from_fn(|x| value(x, y)));
                    for kind in [Kind::Dct, Kind::Dst, Kind::Skip] {
                        compare::<4>(&block, scale, kind, scaling);
                    }
                    if scale >= 64 {
                        let block = std::array::from_fn(|y| std::array::from_fn(|x| value(x, y)));
                        compare::<8>(&block, scale, Kind::Dct, scaling);
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_tiles_cover_every_column_and_round_before_clipping() {
        fn check<const N: usize>() {
            for seed in 0..N + 3 {
                let levels = std::array::from_fn(|y| std::array::from_fn(|x| {
                    if x == seed || seed == N + 1 && (x + 7 * y) % 11 == 0 || seed == N + 2 {
                        [1, -1, -3, 4, -9, 16, 60, -255][(x + 5 * y) % 8]
                    } else { 0 }
                }));
                for scale in [40, 640, 14592] {
                    for scaling in [ScalingList::FLAT, ScalingList { mix: 125, intra: false }] {
                        compare::<N>(&levels, scale, Kind::Dct, scaling);
                    }
                }
            }
        }
        check::<16>();
        check::<32>();
    }

    #[test]
    fn dense_inverse_reconstruct_8_matches_scalar() {
        fn check<const N: usize>(scales: &[i32]) {
            let settings = InverseSearch { sparse: 6, folded: false };
            let source = std::array::from_fn(|y| std::array::from_fn(|x| ((y * 93 + x * 47) & 255) as i32));
            let prediction = std::array::from_fn(|y| std::array::from_fn(|x| {
                [0, 1, 17, 127, 128, 239, 254, 255][(x + 3 * y) & 7]
            }));
            for &scale in scales {
                for scaling in [
                    ScalingList::FLAT,
                    ScalingList { mix: 65, intra: true },
                    ScalingList { mix: MAX_SCALING_MIX, intra: false },
                ] {
                    let levels: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                        [1, -1, -3, 4, -9, 16, 60, -255][(x * 3 + 5 * y) % 8]
                    }));
                    let residual = scalar(&levels, scale, Kind::Dct, scaling);
                    let mut expected = residual;
                    let mut sse = 0;
                    for y in 0..N {
                        for x in 0..N {
                            let value = (prediction[y][x] + residual[y][x]).clamp(0, 255);
                            expected[y][x] = value;
                            sse += i64::from(value - source[y][x]).pow(2);
                        }
                    }
                    let mut out = std::mem::MaybeUninit::new([[-1; N]; N]);
                    let error = inverse_reconstruct_8(
                        &levels, scale, Kind::Dct, scaling, (N * N) as i64, settings,
                        &prediction, &source, &mut out,
                    );
                    assert_eq!(error, Some(sse));
                    // SAFETY: initialized with a sentinel and written by inverse_reconstruct_8.
                    assert_eq!(unsafe { out.assume_init() }, expected);
                }
            }
        }
        check::<8>(&[40, 57, 64, 14592]);
        check::<16>(&[40, 640, 14592]);
        check::<32>(&[40, 640, 14592]);
    }

    #[test]
    fn inverse_reconstruct_8_fast_paths_match_scalar() {
        fn check<const N: usize>() {
            let settings = InverseSearch { sparse: 6, folded: false };
            let source: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                ((y * 93 + x * 47 + 19) & 255) as i32
            }));
            let prediction: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                [0, 1, 17, 127, 128, 239, 254, 255][(x + 3 * y) & 7]
            }));
            let verify = |levels: &[[i32; N]; N], scale: i32, scaling: ScalingList| {
                let residual = scalar(levels, scale, Kind::Dct, scaling);
                let mut expected = residual;
                let mut sse = 0;
                for y in 0..N {
                    for x in 0..N {
                        let value = (prediction[y][x] + residual[y][x]).clamp(0, 255);
                        expected[y][x] = value;
                        sse += i64::from(value - source[y][x]).pow(2);
                    }
                }
                for active in [1i64, (N * N) as i64] {
                    let mut out = std::mem::MaybeUninit::new([[-1; N]; N]);
                    let error = inverse_reconstruct_8(
                        levels, scale, Kind::Dct, scaling, active, settings,
                        &prediction, &source, &mut out,
                    );
                    assert_eq!(error, Some(sse));
                    // SAFETY: initialized with a sentinel and written by inverse_reconstruct_8.
                    assert_eq!(unsafe { out.assume_init() }, expected);
                }
            };
            let scalings = [
                ScalingList::FLAT,
                ScalingList { mix: 65, intra: true },
                ScalingList { mix: MAX_SCALING_MIX, intra: false },
            ];
            for scaling in scalings {
                for scale in [40, 640, 14_592] {
                    // Zero block
                    verify(&[[0; N]; N], scale, scaling);
                    // DC-only block (including saturating non-flat levels)
                    for dc in [-300, -1, 1, 300] {
                        let mut levels = [[0; N]; N];
                        levels[0][0] = dc;
                        verify(&levels, scale, scaling);
                    }
                    if scaling.mix != 0 {
                        for dc in [-65_535, 65_535] {
                            let mut levels = [[0; N]; N];
                            levels[0][0] = dc;
                            verify(&levels, scale, scaling);
                        }
                    }
                    // Row-0-only block (m0/m4/m2/m1 combinations)
                    let mut row0 = [[0; N]; N];
                    for x in 0..N {
                        if x % 3 != 1 {
                            row0[0][x] = [5, -13, 29, -7, 11, -3][x % 6];
                        }
                    }
                    verify(&row0, scale, scaling);
                    // Col-0-only block
                    let mut col0 = [[0; N]; N];
                    for y in 0..N {
                        if y % 2 == 0 || y < 5 {
                            col0[y][0] = [-9, 17, -4, 31, -2][y % 5];
                        }
                    }
                    verify(&col0, scale, scaling);
                    // Top-left 4x4 and triangular sub-blocks
                    let mut tl4 = [[0; N]; N];
                    for y in 0..4 {
                        for x in 0..4 {
                            tl4[y][x] = [3, -8, 12, -1][(x + 3 * y) % 4];
                        }
                    }
                    verify(&tl4, scale, scaling);
                }
            }
        }
        check::<8>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn inverse_dispatch_preserves_fallbacks() {
        let settings = InverseSearch { sparse: 6, folded: false };
        let folded = InverseSearch { folded: true, ..settings };
        assert!(!can_use_small_inverse::<4>(160, Kind::Dct, 10, settings));
        assert!(!can_use_small_inverse::<8>(57, Kind::Dct, 8, settings));
        assert!(!can_use_small_inverse::<8>(160, Kind::Dct, 8, folded));
        let a = [[0; 16]; 16];
        let mut out = std::mem::MaybeUninit::new([[77; 16]; 16]);
        assert_eq!(inverse_reconstruct_8(&a, 160, Kind::Dct, ScalingList::FLAT,
            97, folded, &a, &a, &mut out), None);
        // SAFETY: initialized above, the fallback must leave it unchanged.
        assert_eq!(unsafe { out.assume_init() }, [[77; 16]; 16]);
    }
}
