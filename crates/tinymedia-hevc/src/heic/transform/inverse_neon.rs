use super::*;
use std::arch::aarch64::*;

const WEIGHTS: [[i16; 32]; 32] = {
    let mut weights = [[0; 32]; 32];
    let mut y = 0;
    while y < 32 {
        let mut x = 0;
        while x < 32 {
            weights[y][x] = DCT[y][x] as i16;
            x += 1;
        }
        y += 1;
    }
    weights
};

pub(super) fn inverse<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
) -> [[i32; N]; N] {
    let mut output = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    // SAFETY: inverse_into_ptr writes every element of output.
    unsafe {
        inverse_into_ptr(levels, scale, depth, scaling, output.as_mut_ptr().cast::<[i32; N]>());
        output.assume_init()
    }
}

pub(super) fn inverse_into<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
    output: &mut [[i32; N]; N],
) {
    // SAFETY: output has N rows of length N.
    unsafe { inverse_into_ptr(levels, scale, depth, scaling, output.as_mut_ptr()) };
}

pub(super) trait ResidualSink {
    unsafe fn store(&mut self, offset: usize, residual: int32x4_t);

    #[inline(always)]
    unsafe fn store2(&mut self, i0: usize, r0: int32x4_t, i1: usize, r1: int32x4_t) {
        unsafe {
            self.store(i0, r0);
            self.store(i1, r1);
        }
    }

    #[inline(always)]
    unsafe fn store4(
        &mut self,
        i0: usize, r0: int32x4_t,
        i1: usize, r1: int32x4_t,
        i2: usize, r2: int32x4_t,
        i3: usize, r3: int32x4_t,
    ) {
        unsafe {
            self.store2(i0, r0, i1, r1);
            self.store2(i2, r2, i3, r3);
        }
    }

    #[inline(always)]
    unsafe fn store_const_span(&mut self, offset: usize, count: usize, value: int32x4_t) {
        debug_assert!(count.is_multiple_of(4));
        unsafe {
            let mut i = 0;
            while i + 16 <= count {
                self.store4(
                    offset + i, value,
                    offset + i + 4, value,
                    offset + i + 8, value,
                    offset + i + 12, value,
                );
                i += 16;
            }
            while i < count {
                self.store(offset + i, value);
                i += 4;
            }
        }
    }
}

struct ClosureSink<F>(F);

impl<F: FnMut(usize, int32x4_t)> ResidualSink for ClosureSink<F> {
    #[inline(always)]
    unsafe fn store(&mut self, offset: usize, residual: int32x4_t) {
        (self.0)(offset, residual);
    }
}

struct PtrSink(*mut i32);

impl ResidualSink for PtrSink {
    #[inline(always)]
    unsafe fn store(&mut self, offset: usize, residual: int32x4_t) {
        unsafe { vst1q_s32(self.0.add(offset), residual) };
    }
}

#[cfg(r336_reconstruct8)]
pub(super) struct ReconstructSink8 {
    dst: *mut i32,
    base: *const i32,
    src: *const i32,
    zero: int32x4_t,
    limit: int32x4_t,
    sum0: int32x4_t,
    sum1: int32x4_t,
}

#[cfg(r336_reconstruct8)]
impl ReconstructSink8 {
    #[inline(always)]
    pub(super) unsafe fn new(dst: *mut i32, base: *const i32, src: *const i32) -> Self {
        unsafe {
            let zero = vdupq_n_s32(0);
            Self {
                dst,
                base,
                src,
                zero,
                limit: vdupq_n_s32(255),
                sum0: zero,
                sum1: zero,
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn finish(self) -> i64 {
        // The largest total squared error, 32*32*255*255 = 66_585_600, fits in i32.
        unsafe { i64::from(vaddvq_s32(vaddq_s32(self.sum0, self.sum1))) }
    }
}

#[cfg(r336_reconstruct8)]
impl ResidualSink for ReconstructSink8 {
    #[inline(always)]
    unsafe fn store(&mut self, i: usize, residual: int32x4_t) {
        unsafe {
            let value = vaddq_s32(residual, vld1q_s32(self.base.add(i)));
            let decoded = vmaxq_s32(self.zero, vminq_s32(self.limit, value));
            let diff = vsubq_s32(decoded, vld1q_s32(self.src.add(i)));
            self.sum0 = vmlaq_s32(self.sum0, diff, diff);
            vst1q_s32(self.dst.add(i), decoded);
        }
    }

    #[inline(always)]
    unsafe fn store2(&mut self, i0: usize, r0: int32x4_t, i1: usize, r1: int32x4_t) {
        unsafe {
            let v0 = vaddq_s32(r0, vld1q_s32(self.base.add(i0)));
            let v1 = vaddq_s32(r1, vld1q_s32(self.base.add(i1)));
            let d0 = vmaxq_s32(self.zero, vminq_s32(self.limit, v0));
            let d1 = vmaxq_s32(self.zero, vminq_s32(self.limit, v1));
            vst1q_s32(self.dst.add(i0), d0);
            vst1q_s32(self.dst.add(i1), d1);
            let e0 = vsubq_s32(d0, vld1q_s32(self.src.add(i0)));
            let e1 = vsubq_s32(d1, vld1q_s32(self.src.add(i1)));
            self.sum0 = vmlaq_s32(self.sum0, e0, e0);
            self.sum1 = vmlaq_s32(self.sum1, e1, e1);
        }
    }

    #[inline(always)]
    unsafe fn store_const_span(&mut self, offset: usize, count: usize, value: int32x4_t) {
        debug_assert!(count.is_multiple_of(4));
        unsafe {
            let zero = self.zero;
            let limit = self.limit;
            let mut s0 = self.sum0;
            let mut s1 = self.sum1;
            let mut s2 = zero;
            let mut s3 = zero;
            let mut i = 0;
            while i + 16 <= count {
                let p = offset + i;
                let v0 = vaddq_s32(value, vld1q_s32(self.base.add(p)));
                let v1 = vaddq_s32(value, vld1q_s32(self.base.add(p + 4)));
                let v2 = vaddq_s32(value, vld1q_s32(self.base.add(p + 8)));
                let v3 = vaddq_s32(value, vld1q_s32(self.base.add(p + 12)));
                let d0 = vmaxq_s32(zero, vminq_s32(limit, v0));
                let d1 = vmaxq_s32(zero, vminq_s32(limit, v1));
                let d2 = vmaxq_s32(zero, vminq_s32(limit, v2));
                let d3 = vmaxq_s32(zero, vminq_s32(limit, v3));
                vst1q_s32(self.dst.add(p), d0);
                vst1q_s32(self.dst.add(p + 4), d1);
                vst1q_s32(self.dst.add(p + 8), d2);
                vst1q_s32(self.dst.add(p + 12), d3);
                let e0 = vsubq_s32(d0, vld1q_s32(self.src.add(p)));
                let e1 = vsubq_s32(d1, vld1q_s32(self.src.add(p + 4)));
                let e2 = vsubq_s32(d2, vld1q_s32(self.src.add(p + 8)));
                let e3 = vsubq_s32(d3, vld1q_s32(self.src.add(p + 12)));
                s0 = vmlaq_s32(s0, e0, e0);
                s1 = vmlaq_s32(s1, e1, e1);
                s2 = vmlaq_s32(s2, e2, e2);
                s3 = vmlaq_s32(s3, e3, e3);
                i += 16;
            }
            while i + 8 <= count {
                let p = offset + i;
                let v0 = vaddq_s32(value, vld1q_s32(self.base.add(p)));
                let v1 = vaddq_s32(value, vld1q_s32(self.base.add(p + 4)));
                let d0 = vmaxq_s32(zero, vminq_s32(limit, v0));
                let d1 = vmaxq_s32(zero, vminq_s32(limit, v1));
                vst1q_s32(self.dst.add(p), d0);
                vst1q_s32(self.dst.add(p + 4), d1);
                let e0 = vsubq_s32(d0, vld1q_s32(self.src.add(p)));
                let e1 = vsubq_s32(d1, vld1q_s32(self.src.add(p + 4)));
                s0 = vmlaq_s32(s0, e0, e0);
                s1 = vmlaq_s32(s1, e1, e1);
                i += 8;
            }
            while i < count {
                let p = offset + i;
                let v0 = vaddq_s32(value, vld1q_s32(self.base.add(p)));
                let d0 = vmaxq_s32(zero, vminq_s32(limit, v0));
                vst1q_s32(self.dst.add(p), d0);
                let e0 = vsubq_s32(d0, vld1q_s32(self.src.add(p)));
                s0 = vmlaq_s32(s0, e0, e0);
                i += 4;
            }
            self.sum0 = vaddq_s32(s0, s2);
            self.sum1 = vaddq_s32(s1, s3);
        }
    }
}

#[inline(always)]
unsafe fn vec4_any_nonzero(v: int32x4_t) -> bool {
    unsafe {
        let u = vreinterpretq_u64_s32(v);
        (vgetq_lane_u64::<0>(u) | vgetq_lane_u64::<1>(u)) != 0
    }
}

#[inline(always)]
unsafe fn vec4_i16_any_nonzero(v: int16x4_t) -> bool {
    unsafe { vget_lane_u64::<0>(vreinterpret_u64_s16(v)) != 0 }
}

#[inline(always)]
unsafe fn reverse4(v: int32x4_t) -> int32x4_t {
    unsafe {
        let pairs = vrev64q_s32(v);
        vextq_s32::<2>(pairs, pairs)
    }
}

#[inline(always)]
unsafe fn round7_pair(lo: int32x4_t, hi: int32x4_t) -> int16x8_t {
    unsafe { vqrshrn_high_n_s32::<7>(vqrshrn_n_s32::<7>(lo), hi) }
}

#[inline(always)]
unsafe fn transpose4_s32(rows: [int32x4_t; 4]) -> [int32x4_t; 4] {
    unsafe {
        let ab = vzip1q_s32(rows[0], rows[1]);
        let cd = vzip1q_s32(rows[2], rows[3]);
        let ef = vzip2q_s32(rows[0], rows[1]);
        let gh = vzip2q_s32(rows[2], rows[3]);
        [
            vreinterpretq_s32_s64(vzip1q_s64(
                vreinterpretq_s64_s32(ab),
                vreinterpretq_s64_s32(cd),
            )),
            vreinterpretq_s32_s64(vzip2q_s64(
                vreinterpretq_s64_s32(ab),
                vreinterpretq_s64_s32(cd),
            )),
            vreinterpretq_s32_s64(vzip1q_s64(
                vreinterpretq_s64_s32(ef),
                vreinterpretq_s64_s32(gh),
            )),
            vreinterpretq_s32_s64(vzip2q_s64(
                vreinterpretq_s64_s32(ef),
                vreinterpretq_s64_s32(gh),
            )),
        ]
    }
}

#[inline(always)]
unsafe fn idct4_lanes(
    c0: int16x4_t, c1: int16x4_t, c2: int16x4_t, c3: int16x4_t,
) -> [int32x4_t; 4] {
    unsafe {
        let a = vshlq_n_s32::<6>(vaddl_s16(c0, c2));
        let b = vshlq_n_s32::<6>(vsubl_s16(c0, c2));
        let c = vmlal_n_s16(vmull_n_s16(c1, 83), c3, 36);
        let d = vmlsl_n_s16(vmull_n_s16(c1, 36), c3, 83);
        [vaddq_s32(a, c), vaddq_s32(b, d), vsubq_s32(b, d), vsubq_s32(a, c)]
    }
}

#[inline(always)]
unsafe fn dequantize_col4_flat<const SHIFT: i32>(v: int32x4_t, scale16: i32) -> int16x4_t {
    unsafe { vqrshrn_n_s32::<SHIFT>(vmulq_n_s32(v, scale16)) }
}

// Clamping `level` to `[-m, m]` before 32-bit multiply is bit-exact with 64-bit
// saturating dequantization whenever `m * scale * 255 <= i32::MAX - half` and
// `m * scale * 16 >= (32768 << SHIFT)` (true for all HEVC QPs 0..51).
#[inline(always)]
unsafe fn dequantize_col4_scaled<const SHIFT: i32>(
    v: int32x4_t, sf: int32x4_t, neg_m: int32x4_t, pos_m: int32x4_t,
) -> int16x4_t {
    unsafe {
        let clamped = vmaxq_s32(neg_m, vminq_s32(pos_m, v));
        vqrshrn_n_s32::<SHIFT>(vmulq_s32(clamped, sf))
    }
}

#[inline(always)]
unsafe fn dequantize_col4_scaled_n<const SHIFT: i32>(
    v: int32x4_t, sf: i32, neg_m: int32x4_t, pos_m: int32x4_t,
) -> int16x4_t {
    unsafe {
        let clamped = vmaxq_s32(neg_m, vminq_s32(pos_m, v));
        vqrshrn_n_s32::<SHIFT>(vmulq_n_s32(clamped, sf))
    }
}

#[inline(always)]
fn scaled_clamp_bound<const SHIFT: i32>(scale: i32) -> Option<i32> {
    let half = 1i32 << (SHIFT - 1);
    if scale > 0 && scale <= (i32::MAX - half) / 255 {
        let m = (i32::MAX - half) / (scale * 255);
        if i64::from(m) * i64::from(scale) * 16 >= (32768i64 << SHIFT) {
            return Some(m);
        }
    }
    None
}

#[inline(always)]
unsafe fn finish_active_columns<const N: usize>(
    rows_by_col4: &[u32; 8],
    col_or: &[int16x4_t; 8],
) -> u32 {
    unsafe {
        let bit_weights = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let mut active_columns = 0u32;
        for g in 0..(N / 8) {
            if (rows_by_col4[2 * g] | rows_by_col4[2 * g + 1]) != 0 {
                let combined = vcombine_s16(col_or[2 * g], col_or[2 * g + 1]);
                let nz = u32::from(vaddvq_u16(vbicq_u16(bit_weights, vceqzq_s16(combined))));
                active_columns |= nz << (8 * g);
            }
        }
        active_columns
    }
}

#[inline(always)]
unsafe fn dequantize_rows_flat<const N: usize, const SHIFT: i32>(
    levels: &[[i32; N]; N],
    scale: i32,
    scaled_ptr: *mut [i16; N],
) -> ([u32; 8], u32) {
    let mut rows_by_col4 = [0u32; 8];
    let scale16 = scale.wrapping_mul(16);
    let guaranteed_nz = scale > (1i32 << (SHIFT - 5));
    unsafe {
        let mut col_or = [vdup_n_s16(0); 8];
        for (y, row) in levels.iter().enumerate() {
            let row_ptr = row.as_ptr();
            let y_bit = 1u32 << y;
            if N == 32 {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                let v2 = vld1q_s32(row_ptr.add(8));
                let v3 = vld1q_s32(row_ptr.add(12));
                let v4 = vld1q_s32(row_ptr.add(16));
                let v5 = vld1q_s32(row_ptr.add(20));
                let v6 = vld1q_s32(row_ptr.add(24));
                let v7 = vld1q_s32(row_ptr.add(28));
                let o0 = vorrq_s32(v0, v1);
                let o1 = vorrq_s32(v2, v3);
                let o2 = vorrq_s32(v4, v5);
                let o3 = vorrq_s32(v6, v7);
                if !vec4_any_nonzero(vorrq_s32(vorrq_s32(o0, o1), vorrq_s32(o2, o3))) {
                    continue;
                }
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                for (g, (lo, hi, any)) in [(v0, v1, o0), (v2, v3, o1), (v4, v5, o2), (v6, v7, o3)]
                    .into_iter()
                    .enumerate()
                {
                    if !vec4_any_nonzero(any) {
                        continue;
                    }
                    let c0 = 2 * g;
                    if vec4_any_nonzero(lo) {
                        let q = dequantize_col4_flat::<SHIFT>(lo, scale16);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c0), q);
                            col_or[c0] = vorr_s16(col_or[c0], q);
                            rows_by_col4[c0] |= y_bit;
                        }
                    }
                    let c1 = c0 + 1;
                    if vec4_any_nonzero(hi) {
                        let q = dequantize_col4_flat::<SHIFT>(hi, scale16);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c1), q);
                            col_or[c1] = vorr_s16(col_or[c1], q);
                            rows_by_col4[c1] |= y_bit;
                        }
                    }
                }
            } else if N == 16 {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                let v2 = vld1q_s32(row_ptr.add(8));
                let v3 = vld1q_s32(row_ptr.add(12));
                let o0 = vorrq_s32(v0, v1);
                let o1 = vorrq_s32(v2, v3);
                if !vec4_any_nonzero(vorrq_s32(o0, o1)) {
                    continue;
                }
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                for (g, (lo, hi, any)) in [(v0, v1, o0), (v2, v3, o1)].into_iter().enumerate() {
                    if !vec4_any_nonzero(any) {
                        continue;
                    }
                    let c0 = 2 * g;
                    if vec4_any_nonzero(lo) {
                        let q = dequantize_col4_flat::<SHIFT>(lo, scale16);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c0), q);
                            col_or[c0] = vorr_s16(col_or[c0], q);
                            rows_by_col4[c0] |= y_bit;
                        }
                    }
                    let c1 = c0 + 1;
                    if vec4_any_nonzero(hi) {
                        let q = dequantize_col4_flat::<SHIFT>(hi, scale16);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c1), q);
                            col_or[c1] = vorr_s16(col_or[c1], q);
                            rows_by_col4[c1] |= y_bit;
                        }
                    }
                }
            } else {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                if !vec4_any_nonzero(vorrq_s32(v0, v1)) {
                    continue;
                }
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                if vec4_any_nonzero(v0) {
                    let q = dequantize_col4_flat::<SHIFT>(v0, scale16);
                    if guaranteed_nz || vec4_i16_any_nonzero(q) {
                        vst1_s16(row_dst, q);
                        col_or[0] = vorr_s16(col_or[0], q);
                        rows_by_col4[0] |= y_bit;
                    }
                }
                if vec4_any_nonzero(v1) {
                    let q = dequantize_col4_flat::<SHIFT>(v1, scale16);
                    if guaranteed_nz || vec4_i16_any_nonzero(q) {
                        vst1_s16(row_dst.add(4), q);
                        col_or[1] = vorr_s16(col_or[1], q);
                        rows_by_col4[1] |= y_bit;
                    }
                }
            }
        }
        let active_columns = finish_active_columns::<N>(&rows_by_col4, &col_or);
        (rows_by_col4, active_columns)
    }
}

#[inline(always)]
unsafe fn dequantize_rows_scaled<const N: usize, const SHIFT: i32>(
    levels: &[[i32; N]; N],
    scale: i32,
    table: &[[u8; 8]; 8],
    clamp_m: i32,
    scaled_ptr: *mut [i16; N],
) -> ([u32; 8], u32) {
    let mut rows_by_col4 = [0u32; 8];
    let guaranteed_nz = scale > (1i32 << (SHIFT - 5));
    unsafe {
        let pos_m = vdupq_n_s32(clamp_m);
        let neg_m = vdupq_n_s32(-clamp_m);
        let mut col_or = [vdup_n_s16(0); 8];
        for (y, row) in levels.iter().enumerate() {
            let row_ptr = row.as_ptr();
            let y_bit = 1u32 << y;
            if N == 32 {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                let v2 = vld1q_s32(row_ptr.add(8));
                let v3 = vld1q_s32(row_ptr.add(12));
                let v4 = vld1q_s32(row_ptr.add(16));
                let v5 = vld1q_s32(row_ptr.add(20));
                let v6 = vld1q_s32(row_ptr.add(24));
                let v7 = vld1q_s32(row_ptr.add(28));
                let o0 = vorrq_s32(v0, v1);
                let o1 = vorrq_s32(v2, v3);
                let o2 = vorrq_s32(v4, v5);
                let o3 = vorrq_s32(v6, v7);
                if !vec4_any_nonzero(vorrq_s32(vorrq_s32(o0, o1), vorrq_s32(o2, o3))) {
                    continue;
                }
                let f_row = &table[y >> 2];
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                for (g, (lo, hi, any)) in [(v0, v1, o0), (v2, v3, o1), (v4, v5, o2), (v6, v7, o3)]
                    .into_iter()
                    .enumerate()
                {
                    if !vec4_any_nonzero(any) {
                        continue;
                    }
                    let c0 = 2 * g;
                    if vec4_any_nonzero(lo) {
                        let sf = scale * i32::from(f_row[c0]);
                        let q = dequantize_col4_scaled_n::<SHIFT>(lo, sf, neg_m, pos_m);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c0), q);
                            col_or[c0] = vorr_s16(col_or[c0], q);
                            rows_by_col4[c0] |= y_bit;
                        }
                    }
                    let c1 = c0 + 1;
                    if vec4_any_nonzero(hi) {
                        let sf = scale * i32::from(f_row[c1]);
                        let q = dequantize_col4_scaled_n::<SHIFT>(hi, sf, neg_m, pos_m);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c1), q);
                            col_or[c1] = vorr_s16(col_or[c1], q);
                            rows_by_col4[c1] |= y_bit;
                        }
                    }
                }
            } else if N == 16 {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                let v2 = vld1q_s32(row_ptr.add(8));
                let v3 = vld1q_s32(row_ptr.add(12));
                let o0 = vorrq_s32(v0, v1);
                let o1 = vorrq_s32(v2, v3);
                if !vec4_any_nonzero(vorrq_s32(o0, o1)) {
                    continue;
                }
                let f_row = &table[y >> 1];
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                for (g, (lo, hi, any)) in [(v0, v1, o0), (v2, v3, o1)].into_iter().enumerate() {
                    if !vec4_any_nonzero(any) {
                        continue;
                    }
                    let c0 = 2 * g;
                    if vec4_any_nonzero(lo) {
                        let sf = vcombine_s32(
                            vdup_n_s32(scale * i32::from(f_row[2 * c0])),
                            vdup_n_s32(scale * i32::from(f_row[2 * c0 + 1])),
                        );
                        let q = dequantize_col4_scaled::<SHIFT>(lo, sf, neg_m, pos_m);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c0), q);
                            col_or[c0] = vorr_s16(col_or[c0], q);
                            rows_by_col4[c0] |= y_bit;
                        }
                    }
                    let c1 = c0 + 1;
                    if vec4_any_nonzero(hi) {
                        let sf = vcombine_s32(
                            vdup_n_s32(scale * i32::from(f_row[2 * c1])),
                            vdup_n_s32(scale * i32::from(f_row[2 * c1 + 1])),
                        );
                        let q = dequantize_col4_scaled::<SHIFT>(hi, sf, neg_m, pos_m);
                        if guaranteed_nz || vec4_i16_any_nonzero(q) {
                            vst1_s16(row_dst.add(4 * c1), q);
                            col_or[c1] = vorr_s16(col_or[c1], q);
                            rows_by_col4[c1] |= y_bit;
                        }
                    }
                }
            } else {
                let v0 = vld1q_s32(row_ptr);
                let v1 = vld1q_s32(row_ptr.add(4));
                if !vec4_any_nonzero(vorrq_s32(v0, v1)) {
                    continue;
                }
                let f_row = &table[y];
                let w16 = vmovl_u8(vld1_u8(f_row.as_ptr()));
                let row_dst = (*scaled_ptr.add(y)).as_mut_ptr();
                if vec4_any_nonzero(v0) {
                    let sf = vmulq_n_s32(
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16))),
                        scale,
                    );
                    let q = dequantize_col4_scaled::<SHIFT>(v0, sf, neg_m, pos_m);
                    if guaranteed_nz || vec4_i16_any_nonzero(q) {
                        vst1_s16(row_dst, q);
                        col_or[0] = vorr_s16(col_or[0], q);
                        rows_by_col4[0] |= y_bit;
                    }
                }
                if vec4_any_nonzero(v1) {
                    let sf = vmulq_n_s32(
                        vreinterpretq_s32_u32(vmovl_high_u16(w16)),
                        scale,
                    );
                    let q = dequantize_col4_scaled::<SHIFT>(v1, sf, neg_m, pos_m);
                    if guaranteed_nz || vec4_i16_any_nonzero(q) {
                        vst1_s16(row_dst.add(4), q);
                        col_or[1] = vorr_s16(col_or[1], q);
                        rows_by_col4[1] |= y_bit;
                    }
                }
            }
        }
        let active_columns = finish_active_columns::<N>(&rows_by_col4, &col_or);
        (rows_by_col4, active_columns)
    }
}

#[inline(always)]
unsafe fn dequantize_rows_shift<const N: usize, const SHIFT: i32>(
    levels: &[[i32; N]; N],
    scale: i32,
    scaling: ScalingList,
    scaled_ptr: *mut [i16; N],
) -> Option<([u32; 8], u32)> {
    unsafe {
        if let Some(table) = scaling.factors() {
            let m = scaled_clamp_bound::<SHIFT>(scale)?;
            Some(dequantize_rows_scaled::<N, SHIFT>(levels, scale, table, m, scaled_ptr))
        } else {
            Some(dequantize_rows_flat::<N, SHIFT>(levels, scale, scaled_ptr))
        }
    }
}

unsafe fn dequantize_rows_scalar<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    shift: u32,
    scaling: ScalingList,
    scaled_ptr: *mut [i16; N],
) -> ([u32; 8], u32) {
    let mut rows_by_col4 = [0u32; 8];
    let mut active_columns = 0u32;
    for (y, row) in levels.iter().enumerate() {
        for g in 0..(N / 4) {
            let x0 = 4 * g;
            let mut chunk = [0i16; 4];
            let mut chunk_mask = 0u32;
            for dx in 0..4 {
                let x = x0 + dx;
                let level = row[x];
                if level != 0 {
                    let value = scaled_level::<N>(level, scale, shift, scaling, x, y) as i16;
                    if value != 0 {
                        chunk[dx] = value;
                        chunk_mask |= 1u32 << dx;
                    }
                }
            }
            if chunk_mask != 0 {
                unsafe {
                    let dst = (*scaled_ptr.add(y)).as_mut_ptr().add(x0);
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, 4);
                }
                rows_by_col4[g] |= 1u32 << y;
                active_columns |= chunk_mask << x0;
            }
        }
    }
    (rows_by_col4, active_columns)
}

#[inline(always)]
unsafe fn dequantize_rows<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
    scaled_ptr: *mut [i16; N],
) -> ([u32; 8], u32) {
    let shift = N.ilog2() + u32::from(depth) - 5;
    unsafe {
        let fast = match (N, shift) {
            (8, 6) => dequantize_rows_shift::<N, 6>(levels, scale, scaling, scaled_ptr),
            (8, 8) => dequantize_rows_shift::<N, 8>(levels, scale, scaling, scaled_ptr),
            (16, 7) => dequantize_rows_shift::<N, 7>(levels, scale, scaling, scaled_ptr),
            (16, 9) => dequantize_rows_shift::<N, 9>(levels, scale, scaling, scaled_ptr),
            (32, 8) => dequantize_rows_shift::<N, 8>(levels, scale, scaling, scaled_ptr),
            (32, 10) => dequantize_rows_shift::<N, 10>(levels, scale, scaling, scaled_ptr),
            _ => None,
        };
        if let Some(result) = fast {
            return result;
        }
        dequantize_rows_scalar(levels, scale, shift, scaling, scaled_ptr)
    }
}

#[inline(always)]
unsafe fn vert_e4_col4<const N: usize>(
    scaled: *const [i16; N], x: usize, m0: u32,
) -> [int32x4_t; 4] {
    unsafe {
        if m0 == 0 {
            return [vdupq_n_s32(0); 4];
        }
        if m0 == 1 {
            let c0 = vld1_s16((*scaled).as_ptr().add(x));
            let d = vshlq_n_s32::<6>(vmovl_s16(c0));
            return [d; 4];
        }
        let step = N / 4;
        let zero = vdup_n_s16(0);
        let load = |idx: usize| {
            if m0 & (1u32 << idx) != 0 {
                vld1_s16((*scaled.add(idx)).as_ptr().add(x))
            } else {
                zero
            }
        };
        idct4_lanes(load(0), load(step), load(2 * step), load(3 * step))
    }
}

#[inline(always)]
unsafe fn sparse_vert_odd4_col4<const N: usize>(
    scaled: *const [i16; N], x: usize, y_base: usize, mut mask: u32,
) -> [int32x4_t; 4] {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let s0 = vld1_s16((*scaled.add(k0)).as_ptr().add(x));
        let w0 = vld1_s16(WEIGHTS[k0 * stride].as_ptr().add(y_base));
        let mut acc = [
            vmull_lane_s16::<0>(s0, w0),
            vmull_lane_s16::<1>(s0, w0),
            vmull_lane_s16::<2>(s0, w0),
            vmull_lane_s16::<3>(s0, w0),
        ];
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let s = vld1_s16((*scaled.add(k)).as_ptr().add(x));
            let w = vld1_s16(WEIGHTS[k * stride].as_ptr().add(y_base));
            acc[0] = vmlal_lane_s16::<0>(acc[0], s, w);
            acc[1] = vmlal_lane_s16::<1>(acc[1], s, w);
            acc[2] = vmlal_lane_s16::<2>(acc[2], s, w);
            acc[3] = vmlal_lane_s16::<3>(acc[3], s, w);
        }
        acc
    }
}

#[inline(always)]
unsafe fn sparse_vert_odd8_col4<const N: usize>(
    scaled: *const [i16; N], x: usize, y_base: usize, mut mask: u32,
) -> [int32x4_t; 8] {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let s0 = vld1_s16((*scaled.add(k0)).as_ptr().add(x));
        let w0 = vld1q_s16(WEIGHTS[k0 * stride].as_ptr().add(y_base));
        let w0_lo = vget_low_s16(w0);
        let w0_hi = vget_high_s16(w0);
        let mut acc = [
            vmull_lane_s16::<0>(s0, w0_lo),
            vmull_lane_s16::<1>(s0, w0_lo),
            vmull_lane_s16::<2>(s0, w0_lo),
            vmull_lane_s16::<3>(s0, w0_lo),
            vmull_lane_s16::<0>(s0, w0_hi),
            vmull_lane_s16::<1>(s0, w0_hi),
            vmull_lane_s16::<2>(s0, w0_hi),
            vmull_lane_s16::<3>(s0, w0_hi),
        ];
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let s = vld1_s16((*scaled.add(k)).as_ptr().add(x));
            let w = vld1q_s16(WEIGHTS[k * stride].as_ptr().add(y_base));
            let w_lo = vget_low_s16(w);
            let w_hi = vget_high_s16(w);
            acc[0] = vmlal_lane_s16::<0>(acc[0], s, w_lo);
            acc[1] = vmlal_lane_s16::<1>(acc[1], s, w_lo);
            acc[2] = vmlal_lane_s16::<2>(acc[2], s, w_lo);
            acc[3] = vmlal_lane_s16::<3>(acc[3], s, w_lo);
            acc[4] = vmlal_lane_s16::<0>(acc[4], s, w_hi);
            acc[5] = vmlal_lane_s16::<1>(acc[5], s, w_hi);
            acc[6] = vmlal_lane_s16::<2>(acc[6], s, w_hi);
            acc[7] = vmlal_lane_s16::<3>(acc[7], s, w_hi);
        }
        acc
    }
}

#[inline(always)]
unsafe fn store_vert_dc_col4<const N: usize>(
    scaled: *const [i16; N],
    x: usize,
    active_columns: u32,
    middle_t: *mut [i16; N],
) {
    unsafe {
        let val = vqrshrn_n_s32::<7>(vshlq_n_s32::<6>(vmovl_s16(vld1_s16(
            (*scaled).as_ptr().add(x),
        ))));
        let splat = [
            vdupq_lane_s16::<0>(val),
            vdupq_lane_s16::<1>(val),
            vdupq_lane_s16::<2>(val),
            vdupq_lane_s16::<3>(val),
        ];
        for (c, &v) in splat.iter().enumerate() {
            if (active_columns >> (x + c)) & 1 == 0 {
                continue;
            }
            let dst = (*middle_t.add(x + c)).as_mut_ptr();
            for y in (0..N).step_by(8) {
                vst1q_s16(dst.add(y), v);
            }
        }
    }
}

#[inline(always)]
unsafe fn vertical_pass_8(
    scaled: *const [i16; 8],
    rows_by_col4: [u32; 8],
    active_columns: u32,
    middle_t: *mut [i16; 8],
) {
    unsafe {
        for g in 0..2 {
            let mask = rows_by_col4[g];
            if mask == 0 {
                continue;
            }
            let x = 4 * g;
            let m0 = mask & 0x55;
            let m1 = mask & 0xAA;
            if m1 == 0 && m0 == 1 {
                store_vert_dc_col4(scaled, x, active_columns, middle_t);
                continue;
            }
            let e4 = vert_e4_col4(scaled, x, m0);
            if m1 == 0 {
                let top = [
                    vqrshrn_n_s32::<7>(e4[0]),
                    vqrshrn_n_s32::<7>(e4[1]),
                    vqrshrn_n_s32::<7>(e4[2]),
                    vqrshrn_n_s32::<7>(e4[3]),
                ];
                let cols = transpose4(top);
                for (c, &col) in cols.iter().enumerate() {
                    vst1q_s16((*middle_t.add(x + c)).as_mut_ptr(), vcombine_s16(col, vrev64_s16(col)));
                }
            } else {
                let o = sparse_vert_odd4_col4(scaled, x, 0, m1);
                let top = [
                    vqrshrn_n_s32::<7>(vaddq_s32(e4[0], o[0])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e4[1], o[1])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e4[2], o[2])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e4[3], o[3])),
                ];
                let bot = [
                    vqrshrn_n_s32::<7>(vsubq_s32(e4[3], o[3])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e4[2], o[2])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e4[1], o[1])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e4[0], o[0])),
                ];
                let top_cols = transpose4(top);
                let bot_cols = transpose4(bot);
                for c in 0..4 {
                    vst1q_s16(
                        (*middle_t.add(x + c)).as_mut_ptr(),
                        vcombine_s16(top_cols[c], bot_cols[c]),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn vertical_pass_16(
    scaled: *const [i16; 16],
    rows_by_col4: [u32; 8],
    active_columns: u32,
    middle_t: *mut [i16; 16],
) {
    unsafe {
        for g in 0..4 {
            let mask = rows_by_col4[g];
            if mask == 0 {
                continue;
            }
            let x = 4 * g;
            let m0 = mask & 0x1111;
            let m2 = mask & 0x4444;
            let m1 = mask & 0xAAAA;
            if m1 == 0 && m2 == 0 && m0 == 1 {
                store_vert_dc_col4(scaled, x, active_columns, middle_t);
                continue;
            }
            let e4 = vert_e4_col4(scaled, x, m0);
            let e8: [int32x4_t; 8] = if m2 == 0 {
                [e4[0], e4[1], e4[2], e4[3], e4[3], e4[2], e4[1], e4[0]]
            } else {
                let o4 = sparse_vert_odd4_col4(scaled, x, 0, m2);
                [
                    vaddq_s32(e4[0], o4[0]), vaddq_s32(e4[1], o4[1]),
                    vaddq_s32(e4[2], o4[2]), vaddq_s32(e4[3], o4[3]),
                    vsubq_s32(e4[3], o4[3]), vsubq_s32(e4[2], o4[2]),
                    vsubq_s32(e4[1], o4[1]), vsubq_s32(e4[0], o4[0]),
                ]
            };
            if m1 == 0 {
                let top_a = transpose4([
                    vqrshrn_n_s32::<7>(e8[0]), vqrshrn_n_s32::<7>(e8[1]),
                    vqrshrn_n_s32::<7>(e8[2]), vqrshrn_n_s32::<7>(e8[3]),
                ]);
                let top_b = transpose4([
                    vqrshrn_n_s32::<7>(e8[4]), vqrshrn_n_s32::<7>(e8[5]),
                    vqrshrn_n_s32::<7>(e8[6]), vqrshrn_n_s32::<7>(e8[7]),
                ]);
                for c in 0..4 {
                    let dst = (*middle_t.add(x + c)).as_mut_ptr();
                    vst1q_s16(dst, vcombine_s16(top_a[c], top_b[c]));
                    vst1q_s16(dst.add(8), vcombine_s16(vrev64_s16(top_b[c]), vrev64_s16(top_a[c])));
                }
            } else {
                let o = sparse_vert_odd8_col4(scaled, x, 0, m1);
                let top_a = transpose4([
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[0], o[0])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[1], o[1])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[2], o[2])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[3], o[3])),
                ]);
                let top_b = transpose4([
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[4], o[4])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[5], o[5])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[6], o[6])),
                    vqrshrn_n_s32::<7>(vaddq_s32(e8[7], o[7])),
                ]);
                let bot_b = transpose4([
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[7], o[7])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[6], o[6])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[5], o[5])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[4], o[4])),
                ]);
                let bot_a = transpose4([
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[3], o[3])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[2], o[2])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[1], o[1])),
                    vqrshrn_n_s32::<7>(vsubq_s32(e8[0], o[0])),
                ]);
                for c in 0..4 {
                    let dst = (*middle_t.add(x + c)).as_mut_ptr();
                    vst1q_s16(dst, vcombine_s16(top_a[c], top_b[c]));
                    vst1q_s16(dst.add(8), vcombine_s16(bot_b[c], bot_a[c]));
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn vertical_pass_32(
    scaled: *const [i16; 32],
    rows_by_col4: [u32; 8],
    active_columns: u32,
    middle_t: *mut [i16; 32],
) {
    unsafe {
        for g in 0..8 {
            let mask = rows_by_col4[g];
            if mask == 0 {
                continue;
            }
            let x = 4 * g;
            let m0 = mask & 0x0101_0101;
            let m4 = mask & 0x1010_1010;
            let m2 = mask & 0x4444_4444;
            let m1 = mask & 0xAAAA_AAAA;
            if m1 == 0 && m2 == 0 && m4 == 0 && m0 == 1 {
                store_vert_dc_col4(scaled, x, active_columns, middle_t);
                continue;
            }
            let e4 = vert_e4_col4(scaled, x, m0);
            let e8: [int32x4_t; 8] = if m4 == 0 {
                [e4[0], e4[1], e4[2], e4[3], e4[3], e4[2], e4[1], e4[0]]
            } else {
                let o4 = sparse_vert_odd4_col4(scaled, x, 0, m4);
                [
                    vaddq_s32(e4[0], o4[0]), vaddq_s32(e4[1], o4[1]),
                    vaddq_s32(e4[2], o4[2]), vaddq_s32(e4[3], o4[3]),
                    vsubq_s32(e4[3], o4[3]), vsubq_s32(e4[2], o4[2]),
                    vsubq_s32(e4[1], o4[1]), vsubq_s32(e4[0], o4[0]),
                ]
            };
            let e16: [int32x4_t; 16] = if m2 == 0 {
                [
                    e8[0], e8[1], e8[2], e8[3], e8[4], e8[5], e8[6], e8[7],
                    e8[7], e8[6], e8[5], e8[4], e8[3], e8[2], e8[1], e8[0],
                ]
            } else {
                let o8 = sparse_vert_odd8_col4(scaled, x, 0, m2);
                [
                    vaddq_s32(e8[0], o8[0]), vaddq_s32(e8[1], o8[1]),
                    vaddq_s32(e8[2], o8[2]), vaddq_s32(e8[3], o8[3]),
                    vaddq_s32(e8[4], o8[4]), vaddq_s32(e8[5], o8[5]),
                    vaddq_s32(e8[6], o8[6]), vaddq_s32(e8[7], o8[7]),
                    vsubq_s32(e8[7], o8[7]), vsubq_s32(e8[6], o8[6]),
                    vsubq_s32(e8[5], o8[5]), vsubq_s32(e8[4], o8[4]),
                    vsubq_s32(e8[3], o8[3]), vsubq_s32(e8[2], o8[2]),
                    vsubq_s32(e8[1], o8[1]), vsubq_s32(e8[0], o8[0]),
                ]
            };
            if m1 == 0 {
                for y_blk in [0usize, 8] {
                    let top_a = transpose4([
                        vqrshrn_n_s32::<7>(e16[y_blk]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 1]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 2]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 3]),
                    ]);
                    let top_b = transpose4([
                        vqrshrn_n_s32::<7>(e16[y_blk + 4]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 5]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 6]),
                        vqrshrn_n_s32::<7>(e16[y_blk + 7]),
                    ]);
                    for c in 0..4 {
                        let dst = (*middle_t.add(x + c)).as_mut_ptr();
                        vst1q_s16(dst.add(y_blk), vcombine_s16(top_a[c], top_b[c]));
                        vst1q_s16(
                            dst.add(24 - y_blk),
                            vcombine_s16(vrev64_s16(top_b[c]), vrev64_s16(top_a[c])),
                        );
                    }
                }
            } else {
                for y_blk in [0usize, 8] {
                    let o = sparse_vert_odd8_col4(scaled, x, y_blk, m1);
                    let top_a = transpose4([
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk], o[0])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 1], o[1])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 2], o[2])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 3], o[3])),
                    ]);
                    let top_b = transpose4([
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 4], o[4])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 5], o[5])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 6], o[6])),
                        vqrshrn_n_s32::<7>(vaddq_s32(e16[y_blk + 7], o[7])),
                    ]);
                    let bot_b = transpose4([
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 7], o[7])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 6], o[6])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 5], o[5])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 4], o[4])),
                    ]);
                    let bot_a = transpose4([
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 3], o[3])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 2], o[2])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk + 1], o[1])),
                        vqrshrn_n_s32::<7>(vsubq_s32(e16[y_blk], o[0])),
                    ]);
                    for c in 0..4 {
                        let dst = (*middle_t.add(x + c)).as_mut_ptr();
                        vst1q_s16(dst.add(y_blk), vcombine_s16(top_a[c], top_b[c]));
                        vst1q_s16(dst.add(24 - y_blk), vcombine_s16(bot_b[c], bot_a[c]));
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn horiz_e4<const N: usize>(
    m0: u32, load: impl Fn(usize) -> int16x4_t,
) -> [int32x4_t; 4] {
    unsafe {
        if m0 == 0 {
            return [vdupq_n_s32(0); 4];
        }
        if m0 == 1 {
            let dc = vshlq_n_s32::<6>(vmovl_s16(load(0)));
            return [
                vdupq_laneq_s32::<0>(dc),
                vdupq_laneq_s32::<1>(dc),
                vdupq_laneq_s32::<2>(dc),
                vdupq_laneq_s32::<3>(dc),
            ];
        }
        let step = N / 4;
        let zero = vdup_n_s16(0);
        let c0 = if m0 & 1 != 0 { load(0) } else { zero };
        let c1 = if m0 & (1u32 << step) != 0 { load(step) } else { zero };
        let c2 = if m0 & (1u32 << (2 * step)) != 0 { load(2 * step) } else { zero };
        let c3 = if m0 & (1u32 << (3 * step)) != 0 { load(3 * step) } else { zero };
        transpose4_s32(idct4_lanes(c0, c1, c2, c3))
    }
}

#[inline(always)]
unsafe fn sparse_horiz_odd4<const N: usize>(
    mut mask: u32, load: impl Fn(usize) -> int16x4_t,
) -> [int32x4_t; 4] {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let v0 = load(k0);
        let w0 = vld1_s16(WEIGHTS[k0 * stride].as_ptr());
        let mut acc = [
            vmull_lane_s16::<0>(w0, v0),
            vmull_lane_s16::<1>(w0, v0),
            vmull_lane_s16::<2>(w0, v0),
            vmull_lane_s16::<3>(w0, v0),
        ];
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let v = load(k);
            let w = vld1_s16(WEIGHTS[k * stride].as_ptr());
            acc[0] = vmlal_lane_s16::<0>(acc[0], w, v);
            acc[1] = vmlal_lane_s16::<1>(acc[1], w, v);
            acc[2] = vmlal_lane_s16::<2>(acc[2], w, v);
            acc[3] = vmlal_lane_s16::<3>(acc[3], w, v);
        }
        acc
    }
}

#[inline(always)]
unsafe fn sparse_horiz_odd8<const N: usize>(
    mut mask: u32, x_base: usize, load: impl Fn(usize) -> int16x4_t,
) -> ([int32x4_t; 4], [int32x4_t; 4]) {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let v0 = load(k0);
        let w0 = vld1q_s16(WEIGHTS[k0 * stride].as_ptr().add(x_base));
        let w0_lo = vget_low_s16(w0);
        let mut lo = [
            vmull_lane_s16::<0>(w0_lo, v0),
            vmull_lane_s16::<1>(w0_lo, v0),
            vmull_lane_s16::<2>(w0_lo, v0),
            vmull_lane_s16::<3>(w0_lo, v0),
        ];
        let mut hi = [
            vmull_high_lane_s16::<0>(w0, v0),
            vmull_high_lane_s16::<1>(w0, v0),
            vmull_high_lane_s16::<2>(w0, v0),
            vmull_high_lane_s16::<3>(w0, v0),
        ];
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let v = load(k);
            let w = vld1q_s16(WEIGHTS[k * stride].as_ptr().add(x_base));
            let w_lo = vget_low_s16(w);
            lo[0] = vmlal_lane_s16::<0>(lo[0], w_lo, v);
            hi[0] = vmlal_high_lane_s16::<0>(hi[0], w, v);
            lo[1] = vmlal_lane_s16::<1>(lo[1], w_lo, v);
            hi[1] = vmlal_high_lane_s16::<1>(hi[1], w, v);
            lo[2] = vmlal_lane_s16::<2>(lo[2], w_lo, v);
            hi[2] = vmlal_high_lane_s16::<2>(hi[2], w, v);
            lo[3] = vmlal_lane_s16::<3>(lo[3], w_lo, v);
            hi[3] = vmlal_high_lane_s16::<3>(hi[3], w, v);
        }
        (lo, hi)
    }
}

#[inline(always)]
unsafe fn emit_col0_only<const N: usize>(
    load_row4: impl Fn(usize, usize) -> int16x4_t,
    round: impl Fn(int32x4_t) -> int32x4_t,
    sink: &mut impl ResidualSink,
) {
    unsafe {
        for y in (0..N).step_by(4) {
            let r = round(vshlq_n_s32::<6>(vmovl_s16(load_row4(0, y))));
            sink.store_const_span(y * N, N, vdupq_laneq_s32::<0>(r));
            sink.store_const_span((y + 1) * N, N, vdupq_laneq_s32::<1>(r));
            sink.store_const_span((y + 2) * N, N, vdupq_laneq_s32::<2>(r));
            sink.store_const_span((y + 3) * N, N, vdupq_laneq_s32::<3>(r));
        }
    }
}

#[inline(always)]
unsafe fn horiz_pass_8(
    columns: u32,
    load_row4: impl Fn(usize, usize) -> int16x4_t,
    round: impl Fn(int32x4_t) -> int32x4_t,
    sink: &mut impl ResidualSink,
) {
    if columns == 1 {
        unsafe { emit_col0_only::<8>(load_row4, round, sink) };
        return;
    }
    let m0 = columns & 0x55;
    let m1 = columns & 0xAA;
    unsafe {
        for y in (0..8).step_by(4) {
            let e4 = horiz_e4::<8>(m0, |k| load_row4(k, y));
            if m1 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 8;
                    let r0 = round(e4[dy]);
                    sink.store2(base, r0, base + 4, reverse4(r0));
                }
            } else {
                let o4 = sparse_horiz_odd4::<8>(m1, |k| load_row4(k, y));
                for dy in 0..4 {
                    let base = (y + dy) * 8;
                    sink.store2(
                        base, round(vaddq_s32(e4[dy], o4[dy])),
                        base + 4, reverse4(round(vsubq_s32(e4[dy], o4[dy]))),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn horiz_pass_16(
    columns: u32,
    load_row4: impl Fn(usize, usize) -> int16x4_t,
    round: impl Fn(int32x4_t) -> int32x4_t,
    sink: &mut impl ResidualSink,
) {
    if columns == 1 {
        unsafe { emit_col0_only::<16>(load_row4, round, sink) };
        return;
    }
    let m0 = columns & 0x1111;
    let m2 = columns & 0x4444;
    let m1 = columns & 0xAAAA;
    unsafe {
        for y in (0..16).step_by(4) {
            let e4 = horiz_e4::<16>(m0, |k| load_row4(k, y));
            if m1 == 0 && m2 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 16;
                    let r0 = round(e4[dy]);
                    let r0_rev = reverse4(r0);
                    sink.store4(base, r0, base + 4, r0_rev, base + 8, r0, base + 12, r0_rev);
                }
                continue;
            }
            let (e8_lo, e8_hi): ([int32x4_t; 4], [int32x4_t; 4]) = if m2 == 0 {
                if m0 <= 1 {
                    (e4, e4)
                } else {
                    (e4, [reverse4(e4[0]), reverse4(e4[1]), reverse4(e4[2]), reverse4(e4[3])])
                }
            } else {
                let o4 = sparse_horiz_odd4::<16>(m2, |k| load_row4(k, y));
                (
                    [
                        vaddq_s32(e4[0], o4[0]), vaddq_s32(e4[1], o4[1]),
                        vaddq_s32(e4[2], o4[2]), vaddq_s32(e4[3], o4[3]),
                    ],
                    [
                        reverse4(vsubq_s32(e4[0], o4[0])), reverse4(vsubq_s32(e4[1], o4[1])),
                        reverse4(vsubq_s32(e4[2], o4[2])), reverse4(vsubq_s32(e4[3], o4[3])),
                    ],
                )
            };
            if m1 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 16;
                    let r0 = round(e8_lo[dy]);
                    let r1 = round(e8_hi[dy]);
                    sink.store4(
                        base, r0,
                        base + 4, r1,
                        base + 8, reverse4(r1),
                        base + 12, reverse4(r0),
                    );
                }
            } else {
                let (o8_lo, o8_hi) = sparse_horiz_odd8::<16>(m1, 0, |k| load_row4(k, y));
                for dy in 0..4 {
                    let base = (y + dy) * 16;
                    sink.store4(
                        base, round(vaddq_s32(e8_lo[dy], o8_lo[dy])),
                        base + 4, round(vaddq_s32(e8_hi[dy], o8_hi[dy])),
                        base + 8, reverse4(round(vsubq_s32(e8_hi[dy], o8_hi[dy]))),
                        base + 12, reverse4(round(vsubq_s32(e8_lo[dy], o8_lo[dy]))),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn horiz_pass_32(
    columns: u32,
    load_row4: impl Fn(usize, usize) -> int16x4_t,
    round: impl Fn(int32x4_t) -> int32x4_t,
    sink: &mut impl ResidualSink,
) {
    if columns == 1 {
        unsafe { emit_col0_only::<32>(load_row4, round, sink) };
        return;
    }
    let m0 = columns & 0x0101_0101;
    let m4 = columns & 0x1010_1010;
    let m2 = columns & 0x4444_4444;
    let m1 = columns & 0xAAAA_AAAA;
    unsafe {
        for y in (0..32).step_by(4) {
            let e4 = horiz_e4::<32>(m0, |k| load_row4(k, y));
            if m1 == 0 && m2 == 0 && m4 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 32;
                    let r0 = round(e4[dy]);
                    let r0_rev = reverse4(r0);
                    sink.store4(base, r0, base + 4, r0_rev, base + 8, r0, base + 12, r0_rev);
                    sink.store4(base + 16, r0, base + 20, r0_rev, base + 24, r0, base + 28, r0_rev);
                }
                continue;
            }
            let (e8_lo, e8_hi): ([int32x4_t; 4], [int32x4_t; 4]) = if m4 == 0 {
                if m0 <= 1 {
                    (e4, e4)
                } else {
                    (e4, [reverse4(e4[0]), reverse4(e4[1]), reverse4(e4[2]), reverse4(e4[3])])
                }
            } else {
                let o4 = sparse_horiz_odd4::<32>(m4, |k| load_row4(k, y));
                (
                    [
                        vaddq_s32(e4[0], o4[0]), vaddq_s32(e4[1], o4[1]),
                        vaddq_s32(e4[2], o4[2]), vaddq_s32(e4[3], o4[3]),
                    ],
                    [
                        reverse4(vsubq_s32(e4[0], o4[0])), reverse4(vsubq_s32(e4[1], o4[1])),
                        reverse4(vsubq_s32(e4[2], o4[2])), reverse4(vsubq_s32(e4[3], o4[3])),
                    ],
                )
            };
            if m1 == 0 && m2 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 32;
                    let r0 = round(e8_lo[dy]);
                    let r1 = round(e8_hi[dy]);
                    let r1_rev = reverse4(r1);
                    let r0_rev = reverse4(r0);
                    sink.store4(base, r0, base + 4, r1, base + 8, r1_rev, base + 12, r0_rev);
                    sink.store4(base + 16, r0, base + 20, r1, base + 24, r1_rev, base + 28, r0_rev);
                }
                continue;
            }
            let (e16_0, e16_1, e16_2, e16_3): ([int32x4_t; 4], [int32x4_t; 4], [int32x4_t; 4], [int32x4_t; 4]) = if m2 == 0 {
                if m0 <= 1 && m4 == 0 {
                    (e4, e4, e4, e4)
                } else {
                    (
                        e8_lo,
                        e8_hi,
                        [reverse4(e8_hi[0]), reverse4(e8_hi[1]), reverse4(e8_hi[2]), reverse4(e8_hi[3])],
                        [reverse4(e8_lo[0]), reverse4(e8_lo[1]), reverse4(e8_lo[2]), reverse4(e8_lo[3])],
                    )
                }
            } else {
                let (o8_lo, o8_hi) = sparse_horiz_odd8::<32>(m2, 0, |k| load_row4(k, y));
                (
                    [
                        vaddq_s32(e8_lo[0], o8_lo[0]), vaddq_s32(e8_lo[1], o8_lo[1]),
                        vaddq_s32(e8_lo[2], o8_lo[2]), vaddq_s32(e8_lo[3], o8_lo[3]),
                    ],
                    [
                        vaddq_s32(e8_hi[0], o8_hi[0]), vaddq_s32(e8_hi[1], o8_hi[1]),
                        vaddq_s32(e8_hi[2], o8_hi[2]), vaddq_s32(e8_hi[3], o8_hi[3]),
                    ],
                    [
                        reverse4(vsubq_s32(e8_hi[0], o8_hi[0])), reverse4(vsubq_s32(e8_hi[1], o8_hi[1])),
                        reverse4(vsubq_s32(e8_hi[2], o8_hi[2])), reverse4(vsubq_s32(e8_hi[3], o8_hi[3])),
                    ],
                    [
                        reverse4(vsubq_s32(e8_lo[0], o8_lo[0])), reverse4(vsubq_s32(e8_lo[1], o8_lo[1])),
                        reverse4(vsubq_s32(e8_lo[2], o8_lo[2])), reverse4(vsubq_s32(e8_lo[3], o8_lo[3])),
                    ],
                )
            };
            if m1 == 0 {
                for dy in 0..4 {
                    let base = (y + dy) * 32;
                    let r0 = round(e16_0[dy]);
                    let r1 = round(e16_1[dy]);
                    let r2 = round(e16_2[dy]);
                    let r3 = round(e16_3[dy]);
                    sink.store4(base, r0, base + 4, r1, base + 8, r2, base + 12, r3);
                    sink.store4(
                        base + 16, reverse4(r3),
                        base + 20, reverse4(r2),
                        base + 24, reverse4(r1),
                        base + 28, reverse4(r0),
                    );
                }
            } else {
                let (o0_lo, o0_hi) = sparse_horiz_odd8::<32>(m1, 0, |k| load_row4(k, y));
                for dy in 0..4 {
                    let base = (y + dy) * 32;
                    sink.store4(
                        base, round(vaddq_s32(e16_0[dy], o0_lo[dy])),
                        base + 4, round(vaddq_s32(e16_1[dy], o0_hi[dy])),
                        base + 24, reverse4(round(vsubq_s32(e16_1[dy], o0_hi[dy]))),
                        base + 28, reverse4(round(vsubq_s32(e16_0[dy], o0_lo[dy]))),
                    );
                }
                let (o8_lo, o8_hi) = sparse_horiz_odd8::<32>(m1, 8, |k| load_row4(k, y));
                for dy in 0..4 {
                    let base = (y + dy) * 32;
                    sink.store4(
                        base + 8, round(vaddq_s32(e16_2[dy], o8_lo[dy])),
                        base + 12, round(vaddq_s32(e16_3[dy], o8_hi[dy])),
                        base + 16, reverse4(round(vsubq_s32(e16_3[dy], o8_hi[dy]))),
                        base + 20, reverse4(round(vsubq_s32(e16_2[dy], o8_lo[dy]))),
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn horiz_1row_e4<const N: usize>(mid: &[i16], m0: u32) -> int32x4_t {
    unsafe {
        if m0 == 0 {
            return vdupq_n_s32(0);
        }
        if m0 == 1 {
            return vdupq_n_s32(i32::from(mid[0]) << 6);
        }
        let step = N / 4;
        let c0 = if m0 & 1 != 0 { i32::from(mid[0]) } else { 0 };
        let c1 = if m0 & (1u32 << step) != 0 { i32::from(mid[step]) } else { 0 };
        let c2 = if m0 & (1u32 << (2 * step)) != 0 { i32::from(mid[2 * step]) } else { 0 };
        let c3 = if m0 & (1u32 << (3 * step)) != 0 { i32::from(mid[3 * step]) } else { 0 };
        let a = (c0 + c2) << 6;
        let b = (c0 - c2) << 6;
        let c = c1 * 83 + c3 * 36;
        let d = c1 * 36 - c3 * 83;
        vld1q_s32([a + c, b + d, b - d, a - c].as_ptr())
    }
}

#[inline(always)]
unsafe fn horiz_1row_odd4<const N: usize>(mid: &[i16], mut mask: u32) -> int32x4_t {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut acc = vmull_n_s16(vld1_s16(WEIGHTS[k0 * stride].as_ptr()), mid[k0]);
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            acc = vmlal_n_s16(acc, vld1_s16(WEIGHTS[k * stride].as_ptr()), mid[k]);
        }
        acc
    }
}

#[inline(always)]
unsafe fn horiz_1row_odd8<const N: usize>(
    mid: &[i16], mut mask: u32, x_base: usize,
) -> (int32x4_t, int32x4_t) {
    let stride = 32 / N;
    unsafe {
        let k0 = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let w0 = vld1q_s16(WEIGHTS[k0 * stride].as_ptr().add(x_base));
        let mut lo = vmull_n_s16(vget_low_s16(w0), mid[k0]);
        let mut hi = vmull_high_n_s16(w0, mid[k0]);
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let w = vld1q_s16(WEIGHTS[k * stride].as_ptr().add(x_base));
            lo = vmlal_n_s16(lo, vget_low_s16(w), mid[k]);
            hi = vmlal_high_n_s16(hi, w, mid[k]);
        }
        (lo, hi)
    }
}

#[inline(always)]
unsafe fn emit_row0_only_with_round<const N: usize>(
    mid: &[i16; N],
    columns: u32,
    round: impl Fn(int32x4_t) -> int32x4_t,
    sink: &mut impl ResidualSink,
) {
    unsafe {
        if N == 8 {
            let m0 = columns & 0x55;
            let m1 = columns & 0xAA;
            let e4 = horiz_1row_e4::<8>(mid, m0);
            let (r0, r1) = if m1 == 0 {
                let r0 = round(e4);
                (r0, reverse4(r0))
            } else {
                let o4 = horiz_1row_odd4::<8>(mid, m1);
                (round(vaddq_s32(e4, o4)), reverse4(round(vsubq_s32(e4, o4))))
            };
            for y in 0..8 {
                let base = y * 8;
                sink.store2(base, r0, base + 4, r1);
            }
        } else if N == 16 {
            let m0 = columns & 0x1111;
            let m2 = columns & 0x4444;
            let m1 = columns & 0xAAAA;
            let e4 = horiz_1row_e4::<16>(mid, m0);
            let (e8_lo, e8_hi) = if m2 == 0 {
                (e4, if m0 <= 1 { e4 } else { reverse4(e4) })
            } else {
                let o4 = horiz_1row_odd4::<16>(mid, m2);
                (vaddq_s32(e4, o4), reverse4(vsubq_s32(e4, o4)))
            };
            let (r0, r1, r2, r3) = if m1 == 0 {
                let r0 = round(e8_lo);
                let r1 = round(e8_hi);
                (r0, r1, reverse4(r1), reverse4(r0))
            } else {
                let (o_lo, o_hi) = horiz_1row_odd8::<16>(mid, m1, 0);
                (
                    round(vaddq_s32(e8_lo, o_lo)),
                    round(vaddq_s32(e8_hi, o_hi)),
                    reverse4(round(vsubq_s32(e8_hi, o_hi))),
                    reverse4(round(vsubq_s32(e8_lo, o_lo))),
                )
            };
            for y in 0..16 {
                let base = y * 16;
                sink.store4(base, r0, base + 4, r1, base + 8, r2, base + 12, r3);
            }
        } else {
            let m0 = columns & 0x0101_0101;
            let m4 = columns & 0x1010_1010;
            let m2 = columns & 0x4444_4444;
            let m1 = columns & 0xAAAA_AAAA;
            let e4 = horiz_1row_e4::<32>(mid, m0);
            let (e8_lo, e8_hi) = if m4 == 0 {
                (e4, if m0 <= 1 { e4 } else { reverse4(e4) })
            } else {
                let o4 = horiz_1row_odd4::<32>(mid, m4);
                (vaddq_s32(e4, o4), reverse4(vsubq_s32(e4, o4)))
            };
            let (e16_0, e16_1, e16_2, e16_3) = if m2 == 0 {
                if m0 <= 1 && m4 == 0 {
                    (e4, e4, e4, e4)
                } else {
                    (e8_lo, e8_hi, reverse4(e8_hi), reverse4(e8_lo))
                }
            } else {
                let (o8_lo, o8_hi) = horiz_1row_odd8::<32>(mid, m2, 0);
                (
                    vaddq_s32(e8_lo, o8_lo),
                    vaddq_s32(e8_hi, o8_hi),
                    reverse4(vsubq_s32(e8_hi, o8_hi)),
                    reverse4(vsubq_s32(e8_lo, o8_lo)),
                )
            };
            let (r0, r1, r2, r3, r4, r5, r6, r7) = if m1 == 0 {
                let r0 = round(e16_0);
                let r1 = round(e16_1);
                let r2 = round(e16_2);
                let r3 = round(e16_3);
                (r0, r1, r2, r3, reverse4(r3), reverse4(r2), reverse4(r1), reverse4(r0))
            } else {
                let (o0_lo, o0_hi) = horiz_1row_odd8::<32>(mid, m1, 0);
                let (o8_lo, o8_hi) = horiz_1row_odd8::<32>(mid, m1, 8);
                (
                    round(vaddq_s32(e16_0, o0_lo)),
                    round(vaddq_s32(e16_1, o0_hi)),
                    round(vaddq_s32(e16_2, o8_lo)),
                    round(vaddq_s32(e16_3, o8_hi)),
                    reverse4(round(vsubq_s32(e16_3, o8_hi))),
                    reverse4(round(vsubq_s32(e16_2, o8_lo))),
                    reverse4(round(vsubq_s32(e16_1, o0_hi))),
                    reverse4(round(vsubq_s32(e16_0, o0_lo))),
                )
            };
            for y in 0..32 {
                let base = y * 32;
                sink.store4(base, r0, base + 4, r1, base + 8, r2, base + 12, r3);
                sink.store4(base + 16, r4, base + 20, r5, base + 24, r6, base + 28, r7);
            }
        }
    }
}

#[inline(always)]
unsafe fn emit_row0_only<const N: usize>(
    mid: &[i16; N],
    columns: u32,
    depth: u8,
    sink: &mut impl ResidualSink,
) {
    unsafe {
        match depth {
            8 => emit_row0_only_with_round::<N>(mid, columns, |v| vrshrq_n_s32::<12>(v), sink),
            10 => emit_row0_only_with_round::<N>(mid, columns, |v| vrshrq_n_s32::<10>(v), sink),
            d => {
                let shift = 20 - i32::from(d);
                let bias = vdupq_n_s32(1 << (shift - 1));
                let shifts = vdupq_n_s32(-shift);
                emit_row0_only_with_round::<N>(
                    mid,
                    columns,
                    |v| vshlq_s32(vaddq_s32(v, bias), shifts),
                    sink,
                );
            }
        }
    }
}

#[inline(always)]
unsafe fn inverse_stream<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
    sink: &mut impl ResidualSink,
) {
    debug_assert!(matches!(N, 8 | 16 | 32));
    let mut scaled_buf = std::mem::MaybeUninit::<[[i16; N]; N]>::uninit();
    let scaled_ptr = scaled_buf.as_mut_ptr().cast::<[i16; N]>();
    unsafe {
        let (rows_by_col4, active_columns) =
            dequantize_rows(levels, scale, depth, scaling, scaled_ptr);
        if active_columns == 0 {
            sink.store_const_span(0, N * N, vdupq_n_s32(0));
            return;
        }
        let all_rows = rows_by_col4[0]
            | rows_by_col4[1]
            | rows_by_col4[2]
            | rows_by_col4[3]
            | rows_by_col4[4]
            | rows_by_col4[5]
            | rows_by_col4[6]
            | rows_by_col4[7];
        if all_rows == 1 {
            if active_columns == 1 {
                let q00 = i32::from((*scaled_ptr)[0]);
                let mid = ((q00 * 64 + 64) >> 7).clamp(-32768, 32767);
                let out_shift = 20 - depth;
                let c = (mid * 64 + (1 << (out_shift - 1))) >> out_shift;
                sink.store_const_span(0, N * N, vdupq_n_s32(c));
                return;
            }
            let mut mid_row = [0i16; N];
            let mut m = active_columns;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let q = i32::from((*scaled_ptr)[k]);
                mid_row[k] = ((q * 64 + 64) >> 7).clamp(-32768, 32767) as i16;
            }
            emit_row0_only::<N>(&mid_row, active_columns, depth, sink);
            return;
        }
        // middle_t[k][y] stores vertically transformed column k contiguously in y.
        // Every active column in active_columns is written across all N rows
        // before the horizontal pass reads only columns set in active_columns.
        let mut middle_t_buf = std::mem::MaybeUninit::<[[i16; N]; N]>::uninit();
        let middle_t_ptr = middle_t_buf.as_mut_ptr().cast::<[i16; N]>();
        match N {
            8 => vertical_pass_8(
                scaled_ptr.cast::<[i16; 8]>() as *const _,
                rows_by_col4,
                active_columns,
                middle_t_ptr.cast::<[i16; 8]>(),
            ),
            16 => vertical_pass_16(
                scaled_ptr.cast::<[i16; 16]>() as *const _,
                rows_by_col4,
                active_columns,
                middle_t_ptr.cast::<[i16; 16]>(),
            ),
            32 => vertical_pass_32(
                scaled_ptr.cast::<[i16; 32]>() as *const _,
                rows_by_col4,
                active_columns,
                middle_t_ptr.cast::<[i16; 32]>(),
            ),
            _ => unreachable!("SIMD inverse DCT size"),
        }
        let middle_const = middle_t_buf.as_ptr().cast::<[i16; N]>();
        let load_row4 = |k: usize, y: usize| vld1_s16((*middle_const.add(k)).as_ptr().add(y));
        match (N, depth) {
            (8, 8) => horiz_pass_8(active_columns, load_row4, |v| vrshrq_n_s32::<12>(v), sink),
            (8, 10) => horiz_pass_8(active_columns, load_row4, |v| vrshrq_n_s32::<10>(v), sink),
            (16, 8) => horiz_pass_16(active_columns, load_row4, |v| vrshrq_n_s32::<12>(v), sink),
            (16, 10) => horiz_pass_16(active_columns, load_row4, |v| vrshrq_n_s32::<10>(v), sink),
            (32, 8) => horiz_pass_32(active_columns, load_row4, |v| vrshrq_n_s32::<12>(v), sink),
            (32, 10) => horiz_pass_32(active_columns, load_row4, |v| vrshrq_n_s32::<10>(v), sink),
            (_, d) => {
                let shift = 20 - i32::from(d);
                let bias = vdupq_n_s32(1 << (shift - 1));
                let shifts = vdupq_n_s32(-shift);
                let round = |v| vshlq_s32(vaddq_s32(v, bias), shifts);
                match N {
                    8 => horiz_pass_8(active_columns, load_row4, round, sink),
                    16 => horiz_pass_16(active_columns, load_row4, round, sink),
                    32 => horiz_pass_32(active_columns, load_row4, round, sink),
                    _ => unreachable!("SIMD inverse DCT size"),
                }
            }
        }
    }
}

pub(super) unsafe fn inverse_into_ptr<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
    output: *mut [i32; N],
) {
    let mut sink = PtrSink(output.cast::<i32>());
    unsafe {
        inverse_stream(levels, scale, depth, scaling, &mut sink);
    }
}

#[cfg(any(r336_reconstruct8, test))]
#[inline]
pub(super) unsafe fn inverse_stream_8_sink<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    scaling: ScalingList,
    sink: &mut impl ResidualSink,
) {
    assert!(matches!(N, 8 | 16 | 32));
    // SAFETY: N is 8, 16, or 32; inverse_stream emits every aligned
    // four-sample group in 0..N*N exactly once.
    unsafe { inverse_stream(levels, scale, 8, scaling, sink) };
}

#[cfg(any(r336_reconstruct8, test))]
#[inline]
pub(super) fn inverse_stream_8<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    scaling: ScalingList,
    store: impl FnMut(usize, int32x4_t),
) {
    let mut sink = ClosureSink(store);
    // SAFETY: N is checked inside inverse_stream_8_sink; ClosureSink delegates
    // each emitted aligned four-sample group directly to `store`.
    unsafe { inverse_stream_8_sink(levels, scale, scaling, &mut sink) };
}

// The four lanes of a row carry independent transforms. Narrow only after
// the prescribed rounding, before transposing for the second pass.
#[inline(always)]
fn transpose4([a, b, c, d]: [int16x4_t; 4]) -> [int16x4_t; 4] {
    unsafe {
        let ab = vtrn_s16(a, b);
        let cd = vtrn_s16(c, d);
        let even = vtrn_s32(vreinterpret_s32_s16(ab.0), vreinterpret_s32_s16(cd.0));
        let odd = vtrn_s32(vreinterpret_s32_s16(ab.1), vreinterpret_s32_s16(cd.1));
        [even.0, odd.0, even.1, odd.1].map(|v| vreinterpret_s16_s32(v))
    }
}

#[inline(always)]
fn pass4<const SHIFT: i32>(r: [int16x4_t; 4], kind: Kind) -> [int16x4_t; 4] {
    unsafe {
        let sums: [int32x4_t; 4] = if kind == Kind::Dct {
            let a = vshlq_n_s32::<6>(vaddl_s16(r[0], r[2]));
            let b = vshlq_n_s32::<6>(vsubl_s16(r[0], r[2]));
            let c = vmlal_n_s16(vmull_n_s16(r[1], 83), r[3], 36);
            let d = vmlsl_n_s16(vmull_n_s16(r[1], 36), r[3], 83);
            [vaddq_s32(a, c), vaddq_s32(b, d), vsubq_s32(b, d), vsubq_s32(a, c)]
        } else {
            std::array::from_fn(|x| {
                let a = vmull_n_s16(r[0], DST[0][x] as i16);
                let b = vmlal_n_s16(a, r[1], DST[1][x] as i16);
                let c = vmlal_n_s16(b, r[2], DST[2][x] as i16);
                vmlal_n_s16(c, r[3], DST[3][x] as i16)
            })
        };
        sums.map(|v| vqrshrn_n_s32::<SHIFT>(v))
    }
}

#[inline(always)]
fn transpose8(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    unsafe {
        let pairs = |a, b| {
            let p = vtrnq_s16(a, b);
            [vreinterpretq_s32_s16(p.0), vreinterpretq_s32_s16(p.1)]
        };
        let four = |a, b, c, d| {
            let [ab0, ab1] = pairs(a, b);
            let [cd0, cd1] = pairs(c, d);
            [vtrn1q_s32(ab0, cd0), vtrn1q_s32(ab1, cd1),
             vtrn2q_s32(ab0, cd0), vtrn2q_s32(ab1, cd1)]
                .map(|v| vreinterpretq_s64_s32(v))
        };
        let a = four(r[0], r[1], r[2], r[3]);
        let b = four(r[4], r[5], r[6], r[7]);
        std::array::from_fn(|x| vreinterpretq_s16_s64(if x < 4 {
            vzip1q_s64(a[x], b[x])
        } else {
            vzip2q_s64(a[x - 4], b[x - 4])
        }))
    }
}

#[inline(always)]
fn pass8<const SHIFT: i32>(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    // Mirrored samples share the even part and negate the odd part.
    // The maximum dot product is 8 * 32768 * 90, safely inside i32.
    unsafe {
        let half = |v: [int16x4_t; 8]| {
            let a = vshlq_n_s32::<6>(vaddl_s16(v[0], v[4]));
            let b = vshlq_n_s32::<6>(vsubl_s16(v[0], v[4]));
            let c = vmlal_n_s16(vmull_n_s16(v[2], 83), v[6], 36);
            let d = vmlsl_n_s16(vmull_n_s16(v[2], 36), v[6], 83);
            let even = [vaddq_s32(a, c), vaddq_s32(b, d), vsubq_s32(b, d), vsubq_s32(a, c)];
            let mut out = [vdup_n_s16(0); 8];
            for x in 0..4 {
                let odd = vmull_n_s16(v[1], WEIGHTS[4][x]);
                let odd = vmlal_n_s16(odd, v[3], WEIGHTS[12][x]);
                let odd = vmlal_n_s16(odd, v[5], WEIGHTS[20][x]);
                let odd = vmlal_n_s16(odd, v[7], WEIGHTS[28][x]);
                out[x] = vqrshrn_n_s32::<SHIFT>(vaddq_s32(even[x], odd));
                out[7 - x] = vqrshrn_n_s32::<SHIFT>(vsubq_s32(even[x], odd));
            }
            out
        };
        let lo = half(r.map(|v| vget_low_s16(v)));
        let hi = half(r.map(|v| vget_high_s16(v)));
        std::array::from_fn(|x| vcombine_s16(lo[x], hi[x]))
    }
}

#[inline]
pub(super) unsafe fn small_inverse_sink<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    kind: Kind,
    scaling: ScalingList,
    sink: &mut impl ResidualSink,
) {
    // At depth 8 the last shift is 12. Its rounded output also fits i16.
    assert!(N == 4 || N == 8);
    unsafe {
        if N == 4 {
            let rows: [int16x4_t; 4] = std::array::from_fn(|y| {
                let v = vld1q_s32(levels[y].as_ptr());
                if scaling.mix == 0 {
                    // Match the flat list's i32 product, including its shift.
                    vqrshrn_n_s32::<5>(vmulq_n_s32(v, scale * 16))
                } else {
                    // The factor is always 16. With scale >= 2, any level
                    // outside i16 saturates after the division by two anyway.
                    vqrshrn_n_s32::<1>(vmull_n_s16(vqmovn_s32(v), scale as i16))
                }
            });
            let decoded = if kind == Kind::Skip {
                rows.map(|v| vrshr_n_s16::<5>(v))
            } else {
                let mid = transpose4(pass4::<7>(rows, kind));
                transpose4(pass4::<12>(mid, kind))
            };
            sink.store4(
                0, vmovl_s16(decoded[0]),
                4, vmovl_s16(decoded[1]),
                8, vmovl_s16(decoded[2]),
                12, vmovl_s16(decoded[3]),
            );
        } else {
            let factors = if scaling.intra { &INTRA_FACTORS } else { &INTER_FACTORS };
            let factors = &factors[usize::from(scaling.mix)];
            let rows: [int16x8_t; 8] = std::array::from_fn(|y| {
                let p = levels[y].as_ptr();
                if scaling.mix == 0 {
                    let load = |v| vqrshrn_n_s32::<6>(vmulq_n_s32(v, scale * 16));
                    return vcombine_s16(load(vld1q_s32(p)), load(vld1q_s32(p.add(4))));
                }
                let weights = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(factors[y].as_ptr())));
                let lo = vqmovn_s32(vld1q_s32(p));
                let hi = vqmovn_s32(vld1q_s32(p.add(4)));
                // For scale >= 64 the final multiplier is >= 1 (shift 6).
                // Clamping level * factor to i16 here gives exactly the same
                // result as clamping the rounded dequantized value.
                let dequant = |v, w| {
                    let weighted = vqmovn_s32(vmull_s16(v, w));
                    vqrshrn_n_s32::<6>(vmull_n_s16(weighted, scale as i16))
                };
                vcombine_s16(dequant(lo, vget_low_s16(weights)), dequant(hi, vget_high_s16(weights)))
            });
            let mid = transpose8(pass8::<7>(rows));
            let decoded = transpose8(pass8::<12>(mid));
            for y in (0..8).step_by(2) {
                let r0 = decoded[y];
                let r1 = decoded[y + 1];
                sink.store4(
                    y * 8, vmovl_s16(vget_low_s16(r0)),
                    y * 8 + 4, vmovl_high_s16(r0),
                    (y + 1) * 8, vmovl_s16(vget_low_s16(r1)),
                    (y + 1) * 8 + 4, vmovl_high_s16(r1),
                );
            }
        }
    }
}

#[inline]
pub(super) fn small_inverse<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, kind: Kind, scaling: ScalingList,
    store: impl FnMut(usize, int32x4_t),
) {
    let mut sink = ClosureSink(store);
    // SAFETY: small_inverse_sink emits each aligned four-sample group once.
    unsafe { small_inverse_sink(levels, scale, kind, scaling, &mut sink) };
}

// Reuse the vertically transformed columns in four-row tiles with recursive
// even/odd folding and direct rounding.
#[inline]
pub(super) unsafe fn sparse_inverse_sink<const N: usize>(
    levels: &[[i32; N]; N],
    scale: i32,
    scaling: ScalingList,
    sink: &mut impl ResidualSink,
) {
    assert!(N == 16 || N == 32);
    let mut columns = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let (used, rows_used) = sparse_columns(levels, scale, 8, scaling, &mut columns);
    // SAFETY: only set bits in `used` are read. Each such column has N
    // initialized entries. Every branch emits each aligned 4-sample group once.
    unsafe {
        if used == 0 {
            sink.store_const_span(0, N * N, vdupq_n_s32(0));
            return;
        }
        if rows_used == 1 {
            let cols_ptr = columns.as_ptr().cast::<[i32; N]>();
            if used == 1 {
                let mid = (((*cols_ptr)[0] + 64) >> 7).clamp(-32768, 32767);
                let c = (mid * 64 + 2048) >> 12;
                sink.store_const_span(0, N * N, vdupq_n_s32(c));
                return;
            }
            let mut mid_row = [0i16; N];
            let mut m = used;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                mid_row[k] = (((*cols_ptr.add(k))[0] + 64) >> 7).clamp(-32768, 32767) as i16;
            }
            emit_row0_only_with_round::<N>(&mid_row, used, |v| vrshrq_n_s32::<12>(v), sink);
            return;
        }
        let round = |v| vrshrq_n_s32::<12>(v);
        if N == 16 {
            let cols_ptr = columns.as_ptr().cast::<[i32; N]>();
            let load_row4 = |k: usize, y: usize| {
                vqrshrn_n_s32::<7>(vld1q_s32(cols_ptr.add(k).cast::<i32>().add(y)))
            };
            horiz_pass_16(used, load_row4, round, sink);
        } else {
            // For N == 32, odd columns are loaded twice per 4-row tile (x_base = 0 and 8).
            // Pre-round each active column in-place from [i32; 32] into its first 32 i16
            // lanes once so `load_row4` is a single 64-bit load with zero repeated narrows.
            let cols_mut = columns.as_mut_ptr().cast::<[i32; 32]>();
            let mut m = used;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let src = (*cols_mut.add(k)).as_ptr();
                let r0 = round7_pair(vld1q_s32(src), vld1q_s32(src.add(4)));
                let r1 = round7_pair(vld1q_s32(src.add(8)), vld1q_s32(src.add(12)));
                let r2 = round7_pair(vld1q_s32(src.add(16)), vld1q_s32(src.add(20)));
                let r3 = round7_pair(vld1q_s32(src.add(24)), vld1q_s32(src.add(28)));
                let dst = cols_mut.add(k).cast::<i16>();
                vst1q_s16(dst, r0);
                vst1q_s16(dst.add(8), r1);
                vst1q_s16(dst.add(16), r2);
                vst1q_s16(dst.add(24), r3);
            }
            let cols_const = cols_mut as *const [i32; 32];
            let load_row4 = |k: usize, y: usize| {
                vld1_s16(cols_const.add(k).cast::<i16>().add(y))
            };
            horiz_pass_32(used, load_row4, round, sink);
        }
    }
}

#[inline]
pub(super) fn sparse_inverse<const N: usize>(
    levels: &[[i32; N]; N], scale: i32, scaling: ScalingList,
    store: impl FnMut(usize, int32x4_t),
) {
    let mut sink = ClosureSink(store);
    // SAFETY: sparse_inverse_sink emits each aligned four-sample group once.
    unsafe { sparse_inverse_sink(levels, scale, scaling, &mut sink) };
}

#[cfg(test)]
mod tests {
    use super::super::{DCT, MAX_SCALING_MIX, ScalingList, scaled_level};
    use super::*;

    fn scalar_inverse<const N: usize>(
        levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
    ) -> [[i32; N]; N] {
        let shift = N.ilog2() + u32::from(depth) - 5;
        let stride = 32 / N;
        let scaled: [[i32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| scaled_level::<N>(levels[y][x], scale, shift, scaling, x, y))
        });
        let middle: [[i32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let sum: i32 = (0..N).map(|k| scaled[k][x] * DCT[k * stride][y]).sum();
                ((sum + 64) >> 7).clamp(-32768, 32767)
            })
        });
        let out_shift = 20 - depth;
        let out_round = 1 << (out_shift - 1);
        std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let sum: i32 = (0..N).map(|k| middle[y][k] * DCT[k * stride][x]).sum();
                (sum + out_round) >> out_shift
            })
        })
    }

    fn verify_block<const N: usize>(
        levels: &[[i32; N]; N], scale: i32, depth: u8, scaling: ScalingList,
    ) {
        let expected = scalar_inverse(levels, scale, depth, scaling);
        let mut out = [[i32::MIN; N]; N];
        inverse_into(levels, scale, depth, scaling, &mut out);
        assert_eq!(out, expected);
        if depth == 8 {
            let mut stream_out = [[i32::MIN; N]; N];
            inverse_stream_8(levels, scale, scaling, |i, v| unsafe {
                std::arch::aarch64::vst1q_s32(stream_out.as_flattened_mut().as_mut_ptr().add(i), v);
            });
            assert_eq!(stream_out, expected);
        }
        if depth == 8 && (N == 16 || N == 32) {
            let mut sparse_out = [[i32::MIN; N]; N];
            sparse_inverse(levels, scale, scaling, |i, v| unsafe {
                std::arch::aarch64::vst1q_s32(sparse_out.as_flattened_mut().as_mut_ptr().add(i), v);
            });
            assert_eq!(sparse_out, expected);
        }
    }

    fn verify_size<const N: usize>() {
        let scalings = [
            ScalingList::FLAT,
            ScalingList { mix: 65, intra: true },
            ScalingList { mix: MAX_SCALING_MIX, intra: false },
        ];
        // Zero block and DC-only fast paths across depths and scaling lists.
        for depth in [8u8, 10, 12] {
            for scaling in scalings {
                verify_block(&[[0; N]; N], 64, depth, scaling);
                let mut dc = [[0; N]; N];
                dc[0][0] = -123;
                verify_block(&dc, 57, depth, scaling);
                dc[0][0] = 327;
                verify_block(&dc, 14_592, depth, scaling);
                if scaling.mix != 0 {
                    for extreme in [i32::MIN, -65_535, -1000, 1000, 65_535, i32::MAX] {
                        dc[0][0] = extreme;
                        verify_block(&dc, 14_592, depth, scaling);
                    }
                }
            }
        }
        // Row-0-only and Col-0-only fast paths across all residue masks and depths.
        for depth in [8u8, 10, 12] {
            for scaling in scalings {
                for &pattern in &[0x01u32, 0x05, 0x11, 0x55, 0xAA, 0x0F, 0xFF, 0xFFFF_FFFF] {
                    let mut row0 = [[0; N]; N];
                    let mut col0 = [[0; N]; N];
                    for k in 0..N {
                        if (pattern >> k) & 1 != 0 {
                            let v = if k & 1 == 0 { 137 } else { -149 };
                            row0[0][k] = v;
                            col0[k][0] = v;
                        }
                    }
                    verify_block(&row0, 640, depth, scaling);
                    verify_block(&col0, 640, depth, scaling);
                }
            }
        }
        // Small scales where nonzero levels can dequantize to zero.
        for scale in [1, 2, 4, 8, 16] {
            for scaling in scalings {
                let mut block = [[0; N]; N];
                block[0][0] = 1;
                block[0][1] = -1;
                block[1][0] = 2;
                block[N - 1][N - 1] = -3;
                verify_block(&block, scale, 8, scaling);
                verify_block(&block, scale, 10, scaling);
            }
        }
        // Triangular & 4-column-group-aligned patterns (tests per-col4 masks & DC-only col4).
        for scaling in scalings {
            let mut tri = [[0; N]; N];
            for y in 0..N {
                for x in 0..N {
                    if x + y < N / 2 {
                        tri[y][x] = ((x * 17 + y * 31) as i32 % 401) - 200;
                    }
                }
            }
            // Add a DC-only column in the last 4-column group.
            tri[0][N - 1] = -77;
            verify_block(&tri, 181, 8, scaling);
            verify_block(&tri, 14_592, 10, scaling);
        }
        // Single-impulse sweep across every row/column residue class (m0/m4/m2/m1)
        // and every 4-column group.
        for k in 0..N {
            let mut impulse = [[0; N]; N];
            impulse[k][k] = if k & 1 == 0 { 197 } else { -211 };
            verify_block(&impulse, 181, 8, ScalingList::FLAT);
            impulse[k][N - 1 - k] = 313;
            verify_block(&impulse, 640, 10, scalings[1]);
        }
        // Even-only, odd-only, high-column-group-only, and dense extreme blocks.
        let mut state = 0x9e37_79b9u32;
        for depth in [8u8, 10] {
            for scaling in scalings {
                for mode in 0..5 {
                    let levels: [[i32; N]; N] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            let keep = match mode {
                                0 => (x & 1 == 0) && (y & 1 == 0),
                                1 => (x & 1 == 1) && (y & 1 == 1),
                                2 => x >= N - 8 && (y % 3 == 0),
                                3 => (state >> 8) % 19 == 0,
                                _ => true,
                            };
                            if keep {
                                ((state >> 16) as i32 % 8191) - 4095
                            } else {
                                0
                            }
                        })
                    });
                    verify_block(&levels, 14_592, depth, scaling);
                }
            }
        }
    }

    #[test]
    fn folded_inverse_matches_scalar_reference_bit_exact() {
        verify_size::<8>();
        verify_size::<16>();
        verify_size::<32>();
    }
}
