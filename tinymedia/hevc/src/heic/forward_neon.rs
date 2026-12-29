use super::DCT;
use std::arch::aarch64::*;

#[repr(align(64))]
struct Aligned<T>(T);

// Transposed odd-frequency basis weights: W[k][i] = DCT[(2*i + 1) * (32/N)][k].
// Contiguous rows let a single vld1q_s32 feed four independent vmlaq_laneq_s32
// accumulators per input difference, eliminating scalar loads and GPR->SIMD moves.
const ODD32_W: Aligned<[[i32; 16]; 16]> = {
    let mut w = [[0i32; 16]; 16];
    let mut k = 0;
    while k < 16 {
        let mut i = 0;
        while i < 16 {
            w[k][i] = DCT[2 * i + 1][k];
            i += 1;
        }
        k += 1;
    }
    Aligned(w)
};

const ODD16_W: Aligned<[[i32; 8]; 8]> = {
    let mut w = [[0i32; 8]; 8];
    let mut k = 0;
    while k < 8 {
        let mut i = 0;
        while i < 8 {
            w[k][i] = DCT[(2 * i + 1) * 2][k];
            i += 1;
        }
        k += 1;
    }
    Aligned(w)
};

const ODD8_W: Aligned<[[i32; 4]; 4]> = {
    let mut w = [[0i32; 4]; 4];
    let mut k = 0;
    while k < 4 {
        let mut i = 0;
        while i < 4 {
            w[k][i] = DCT[(2 * i + 1) * 4][k];
            i += 1;
        }
        k += 1;
    }
    Aligned(w)
};

#[inline(always)]
fn transpose(rows: [int32x4_t; 4]) -> [int32x4_t; 4] {
    unsafe {
        let ab = vzip1q_s32(rows[0], rows[1]);
        let cd = vzip1q_s32(rows[2], rows[3]);
        let ef = vzip2q_s32(rows[0], rows[1]);
        let gh = vzip2q_s32(rows[2], rows[3]);
        // First interleave the 32-bit values within each row pair,
        // then join the two pairs for each of the four columns.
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
fn four(samples: [int32x4_t; 4]) -> [int32x4_t; 4] {
    unsafe {
        let sum_a = vaddq_s32(samples[0], samples[3]);
        let sum_b = vaddq_s32(samples[1], samples[2]);
        let diff_a = vsubq_s32(samples[0], samples[3]);
        let diff_b = vsubq_s32(samples[1], samples[2]);
        let w = vld1q_s32([83i32, 36, 0, 0].as_ptr());
        [
            vshlq_n_s32::<6>(vaddq_s32(sum_a, sum_b)),
            vmlaq_laneq_s32::<1>(vmulq_laneq_s32::<0>(diff_a, w), diff_b, w),
            vshlq_n_s32::<6>(vsubq_s32(sum_a, sum_b)),
            vmlsq_laneq_s32::<0>(vmulq_laneq_s32::<1>(diff_a, w), diff_b, w),
        ]
    }
}

#[cfg(r300_forward_four)]
pub(super) fn forward_four_i32(residual: &[[i32; 4]; 4], kind: super::Kind) -> [[i32; 4]; 4] {
    // Each lane accumulates at most 4×4×255×90², within i32 for eight-bit residuals.
    let pass = |vectors: [int32x4_t; 4]| match kind {
        super::Kind::Dct => four(vectors),
        super::Kind::Dst => super::DST.map(|row| unsafe {
            let sum = vmulq_n_s32(vectors[0], row[0]);
            let sum = vmlaq_n_s32(sum, vectors[1], row[1]);
            let sum = vmlaq_n_s32(sum, vectors[2], row[2]);
            vmlaq_n_s32(sum, vectors[3], row[3])
        }),
        super::Kind::Skip => unreachable!("transform skip has no matrix"),
    };
    unsafe {
        let input = residual.each_ref().map(|row| vld1q_s32(row.as_ptr()));
        let values = pass(transpose(pass(transpose(input))));
        let mut output = std::mem::MaybeUninit::<[[i32; 4]; 4]>::uninit();
        let out = output.as_mut_ptr().cast::<[i32; 4]>();
        for (i, coefficient) in values.into_iter().enumerate() {
            vst1q_s32((*out.add(i)).as_mut_ptr(), coefficient);
        }
        output.assume_init()
    }
}

#[cfg(r300_forward_four)]
pub(super) fn forward_four(residual: [[i32; 4]; 4], kind: super::Kind) -> [[i64; 4]; 4] {
    // Each lane accumulates at most 4×4×255×90², within i32 for eight-bit residuals.
    let pass = |vectors| match kind {
        super::Kind::Dct => four(vectors),
        super::Kind::Dst => super::DST.map(|row| unsafe {
            let sum = vmulq_n_s32(vectors[0], row[0]);
            let sum = vmlaq_n_s32(sum, vectors[1], row[1]);
            let sum = vmlaq_n_s32(sum, vectors[2], row[2]);
            vmlaq_n_s32(sum, vectors[3], row[3])
        }),
        super::Kind::Skip => unreachable!("transform skip has no matrix"),
    };
    unsafe {
        let input = residual.each_ref().map(|row| vld1q_s32(row.as_ptr()));
        let values = pass(transpose(pass(transpose(input))));
        let mut output = [[0i64; 4]; 4];
        for (row, coefficient) in output.iter_mut().zip(values) {
            vst1q_s64(row.as_mut_ptr(), vmovl_s32(vget_low_s32(coefficient)));
            vst1q_s64(row.as_mut_ptr().add(2), vmovl_high_s32(coefficient));
        }
        output
    }
}

#[inline(always)]
unsafe fn odd4_mul(d: int32x4_t, k: usize) -> [int32x4_t; 4] {
    unsafe {
        let w = vld1q_s32(ODD8_W.0[k].as_ptr());
        [
            vmulq_laneq_s32::<0>(d, w),
            vmulq_laneq_s32::<1>(d, w),
            vmulq_laneq_s32::<2>(d, w),
            vmulq_laneq_s32::<3>(d, w),
        ]
    }
}

#[inline(always)]
unsafe fn odd4_mla(acc: &mut [int32x4_t; 4], d: int32x4_t, k: usize) {
    unsafe {
        let w = vld1q_s32(ODD8_W.0[k].as_ptr());
        acc[0] = vmlaq_laneq_s32::<0>(acc[0], d, w);
        acc[1] = vmlaq_laneq_s32::<1>(acc[1], d, w);
        acc[2] = vmlaq_laneq_s32::<2>(acc[2], d, w);
        acc[3] = vmlaq_laneq_s32::<3>(acc[3], d, w);
    }
}

#[inline(always)]
unsafe fn odd8_mul(d: int32x4_t, k: usize) -> [int32x4_t; 8] {
    unsafe {
        let ptr = ODD16_W.0[k].as_ptr();
        let w0 = vld1q_s32(ptr);
        let w1 = vld1q_s32(ptr.add(4));
        [
            vmulq_laneq_s32::<0>(d, w0),
            vmulq_laneq_s32::<1>(d, w0),
            vmulq_laneq_s32::<2>(d, w0),
            vmulq_laneq_s32::<3>(d, w0),
            vmulq_laneq_s32::<0>(d, w1),
            vmulq_laneq_s32::<1>(d, w1),
            vmulq_laneq_s32::<2>(d, w1),
            vmulq_laneq_s32::<3>(d, w1),
        ]
    }
}

#[inline(always)]
unsafe fn odd8_mla(acc: &mut [int32x4_t; 8], d: int32x4_t, k: usize) {
    unsafe {
        let ptr = ODD16_W.0[k].as_ptr();
        let w0 = vld1q_s32(ptr);
        let w1 = vld1q_s32(ptr.add(4));
        acc[0] = vmlaq_laneq_s32::<0>(acc[0], d, w0);
        acc[1] = vmlaq_laneq_s32::<1>(acc[1], d, w0);
        acc[2] = vmlaq_laneq_s32::<2>(acc[2], d, w0);
        acc[3] = vmlaq_laneq_s32::<3>(acc[3], d, w0);
        acc[4] = vmlaq_laneq_s32::<0>(acc[4], d, w1);
        acc[5] = vmlaq_laneq_s32::<1>(acc[5], d, w1);
        acc[6] = vmlaq_laneq_s32::<2>(acc[6], d, w1);
        acc[7] = vmlaq_laneq_s32::<3>(acc[7], d, w1);
    }
}

#[inline(always)]
unsafe fn odd16_mul(d: int32x4_t, k: usize) -> [int32x4_t; 16] {
    unsafe {
        let ptr = ODD32_W.0[k].as_ptr();
        let w0 = vld1q_s32(ptr);
        let w1 = vld1q_s32(ptr.add(4));
        let w2 = vld1q_s32(ptr.add(8));
        let w3 = vld1q_s32(ptr.add(12));
        [
            vmulq_laneq_s32::<0>(d, w0),
            vmulq_laneq_s32::<1>(d, w0),
            vmulq_laneq_s32::<2>(d, w0),
            vmulq_laneq_s32::<3>(d, w0),
            vmulq_laneq_s32::<0>(d, w1),
            vmulq_laneq_s32::<1>(d, w1),
            vmulq_laneq_s32::<2>(d, w1),
            vmulq_laneq_s32::<3>(d, w1),
            vmulq_laneq_s32::<0>(d, w2),
            vmulq_laneq_s32::<1>(d, w2),
            vmulq_laneq_s32::<2>(d, w2),
            vmulq_laneq_s32::<3>(d, w2),
            vmulq_laneq_s32::<0>(d, w3),
            vmulq_laneq_s32::<1>(d, w3),
            vmulq_laneq_s32::<2>(d, w3),
            vmulq_laneq_s32::<3>(d, w3),
        ]
    }
}

#[inline(always)]
unsafe fn odd16_mla(acc: &mut [int32x4_t; 16], d: int32x4_t, k: usize) {
    unsafe {
        let ptr = ODD32_W.0[k].as_ptr();
        let w0 = vld1q_s32(ptr);
        let w1 = vld1q_s32(ptr.add(4));
        let w2 = vld1q_s32(ptr.add(8));
        let w3 = vld1q_s32(ptr.add(12));
        acc[0] = vmlaq_laneq_s32::<0>(acc[0], d, w0);
        acc[1] = vmlaq_laneq_s32::<1>(acc[1], d, w0);
        acc[2] = vmlaq_laneq_s32::<2>(acc[2], d, w0);
        acc[3] = vmlaq_laneq_s32::<3>(acc[3], d, w0);
        acc[4] = vmlaq_laneq_s32::<0>(acc[4], d, w1);
        acc[5] = vmlaq_laneq_s32::<1>(acc[5], d, w1);
        acc[6] = vmlaq_laneq_s32::<2>(acc[6], d, w1);
        acc[7] = vmlaq_laneq_s32::<3>(acc[7], d, w1);
        acc[8] = vmlaq_laneq_s32::<0>(acc[8], d, w2);
        acc[9] = vmlaq_laneq_s32::<1>(acc[9], d, w2);
        acc[10] = vmlaq_laneq_s32::<2>(acc[10], d, w2);
        acc[11] = vmlaq_laneq_s32::<3>(acc[11], d, w2);
        acc[12] = vmlaq_laneq_s32::<0>(acc[12], d, w3);
        acc[13] = vmlaq_laneq_s32::<1>(acc[13], d, w3);
        acc[14] = vmlaq_laneq_s32::<2>(acc[14], d, w3);
        acc[15] = vmlaq_laneq_s32::<3>(acc[15], d, w3);
    }
}

#[inline(always)]
unsafe fn dct8_split(s: [int32x4_t; 8]) -> ([int32x4_t; 4], [int32x4_t; 4]) {
    unsafe {
        let mut sums4 = [vdupq_n_s32(0); 4];
        sums4[0] = vaddq_s32(s[0], s[7]);
        let mut odd4 = odd4_mul(vsubq_s32(s[0], s[7]), 0);
        for k in 1..4 {
            sums4[k] = vaddq_s32(s[k], s[7 - k]);
            odd4_mla(&mut odd4, vsubq_s32(s[k], s[7 - k]), k);
        }
        (four(sums4), odd4)
    }
}

#[inline(always)]
unsafe fn dct16_split(s: [int32x4_t; 16]) -> ([int32x4_t; 4], [int32x4_t; 4], [int32x4_t; 8]) {
    unsafe {
        let mut sums8 = [vdupq_n_s32(0); 8];
        sums8[0] = vaddq_s32(s[0], s[15]);
        let mut odd8 = odd8_mul(vsubq_s32(s[0], s[15]), 0);
        for k in 1..8 {
            sums8[k] = vaddq_s32(s[k], s[15 - k]);
            odd8_mla(&mut odd8, vsubq_s32(s[k], s[15 - k]), k);
        }
        let (even4, odd4) = dct8_split(sums8);
        (even4, odd4, odd8)
    }
}

trait ForwardOut<const N: usize>: Sized {
    unsafe fn store_row(output: *mut [Self; N], row: usize, x: usize, values: int32x4_t);
}

impl<const N: usize> ForwardOut<N> for i64 {
    #[inline(always)]
    unsafe fn store_row(output: *mut [i64; N], row: usize, x: usize, values: int32x4_t) {
        unsafe {
            let dest = (*output.add(row)).as_mut_ptr().add(x);
            vst1q_s64(dest, vmovl_s32(vget_low_s32(values)));
            vst1q_s64(dest.add(2), vmovl_high_s32(values));
        }
    }
}

impl<const N: usize> ForwardOut<N> for i32 {
    #[inline(always)]
    unsafe fn store_row(output: *mut [i32; N], row: usize, x: usize, values: int32x4_t) {
        unsafe {
            let dest = (*output.add(row)).as_mut_ptr().add(x);
            vst1q_s32(dest, values);
        }
    }
}

#[inline(always)]
unsafe fn forward_8<O: ForwardOut<8>>(residual: &[[i32; 8]; 8], output: *mut [O; 8]) {
    let mut horizontal = std::mem::MaybeUninit::<[[i32; 8]; 8]>::uninit();
    let horiz = horizontal.as_mut_ptr().cast::<[i32; 8]>();
    unsafe {
        for y in (0..8).step_by(4) {
            let load_tile = |x: usize| {
                transpose([
                    vld1q_s32(residual[y].as_ptr().add(x)),
                    vld1q_s32(residual[y + 1].as_ptr().add(x)),
                    vld1q_s32(residual[y + 2].as_ptr().add(x)),
                    vld1q_s32(residual[y + 3].as_ptr().add(x)),
                ])
            };
            let a = load_tile(0);
            let b = load_tile(4);
            let sums4 = [
                vaddq_s32(a[0], b[3]),
                vaddq_s32(a[1], b[2]),
                vaddq_s32(a[2], b[1]),
                vaddq_s32(a[3], b[0]),
            ];
            let mut odd4 = odd4_mul(vsubq_s32(a[0], b[3]), 0);
            odd4_mla(&mut odd4, vsubq_s32(a[1], b[2]), 1);
            odd4_mla(&mut odd4, vsubq_s32(a[2], b[1]), 2);
            odd4_mla(&mut odd4, vsubq_s32(a[3], b[0]), 3);
            let even4 = four(sums4);
            let store_tile = |u: usize, block: [int32x4_t; 4]| {
                let t = transpose(block);
                vst1q_s32((*horiz.add(y)).as_mut_ptr().add(u), t[0]);
                vst1q_s32((*horiz.add(y + 1)).as_mut_ptr().add(u), t[1]);
                vst1q_s32((*horiz.add(y + 2)).as_mut_ptr().add(u), t[2]);
                vst1q_s32((*horiz.add(y + 3)).as_mut_ptr().add(u), t[3]);
            };
            store_tile(0, [even4[0], odd4[0], even4[1], odd4[1]]);
            store_tile(4, [even4[2], odd4[2], even4[3], odd4[3]]);
        }
        for x in (0..8).step_by(4) {
            let mut sums4 = [vdupq_n_s32(0); 4];
            let lo0 = vld1q_s32((*horiz).as_ptr().add(x));
            let hi0 = vld1q_s32((*horiz.add(7)).as_ptr().add(x));
            sums4[0] = vaddq_s32(lo0, hi0);
            let mut odd4 = odd4_mul(vsubq_s32(lo0, hi0), 0);
            for k in 1..4 {
                let lo = vld1q_s32((*horiz.add(k)).as_ptr().add(x));
                let hi = vld1q_s32((*horiz.add(7 - k)).as_ptr().add(x));
                sums4[k] = vaddq_s32(lo, hi);
                odd4_mla(&mut odd4, vsubq_s32(lo, hi), k);
            }
            for (i, v) in odd4.into_iter().enumerate() {
                O::store_row(output, 2 * i + 1, x, v);
            }
            let even4 = four(sums4);
            for (i, v) in even4.into_iter().enumerate() {
                O::store_row(output, 2 * i, x, v);
            }
        }
    }
}

#[inline(always)]
unsafe fn forward_16<O: ForwardOut<16>>(residual: &[[i32; 16]; 16], output: *mut [O; 16]) {
    let mut horizontal = std::mem::MaybeUninit::<[[i32; 16]; 16]>::uninit();
    let horiz = horizontal.as_mut_ptr().cast::<[i32; 16]>();
    unsafe {
        for y in (0..16).step_by(4) {
            let load_tile = |x: usize| {
                transpose([
                    vld1q_s32(residual[y].as_ptr().add(x)),
                    vld1q_s32(residual[y + 1].as_ptr().add(x)),
                    vld1q_s32(residual[y + 2].as_ptr().add(x)),
                    vld1q_s32(residual[y + 3].as_ptr().add(x)),
                ])
            };
            let mut sums8 = [vdupq_n_s32(0); 8];
            let a0 = load_tile(0);
            let b0 = load_tile(12);
            sums8[0] = vaddq_s32(a0[0], b0[3]);
            let mut odd8 = odd8_mul(vsubq_s32(a0[0], b0[3]), 0);
            for j in 1..4 {
                sums8[j] = vaddq_s32(a0[j], b0[3 - j]);
                odd8_mla(&mut odd8, vsubq_s32(a0[j], b0[3 - j]), j);
            }
            let a1 = load_tile(4);
            let b1 = load_tile(8);
            for j in 0..4 {
                sums8[4 + j] = vaddq_s32(a1[j], b1[3 - j]);
                odd8_mla(&mut odd8, vsubq_s32(a1[j], b1[3 - j]), 4 + j);
            }
            let (even4, odd4) = dct8_split(sums8);
            let store_tile = |u: usize, block: [int32x4_t; 4]| {
                let t = transpose(block);
                vst1q_s32((*horiz.add(y)).as_mut_ptr().add(u), t[0]);
                vst1q_s32((*horiz.add(y + 1)).as_mut_ptr().add(u), t[1]);
                vst1q_s32((*horiz.add(y + 2)).as_mut_ptr().add(u), t[2]);
                vst1q_s32((*horiz.add(y + 3)).as_mut_ptr().add(u), t[3]);
            };
            for j in 0..4 {
                store_tile(4 * j, [even4[j], odd8[2 * j], odd4[j], odd8[2 * j + 1]]);
            }
        }
        for x in (0..16).step_by(4) {
            let mut sums8 = [vdupq_n_s32(0); 8];
            let lo0 = vld1q_s32((*horiz).as_ptr().add(x));
            let hi0 = vld1q_s32((*horiz.add(15)).as_ptr().add(x));
            sums8[0] = vaddq_s32(lo0, hi0);
            let mut odd8 = odd8_mul(vsubq_s32(lo0, hi0), 0);
            for k in 1..8 {
                let lo = vld1q_s32((*horiz.add(k)).as_ptr().add(x));
                let hi = vld1q_s32((*horiz.add(15 - k)).as_ptr().add(x));
                sums8[k] = vaddq_s32(lo, hi);
                odd8_mla(&mut odd8, vsubq_s32(lo, hi), k);
            }
            for (i, v) in odd8.into_iter().enumerate() {
                O::store_row(output, 2 * i + 1, x, v);
            }
            let (even4, odd4) = dct8_split(sums8);
            for (i, v) in odd4.into_iter().enumerate() {
                O::store_row(output, 4 * i + 2, x, v);
            }
            for (i, v) in even4.into_iter().enumerate() {
                O::store_row(output, 4 * i, x, v);
            }
        }
    }
}

#[inline(always)]
unsafe fn forward_32<O: ForwardOut<32>>(residual: &[[i32; 32]; 32], output: *mut [O; 32]) {
    let mut horizontal = std::mem::MaybeUninit::<[[i32; 32]; 32]>::uninit();
    let horiz = horizontal.as_mut_ptr().cast::<[i32; 32]>();
    unsafe {
        for y in (0..32).step_by(4) {
            let load_tile = |x: usize| {
                transpose([
                    vld1q_s32(residual[y].as_ptr().add(x)),
                    vld1q_s32(residual[y + 1].as_ptr().add(x)),
                    vld1q_s32(residual[y + 2].as_ptr().add(x)),
                    vld1q_s32(residual[y + 3].as_ptr().add(x)),
                ])
            };
            let mut sums16 = [vdupq_n_s32(0); 16];
            let a0 = load_tile(0);
            let b0 = load_tile(28);
            sums16[0] = vaddq_s32(a0[0], b0[3]);
            let mut odd16 = odd16_mul(vsubq_s32(a0[0], b0[3]), 0);
            for j in 1..4 {
                sums16[j] = vaddq_s32(a0[j], b0[3 - j]);
                odd16_mla(&mut odd16, vsubq_s32(a0[j], b0[3 - j]), j);
            }
            for g in 1..4 {
                let x = 4 * g;
                let a = load_tile(x);
                let b = load_tile(28 - x);
                for j in 0..4 {
                    sums16[x + j] = vaddq_s32(a[j], b[3 - j]);
                    odd16_mla(&mut odd16, vsubq_s32(a[j], b[3 - j]), x + j);
                }
            }
            let (even4, odd4, odd8) = dct16_split(sums16);
            let store_tile = |u: usize, block: [int32x4_t; 4]| {
                let t = transpose(block);
                vst1q_s32((*horiz.add(y)).as_mut_ptr().add(u), t[0]);
                vst1q_s32((*horiz.add(y + 1)).as_mut_ptr().add(u), t[1]);
                vst1q_s32((*horiz.add(y + 2)).as_mut_ptr().add(u), t[2]);
                vst1q_s32((*horiz.add(y + 3)).as_mut_ptr().add(u), t[3]);
            };
            for j in 0..4 {
                store_tile(
                    8 * j,
                    [even4[j], odd16[4 * j], odd8[2 * j], odd16[4 * j + 1]],
                );
                store_tile(
                    8 * j + 4,
                    [odd4[j], odd16[4 * j + 2], odd8[2 * j + 1], odd16[4 * j + 3]],
                );
            }
        }
        for x in (0..32).step_by(4) {
            let mut sums16 = [vdupq_n_s32(0); 16];
            let lo0 = vld1q_s32((*horiz).as_ptr().add(x));
            let hi0 = vld1q_s32((*horiz.add(31)).as_ptr().add(x));
            sums16[0] = vaddq_s32(lo0, hi0);
            let mut odd16 = odd16_mul(vsubq_s32(lo0, hi0), 0);
            for k in 1..16 {
                let lo = vld1q_s32((*horiz.add(k)).as_ptr().add(x));
                let hi = vld1q_s32((*horiz.add(31 - k)).as_ptr().add(x));
                sums16[k] = vaddq_s32(lo, hi);
                odd16_mla(&mut odd16, vsubq_s32(lo, hi), k);
            }
            for (i, v) in odd16.into_iter().enumerate() {
                O::store_row(output, 2 * i + 1, x, v);
            }
            let mut sums8 = [vdupq_n_s32(0); 8];
            sums8[0] = vaddq_s32(sums16[0], sums16[15]);
            let mut odd8 = odd8_mul(vsubq_s32(sums16[0], sums16[15]), 0);
            for k in 1..8 {
                sums8[k] = vaddq_s32(sums16[k], sums16[15 - k]);
                odd8_mla(&mut odd8, vsubq_s32(sums16[k], sums16[15 - k]), k);
            }
            for (i, v) in odd8.into_iter().enumerate() {
                O::store_row(output, 4 * i + 2, x, v);
            }
            let (even4, odd4) = dct8_split(sums8);
            for (i, v) in odd4.into_iter().enumerate() {
                O::store_row(output, 8 * i + 4, x, v);
            }
            for (i, v) in even4.into_iter().enumerate() {
                O::store_row(output, 8 * i, x, v);
            }
        }
    }
}

pub(super) fn forward<const N: usize>(residual: &[[i32; N]; N]) -> [[i64; N]; N] {
    let mut output = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
    // SAFETY: forward_into_ptr initializes every element of output.
    unsafe {
        forward_into_ptr(residual, output.as_mut_ptr().cast::<[i64; N]>());
        output.assume_init()
    }
}

#[cfg(test)]
pub(super) fn forward_i32<const N: usize>(residual: &[[i32; N]; N]) -> [[i32; N]; N] {
    let mut output = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    // SAFETY: forward_into_i32_ptr initializes every element of output.
    unsafe {
        forward_into_i32_ptr(residual, output.as_mut_ptr().cast::<[i32; N]>());
        output.assume_init()
    }
}

pub(super) fn forward_into<const N: usize>(residual: &[[i32; N]; N], output: &mut [[i64; N]; N]) {
    // SAFETY: output has N initialized rows of length N.
    unsafe { forward_into_ptr(residual, output.as_mut_ptr()) };
}

pub(super) unsafe fn forward_into_ptr<const N: usize>(
    residual: &[[i32; N]; N], output: *mut [i64; N],
) {
    assert!(matches!(N, 8 | 16 | 32));
    // No intervening rounding. Even the sum of absolute contributions
    // in a 32×32 eight-bit block fits i32 (32² × 255 × 90²).
    unsafe {
        match N {
            8 => forward_8(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 8]; 8]),
                output.cast::<[i64; 8]>(),
            ),
            16 => forward_16(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 16]; 16]),
                output.cast::<[i64; 16]>(),
            ),
            32 => forward_32(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 32]; 32]),
                output.cast::<[i64; 32]>(),
            ),
            _ => unreachable!("SIMD forward DCT size"),
        }
    }
}

pub(super) unsafe fn forward_into_i32_ptr<const N: usize>(
    residual: &[[i32; N]; N], output: *mut [i32; N],
) {
    assert!(matches!(N, 8 | 16 | 32));
    // No intervening rounding. Even the tight 8-bit 32×32 maximum
    // (255 × 2048² = 1,069,547,520) stays strictly below i32::MAX.
    unsafe {
        match N {
            8 => forward_8(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 8]; 8]),
                output.cast::<[i32; 8]>(),
            ),
            16 => forward_16(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 16]; 16]),
                output.cast::<[i32; 16]>(),
            ),
            32 => forward_32(
                &*(residual as *const [[i32; N]; N] as *const [[i32; 32]; 32]),
                output.cast::<[i32; 32]>(),
            ),
            _ => unreachable!("SIMD forward DCT size"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DCT;
    use super::*;

    fn scalar_dct<const N: usize>(residual: &[[i32; N]; N]) -> [[i64; N]; N] {
        let stride = 32 / N;
        let mut horiz = [[0i64; N]; N];
        for y in 0..N {
            for u in 0..N {
                let mut sum = 0i64;
                for x in 0..N {
                    sum += i64::from(residual[y][x]) * i64::from(DCT[u * stride][x]);
                }
                horiz[y][u] = sum;
            }
        }
        let mut out = [[0i64; N]; N];
        for v in 0..N {
            for u in 0..N {
                let mut sum = 0i64;
                for y in 0..N {
                    sum += horiz[y][u] * i64::from(DCT[v * stride][y]);
                }
                out[v][u] = sum;
            }
        }
        out
    }

    fn verify_size<const N: usize>() {
        let check = |block: [[i32; N]; N]| {
            let expected = scalar_dct(&block);
            let mut out = [[i64::MIN; N]; N];
            forward_into(&block, &mut out);
            assert_eq!(out, expected);
            assert_eq!(forward(&block), expected);
            let out_i32 = forward_i32(&block);
            let widened: [[i64; N]; N] = out_i32.map(|row| row.map(i64::from));
            assert_eq!(widened, expected);
            assert!(out_i32.as_flattened().iter().all(|&c| c.unsigned_abs() <= 1_069_547_520));
        };
        check([[0; N]; N]);
        check([[255; N]; N]);
        check([[-255; N]; N]);
        check(std::array::from_fn(|y| {
            std::array::from_fn(|x| if (x + y) & 1 == 0 { 255 } else { -255 })
        }));
        for &(iy, ix) in &[(0, 0), (0, N - 1), (N - 1, 0), (N - 1, N - 1), (N / 2, N / 2 - 1)] {
            let mut impulse = [[0; N]; N];
            impulse[iy][ix] = 255;
            check(impulse);
            impulse[iy][ix] = -255;
            check(impulse);
        }
        let mut state = 0x51a7_c39du32;
        for _ in 0..16 {
            let block = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 16) % 511) as i32 - 255
                })
            });
            check(block);
        }
    }

    #[test]
    fn packed_forward_matches_scalar_dct_bit_exact() {
        verify_size::<8>();
        verify_size::<16>();
        verify_size::<32>();
    }

    #[cfg(r300_forward_four)]
    #[test]
    fn forward_four_i32_matches_i64_for_dct_and_dst() {
        let mut state = 0x763b_9421u32;
        let checkerboard: [[i32; 4]; 4] = std::array::from_fn(|y| {
            std::array::from_fn(|x| if (x + y) & 1 == 0 { 255 } else { -255 })
        });
        for block in [[[0; 4]; 4], [[255; 4]; 4], [[-255; 4]; 4], checkerboard] {
            for kind in [super::super::Kind::Dct, super::super::Kind::Dst] {
                let expected = forward_four(block, kind);
                let actual = forward_four_i32(&block, kind);
                assert_eq!(actual.map(|r| r.map(i64::from)), expected);
            }
        }
        for _ in 0..128 {
            let block: [[i32; 4]; 4] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 16) % 511) as i32 - 255
                })
            });
            for kind in [super::super::Kind::Dct, super::super::Kind::Dst] {
                let expected = forward_four(block, kind);
                let actual = forward_four_i32(&block, kind);
                assert_eq!(actual.map(|r| r.map(i64::from)), expected);
            }
        }
    }
}
