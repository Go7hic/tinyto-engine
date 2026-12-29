//! AV1 asymmetric sine transforms for the 8 and 16 sample axes.

use super::{butterfly, cosine_f32};

const fn clip(value: i32, limit: i32) -> i32 {
    if value < -limit {
        -limit
    } else if value >= limit {
        limit - 1
    } else {
        value
    }
}

const fn hadamard(values: &mut [i32], a: usize, b: usize, limit: i32) {
    let x = values[a];
    let y = values[b];
    values[a] = clip(x + y, limit);
    values[b] = clip(x - y, limit);
}

#[inline(always)]
fn hadamard_f32(values: &mut [f32], a: usize, b: usize) {
    let x = values[a];
    let y = values[b];
    values[a] = x + y;
    values[b] = x - y;
}

#[inline(always)]
fn butterfly_f32_flip(values: &mut [f32], a: usize, b: usize, angle: usize) {
    let x = values[a];
    let y = values[b];
    let cos = cosine_f32(angle as i32);
    let sin = cosine_f32(angle as i32 - 64);
    values[a] = x * sin + y * cos;
    values[b] = x * cos - y * sin;
}

/// Exact transpose of `inverse_line` (in f32, unscaled by 4096), used for fast O(N log N) forward ADST.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(super) fn forward_line_f32<const SIDE: usize>(input: &[f32; SIDE]) -> [f32; SIDE] {
    let mut values = [0.0f32; SIDE];
    let log2 = SIDE.ilog2();
    for i in 0..SIDE {
        let gray = i ^ (i >> 1);
        let index = gray.reverse_bits() >> (usize::BITS - log2);
        values[index] = if i & 1 == 0 { input[i] } else { -input[i] };
    }

    for group in (0..SIDE).step_by(4) {
        butterfly_f32_flip(&mut values, group + 2, group + 3, 32);
    }
    for group in (0..SIDE).step_by(4) {
        hadamard_f32(&mut values, group, group + 2);
        hadamard_f32(&mut values, group + 1, group + 3);
    }
    for group in (0..SIDE).step_by(8) {
        butterfly_f32_flip(&mut values, group + 4, group + 5, 48);
        butterfly_f32_flip(&mut values, group + 7, group + 6, 16);
    }

    if SIDE == 16 {
        for group in (0..SIDE).step_by(8) {
            for i in 0..4 {
                hadamard_f32(&mut values, group + i, group + i + 4);
            }
        }
        butterfly_f32_flip(&mut values, 8, 9, 56);
        butterfly_f32_flip(&mut values, 10, 11, 24);
        butterfly_f32_flip(&mut values, 13, 12, 8);
        butterfly_f32_flip(&mut values, 15, 14, 40);
    }

    for i in 0..SIDE / 2 {
        hadamard_f32(&mut values, i, i + SIDE / 2);
    }

    let mut output = [0.0f32; SIDE];
    for i in 0..SIDE / 2 {
        let at = 2 * i;
        butterfly_f32_flip(&mut values, at, at + 1, 64 - 32 / SIDE - 128 * i / SIDE);
        output[SIDE - 1 - at] = values[at];
        output[at] = values[at + 1];
    }
    output
}

pub(super) const fn inverse_line<const SIDE: usize>(input: [i32; SIDE], limit: i32) -> [i32; SIDE] {
    let mut values = [0; SIDE];
    let mut i = 0;
    while i < SIDE / 2 {
        let at = 2 * i;
        values[at] = input[SIDE - 1 - at];
        values[at + 1] = input[at];
        butterfly(
            &mut values,
            at,
            at + 1,
            64 - 32 / SIDE - 128 * i / SIDE,
            true,
        );
        i += 1;
    }

    i = 0;
    while i < SIDE / 2 {
        hadamard(&mut values, i, i + SIDE / 2, limit);
        i += 1;
    }

    if SIDE == 16 {
        butterfly(&mut values, 8, 9, 56, true);
        butterfly(&mut values, 10, 11, 24, true);
        butterfly(&mut values, 13, 12, 8, true);
        butterfly(&mut values, 15, 14, 40, true);
        let mut group = 0;
        while group < SIDE {
            i = 0;
            while i < 4 {
                hadamard(&mut values, group + i, group + i + 4, limit);
                i += 1;
            }
            group += 8;
        }
    }

    let mut group = 0;
    while group < SIDE {
        butterfly(&mut values, group + 4, group + 5, 48, true);
        butterfly(&mut values, group + 7, group + 6, 16, true);
        group += 8;
    }
    group = 0;
    while group < SIDE {
        hadamard(&mut values, group, group + 2, limit);
        hadamard(&mut values, group + 1, group + 3, limit);
        butterfly(&mut values, group + 2, group + 3, 32, true);
        group += 4;
    }

    let mut output = [0; SIDE];
    i = 0;
    while i < SIDE {
        let gray = i ^ (i >> 1);
        let index = gray.reverse_bits() >> (usize::BITS - SIDE.ilog2());
        output[i] = if i & 1 == 0 {
            values[index]
        } else {
            -values[index]
        };
        i += 1;
    }
    output
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub(super) mod neon {
    use super::super::{cosine, cosine_f32};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn hadamard_f32x4(v: &mut [float32x4_t], a: usize, b: usize) {
        let x = v[a];
        let y = v[b];
        v[a] = vaddq_f32(x, y);
        v[b] = vsubq_f32(x, y);
    }

    #[inline(always)]
    unsafe fn butterfly_f32x4_flip(v: &mut [float32x4_t], a: usize, b: usize, angle: usize) {
        let x = v[a];
        let y = v[b];
        let c = vdupq_n_f32(cosine_f32(angle as i32));
        let s = vdupq_n_f32(cosine_f32(angle as i32 - 64));
        v[a] = vfmaq_f32(vmulq_f32(x, s), y, c);
        v[b] = vfmsq_f32(vmulq_f32(x, c), y, s);
    }

    #[inline(always)]
    pub(crate) unsafe fn forward_4cols<const SIDE: usize>(
        input: &[float32x4_t; SIDE],
    ) -> [float32x4_t; SIDE] {
        let zero = vdupq_n_f32(0.0);
        let mut v = [zero; SIDE];
        let log2 = SIDE.ilog2();
        for i in 0..SIDE {
            let gray = i ^ (i >> 1);
            let index = gray.reverse_bits() >> (usize::BITS - log2);
            v[index] = if i & 1 == 0 {
                input[i]
            } else {
                vnegq_f32(input[i])
            };
        }

        for group in (0..SIDE).step_by(4) {
            butterfly_f32x4_flip(&mut v, group + 2, group + 3, 32);
        }
        for group in (0..SIDE).step_by(4) {
            hadamard_f32x4(&mut v, group, group + 2);
            hadamard_f32x4(&mut v, group + 1, group + 3);
        }
        for group in (0..SIDE).step_by(8) {
            butterfly_f32x4_flip(&mut v, group + 4, group + 5, 48);
            butterfly_f32x4_flip(&mut v, group + 7, group + 6, 16);
        }

        if SIDE == 16 {
            for group in (0..SIDE).step_by(8) {
                for i in 0..4 {
                    hadamard_f32x4(&mut v, group + i, group + i + 4);
                }
            }
            butterfly_f32x4_flip(&mut v, 8, 9, 56);
            butterfly_f32x4_flip(&mut v, 10, 11, 24);
            butterfly_f32x4_flip(&mut v, 13, 12, 8);
            butterfly_f32x4_flip(&mut v, 15, 14, 40);
        }

        for i in 0..SIDE / 2 {
            hadamard_f32x4(&mut v, i, i + SIDE / 2);
        }

        let mut output = [zero; SIDE];
        for i in 0..SIDE / 2 {
            let at = 2 * i;
            butterfly_f32x4_flip(&mut v, at, at + 1, 64 - 32 / SIDE - 128 * i / SIDE);
            output[SIDE - 1 - at] = v[at];
            output[at] = v[at + 1];
        }
        output
    }

    #[inline(always)]
    unsafe fn hadamard_i32x4(
        v: &mut [int32x4_t],
        a: usize,
        b: usize,
        min_v: int32x4_t,
        max_v: int32x4_t,
    ) {
        let x = v[a];
        let y = v[b];
        v[a] = vmaxq_s32(vminq_s32(vaddq_s32(x, y), max_v), min_v);
        v[b] = vmaxq_s32(vminq_s32(vsubq_s32(x, y), max_v), min_v);
    }

    #[inline(always)]
    unsafe fn butterfly_i32x4_flip(v: &mut [int32x4_t], a: usize, b: usize, angle: usize) {
        let x = v[a];
        let y = v[b];
        let c = vdupq_n_s32(cosine(angle as i32));
        let s = vdupq_n_s32(cosine(angle as i32 - 64));
        let bias = vdupq_n_s32(2048);
        let na = vshrq_n_s32::<12>(vaddq_s32(vmlsq_s32(vmulq_s32(x, c), y, s), bias));
        let nb = vshrq_n_s32::<12>(vaddq_s32(vmlaq_s32(vmulq_s32(x, s), y, c), bias));
        v[a] = nb;
        v[b] = na;
    }

    /// 100% bit-exact 4-wide NEON AV1 inverse ADST.
    #[inline(always)]
    pub(crate) unsafe fn inverse_4cols<const SIDE: usize>(
        input: &[int32x4_t; SIDE],
        limit: i32,
    ) -> [int32x4_t; SIDE] {
        let zero = vdupq_n_s32(0);
        let min_v = vdupq_n_s32(-limit);
        let max_v = vdupq_n_s32(limit - 1);
        let mut v = [zero; SIDE];

        for i in 0..SIDE / 2 {
            let at = 2 * i;
            v[at] = input[SIDE - 1 - at];
            v[at + 1] = input[at];
            butterfly_i32x4_flip(&mut v, at, at + 1, 64 - 32 / SIDE - 128 * i / SIDE);
        }
        for i in 0..SIDE / 2 {
            hadamard_i32x4(&mut v, i, i + SIDE / 2, min_v, max_v);
        }
        if SIDE == 16 {
            butterfly_i32x4_flip(&mut v, 8, 9, 56);
            butterfly_i32x4_flip(&mut v, 10, 11, 24);
            butterfly_i32x4_flip(&mut v, 13, 12, 8);
            butterfly_i32x4_flip(&mut v, 15, 14, 40);
            for group in (0..SIDE).step_by(8) {
                for i in 0..4 {
                    hadamard_i32x4(&mut v, group + i, group + i + 4, min_v, max_v);
                }
            }
        }
        for group in (0..SIDE).step_by(8) {
            butterfly_i32x4_flip(&mut v, group + 4, group + 5, 48);
            butterfly_i32x4_flip(&mut v, group + 7, group + 6, 16);
        }
        for group in (0..SIDE).step_by(4) {
            hadamard_i32x4(&mut v, group, group + 2, min_v, max_v);
            hadamard_i32x4(&mut v, group + 1, group + 3, min_v, max_v);
            butterfly_i32x4_flip(&mut v, group + 2, group + 3, 32);
        }
        let mut output = [zero; SIDE];
        let log2 = SIDE.ilog2();
        for i in 0..SIDE {
            let gray = i ^ (i >> 1);
            let index = gray.reverse_bits() >> (usize::BITS - log2);
            output[i] = if i & 1 == 0 {
                v[index]
            } else {
                vnegq_s32(v[index])
            };
        }
        output
    }
}

#[cfg(test)]
pub(super) const fn basis<const SIDE: usize>() -> [[i32; SIDE]; SIDE] {
    let mut weights = [[0; SIDE]; SIDE];
    if SIDE == 8 || SIDE == 16 {
        let mut i = 0;
        while i < SIDE {
            let mut impulse = [0; SIDE];
            impulse[i] = 4096;
            weights[i] = inverse_line(impulse, 131072);
            i += 1;
        }
    }
    weights
}
