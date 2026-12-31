//! JPEG's 8 by 8 transforms and quantization.

use super::Block;

// ITU-T T.81, Annex K.1, in natural row order.
const LUMA: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

pub(super) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// Orthonormal 8-point DCT-II/IDCT-III constants: 0.5 * cos(k * pi / 16).
const H_C1: f32 = 0.490_392_640_201_615_2;
const H_C2: f32 = 0.461_939_766_255_643_37;
const H_C3: f32 = 0.415_734_806_151_272_6;
const H_C4: f32 = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
const H_S3: f32 = 0.277_785_116_509_801_14;
const H_S2: f32 = 0.191_341_716_182_544_9;
const H_S1: f32 = 0.097_545_161_008_064_17;

pub(super) fn tables(quality: u8) -> [[u8; 64]; 2] {
    let quality = u32::from(quality);
    let scale = if quality < 50 {
        5000 / quality
    } else {
        200 - 2 * quality
    };
    [LUMA, CHROMA]
        .map(|table| table.map(|value| ((u32::from(value) * scale + 50) / 100).clamp(1, 255) as u8))
}

#[cfg(test)]
pub(super) fn quantize(block: [f32; 64], table: &[u8; 64]) -> [i16; 64] {
    let transformed = forward(block);
    std::array::from_fn(|i| (transformed[i] / f32::from(table[i])).round() as i16)
}

pub(super) fn forward(block: [f32; 64]) -> [f32; 64] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        #[allow(unsafe_code)]
        unsafe {
            neon::forward(block)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_butterfly(block)
    }
}

/// Separable inverse of the orthonormal transform in ITU-T T.81 Annex A.
pub(super) fn inverse(block: &Block, quantization: &[u16; 64]) -> [u8; 64] {
    if block[1..].iter().all(|&coefficient| coefficient == 0) {
        let dc = i32::from(block[0]) * i32::from(quantization[0]);
        return [((dc + 4).div_euclid(8) + 128).clamp(0, 255) as u8; 64];
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        #[allow(unsafe_code)]
        unsafe {
            neon::inverse(block, quantization)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        inverse_butterfly(block, quantization)
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn fdct_1d(x: [f32; 8]) -> [f32; 8] {
    let t0 = x[0] + x[7];
    let t7 = x[0] - x[7];
    let t1 = x[1] + x[6];
    let t6 = x[1] - x[6];
    let t2 = x[2] + x[5];
    let t5 = x[2] - x[5];
    let t3 = x[3] + x[4];
    let t4 = x[3] - x[4];

    let s0 = t0 + t3;
    let s3 = t0 - t3;
    let s1 = t1 + t2;
    let s2 = t1 - t2;

    let y0 = (s0 + s1) * H_C4;
    let y4 = (s0 - s1) * H_C4;
    let y2 = s3 * H_C2 + s2 * H_S2;
    let y6 = s3 * H_S2 - s2 * H_C2;

    let y1 = t7 * H_C1 + t6 * H_C3 + t5 * H_S3 + t4 * H_S1;
    let y3 = t7 * H_C3 - t6 * H_S1 - t5 * H_C1 - t4 * H_S3;
    let y5 = t7 * H_S3 - t6 * H_C1 + t5 * H_S1 + t4 * H_C3;
    let y7 = t7 * H_S1 - t6 * H_S3 + t5 * H_C3 - t4 * H_C1;

    [y0, y1, y2, y3, y4, y5, y6, y7]
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn idct_1d(y: [f32; 8], dc_offset: f32) -> [f32; 8] {
    let s0 = (y[0] + y[4]) * H_C4 + dc_offset;
    let s1 = (y[0] - y[4]) * H_C4 + dc_offset;
    let s3 = y[2] * H_C2 + y[6] * H_S2;
    let s2 = y[2] * H_S2 - y[6] * H_C2;

    let t0 = s0 + s3;
    let t3 = s0 - s3;
    let t1 = s1 + s2;
    let t2 = s1 - s2;

    let t7 = y[1] * H_C1 + y[3] * H_C3 + y[5] * H_S3 + y[7] * H_S1;
    let t6 = y[1] * H_C3 - y[3] * H_S1 - y[5] * H_C1 - y[7] * H_S3;
    let t5 = y[1] * H_S3 - y[3] * H_C1 + y[5] * H_S1 + y[7] * H_C3;
    let t4 = y[1] * H_S1 - y[3] * H_S3 + y[5] * H_C3 - y[7] * H_C1;

    [
        t0 + t7,
        t1 + t6,
        t2 + t5,
        t3 + t4,
        t3 - t4,
        t2 - t5,
        t1 - t6,
        t0 - t7,
    ]
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn forward_butterfly(block: [f32; 64]) -> [f32; 64] {
    let mut rows = [[0.0f32; 8]; 8];
    for (row, src) in rows.iter_mut().zip(block.chunks_exact(8)) {
        *row = fdct_1d(src.try_into().unwrap());
    }
    let mut result = [0.0f32; 64];
    for x in 0..8 {
        let col = fdct_1d([
            rows[0][x],
            rows[1][x],
            rows[2][x],
            rows[3][x],
            rows[4][x],
            rows[5][x],
            rows[6][x],
            rows[7][x],
        ]);
        for y in 0..8 {
            result[y * 8 + x] = col[y];
        }
    }
    result
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn inverse_butterfly(block: &Block, quantization: &[u16; 64]) -> [u8; 64] {
    let mut rows = [[0.0f32; 8]; 8];
    for y in 0..8 {
        let start = y * 8;
        let dequant = std::array::from_fn(|x| {
            f32::from(block[start + x]) * f32::from(quantization[start + x])
        });
        rows[y] = idct_1d(dequant, 0.0);
    }
    let mut output = [0u8; 64];
    for x in 0..8 {
        let col = idct_1d(
            [
                rows[0][x],
                rows[1][x],
                rows[2][x],
                rows[3][x],
                rows[4][x],
                rows[5][x],
                rows[6][x],
                rows[7][x],
            ],
            128.0,
        );
        for y in 0..8 {
            output[y * 8 + x] = col[y].round() as u8;
        }
    }
    output
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use super::{Block, H_C1, H_C2, H_C3, H_C4, H_S1, H_S2, H_S3};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn transpose4x4(
        r0: float32x4_t,
        r1: float32x4_t,
        r2: float32x4_t,
        r3: float32x4_t,
    ) -> [float32x4_t; 4] {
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
        [c0, c1, c2, c3]
    }

    #[inline(always)]
    unsafe fn transpose8x8(
        lo: [float32x4_t; 8],
        hi: [float32x4_t; 8],
    ) -> ([float32x4_t; 8], [float32x4_t; 8]) {
        let tl = transpose4x4(lo[0], lo[1], lo[2], lo[3]);
        let tr = transpose4x4(hi[0], hi[1], hi[2], hi[3]);
        let bl = transpose4x4(lo[4], lo[5], lo[6], lo[7]);
        let br = transpose4x4(hi[4], hi[5], hi[6], hi[7]);
        (
            [tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]],
            [bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]],
        )
    }

    #[inline(always)]
    unsafe fn fdct_4cols(x: [float32x4_t; 8]) -> [float32x4_t; 8] {
        let c1 = vdupq_n_f32(H_C1);
        let c2 = vdupq_n_f32(H_C2);
        let c3 = vdupq_n_f32(H_C3);
        let c4 = vdupq_n_f32(H_C4);
        let s3 = vdupq_n_f32(H_S3);
        let s2 = vdupq_n_f32(H_S2);
        let s1 = vdupq_n_f32(H_S1);

        let t0 = vaddq_f32(x[0], x[7]);
        let t7 = vsubq_f32(x[0], x[7]);
        let t1 = vaddq_f32(x[1], x[6]);
        let t6 = vsubq_f32(x[1], x[6]);
        let t2 = vaddq_f32(x[2], x[5]);
        let t5 = vsubq_f32(x[2], x[5]);
        let t3 = vaddq_f32(x[3], x[4]);
        let t4 = vsubq_f32(x[3], x[4]);

        let p0 = vaddq_f32(t0, t3);
        let p3 = vsubq_f32(t0, t3);
        let p1 = vaddq_f32(t1, t2);
        let p2 = vsubq_f32(t1, t2);

        let y0 = vmulq_f32(vaddq_f32(p0, p1), c4);
        let y4 = vmulq_f32(vsubq_f32(p0, p1), c4);
        let y2 = vfmaq_f32(vmulq_f32(p3, c2), p2, s2);
        let y6 = vfmsq_f32(vmulq_f32(p3, s2), p2, c2);

        let y1 = vfmaq_f32(
            vfmaq_f32(vfmaq_f32(vmulq_f32(t7, c1), t6, c3), t5, s3),
            t4,
            s1,
        );
        let y3 = vfmsq_f32(
            vfmsq_f32(vfmsq_f32(vmulq_f32(t7, c3), t6, s1), t5, c1),
            t4,
            s3,
        );
        let y5 = vfmaq_f32(
            vfmaq_f32(vfmsq_f32(vmulq_f32(t7, s3), t6, c1), t5, s1),
            t4,
            c3,
        );
        let y7 = vfmsq_f32(
            vfmaq_f32(vfmsq_f32(vmulq_f32(t7, s1), t6, s3), t5, c3),
            t4,
            c1,
        );

        [y0, y1, y2, y3, y4, y5, y6, y7]
    }

    #[inline(always)]
    unsafe fn idct_4cols(y: [float32x4_t; 8], dc_offset: float32x4_t) -> [float32x4_t; 8] {
        let c1 = vdupq_n_f32(H_C1);
        let c2 = vdupq_n_f32(H_C2);
        let c3 = vdupq_n_f32(H_C3);
        let c4 = vdupq_n_f32(H_C4);
        let s3 = vdupq_n_f32(H_S3);
        let s2 = vdupq_n_f32(H_S2);
        let s1 = vdupq_n_f32(H_S1);

        let p0 = vfmaq_f32(dc_offset, vaddq_f32(y[0], y[4]), c4);
        let p1 = vfmaq_f32(dc_offset, vsubq_f32(y[0], y[4]), c4);
        let p3 = vfmaq_f32(vmulq_f32(y[2], c2), y[6], s2);
        let p2 = vfmsq_f32(vmulq_f32(y[2], s2), y[6], c2);

        let t0 = vaddq_f32(p0, p3);
        let t3 = vsubq_f32(p0, p3);
        let t1 = vaddq_f32(p1, p2);
        let t2 = vsubq_f32(p1, p2);

        let t7 = vfmaq_f32(
            vfmaq_f32(vfmaq_f32(vmulq_f32(y[1], c1), y[3], c3), y[5], s3),
            y[7],
            s1,
        );
        let t6 = vfmsq_f32(
            vfmsq_f32(vfmsq_f32(vmulq_f32(y[1], c3), y[3], s1), y[5], c1),
            y[7],
            s3,
        );
        let t5 = vfmaq_f32(
            vfmaq_f32(vfmsq_f32(vmulq_f32(y[1], s3), y[3], c1), y[5], s1),
            y[7],
            c3,
        );
        let t4 = vfmsq_f32(
            vfmaq_f32(vfmsq_f32(vmulq_f32(y[1], s1), y[3], s3), y[5], c3),
            y[7],
            c1,
        );

        [
            vaddq_f32(t0, t7),
            vaddq_f32(t1, t6),
            vaddq_f32(t2, t5),
            vaddq_f32(t3, t4),
            vsubq_f32(t3, t4),
            vsubq_f32(t2, t5),
            vsubq_f32(t1, t6),
            vsubq_f32(t0, t7),
        ]
    }

    pub(super) unsafe fn forward(block: [f32; 64]) -> [f32; 64] {
        let ptr = block.as_ptr();
        let lo = [
            vld1q_f32(ptr),
            vld1q_f32(ptr.add(8)),
            vld1q_f32(ptr.add(16)),
            vld1q_f32(ptr.add(24)),
            vld1q_f32(ptr.add(32)),
            vld1q_f32(ptr.add(40)),
            vld1q_f32(ptr.add(48)),
            vld1q_f32(ptr.add(56)),
        ];
        let hi = [
            vld1q_f32(ptr.add(4)),
            vld1q_f32(ptr.add(12)),
            vld1q_f32(ptr.add(20)),
            vld1q_f32(ptr.add(28)),
            vld1q_f32(ptr.add(36)),
            vld1q_f32(ptr.add(44)),
            vld1q_f32(ptr.add(52)),
            vld1q_f32(ptr.add(60)),
        ];
        let (t_lo, t_hi) = transpose8x8(lo, hi);
        let r_lo = fdct_4cols(t_lo);
        let r_hi = fdct_4cols(t_hi);
        let (m_lo, m_hi) = transpose8x8(r_lo, r_hi);
        let out_lo = fdct_4cols(m_lo);
        let out_hi = fdct_4cols(m_hi);

        let mut result = [0.0f32; 64];
        let out = result.as_mut_ptr();
        for r in 0..8 {
            vst1q_f32(out.add(r * 8), out_lo[r]);
            vst1q_f32(out.add(r * 8 + 4), out_hi[r]);
        }
        result
    }

    pub(super) unsafe fn inverse(block: &Block, quantization: &[u16; 64]) -> [u8; 64] {
        let bptr = block.as_ptr();
        let qptr = quantization.as_ptr();
        let mut lo = [vdupq_n_f32(0.0); 8];
        let mut hi = [vdupq_n_f32(0.0); 8];
        for r in 0..8 {
            let b = vld1q_s16(bptr.add(r * 8));
            let q = vld1q_u16(qptr.add(r * 8));
            let b_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b)));
            let b_hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b)));
            let q_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(q)));
            let q_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(q)));
            lo[r] = vmulq_f32(b_lo, q_lo);
            hi[r] = vmulq_f32(b_hi, q_hi);
        }
        let zero = vdupq_n_f32(0.0);
        let bias = vdupq_n_f32(128.0);
        let (t_lo, t_hi) = transpose8x8(lo, hi);
        let r_lo = idct_4cols(t_lo, zero);
        let r_hi = idct_4cols(t_hi, zero);
        let (m_lo, m_hi) = transpose8x8(r_lo, r_hi);
        let out_lo = idct_4cols(m_lo, bias);
        let out_hi = idct_4cols(m_hi, bias);

        let mut output = [0u8; 64];
        let optr = output.as_mut_ptr();
        for r in 0..8 {
            let i_lo = vcvtq_s32_f32(vrndaq_f32(out_lo[r]));
            let i_hi = vcvtq_s32_f32(vrndaq_f32(out_hi[r]));
            let u16_row = vcombine_u16(vqmovun_s32(i_lo), vqmovun_s32(i_hi));
            let u8_row = vqmovn_u16(u16_row);
            vst1_u8(optr.add(r * 8), u8_row);
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn reference_basis() -> [[f64; 8]; 8] {
        std::array::from_fn(|f| {
            std::array::from_fn(|n| {
                if f == 0 {
                    0.5 * std::f64::consts::FRAC_1_SQRT_2
                } else {
                    0.5 * (((2 * n + 1) * f) as f64 * PI / 16.0).cos()
                }
            })
        })
    }

    fn forward_scalar(block: [f32; 64], basis: &[[f64; 8]; 8]) -> [f32; 64] {
        let mut rows = [[0.0f64; 8]; 8];
        for (out, input) in rows.iter_mut().zip(block.chunks_exact(8)) {
            for (value, weights) in out.iter_mut().zip(basis) {
                *value = input.iter().zip(weights).map(|(&x, &y)| f64::from(x) * y).sum();
            }
        }
        let mut result = [0.0f32; 64];
        for x in 0..8 {
            let column = rows.map(|row| row[x]);
            for (y, weights) in basis.iter().enumerate() {
                let at = y * 8 + x;
                result[at] = column.iter().zip(weights).map(|(&a, &b)| a * b).sum::<f64>() as f32;
            }
        }
        result
    }

    fn inverse_scalar(block: &Block, quantization: &[u16; 64], basis: &[[f64; 8]; 8]) -> [u8; 64] {
        let mut rows = [[0.0f64; 8]; 8];
        for y in 0..8 {
            let start = y * 8;
            for x in 0..8 {
                let mut sum = 0.0f64;
                for k in 0..8 {
                    sum += f64::from(block[start + k])
                        * f64::from(quantization[start + k])
                        * basis[k][x];
                }
                rows[y][x] = sum;
            }
        }
        let mut output = [0u8; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 128.0f64;
                for k in 0..8 {
                    sum += rows[k][x] * basis[k][y];
                }
                output[y * 8 + x] = (sum.round() as i32).clamp(0, 255) as u8;
            }
        }
        output
    }

    #[test]
    fn forward_matches_scalar_coefficients() {
        let basis = reference_basis();
        let mut seed = 42u32;
        for _ in 0..1024 {
            let block = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as f32 / 256. - 128.
            });
            let expected = forward_scalar(block, &basis);
            let actual = forward(block);
            let butterfly = forward_butterfly(block);
            for i in 0..64 {
                assert!(
                    (actual[i] - expected[i]).abs() < 1e-4,
                    "forward mismatch at {i}: {} vs {}",
                    actual[i],
                    expected[i]
                );
                assert!(
                    (butterfly[i] - expected[i]).abs() < 1e-4,
                    "butterfly mismatch at {i}: {} vs {}",
                    butterfly[i],
                    expected[i]
                );
            }
        }
    }

    #[test]
    fn inverse_matches_scalar_pixels() {
        let basis = reference_basis();
        let quant = tables(80)[0].map(u16::from);
        let mut seed = 1337u32;
        for _ in 0..512 {
            let pixels = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as f32 - 128.0
            });
            let block = quantize(pixels, &tables(80)[0]);
            let expected = inverse_scalar(&block, &quant, &basis);
            let actual = inverse(&block, &quant);
            let butterfly = inverse_butterfly(&block, &quant);
            for i in 0..64 {
                assert!(actual[i].abs_diff(expected[i]) <= 1);
                assert!(butterfly[i].abs_diff(expected[i]) <= 1);
            }
        }
    }
}
