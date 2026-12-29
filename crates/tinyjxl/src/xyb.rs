//! Standard JPEG XL XYB conversion.

const BIAS: f32 = 0.003_793_073_3;
const ROOT_BIAS: f32 = 0.155_954_2;
const MIX: [[f32; 3]; 3] = [
    [0.30, 0.622, 0.078],
    [0.23, 0.692, 0.078],
    [0.243_422_69, 0.204_767_45, 0.551_809_85],
];
const UNMIX: [[f32; 3]; 3] = [
    [11.031_567, -9.866_944, -0.164_623],
    [-3.254_147_3, 4.418_770_3, -0.164_623],
    [-3.658_851_4, 2.712_923, 1.945_928_2],
];

// The header stores 128 times the dequantization factors as binary16 values,
// in X, Y, B order. The three Modular planes carry Y, X and B minus Y.
const Y_SCALE: f32 = 1024.0;
const X_SCALE: f32 = 8192.0;
pub(super) const DC_WEIGHTS: [u16; 3] = [0x2400, 0x3000, 0x3000];

const SRGB_LUT_SIZE: usize = 4096;

#[inline]
fn srgb_lut() -> &'static [f32; SRGB_LUT_SIZE + 1] {
    static LUT: std::sync::OnceLock<[f32; SRGB_LUT_SIZE + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let linear = i as f32 / SRGB_LUT_SIZE as f32;
            let srgb = if linear <= 0.0031308 {
                12.92 * linear
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            srgb * 255.0
        })
    })
}

/// Fast positive cube root accurate to <= 1 ULP via bit-hack + two Halley steps.
#[inline]
fn fast_cbrt(x: f32) -> f32 {
    let u = x.to_bits();
    let mut y = f32::from_bits(u / 3 + 0x2a51_7d47);
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0f32.mul_add(y3, x));
    let y2 = y * y;
    let err = y2.mul_add(y, -x);
    y - y * err / (2.0f32.mul_add(y2 * y, x))
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline]
unsafe fn neon_cbrt4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let two = vdupq_n_f32(2.0);
    let x2 = vaddq_f32(x, x);
    let u = vreinterpretq_s32_f32(x);
    let q = vqdmulhq_s32(u, vdupq_n_s32(0x2AAA_AAAB));
    let mut y = vreinterpretq_f32_s32(vaddq_s32(q, vdupq_n_s32(0x2a51_7d47)));
    let y3 = vmulq_f32(vmulq_f32(y, y), y);
    y = vmulq_f32(y, vdivq_f32(vaddq_f32(y3, x2), vfmaq_f32(x, two, y3)));
    let y2 = vmulq_f32(y, y);
    let y3 = vmulq_f32(y2, y);
    let err = vfmaq_f32(vnegq_f32(x), y2, y);
    vsubq_f32(y, vmulq_f32(y, vdivq_f32(err, vfmaq_f32(x, two, y3))))
}

pub(super) struct Encoder {
    linearize: [f32; 256],
    root_bias: f32,
}

impl Encoder {
    pub(super) fn new() -> Self {
        let linearize = std::array::from_fn(|value| {
            let s = value as f32 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        });
        Self {
            linearize,
            root_bias: ROOT_BIAS,
        }
    }

    pub(super) fn convert(&self, r: u8, g: u8, b: u8) -> [i16; 3] {
        let [x, y, b] = self.convert_float(r, g, b);
        [
            (y * Y_SCALE).round_ties_even() as i16,
            (x * X_SCALE).round_ties_even() as i16,
            ((b - y) * Y_SCALE).round_ties_even() as i16,
        ]
    }

    #[inline]
    pub(super) fn convert_float(&self, r: u8, g: u8, b: u8) -> [f32; 3] {
        let linear = [r, g, b].map(|sample| self.linearize[usize::from(sample)]);
        let [a, b, c] = MIX.map(|row| fast_cbrt(dot(row, linear, BIAS)) - self.root_bias);
        [(a - b) * 0.5, (a + b) * 0.5, c]
    }

    /// Convert a packed RGB or RGBA pixel slice into XYB floats, using NEON 4-wide on aarch64.
    pub(super) fn convert_slice(&self, samples: &[u8], channels: usize, out: &mut [[f32; 3]]) {
        debug_assert_eq!(samples.len(), out.len() * channels);
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: aarch64 guarantees NEON is always available.
            #[allow(unsafe_code)]
            unsafe {
                self.convert_slice_neon(samples, channels, out);
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for (dst, p) in out.iter_mut().zip(samples.chunks_exact(channels)) {
                *dst = self.convert_float(p[0], p[1], p[2]);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    unsafe fn convert_slice_neon(&self, samples: &[u8], channels: usize, out: &mut [[f32; 3]]) {
        use std::arch::aarch64::*;
        let n = out.len();
        let chunks = n / 4;
        let bias = vdupq_n_f32(BIAS);
        let root_bias = vdupq_n_f32(self.root_bias);
        let half = vdupq_n_f32(0.5);
        let m00 = vdupq_n_f32(MIX[0][0]);
        let m01 = vdupq_n_f32(MIX[0][1]);
        let m02 = vdupq_n_f32(MIX[0][2]);
        let m10 = vdupq_n_f32(MIX[1][0]);
        let m11 = vdupq_n_f32(MIX[1][1]);
        let m12 = vdupq_n_f32(MIX[1][2]);
        let m20 = vdupq_n_f32(MIX[2][0]);
        let m21 = vdupq_n_f32(MIX[2][1]);
        let m22 = vdupq_n_f32(MIX[2][2]);

        let lin = &self.linearize;
        for i in 0..chunks {
            let base = i * 4;
            let s0 = base * channels;
            let s1 = s0 + channels;
            let s2 = s1 + channels;
            let s3 = s2 + channels;
            let r_arr = [
                lin[usize::from(samples[s0])],
                lin[usize::from(samples[s1])],
                lin[usize::from(samples[s2])],
                lin[usize::from(samples[s3])],
            ];
            let g_arr = [
                lin[usize::from(samples[s0 + 1])],
                lin[usize::from(samples[s1 + 1])],
                lin[usize::from(samples[s2 + 1])],
                lin[usize::from(samples[s3 + 1])],
            ];
            let b_arr = [
                lin[usize::from(samples[s0 + 2])],
                lin[usize::from(samples[s1 + 2])],
                lin[usize::from(samples[s2 + 2])],
                lin[usize::from(samples[s3 + 2])],
            ];
            let rv = vld1q_f32(r_arr.as_ptr());
            let gv = vld1q_f32(g_arr.as_ptr());
            let bv = vld1q_f32(b_arr.as_ptr());

            let l0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m02, bv), m01, gv), m00, rv);
            let l1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m12, bv), m11, gv), m10, rv);
            let l2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(bias, m22, bv), m21, gv), m20, rv);

            let a = vsubq_f32(neon_cbrt4(l0), root_bias);
            let b = vsubq_f32(neon_cbrt4(l1), root_bias);
            let c = vsubq_f32(neon_cbrt4(l2), root_bias);

            let x = vmulq_f32(vsubq_f32(a, b), half);
            let y = vmulq_f32(vaddq_f32(a, b), half);

            let mut x_out = [0.0f32; 4];
            let mut y_out = [0.0f32; 4];
            let mut b_out = [0.0f32; 4];
            vst1q_f32(x_out.as_mut_ptr(), x);
            vst1q_f32(y_out.as_mut_ptr(), y);
            vst1q_f32(b_out.as_mut_ptr(), c);
            for k in 0..4 {
                out[base + k] = [x_out[k], y_out[k], b_out[k]];
            }
        }
        for i in chunks * 4..n {
            let s = i * channels;
            out[i] = self.convert_float(samples[s], samples[s + 1], samples[s + 2]);
        }
    }
}

pub(super) fn render(y: i16, x: i16, difference: i16) -> [u8; 3] {
    let y = f32::from(y) / Y_SCALE;
    let x = f32::from(x) / X_SCALE;
    let b = f32::from(difference) / Y_SCALE + y;
    render_float([x, y, b])
}

#[inline]
fn linear_to_srgb_u8(linear: f32, lut: &[f32; SRGB_LUT_SIZE + 1]) -> u8 {
    let linear = linear.clamp(0.0, 1.0);
    if linear <= 0.0031308 {
        (linear * (12.92 * 255.0)).round_ties_even() as u8
    } else {
        let scaled = linear * SRGB_LUT_SIZE as f32;
        let idx = (scaled as usize).min(SRGB_LUT_SIZE - 1);
        let frac = scaled - idx as f32;
        let srgb = (lut[idx + 1] - lut[idx]).mul_add(frac, lut[idx]);
        srgb.round_ties_even() as u8
    }
}

#[inline]
pub(super) fn render_float_with_lut([x, y, b]: [f32; 3], lut: &[f32; SRGB_LUT_SIZE + 1]) -> [u8; 3] {
    let inverse = [y + x, y - x, b].map(|sample| {
        let root = sample + ROOT_BIAS;
        (root * root).mul_add(root, -BIAS)
    });
    UNMIX.map(|row| linear_to_srgb_u8(dot(row, inverse, 0.0), lut))
}

#[inline]
pub(super) fn render_float(xyb: [f32; 3]) -> [u8; 3] {
    render_float_with_lut(xyb, srgb_lut())
}

pub(super) fn render_slice(xyb: &[[f32; 3]], channels: usize, samples: &mut [u8]) {
    let lut = srgb_lut();
    for (pixel, &value) in samples.chunks_exact_mut(channels).zip(xyb) {
        pixel[..3].copy_from_slice(&render_float_with_lut(value, lut));
    }
}

#[inline]
fn dot(weights: [f32; 3], value: [f32; 3], offset: f32) -> f32 {
    weights[0].mul_add(
        value[0],
        weights[1].mul_add(value[1], weights[2].mul_add(value[2], offset)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_bias_matches_cbrt() {
        assert_eq!(ROOT_BIAS, f64::from(BIAS).cbrt() as f32);
    }

    #[test]
    fn fast_cbrt_matches_std_within_one_ulp() {
        let mut max_ulp = 0u32;
        for i in 0..10_000 {
            let x = BIAS + (i as f32 / 9999.0) * 1.5;
            let got = fast_cbrt(x);
            let expected = f64::from(x).cbrt() as f32;
            let ulp = got.to_bits().abs_diff(expected.to_bits());
            max_ulp = max_ulp.max(ulp);
        }
        assert!(max_ulp <= 1, "max ULP diff was {max_ulp}");
    }

    #[test]
    fn convert_slice_matches_scalar_convert_float() {
        let enc = Encoder::new();
        let samples: Vec<u8> = (0..103 * 4).map(|i| ((i * 37) % 256) as u8).collect();
        let mut out = vec![[0.0f32; 3]; 103];
        enc.convert_slice(&samples, 4, &mut out);
        for (i, p) in samples.chunks_exact(4).enumerate() {
            let expected = enc.convert_float(p[0], p[1], p[2]);
            for c in 0..3 {
                assert!(
                    (out[i][c] - expected[c]).abs() < 1e-6,
                    "pixel {i} ch {c}: got {} vs {}",
                    out[i][c],
                    expected[c]
                );
            }
        }
    }

    #[test]
    fn srgb_lut_matches_powf() {
        let lut = srgb_lut();
        let mut max_diff = 0u8;
        for i in 0..20_000 {
            let linear = i as f32 / 19_999.0;
            let exact_f = if linear <= 0.0031308 {
                12.92 * linear
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            let exact = (exact_f * 255.0).round_ties_even() as u8;
            let got = linear_to_srgb_u8(linear, lut);
            max_diff = max_diff.max(got.abs_diff(exact));
        }
        assert!(max_diff <= 1, "max sRGB diff was {max_diff}");
    }
}
