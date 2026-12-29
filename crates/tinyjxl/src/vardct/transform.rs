use super::matrix::{from_half, multiplier, Matrices};
use super::FrameOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Dct8,
    Dct16,
    Dct32,
}

impl Kind {
    pub(crate) fn read(strategy: i16) -> Option<Self> {
        match strategy {
            0 => Some(Self::Dct8),
            4 => Some(Self::Dct16),
            5 => Some(Self::Dct32),
            _ => None,
        }
    }

    pub(super) fn strategy(self) -> i16 {
        match self {
            Self::Dct8 => 0,
            Self::Dct16 => 4,
            Self::Dct32 => 5,
        }
    }

    pub(crate) fn cells(self) -> usize {
        1 << self as usize
    }

    pub(crate) fn side(self) -> usize {
        8 * self.cells()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Block {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) kind: Kind,
}

pub(crate) struct Tables {
    scale: [[f32; 4]; 3],
    scans: [Vec<usize>; 3],
    weights: [[Vec<f32>; 3]; 3],
}

impl Tables {
    pub(crate) fn new(options: FrameOptions, matrices: &Matrices) -> Self {
        let kinds = [Kind::Dct8, Kind::Dct16, Kind::Dct32];
        let scale = kinds.map(|kind| {
            std::array::from_fn(|k| {
                let phase = std::f32::consts::PI * k as f32 / kind.side() as f32;
                (phase * 0.5).cos() * phase.cos() * (phase * 2.0).cos()
            })
        });
        Self {
            scale,
            scans: kinds.map(natural_scan),
            weights: kinds.map(|kind| weights(kind, options, matrices)),
        }
    }

    pub(super) fn forward_into(&self, kind: Kind, pixels: &[f32], out: &mut [f32]) {
        match kind {
            Kind::Dct8 => forward_2d_8(pixels, out),
            Kind::Dct16 => forward_2d_16(pixels, out),
            Kind::Dct32 => forward_2d_32(pixels, out),
        }
    }

    pub(crate) fn inverse_into(&self, kind: Kind, data: &[f32], out: &mut [f32]) {
        match kind {
            Kind::Dct8 => inverse_2d_8(data, out),
            Kind::Dct16 => inverse_2d_16(data, out),
            Kind::Dct32 => inverse_2d_32(data, out),
        }
    }

    pub(crate) fn inverse(&self, kind: Kind, data: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; kind.side() * kind.side()];
        self.inverse_into(kind, data, &mut out);
        out
    }

    pub(super) fn dc_samples_into(&self, kind: Kind, data: &[f32], out: &mut [f32; 16]) {
        if kind == Kind::Dct8 {
            out[0] = data[0];
            return;
        }
        let low = kind.cells();
        let side = kind.side();
        let scale = self.scale[kind as usize];
        let mut small = [0.0f32; 16];
        for y in 0..low {
            for x in 0..low {
                small[y * low + x] = data[y * side + x] * scale[x] * scale[y];
            }
        }
        match kind {
            Kind::Dct16 => inverse_2d_2(&small[..4], &mut out[..4]),
            Kind::Dct32 => inverse_2d_4(&small[..16], &mut out[..16]),
            Kind::Dct8 => unreachable!(),
        }
    }

    pub(crate) fn set_dc(&self, kind: Kind, dc: &[f32], out: &mut [f32]) {
        let low = kind.cells();
        let side = kind.side();
        let scale = self.scale[kind as usize];
        let mut small = [0.0f32; 16];
        match kind {
            Kind::Dct8 => {
                out[0] = dc[0];
                return;
            }
            Kind::Dct16 => forward_2d_2(&dc[..4], &mut small[..4]),
            Kind::Dct32 => forward_2d_4(&dc[..16], &mut small[..16]),
        }
        for y in 0..low {
            for x in 0..low {
                out[y * side + x] = small[y * low + x] / (scale[x] * scale[y]);
            }
        }
    }

    pub(crate) fn order(&self, kind: Kind) -> &[usize] {
        &self.scans[kind as usize]
    }

    pub(crate) fn weights(&self, kind: Kind) -> &[Vec<f32>; 3] {
        &self.weights[kind as usize]
    }
}

// Fast separable Lee (1984) butterfly DCT-II / DCT-III matching JPEG XL's
// orthogonal Basis<N> normalization (1/N per 1D forward pass, sqrt(2) on k > 0).

const SQRT_2: f32 = std::f32::consts::SQRT_2;
const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

// 1 / (2 * cos(pi * (2*n + 1) / (2 * N)))
const S4: [f32; 2] = [0.541_196_1, 1.306_563];
const S8: [f32; 4] = [0.509_795_55, 0.601_344_9, 0.899_976_2, 2.562_915_6];
const S16: [f32; 8] = [
    0.502_419_3,
    0.522_498_6,
    0.566_944_06,
    0.646_821_8,
    0.788_154_6,
    1.060_677_6,
    1.722_447_2,
    5.101_148_6,
];
const S32: [f32; 16] = [
    0.500_603,
    0.505_470_93,
    0.515_447_3,
    0.531_042_6,
    0.553_103_9,
    0.582_935,
    0.622_504_1,
    0.674_808_3,
    0.744_536_3,
    0.839_349_6,
    0.972_568_2,
    1.169_439_9,
    1.484_164_6,
    2.057_781,
    3.407_608_5,
    10.190_008,
];

trait Lane: Copy {
    fn zero() -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul_scalar(self, s: f32) -> Self;
}

impl Lane for f32 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn mul_scalar(self, s: f32) -> Self {
        self * s
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[derive(Clone, Copy)]
struct F32x4([f32; 4]);

#[cfg(not(target_arch = "aarch64"))]
impl Lane for F32x4 {
    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; 4])
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
    #[inline(always)]
    fn mul_scalar(self, s: f32) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s, self.0[3] * s])
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[derive(Clone, Copy)]
struct NeonF32x4(std::arch::aarch64::float32x4_t);

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
impl Lane for NeonF32x4 {
    #[inline(always)]
    fn zero() -> Self {
        // SAFETY: aarch64 always supports NEON.
        unsafe { Self(std::arch::aarch64::vdupq_n_f32(0.0)) }
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        unsafe { Self(std::arch::aarch64::vaddq_f32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        unsafe { Self(std::arch::aarch64::vsubq_f32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mul_scalar(self, s: f32) -> Self {
        unsafe { Self(std::arch::aarch64::vmulq_n_f32(self.0, s)) }
    }
}

#[inline(always)]
fn dct_ii_2<T: Lane>(x: [T; 2]) -> [T; 2] {
    [x[0].add(x[1]), x[0].sub(x[1]).mul_scalar(FRAC_1_SQRT_2)]
}

#[inline(always)]
fn dct_ii_4<T: Lane>(x: [T; 4]) -> [T; 4] {
    let e = dct_ii_2([x[0].add(x[3]), x[1].add(x[2])]);
    let o = dct_ii_2([
        x[0].sub(x[3]).mul_scalar(S4[0]),
        x[1].sub(x[2]).mul_scalar(S4[1]),
    ]);
    [e[0], o[0].add(o[1]), e[1], o[1]]
}

#[inline(always)]
fn dct_ii_8<T: Lane>(x: [T; 8]) -> [T; 8] {
    let e = dct_ii_4([
        x[0].add(x[7]),
        x[1].add(x[6]),
        x[2].add(x[5]),
        x[3].add(x[4]),
    ]);
    let o = dct_ii_4([
        x[0].sub(x[7]).mul_scalar(S8[0]),
        x[1].sub(x[6]).mul_scalar(S8[1]),
        x[2].sub(x[5]).mul_scalar(S8[2]),
        x[3].sub(x[4]).mul_scalar(S8[3]),
    ]);
    [
        e[0],
        o[0].add(o[1]),
        e[1],
        o[1].add(o[2]),
        e[2],
        o[2].add(o[3]),
        e[3],
        o[3],
    ]
}

#[inline(always)]
fn dct_ii_16<T: Lane>(x: &[T; 16]) -> [T; 16] {
    let mut a = [T::zero(); 8];
    let mut b = [T::zero(); 8];
    for n in 0..8 {
        a[n] = x[n].add(x[15 - n]);
        b[n] = x[n].sub(x[15 - n]).mul_scalar(S16[n]);
    }
    let e = dct_ii_8(a);
    let o = dct_ii_8(b);
    let mut out = [T::zero(); 16];
    for m in 0..7 {
        out[2 * m] = e[m];
        out[2 * m + 1] = o[m].add(o[m + 1]);
    }
    out[14] = e[7];
    out[15] = o[7];
    out
}

#[inline(always)]
fn dct_ii_32<T: Lane>(x: &[T; 32]) -> [T; 32] {
    let mut a = [T::zero(); 16];
    let mut b = [T::zero(); 16];
    for n in 0..16 {
        a[n] = x[n].add(x[31 - n]);
        b[n] = x[n].sub(x[31 - n]).mul_scalar(S32[n]);
    }
    let e = dct_ii_16(&a);
    let o = dct_ii_16(&b);
    let mut out = [T::zero(); 32];
    for m in 0..15 {
        out[2 * m] = e[m];
        out[2 * m + 1] = o[m].add(o[m + 1]);
    }
    out[30] = e[15];
    out[31] = o[15];
    out
}

#[inline(always)]
fn dct_iii_2<T: Lane>(y: [T; 2]) -> [T; 2] {
    let t = y[1].mul_scalar(FRAC_1_SQRT_2);
    [y[0].add(t), y[0].sub(t)]
}

#[inline(always)]
fn dct_iii_4<T: Lane>(y: [T; 4]) -> [T; 4] {
    let e = dct_iii_2([y[0], y[2]]);
    let o = dct_iii_2([y[1], y[1].add(y[3])]);
    let d0 = o[0].mul_scalar(S4[0]);
    let d1 = o[1].mul_scalar(S4[1]);
    [e[0].add(d0), e[1].add(d1), e[1].sub(d1), e[0].sub(d0)]
}

#[inline(always)]
fn dct_iii_8<T: Lane>(y: [T; 8]) -> [T; 8] {
    let e = dct_iii_4([y[0], y[2], y[4], y[6]]);
    let o = dct_iii_4([y[1], y[1].add(y[3]), y[3].add(y[5]), y[5].add(y[7])]);
    let d0 = o[0].mul_scalar(S8[0]);
    let d1 = o[1].mul_scalar(S8[1]);
    let d2 = o[2].mul_scalar(S8[2]);
    let d3 = o[3].mul_scalar(S8[3]);
    [
        e[0].add(d0),
        e[1].add(d1),
        e[2].add(d2),
        e[3].add(d3),
        e[3].sub(d3),
        e[2].sub(d2),
        e[1].sub(d1),
        e[0].sub(d0),
    ]
}

#[inline(always)]
fn dct_iii_16<T: Lane>(y: &[T; 16]) -> [T; 16] {
    let mut a = [T::zero(); 8];
    let mut b = [T::zero(); 8];
    for m in 0..8 {
        a[m] = y[2 * m];
    }
    b[0] = y[1];
    for m in 1..8 {
        b[m] = y[2 * m - 1].add(y[2 * m + 1]);
    }
    let e = dct_iii_8(a);
    let o = dct_iii_8(b);
    let mut out = [T::zero(); 16];
    for n in 0..8 {
        let d = o[n].mul_scalar(S16[n]);
        out[n] = e[n].add(d);
        out[15 - n] = e[n].sub(d);
    }
    out
}

#[inline(always)]
fn dct_iii_32<T: Lane>(y: &[T; 32]) -> [T; 32] {
    let mut a = [T::zero(); 16];
    let mut b = [T::zero(); 16];
    for m in 0..16 {
        a[m] = y[2 * m];
    }
    b[0] = y[1];
    for m in 1..16 {
        b[m] = y[2 * m - 1].add(y[2 * m + 1]);
    }
    let e = dct_iii_16(&a);
    let o = dct_iii_16(&b);
    let mut out = [T::zero(); 32];
    for n in 0..16 {
        let d = o[n].mul_scalar(S32[n]);
        out[n] = e[n].add(d);
        out[31 - n] = e[n].sub(d);
    }
    out
}

#[inline(always)]
fn scale_forward_1d<const N: usize, T: Lane>(v: &mut [T; N]) {
    let inv_n = 1.0 / N as f32;
    let ac_scale = SQRT_2 * inv_n;
    v[0] = v[0].mul_scalar(inv_n);
    for item in &mut v[1..] {
        *item = item.mul_scalar(ac_scale);
    }
}

#[inline(always)]
fn prescale_inverse_1d<const N: usize, T: Lane>(v: &mut [T; N]) {
    for item in &mut v[1..] {
        *item = item.mul_scalar(SQRT_2);
    }
}

fn forward_2d_2(pixels: &[f32], out: &mut [f32]) {
    let mut h = [[0.0f32; 2]; 2];
    for y in 0..2 {
        let mut r = dct_ii_2([pixels[y * 2], pixels[y * 2 + 1]]);
        scale_forward_1d(&mut r);
        h[y] = r;
    }
    for u in 0..2 {
        let mut c = dct_ii_2([h[0][u], h[1][u]]);
        scale_forward_1d(&mut c);
        out[u * 2] = c[0];
        out[u * 2 + 1] = c[1];
    }
}

fn inverse_2d_2(data: &[f32], out: &mut [f32]) {
    let mut v = [[0.0f32; 2]; 2];
    for u in 0..2 {
        let mut col = [data[u * 2], data[u * 2 + 1]];
        prescale_inverse_1d(&mut col);
        v[u] = dct_iii_2(col);
    }
    for y in 0..2 {
        let mut row = [v[0][y], v[1][y]];
        prescale_inverse_1d(&mut row);
        let p = dct_iii_2(row);
        out[y * 2] = p[0];
        out[y * 2 + 1] = p[1];
    }
}

fn forward_2d_4(pixels: &[f32], out: &mut [f32]) {
    let mut h = [[0.0f32; 4]; 4];
    for y in 0..4 {
        let mut r = dct_ii_4([
            pixels[y * 4],
            pixels[y * 4 + 1],
            pixels[y * 4 + 2],
            pixels[y * 4 + 3],
        ]);
        scale_forward_1d(&mut r);
        h[y] = r;
    }
    for u in 0..4 {
        let mut c = dct_ii_4([h[0][u], h[1][u], h[2][u], h[3][u]]);
        scale_forward_1d(&mut c);
        out[u * 4..u * 4 + 4].copy_from_slice(&c);
    }
}

fn inverse_2d_4(data: &[f32], out: &mut [f32]) {
    let mut v = [[0.0f32; 4]; 4];
    for u in 0..4 {
        let mut col = [
            data[u * 4],
            data[u * 4 + 1],
            data[u * 4 + 2],
            data[u * 4 + 3],
        ];
        prescale_inverse_1d(&mut col);
        v[u] = dct_iii_4(col);
    }
    for y in 0..4 {
        let mut row = [v[0][y], v[1][y], v[2][y], v[3][y]];
        prescale_inverse_1d(&mut row);
        let p = dct_iii_4(row);
        out[y * 4..y * 4 + 4].copy_from_slice(&p);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn transpose_square_neon<const N: usize>(src: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert!(src.len() >= N * N && dst.len() >= N * N && N % 4 == 0);
    for r in (0..N).step_by(4) {
        for c in (0..N).step_by(4) {
            let r0 = vld1q_f32(src.as_ptr().add(r * N + c));
            let r1 = vld1q_f32(src.as_ptr().add((r + 1) * N + c));
            let r2 = vld1q_f32(src.as_ptr().add((r + 2) * N + c));
            let r3 = vld1q_f32(src.as_ptr().add((r + 3) * N + c));
            let t0 = vtrn1q_f32(r0, r1);
            let t1 = vtrn2q_f32(r0, r1);
            let t2 = vtrn1q_f32(r2, r3);
            let t3 = vtrn2q_f32(r2, r3);
            let o0 = vreinterpretq_f32_f64(vzip1q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let o1 = vreinterpretq_f32_f64(vzip1q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));
            let o2 = vreinterpretq_f32_f64(vzip2q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let o3 = vreinterpretq_f32_f64(vzip2q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));
            vst1q_f32(dst.as_mut_ptr().add(c * N + r), o0);
            vst1q_f32(dst.as_mut_ptr().add((c + 1) * N + r), o1);
            vst1q_f32(dst.as_mut_ptr().add((c + 2) * N + r), o2);
            vst1q_f32(dst.as_mut_ptr().add((c + 3) * N + r), o3);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn transpose_square_scalar<const N: usize>(src: &[f32], dst: &mut [f32]) {
    for r in 0..N {
        for c in 0..N {
            dst[c * N + r] = src[r * N + c];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn load_lane4(ptr: *const f32) -> NeonF32x4 {
    NeonF32x4(std::arch::aarch64::vld1q_f32(ptr))
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn store_lane4(ptr: *mut f32, val: NeonF32x4) {
    std::arch::aarch64::vst1q_f32(ptr, val.0);
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
fn forward_2d_neon<const N: usize>(
    pixels: &[f32],
    out: &mut [f32],
    dct1d: impl Fn(&[NeonF32x4; N]) -> [NeonF32x4; N],
) {
    assert!(pixels.len() >= N * N && out.len() >= N * N);
    let mut tmp = [0.0f32; 1024];
    let mut tmp_t = [0.0f32; 1024];
    // SAFETY: pixels and out lengths >= N * N verified above; tmp/tmp_t have 1024 >= N * N (N <= 32).
    unsafe {
        // Pass 1: 1D vertical DCT on 4 columns at a time -> tmp[v * N + x].
        for x_blk in (0..N).step_by(4) {
            let mut col = [NeonF32x4::zero(); N];
            for y in 0..N {
                col[y] = load_lane4(pixels.as_ptr().add(y * N + x_blk));
            }
            let mut res = dct1d(&col);
            scale_forward_1d(&mut res);
            for v in 0..N {
                store_lane4(tmp.as_mut_ptr().add(v * N + x_blk), res[v]);
            }
        }
        // Transpose tmp[v][x] -> tmp_t[x][v].
        transpose_square_neon::<N>(&tmp[..N * N], &mut tmp_t[..N * N]);
        // Pass 2: 1D horizontal DCT on 4 vertical frequencies at a time -> out[u * N + v].
        for v_blk in (0..N).step_by(4) {
            let mut row = [NeonF32x4::zero(); N];
            for x in 0..N {
                row[x] = load_lane4(tmp_t.as_ptr().add(x * N + v_blk));
            }
            let mut res = dct1d(&row);
            scale_forward_1d(&mut res);
            for u in 0..N {
                store_lane4(out.as_mut_ptr().add(u * N + v_blk), res[u]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
fn inverse_2d_neon<const N: usize>(
    data: &[f32],
    out: &mut [f32],
    idct1d: impl Fn(&[NeonF32x4; N]) -> [NeonF32x4; N],
) {
    assert!(data.len() >= N * N && out.len() >= N * N);
    let mut tmp = [0.0f32; 1024];
    let mut tmp_t = [0.0f32; 1024];
    // SAFETY: data and out lengths >= N * N verified above; tmp/tmp_t have 1024 >= N * N (N <= 32).
    unsafe {
        // Pass 1: 1D horizontal IDCT on 4 vertical frequencies at a time -> tmp[x * N + v].
        for v_blk in (0..N).step_by(4) {
            let mut col = [NeonF32x4::zero(); N];
            for u in 0..N {
                col[u] = load_lane4(data.as_ptr().add(u * N + v_blk));
            }
            prescale_inverse_1d(&mut col);
            let res = idct1d(&col);
            for x in 0..N {
                store_lane4(tmp.as_mut_ptr().add(x * N + v_blk), res[x]);
            }
        }
        // Transpose tmp[x][v] -> tmp_t[v][x].
        transpose_square_neon::<N>(&tmp[..N * N], &mut tmp_t[..N * N]);
        // Pass 2: 1D vertical IDCT on 4 spatial columns at a time -> out[y * N + x].
        for x_blk in (0..N).step_by(4) {
            let mut row = [NeonF32x4::zero(); N];
            for v in 0..N {
                row[v] = load_lane4(tmp_t.as_ptr().add(v * N + x_blk));
            }
            prescale_inverse_1d(&mut row);
            let res = idct1d(&row);
            for y in 0..N {
                store_lane4(out.as_mut_ptr().add(y * N + x_blk), res[y]);
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn forward_2d_scalar4<const N: usize>(
    pixels: &[f32],
    out: &mut [f32],
    dct1d: impl Fn(&[F32x4; N]) -> [F32x4; N],
) {
    let mut tmp = [0.0f32; 1024];
    let mut tmp_t = [0.0f32; 1024];
    for x_blk in (0..N).step_by(4) {
        let mut col = [F32x4::zero(); N];
        for y in 0..N {
            let s = &pixels[y * N + x_blk..y * N + x_blk + 4];
            col[y] = F32x4([s[0], s[1], s[2], s[3]]);
        }
        let mut res = dct1d(&col);
        scale_forward_1d(&mut res);
        for v in 0..N {
            tmp[v * N + x_blk..v * N + x_blk + 4].copy_from_slice(&res[v].0);
        }
    }
    transpose_square_scalar::<N>(&tmp[..N * N], &mut tmp_t[..N * N]);
    for v_blk in (0..N).step_by(4) {
        let mut row = [F32x4::zero(); N];
        for x in 0..N {
            let s = &tmp_t[x * N + v_blk..x * N + v_blk + 4];
            row[x] = F32x4([s[0], s[1], s[2], s[3]]);
        }
        let mut res = dct1d(&row);
        scale_forward_1d(&mut res);
        for u in 0..N {
            out[u * N + v_blk..u * N + v_blk + 4].copy_from_slice(&res[u].0);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn inverse_2d_scalar4<const N: usize>(
    data: &[f32],
    out: &mut [f32],
    idct1d: impl Fn(&[F32x4; N]) -> [F32x4; N],
) {
    let mut tmp = [0.0f32; 1024];
    let mut tmp_t = [0.0f32; 1024];
    for v_blk in (0..N).step_by(4) {
        let mut col = [F32x4::zero(); N];
        for u in 0..N {
            let s = &data[u * N + v_blk..u * N + v_blk + 4];
            col[u] = F32x4([s[0], s[1], s[2], s[3]]);
        }
        prescale_inverse_1d(&mut col);
        let res = idct1d(&col);
        for x in 0..N {
            tmp[x * N + v_blk..x * N + v_blk + 4].copy_from_slice(&res[x].0);
        }
    }
    transpose_square_scalar::<N>(&tmp[..N * N], &mut tmp_t[..N * N]);
    for x_blk in (0..N).step_by(4) {
        let mut row = [F32x4::zero(); N];
        for v in 0..N {
            let s = &tmp_t[v * N + x_blk..v * N + x_blk + 4];
            row[v] = F32x4([s[0], s[1], s[2], s[3]]);
        }
        prescale_inverse_1d(&mut row);
        let res = idct1d(&row);
        for y in 0..N {
            out[y * N + x_blk..y * N + x_blk + 4].copy_from_slice(&res[y].0);
        }
    }
}

fn forward_2d_8(pixels: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        forward_2d_neon::<8>(pixels, out, |x| dct_ii_8(*x));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_2d_scalar4::<8>(pixels, out, |x| dct_ii_8(*x));
    }
}

fn inverse_2d_8(data: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        inverse_2d_neon::<8>(data, out, |y| dct_iii_8(*y));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        inverse_2d_scalar4::<8>(data, out, |y| dct_iii_8(*y));
    }
}

fn forward_2d_16(pixels: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        forward_2d_neon::<16>(pixels, out, dct_ii_16);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_2d_scalar4::<16>(pixels, out, dct_ii_16);
    }
}

fn inverse_2d_16(data: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        inverse_2d_neon::<16>(data, out, dct_iii_16);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        inverse_2d_scalar4::<16>(data, out, dct_iii_16);
    }
}

fn forward_2d_32(pixels: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        forward_2d_neon::<32>(pixels, out, dct_ii_32);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_2d_scalar4::<32>(pixels, out, dct_ii_32);
    }
}

fn inverse_2d_32(data: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        inverse_2d_neon::<32>(data, out, dct_iii_32);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        inverse_2d_scalar4::<32>(data, out, dct_iii_32);
    }
}

fn natural_scan(kind: Kind) -> Vec<usize> {
    let side = kind.side();
    let low = kind.cells();
    let mut order = Vec::with_capacity(side * side);
    for y in 0..low {
        for x in 0..low {
            order.push(y * side + x);
        }
    }
    for diagonal in 0..(2 * side - 1) {
        for i in diagonal.saturating_sub(side - 1)..=diagonal.min(side - 1) {
            let j = diagonal - i;
            let (x, y) = if diagonal % 2 == 0 { (i, j) } else { (j, i) };
            if x >= low || y >= low {
                order.push(y * side + x);
            }
        }
    }
    order
}

pub(super) fn default_bands(kind: Kind) -> [&'static [f32]; 3] {
    // ISO/IEC 18181-1 library quantization bands for the square DCTs.
    match kind {
        Kind::Dct8 => [
            &[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0],
            &[560.0, 0.0, -0.3, -0.3, -0.3, -0.3],
            &[512.0, -2.0, -1.0, 0.0, -1.0, -2.0],
        ],
        Kind::Dct16 => [
            &[
                8996.873,
                -1.300_077_7,
                -0.494_245_3,
                -0.439_093_77,
                -0.635_010_2,
                -0.901_772_6,
                -1.616_21,
            ],
            &[
                3191.4836,
                -0.674_245_83,
                -0.807_458_16,
                -0.449_258_4,
                -0.358_654_4,
                -0.313_223_9,
                -0.376_150_25,
            ],
            &[
                1157.504,
                -2.053_142_3,
                -1.4,
                -0.506_871_3,
                -0.427_087_3,
                -1.485_683_4,
                -4.920_914_2,
            ],
        ],
        Kind::Dct32 => [
            &[
                15718.408,
                -1.025,
                -0.98,
                -0.9012,
                -0.4,
                -0.488_193_96,
                -0.421_064,
                -0.27,
            ],
            &[
                7305.7637,
                -0.804_195_8,
                -0.763_303_64,
                -0.556_603_8,
                -0.497_853_04,
                -0.436_995_92,
                -0.401_808_68,
                -0.273_216_84,
            ],
            &[
                3803.5317,
                -3.060_733_6,
                -2.041_327,
                -2.023_565,
                -0.549_538_97,
                -0.4,
                -0.4,
                -0.3,
            ],
        ],
    }
}

fn weights(kind: Kind, options: FrameOptions, matrices: &Matrices) -> [Vec<f32>; 3] {
    let bands = default_bands(kind);
    let side = kind.side();
    let chroma = [options.chroma[0], 2, options.chroma[1]];
    std::array::from_fn(|c| {
        let mut table = if let Some(bands) = matrices.for_kind(kind) {
            let mut values: Vec<_> = bands[c].iter().copied().map(from_half).collect();
            values[0] *= 64.0;
            values
        } else {
            bands[c].to_vec()
        };
        for i in 1..table.len() {
            table[i] = table[i - 1] * multiplier(table[i]);
        }
        let color = 1.25f32.powi(i32::from(chroma[c]) - 2);
        let scale =
            (table.len() - 1) as f32 / ((side - 1) as f32 * (std::f32::consts::SQRT_2 + 1e-6));
        (0..side * side)
            .map(|k| {
                let radius = ((k / side).pow(2) as f32 + (k % side).pow(2) as f32).sqrt() * scale;
                if table.len() == 1 {
                    return color * table[0];
                }
                let i = (radius as usize).min(table.len() - 2);
                let fraction = radius - i as f32;
                color * table[i] * (table[i + 1] / table[i]).powf(fraction)
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ReferenceBasis<const N: usize>([[f32; N]; N]);

    impl<const N: usize> ReferenceBasis<N> {
        fn new() -> Self {
            Self(std::array::from_fn(|k| {
                std::array::from_fn(|x| {
                    if k == 0 {
                        1.0
                    } else {
                        let phase = (2 * x + 1) * k;
                        SQRT_2 * (std::f32::consts::PI * phase as f32 / (2 * N) as f32).cos()
                    }
                })
            }))
        }

        fn forward(&self, pixels: &[f32]) -> Vec<f32> {
            let mut horizontal = [[0.0; N]; N];
            for (pixel, out) in pixels.chunks_exact(N).zip(&mut horizontal) {
                for (u, value) in out.iter_mut().enumerate() {
                    *value =
                        pixel.iter().zip(self.0[u]).map(|(a, b)| a * b).sum::<f32>() / N as f32;
                }
            }
            let mut coefficients = Vec::with_capacity(N * N);
            for u in 0..N {
                let column = horizontal.map(|row| row[u]);
                for weights in &self.0 {
                    coefficients.push(
                        column.iter().zip(weights).map(|(a, b)| a * b).sum::<f32>() / N as f32,
                    );
                }
            }
            coefficients
        }

        fn inverse(&self, data: &[f32]) -> Vec<f32> {
            let mut vertical = [[0.0; N]; N];
            for (u, line) in vertical.iter_mut().enumerate() {
                for (y, value) in line.iter_mut().enumerate() {
                    *value = (0..N).map(|v| data[u * N + v] * self.0[v][y]).sum();
                }
            }
            (0..N * N)
                .map(|index| {
                    let (y, x) = (index / N, index % N);
                    (0..N).map(|u| vertical[u][y] * self.0[u][x]).sum()
                })
                .collect()
        }
    }

    fn test_signal(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = (i as f32 * 0.731 + 1.1).sin() * 0.6 + ((i * 29) % 17) as f32 * 0.05 - 0.3;
                x
            })
            .collect()
    }

    fn check_transform<const N: usize>(
        fwd: impl Fn(&[f32], &mut [f32]),
        inv: impl Fn(&[f32], &mut [f32]),
    ) {
        let reference = ReferenceBasis::<N>::new();
        let input = test_signal(N * N);
        let ref_fwd = reference.forward(&input);
        let mut fast_fwd = vec![0.0; N * N];
        fwd(&input, &mut fast_fwd);
        let max_fwd_err = ref_fwd
            .iter()
            .zip(&fast_fwd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_fwd_err < 1e-4,
            "N={N} forward max abs diff {max_fwd_err} >= 1e-4"
        );

        let ref_inv = reference.inverse(&ref_fwd);
        let mut fast_inv = vec![0.0; N * N];
        inv(&ref_fwd, &mut fast_inv);
        let max_inv_err = ref_inv
            .iter()
            .zip(&fast_inv)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_inv_err < 1e-4,
            "N={N} inverse max abs diff {max_inv_err} >= 1e-4"
        );

        let max_rt_err = input
            .iter()
            .zip(&fast_inv)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_rt_err < 1e-4,
            "N={N} round-trip max abs diff {max_rt_err} >= 1e-4"
        );
    }

    #[test]
    fn fast_dct_matches_reference_basis() {
        check_transform::<2>(forward_2d_2, inverse_2d_2);
        check_transform::<4>(forward_2d_4, inverse_2d_4);
        check_transform::<8>(forward_2d_8, inverse_2d_8);
        check_transform::<16>(forward_2d_16, inverse_2d_16);
        check_transform::<32>(forward_2d_32, inverse_2d_32);
    }
}
