//! Square integer transforms for 8- and 10-bit AV1 intra residuals.

#[path = "adst.rs"]
mod adst;

const COSINE: [i32; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

const COSINE_F32: [f32; 65] = [
    1.0,
    0.999_698_8,
    0.998_795_45,
    0.997_290_5,
    0.995_184_7,
    0.992_479_5,
    0.989_176_5,
    0.985_277_65,
    0.980_785_3,
    0.975_702_1,
    0.970_031_26,
    0.963_776_05,
    0.956_940_35,
    0.949_528_16,
    0.941_544_06,
    0.932_992_8,
    0.923_879_5,
    0.914_209_8,
    0.903_989_3,
    0.893_224_3,
    0.881_921_23,
    0.870_087,
    0.857_728_6,
    0.844_853_6,
    0.831_469_6,
    0.817_584_8,
    0.803_207_5,
    0.788_346_4,
    0.773_010_43,
    0.757_208_8,
    0.740_951_1,
    0.724_247_1,
    0.707_106_77,
    0.689_540_5,
    0.671_558_9,
    0.653_172_85,
    0.634_393_3,
    0.615_231_6,
    0.595_699_3,
    0.575_808_2,
    0.555_570_24,
    0.534_997_64,
    0.514_102_76,
    0.492_898_2,
    0.471_396_74,
    0.449_611_34,
    0.427_555_08,
    0.405_241_3,
    0.382_683_43,
    0.359_895_02,
    0.336_889_86,
    0.313_681_75,
    0.290_284_66,
    0.266_712_75,
    0.242_980_18,
    0.219_101_24,
    0.195_090_32,
    0.170_961_89,
    0.146_730_47,
    0.122_410_68,
    0.098_017_14,
    0.073_564_56,
    0.049_067_676,
    0.024_541_229,
    0.0,
];

#[inline(always)]
const fn cosine_f32(angle: i32) -> f32 {
    let mut phase = (angle & 255) as usize;
    if phase > 128 {
        phase = 256 - phase;
    }
    if phase > 64 {
        -COSINE_F32[128 - phase]
    } else {
        COSINE_F32[phase]
    }
}

const fn cosine(angle: i32) -> i32 {
    let mut phase = (angle & 255) as usize;
    if phase > 128 {
        phase = 256 - phase;
    }
    if phase > 64 {
        -COSINE[128 - phase]
    } else {
        COSINE[phase]
    }
}

const fn forward_scale<const SIDE: usize>() -> f32 {
    match SIDE {
        8 => 2.0,
        16 => 1.0,
        _ => 0.25,
    }
}

const fn forward_column_shift<const SIDE: usize>() -> u32 {
    match SIDE {
        8 => 13,
        16 => 14,
        _ => 16, // 32×32 uses a different residual scaling.
    }
}

const fn basis<const SIDE: usize>() -> [[i32; SIDE]; SIDE] {
    let mut weights = [[2896; SIDE]; SIDE];
    let mut k = 1;
    while k < SIDE {
        let mut x = 0;
        while x < SIDE {
            weights[k][x] = cosine(((2 * x + 1) * k * (64 / SIDE)) as i32);
            x += 1;
        }
        k += 1;
    }
    weights
}

pub(super) fn forward<const SIDE: usize, const COUNT: usize>(
    samples: [i32; COUNT],
    ten_bit: bool,
) -> [i32; COUNT] {
    let first = samples[0];
    if samples[COUNT - 1] == first && samples[1..].iter().all(|&value| value == first) {
        let mut result = [0; COUNT];
        result[0] = forward_constant_dc::<SIDE>(first);
        return result;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        #[allow(unsafe_code)]
        unsafe {
            neon::forward_dct_exact::<SIDE, COUNT>(samples, ten_bit)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_dct_exact_scalar::<SIDE, COUNT>(samples, ten_bit)
    }
}

pub(super) fn forward_constant_dc<const SIDE: usize>(sample: i32) -> i32 {
    let dc_sum = 2896 * SIDE as i32;
    let row = shift(sample * dc_sum, 10);
    let column = i64::from(row) * i64::from(dc_sum);
    let bits = forward_column_shift::<SIDE>();
    ((column + (1 << (bits - 1))) >> bits) as i32
}

pub(super) fn forward_repeated_edge<const SIDE: usize>(
    edge: &[i32; SIDE],
    center: i32,
) -> [i32; SIDE] {
    let centered: [i32; SIDE] = std::array::from_fn(|i| edge[i] - center);
    let sums = dct_1d_exact_i32::<SIDE>(&centered);
    let scale = 2896 * SIDE as i64;
    let bits = match SIDE {
        8 => 23,
        16 => 24,
        _ => 26,
    };
    sums.map(|sum| ((i64::from(sum) * scale + (1 << (bits - 1))) >> bits) as i32)
}

#[inline(always)]
fn dct8_exact_i32(x: &[i32; 8]) -> [i32; 8] {
    let p0 = x[0] + x[7];
    let p1 = x[1] + x[6];
    let p2 = x[2] + x[5];
    let p3 = x[3] + x[4];
    let m0 = x[0] - x[7];
    let m1 = x[1] - x[6];
    let m2 = x[2] - x[5];
    let m3 = x[3] - x[4];

    let s03 = p0 - p3;
    let s12 = p1 - p2;
    [
        2896 * (p0 + p1 + p2 + p3),
        4017 * m0 + 3406 * m1 + 2276 * m2 + 799 * m3,
        3784 * s03 + 1567 * s12,
        3406 * m0 - 799 * m1 - 4017 * m2 - 2276 * m3,
        2896 * (p0 - p1 - p2 + p3),
        2276 * m0 - 4017 * m1 + 799 * m2 + 3406 * m3,
        1567 * s03 - 3784 * s12,
        799 * m0 - 2276 * m1 + 3406 * m2 - 4017 * m3,
    ]
}

#[inline(always)]
fn dct16_exact_i32(x: &[i32; 16]) -> [i32; 16] {
    const B16: [[i32; 16]; 16] = basis::<16>();
    let p: [i32; 8] = std::array::from_fn(|i| x[i] + x[15 - i]);
    let m: [i32; 8] = std::array::from_fn(|i| x[i] - x[15 - i]);
    let even = dct8_exact_i32(&p);
    let mut out = [0i32; 16];
    for j in 0..8 {
        out[2 * j] = even[j];
        let w = &B16[2 * j + 1];
        out[2 * j + 1] = m[0] * w[0]
            + m[1] * w[1]
            + m[2] * w[2]
            + m[3] * w[3]
            + m[4] * w[4]
            + m[5] * w[5]
            + m[6] * w[6]
            + m[7] * w[7];
    }
    out
}

#[inline(always)]
fn dct32_exact_i32(x: &[i32; 32]) -> [i32; 32] {
    const B32: [[i32; 32]; 32] = basis::<32>();
    let p: [i32; 16] = std::array::from_fn(|i| x[i] + x[31 - i]);
    let m: [i32; 16] = std::array::from_fn(|i| x[i] - x[31 - i]);
    let even = dct16_exact_i32(&p);
    let mut out = [0i32; 32];
    for j in 0..16 {
        out[2 * j] = even[j];
        let w = &B32[2 * j + 1];
        let mut sum = 0i32;
        for i in 0..16 {
            sum += m[i] * w[i];
        }
        out[2 * j + 1] = sum;
    }
    out
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn dct32_exact_i64(x: &[i32; 32]) -> [i64; 32] {
    const B32: [[i32; 32]; 32] = basis::<32>();
    let p: [i64; 16] = std::array::from_fn(|i| i64::from(x[i]) + i64::from(x[31 - i]));
    let m: [i64; 16] = std::array::from_fn(|i| i64::from(x[i]) - i64::from(x[31 - i]));
    let mut out = [0i64; 32];
    for j in 0..16 {
        let we = &B32[2 * j];
        let wo = &B32[2 * j + 1];
        let mut se = 0i64;
        let mut so = 0i64;
        for i in 0..16 {
            se += p[i] * i64::from(we[i]);
            so += m[i] * i64::from(wo[i]);
        }
        out[2 * j] = se;
        out[2 * j + 1] = so;
    }
    out
}

fn dct_1d_exact_i32<const SIDE: usize>(x: &[i32; SIDE]) -> [i32; SIDE] {
    let mut out = [0i32; SIDE];
    match SIDE {
        8 => out.copy_from_slice(&dct8_exact_i32(x.as_slice().try_into().unwrap())),
        16 => out.copy_from_slice(&dct16_exact_i32(x.as_slice().try_into().unwrap())),
        32 => out.copy_from_slice(&dct32_exact_i32(x.as_slice().try_into().unwrap())),
        _ => unreachable!(),
    }
    out
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn forward_dct_exact_scalar<const SIDE: usize, const COUNT: usize>(
    samples: [i32; COUNT],
    ten_bit: bool,
) -> [i32; COUNT] {
    let mut columns = [[0i32; SIDE]; SIDE];
    for (y, row) in samples.chunks_exact(SIDE).enumerate() {
        let input: &[i32; SIDE] = row.try_into().unwrap();
        let line = dct_1d_exact_i32::<SIDE>(input);
        for k in 0..SIDE {
            columns[k][y] = shift(line[k], 10);
        }
    }
    let col_shift = forward_column_shift::<SIDE>();
    let mut result = [0i32; COUNT];
    for (x, col) in columns.iter().enumerate() {
        if ten_bit && SIDE == 32 {
            let line = dct32_exact_i64(col.as_slice().try_into().unwrap());
            for k in 0..SIDE {
                result[k * SIDE + x] = ((line[k] + (1i64 << (col_shift - 1))) >> col_shift) as i32;
            }
        } else {
            let line = dct_1d_exact_i32::<SIDE>(col);
            for k in 0..SIDE {
                result[k * SIDE + x] = shift(line[k], col_shift);
            }
        }
    }
    result
}

const fn shift(value: i32, bits: u32) -> i32 {
    (value + (1 << (bits - 1))) >> bits
}

const fn butterfly(values: &mut [i32], a: usize, b: usize, angle: usize, flip: bool) {
    let x = values[a];
    let y = values[b];
    let cos = cosine(angle as i32);
    let sin = cosine(angle as i32 - 64);
    values[a] = shift(x * cos - y * sin, 12);
    values[b] = shift(x * sin + y * cos, 12);
    if flip {
        values.swap(a, b);
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn hadamard_f32(values: &mut [f32], a: usize, b: usize) {
    let x = values[a];
    let y = values[b];
    values[a] = x + y;
    values[b] = x - y;
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn butterfly_f32_t(values: &mut [f32], a: usize, b: usize, angle: usize, flip: bool) {
    let x = values[a];
    let y = values[b];
    let cos = cosine_f32(angle as i32);
    let sin = cosine_f32(angle as i32 - 64);
    if flip {
        values[a] = x * sin + y * cos;
        values[b] = x * cos - y * sin;
    } else {
        values[a] = x * cos + y * sin;
        values[b] = y * cos - x * sin;
    }
}

#[inline(always)]
fn reversed(value: usize, bits: u32) -> usize {
    value.reverse_bits() >> (usize::BITS - bits)
}

/// Exact transpose of `inverse_line` (in f32, unscaled by 4096), O(N log N) forward 1D DCT.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn forward_line_f32<const SIDE: usize>(input: &[f32; SIDE]) -> [f32; SIDE] {
    let mut values = *input;
    if SIDE == 32 {
        for i in 0..16 {
            hadamard_f32(&mut values, i, 31 - i);
        }
        for i in 0..4 {
            butterfly_f32_t(&mut values, 27 - i, 20 + i, 32, true);
        }
    }
    if SIDE >= 16 {
        for i in 0..8 {
            hadamard_f32(&mut values, i, 15 - i);
        }
    }
    if SIDE == 32 {
        for j in 0..4 {
            hadamard_f32(&mut values, 16 + j, 23 - j);
            hadamard_f32(&mut values, 31 - j, 24 + j);
        }
    }
    if SIDE >= 16 {
        butterfly_f32_t(&mut values, 13, 10, 32, true);
        butterfly_f32_t(&mut values, 12, 11, 32, true);
    }
    for i in 0..4 {
        hadamard_f32(&mut values, i, 7 - i);
    }
    if SIDE == 32 {
        for i in 0..4 {
            butterfly_f32_t(&mut values, 29 - i, 18 + i, 48 + 64 * (i >> 1), true);
        }
    }
    if SIDE >= 16 {
        for j in 0..2 {
            hadamard_f32(&mut values, 8 + j, 11 - j);
            hadamard_f32(&mut values, 15 - j, 12 + j);
        }
    }
    hadamard_f32(&mut values, 0, 3);
    hadamard_f32(&mut values, 1, 2);
    butterfly_f32_t(&mut values, 6, 5, 32, true);
    if SIDE == 32 {
        for i in 0..4 {
            for j in 0..2 {
                let (a, b) = (16 + 4 * i + j, 19 + 4 * i - j);
                if i & 1 == 0 {
                    hadamard_f32(&mut values, a, b);
                } else {
                    hadamard_f32(&mut values, b, a);
                }
            }
        }
    }
    if SIDE >= 16 {
        butterfly_f32_t(&mut values, 14, 9, 48, true);
        butterfly_f32_t(&mut values, 13, 10, 112, true);
    }
    butterfly_f32_t(&mut values, 0, 1, 32, true);
    butterfly_f32_t(&mut values, 2, 3, 48, false);
    hadamard_f32(&mut values, 4, 5);
    hadamard_f32(&mut values, 7, 6);
    if SIDE == 32 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly_f32_t(
                    &mut values,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + 64 * j + 32 * (1 - i),
                    true,
                );
            }
        }
    }
    if SIDE >= 16 {
        for i in 0..4 {
            let a = 8 + 2 * i;
            hadamard_f32(&mut values, a + (i & 1), a + 1 - (i & 1));
        }
    }
    butterfly_f32_t(&mut values, 4, 7, 56, false);
    butterfly_f32_t(&mut values, 5, 6, 24, false);
    if SIDE == 32 {
        for i in 0..8 {
            let a = 16 + 2 * i;
            hadamard_f32(&mut values, a + (i & 1), a + 1 - (i & 1));
        }
    }
    if SIDE >= 16 {
        for (i, angle) in [60, 28, 44, 12].into_iter().enumerate() {
            butterfly_f32_t(&mut values, 8 + i, 15 - i, angle, false);
        }
    }
    if SIDE == 32 {
        for i in 0..8 {
            butterfly_f32_t(
                &mut values,
                16 + i,
                31 - i,
                6 + 8 * reversed(7 - i, 3),
                false,
            );
        }
    }
    let log2 = SIDE.ilog2();
    std::array::from_fn(|i| values[reversed(i, log2)])
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn forward_2d_scalar<const SIDE: usize, const COUNT: usize>(
    samples: [i32; COUNT],
    [horizontal, vertical]: [bool; 2],
) -> [i32; COUNT] {
    let mut columns = [[0.0f32; SIDE]; SIDE];
    for (y, row) in samples.chunks_exact(SIDE).enumerate() {
        let input: [f32; SIDE] = std::array::from_fn(|x| row[x] as f32);
        let line = if horizontal {
            adst::forward_line_f32::<SIDE>(&input)
        } else {
            forward_line_f32::<SIDE>(&input)
        };
        for x in 0..SIDE {
            columns[x][y] = line[x];
        }
    }
    let scale = forward_scale::<SIDE>();
    let mut output = [0; COUNT];
    for (x, column) in columns.iter().enumerate() {
        let line = if vertical {
            adst::forward_line_f32::<SIDE>(column)
        } else {
            forward_line_f32::<SIDE>(column)
        };
        for y in 0..SIDE {
            output[y * SIDE + x] = (line[y] * scale + 0.5).floor() as i32;
        }
    }
    output
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn inverse_line<const SIDE: usize>(input: [i32; SIDE], limit: i32) -> [i32; SIDE] {
    let hadamard = |values: &mut [i32], a: usize, b: usize| {
        let x = values[a];
        let y = values[b];
        values[a] = (x + y).clamp(-limit, limit - 1);
        values[b] = (x - y).clamp(-limit, limit - 1);
    };
    // AV1 inverse DCT uses a bit-reversed input and interleaves the
    // butterfly stages of each power-of-two group.
    let mut values: [i32; SIDE] = std::array::from_fn(|i| input[reversed(i, SIDE.ilog2())]);
    if SIDE == 32 {
        for i in 0..8 {
            butterfly(
                &mut values,
                16 + i,
                31 - i,
                6 + 8 * reversed(7 - i, 3),
                false,
            );
        }
    }
    if SIDE >= 16 {
        for (i, angle) in [60, 28, 44, 12].into_iter().enumerate() {
            butterfly(&mut values, 8 + i, 15 - i, angle, false);
        }
    }
    if SIDE == 32 {
        for i in 0..8 {
            let a = 16 + 2 * i;
            hadamard(&mut values, a + (i & 1), a + 1 - (i & 1));
        }
    }
    butterfly(&mut values, 4, 7, 56, false);
    butterfly(&mut values, 5, 6, 24, false);
    if SIDE >= 16 {
        for i in 0..4 {
            let a = 8 + 2 * i;
            hadamard(&mut values, a + (i & 1), a + 1 - (i & 1));
        }
    }
    if SIDE == 32 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    &mut values,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + 64 * j + 32 * (1 - i),
                    true,
                );
            }
        }
    }
    butterfly(&mut values, 0, 1, 32, true);
    butterfly(&mut values, 2, 3, 48, false);
    hadamard(&mut values, 4, 5);
    hadamard(&mut values, 7, 6);
    if SIDE >= 16 {
        butterfly(&mut values, 14, 9, 48, true);
        butterfly(&mut values, 13, 10, 112, true);
    }
    if SIDE == 32 {
        for i in 0..4 {
            for j in 0..2 {
                let (a, b) = (16 + 4 * i + j, 19 + 4 * i - j);
                if i & 1 == 0 {
                    hadamard(&mut values, a, b);
                } else {
                    hadamard(&mut values, b, a);
                }
            }
        }
    }
    hadamard(&mut values, 0, 3);
    hadamard(&mut values, 1, 2);
    butterfly(&mut values, 6, 5, 32, true);
    if SIDE >= 16 {
        for j in 0..2 {
            hadamard(&mut values, 8 + j, 11 - j);
            hadamard(&mut values, 15 - j, 12 + j);
        }
    }
    if SIDE == 32 {
        for i in 0..4 {
            butterfly(&mut values, 29 - i, 18 + i, 48 + 64 * (i >> 1), true);
        }
    }
    for i in 0..4 {
        hadamard(&mut values, i, 7 - i);
    }
    if SIDE >= 16 {
        butterfly(&mut values, 13, 10, 32, true);
        butterfly(&mut values, 12, 11, 32, true);
    }
    if SIDE == 32 {
        for j in 0..4 {
            hadamard(&mut values, 16 + j, 23 - j);
            hadamard(&mut values, 31 - j, 24 + j);
        }
    }
    if SIDE >= 16 {
        for i in 0..8 {
            hadamard(&mut values, i, 15 - i);
        }
    }
    if SIDE == 32 {
        for i in 0..4 {
            butterfly(&mut values, 27 - i, 20 + i, 32, true);
        }
        for i in 0..16 {
            hadamard(&mut values, i, 31 - i);
        }
    }
    values
}

/// Forward transform for chroma modes whose decoder transform includes ADST.
pub(super) fn forward_mixed<const SIDE: usize, const COUNT: usize>(
    samples: [i32; COUNT],
    axes: [bool; 2],
) -> [i32; COUNT] {
    debug_assert!(matches!(SIDE, 8 | 16));
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        #[allow(unsafe_code)]
        unsafe {
            neon::forward_2d::<SIDE, COUNT>(samples, axes)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        forward_2d_scalar::<SIDE, COUNT>(samples, axes)
    }
}

pub(super) fn inverse_dc<const SIDE: usize>(dc: i32, ten_bit: bool) -> i32 {
    // With only DC, each pass has one nonzero rotation followed by copies and clipping.
    let row_limit = if ten_bit { 131072 } else { 32768 };
    let row_shift = if SIDE == 8 { 1 } else { 2 };
    let row = shift(dc * COSINE[32], 12).clamp(-row_limit, row_limit - 1);
    let column = shift(shift(row, row_shift) * COSINE[32], 12).clamp(-32768, 32767);
    shift(column, 4)
}

pub(super) fn inverse<const SIDE: usize, const COUNT: usize>(
    coefficients: [i32; COUNT],
    ten_bit: bool,
) -> [i32; COUNT] {
    inverse_mixed::<SIDE, COUNT>(coefficients, ten_bit, [false; 2])
}

pub(super) fn inverse_mixed<const SIDE: usize, const COUNT: usize>(
    coefficients: [i32; COUNT],
    ten_bit: bool,
    axes: [bool; 2],
) -> [i32; COUNT] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        #[allow(unsafe_code)]
        unsafe {
            neon::inverse_2d::<SIDE, COUNT>(coefficients, ten_bit, axes)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        inverse_mixed_scalar::<SIDE, COUNT>(coefficients, ten_bit, axes)
    }
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn inverse_mixed_scalar<const SIDE: usize, const COUNT: usize>(
    coefficients: [i32; COUNT],
    ten_bit: bool,
    [horizontal, vertical]: [bool; 2],
) -> [i32; COUNT] {
    let row_limit = if ten_bit { 131072 } else { 32768 };
    let row_shift = if SIDE == 8 { 1 } else { 2 };
    let mut rows = [[0; SIDE]; SIDE];
    for (row, coeffs) in rows.iter_mut().zip(coefficients.chunks_exact(SIDE)) {
        if coeffs.iter().any(|&value| value != 0) {
            let coeffs = coeffs.try_into().unwrap();
            let values = if horizontal {
                adst::inverse_line::<SIDE>(coeffs, row_limit)
            } else {
                inverse_line::<SIDE>(coeffs, row_limit)
            };
            *row = values.map(|value| shift(value, row_shift));
        }
    }
    let mut output = [0; COUNT];
    for x in 0..SIDE {
        let values = std::array::from_fn(|y| rows[y][x]);
        let column = if vertical {
            adst::inverse_line::<SIDE>(values, 32768)
        } else {
            inverse_line::<SIDE>(values, 32768)
        };
        for y in 0..SIDE {
            output[y * SIDE + x] = shift(column[y], 4);
        }
    }
    output
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use super::{adst, basis, cosine, cosine_f32, forward_scale, reversed};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn transpose4x4_f32(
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
    unsafe fn transpose4x4_s32(
        r0: int32x4_t,
        r1: int32x4_t,
        r2: int32x4_t,
        r3: int32x4_t,
    ) -> [int32x4_t; 4] {
        let t0 = vtrn1q_s32(r0, r1);
        let t1 = vtrn2q_s32(r0, r1);
        let t2 = vtrn1q_s32(r2, r3);
        let t3 = vtrn2q_s32(r2, r3);
        let c0 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c1 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        let c2 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c3 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        [c0, c1, c2, c3]
    }

    #[inline(always)]
    unsafe fn hadamard_f32x4(v: &mut [float32x4_t], a: usize, b: usize) {
        let x = v[a];
        let y = v[b];
        v[a] = vaddq_f32(x, y);
        v[b] = vsubq_f32(x, y);
    }

    #[inline(always)]
    unsafe fn butterfly_f32x4_t(
        v: &mut [float32x4_t],
        a: usize,
        b: usize,
        angle: usize,
        flip: bool,
    ) {
        let x = v[a];
        let y = v[b];
        let c = vdupq_n_f32(cosine_f32(angle as i32));
        let s = vdupq_n_f32(cosine_f32(angle as i32 - 64));
        if flip {
            v[a] = vfmaq_f32(vmulq_f32(x, s), y, c);
            v[b] = vfmsq_f32(vmulq_f32(x, c), y, s);
        } else {
            v[a] = vfmaq_f32(vmulq_f32(x, c), y, s);
            v[b] = vfmsq_f32(vmulq_f32(y, c), x, s);
        }
    }

    #[inline(always)]
    unsafe fn fdct_4cols<const SIDE: usize>(input: &[float32x4_t; SIDE]) -> [float32x4_t; SIDE] {
        let mut v = *input;
        if SIDE == 32 {
            for i in 0..16 {
                hadamard_f32x4(&mut v, i, 31 - i);
            }
            for i in 0..4 {
                butterfly_f32x4_t(&mut v, 27 - i, 20 + i, 32, true);
            }
        }
        if SIDE >= 16 {
            for i in 0..8 {
                hadamard_f32x4(&mut v, i, 15 - i);
            }
        }
        if SIDE == 32 {
            for j in 0..4 {
                hadamard_f32x4(&mut v, 16 + j, 23 - j);
                hadamard_f32x4(&mut v, 31 - j, 24 + j);
            }
        }
        if SIDE >= 16 {
            butterfly_f32x4_t(&mut v, 13, 10, 32, true);
            butterfly_f32x4_t(&mut v, 12, 11, 32, true);
        }
        for i in 0..4 {
            hadamard_f32x4(&mut v, i, 7 - i);
        }
        if SIDE == 32 {
            for i in 0..4 {
                butterfly_f32x4_t(&mut v, 29 - i, 18 + i, 48 + 64 * (i >> 1), true);
            }
        }
        if SIDE >= 16 {
            for j in 0..2 {
                hadamard_f32x4(&mut v, 8 + j, 11 - j);
                hadamard_f32x4(&mut v, 15 - j, 12 + j);
            }
        }
        hadamard_f32x4(&mut v, 0, 3);
        hadamard_f32x4(&mut v, 1, 2);
        butterfly_f32x4_t(&mut v, 6, 5, 32, true);
        if SIDE == 32 {
            for i in 0..4 {
                for j in 0..2 {
                    let (a, b) = (16 + 4 * i + j, 19 + 4 * i - j);
                    if i & 1 == 0 {
                        hadamard_f32x4(&mut v, a, b);
                    } else {
                        hadamard_f32x4(&mut v, b, a);
                    }
                }
            }
        }
        if SIDE >= 16 {
            butterfly_f32x4_t(&mut v, 14, 9, 48, true);
            butterfly_f32x4_t(&mut v, 13, 10, 112, true);
        }
        butterfly_f32x4_t(&mut v, 0, 1, 32, true);
        butterfly_f32x4_t(&mut v, 2, 3, 48, false);
        hadamard_f32x4(&mut v, 4, 5);
        hadamard_f32x4(&mut v, 7, 6);
        if SIDE == 32 {
            for i in 0..2 {
                for j in 0..2 {
                    butterfly_f32x4_t(
                        &mut v,
                        30 - 4 * i - j,
                        17 + 4 * i + j,
                        24 + 64 * j + 32 * (1 - i),
                        true,
                    );
                }
            }
        }
        if SIDE >= 16 {
            for i in 0..4 {
                let a = 8 + 2 * i;
                hadamard_f32x4(&mut v, a + (i & 1), a + 1 - (i & 1));
            }
        }
        butterfly_f32x4_t(&mut v, 4, 7, 56, false);
        butterfly_f32x4_t(&mut v, 5, 6, 24, false);
        if SIDE == 32 {
            for i in 0..8 {
                let a = 16 + 2 * i;
                hadamard_f32x4(&mut v, a + (i & 1), a + 1 - (i & 1));
            }
        }
        if SIDE >= 16 {
            for (i, angle) in [60, 28, 44, 12].into_iter().enumerate() {
                butterfly_f32x4_t(&mut v, 8 + i, 15 - i, angle, false);
            }
        }
        if SIDE == 32 {
            for i in 0..8 {
                butterfly_f32x4_t(
                    &mut v,
                    16 + i,
                    31 - i,
                    6 + 8 * reversed(7 - i, 3),
                    false,
                );
            }
        }
        let log2 = SIDE.ilog2();
        let mut out = [vdupq_n_f32(0.0); SIDE];
        for i in 0..SIDE {
            out[i] = v[reversed(i, log2)];
        }
        out
    }

    #[inline(always)]
    unsafe fn dct8_exact_4cols(x: &[int32x4_t; 8]) -> [int32x4_t; 8] {
        let p0 = vaddq_s32(x[0], x[7]);
        let p1 = vaddq_s32(x[1], x[6]);
        let p2 = vaddq_s32(x[2], x[5]);
        let p3 = vaddq_s32(x[3], x[4]);
        let m0 = vsubq_s32(x[0], x[7]);
        let m1 = vsubq_s32(x[1], x[6]);
        let m2 = vsubq_s32(x[2], x[5]);
        let m3 = vsubq_s32(x[3], x[4]);

        let c2896 = vdupq_n_s32(2896);
        let c3784 = vdupq_n_s32(3784);
        let c1567 = vdupq_n_s32(1567);
        let c4017 = vdupq_n_s32(4017);
        let c3406 = vdupq_n_s32(3406);
        let c2276 = vdupq_n_s32(2276);
        let c799 = vdupq_n_s32(799);

        let p03 = vaddq_s32(p0, p3);
        let p12 = vaddq_s32(p1, p2);
        let s03 = vsubq_s32(p0, p3);
        let s12 = vsubq_s32(p1, p2);

        let y0 = vmulq_s32(vaddq_s32(p03, p12), c2896);
        let y4 = vmulq_s32(vsubq_s32(p03, p12), c2896);
        let y2 = vmlaq_s32(vmulq_s32(s03, c3784), s12, c1567);
        let y6 = vmlsq_s32(vmulq_s32(s03, c1567), s12, c3784);

        let y1 = vmlaq_s32(
            vmlaq_s32(vmlaq_s32(vmulq_s32(m0, c4017), m1, c3406), m2, c2276),
            m3,
            c799,
        );
        let y3 = vmlsq_s32(
            vmlsq_s32(vmlsq_s32(vmulq_s32(m0, c3406), m1, c799), m2, c4017),
            m3,
            c2276,
        );
        let y5 = vmlaq_s32(
            vmlaq_s32(vmlsq_s32(vmulq_s32(m0, c2276), m1, c4017), m2, c799),
            m3,
            c3406,
        );
        let y7 = vmlsq_s32(
            vmlaq_s32(vmlsq_s32(vmulq_s32(m0, c799), m1, c2276), m2, c3406),
            m3,
            c4017,
        );
        [y0, y1, y2, y3, y4, y5, y6, y7]
    }

    #[inline(always)]
    unsafe fn dct16_exact_4cols(x: &[int32x4_t; 16]) -> [int32x4_t; 16] {
        const B16: [[i32; 16]; 16] = basis::<16>();
        let zero = vdupq_n_s32(0);
        let mut p = [zero; 8];
        let mut m = [zero; 8];
        for i in 0..8 {
            p[i] = vaddq_s32(x[i], x[15 - i]);
            m[i] = vsubq_s32(x[i], x[15 - i]);
        }
        let even = dct8_exact_4cols(&p);
        let mut out = [zero; 16];
        for j in 0..8 {
            out[2 * j] = even[j];
            let w = &B16[2 * j + 1];
            let mut acc = vmulq_s32(m[0], vdupq_n_s32(w[0]));
            acc = vmlaq_s32(acc, m[1], vdupq_n_s32(w[1]));
            acc = vmlaq_s32(acc, m[2], vdupq_n_s32(w[2]));
            acc = vmlaq_s32(acc, m[3], vdupq_n_s32(w[3]));
            acc = vmlaq_s32(acc, m[4], vdupq_n_s32(w[4]));
            acc = vmlaq_s32(acc, m[5], vdupq_n_s32(w[5]));
            acc = vmlaq_s32(acc, m[6], vdupq_n_s32(w[6]));
            acc = vmlaq_s32(acc, m[7], vdupq_n_s32(w[7]));
            out[2 * j + 1] = acc;
        }
        out
    }

    #[inline(always)]
    unsafe fn dct32_exact_4cols(x: &[int32x4_t; 32]) -> [int32x4_t; 32] {
        const B32: [[i32; 32]; 32] = basis::<32>();
        let zero = vdupq_n_s32(0);
        let mut p = [zero; 16];
        let mut m = [zero; 16];
        for i in 0..16 {
            p[i] = vaddq_s32(x[i], x[31 - i]);
            m[i] = vsubq_s32(x[i], x[31 - i]);
        }
        let even = dct16_exact_4cols(&p);
        let mut out = [zero; 32];
        for j in 0..16 {
            out[2 * j] = even[j];
            let w = &B32[2 * j + 1];
            let mut acc = vmulq_s32(m[0], vdupq_n_s32(w[0]));
            for i in 1..16 {
                acc = vmlaq_s32(acc, m[i], vdupq_n_s32(w[i]));
            }
            out[2 * j + 1] = acc;
        }
        out
    }

    #[inline(always)]
    unsafe fn dct32_exact_4cols_i64_shift16(x: &[int32x4_t; 32]) -> [int32x4_t; 32] {
        const B32: [[i32; 32]; 32] = basis::<32>();
        let zero = vdupq_n_s32(0);
        let half = vdupq_n_s64(1i64 << 15);
        let mut p = [zero; 16];
        let mut m = [zero; 16];
        for i in 0..16 {
            p[i] = vaddq_s32(x[i], x[31 - i]);
            m[i] = vsubq_s32(x[i], x[31 - i]);
        }
        let mut out = [zero; 32];
        for k in 0..32 {
            let src = if k & 1 == 0 { &p } else { &m };
            let w = &B32[k];
            let mut lo = half;
            let mut hi = half;
            for i in 0..16 {
                let wv = vdup_n_s32(w[i]);
                lo = vmlal_s32(lo, vget_low_s32(src[i]), wv);
                hi = vmlal_s32(hi, vget_high_s32(src[i]), wv);
            }
            out[k] = vcombine_s32(vshrn_n_s64::<16>(lo), vshrn_n_s64::<16>(hi));
        }
        out
    }

    pub(super) unsafe fn forward_dct_exact<const SIDE: usize, const COUNT: usize>(
        samples: [i32; COUNT],
        ten_bit: bool,
    ) -> [i32; COUNT] {
        let mut temp = [0i32; COUNT];
        let src_ptr = samples.as_ptr();
        let tmp_ptr = temp.as_mut_ptr();
        let zero = vdupq_n_s32(0);
        let bias10 = vdupq_n_s32(512);

        // Pass 1: transform 4 rows at a time, rounding right by 10 bits.
        for y_base in (0..SIDE).step_by(4) {
            let mut cols = [zero; SIDE];
            for x_base in (0..SIDE).step_by(4) {
                let r0 = vld1q_s32(src_ptr.add(y_base * SIDE + x_base));
                let r1 = vld1q_s32(src_ptr.add((y_base + 1) * SIDE + x_base));
                let r2 = vld1q_s32(src_ptr.add((y_base + 2) * SIDE + x_base));
                let r3 = vld1q_s32(src_ptr.add((y_base + 3) * SIDE + x_base));
                let t = transpose4x4_s32(r0, r1, r2, r3);
                cols[x_base] = t[0];
                cols[x_base + 1] = t[1];
                cols[x_base + 2] = t[2];
                cols[x_base + 3] = t[3];
            }
            let mut out = [zero; SIDE];
            match SIDE {
                8 => {
                    let res = dct8_exact_4cols(cols.as_slice().try_into().unwrap());
                    out.copy_from_slice(&res);
                }
                16 => {
                    let res = dct16_exact_4cols(cols.as_slice().try_into().unwrap());
                    out.copy_from_slice(&res);
                }
                32 => {
                    let res = dct32_exact_4cols(cols.as_slice().try_into().unwrap());
                    out.copy_from_slice(&res);
                }
                _ => unreachable!(),
            }
            for v in &mut out {
                *v = vshrq_n_s32::<10>(vaddq_s32(*v, bias10));
            }
            for x_base in (0..SIDE).step_by(4) {
                let t = transpose4x4_s32(
                    out[x_base],
                    out[x_base + 1],
                    out[x_base + 2],
                    out[x_base + 3],
                );
                vst1q_s32(tmp_ptr.add(y_base * SIDE + x_base), t[0]);
                vst1q_s32(tmp_ptr.add((y_base + 1) * SIDE + x_base), t[1]);
                vst1q_s32(tmp_ptr.add((y_base + 2) * SIDE + x_base), t[2]);
                vst1q_s32(tmp_ptr.add((y_base + 3) * SIDE + x_base), t[3]);
            }
        }

        // Pass 2: transform 4 columns at a time (already contiguous in memory).
        let mut result = [0i32; COUNT];
        let out_ptr = result.as_mut_ptr();
        for x_base in (0..SIDE).step_by(4) {
            let mut col = [zero; SIDE];
            for y in 0..SIDE {
                col[y] = vld1q_s32(tmp_ptr.add(y * SIDE + x_base));
            }
            match SIDE {
                8 => {
                    let res = dct8_exact_4cols(col.as_slice().try_into().unwrap());
                    let bias = vdupq_n_s32(1 << 12);
                    for y in 0..8 {
                        vst1q_s32(
                            out_ptr.add(y * 8 + x_base),
                            vshrq_n_s32::<13>(vaddq_s32(res[y], bias)),
                        );
                    }
                }
                16 => {
                    let res = dct16_exact_4cols(col.as_slice().try_into().unwrap());
                    let bias = vdupq_n_s32(1 << 13);
                    for y in 0..16 {
                        vst1q_s32(
                            out_ptr.add(y * 16 + x_base),
                            vshrq_n_s32::<14>(vaddq_s32(res[y], bias)),
                        );
                    }
                }
                32 => {
                    if ten_bit {
                        let res = dct32_exact_4cols_i64_shift16(col.as_slice().try_into().unwrap());
                        for y in 0..32 {
                            vst1q_s32(out_ptr.add(y * 32 + x_base), res[y]);
                        }
                    } else {
                        let res = dct32_exact_4cols(col.as_slice().try_into().unwrap());
                        let bias = vdupq_n_s32(1 << 15);
                        for y in 0..32 {
                            vst1q_s32(
                                out_ptr.add(y * 32 + x_base),
                                vshrq_n_s32::<16>(vaddq_s32(res[y], bias)),
                            );
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        result
    }

    pub(super) unsafe fn forward_2d<const SIDE: usize, const COUNT: usize>(
        samples: [i32; COUNT],
        [horizontal, vertical]: [bool; 2],
    ) -> [i32; COUNT] {
        // Intermediate buffer stores row-pass output in row-major order:
        // temp[y * SIDE + x] = row_transform(row y)[x].
        let mut temp = [0.0f32; COUNT];
        let src_ptr = samples.as_ptr();
        let tmp_ptr = temp.as_mut_ptr();
        let zero = vdupq_n_f32(0.0);

        // Pass 1: transform 4 rows at a time.
        for y_base in (0..SIDE).step_by(4) {
            let mut cols = [zero; SIDE];
            for x_base in (0..SIDE).step_by(4) {
                let r0 = vcvtq_f32_s32(vld1q_s32(src_ptr.add(y_base * SIDE + x_base)));
                let r1 = vcvtq_f32_s32(vld1q_s32(src_ptr.add((y_base + 1) * SIDE + x_base)));
                let r2 = vcvtq_f32_s32(vld1q_s32(src_ptr.add((y_base + 2) * SIDE + x_base)));
                let r3 = vcvtq_f32_s32(vld1q_s32(src_ptr.add((y_base + 3) * SIDE + x_base)));
                let t = transpose4x4_f32(r0, r1, r2, r3);
                cols[x_base] = t[0];
                cols[x_base + 1] = t[1];
                cols[x_base + 2] = t[2];
                cols[x_base + 3] = t[3];
            }
            let out = if horizontal {
                adst::neon::forward_4cols::<SIDE>(&cols)
            } else {
                fdct_4cols::<SIDE>(&cols)
            };
            for x_base in (0..SIDE).step_by(4) {
                let t = transpose4x4_f32(
                    out[x_base],
                    out[x_base + 1],
                    out[x_base + 2],
                    out[x_base + 3],
                );
                vst1q_f32(tmp_ptr.add(y_base * SIDE + x_base), t[0]);
                vst1q_f32(tmp_ptr.add((y_base + 1) * SIDE + x_base), t[1]);
                vst1q_f32(tmp_ptr.add((y_base + 2) * SIDE + x_base), t[2]);
                vst1q_f32(tmp_ptr.add((y_base + 3) * SIDE + x_base), t[3]);
            }
        }

        // Pass 2: transform 4 columns at a time (already contiguous in memory, no transpose needed!).
        let scale = vdupq_n_f32(forward_scale::<SIDE>());
        let half = vdupq_n_f32(0.5);
        let mut result = [0i32; COUNT];
        let out_ptr = result.as_mut_ptr();
        for x_base in (0..SIDE).step_by(4) {
            let mut col = [zero; SIDE];
            for y in 0..SIDE {
                col[y] = vld1q_f32(tmp_ptr.add(y * SIDE + x_base));
            }
            let out = if vertical {
                adst::neon::forward_4cols::<SIDE>(&col)
            } else {
                fdct_4cols::<SIDE>(&col)
            };
            for y in 0..SIDE {
                let rounded = vcvtq_s32_f32(vrndmq_f32(vfmaq_f32(half, out[y], scale)));
                vst1q_s32(out_ptr.add(y * SIDE + x_base), rounded);
            }
        }
        result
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
    unsafe fn butterfly_i32x4(
        v: &mut [int32x4_t],
        a: usize,
        b: usize,
        angle: usize,
        flip: bool,
    ) {
        let x = v[a];
        let y = v[b];
        let c = vdupq_n_s32(cosine(angle as i32));
        let s = vdupq_n_s32(cosine(angle as i32 - 64));
        let bias = vdupq_n_s32(2048);
        let na = vshrq_n_s32::<12>(vaddq_s32(vmlsq_s32(vmulq_s32(x, c), y, s), bias));
        let nb = vshrq_n_s32::<12>(vaddq_s32(vmlaq_s32(vmulq_s32(x, s), y, c), bias));
        if flip {
            v[a] = nb;
            v[b] = na;
        } else {
            v[a] = na;
            v[b] = nb;
        }
    }

    /// 100% bit-exact 4-wide NEON AV1 inverse DCT.
    #[inline(always)]
    unsafe fn idct_4cols<const SIDE: usize>(
        input: &[int32x4_t; SIDE],
        limit: i32,
    ) -> [int32x4_t; SIDE] {
        let min_v = vdupq_n_s32(-limit);
        let max_v = vdupq_n_s32(limit - 1);
        let log2 = SIDE.ilog2();
        let mut v = [vdupq_n_s32(0); SIDE];
        for i in 0..SIDE {
            v[i] = input[reversed(i, log2)];
        }
        if SIDE == 32 {
            for i in 0..8 {
                butterfly_i32x4(
                    &mut v,
                    16 + i,
                    31 - i,
                    6 + 8 * reversed(7 - i, 3),
                    false,
                );
            }
        }
        if SIDE >= 16 {
            for (i, angle) in [60, 28, 44, 12].into_iter().enumerate() {
                butterfly_i32x4(&mut v, 8 + i, 15 - i, angle, false);
            }
        }
        if SIDE == 32 {
            for i in 0..8 {
                let a = 16 + 2 * i;
                hadamard_i32x4(&mut v, a + (i & 1), a + 1 - (i & 1), min_v, max_v);
            }
        }
        butterfly_i32x4(&mut v, 4, 7, 56, false);
        butterfly_i32x4(&mut v, 5, 6, 24, false);
        if SIDE >= 16 {
            for i in 0..4 {
                let a = 8 + 2 * i;
                hadamard_i32x4(&mut v, a + (i & 1), a + 1 - (i & 1), min_v, max_v);
            }
        }
        if SIDE == 32 {
            for i in 0..2 {
                for j in 0..2 {
                    butterfly_i32x4(
                        &mut v,
                        30 - 4 * i - j,
                        17 + 4 * i + j,
                        24 + 64 * j + 32 * (1 - i),
                        true,
                    );
                }
            }
        }
        butterfly_i32x4(&mut v, 0, 1, 32, true);
        butterfly_i32x4(&mut v, 2, 3, 48, false);
        hadamard_i32x4(&mut v, 4, 5, min_v, max_v);
        hadamard_i32x4(&mut v, 7, 6, min_v, max_v);
        if SIDE >= 16 {
            butterfly_i32x4(&mut v, 14, 9, 48, true);
            butterfly_i32x4(&mut v, 13, 10, 112, true);
        }
        if SIDE == 32 {
            for i in 0..4 {
                for j in 0..2 {
                    let (a, b) = (16 + 4 * i + j, 19 + 4 * i - j);
                    if i & 1 == 0 {
                        hadamard_i32x4(&mut v, a, b, min_v, max_v);
                    } else {
                        hadamard_i32x4(&mut v, b, a, min_v, max_v);
                    }
                }
            }
        }
        hadamard_i32x4(&mut v, 0, 3, min_v, max_v);
        hadamard_i32x4(&mut v, 1, 2, min_v, max_v);
        butterfly_i32x4(&mut v, 6, 5, 32, true);
        if SIDE >= 16 {
            for j in 0..2 {
                hadamard_i32x4(&mut v, 8 + j, 11 - j, min_v, max_v);
                hadamard_i32x4(&mut v, 15 - j, 12 + j, min_v, max_v);
            }
        }
        if SIDE == 32 {
            for i in 0..4 {
                butterfly_i32x4(&mut v, 29 - i, 18 + i, 48 + 64 * (i >> 1), true);
            }
        }
        for i in 0..4 {
            hadamard_i32x4(&mut v, i, 7 - i, min_v, max_v);
        }
        if SIDE >= 16 {
            butterfly_i32x4(&mut v, 13, 10, 32, true);
            butterfly_i32x4(&mut v, 12, 11, 32, true);
        }
        if SIDE == 32 {
            for j in 0..4 {
                hadamard_i32x4(&mut v, 16 + j, 23 - j, min_v, max_v);
                hadamard_i32x4(&mut v, 31 - j, 24 + j, min_v, max_v);
            }
        }
        if SIDE >= 16 {
            for i in 0..8 {
                hadamard_i32x4(&mut v, i, 15 - i, min_v, max_v);
            }
        }
        if SIDE == 32 {
            for i in 0..4 {
                butterfly_i32x4(&mut v, 27 - i, 20 + i, 32, true);
            }
            for i in 0..16 {
                hadamard_i32x4(&mut v, i, 31 - i, min_v, max_v);
            }
        }
        v
    }

    pub(super) unsafe fn inverse_2d<const SIDE: usize, const COUNT: usize>(
        coefficients: [i32; COUNT],
        ten_bit: bool,
        [horizontal, vertical]: [bool; 2],
    ) -> [i32; COUNT] {
        let row_limit = if ten_bit { 131072 } else { 32768 };
        let mut rows = [0i32; COUNT];
        let src_ptr = coefficients.as_ptr();
        let row_ptr = rows.as_mut_ptr();
        let zero = vdupq_n_s32(0);

        for y_base in (0..SIDE).step_by(4) {
            // Skip 4-row strip if all 4 rows are zero.
            let mut any_nonzero = zero;
            for r in 0..4 {
                let mut x = 0;
                while x < SIDE {
                    any_nonzero = vorrq_s32(any_nonzero, vld1q_s32(src_ptr.add((y_base + r) * SIDE + x)));
                    x += 4;
                }
            }
            if vmaxvq_u32(vreinterpretq_u32_s32(any_nonzero)) == 0 {
                continue;
            }
            let mut cols = [zero; SIDE];
            for x_base in (0..SIDE).step_by(4) {
                let r0 = vld1q_s32(src_ptr.add(y_base * SIDE + x_base));
                let r1 = vld1q_s32(src_ptr.add((y_base + 1) * SIDE + x_base));
                let r2 = vld1q_s32(src_ptr.add((y_base + 2) * SIDE + x_base));
                let r3 = vld1q_s32(src_ptr.add((y_base + 3) * SIDE + x_base));
                let t = transpose4x4_s32(r0, r1, r2, r3);
                cols[x_base] = t[0];
                cols[x_base + 1] = t[1];
                cols[x_base + 2] = t[2];
                cols[x_base + 3] = t[3];
            }
            let mut out = if horizontal {
                adst::neon::inverse_4cols::<SIDE>(&cols, row_limit)
            } else {
                idct_4cols::<SIDE>(&cols, row_limit)
            };
            if SIDE == 8 {
                let bias = vdupq_n_s32(1);
                for v in &mut out {
                    *v = vshrq_n_s32::<1>(vaddq_s32(*v, bias));
                }
            } else {
                let bias = vdupq_n_s32(2);
                for v in &mut out {
                    *v = vshrq_n_s32::<2>(vaddq_s32(*v, bias));
                }
            }
            for x_base in (0..SIDE).step_by(4) {
                let t = transpose4x4_s32(
                    out[x_base],
                    out[x_base + 1],
                    out[x_base + 2],
                    out[x_base + 3],
                );
                vst1q_s32(row_ptr.add(y_base * SIDE + x_base), t[0]);
                vst1q_s32(row_ptr.add((y_base + 1) * SIDE + x_base), t[1]);
                vst1q_s32(row_ptr.add((y_base + 2) * SIDE + x_base), t[2]);
                vst1q_s32(row_ptr.add((y_base + 3) * SIDE + x_base), t[3]);
            }
        }

        let mut output = [0i32; COUNT];
        let out_ptr = output.as_mut_ptr();
        let bias4 = vdupq_n_s32(8);
        for x_base in (0..SIDE).step_by(4) {
            let mut col = [zero; SIDE];
            for y in 0..SIDE {
                col[y] = vld1q_s32(row_ptr.add(y * SIDE + x_base));
            }
            let out = if vertical {
                adst::neon::inverse_4cols::<SIDE>(&col, 32768)
            } else {
                idct_4cols::<SIDE>(&col, 32768)
            };
            for y in 0..SIDE {
                vst1q_s32(out_ptr.add(y * SIDE + x_base), vshrq_n_s32::<4>(vaddq_s32(out[y], bias4)));
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ref_basis<const SIDE: usize>() -> [[i32; SIDE]; SIDE] {
        let mut weights = [[2896; SIDE]; SIDE];
        let mut k = 1;
        while k < SIDE {
            let mut x = 0;
            while x < SIDE {
                weights[k][x] = cosine(((2 * x + 1) * k * (64 / SIDE)) as i32);
                x += 1;
            }
            k += 1;
        }
        weights
    }

    fn ref_forward_mixed<const SIDE: usize, const COUNT: usize>(
        samples: [i32; COUNT],
        [horizontal, vertical]: [bool; 2],
    ) -> [i32; COUNT] {
        let dct_w = ref_basis::<SIDE>();
        let adst_w = adst::basis::<SIDE>();
        let mut columns = [[0; SIDE]; SIDE];
        for (y, row) in samples.chunks_exact(SIDE).enumerate() {
            let w = if horizontal { &adst_w } else { &dct_w };
            for x in 0..SIDE {
                let sum: i64 = row
                    .iter()
                    .zip(w[x])
                    .map(|(&v, k)| i64::from(v) * i64::from(k))
                    .sum();
                columns[x][y] = ((sum + 512) >> 10) as i32;
            }
        }
        let col_shift = forward_column_shift::<SIDE>();
        let mut out = [0; COUNT];
        for (x, col) in columns.iter().enumerate() {
            let w = if vertical { &adst_w } else { &dct_w };
            for y in 0..SIDE {
                let sum: i64 = col
                    .iter()
                    .zip(w[y])
                    .map(|(&v, k)| i64::from(v) * i64::from(k))
                    .sum();
                out[y * SIDE + x] = ((sum + (1i64 << (col_shift - 1))) >> col_shift) as i32;
            }
        }
        out
    }

    fn check_size<const SIDE: usize, const COUNT: usize>(axes_list: &[[bool; 2]], ten_bit: bool) {
        let mut seed = 0x1234_5678u32 ^ (SIDE as u32);
        let range = if ten_bit { 1023 } else { 255 };
        for _ in 0..8 {
            let samples: [i32; COUNT] = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as i32 % (2 * range + 1)) - range
            });
            for &axes in axes_list {
                let expected = ref_forward_mixed::<SIDE, COUNT>(samples, axes);
                let actual = if axes == [false, false] {
                    forward::<SIDE, COUNT>(samples, ten_bit)
                } else {
                    forward_mixed::<SIDE, COUNT>(samples, axes)
                };
                if axes == [false, false] {
                    assert_eq!(
                        actual, expected,
                        "DCT forward must be bit-exact SIDE={SIDE} ten_bit={ten_bit}"
                    );
                    assert_eq!(
                        forward_dct_exact_scalar::<SIDE, COUNT>(samples, ten_bit),
                        expected,
                        "scalar DCT forward must be bit-exact SIDE={SIDE} ten_bit={ten_bit}"
                    );
                } else {
                    let scalar = forward_2d_scalar::<SIDE, COUNT>(samples, axes);
                    let max_diff = expected
                        .iter()
                        .zip(&actual)
                        .map(|(a, b)| (a - b).abs())
                        .max()
                        .unwrap();
                    let max_scalar_diff = expected
                        .iter()
                        .zip(&scalar)
                        .map(|(a, b)| (a - b).abs())
                        .max()
                        .unwrap();
                    let tol = if ten_bit { 16 } else { 6 };
                    assert!(
                        max_diff <= tol,
                        "SIDE={SIDE} axes={axes:?} ten_bit={ten_bit} max_diff={max_diff}"
                    );
                    assert!(
                        max_scalar_diff <= tol,
                        "scalar SIDE={SIDE} axes={axes:?} ten_bit={ten_bit} max_diff={max_scalar_diff}"
                    );
                }

                // Inverse transform MUST be 100% bit-exact with scalar AV1 reference!
                let coeffs: [i32; COUNT] = std::array::from_fn(|i| actual[i] / 8);
                let inv_ref = inverse_mixed_scalar::<SIDE, COUNT>(coeffs, ten_bit, axes);
                let inv_fast = inverse_mixed::<SIDE, COUNT>(coeffs, ten_bit, axes);
                assert_eq!(
                    inv_fast, inv_ref,
                    "inverse mismatch SIDE={SIDE} axes={axes:?} ten_bit={ten_bit}"
                );
            }
        }
    }

    #[test]
    fn fast_forward_and_bit_exact_inverse_transforms() {
        let all_axes = [[false, false], [false, true], [true, false], [true, true]];
        for ten_bit in [false, true] {
            check_size::<8, 64>(&all_axes, ten_bit);
            check_size::<16, 256>(&all_axes, ten_bit);
            check_size::<32, 1024>(&[[false, false]], ten_bit);
        }
    }
}
