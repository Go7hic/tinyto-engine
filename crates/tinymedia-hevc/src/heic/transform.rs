//! HEVC integer transforms, quantization and inverse reconstruction.

use super::{cabac::Cabac, residual::{hide_signs, ResidualContexts, Scan}, EncodeOptions};

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
mod inverse_neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
mod forward_neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
mod quantization_bands;

#[cfg(r350_joint_projection)]
mod projection_variants;

// ITU-T H.265 equations 8-319 and 8-321. Smaller DCTs use a subset of the rows.
const DCT: [[i32; 32]; 32] = [
    [
        64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
        64, 64, 64, 64, 64, 64, 64, 64, 64,
    ],
    [
        90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4, -4, -13, -22, -31, -38, -46,
        -54, -61, -67, -73, -78, -82, -85, -88, -90, -90,
    ],
    [
        90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90, -90, -87, -80, -70,
        -57, -43, -25, -9, 9, 25, 43, 57, 70, 80, 87, 90,
    ],
    [
        90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13, 13, 38, 61, 78,
        88, 90, 85, 73, 54, 31, 4, -22, -46, -67, -82, -90,
    ],
    [
        89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89, 89, 75, 50, 18,
        -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89,
    ],
    [
        88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22, -22, -61, -85, -90,
        -73, -38, 4, 46, 78, 90, 82, 54, 13, -31, -67, -88,
    ],
    [
        87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87, -87, -57, -9, 43, 80,
        90, 70, 25, -25, -70, -90, -80, -43, 9, 57, 87,
    ],
    [
        85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31, 31, 78, 90, 61, 4,
        -54, -88, -82, -38, 22, 73, 90, 67, 13, -46, -85,
    ],
    [
        83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83,
        -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83,
    ],
    [
        82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38, -38, -88, -73, -4, 67,
        90, 46, -31, -85, -78, -13, 61, 90, 54, -22, -82,
    ],
    [
        80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80, -80, -9, 70, 87, 25,
        -57, -90, -43, 43, 90, 57, -25, -87, -70, 9, 80,
    ],
    [
        78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46, 46, 90, 38, -54,
        -90, -31, 61, 88, 22, -67, -85, -13, 73, 82, 4, -78,
    ],
    [
        75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75, 75, -18, -89, -50,
        50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75,
    ],
    [
        73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54, -54, -85, 4, 88,
        46, -61, -82, 13, 90, 38, -67, -78, 22, 90, 31, -73,
    ],
    [
        70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70, -70, 43, 87, -9, -90,
        -25, 80, 57, -57, -80, 25, 90, 9, -87, -43, 70,
    ],
    [
        67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61, 61, 73, -46, -82,
        31, 88, -13, -90, -4, 90, 22, -85, -38, 78, 54, -67,
    ],
    [
        64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
        64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64,
    ],
    [
        61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67, -67, -54, 78, 38,
        -85, -22, 90, 4, -90, 13, 88, -31, -82, 46, 73, -61,
    ],
    [
        57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57, -57, 80, 25, -90, 9,
        87, -43, -70, 70, 43, -87, -9, 90, -25, -80, 57,
    ],
    [
        54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73, 73, 31, -90, 22,
        78, -67, -38, 90, -13, -82, 61, 46, -88, 4, 85, -54,
    ],
    [
        50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50, 50, -89, 18, 75,
        -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50,
    ],
    [
        46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78, -78, -4, 82, -73, -13,
        85, -67, -22, 88, -61, -31, 90, -54, -38, 90, -46,
    ],
    [
        43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43, -43, 90, -57, -25,
        87, -70, -9, 80, -80, 9, 70, -87, 25, 57, -90, 43,
    ],
    [
        38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82, 82, -22, -54, 90,
        -61, -13, 78, -85, 31, 46, -90, 67, 4, -73, 88, -38,
    ],
    [
        36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36,
        -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36,
    ],
    [
        31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85, -85, 46, 13, -67,
        90, -73, 22, 38, -82, 88, -54, -4, 61, -90, 78, -31,
    ],
    [
        25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25, -25, 70, -90, 80,
        -43, -9, 57, -87, 87, -57, 9, 43, -80, 90, -70, 25,
    ],
    [
        22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88, 88, -67, 31, 13,
        -54, 82, -90, 78, -46, 4, 38, -73, 90, -85, 61, -22,
    ],
    [
        18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18, 18, -50, 75, -89,
        89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18,
    ],
    [
        13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90, -90, 82, -67, 46,
        -22, -4, 31, -54, 73, -85, 90, -88, 78, -61, 38, -13,
    ],
    [
        9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9, -9, 25, -43, 57, -70,
        80, -87, 90, -90, 87, -80, 70, -57, 43, -25, 9,
    ],
    [
        4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90, 90, -90, 88, -85,
        82, -78, 73, -67, 61, -54, 46, -38, 31, -22, 13, -4,
    ],
];
const DST: [[i32; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Dct,
    Dst,
    Skip,
}

fn basis<const N: usize>(index: usize, kind: Kind) -> &'static [i32] {
    if kind == Kind::Dst {
        &DST[index]
    } else {
        &DCT[index * (32 / N)][..N]
    }
}

pub(super) fn quantize<const N: usize>(
    residual: [[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
) -> [[i32; N]; N] {
    quantize_block(
        residual,
        scale,
        options,
        Kind::Dct,
        false,
        super::residual::Scan::Diagonal,
    )
}

pub(super) fn quantize_block<const N: usize>(
    residual: [[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    rdoq: bool,
    scan: super::residual::Scan,
) -> [[i32; N]; N] {
    if N == 4
        && kind == Kind::Skip
        && let Some(levels) = quantize_skip(&residual, scale, options, rdoq, scan)
    {
        return levels;
    }
    quantize_pair(residual, scale, options, kind, rdoq, scan, 0, 0).0
}

// Transform skip has no basis multiplication. For an 8-bit 4x4 residual
// the AC level depends only on magnitude, quantizer scale and rounding.
// DC and sign hiding still use their own rules, as in quantize_variants.
fn quantize_skip<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    rdoq: bool,
    scan: Scan,
) -> Option<[[i32; N]; N]> {
    use std::sync::OnceLock;
    debug_assert_eq!(N, 4);

    // Use one lazy table per scale and rounding mode. At the smallest
    // accepted scale the maximum magnitude is ceil(255 * 64 / 40) = 408.
    const MAX_SCALE: i32 = 18_432;
    const EXPONENTS: usize = MAX_SCALE.ilog2() as usize + 1;
    const SLOTS: usize = QUANT_ODD_SCALES.len() * EXPONENTS * 4;
    static TABLES: [OnceLock<Box<[i16; 256]>>; SLOTS] = [const { OnceLock::new() }; SLOTS];
    if !(40..=MAX_SCALE).contains(&scale) {
        return None;
    }
    let shift = scale.trailing_zeros();
    let odd = QUANT_ODD_SCALES
        .iter()
        .position(|&v| v == (scale as u64 >> shift))?;
    let mode = usize::from(options.dead_zone) + 2 * usize::from(rdoq);
    // N = 4, flat scaling. Use the same factors as variant_transform
    // and quantize_variants, including integer dead-zone rounding.
    const MULTIPLIER: i64 = 4096 * 4;
    let step = 64 * 4 * i64::from(scale);
    let levels = TABLES[(odd * EXPONENTS + shift as usize) * 4 + mode].get_or_init(|| {
        let round = if options.dead_zone {
            step / 512 * 171
        } else {
            step / 2
        };
        Box::new(std::array::from_fn(|magnitude| {
            let value = magnitude as i64 * MULTIPLIER;
            let initial = (value + round) / step;
            if rdoq && initial > 0 {
                choose_level(value, initial, step) as i16
            } else {
                initial as i16
            }
        }))
    });
    let mut out = [[0; N]; N];
    for (dst, &value) in out
        .as_flattened_mut()
        .iter_mut()
        .zip(residual.as_flattened())
    {
        let magnitude = *levels.get(value.unsigned_abs() as usize)?;
        *dst = i32::from(magnitude) * value.signum();
    }
    let dc = i64::from(residual[0][0]) * MULTIPLIER;
    out[0][0] = ((dc.abs() + step / 2) / step * dc.signum()) as i32;
    if options.hide_signs {
        let transformed = residual.map(|row| row.map(|v| i64::from(v) * MULTIPLIER));
        hide_signs(&transformed, &mut out, step, scan, ScalingList::FLAT);
    }
    Some(out)
}

pub(super) fn quantize_pair<const N: usize>(
    residual: [[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
) -> ([[i32; N]; N], Option<[[i32; N]; N]>) {
    let mut level = [[0; N]; N];
    let [alt, ..] = quantize_variants(
        &residual, scale, options, kind, 8, rdoq, scan, ac, group, false, false,
        ScalingList::FLAT, 0, 0, 0, None, 0, None, &mut level, None, None,
    );
    (level,alt.map(|levels| *levels))
}

pub(super) fn forward_inter_dct<const N: usize>(residual: [[i32; N]; N]) -> [[i64; N]; N] {
    match fast_dct() {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
        2 if matches!(N, 8 | 16 | 32) => forward_neon::forward(&residual),
        1 => forward_dct::<N, false>(residual),
        #[cfg(r186_recursive_dct)]
        2 if matches!(N, 8 | 16 | 32) => forward_recursive_dct(residual),
        2 => forward_dct::<N, true>(residual),
        _ => forward(residual, Kind::Dct),
    }
}

const QUANT_ODD_SCALES: [u64; 6] = [1, 5, 9, 45, 51, 57];

const QUANT_RECIPROCALS: [[u64; 256]; 6] = {
    let mut table = [[0; 256]; 6];
    let mut row = 0;
    while row < QUANT_ODD_SCALES.len() {
        let mut factor = 16;
        while factor < 256 {
            let divisor = QUANT_ODD_SCALES[row] * factor as u64;
            table[row][factor] = ((1u128 << 64) / divisor as u128) as u64;
            factor += 1;
        }
        row += 1;
    }
    table
};

fn quant_reciprocals<const N: usize>(scale: i32) -> Option<(&'static [u64; 256], u32)> {
    let zeros = scale.trailing_zeros();
    let base = (scale as u64).checked_shr(zeros)?;
    let row = QUANT_ODD_SCALES.iter().position(|&q| q == base)?;
    Some((&QUANT_RECIPROCALS[row], zeros + (4 * N).ilog2()))
}

#[inline]
fn reciprocal_level(value: i64, step: i64, inverse: u64, shift: u32) -> i64 {
    // The reciprocal is rounded down. The approximate quotient can be
    // one low, so correct it against the original unshifted divisor.
    let n = (value as u64) >> shift;
    let level = ((n as u128 * inverse as u128) >> 64) as i64;
    level + i64::from(value - level * step >= step)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows))]
#[inline(always)]
fn row_is_below<const N: usize>(coefficients: &[i64; N], limit: u64) -> bool {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 16 | 32));
    // SAFETY: each eight-coefficient chunk covers all four two-lane loads.
    // The unsigned view of the magnitude also handles the i64::MIN lane.
    unsafe {
        let limit = vdupq_n_u64(limit);
        for chunk in coefficients.chunks_exact(8) {
            let at = chunk.as_ptr();
            let outside = |offset| {
                let pair = vld1q_s64(at.add(offset));
                vcgeq_u64(vreinterpretq_u64_s64(vabsq_s64(pair)), limit)
            };
            let outside = vorrq_u64(vorrq_u64(outside(0), outside(2)), vorrq_u64(outside(4), outside(6)));
            if vgetq_lane_u64::<0>(outside) | vgetq_lane_u64::<1>(outside) != 0 {
                return false;
            }
        }
    }
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
#[inline(always)]
fn row_is_below_i32<const N: usize>(coefficients: &[i32; N], limit: u64) -> bool {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 16 | 32));
    if limit > 0x8000_0000 {
        return true;
    }
    // SAFETY: each eight-coefficient chunk covers both four-lane loads.
    // Reinterpreting vabsq_s32 as u32 yields exact unsigned_abs(), including i32::MIN.
    unsafe {
        let limit = vdupq_n_u32(limit as u32);
        for chunk in coefficients.chunks_exact(8) {
            let at = chunk.as_ptr();
            let a = vcgeq_u32(vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(at))), limit);
            let b = vcgeq_u32(vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(at.add(4)))), limit);
            let outside = vreinterpretq_u64_u32(vorrq_u32(a, b));
            if vgetq_lane_u64::<0>(outside) | vgetq_lane_u64::<1>(outside) != 0 {
                return false;
            }
        }
    }
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[inline(always)]
fn possibly_nonzero<const N: usize>(row: &[i64; N], threshold: u64) -> u32 {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    // The unsigned magnitude also handles the most negative signed input.
    // All vector loads stay inside the current four- or eight-coefficient chunk.
    unsafe {
        let threshold = vdupq_n_u64(threshold);
        if N >= 8 {
            let indices = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            let mut occupied = 0u32;
            for (chunk, values) in row.chunks_exact(8).enumerate() {
                let compare = |offset| {
                    let pair = vld1q_s64(values.as_ptr().add(offset));
                    vcgeq_u64(vreinterpretq_u64_s64(vabsq_s64(pair)), threshold)
                };
                let lower = vmovn_high_u64(vmovn_u64(compare(0)), compare(2));
                let upper = vmovn_high_u64(vmovn_u64(compare(4)), compare(6));
                let flags = vmovn_high_u32(vmovn_u32(lower), upper);
                occupied |= u32::from(vaddvq_u16(vandq_u16(flags, indices))) << (8 * chunk);
            }
            return occupied;
        }
        let indices = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut occupied = 0;
        for (chunk, values) in row.chunks_exact(4).enumerate() {
            let compare = |offset| {
                let values = vld1q_s64(values.as_ptr().add(offset));
                vcgeq_u64(vreinterpretq_u64_s64(vabsq_s64(values)), threshold)
            };
            let flags = vmovn_high_u64(vmovn_u64(compare(0)), compare(2));
            occupied |= vaddvq_u32(vandq_u32(flags, indices)) << (4 * chunk);
        }
        occupied
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[inline(always)]
fn possibly_nonzero_i32<const N: usize>(row: &[i32; N], threshold: u64) -> u32 {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    // Every i32 has unsigned_abs() <= 0x8000_0000 (2^31).
    if threshold > 0x8000_0000 {
        return 0;
    }
    // SAFETY: N is 4, 8, 16, or 32; every four-lane load stays inside row.
    // Reinterpreting vabsq_s32 as u32 gives exact unsigned_abs() for all i32,
    // including i32::MIN (0x8000_0000u32).
    unsafe {
        let thresh = vdupq_n_u32(threshold as u32);
        let ptr = row.as_ptr();
        let m0 = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let cmp = |offset: usize| {
            let v = vld1q_s32(ptr.add(offset));
            vcgeq_u32(vreinterpretq_u32_s32(vabsq_s32(v)), thresh)
        };
        if N == 4 {
            return vaddvq_u32(vandq_u32(cmp(0), m0));
        }
        let m1 = vld1q_u32([16u32, 32, 64, 128].as_ptr());
        let c01 = vorrq_u32(vandq_u32(cmp(0), m0), vandq_u32(cmp(4), m1));
        if N == 8 {
            return vaddvq_u32(c01);
        }
        let m2 = vld1q_u32([256u32, 512, 1024, 2048].as_ptr());
        let m3 = vld1q_u32([4096u32, 8192, 16384, 32768].as_ptr());
        let c_lo = vorrq_u32(c01, vorrq_u32(vandq_u32(cmp(8), m2), vandq_u32(cmp(12), m3)));
        if N == 16 {
            return vaddvq_u32(c_lo);
        }
        let c_hi = vorrq_u32(
            vorrq_u32(vandq_u32(cmp(16), m0), vandq_u32(cmp(20), m1)),
            vorrq_u32(vandq_u32(cmp(24), m2), vandq_u32(cmp(28), m3)),
        );
        vaddvq_u32(c_lo) | (vaddvq_u32(c_hi) << 16)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[inline(always)]
fn quant_row_threshold<const N: usize>(
    base_step: i64,
    scaling: ScalingList,
    row: usize,
    dead_zone: bool,
    rdoq: bool,
    temporal_ac_bias: Option<u16>,
) -> u64 {
    let dc_bound = ((base_step + 1) / 2) as u64;
    if row == 0 {
        // DC uses half-step rounding even when the AC dead zone is enabled.
        // If an unusually large temporal_ac_bias > 256 were passed, AC could
        // quantize to 1 below dc_bound, so stay conservative.
        return match temporal_ac_bias {
            Some(bias) if bias > 256 => {
                let ac = ((base_step as u64) * 512u64.saturating_sub(u64::from(bias))).div_ceil(512);
                dc_bound.min(ac)
            }
            _ => dc_bound,
        };
    }
    let smallest = (base_step * i64::from(scaling.factor::<N>(0, row)) / 16) as u64;
    if let Some(bias) = temporal_ac_bias {
        let dz = (smallest * 512u64.saturating_sub(u64::from(bias))).div_ceil(512);
        if rdoq && bias <= 256 {
            dz.max(smallest * 7 / 12)
        } else {
            dz
        }
    } else if dead_zone {
        // The bias is floor(step / 512) × 171, at most step × 171 / 512.
        (smallest * 341).div_ceil(512)
    } else if rdoq {
        // Below the bound, level one costs more than zero even with its
        // rounded-down two-bit penalty. Larger levels cannot win either.
        smallest * 7 / 12
    } else {
        smallest.div_ceil(2)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r300_quant_masks))]
fn quant_mask_threshold<const N: usize>(base_step: i64, scaling: ScalingList, row: usize, dead_zone: bool, rdoq: bool) -> u64 {
    quant_row_threshold::<N>(base_step, scaling, row, dead_zone, rdoq, None)
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[test]
fn quant_row_threshold_preserves_temporal_ac_bias_boundaries() {
    fn check<const N: usize>() {
        for scaling in [
            ScalingList::FLAT,
            ScalingList { mix: 65, intra: true },
            ScalingList { mix: MAX_SCALING_MIX, intra: false },
        ] {
            for scale in [40, 57, 72, 640, 5184] {
                let base_step = 64 * N as i64 * scale;
                for row in 0..N {
                    for column in 0..N {
                        let step = base_step * i64::from(scaling.factor::<N>(column, row)) / 16;
                        for bias in [None, Some(0), Some(85), Some(140), Some(171), Some(256), Some(300)] {
                            for (dead_zone, rdoq) in [(false, false), (true, false), (false, true), (true, true)] {
                                let threshold = quant_row_threshold::<N>(
                                    base_step, scaling, row, dead_zone, rdoq, bias,
                                ) as i64;
                                if threshold == 0 {
                                    continue;
                                }
                                let value = threshold - 1;
                                let round = if row == 0 && column == 0 {
                                    step / 2
                                } else if let Some(b) = bias {
                                    step / 512 * i64::from(b)
                                } else if dead_zone {
                                    step / 512 * 171
                                } else {
                                    step / 2
                                };
                                let level = (value + round) / step;
                                if rdoq && level != 0 && (row != 0 || column != 0) {
                                    assert_eq!(choose_level(value, level, step), 0);
                                    assert_eq!(choose_level_fast(value, level, step), 0);
                                } else {
                                    assert_eq!(level, 0);
                                }
                            }
                        }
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

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[test]
fn coefficient_mask_preserves_the_quantizer_boundary() {
    fn check<const N: usize>() {
        let row = std::array::from_fn::<_, N, _>(|i| match i % 7 {
            0 => i64::MIN,
            1 => -100,
            2 => -99,
            3 => 0,
            4 => 99,
            5 => 100,
            _ => i64::MAX,
        });
        for threshold in [0, 1, 99, 100, 101, i64::MAX as u64 + 1, u64::MAX] {
            let expected = row.iter().enumerate().fold(0, |mask, (index, value)| {
                mask | (u32::from(value.unsigned_abs() >= threshold) << index)
            });
            assert_eq!(possibly_nonzero(&row, threshold), expected);
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
#[test]
fn coefficient_mask_i32_preserves_the_quantizer_boundary() {
    fn check<const N: usize>() {
        let row: [i32; N] = std::array::from_fn(|i| match i % 7 {
            0 => i32::MIN,
            1 => -100,
            2 => -99,
            3 => 0,
            4 => 99,
            5 => 100,
            _ => i32::MAX,
        });
        let wide: [i64; N] = row.map(i64::from);
        for threshold in [
            0u64,
            1,
            99,
            100,
            101,
            i32::MAX as u64,
            i32::MAX as u64 + 1,
            i32::MAX as u64 + 2,
            u64::from(u32::MAX),
            u64::MAX,
        ] {
            let expected = row.iter().enumerate().fold(0u32, |mask, (index, &value)| {
                mask | (u32::from(u64::from(value.unsigned_abs()) >= threshold) << index)
            });
            assert_eq!(possibly_nonzero_i32(&row, threshold), expected);
            assert_eq!(possibly_nonzero_i32(&row, threshold), possibly_nonzero(&wide, threshold));
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r300_quant_masks))]
#[test]
fn raised_quantization_mask_preserves_levels_near_the_threshold() {
    fn check<const N: usize>() {
        for mix in [0, 1, 65, 100, MAX_SCALING_MIX] {
            for intra in [false, true] {
                let scaling = ScalingList { mix, intra };
                for scale in [40, 45, 51, 57, 64, 72, 576, 5184] {
                    let base_step = 64 * N as i64 * scale;
                    for row in 0..N {
                        for column in 0..N {
                            let step = base_step * i64::from(scaling.factor::<N>(column, row)) / 16;
                            for (dead_zone, rdoq) in [(false, false), (true, false), (false, true), (true, true)] {
                                let threshold = quant_mask_threshold::<N>(base_step, scaling, row, dead_zone, rdoq) as i64;
                                let value = threshold - 1;
                                let bias = if dead_zone && (row != 0 || column != 0) { step / 512 * 171 } else { step / 2 };
                                let level = (value + bias) / step;
                                if rdoq && level != 0 && (row != 0 || column != 0) {
                                    assert_eq!(choose_level(value, level, step), 0);
                                    assert_eq!(choose_level_fast(value, level, step), 0);
                                } else {
                                    assert_eq!(level, 0);
                                }
                            }
                        }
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

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r222_forward_neon, r300_forward_four))]
#[test]
fn four_point_vector_transforms_match_the_scalar_matrices() {
    let mut generator = 0x763b_9421u32;
    for _ in 0..256 {
        let block = std::array::from_fn(|_| std::array::from_fn(|_| {
            generator = generator.wrapping_mul(1664525).wrapping_add(1013904223);
            (generator % 511) as i32 - 255
        }));
        for kind in [Kind::Dct, Kind::Dst] {
            assert_eq!(forward_neon::forward_four(block, kind), forward(block, kind));
        }
    }
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r198_zero_rows))]
#[test]
fn zero_row_keeps_coefficients_on_the_quantizer_limit() {
    let mut values = [-99; 32];
    assert!(row_is_below(&values, 100));
    for coefficient in [100, -100, i64::MIN] {
        for index in 0..values.len() {
            values[index] = coefficient;
            assert!(!row_is_below(&values, 100));
            values[index] = -99;
        }
    }
}

pub(super) fn variant_transform<const N: usize>(
    residual: &[[i32; N]; N], transformed: &mut [[i64; N]; N], kind: Kind, depth: u8,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon, r300_forward_four))]
    if N == 4 && depth == 8 && kind != Kind::Skip {
        let block = std::array::from_fn(|row| residual[row].as_slice().try_into().unwrap());
        let small = forward_neon::forward_four(block, kind);
        for (row, coefficients) in transformed.iter_mut().zip(&small) {
            row.copy_from_slice(coefficients);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
    if kind == Kind::Dct && depth == 8 && matches!(N, 8 | 16 | 32) && fast_dct() == 2 {
        forward_neon::forward_into(residual, transformed);
        return;
    }
    *transformed = if kind == Kind::Skip {
        residual.map(|row| row.map(|value| i64::from(value) * 4096 * N as i64))
    } else if kind == Kind::Dct && depth == 8 && N >= 8 {
        forward_inter_dct(*residual)
    } else {
        forward(*residual, kind)
    };
}

pub(super) fn forward_for_variants<const N: usize>(
    residual: &[[i32; N]; N],
    kind: Kind,
    depth: u8,
) -> [[i64; N]; N] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
    if kind == Kind::Dct && depth == 8 && matches!(N, 8 | 16 | 32) && fast_dct() == 2 {
        let mut generated = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
        // SAFETY: forward_into_ptr initializes all N*N elements of generated.
        unsafe {
            forward_neon::forward_into_ptr(residual, generated.as_mut_ptr().cast::<[i64; N]>());
            return generated.assume_init();
        }
    }
    let mut buf = [[0; N]; N];
    variant_transform(residual, &mut buf, kind, depth);
    buf
}

trait TransformedCoeff: Copy {
    fn to_i64(self) -> i64;

    fn hide_signs_in<const N: usize>(
        transformed: &[[Self; N]; N],
        levels: &mut [[i32; N]; N],
        step: i64,
        scan: Scan,
        scaling: ScalingList,
        groups: u64,
    ) -> u64;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
    fn possibly_nonzero<const N: usize>(row: &[Self; N], threshold: u64) -> u32;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
    fn row_is_below<const N: usize>(row: &[Self; N], limit: u64) -> bool;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
    fn classify_block<const N: usize, F: FnMut(usize, &mut [i32; N], u32, u32)>(
        transformed: &[[Self; N]; N],
        baseline: &mut [[i32; N]; N],
        bands: &[quantization_bands::LevelBounds; 256],
        scaling: ScalingList,
        on_row: F,
    );

    #[cfg(r350_joint_projection)]
    fn project_with_dirty_dedup_into<const N: usize, const STAGED: bool>(
        baseline: &[[i32; N]; N],
        transformed: &[[Self; N]; N],
        step: i64,
        scaling: ScalingList,
        active_rows: Option<&[u32; N]>,
        ac: i64,
        group: i64,
        dedup: bool,
        c0: &mut VariantSlot<N>,
        c1: &mut VariantSlot<N>,
    ) -> [u64; 2];

    fn run_group_search<const N: usize>(
        transformed: &[[Self; N]; N],
        search: &super::residual::ResidualGroupSearch,
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: ScalingList,
        scan: Scan,
        depth: u8,
        still_live: Option<super::residual::LiveTrellis>,
    ) -> Option<[[i32; N]; N]>;
}

impl TransformedCoeff for i64 {
    #[inline(always)]
    fn to_i64(self) -> i64 {
        self
    }

    #[inline(always)]
    fn hide_signs_in<const N: usize>(
        transformed: &[[i64; N]; N],
        levels: &mut [[i32; N]; N],
        step: i64,
        scan: Scan,
        scaling: ScalingList,
        groups: u64,
    ) -> u64 {
        super::residual::hide_signs_in(transformed, levels, step, scan, scaling, groups)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
    #[inline(always)]
    fn possibly_nonzero<const N: usize>(row: &[i64; N], threshold: u64) -> u32 {
        possibly_nonzero(row, threshold)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
    #[inline(always)]
    fn row_is_below<const N: usize>(row: &[i64; N], limit: u64) -> bool {
        row_is_below(row, limit)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
    #[inline(always)]
    fn classify_block<const N: usize, F: FnMut(usize, &mut [i32; N], u32, u32)>(
        transformed: &[[i64; N]; N],
        baseline: &mut [[i32; N]; N],
        bands: &[quantization_bands::LevelBounds; 256],
        scaling: ScalingList,
        on_row: F,
    ) {
        quantization_bands::vector_rows::classify_block(transformed, baseline, bands, scaling, on_row);
    }

    #[cfg(r350_joint_projection)]
    #[inline(always)]
    fn project_with_dirty_dedup_into<const N: usize, const STAGED: bool>(
        baseline: &[[i32; N]; N],
        transformed: &[[i64; N]; N],
        step: i64,
        scaling: ScalingList,
        active_rows: Option<&[u32; N]>,
        ac: i64,
        group: i64,
        dedup: bool,
        c0: &mut VariantSlot<N>,
        c1: &mut VariantSlot<N>,
    ) -> [u64; 2] {
        projection_variants::project_with_dirty_dedup_into::<N, STAGED>(
            baseline, transformed, step, scaling, active_rows, ac, group, dedup, c0, c1,
        )
    }

    #[inline(always)]
    fn run_group_search<const N: usize>(
        transformed: &[[i64; N]; N],
        search: &super::residual::ResidualGroupSearch,
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: ScalingList,
        scan: Scan,
        depth: u8,
        still_live: Option<super::residual::LiveTrellis>,
    ) -> Option<[[i32; N]; N]> {
        if let Some(policy) = still_live.filter(|_| depth == 8) {
            search.live_trellis(transformed, baseline, step, scaling, scan, policy)
        } else if let Some(policy) = super::residual::LiveTrellis::setting().filter(|_| depth == 8) {
            search.live_trellis(transformed, baseline, step, scaling, scan, policy)
        } else if crate::preset::hot_tuning().joint_rdoq() {
            search.fit_groups_and_tail(transformed, baseline, step, scaling, scan)
        } else {
            search.refine(transformed, baseline, step, scaling, scan)
        }
    }
}

impl TransformedCoeff for i32 {
    #[inline(always)]
    fn to_i64(self) -> i64 {
        i64::from(self)
    }

    #[inline(always)]
    fn hide_signs_in<const N: usize>(
        transformed: &[[i32; N]; N],
        levels: &mut [[i32; N]; N],
        step: i64,
        scan: Scan,
        scaling: ScalingList,
        groups: u64,
    ) -> u64 {
        super::residual::hide_signs_in_i32(transformed, levels, step, scan, scaling, groups)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
    #[inline(always)]
    fn possibly_nonzero<const N: usize>(row: &[i32; N], threshold: u64) -> u32 {
        possibly_nonzero_i32(row, threshold)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
    #[inline(always)]
    fn row_is_below<const N: usize>(row: &[i32; N], limit: u64) -> bool {
        row_is_below_i32(row, limit)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
    #[inline(always)]
    fn classify_block<const N: usize, F: FnMut(usize, &mut [i32; N], u32, u32)>(
        transformed: &[[i32; N]; N],
        baseline: &mut [[i32; N]; N],
        bands: &[quantization_bands::LevelBounds; 256],
        scaling: ScalingList,
        on_row: F,
    ) {
        quantization_bands::vector_rows::classify_block_i32(
            transformed, baseline, bands, scaling, on_row,
        );
    }

    #[cfg(r350_joint_projection)]
    #[inline(always)]
    fn project_with_dirty_dedup_into<const N: usize, const STAGED: bool>(
        baseline: &[[i32; N]; N],
        transformed: &[[i32; N]; N],
        step: i64,
        scaling: ScalingList,
        active_rows: Option<&[u32; N]>,
        ac: i64,
        group: i64,
        dedup: bool,
        c0: &mut VariantSlot<N>,
        c1: &mut VariantSlot<N>,
    ) -> [u64; 2] {
        projection_variants::project_with_dirty_dedup_i32_into::<N, STAGED>(
            baseline, transformed, step, scaling, active_rows, ac, group, dedup, c0, c1,
        )
    }

    #[cold]
    #[inline(never)]
    fn run_group_search<const N: usize>(
        transformed: &[[i32; N]; N],
        search: &super::residual::ResidualGroupSearch,
        baseline: &[[i32; N]; N],
        step: i64,
        scaling: ScalingList,
        scan: Scan,
        depth: u8,
        still_live: Option<super::residual::LiveTrellis>,
    ) -> Option<[[i32; N]; N]> {
        let wide: [[i64; N]; N] = transformed.map(|row| row.map(i64::from));
        <i64 as TransformedCoeff>::run_group_search(
            &wide, search, baseline, step, scaling, scan, depth, still_live,
        )
    }
}

mod quantize;
#[cfg(test)]
mod tests;

use quantize::*;
pub(super) use quantize::{
    quantize_variants, quantize_variants_into, CoeffBuf, GroupRefinement, VariantSlot,
};


fn shrink_weak_levels_into<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N], baseline: &[[i32; N]; N], base_step: i64,
    scaling: ScalingList, lambda: i64, active_rows: Option<&[u32; N]>,
    out_slot: &mut VariantSlot<N>,
) -> Option<u64> {
    let rate_weight = lambda.saturating_mul((4096 * N as i64).pow(2));
    let limit1 = rate_weight.saturating_mul(2);
    let limit2 = rate_weight;
    let factors = if N <= 4 { None } else { scaling.factors() };
    let scale_div = (N / 8).max(1);
    let step_div16 = (base_step >= 0 && (base_step & 15) == 0).then_some(base_step >> 4);
    out_slot.clear();
    let mut dirty = 0u64;
    let groups_per_row = N / 4;
    let mut check = |y: usize, x: usize| {
        let level = baseline[y][x];
        let magnitude = i64::from(level.unsigned_abs());
        let limit = match magnitude { 1 => limit1, 2 | 3 => limit2, _ => return };
        let step = match factors {
            Some(table) => {
                let f = i64::from(table[y / scale_div][x / scale_div]);
                step_div16.map_or_else(|| base_step * f / 16, |u| u * f)
            }
            None => base_step,
        };
        let error = transformed[y][x].to_i64().abs() - magnitude * step;
        let added = step * (2 * error + step);
        if added < limit {
            let out = out_slot.get_or_init_from(baseline);
            out[y][x] = level - level.signum();
            dirty |= 1u64 << ((y / 4) * groups_per_row + (x / 4));
        }
    };
    if let Some(rows) = active_rows {
        for (y, &mask) in rows.iter().enumerate() {
            let skip = 4usize.saturating_sub(y);
            let mut active = mask & (u32::MAX << skip);
            while active != 0 {
                let x = active.trailing_zeros() as usize;
                active &= active - 1;
                check(y, x);
            }
        }
    } else {
        for y in 0..N {
            for x in 4usize.saturating_sub(y)..N {
                if baseline[y][x] != 0 {
                    check(y, x);
                }
            }
        }
    }
    out_slot.is_some().then_some(dirty)
}

fn trim_rate_suffix_into<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    baseline: &[[i32; N]; N],
    scan: super::residual::Scan,
    base_step: i64,
    scaling: ScalingList,
    lambda: i64,
    occupied_groups: Option<u64>,
    out_slot: &mut VariantSlot<N>,
) -> Option<(u64, u64)> {
    out_slot.clear();
    let groups_per_row = N / 4;
    let order = scan.groups(groups_per_row);
    let points = scan.points();
    // Transform-domain energy uses the squared norm of the two-pass basis.
    // The caller evaluates only the best proposed suffix in the pixel domain.
    let rate_weight = lambda * (4096 * N as i64).pow(2);
    let factors = if N <= 4 { None } else { scaling.factors() };
    let scale_div = (N / 8).max(1);
    let step_div16 = (base_step >= 0 && (base_step & 15) == 0).then_some(base_step >> 4);
    let step_for = |f: u8| {
        step_div16.map_or_else(|| base_step * i64::from(f) / 16, |u| u * i64::from(f))
    };
    let position_cost = |value: usize| value.min(3) as i64 + i64::from(value.max(1).ilog2());
    let mut removed_bits = 0;
    let mut difference = 0;
    let mut last = None;
    let mut best_gain = 0;
    let mut keep = None;
    for (group, &(gx, gy)) in order.iter().enumerate().rev() {
        let group_bit = 1u64 << (gy * groups_per_row + gx);
        if let Some(occ) = occupied_groups {
            if occ & group_bit == 0 {
                continue;
            }
        } else if N >= 8 && baseline[gy * 4..gy * 4 + 4].iter().all(|row| row[gx * 4..gx * 4 + 4] == [0; 4]) {
            continue;
        }
        let (left, top) = (gx * 4, gy * 4);
        let group_step = match factors {
            None => Some(base_step),
            Some(table) if N == 32 => Some(step_for(table[gy][gx])),
            Some(_) => None,
        };
        for (index, &(dx, dy)) in points.iter().enumerate().rev() {
            let (x, y) = (left + dx, top + dy);
            let level = i64::from(baseline[y][x]);
            if level == 0 {
                continue;
            }
            let tail_cost = position_cost(x) + position_cost(y);
            if let Some((initial_group, initial_cost)) = last {
                let saved = removed_bits + (initial_group - group) as i64
                    + initial_cost - tail_cost;
                let gain = rate_weight.saturating_mul(saved).saturating_sub(difference);
                if gain > best_gain {
                    best_gain = gain;
                    keep = Some((group, index));
                }
            } else {
                last = Some((group, tail_cost));
            }
            let step = group_step.unwrap_or_else(|| {
                step_for(factors.unwrap()[y / scale_div][x / scale_div])
            });
            let value = transformed[y][x].to_i64();
            let q_level = level * step;
            difference += q_level * (2 * value - q_level);
            removed_bits += 2 + i64::from(level.unsigned_abs().ilog2());
        }
    }
    let (group, index) = keep?;
    let result = out_slot.get_or_init_from(baseline);
    let (gx, gy) = order[group];
    let keep_bit = 1u64 << (gy * groups_per_row + gx);
    let mut dirty = keep_bit;
    for (dx, dy) in points.into_iter().skip(index + 1) {
        result[gy * 4 + dy][gx * 4 + dx] = 0;
    }
    for &(gx, gy) in &order[group + 1..] {
        let bit = 1u64 << (gy * groups_per_row + gx);
        if occupied_groups.is_some_and(|occ| occ & bit == 0) {
            continue;
        }
        dirty |= bit;
        for row in &mut result[gy * 4..gy * 4 + 4] {
            row[gx * 4..gx * 4 + 4].fill(0);
        }
    }
    Some((dirty, keep_bit))
}

#[cfg(test)]
fn trim_rate_suffix<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    baseline: &[[i32; N]; N],
    scan: super::residual::Scan,
    base_step: i64,
    scaling: ScalingList,
    lambda: i64,
    occupied_groups: Option<u64>,
) -> Option<(Box<[[i32; N]; N]>, u64, u64)> {
    let mut slot = VariantSlot::empty();
    let (dirty, keep) = trim_rate_suffix_into(
        transformed, baseline, scan, base_step, scaling, lambda, occupied_groups, &mut slot,
    )?;
    Some((slot.to_box()?, dirty, keep))
}

fn choose_level(value: i64, level: i64, step: i64) -> i64 {
    // Compare adjacent levels with an estimate for significance, sign and magnitude.
    let estimate = |level: i64| {
        let error = value - level * step;
        let bits = if level == 0 {
            0
        } else {
            2 + level.ilog2() as i64
        };
        error * error + step.pow(2) * bits / 12
    };
    [level, level - 1, level + 1]
        .into_iter()
        .min_by_key(|&level| estimate(level))
        .unwrap()
}

#[inline(always)]
fn fast_rdoq() -> bool {
    crate::preset::hot_tuning().fast_rdoq()
}

#[inline(always)]
fn choose_level_fast(value: i64, level: i64, step: i64) -> i64 {
    if step < 12 {
        return choose_level(value, level, step);
    }
    let twice_error = 2 * (value - level * step);
    // At a power of two, decreasing a nonzero level saves one estimated
    // bit. Going from one to zero saves two. The rate difference differs
    // from the corresponding multiple of step²/12 by less than one.
    // Distortion differences are multiples of step. For step >= 12,
    // comparing against the unrounded rate preserves strict ties.
    if twice_error < 0 && level.count_ones() == 1 {
        let divisor = if level == 1 { 6 } else { 12 };
        if (step + twice_error) * divisor < step {
            return level - 1;
        }
    }
    if twice_error > step
        && ((level + 1).count_ones() != 1 || (twice_error - step) * 12 > step)
    {
        return level + 1;
    }
    level
}

#[cfg(test)]
#[test]
fn reduced_level_cost_preserves_integer_ties() {
    for step in (12..=128).chain([256, 10240, 16384, 65536, 131072]) {
        for power in 0..12 {
            for level in [(1i64 << power) - 1, 1i64 << power, (1i64 << power) + 1] {
                if level == 0 {
                    continue;
                }
                for rate in [0, step / 12, step / 6] {
                    let midpoint = [level * step - step / 2 + rate / 2,
                                    level * step + step / 2 + rate / 2];
                    for value in midpoint.into_iter().flat_map(|at| at - 3..=at + 3) {
                        for bias in [step / 2, step / 512 * 171] {
                            let nearest = (value + bias) / step;
                            if nearest == level {
                                assert_eq!(choose_level_fast(value, level, step), choose_level(value, level, step),
                                           "value={value} level={level} step={step} bias={bias}");
                            }
                        }
                    }
                }
            }
        }
    }
}

fn forward<const N: usize>(residual: [[i32; N]; N], kind: Kind) -> [[i64; N]; N] {
    let mut sums = [[0; N]; N];
    for (row, sums) in residual.iter().zip(&mut sums) {
        for (index, sum) in sums.iter_mut().enumerate() {
            *sum = row
                .iter()
                .zip(basis::<N>(index, kind))
                .map(|(sample, weight)| sample * weight)
                .sum();
        }
    }
    std::array::from_fn(|v| {
        std::array::from_fn(|u| {
            sums.iter()
                .zip(basis::<N>(v, kind))
                .map(|(row, weight)| i64::from(row[u]) * i64::from(*weight))
                .sum()
        })
    })
}

#[inline(always)]
fn fast_dct() -> u8 {
    crate::preset::hot_tuning().fast_dct()
}

fn forward_dct<const N: usize, const FOLD: bool>(residual: [[i32; N]; N]) -> [[i64; N]; N] {
    // With 8-bit input even a 32x32 block has absolute output bounded
    // by 32^2 * 255 * 90^2. Both dot products can use signed 32 bits.
    let apply = |line: [i32; N]| -> [i32; N] {
        if FOLD {
            let mut even = [0; N];
            let mut odd = [0; N];
            for i in 0..N / 2 {
                even[i] = line[i] + line[N - 1 - i];
                odd[i] = line[i] - line[N - 1 - i];
            }
            std::array::from_fn(|f| {
                let half = if f % 2 == 0 { &even } else { &odd };
                half[..N / 2].iter().zip(basis::<N>(f, Kind::Dct)).map(|(a, b)| a * b).sum()
            })
        } else {
            std::array::from_fn(|f| line.iter().zip(basis::<N>(f, Kind::Dct)).map(|(a, b)| a * b).sum())
        }
    };
    transform_two_passes(residual, apply)
}

fn transform_two_passes<const N: usize>(
    residual: [[i32; N]; N], apply: impl Fn([i32; N]) -> [i32; N],
) -> [[i64; N]; N] {
    let rows = residual.map(&apply);
    let columns: [[i32; N]; N] = std::array::from_fn(|u| apply(std::array::from_fn(|y| rows[y][u])));
    std::array::from_fn(|v| std::array::from_fn(|u| i64::from(columns[u][v])))
}

#[cfg(any(r186_recursive_dct, test))]
fn forward_recursive_dct<const N: usize>(residual: [[i32; N]; N]) -> [[i64; N]; N] {
    fn dct4([a, b, c, d]: [i32; 4]) -> [i32; 4] {
        let [left, right] = [a + d, b + c];
        let [first, second] = [a - d, b - c];
        [64 * (left + right), 83 * first + 36 * second,
         64 * (left - right), 36 * first - 83 * second]
    }

    macro_rules! folded_line {
        ($name:ident, $half_dct:ident, $size:literal, $half:literal) => {
            #[inline]
            fn $name(samples: [i32; $size]) -> [i32; $size] {
                let even = std::array::from_fn(|i| samples[i] + samples[$size - 1 - i]);
                let odd: [i32; $half] = std::array::from_fn(|i| samples[i] - samples[$size - 1 - i]);
                // Even basis rows start with exactly the half-size matrix.
                let even = $half_dct(even);
                let mut coefficients = [0; $size];
                for (frequency, pair) in coefficients.chunks_exact_mut(2).enumerate() {
                    pair[0] = even[frequency];
                    pair[1] = odd.iter().zip(basis::<$size>(2 * frequency + 1, Kind::Dct))
                        .map(|(sample, weight)| sample * weight).sum();
                }
                coefficients
            }
        };
    }
    folded_line!(dct8, dct4, 8, 4);
    folded_line!(dct16, dct8, 16, 8);
    folded_line!(dct32, dct16, 32, 16);

    transform_two_passes(residual, |input| {
        let mut output = [0; N];
        match N {
            8 => output.copy_from_slice(&dct8(input.as_slice().try_into().unwrap())),
            16 => output.copy_from_slice(&dct16(input.as_slice().try_into().unwrap())),
            32 => output.copy_from_slice(&dct32(input.as_slice().try_into().unwrap())),
            _ => unreachable!("recursive eight-bit DCT size"),
        }
        output
    })
}

#[cfg(test)]
#[test]
fn recursive_forward_dct_matches_at_eight_bit_extremes() {
    fn verify<const N: usize>() {
        let check = |samples| {
            let exact = forward(samples, Kind::Dct);
            assert_eq!(forward_recursive_dct(samples), exact);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
            assert_eq!(forward_neon::forward(&samples), exact);
        };
        let mut state = 1237u32;
        let edge = std::array::from_fn(|y| std::array::from_fn(|x| if (y + x) % 2 == 0 { 255 } else { -255 }));
        for samples in [[[255; N]; N], [[-255; N]; N], edge] {
            check(samples);
        }
        for _ in 0..24 {
            let samples = std::array::from_fn(|_| std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 17) % 511) as i32 - 255
            }));
            check(samples);
        }
    }
    verify::<8>();
    verify::<16>();
    verify::<32>();
}

pub(super) fn reconstruct<const N: usize>(
    coefficients: [[i32; N]; N],
    scale: i32,
) -> [[i32; N]; N] {
    vertical(coefficients, scale, Kind::Dct, 8)
}

fn vertical<const N: usize>(
    coefficients: [[i32; N]; N],
    scale: i32,
    kind: Kind,
    depth: u8,
) -> [[i32; N]; N] {
    let shift = N.ilog2() + u32::from(depth) - 5;
    let scaled = coefficients.map(|row| row.map(|level| dequantize(level, scale, shift)));
    std::array::from_fn(|y| {
        std::array::from_fn(|u| {
            let sum: i32 = scaled
                .iter()
                .enumerate()
                .map(|(index, row)| row[u] * basis::<N>(index, kind)[y])
                .sum();
            ((sum + 64) >> 7).clamp(-32768, 32767)
        })
    })
}

fn dequantize(level: i32, scale: i32, shift: u32) -> i32 {
    ((level * scale * 16 + (1 << (shift - 1))) >> shift).clamp(-32768, 32767)
}

pub(super) fn inverse_dc<const N: usize>(level: i32, scale: i32, depth: u8) -> i32 {
    let shift = N.ilog2() + u32::from(depth) - 5;
    let scaled = dequantize(level, scale, shift);
    let vertical = ((scaled * 64 + 64) >> 7).clamp(-32768, 32767);
    let output_shift = 20 - depth;
    (vertical * 64 + (1 << (output_shift - 1))) >> output_shift
}

pub(super) fn sample<const N: usize>(row: &[i32; N], x: usize) -> i32 {
    horizontal(row, x, Kind::Dct, 8)
}

fn horizontal<const N: usize>(row: &[i32; N], x: usize, kind: Kind, depth: u8) -> i32 {
    let sum: i32 = row
        .iter()
        .enumerate()
        .map(|(index, sample)| sample * basis::<N>(index, kind)[x])
        .sum();
    let shift = 20 - depth;
    (sum + (1 << (shift - 1))) >> shift
}

const INTER: [[u8; 8]; 8] = [
    [16, 16, 16, 16, 17, 18, 20, 24],
    [16, 16, 16, 17, 18, 20, 24, 25],
    [16, 16, 17, 18, 20, 24, 25, 28],
    [16, 17, 18, 20, 24, 25, 28, 33],
    [17, 18, 20, 24, 25, 28, 33, 41],
    [18, 20, 24, 25, 28, 33, 41, 54],
    [20, 24, 25, 28, 33, 41, 54, 71],
    [24, 25, 28, 33, 41, 54, 71, 91],
];

// H.265 Table 7-6 intra factors, in raster order.
const INTRA: [[u8; 8]; 8] = [
    [16, 16, 16, 16, 17, 18, 21, 24],
    [16, 16, 16, 16, 17, 19, 22, 25],
    [16, 16, 17, 18, 20, 22, 25, 29],
    [16, 16, 18, 21, 24, 27, 31, 36],
    [17, 17, 20, 24, 30, 35, 41, 47],
    [18, 19, 22, 27, 35, 44, 54, 65],
    [21, 22, 25, 31, 41, 54, 70, 88],
    [24, 25, 29, 36, 47, 65, 88, 115],
];

const MAX_SCALING_MIX: u8 = 180;
const SCALING_MIX_COUNT: usize = MAX_SCALING_MIX as usize + 1;

const fn scaling_factors(
    base: [[u8; 8]; 8],
) -> [[[u8; 8]; 8]; SCALING_MIX_COUNT] {
    let mut table = [[[16; 8]; 8]; SCALING_MIX_COUNT];
    let mut mix = 1;
    while mix < SCALING_MIX_COUNT {
        let mut y = 0;
        while y < 8 {
            let mut x = 0;
            while x < 8 {
                let distance = base[y][x] as usize - 16;
                table[mix][y][x] = (16 + (distance * mix + 50) / 100) as u8;
                x += 1;
            }
            y += 1;
        }
        mix += 1;
    }
    table
}

static INTRA_FACTORS: [[[u8; 8]; 8]; SCALING_MIX_COUNT] = scaling_factors(INTRA);
static INTER_FACTORS: [[[u8; 8]; 8]; SCALING_MIX_COUNT] = scaling_factors(INTER);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ScalingList {
    pub mix: u8,
    intra: bool,
}

impl ScalingList {
    pub const FLAT: Self = Self { mix: 0, intra: false };

    #[inline(always)]
    fn factors(self) -> Option<&'static [[u8; 8]; 8]> {
        if self.mix == 0 {
            None
        } else if self.intra {
            Some(&INTRA_FACTORS[usize::from(self.mix)])
        } else {
            Some(&INTER_FACTORS[usize::from(self.mix)])
        }
    }

    pub fn factor<const N: usize>(self, x: usize, y: usize) -> u8 {
        if self.mix == 0 || N <= 4 {
            return 16;
        }
        let table = if self.intra { &INTRA_FACTORS } else { &INTER_FACTORS };
        table[usize::from(self.mix)][y / (N / 8)][x / (N / 8)]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ScalingSet {
    intra: [u8; 2],
    inter: [u8; 2],
}

impl ScalingSet {
    pub fn still_scaled(y: u8, c: u8) -> Self {
        let y = y.min(100);
        let c = c.min(100);
        if y == 100 && c == 100 {
            // Triggers HEVC implicit default perceptual scaling lists (zero extra SPS bytes).
            Self {
                intra: [100, 100],
                inter: [100, 100],
            }
        } else {
            Self {
                intra: [y, c],
                inter: [0, 0],
            }
        }
    }

    pub fn video() -> Self {
        crate::scoped_once!(ScalingSet, || {
            let strength = |name, limit| {
                crate::preset::tuning_var(name).ok().and_then(|v| v.parse::<u8>().ok())
                    .map(|value| value.min(limit))
            };
            Self {
                intra: [strength("R115_INTRA_Y", 100).unwrap_or(0),
                        strength("R115_INTRA_C", 100).unwrap_or(0)],
                inter: [strength("R115_INTER_Y", MAX_SCALING_MIX)
                            .or_else(|| strength("R113_MATRIX", 100)).unwrap_or(0),
                        strength("R115_INTER_C", 100).unwrap_or(0)],
            }
        })
    }

    pub fn enabled(self) -> bool {
        self.intra.into_iter().chain(self.inter).any(|mix| mix != 0)
    }

    pub fn key_luma_override(self) -> Option<Self> {
        let mix = (crate::scoped_once!(Option<u8>, || {
            crate::preset::tuning_var("R409_KEY_INTRA_Y").ok()?.parse::<u8>().ok()
                .map(|value| value.min(100))
        }))?;
        if mix == self.intra[0] {
            return None;
        }
        Some(Self { intra: [mix, self.intra[1]], ..self })
    }

    pub fn implicit_defaults(self) -> bool {
        self.intra == [100; 2] && self.inter == [100; 2]
    }

    pub fn list(self, intra: bool, chroma: bool) -> ScalingList {
        let strengths = if intra { self.intra } else { self.inter };
        let mix = strengths[usize::from(chroma)];
        if mix == 0 { ScalingList::FLAT } else { ScalingList { mix, intra } }
    }

    pub fn matrix(self, id: usize) -> ScalingList {
        self.list(id < 3, id % 3 != 0)
    }
}

pub(super) fn inverse_scaled<const N: usize>(
    coefficients: [[i32; N]; N],
    scale: i32,
    kind: Kind,
    depth: u8,
    scaling: ScalingList,
) -> [[i32; N]; N] {
    inverse_scaled_ref(&coefficients, scale, kind, depth, scaling)
}

fn inverse_scaled_ref<const N: usize>(
    coefficients: &[[i32; N]; N],
    scale: i32,
    kind: Kind,
    depth: u8,
    scaling: ScalingList,
) -> [[i32; N]; N] {
    if scaling.mix == 0 {
        if kind == Kind::Dct && N >= 8 {
            return inverse_dct(coefficients, scale, depth, ScalingList::FLAT);
        }
        return inverse(*coefficients, scale, kind, depth);
    }
    if kind == Kind::Dct && N >= 8 {
        return inverse_dct(coefficients, scale, depth, scaling);
    }
    let shift = N.ilog2() + u32::from(depth) - 5;
    let scaled: [[i32; N]; N] = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let factor = i64::from(scaling.factor::<N>(x, y));
            let level = i64::from(coefficients[y][x]);
            ((level * i64::from(scale) * factor + (1 << (shift-1))) >> shift).clamp(-32768,32767) as i32
        })
    });
    if kind == Kind::Skip {
        let output_shift = 20 - depth;
        return scaled.map(|row| row.map(|v| ((v << (5+N.ilog2())) + (1 << (output_shift-1))) >> output_shift));
    }
    let rows: [[i32; N]; N] = std::array::from_fn(|y| {
        std::array::from_fn(|u| {
            let sum: i32 = scaled.iter().enumerate().map(|(v,row)| row[u]*basis::<N>(v,kind)[y]).sum();
            ((sum+64)>>7).clamp(-32768,32767)
        })
    });
    std::array::from_fn(|y| std::array::from_fn(|x| horizontal(&rows[y],x,kind,depth)))
}

pub(super) fn inverse<const N: usize>(
    coefficients: [[i32; N]; N],
    scale: i32,
    kind: Kind,
    depth: u8,
) -> [[i32; N]; N] {
    if kind == Kind::Skip {
        let shift = u32::from(depth) + N.ilog2() - 5;
        let output_shift = 20 - depth;
        return coefficients.map(|row| {
            row.map(|value| {
                let scaled = dequantize(value, scale, shift);
                ((scaled << (5 + N.ilog2())) + (1 << (output_shift - 1))) >> output_shift
            })
        });
    }
    if N >= 8 && kind == Kind::Dct {
        return inverse_dct(&coefficients, scale, depth, ScalingList::FLAT);
    }
    let rows = vertical(coefficients, scale, kind, depth);
    std::array::from_fn(|y| std::array::from_fn(|x| horizontal(&rows[y], x, kind, depth)))
}

const fn transpose_dct<const N: usize>() -> [[i32; N]; N] {
    let mut table = [[0; N]; N];
    let mut position = 0;
    while position < N {
        let mut index = 0;
        while index < N {
            table[position][index] = DCT[index * (32 / N)][position];
            index += 1;
        }
        position += 1;
    }
    table
}

struct Dct<const N: usize>;
impl<const N: usize> Dct<N> {
    const INVERSE: [[i32; N]; N] = transpose_dct();
}

// Contiguous dot products let LLVM vectorize both inverse passes.
// Keep the same rounding and clipping between passes as `vertical`.
fn inverse_dct<const N: usize>(
    coefficients: &[[i32; N]; N],
    scale: i32,
    depth: u8,
    scaling: ScalingList,
) -> [[i32; N]; N] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
    if matches!(N, 8 | 16 | 32) {
        return inverse_neon::inverse(coefficients, scale, depth, scaling);
    }
    let shift = N.ilog2() + u32::from(depth) - 5;
    let columns: [[i32; N]; N] = std::array::from_fn(|x| {
        std::array::from_fn(|y| {
            if scaling.mix == 0 {
                dequantize(coefficients[y][x], scale, shift)
            } else {
                let factor = i64::from(scaling.factor::<N>(x, y));
                let level = i64::from(coefficients[y][x]);
                ((level * i64::from(scale) * factor + (1 << (shift-1))) >> shift)
                    .clamp(-32768,32767) as i32
            }
        })
    });
    let round = |sum: i32| ((sum + 64) >> 7).clamp(-32768, 32767);
    let inverse = &Dct::<N>::INVERSE;
    let inner = |row: &[i32; N], weights: &[i32; N]| {
        row.iter().zip(weights).map(|(a, b)| a * b).sum::<i32>()
    };
    let rows: [[i32; N]; N] =
        std::array::from_fn(|y| std::array::from_fn(|u| round(inner(&columns[u], &inverse[y]))));
    let out_shift = 20 - depth;
    rows.map(|row| {
        std::array::from_fn(|x| (inner(&row, &inverse[x]) + (1 << (out_shift - 1))) >> out_shift)
    })
}

mod inverse_search;
use inverse_search::*;
pub(super) use inverse_search::InverseSearch;
pub(super) use inverse_search::inverse_search;
pub(super) use inverse_search::inverse_candidate;
pub(super) use inverse_search::inverse_candidate_into;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
pub(super) use inverse_search::can_use_small_inverse;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8))]
pub(super) use inverse_search::inverse_reconstruct_8;
pub(super) use inverse_search::inverse_candidate_ptr;
pub(super) use inverse_search::inverse_sparse_dct_ptr;

/// Sum of absolute Hadamard coefficients for a decimated 8 × 8 region.
#[inline]
pub(super) fn hadamard_cost(residual: [[i32; 4]; 4]) -> i64 {
    #[cfg(all(target_arch = "aarch64", r153_intra_neon))]
    {
        return hadamard_cost_neon(&residual);
    }
    #[cfg(not(all(target_arch = "aarch64", r153_intra_neon)))]
    hadamard_cost_scalar(residual)
}

#[cfg(any(test, not(all(target_arch = "aarch64", r153_intra_neon))))]
fn hadamard_cost_scalar(mut residual: [[i32; 4]; 4]) -> i64 {
    fn butterfly([a, b, c, d]: [i32; 4]) -> [i32; 4] {
        [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
    }
    for row in &mut residual {
        *row = butterfly(*row);
    }
    (0..4)
        .map(|col| {
            i64::from(
                butterfly(residual.map(|row| row[col]))
                    .into_iter()
                    .map(i32::abs)
                    .sum::<i32>(),
            )
        })
        .sum()
}

#[cfg(all(target_arch = "aarch64", r153_intra_neon))]
#[inline]
fn hadamard_cost_neon(residual: &[[i32; 4]; 4]) -> i64 {
    use std::arch::aarch64::*;

    // SAFETY: each load reads four initialized i32 samples. AArch64 has
    // NEON and residuals from the 8- or 10-bit source fit the lane sums.
    unsafe {
        let butterfly = |[a, b, c, d]: [int32x4_t; 4]| {
            let [ab, cd] = [vaddq_s32(a, b), vaddq_s32(c, d)];
            let [ac, bd] = [vsubq_s32(a, b), vsubq_s32(c, d)];
            [
                vaddq_s32(ab, cd), vaddq_s32(ac, bd),
                vsubq_s32(ab, cd), vsubq_s32(ac, bd),
            ]
        };
        let [a, b, c, d] = butterfly(std::array::from_fn(|i| vld1q_s32(residual[i].as_ptr())));
        let lo_ab = vreinterpretq_s64_s32(vtrn1q_s32(a, b));
        let hi_ab = vreinterpretq_s64_s32(vtrn2q_s32(a, b));
        let lo_cd = vreinterpretq_s64_s32(vtrn1q_s32(c, d));
        let hi_cd = vreinterpretq_s64_s32(vtrn2q_s32(c, d));
        let column = [
            vzip1q_s64(lo_ab, lo_cd), vzip1q_s64(hi_ab, hi_cd),
            vzip2q_s64(lo_ab, lo_cd), vzip2q_s64(hi_ab, hi_cd),
        ].map(|value| vreinterpretq_s32_s64(value));
        let [a, b, c, d] = butterfly(column).map(|value| vabsq_s32(value));
        i64::from(vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d))))
    }
}

