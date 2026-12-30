//! HEVC integer transforms, quantization and inverse reconstruction.

use super::{cabac::Cabac, residual::{hide_signs, ResidualContexts, Scan}, EncodeOptions};

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon))]
#[path = "inverse_neon.rs"]
mod inverse_neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
#[path = "forward_neon.rs"]
mod forward_neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
#[path = "quantization_bands.rs"]
mod quantization_bands;

#[cfg(r350_joint_projection)]
#[path = "projection_variants.rs"]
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

struct CoeffPools {
    n4: Vec<*mut std::mem::MaybeUninit<[[i32; 4]; 4]>>,
    n8: Vec<*mut std::mem::MaybeUninit<[[i32; 8]; 8]>>,
    n16: Vec<*mut std::mem::MaybeUninit<[[i32; 16]; 16]>>,
    n32: Vec<*mut std::mem::MaybeUninit<[[i32; 32]; 32]>>,
}

impl CoeffPools {
    const CAP_N4: usize = 128;
    const CAP_N8: usize = 96;
    const CAP_N16: usize = 48;
    const CAP_N32: usize = 24;

    const fn new() -> Self {
        Self {
            n4: Vec::new(),
            n8: Vec::new(),
            n16: Vec::new(),
            n32: Vec::new(),
        }
    }
}

impl Drop for CoeffPools {
    fn drop(&mut self) {
        for ptr in self.n4.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 4]; 4]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n8.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 8]; 8]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n16.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 16]; 16]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
        for ptr in self.n32.drain(..) {
            // SAFETY: every cached pointer came from `Box::<MaybeUninit<[[i32; 32]; 32]>>::into_raw`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

std::thread_local! {
    static COEFF_POOLS: std::cell::RefCell<CoeffPools> = const {
        std::cell::RefCell::new(CoeffPools::new())
    };
}

pub(super) struct CoeffBuf<const N: usize>(std::ptr::NonNull<[[i32; N]; N]>);

// SAFETY: `CoeffBuf<N>` uniquely owns an initialized `[[i32; N]; N]` buffer;
// moving or sharing across threads never touches the originating thread's TLS pool.
unsafe impl<const N: usize> Send for CoeffBuf<N> {}
unsafe impl<const N: usize> Sync for CoeffBuf<N> {}

impl<const N: usize> CoeffBuf<N> {
    #[inline]
    fn alloc_raw() -> *mut [[i32; N]; N] {
        let pooled = COEFF_POOLS
            .try_with(|cell| {
                let mut pools = cell.try_borrow_mut().ok()?;
                match N {
                    4 => pools.n4.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    8 => pools.n8.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    16 => pools.n16.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    32 => pools.n32.pop().map(|p| p.cast::<[[i32; N]; N]>()),
                    _ => None,
                }
            })
            .ok()
            .flatten();
        pooled.unwrap_or_else(|| {
            Box::into_raw(Box::<[[i32; N]; N]>::new_uninit()).cast::<[[i32; N]; N]>()
        })
    }

    #[inline]
    pub(super) fn new(value: [[i32; N]; N]) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: `alloc_raw` returns a valid uniquely-owned `[[i32; N]; N]` allocation.
        unsafe {
            ptr.write(value);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(super) fn from_ref(src: &[[i32; N]; N]) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: `src` and `ptr` are non-overlapping valid `[[i32; N]; N]` buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<i32>(), ptr.cast::<i32>(), N * N);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(super) unsafe fn from_slice_ptr(src: *const i32) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: caller guarantees `src` points to `N * N` initialized `i32`s disjoint from `ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(src, ptr.cast::<i32>(), N * N);
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }

    #[inline]
    pub(super) fn dc(value: i32) -> Self {
        let ptr = Self::alloc_raw();
        // SAFETY: all-zero bytes initialize `[[i32; N]; N]`, and `N >= 1` in all HEVC TUs.
        unsafe {
            std::ptr::write_bytes(ptr, 0, 1);
            if N > 0 {
                (*ptr)[0][0] = value;
            }
            Self(std::ptr::NonNull::new_unchecked(ptr))
        }
    }
}

impl<const N: usize> std::ops::Deref for CoeffBuf<N> {
    type Target = [[i32; N]; N];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `self.0` is always non-null, aligned, and initialized for the lifetime of `Self`.
        unsafe { self.0.as_ref() }
    }
}

impl<const N: usize> std::ops::DerefMut for CoeffBuf<N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `&mut self` guarantees exclusive access to the owned allocation.
        unsafe { self.0.as_mut() }
    }
}

impl<const N: usize> AsRef<[[i32; N]; N]> for CoeffBuf<N> {
    #[inline(always)]
    fn as_ref(&self) -> &[[i32; N]; N] {
        self
    }
}

impl<const N: usize> AsMut<[[i32; N]; N]> for CoeffBuf<N> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [[i32; N]; N] {
        self
    }
}

impl<const N: usize> Clone for CoeffBuf<N> {
    #[inline]
    fn clone(&self) -> Self {
        Self::from_ref(self)
    }
}

impl<const N: usize> Drop for CoeffBuf<N> {
    #[inline]
    fn drop(&mut self) {
        let ptr = self.0.as_ptr();
        let recycled = COEFF_POOLS
            .try_with(|cell| {
                let Ok(mut pools) = cell.try_borrow_mut() else {
                    return false;
                };
                match N {
                    4 if pools.n4.len() < CoeffPools::CAP_N4 => {
                        pools.n4.push(ptr.cast());
                        true
                    }
                    8 if pools.n8.len() < CoeffPools::CAP_N8 => {
                        pools.n8.push(ptr.cast());
                        true
                    }
                    16 if pools.n16.len() < CoeffPools::CAP_N16 => {
                        pools.n16.push(ptr.cast());
                        true
                    }
                    32 if pools.n32.len() < CoeffPools::CAP_N32 => {
                        pools.n32.push(ptr.cast());
                        true
                    }
                    _ => false,
                }
            })
            .unwrap_or(false);
        if !recycled {
            // SAFETY: `ptr` came from `Box::<[[i32; N]; N]>::new_uninit`.
            unsafe {
                drop(Box::from_raw(
                    ptr.cast::<std::mem::MaybeUninit<[[i32; N]; N]>>(),
                ));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn coeff_buf_pool_reuses_allocations_and_clones_cleanly() {
    assert_eq!(
        std::mem::size_of::<Option<CoeffBuf<16>>>(),
        std::mem::size_of::<usize>()
    );
    fn check<const N: usize>(cap: usize) {
        let first = CoeffBuf::<N>::dc(42);
        assert_eq!(first[0][0], 42);
        assert_eq!(first[N - 1][N - 1], 0);
        let addr = first.as_ptr() as usize;
        let mut cloned = first.clone();
        assert_ne!(cloned.as_ptr() as usize, addr);
        assert_eq!(cloned[0][0], 42);
        cloned[0][0] = -7;
        assert_eq!(first[0][0], 42);
        drop(first);
        let reused = CoeffBuf::<N>::new([[9; N]; N]);
        assert_eq!(reused.as_ptr() as usize, addr);
        assert_eq!(reused[N - 1][N - 1], 9);
        drop(cloned);
        drop(reused);
        let batch: Vec<_> = (0..cap + 8)
            .map(|i| CoeffBuf::<N>::dc(i as i32))
            .collect();
        for (i, buf) in batch.iter().enumerate() {
            assert_eq!(buf[0][0], i as i32);
        }
        drop(batch);
    }
    check::<4>(CoeffPools::CAP_N4);
    check::<8>(CoeffPools::CAP_N8);
    check::<16>(CoeffPools::CAP_N16);
    check::<32>(CoeffPools::CAP_N32);
}

pub(super) struct VariantSlot<const N: usize> {
    present: bool,
    buf: std::mem::MaybeUninit<[[i32; N]; N]>,
}

impl<const N: usize> VariantSlot<N> {
    #[inline(always)]
    pub(super) const fn empty() -> Self {
        Self {
            present: false,
            buf: std::mem::MaybeUninit::uninit(),
        }
    }

    #[inline(always)]
    pub(super) fn is_some(&self) -> bool {
        self.present
    }

    #[inline(always)]
    pub(super) fn as_ref(&self) -> Option<&[[i32; N]; N]> {
        if self.present {
            // SAFETY: `self.present` is only set after `self.buf` is fully initialized.
            Some(unsafe { self.buf.assume_init_ref() })
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn as_mut(&mut self) -> Option<&mut [[i32; N]; N]> {
        if self.present {
            // SAFETY: `self.present` is only set after `self.buf` is fully initialized.
            Some(unsafe { self.buf.assume_init_mut() })
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn get_or_init_from(&mut self, src: &[[i32; N]; N]) -> &mut [[i32; N]; N] {
        if !self.present {
            // SAFETY: `src` is an initialized `[[i32; N]; N]` disjoint from `self.buf`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.buf.as_mut_ptr().cast::<[i32; N]>(),
                    N,
                );
            }
            self.present = true;
        }
        // SAFETY: initialized above or on a prior call.
        unsafe { self.buf.assume_init_mut() }
    }

    #[inline(always)]
    pub(super) fn init_zero(&mut self) -> &mut [[i32; N]; N] {
        // SAFETY: all-zero bytes represent a valid `[[i32; N]; N]`.
        unsafe {
            std::ptr::write_bytes(self.buf.as_mut_ptr(), 0, 1);
            self.present = true;
            self.buf.assume_init_mut()
        }
    }

    #[inline(always)]
    pub(super) fn set(&mut self, value: [[i32; N]; N]) {
        self.buf.write(value);
        self.present = true;
    }

    #[inline(always)]
    pub(super) fn clear(&mut self) {
        self.present = false;
    }

    #[inline(always)]
    pub(super) fn to_coeff_buf(&self) -> Option<CoeffBuf<N>> {
        self.as_ref().map(CoeffBuf::from_ref)
    }

    #[inline(always)]
    pub(super) fn to_box(&self) -> Option<Box<[[i32; N]; N]>> {
        if !self.present {
            return None;
        }
        let mut boxed = Box::<[[i32; N]; N]>::new_uninit();
        // SAFETY: `self.present` guarantees `self.buf` is initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.buf.as_ptr().cast::<[i32; N]>(),
                boxed.as_mut_ptr().cast::<[i32; N]>(),
                N,
            );
            Some(boxed.assume_init())
        }
    }
}

pub(super) fn quantize_variants<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    baseline: &mut [[i32; N]; N],
    prepared: Option<&[[i64; N]; N]>,
    temporal_ac_bias: Option<u16>,
) -> [Option<Box<[[i32; N]; N]>>; 8] {
    let mut slots = [const { VariantSlot::empty() }; 8];
    quantize_variants_into(
        residual, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, None, baseline, prepared, temporal_ac_bias,
        &mut slots,
    );
    std::array::from_fn(|i| slots[i].to_box())
}

pub(super) fn quantize_variants_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    still_trellis: Option<(super::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    prepared: Option<&[[i64; N]; N]>,
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    for slot in out.iter_mut() {
        slot.clear();
    }
    let step = 64 * N as i64 * i64::from(scale);
    let first = residual[0][0];
    if kind == Kind::Dct && residual.iter().flatten().all(|&sample| sample == first) {
        // AC basis rows sum to zero. A lone DC level also cannot hide a sign.
        baseline.fill([0; N]);
        let dc = i64::from(first) * 4096 * (N * N) as i64;
        baseline[0][0] = (((dc.abs() + step / 2) / step) * dc.signum()) as i32;
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
    if prepared.is_none() && depth == 8 && group_search.is_none() {
        let use_i32_dct = kind == Kind::Dct && matches!(N, 8 | 16 | 32) && fast_dct() == 2;
        #[cfg(r300_forward_four)]
        let use_i32_four = N == 4 && kind != Kind::Skip;
        #[cfg(not(r300_forward_four))]
        let use_i32_four = false;
        if use_i32_dct || use_i32_four {
            quantize_variants_i32_into(
                residual, scale, options, kind, rdoq, scan, ac, group,
                staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
                group_refinement, low_frequency, baseline, temporal_ac_bias, out,
            );
            return;
        }
    }
    if let Some(coefficients) = prepared {
        quantize_variants_i64_prepared_into(
            coefficients, scale, options, kind, depth, rdoq, scan, ac, group,
            staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
            group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
        );
    } else {
        quantize_variants_i64_unprepared_into(
            residual, scale, options, kind, depth, rdoq, scan, ac, group,
            staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
            group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
#[inline(never)]
fn quantize_variants_i32_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let kind = if N == 4 { kind } else { Kind::Dct };
    let mut generated = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let transformed: &[[i32; N]; N] = if N == 4 {
        #[cfg(r300_forward_four)]
        {
            // SAFETY: N == 4, so [[i32; N]; N] and [[i32; 4]; 4] have identical layout.
            let block = unsafe { &*(residual as *const [[i32; N]; N] as *const [[i32; 4]; 4]) };
            let small = forward_neon::forward_four_i32(block, kind);
            // SAFETY: N == 4, writing [[i32; 4]; 4] initializes all N*N elements of generated.
            unsafe {
                generated.as_mut_ptr().cast::<[[i32; 4]; 4]>().write(small);
                generated.assume_init_ref()
            }
        }
        #[cfg(not(r300_forward_four))]
        {
            unreachable!("four-point i32 transform requires r300_forward_four")
        }
    } else {
        // SAFETY: caller guarantees N in {8, 16, 32}; forward_into_i32_ptr initializes all N*N elements.
        unsafe {
            forward_neon::forward_into_i32_ptr(residual, generated.as_mut_ptr().cast::<[i32; N]>());
            generated.assume_init_ref()
        }
    };
    quantize_variants_with_into::<i32, N>(
        transformed, scale, options, kind, 8, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, None, None, baseline, temporal_ac_bias, out,
    );
}

#[inline(never)]
fn quantize_variants_i64_prepared_into<const N: usize>(
    transformed: &[[i64; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    still_trellis: Option<(super::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    quantize_variants_with_into::<i64, N>(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
    );
}

#[inline(never)]
fn quantize_variants_i64_unprepared_into<const N: usize>(
    residual: &[[i32; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    still_trellis: Option<(super::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let mut generated = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
    let transformed: &[[i64; N]; N] = {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon))]
        if kind == Kind::Dct && depth == 8 && matches!(N, 8 | 16 | 32) && fast_dct() == 2 {
            // SAFETY: forward_into_ptr initializes all N*N elements of generated.
            unsafe {
                forward_neon::forward_into_ptr(residual, generated.as_mut_ptr().cast::<[i64; N]>());
                generated.assume_init_ref()
            }
        } else {
            let buf = generated.write([[0; N]; N]);
            variant_transform(residual, buf, kind, depth);
            buf
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon)))]
        {
            let buf = generated.write([[0; N]; N]);
            variant_transform(residual, buf, kind, depth);
            buf
        }
    };
    quantize_variants_i64_prepared_into(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, still_trellis, baseline, temporal_ac_bias, out,
    );
}

#[cfg(test)]
fn quantize_variants_with<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
) -> [Option<Box<[[i32; N]; N]>>; 8] {
    let mut slots = [const { VariantSlot::empty() }; 8];
    quantize_variants_with_into::<T, N>(
        transformed, scale, options, kind, depth, rdoq, scan, ac, group,
        staged, targeted, scaling, suffix_strength, suffix_rate, shrink_rate,
        group_refinement, low_frequency, group_search, None, baseline, temporal_ac_bias, &mut slots,
    );
    std::array::from_fn(|i| slots[i].to_box())
}

#[inline(always)]
fn quantize_variants_with_into<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    scale: i32,
    options: EncodeOptions,
    kind: Kind,
    depth: u8,
    rdoq: bool,
    scan: super::residual::Scan,
    ac: i64,
    group: i64,
    staged: bool,
    targeted: bool,
    scaling: ScalingList,
    suffix_strength: i64,
    suffix_rate: i64,
    shrink_rate: i64,
    group_refinement: Option<(GroupRefinement, i64)>,
    low_frequency: usize,
    group_search: Option<&super::residual::ResidualGroupSearch>,
    still_trellis: Option<(super::residual::LiveTrellis, bool)>,
    baseline: &mut [[i32; N]; N],
    temporal_ac_bias: Option<u16>,
    out: &mut [VariantSlot<N>; 8],
) {
    let step = 64 * N as i64 * i64::from(scale);
    let exact_rounding = rdoq && fast_rdoq();
    let reciprocals = if cfg!(r149_reciprocal) { quant_reciprocals::<N>(scale) } else { None };
    let sparse_eight_projection = || {
        #[cfg(r356_residual_shapes)]
        {
            crate::preset::hot_tuning().sparse_eight_projection()
        }
        #[cfg(not(r356_residual_shapes))]
        {
            false
        }
    };
    let mut active_rows = [0u32; N];
    let sparse_projection = cfg!(r187_sparse_projection)
        && (N >= 16 || N == 8 && sparse_eight_projection())
        && kind == Kind::Dct && (ac != 0 || group != 0);
    let track_active = sparse_projection || (N >= 8 && kind == Kind::Dct);
    let step_unit = 4 * N as i64 * i64::from(scale);
    let factors = if N <= 4 { None } else { scaling.factors() };
    let scale_div = (N / 8).max(1);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
    let bands = (depth == 8 && kind != Kind::Skip
        && (temporal_ac_bias.is_none() || temporal_ac_bias == Some(171))
        && matches!(N, 4 | 8 | 16 | 32) && quantization_bands::enabled())
        .then(|| quantization_bands::for_step(step, options.dead_zone || temporal_ac_bias.is_some(), rdoq))
        .flatten();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
    // Four-point scaling is always flat, so all four AC thresholds
    // can use a single vector broadcast even on a non-flat picture.
    let vector_rows = bands.is_some() && (N == 4 || quantization_bands::vector_rows::enabled(N));
    let quantize_at = |v: usize, u: usize| -> i32 {
        let value = transformed[v][u].to_i64();
        let factor = match factors {
            Some(table) => table[v / scale_div][u / scale_div],
            None => 16,
        };
        let step = step_unit * i64::from(factor);
        let round = if u == 0 && v == 0 {
            step / 2
        } else if let Some(bias) = temporal_ac_bias {
            // This scope only increases the AC dead zone. Existing
            // quantizer masks remain conservative for this rounding.
            step / 512 * i64::from(bias)
        } else if options.dead_zone {
            step / 512 * 171
        } else {
            step / 2
        };
        let biased = value.abs() + round;
        if biased < step {
            return 0;
        }
        let magnitude = if cfg!(r300_level_one) && biased - step < step {
            1
        } else {
            reciprocals.filter(|_| factor >= 16)
                .map_or_else(|| biased / step, |(row, shift)| {
                    reciprocal_level(biased, step, row[usize::from(factor)], shift)
                })
        };
        let magnitude = if rdoq && magnitude > 0 && (u != 0 || v != 0) {
            if exact_rounding {
                choose_level_fast(value.abs(), magnitude, step)
            } else {
                choose_level(value.abs(), magnitude, step)
            }
        } else {
            magnitude
        };
        (magnitude * value.signum()) as i32
    };
    let quantized_block = {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows))]
        {
            if let Some(bands) = bands {
                if vector_rows {
                    T::classify_block(
                        transformed,
                        baseline,
                        bands,
                        scaling,
                        |v, row, single, mut retry| {
                            let mut active = single;
                            while retry != 0 {
                                let u = retry.trailing_zeros() as usize;
                                retry &= retry - 1;
                                let level = quantize_at(v, u);
                                row[u] = level;
                                if track_active && level != 0 {
                                    active |= 1 << u;
                                }
                            }
                            if track_active {
                                active_rows[v] = active;
                            }
                        },
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands, r353_quant_rows)))]
        {
            false
        }
    };
    if !quantized_block {
        for (v, row) in baseline.iter_mut().enumerate() {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant, r344_quant_bands))]
            if let Some(bands) = bands {
                // Each scaling row increases from left to right. DC has its own rounding.
                let first = if v == 0 { ((step + 1) / 2) as u64 }
                    else { u64::from(bands[usize::from(scaling.factor::<N>(0, v))].one) };
                let mut possible = T::possibly_nonzero(&transformed[v], first);
                let mut active = 0u32;
                row.fill(0);
                while possible != 0 {
                    let u = possible.trailing_zeros() as usize;
                    possible &= possible - 1;
                    if u == 0 && v == 0 {
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1;
                        }
                        continue;
                    }
                    let factor = match factors {
                        Some(table) => table[v / scale_div][u / scale_div],
                        None => 16,
                    };
                    let bounds = bands[usize::from(factor)];
                    let value = transformed[v][u].to_i64();
                    let magnitude = value.unsigned_abs();
                    if magnitude >= u64::from(bounds.check_adjacent) {
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1 << u;
                        }
                    } else if magnitude >= u64::from(bounds.one) {
                        row[u] = value.signum() as i32;
                        active |= 1 << u;
                    }
                }
                if track_active {
                    active_rows[v] = active;
                }
                continue;
            }
            let use_mask = matches!(N, 4 | 8 | 16 | 32) && kind != Kind::Skip;
            if use_mask && step > 0 {
                // Scaling factors are at least 16 and non-decreasing along each row.
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r222_sparse_quant))]
                {
                    let threshold = quant_row_threshold::<N>(
                        step, scaling, v, options.dead_zone, rdoq, temporal_ac_bias,
                    );
                    let mut possible = T::possibly_nonzero(&transformed[v], threshold);
                    let mut active = 0u32;
                    row.fill(0);
                    while possible != 0 {
                        let u = possible.trailing_zeros() as usize;
                        possible &= possible - 1;
                        let level = quantize_at(v, u);
                        row[u] = level;
                        if track_active && level != 0 {
                            active |= 1 << u;
                        }
                    }
                    if track_active {
                        active_rows[v] = active;
                    }
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r198_zero_rows, not(r222_sparse_quant)))]
                if matches!(N, 16 | 32) && kind == Kind::Dct
                    && T::row_is_below(&transformed[v], ((step + 1) / 2) as u64)
                {
                    row.fill(0);
                    continue;
                }
            }
            let mut active = 0u32;
            for (u, dst) in row.iter_mut().enumerate() {
                let level = quantize_at(v, u);
                *dst = level;
                if track_active && level != 0 {
                    active |= 1 << u;
                }
            }
            if track_active {
                active_rows[v] = active;
            }
        }
    }
    // With no AC coefficient, neither projection nor sign hiding can
    // change a 4x4 block. Keep optional group searches on the full path.
    let simple_four = N == 4 && group_search.is_none() && group_refinement.is_none();
    if (simple_four || N >= 8 && !(targeted && N == 8))
        && (if track_active {
            active_rows[0] & !1 == 0 && active_rows[1..].iter().all(|&row| row == 0)
        } else {
            baseline[0][1..].iter().chain(baseline[1..].iter().flatten()).all(|&level| level == 0)
        })
    {
        // Pruning leaves position zero alone, and this scan has no sign to hide.
        return;
    }
    let (occupied_groups, sign_groups) = if track_active {
        let mut occupied = 0u64;
        let mut eligible = 0u64;
        for (gy, rows) in active_rows.chunks_exact(4).enumerate() {
            let [r0, r1, r2, r3] = [rows[0], rows[1], rows[2], rows[3]];
            let active = r0 | r1 | r2 | r3;
            if active == 0 {
                continue;
            }
            for gx in 0..N / 4 {
                let s = 4 * gx;
                if (active >> s) & 15 != 0 {
                    let bit = 1u64 << (gy * (N / 4) + gx);
                    occupied |= bit;
                    if options.hide_signs {
                        let gmask = ((r0 >> s) & 15)
                            | (((r1 >> s) & 15) << 4)
                            | (((r2 >> s) & 15) << 8)
                            | (((r3 >> s) & 15) << 12);
                        // Sign hiding requires last - first >= 4, which is impossible with < 2 coefficients.
                        if gmask & (gmask - 1) != 0 {
                            eligible |= bit;
                        }
                    }
                }
            }
        }
        (Some(occupied), options.hide_signs.then_some(eligible))
    } else {
        (None, None)
    };
    let sign_mask = sign_groups.unwrap_or_else(|| u64::MAX >> (64 - (N / 4).pow(2)));
    let repair_signs = |levels: &mut [[i32; N]; N]| -> u64 {
        if sign_mask == 0 {
            0
        } else {
            T::hide_signs_in(transformed, levels, step, scan, scaling, sign_mask)
        }
    };
    let project_into = |ac, group, slot: &mut VariantSlot<N>| {
        slot.clear();
        if kind == Kind::Skip || ac == 0 && (group == 0 || N < 8) {
            return;
        }
        if ac != 0 {
            let mut try_coefficient = |v: usize, u: usize| {
                let level = baseline[v][u];
                if level == 0 || u + v == 0 {
                    return;
                }
                let magnitude = i64::from(level.unsigned_abs());
                let value = transformed[v][u].to_i64().abs();
                let step = step * i64::from(scaling.factor::<N>(u, v)) / 16;
                let corrected = value - magnitude * step;
                let saving = value.pow(2) - corrected.pow(2);
                // Preserve low-frequency structure. Higher coordinates can pay
                // a larger rate penalty for keeping weak detail.
                let weight = match u + v {
                    0..=2 => 1,
                    3..=5 => 2,
                    _ => 3,
                };
                let bits = 2 + i64::from(magnitude.ilog2());
                if saving <= step.pow(2) / 512 * ac * bits * weight {
                    slot.get_or_init_from(baseline)[v][u] = 0;
                }
            };
            for v in 0..N {
                if sparse_projection {
                    let mut active = active_rows[v];
                    while active != 0 {
                        let u = active.trailing_zeros() as usize;
                        try_coefficient(v, u);
                        active &= active - 1;
                    }
                } else {
                    for u in 0..N {
                        try_coefficient(v, u);
                    }
                }
            }
        }
        if group != 0 && N >= 8 {
            for &(gx, gy) in scan.groups(N / 4).iter().rev() {
                if gx + gy == 0 {
                    continue;
                }
                let [start_x, start_y] = [4 * gx, 4 * gy];
                // The AC pass only clears levels. An empty baseline group
                // stays empty until the sign repair after projection.
                if sparse_projection && active_rows[start_y..start_y + 4].iter()
                    .all(|&row| row >> start_x & 15 == 0)
                {
                    continue;
                }
                let levels = slot.as_ref().unwrap_or(baseline);
                let mut saving = 0i64;
                let mut bits = 0i64;
                for y in start_y..start_y + 4 {
                    for x in start_x..start_x + 4 {
                        let level = i64::from(levels[y][x]);
                        if level != 0 {
                            let value = transformed[y][x].to_i64();
                            let step = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                            saving += value.pow(2) - (value - level * step).pow(2);
                            bits += 2 + i64::from(level.unsigned_abs().ilog2());
                        }
                    }
                }
                if bits != 0 && saving <= step.pow(2) / 256 * group * (bits + 3) {
                    let levels = slot.get_or_init_from(baseline);
                    for row in &mut levels[start_y..start_y + 4] {
                        row[start_x..start_x + 4].fill(0);
                    }
                }
            }
        }
        if let Some(levels) = slot.as_mut() {
            if options.hide_signs {
                repair_signs(levels);
            }
        }
    };
    let [trial, weaker, a, b, c, flat, empty, combined] = out;
    #[cfg(r350_joint_projection)]
    let proj_dirty = if depth == 8 && kind == Kind::Dct && matches!(N, 8 | 16 | 32)
        && ac >= 2 && group >= 2 && projection_variants::enabled(staged)
    {
        let active = sparse_projection.then_some(&active_rows);
        #[cfg(r355_reference_motion)]
        let dedup = staged && crate::preset::hot_tuning().project_dedup();
        #[cfg(not(r355_reference_motion))]
        let dedup = false;
        Some(if staged {
            T::project_with_dirty_dedup_into::<N, true>(
                baseline, transformed, step, scaling, active, ac, group, dedup, trial, weaker,
            )
        } else {
            T::project_with_dirty_dedup_into::<N, false>(
                baseline, transformed, step, scaling, active, ac, group, false, trial, weaker,
            )
        })
    } else {
        None
    };
    #[cfg(not(r350_joint_projection))]
    let proj_dirty: Option<[u64; 2]> = None;
    if proj_dirty.is_none() {
        project_into(ac, group, trial);
        if staged {
            project_into(ac / 2, group / 2, weaker);
        }
    }
    let targeted_groups = targeted && N == 8 && kind != Kind::Skip;
    let sign_hidden = (cfg!(r182_reuse_targeted_sign) && targeted_groups && options.hide_signs)
        .then(|| {
            let mut levels = *baseline;
            let changed = repair_signs(&mut levels);
            (levels, changed)
        });
    if targeted_groups {
        let base_src = sign_hidden.as_ref().map_or(&*baseline, |(l, _)| l);
        for (slot, (gx, gy)) in [(&mut *a, (1, 0)), (&mut *b, (0, 1)), (&mut *c, (1, 1))] {
            let group_rows = &baseline[gy * 4..gy * 4 + 4];
            if !group_rows.iter().any(|r| r[gx * 4..gx * 4 + 4].iter().any(|&l| l != 0)) {
                continue;
            }
            let candidate = slot.get_or_init_from(base_src);
            for row in &mut candidate[gy * 4..gy * 4 + 4] {
                row[gx * 4..gx * 4 + 4].fill(0);
            }
            if options.hide_signs && sign_hidden.is_none() {
                T::hide_signs_in(
                    transformed,
                    candidate,
                    step,
                    scan,
                    scaling,
                    u64::MAX >> (64 - (N / 4).pow(2)),
                );
            }
        }
    }
    if low_frequency != 0 && kind == Kind::Dct {
        compact_frequency_trials_into(
            baseline, transformed, step, scan, scaling, low_frequency,
            options.hide_signs, track_active.then_some(&active_rows), sign_mask,
            flat, empty,
        );
    } else if targeted && N == 8 && kind == Kind::Dct {
        let nz = baseline.iter().flatten().filter(|&&x| x != 0).count();
        if nz > 1 && baseline[0][0] != 0 {
            flat.init_zero()[0][0] = baseline[0][0];
        }
        if (1..=4).contains(&nz) {
            let _ = empty.init_zero();
        }
    }
    let mut a_delta = None;
    if suffix_rate > 0 && kind == Kind::Dct {
        a.clear();
        a_delta = trim_rate_suffix_into(
            transformed, baseline, scan, step, scaling, suffix_rate, occupied_groups, a,
        );
    }
    if N >= 16 && suffix_strength > 0 && kind == Kind::Dct {
        c.clear();
        if let Some(mut trimmed) = trim_scan_suffix(transformed, *baseline, scan, step, scaling, suffix_strength) {
            if options.hide_signs {
                repair_signs(&mut trimmed);
            }
            c.set(trimmed);
        }
    }
    let mut b_dirty = None;
    if shrink_rate > 0 && N >= 16 && kind == Kind::Dct {
        b.clear();
        let active = track_active.then_some(&active_rows);
        b_dirty = shrink_weak_levels_into(transformed, baseline, step, scaling, shrink_rate, active, b);
    }
    #[cfg(r364_joint_pruning)]
    if N >= 16 && suffix_rate > 0 && shrink_rate > 0 && joint_pruning_enabled(N) {
        if let (Some(tail), Some(weak)) = (a.as_ref(), b.as_ref()) {
            combine_pruning_into(tail, weak, track_active.then_some(&active_rows), combined);
        }
    }
    let baseline_changed = if let Some((levels, changed)) = sign_hidden {
        *baseline = levels;
        changed
    } else if options.hide_signs {
        repair_signs(baseline)
    } else {
        0
    };
    if options.hide_signs {
        let repair_delta = |levels: &mut [[i32; N]; N], dirty: u64, repair_mask: u64| {
            let mut inherit = baseline_changed & !dirty;
            let groups_per_row = N / 4;
            while inherit != 0 {
                let g = inherit.trailing_zeros() as usize;
                inherit &= inherit - 1;
                let gx = 4 * (g % groups_per_row);
                let gy = 4 * (g / groups_per_row);
                for dy in 0..4 {
                    levels[gy + dy][gx..gx + 4].copy_from_slice(&baseline[gy + dy][gx..gx + 4]);
                }
            }
            let repair_active = repair_mask & sign_mask;
            if repair_active != 0 {
                T::hide_signs_in(transformed, levels, step, scan, scaling, repair_active);
            }
        };
        if let Some(dirty) = proj_dirty {
            if let Some(levels) = trial.as_mut() {
                repair_delta(levels, dirty[0], dirty[0]);
            }
            if let Some(levels) = weaker.as_mut() {
                repair_delta(levels, dirty[1], dirty[1]);
            }
        }
        if let (Some(levels), Some((dirty, repair))) = (a.as_mut(), a_delta) {
            repair_delta(levels, dirty, repair);
        }
        if let (Some(levels), Some(dirty)) = (b.as_mut(), b_dirty) {
            repair_delta(levels, dirty, dirty);
        }
        if let Some(levels) = combined.as_mut() {
            repair_signs(levels);
        }
    }
    if let Some(refined) = group_refinement
        .filter(|(setting, _)| kind == Kind::Dct && N >= usize::from(setting.min_side))
        .and_then(|(setting, lambda)| {
            refine_residual_groups(transformed, baseline, step, scaling, scan,
                                   setting, lambda, options.hide_signs)
        })
    {
        b.set(refined);
        b_dirty = None;
    }
    let allow_group_search = match still_trellis {
        Some((_, true)) => kind != Kind::Skip,
        _ => kind == Kind::Dct && scan == Scan::Diagonal,
    };
    if let Some(refined) = group_search.filter(|_| allow_group_search)
        .and_then(|search| {
            T::run_group_search(
                transformed, search, baseline, step, scaling, scan, depth,
                still_trellis.map(|(policy, _)| policy),
            )
        })
    {
        b.set(refined);
        b_dirty = None;
    }
    let dirty: [Option<u64>; 8] = [
        proj_dirty.map(|d| d[0]),
        proj_dirty.map(|d| d[1]),
        a_delta.map(|(d, _)| d),
        b_dirty,
        None,
        None,
        None,
        None,
    ];
    let occ_valid = track_active && group_refinement.is_none() && group_search.is_none() && !targeted_groups;
    let occ = occupied_groups.unwrap_or(0);
    let compare_rows = if occ_valid {
        (0..N).rev().find(|&r| active_rows[r] != 0).map_or(0, |r| r + 1)
    } else {
        N
    };
    let matrices_equal = |x: &[[i32; N]; N], y: &[[i32; N]; N], dx: Option<u64>, dy: Option<u64>| -> bool {
        match (dx, dy) {
            (Some(mx), Some(my)) => {
                groups_equal_rev(x, y, mx ^ my) && groups_equal_rev(x, y, mx & my)
            }
            _ if occ_valid => groups_equal_rev(x, y, occ),
            _ => x[..compare_rows] == y[..compare_rows],
        }
    };
    if combined.as_ref().is_some_and(|levels| {
        a.as_ref().is_some_and(|al| matrices_equal(al, levels, dirty[2], None))
            || b.as_ref().is_some_and(|bl| matrices_equal(bl, levels, dirty[3], None))
    }) {
        combined.clear();
    }
    for (slot, &d) in out.iter_mut().zip(&dirty) {
        if slot.as_ref().is_some_and(|levels| matrices_equal(levels, baseline, d, Some(0))) {
            slot.clear();
        }
    }
    // Earlier unrestricted slots (0, 1, 2, 4) share the loosest guard. Any later
    // slot with identical levels cannot strictly beat their best_cost.
    for j in 1..out.len() {
        let Some(cand) = out[j].as_ref() else { continue; };
        let dj = dirty[j];
        let dup = (0..j).any(|i| {
            (matches!(i, 0 | 1 | 2 | 4) || (i == 5 && j == 6))
                && out[i].as_ref().is_some_and(|prev| matrices_equal(prev, cand, dirty[i], dj))
        });
        if dup {
            out[j].clear();
        }
    }
}

#[inline(always)]
fn group_equal<const N: usize>(a: &[[i32; N]; N], b: &[[i32; N]; N], g: usize) -> bool {
    let groups_per_row = N / 4;
    let gx = 4 * (g % groups_per_row);
    let gy = 4 * (g / groups_per_row);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if gx + 4 <= N && gy + 4 <= N {
        use std::arch::aarch64::*;
        // SAFETY: `gx + 4 <= N` and `gy + 4 <= N`, so all four 4-lane loads stay in bounds.
        unsafe {
            let d0 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy).as_ptr().add(gx)),
            );
            let d1 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 1).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 1).as_ptr().add(gx)),
            );
            let d2 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 2).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 2).as_ptr().add(gx)),
            );
            let d3 = veorq_s32(
                vld1q_s32(a.get_unchecked(gy + 3).as_ptr().add(gx)),
                vld1q_s32(b.get_unchecked(gy + 3).as_ptr().add(gx)),
            );
            let any = vreinterpretq_u64_s32(vorrq_s32(vorrq_s32(d0, d1), vorrq_s32(d2, d3)));
            return (vgetq_lane_u64::<0>(any) | vgetq_lane_u64::<1>(any)) == 0;
        }
    }
    a[gy][gx..gx + 4] == b[gy][gx..gx + 4]
        && a[gy + 1][gx..gx + 4] == b[gy + 1][gx..gx + 4]
        && a[gy + 2][gx..gx + 4] == b[gy + 2][gx..gx + 4]
        && a[gy + 3][gx..gx + 4] == b[gy + 3][gx..gx + 4]
}

#[inline(always)]
fn groups_equal_rev<const N: usize>(a: &[[i32; N]; N], b: &[[i32; N]; N], mut mask: u64) -> bool {
    while mask != 0 {
        let g = (63 - mask.leading_zeros()) as usize;
        mask &= !(1u64 << g);
        if !group_equal(a, b, g) {
            return false;
        }
    }
    true
}

#[cfg(r364_joint_pruning)]
#[inline(always)]
fn joint_pruning_enabled(side: usize) -> bool {
    crate::preset::hot_tuning().combine_levels_enabled(side)
}

#[cfg(r364_joint_pruning)]
fn combine_pruning_into<const N: usize>(
    tail: &[[i32; N]; N],
    weak: &[[i32; N]; N],
    active_rows: Option<&[u32; N]>,
    out: &mut VariantSlot<N>,
) {
    out.clear();
    let mut differs_from_tail = false;
    if let Some(rows) = active_rows {
        for (y, &mask) in rows.iter().enumerate() {
            let mut m = mask;
            while m != 0 {
                let x = m.trailing_zeros() as usize;
                m &= m - 1;
                let tail_level = tail[y][x];
                let weak_level = weak[y][x];
                if tail_level == 0 {
                    if weak_level != 0 {
                        out.get_or_init_from(weak)[y][x] = 0;
                    }
                } else {
                    differs_from_tail |= weak_level != tail_level;
                }
            }
        }
    } else {
        for (y, (tail_row, weak_row)) in tail.iter().zip(weak).enumerate() {
            for (x, (&tail_level, &weak_level)) in tail_row.iter().zip(weak_row).enumerate() {
                if tail_level == 0 {
                    if weak_level != 0 {
                        out.get_or_init_from(weak)[y][x] = 0;
                    }
                } else {
                    differs_from_tail |= weak_level != tail_level;
                }
            }
        }
    }
    if !differs_from_tail {
        out.clear();
    }
}

#[cfg(all(test, r364_joint_pruning))]
fn combine_pruning<const N: usize>(
    tail: &[[i32; N]; N], weak: &[[i32; N]; N],
) -> Option<Box<[[i32; N]; N]>> {
    let mut slot = VariantSlot::empty();
    combine_pruning_into(tail, weak, None, &mut slot);
    slot.to_box()
}

#[cfg(all(test, r364_joint_pruning))]
#[test]
fn combined_pruning_keeps_the_shorter_scan_and_reduces_earlier_levels() {
    let tail = [[7, 3], [0, 0]];
    let weak = [[7, 2], [0, -1]];
    assert_eq!(*combine_pruning(&tail, &weak).unwrap(), [[7, 2], [0, 0]]);
    assert!(combine_pruning(&tail, &tail).is_none());
    assert!(combine_pruning(&tail, &[[7, 3], [0, -1]]).is_none());
}

#[cfg(test)]
#[test]
fn reciprocal_quantizer_matches_boundary_divisions() {
    fn check<const SIDE: usize>() {
        for qp in 0..=75 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            let (row, shift) = quant_reciprocals::<SIDE>(scale).unwrap();
            for factor in 16..=255 {
                let step = 4 * SIDE as i64 * i64::from(scale) * factor as i64;
                for level in [1, 2, 3, 7, 16, 31, 100, 32767] {
                    for error in [-1, 0, 1, step / 2] {
                        let value = level * step + error;
                        assert_eq!(reciprocal_level(value, step, row[factor], shift), value / step);
                    }
                }
            }
        }
        assert!(quant_reciprocals::<SIDE>(31).is_none());
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}


#[inline(never)]
fn compact_frequency_trials_into<T: TransformedCoeff, const N: usize>(
    baseline: &[[i32; N]; N],
    transformed: &[[T; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    low_frequency: usize,
    sign_hiding: bool,
    active_rows: Option<&[u32; N]>,
    sign_mask: u64,
    out_flat: &mut VariantSlot<N>,
    out_dc: &mut VariantSlot<N>,
) {
    // The low-order trial preserves the block mean and the selected
    // low-frequency detail. Rate and reconstruction still decide.
    out_flat.clear();
    out_dc.clear();
    let removed = if let Some(rows) = active_rows {
        if low_frequency >= N {
            false
        } else {
            let hi_mask = u32::MAX << low_frequency;
            rows[..low_frequency].iter().any(|&m| m & hi_mask != 0)
                || rows[low_frequency..].iter().any(|&m| m != 0)
        }
    } else {
        baseline[..low_frequency].iter().flat_map(|row| &row[low_frequency..])
            .chain(baseline[low_frequency..].iter().flatten()).any(|&level| level != 0)
    };
    if removed {
        let flat = out_flat.init_zero();
        for (row, source) in flat[..low_frequency].iter_mut().zip(baseline) {
            row[..low_frequency].copy_from_slice(&source[..low_frequency]);
        }
        if sign_hiding {
            let low_groups = low_frequency.div_ceil(4);
            let groups_per_row = N / 4;
            let limit = low_groups.min(groups_per_row);
            let mut low_mask = 0u64;
            for gy in 0..limit {
                for gx in 0..limit {
                    low_mask |= 1u64 << (gy * groups_per_row + gx);
                }
            }
            let mask = low_mask & sign_mask;
            if mask != 0 {
                T::hide_signs_in(transformed, flat, step, scan, scaling, mask);
            }
        }
    }
    let compact = out_flat.as_ref().unwrap_or(baseline);
    if low_frequency > 1 && baseline[0][0] != 0 && compact[0][1..low_frequency].iter()
        .chain(compact[1..low_frequency].iter().flat_map(|row| &row[..low_frequency])).any(|&level| level != 0)
    {
        out_dc.init_zero()[0][0] = baseline[0][0];
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GroupRefinement {
    pub qp: u8,
    pub strength: u16,
    pub min_side: u8,
    pub alternatives: u8,
    pub modes: u8,
}

#[derive(Clone, Copy)]
struct GroupChange {
    origin: [usize; 2],
    minus_one: u16,
    clear: bool,
    estimate: i64,
}

fn refine_residual_groups<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N], baseline: &[[i32; N]; N], step: i64,
    scaling: ScalingList, scan: Scan, setting: GroupRefinement, lambda: i64, sign_hiding: bool,
) -> Option<[[i32; N]; N]> {
    let weight = (lambda * i64::from(setting.strength) / 100)
        .saturating_mul((4096 * N as i64).pow(2));
    let step_at = |x, y| step * i64::from(scaling.factor::<N>(x, y)) / 16;
    let points = scan.points();
    let mut shortlist: [Option<GroupChange>; 4] = [None; 4];
    let slots = usize::from(setting.alternatives).min(shortlist.len());
    let mut offer = |change: GroupChange| {
        if change.estimate <= 0 { return; }
        if let Some(slot) = shortlist[..slots].iter()
            .position(|entry| entry.is_none_or(|other| change.estimate > other.estimate)) {
            shortlist.copy_within(slot..slots - 1, slot + 1);
            shortlist[slot] = Some(change);
        }
    };
    for &(gx, gy) in scan.groups(N / 4) {
        let origin = [4 * gx, 4 * gy];
        if baseline[origin[1]..origin[1] + 4].iter()
            .all(|row| row[origin[0]..origin[0] + 4] == [0; 4])
        {
            continue;
        }
        let mut drop_distortion = 0;
        let mut drop_bits = 0;
        let mut mask = 0;
        let mut shrink_gain = 0;
        for (index, (dx, dy)) in points.into_iter().enumerate() {
            let (x, y) = (origin[0] + dx, origin[1] + dy);
            let magnitude = i64::from(baseline[y][x].unsigned_abs());
            if magnitude == 0 || x + y == 0 {
                continue;
            }
            let value = transformed[y][x].to_i64().abs();
            let step = step_at(x, y);
            let error = value - magnitude * step;
            drop_distortion += value.pow(2) - error.pow(2);
            drop_bits += 2 + i64::from(magnitude.ilog2());
            if setting.modes & 1 != 0 {
                let saved = if magnitude <= 2 { 2 } else { 1 };
                let difference = step * (2 * error + step);
                let gain = weight.saturating_mul(saved).saturating_sub(difference);
                if gain > 0 {
                    mask |= 1 << index;
                    shrink_gain += gain;
                }
            }
        }
        if mask != 0 {
            offer(GroupChange { origin, minus_one: mask, clear: false, estimate: shrink_gain });
        }
        if setting.modes & 2 != 0 && drop_bits != 0 && gx + gy != 0 {
            let estimate = weight.saturating_mul(drop_bits + 1).saturating_sub(drop_distortion);
            offer(GroupChange { origin, minus_one: 0, clear: true, estimate });
        }
    }
    shortlist[0]?;
    let start = ResidualContexts::new(setting.qp, sign_hiding, true);
    let bits = |levels: &[[i32; N]; N]| {
        let mut ctx = start;
        let mut counter = Cabac::counter(384);
        ctx.write_block(&mut counter, levels, true, scan, None, false);
        counter.rounded_bits(384)
    };
    let original_bits = bits(baseline);
    let mut best = None;
    let mut best_gain = 0;
    let mut evaluate = |changes: &[GroupChange]| {
        let mut levels = *baseline;
        for change in changes {
            let [left, top] = change.origin;
            for (index, (x, y)) in points.into_iter().enumerate() {
                let level = &mut levels[top + y][left + x];
                if change.clear { *level = 0; }
                else if change.minus_one & (1 << index) != 0 { *level -= level.signum(); }
            }
        }
        if sign_hiding {
            T::hide_signs_in(
                transformed,
                &mut levels,
                step,
                scan,
                scaling,
                u64::MAX >> (64 - (N / 4).pow(2)),
            );
        }
        let saved = original_bits - bits(&levels);
        if saved <= 0 { return; }
        let difference = changes.iter().flat_map(|change| {
            points.into_iter().map(|(dx, dy)| {
                let [left, top] = change.origin;
                let (x, y) = (left + dx, top + dy);
                let step = step_at(x, y);
                let wanted = transformed[y][x].to_i64();
                let before = wanted - i64::from(baseline[y][x]) * step;
                let after = wanted - i64::from(levels[y][x]) * step;
                after.pow(2) - before.pow(2)
            })
        }).sum::<i64>();
        let gain = weight.saturating_mul(saved).saturating_sub(difference);
        if gain > best_gain {
            best_gain = gain;
            best = Some(levels);
        }
    };
    let mut combined = [shortlist[0]?; 4];
    let mut count = 0;
    for change in shortlist.into_iter().flatten() {
        evaluate(std::slice::from_ref(&change));
        if !combined[..count].iter().any(|selected| selected.origin == change.origin) {
            combined[count] = change;
            count += 1;
        }
    }
    if count > 1 && setting.modes & 4 != 0 {
        evaluate(&combined[..count]);
    }
    best
}

#[cfg(test)]
mod group_refinement_tests {
    use super::*;

    #[test]
    fn refinement_preserves_dc_and_saves_coefficient_syntax() {
        let step = 32768;
        let scan = Scan::Diagonal;
        let setting = GroupRefinement {
            qp: 22, strength: 100, min_side: 16, alternatives: 4, modes: 7,
        };
        let mut base = [[0; 16]; 16];
        for (x, y, level) in [(0, 0, 5), (1, 0, -2), (4, 0, 1), (5, 0, -1),
                              (4, 2, 1), (0, 4, -1), (1, 5, 1)] {
            base[y][x] = level;
        }
        let target = base.map(|row| row.map(|level| i64::from(level) * step));
        hide_signs(&target, &mut base, step, scan, ScalingList::FLAT);
        let chosen = refine_residual_groups(&target, &base, step, ScalingList::FLAT,
                                           scan, setting, 12, true).unwrap();
        assert_eq!(chosen[0][0], base[0][0]);
        let bits = |levels: &[[i32; 16]; 16]| {
            let mut contexts = ResidualContexts::new(setting.qp, true, true);
            let mut counter = Cabac::counter(384);
            contexts.write_block(&mut counter, levels, true, scan, None, false);
            counter.rounded_bits(384)
        };
        assert!(bits(&chosen) < bits(&base));
        let mut parity_checked = chosen;
        hide_signs(&target, &mut parity_checked, step, scan, ScalingList::FLAT);
        assert_eq!(chosen, parity_checked);
    }
}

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

include!("inverse_search.rs");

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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "aarch64", r153_intra_neon))]
    #[test]
    fn vector_hadamard_preserves_the_scalar_cost() {
        for block in [
            [[1023; 4]; 4],
            [[-1023; 4]; 4],
            [[-1023, 1023, -1023, 1023]; 4],
            [[1023, -1023, -1023, 1023]; 4],
        ] {
            assert_eq!(hadamard_cost(block), hadamard_cost_scalar(block));
        }
        let mut state = 8137u32;
        for _ in 0..4096 {
            let block = std::array::from_fn(|_| std::array::from_fn(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 20) % 2047) as i32 - 1023
            }));
            assert_eq!(hadamard_cost(block), hadamard_cost_scalar(block));
        }
    }

    #[test]
    fn rate_suffix_keeps_the_strong_leading_levels() {
        let step = 262_144;
        let mut live = [[0; 8]; 8];
        live[0][0] = 3;
        live[0][1] = -8;
        live[7][7] = 1;
        let transformed = live.map(|row| row.map(|level| i64::from(level) * step));
        let diagonal = super::super::residual::Scan::Diagonal;

        assert!(trim_rate_suffix(
            &transformed, &live, diagonal, step, ScalingList::FLAT, 1, None,
        ).is_none());
        let (trimmed, _, _) = trim_rate_suffix(
            &transformed, &live, diagonal, step, ScalingList::FLAT, 64, None,
        ).unwrap();
        let (trimmed_sparse, _, _) = trim_rate_suffix(
            &transformed, &live, diagonal, step, ScalingList::FLAT, 64, Some(0b1001),
        ).unwrap();
        live[7][7] = 0;
        assert_eq!(*trimmed, live);
        assert_eq!(*trimmed_sparse, live);
    }

    #[test]
    fn scaling_factors_preserve_the_rounded_matrix() {
        fn check<const N: usize>() {
            for (intra, base) in [(false, INTER), (true, INTRA)] {
                for mix in 0..=MAX_SCALING_MIX {
                    let list = ScalingList { mix, intra };
                    for y in 0..N {
                        for x in 0..N {
                            let expected = if N <= 4 {
                                16
                            } else {
                                let factor = u16::from(base[y / (N / 8)][x / (N / 8)] - 16);
                                16 + ((factor * u16::from(mix) + 50) / 100) as u8
                            };
                            assert_eq!(list.factor::<N>(x, y), expected);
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

    #[test]
    fn fast_level_choice_matches_adjacent_level_search() {
        for step in [1, 2, 3, 7, 16, 33, 127, 1024, 34_967, 67_443_112] {
            for level in 1..=256 {
                for parts in -256..=341 {
                    let value = level * step + parts * step / 512;
                    assert_eq!(choose_level_fast(value, level, step), choose_level(value, level, step));
                }
            }
        }
    }

    #[test]
    fn contiguous_forward_matches_scalar_at_eight_bit_extremes() {
        fn compare<const N: usize>() {
            let mut state = 123_456_789u32;
            let varied = std::array::from_fn(|_| std::array::from_fn(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % 511) as i32 - 255
            }));
            for data in [varied, [[-255; N]; N], [[255; N]; N]] {
                let expected = forward(data, Kind::Dct);
                assert_eq!(forward_dct::<N, false>(data), expected);
                assert_eq!(forward_dct::<N, true>(data), expected);
            }
        }
        compare::<8>();
        compare::<16>();
        compare::<32>();
    }

    #[test]
    fn contiguous_inverse_matches_scalar_rounding_and_clipping() {
        fn compare<const N: usize>() {
            let mut state = 123456789u32;
            for depth in [8, 10] {
                for scale in [40, 57, 181, 3648, 14_592] {
                    for limit in [2, 31, 511, 4095] {
                        let coefficients: [[i32; N]; N] = std::array::from_fn(|_| {
                            std::array::from_fn(|_| {
                                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                ((state >> 16) as i32 % (2 * limit + 1)) - limit
                            })
                        });
                        let rows = vertical(coefficients, scale, Kind::Dct, depth);
                        let expected = std::array::from_fn(|y| {
                            std::array::from_fn(|x| horizontal(&rows[y], x, Kind::Dct, depth))
                        });
                        assert_eq!(inverse(coefficients, scale, Kind::Dct, depth), expected);
                    }
                }
            }
        }
        compare::<8>();
        compare::<16>();
        compare::<32>();
    }

    #[test]
    fn sparse_and_folded_inverse_match_contiguous_transform() {
        fn compare<const N: usize>() {
            let mut random = 1u32;
            for depth in [8, 10] {
                for scale in [40, 57, 228, 512, 3648, 14_592] {
                    for scaling in [ScalingList::FLAT, ScalingList { mix: 125, intra: false }] {
                        for modulus in [1, 3, 31] {
                            let levels = std::array::from_fn::<_, N, _>(|_| std::array::from_fn(|_| {
                                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                if (random >> 8) % modulus == 0 { (random >> 16) as i32 % 8191 - 4095 } else { 0 }
                            }));
                            let expected = inverse_dct(&levels, scale, depth, scaling);
                            assert_eq!(inverse_sparse_dct(&levels, scale, depth, scaling), expected);
                            assert_eq!(inverse_folded_dct(&levels, scale, depth, scaling), expected);
                        }
                    }
                }
            }
        }
        compare::<8>();
        compare::<16>();
        compare::<32>();
    }
}

fn trim_scan_suffix<T: TransformedCoeff, const N: usize>(
    transformed: &[[T; N]; N],
    baseline: [[i32; N]; N],
    scan: super::residual::Scan,
    base_step: i64,
    scaling: ScalingList,
    strength: i64,
) -> Option<[[i32; N]; N]> {
    let order = scan.groups(N / 4);
    let mut distortion = 0i64;
    let mut rate = 0i64;
    let mut best = None;
    let bit_weight = base_step.pow(2) / 512 * strength;
    // A retained low-frequency group keeps DC available. Charge the
    // distortion across the complete suffix for each candidate end.
    for (index, &(gx, gy)) in order.iter().enumerate().skip(1).rev() {
        let mut nz = 0;
        let mut coordinate_cost = 0;
        for y in gy * 4..gy * 4 + 4 {
            for x in gx * 4..gx * 4 + 4 {
                let level = i64::from(baseline[y][x]);
                if level == 0 {
                    continue;
                }
                let step = base_step * i64::from(scaling.factor::<N>(x, y)) / 16;
                let actual = transformed[y][x].to_i64();
                distortion += actual.pow(2) - (actual - level * step).pow(2);
                nz += 1;
                coordinate_cost += 2 + i64::from(level.unsigned_abs().ilog2());
            }
        }
        if nz == 0 {
            continue;
        }
        // The group flag and the last-position information put a fixed
        // cost on otherwise sparse groups. Candidate distortion is
        // evaluated again after inverse scaling and reconstruction.
        rate += coordinate_cost + 2;
        let gain = bit_weight * rate - distortion;
        if gain > best.map_or(0, |(gain, _)| gain) {
            best = Some((gain, index));
        }
    }
    let (_, last_removed_group) = best?;
    let mut result = baseline;
    for &(gx, gy) in &order[last_removed_group..] {
        for row in &mut result[gy * 4..gy * 4 + 4] {
            row[gx * 4..gx * 4 + 4].fill(0);
        }
    }
    Some(result)
}

#[test]
fn skip_quantizer_matches_full_search_and_sign_hiding() {
    for qp in 0..=51 {
        let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
        for dead_zone in [false, true] {
            for rdoq in [false, true] {
                for hide_signs in [false, true] {
                    let options = EncodeOptions {
                        dead_zone,
                        hide_signs,
                        ..EncodeOptions::default()
                    };
                    for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                        // Exercise every legal signed 8-bit residual in every
                        // position, including DC and both sides of zero.
                        for seed in -255..=255 {
                            let input: [[i32; 4]; 4] = std::array::from_fn(|y| {
                                std::array::from_fn(|x| {
                                    (seed + 255 + 29 * x as i32 + 47 * y as i32) % 511 - 255
                                })
                            });
                            let reference =
                                quantize_pair(input, scale, options, Kind::Skip, rdoq, scan, 0, 0)
                                    .0;
                            assert_eq!(
                                quantize_skip(&input, scale, options, rdoq, scan),
                                Some(reference)
                            );
                        }
                    }
                }
            }
        }
    }
    let options = EncodeOptions::default();
    for (value, scale) in [(256, 40), (-1023, 45), (9, 83), (1, 36)] {
        let input = [[value; 4]; 4];
        assert!(quantize_skip(&input, scale, options, true, Scan::Diagonal).is_none());
        assert_eq!(
            quantize_block(input, scale, options, Kind::Skip, true, Scan::Diagonal),
            quantize_pair(
                input,
                scale,
                options,
                Kind::Skip,
                true,
                Scan::Diagonal,
                0,
                0
            )
            .0
        );
    }
}

#[test]
fn four_point_trials_keep_dc_and_check_every_ac_position() {
    let mut input = [[0; 4]; 4];
    input[1][0] = 1; // Bypass the constant-input shortcut.
    let step = 64 * 4 * 40;
    for i in 0..16 {
        let mut prepared = [[0i64; 4]; 4];
        prepared[0][0] = -step;
        if i != 0 {
            prepared[i / 4][i % 4] = 2 * step;
        }
        let mut levels = [[0; 4]; 4];
        let trials = quantize_variants(
            &input, 40, EncodeOptions::default(), Kind::Dct, 8, true, Scan::Diagonal,
            2, 2, true, true, ScalingList::FLAT, 0, 1, 0, None, 1, None,
            &mut levels, Some(&prepared), None,
        );
        assert_eq!(levels[0][0], -1);
        if i == 0 {
            assert!(trials.iter().all(Option::is_none));
        } else {
            assert_eq!(levels[i / 4][i % 4], 2);
            assert!(trials.iter().flatten().any(|trial| {
                trial[0][0] == -1 && trial.as_flattened()[1..].iter().all(|&v| v == 0)
            }));
        }
    }
}

#[test]
fn i32_quantize_variants_pipeline_matches_i64_bit_exact() {
    fn check<const N: usize>(kind: Kind) {
        let mut state = (0x9e37_79b9u32).wrapping_mul(N as u32 + 17);
        let scales = [40, 57, 160, 576, 3648];
        let scalings = [
            ScalingList::FLAT,
            ScalingList { mix: 65, intra: true },
            ScalingList { mix: 125, intra: false },
        ];
        let scans = [Scan::Diagonal, Scan::Horizontal, Scan::Vertical];
        for (case, &scale) in scales.iter().enumerate() {
            let residual: [[i32; N]; N] = std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let raw = ((state >> 16) % 511) as i32 - 255;
                    if case == 0 && (x + y) % 2 == 0 {
                        raw
                    } else if case == 1 {
                        raw / 4
                    } else {
                        raw
                    }
                })
            });
            let transformed_i64 = forward(residual, kind);
            let transformed_i32: [[i32; N]; N] = transformed_i64.map(|row| {
                row.map(|v| i32::try_from(v).expect("8-bit forward transform fits i32"))
            });
            let scaling = scalings[case % scalings.len()];
            let scan = scans[case % scans.len()];
            for dead_zone in [false, true] {
                for rdoq in [false, true] {
                    for hide_signs in [false, true] {
                        let options = EncodeOptions {
                            dead_zone,
                            hide_signs,
                            ..EncodeOptions::default()
                        };
                        for temporal_ac_bias in [None, Some(140), Some(171), Some(256)] {
                            let staged = case % 2 == 0;
                            let targeted = N == 8 && case % 2 == 1;
                            let ac = if case % 2 == 0 { 40 } else { 0 };
                            let group = if case % 2 == 0 { 40 } else { 0 };
                            let suffix_strength = if N >= 16 && case == 2 { 24 } else { 0 };
                            let suffix_rate = if case == 1 || case == 3 { 32 } else { 0 };
                            let shrink_rate = if N >= 16 && case == 3 { 24 } else { 0 };
                            let low_frequency = if N >= 16 && case == 0 { 4 } else { 0 };
                            let group_refinement = (N >= 16 && case == 4 && kind == Kind::Dct).then_some((
                                GroupRefinement {
                                    qp: 26,
                                    strength: 100,
                                    min_side: 16,
                                    alternatives: 2,
                                    modes: 7,
                                },
                                12,
                            ));
                            let mut base_i64 = [[77; N]; N];
                            let trials_i64 = quantize_variants(
                                &residual,
                                scale,
                                options,
                                kind,
                                8,
                                rdoq,
                                scan,
                                ac,
                                group,
                                staged,
                                targeted,
                                scaling,
                                suffix_strength,
                                suffix_rate,
                                shrink_rate,
                                group_refinement,
                                low_frequency,
                                None,
                                &mut base_i64,
                                Some(&transformed_i64),
                                temporal_ac_bias,
                            );
                            let mut base_unprepared = [[77; N]; N];
                            let trials_unprepared = quantize_variants(
                                &residual,
                                scale,
                                options,
                                kind,
                                8,
                                rdoq,
                                scan,
                                ac,
                                group,
                                staged,
                                targeted,
                                scaling,
                                suffix_strength,
                                suffix_rate,
                                shrink_rate,
                                group_refinement,
                                low_frequency,
                                None,
                                &mut base_unprepared,
                                None,
                                temporal_ac_bias,
                            );
                            assert_eq!(base_unprepared, base_i64);
                            assert_eq!(trials_unprepared, trials_i64);

                            let mut base_direct_i32 = [[77; N]; N];
                            let trials_direct_i32 = quantize_variants_with::<i32, N>(
                                &transformed_i32,
                                scale,
                                options,
                                kind,
                                8,
                                rdoq,
                                scan,
                                ac,
                                group,
                                staged,
                                targeted,
                                scaling,
                                suffix_strength,
                                suffix_rate,
                                shrink_rate,
                                group_refinement,
                                low_frequency,
                                None,
                                &mut base_direct_i32,
                                temporal_ac_bias,
                            );
                            assert_eq!(base_direct_i32, base_i64);
                            assert_eq!(trials_direct_i32, trials_i64);
                        }
                    }
                }
            }
        }
    }
    check::<4>(Kind::Dct);
    check::<4>(Kind::Dst);
    check::<8>(Kind::Dct);
    check::<16>(Kind::Dct);
    check::<32>(Kind::Dct);
}
