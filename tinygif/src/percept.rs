//! Perception in fixed point: sRGB to Oklab with integer arithmetic only, so the numbers every
//! lossy decision rests on are the same on every platform (no `powf`, `cbrt` or `exp` of a libm
//! whose last bit differs between targets).
//!
//! A colour becomes `[L, a, b]` in sixteenths of the usual "x100" Oklab scale: black is L 0, white
//! L 1600, and a difference of 16 is one unit of the scale on which a just noticeable difference
//! is about 1. Distances are squared in `f32` after dividing by 16, which is exact.

/// The perceptual coordinates of one colour: L, a, b in sixteenths of the x100 Oklab scale.
pub(crate) type Lab = [i16; 3];

/// sRGB to linear light for each 8-bit value, scaled by 65536 (rounded; generated from the
/// sRGB transfer function and fixed here so no platform's `powf` is involved).
const LINEAR_Q16: [u32; 256] = [
    0, 20, 40, 60, 80, 99, 119, 139, 159, 179, 199, 219, 241, 264, 288, 313, 340, 367, 396, 427,
    458, 491, 526, 562, 599, 637, 677, 718, 761, 805, 851, 898, 947, 997, 1048, 1101, 1156, 1212,
    1270, 1330, 1391, 1453, 1517, 1583, 1651, 1720, 1791, 1863, 1937, 2013, 2090, 2170, 2250, 2333,
    2418, 2504, 2592, 2681, 2773, 2866, 2961, 3058, 3157, 3258, 3360, 3464, 3570, 3678, 3788, 3900,
    4014, 4129, 4247, 4366, 4488, 4611, 4736, 4864, 4993, 5124, 5257, 5392, 5530, 5669, 5810, 5953,
    6099, 6246, 6395, 6547, 6701, 6856, 7014, 7174, 7336, 7500, 7666, 7834, 8004, 8177, 8352, 8529,
    8708, 8889, 9072, 9258, 9446, 9636, 9828, 10022, 10219, 10418, 10619, 10822, 11028, 11236,
    11446, 11658, 11873, 12090, 12309, 12531, 12754, 12981, 13209, 13440, 13673, 13909, 14147,
    14387, 14629, 14874, 15122, 15372, 15624, 15878, 16135, 16394, 16656, 16920, 17187, 17456,
    17727, 18001, 18278, 18556, 18838, 19121, 19408, 19696, 19988, 20281, 20578, 20876, 21178,
    21481, 21788, 22096, 22408, 22722, 23038, 23357, 23679, 24003, 24329, 24659, 24991, 25325,
    25662, 26002, 26344, 26689, 27036, 27387, 27739, 28095, 28453, 28813, 29177, 29543, 29911,
    30283, 30657, 31033, 31413, 31795, 32180, 32567, 32957, 33350, 33746, 34144, 34545, 34949,
    35355, 35765, 36177, 36591, 37009, 37429, 37852, 38278, 38707, 39138, 39572, 40009, 40449,
    40892, 41337, 41786, 42237, 42691, 43147, 43607, 44069, 44534, 45003, 45474, 45947, 46424,
    46904, 47386, 47871, 48360, 48851, 49345, 49842, 50342, 50844, 51350, 51859, 52370, 52884,
    53402, 53922, 54445, 54972, 55501, 56033, 56568, 57106, 57647, 58191, 58738, 59288, 59841,
    60397, 60956, 61518, 62083, 62651, 63222, 63796, 64373, 64953, 65536,
];

/// Linear sRGB to LMS, scaled by 65536.
const TO_LMS: [[i64; 3]; 3] = [
    [27015, 35149, 3372],
    [13887, 44610, 7038],
    [5787, 18463, 41286],
];

/// Cube-rooted LMS to Lab, scaled by 65536.
const TO_LAB: [[i64; 3]; 3] = [
    [13792, 52011, -267],
    [129630, -159160, 29530],
    [1698, 51300, -52997],
];

/// Linear light of an 8-bit sRGB channel, scaled by 65536.
pub(crate) fn linear_q16(channel: u8) -> u32 {
    LINEAR_Q16[usize::from(channel)]
}

/// The 8-bit sRGB value whose linear light is nearest to `linear` (scaled by 65536). Ties go to
/// the darker value.
pub(crate) fn srgb_of_linear(linear: u32) -> u8 {
    let at = LINEAR_Q16.partition_point(|&value| value < linear);
    if at == 0 {
        return 0;
    }
    if at >= 256 {
        return 255;
    }
    let (below, above) = (LINEAR_Q16[at - 1], LINEAR_Q16[at]);
    if linear - below <= above - linear {
        (at - 1) as u8
    } else {
        at as u8
    }
}

/// The floor of the cube root of `v`, for values below 2^51.
fn icbrt(v: u64) -> u64 {
    let mut root = 0u64;
    for bit in (0..17).rev() {
        let candidate = root | (1 << bit);
        if candidate * candidate * candidate <= v {
            root = candidate;
        }
    }
    root
}

pub(crate) fn lab_of_rgb(rgb: [u8; 3]) -> Lab {
    let lin = [
        i64::from(linear_q16(rgb[0])),
        i64::from(linear_q16(rgb[1])),
        i64::from(linear_q16(rgb[2])),
    ];
    let mut root = [0i64; 3];
    for (out, row) in root.iter_mut().zip(&TO_LMS) {
        let lms = ((row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2] + 32768) >> 16).max(0);
        // cbrt(lms / 2^16) * 2^16 = cbrt(lms * 2^32)
        *out = icbrt((lms as u64) << 32) as i64;
    }
    let mut lab = [0i16; 3];
    for (out, row) in lab.iter_mut().zip(&TO_LAB) {
        let q16 = (row[0] * root[0] + row[1] * root[1] + row[2] * root[2] + 32768) >> 16;
        *out = ((q16 * 1600 + 32768) >> 16) as i16;
    }
    lab
}

/// A Lab as `f32` on the x100 scale (exact: a division by 16).
#[inline(always)]
pub(crate) fn lab_f32(lab: Lab) -> [f32; 3] {
    [
        f32::from(lab[0]) * (1.0 / 16.0),
        f32::from(lab[1]) * (1.0 / 16.0),
        f32::from(lab[2]) * (1.0 / 16.0),
    ]
}

/// Squared distance of two Labs in sixteenths squared, exactly.
#[inline(always)]
pub(crate) fn distance2(a: Lab, b: Lab) -> u32 {
    let (dl, da, db) = (
        i32::from(a[0]) - i32::from(b[0]),
        i32::from(a[1]) - i32::from(b[1]),
        i32::from(a[2]) - i32::from(b[2]),
    );
    (dl * dl + da * da + db * db) as u32
}

/// Squared error of two sRGB colours summed over the channels, in 8-bit units.
#[inline(always)]
pub(crate) fn rgb_error2(a: [u8; 3], b: [u8; 3]) -> u32 {
    let d = |x: u8, y: u8| u32::from(x.abs_diff(y)).pow(2);
    d(a[0], b[0]) + d(a[1], b[1]) + d(a[2], b[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(rgb: [u8; 3]) -> [f64; 3] {
        let lin = |c: u8| {
            let c = f64::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let (r, g, b) = (lin(rgb[0]), lin(rgb[1]), lin(rgb[2]));
        let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
        let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
        let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
        [
            100.0 * (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s),
            100.0 * (1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s),
            100.0 * (0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s),
        ]
    }

    #[test]
    fn fixed_point_follows_the_float_conversion() {
        let mut state = 12345u64;
        let mut worst = 0.0f64;
        for step in 0..4000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rgb = if step < 8 {
                [
                    (step & 1) as u8 * 255,
                    (step >> 1 & 1) as u8 * 255,
                    (step >> 2 & 1) as u8 * 255,
                ]
            } else {
                [
                    (state >> 33) as u8,
                    (state >> 41) as u8,
                    (state >> 49) as u8,
                ]
            };
            let lab = lab_of_rgb(rgb);
            let want = reference(rgb);
            for channel in 0..3 {
                worst = worst.max((f64::from(lab[channel]) / 16.0 - want[channel]).abs());
            }
        }
        // Within about a tenth of a unit of the x100 scale everywhere.
        assert!(worst < 0.15, "worst difference {worst}");
    }

    #[test]
    fn grey_ramp_and_inverse() {
        assert_eq!(lab_of_rgb([0, 0, 0]), [0, 0, 0]);
        let white = lab_of_rgb([255, 255, 255]);
        assert!((1598..=1602).contains(&white[0]) && white[1].abs() <= 2 && white[2].abs() <= 2);
        let mut last = -1;
        for v in 0..=255u8 {
            let l = lab_of_rgb([v, v, v])[0];
            assert!(l >= last);
            last = l;
            assert_eq!(srgb_of_linear(linear_q16(v)), v);
        }
        assert_eq!(srgb_of_linear(0), 0);
        assert_eq!(srgb_of_linear(70000), 255);
    }

    #[test]
    fn cube_roots() {
        for v in [0u64, 1, 7, 8, 9, 26, 27, 28, 1 << 32, (1 << 49) - 1] {
            let root = icbrt(v);
            assert!(root * root * root <= v);
            assert!((root + 1) * (root + 1) * (root + 1) > v);
        }
    }
}
