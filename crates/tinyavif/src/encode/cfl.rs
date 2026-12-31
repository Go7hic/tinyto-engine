//! AV1 chroma-from-luma prediction and alpha symbols.

use super::range::{RangeReader, RangeWriter};

pub(super) const SIGNS: [u16; 9] = [1418, 2123, 13340, 18405, 26972, 28343, 32294, 32768, 0];
pub(super) const ALPHAS: [[u16; 17]; 6] = [
    [
        7637, 20719, 31401, 32481, 32657, 32688, 32692, 32696, 32700, 32704, 32708, 32712, 32716,
        32720, 32724, 32768, 0,
    ],
    [
        14365, 23603, 28135, 31168, 32167, 32395, 32487, 32573, 32620, 32647, 32668, 32672, 32676,
        32680, 32684, 32768, 0,
    ],
    [
        11532, 22380, 28445, 31360, 32349, 32523, 32584, 32649, 32673, 32677, 32681, 32685, 32689,
        32693, 32697, 32768, 0,
    ],
    [
        26990, 31402, 32282, 32571, 32692, 32696, 32700, 32704, 32708, 32712, 32716, 32720, 32724,
        32728, 32732, 32768, 0,
    ],
    [
        17248, 26058, 28904, 30608, 31305, 31877, 32126, 32321, 32394, 32464, 32516, 32560, 32576,
        32593, 32622, 32768, 0,
    ],
    [
        14738, 21678, 25779, 27901, 29024, 30302, 30980, 31843, 32144, 32413, 32520, 32594, 32622,
        32656, 32660, 32768, 0,
    ],
];

pub(super) struct AlphaCoder {
    signs: [u16; 9],
    magnitudes: [[u16; 17]; 6],
}

impl AlphaCoder {
    pub(super) fn new() -> Self {
        Self {
            signs: SIGNS,
            magnitudes: ALPHAS,
        }
    }

    pub(super) fn write(&mut self, writer: &mut RangeWriter, alphas: [i8; 2]) {
        let signs = alphas.map(|alpha| match alpha {
            0 => 0,
            ..=-1 => 1,
            _ => 2,
        });
        writer.symbol(3 * signs[0] + signs[1] - 1, &mut self.signs);
        for plane in 0..2 {
            if signs[plane] != 0 {
                let context = 3 * (signs[plane] - 1) + signs[1 - plane];
                writer.symbol(
                    usize::from(alphas[plane].unsigned_abs()) - 1,
                    &mut self.magnitudes[context],
                );
            }
        }
    }

    pub(super) fn read(&mut self, reader: &mut RangeReader<'_>) -> [i8; 2] {
        let joint = reader.symbol(&mut self.signs) + 1;
        let signs = [joint / 3, joint % 3];
        std::array::from_fn(|plane| {
            let sign = signs[plane];
            if sign == 0 {
                return 0;
            }
            let context = 3 * (sign - 1) + signs[1 - plane];
            let magnitude = 1 + reader.symbol(&mut self.magnitudes[context]) as i8;
            if sign == 1 {
                -magnitude
            } else {
                magnitude
            }
        })
    }
}

pub(super) fn estimate<const COUNT: usize>(
    luma: &[i32; COUNT],
    pixels: &[[i32; 3]; COUNT],
    [u_dc, v_dc]: [i32; 2],
    energy: i64,
) -> [i8; 2] {
    let mut u_covariance = 0i64;
    let mut v_covariance = 0i64;
    for (&y, &[_, u, v]) in luma.iter().zip(pixels) {
        u_covariance += i64::from(y * (u - u_dc));
        v_covariance += i64::from(y * (v - v_dc));
    }
    [u_covariance, v_covariance].map(|covariance| {
        let magnitude = ((covariance.abs() * 64 + energy / 2) / energy).min(16);
        (covariance.signum() * magnitude) as i8
    })
}

pub(super) fn predict(dc: i32, luma_ac: i32, alpha: i8, sample_max: i32) -> i32 {
    let scaled = i32::from(alpha) * luma_ac;
    (dc + scaled.signum() * ((scaled.abs() + 32) >> 6)).clamp(0, sample_max)
}
