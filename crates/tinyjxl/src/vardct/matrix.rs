use super::transform::{default_bands, Kind};
use super::BitWriter;

pub(crate) const TABLES: usize = 17;
pub(crate) type Bands = [Vec<u16>; 3];

pub(crate) struct Matrices([Option<Bands>; 3]);

impl Matrices {
    pub(crate) fn new() -> Self {
        Self([None, None, None])
    }

    pub(super) fn tuned(bias: i8, chroma: u8, balance: [i16; 2], flatten_b: bool) -> Self {
        let [luma_low, chroma_low] = balance.map(|value| f32::from(value) * 0.01);
        let mut matrices = Self::new();

        if bias == 0 && chroma == 100 && luma_low == 0.0 && chroma_low == 0.0 && !flatten_b {
            return matrices;
        }
        for kind in [Kind::Dct8, Kind::Dct16, Kind::Dct32] {
            let basis = default_bands(kind);
            let table = std::array::from_fn(|c| {
                // Rebalance DCT16/DCT32 X and B base weights relative to Y (ISO library tables
                // make DCT16/32 X and B ~2x weaker relative to Y than DCT8).
                let kind_chroma_boost = if flatten_b && c != 1 {
                    match (kind, c) {
                        (Kind::Dct16, 0) => 1.25,
                        (Kind::Dct16, 2) => 1.35,
                        (Kind::Dct32, 0) => 1.30,
                        (Kind::Dct32, 2) => 1.30,
                        _ => 1.0,
                    }
                } else {
                    1.0
                };
                let scale = if c == 1 {
                    1.0
                } else {
                    f32::from(chroma) * 0.01 * kind_chroma_boost
                };
                let low = if c == 1 { luma_low } else { chroma_low };
                let mut previous = low.exp2();
                let mut encoded = vec![to_half(scale * basis[c][0] * previous / 64.0)];
                for (i, &delta) in basis[c].iter().enumerate().skip(1) {
                    let radius = i as f32 / (basis[c].len() - 1) as f32;
                    let shape = if c == 1 {
                        (f32::from(bias) * 0.02 * radius * radius + low * (1.0 - radius).powi(3))
                            .exp2()
                    } else {
                        (low * (1.0 - radius).powi(3)).exp2()
                    };
                    // Soften the steep ISO library B-channel high-frequency cliff so mid-freq
                    // blue-yellow structure retains SSIM/PSNR without over-coding low-freq B.
                    let base_mult = if c == 2 && flatten_b {
                        multiplier(delta).powf(0.58)
                    } else {
                        multiplier(delta)
                    };
                    let ratio = base_mult * shape / previous;
                    let delta = if ratio >= 1.0 {
                        ratio - 1.0
                    } else {
                        1.0 - ratio.recip()
                    };
                    encoded.push(to_half(delta));
                    previous = shape;
                }
                encoded
            });
            matrices.set(kind, table);
        }
        matrices
    }

    pub(crate) fn for_kind(&self, kind: Kind) -> Option<&Bands> {
        self.0[kind as usize].as_ref()
    }

    pub(crate) fn set(&mut self, kind: Kind, data: Bands) {
        self.0[kind as usize] = Some(data);
    }

    pub(super) fn write(
        &self,
        out: &mut BitWriter,
        used_blocks: Option<&[super::transform::Block]>,
    ) {
        let mut used = [true; 3];
        if let Some(blocks) = used_blocks {
            used.fill(false);
            for block in blocks {
                used[block.kind as usize] = true;
            }
        }
        let is_default = self
            .0
            .iter()
            .enumerate()
            .all(|(i, b)| !used[i] || b.is_none());
        out.put(u16::from(is_default), 1);
        if is_default {
            return;
        }
        for index in 0..TABLES {
            if let Some(bands) = kind_for_table(index)
                .filter(|kind| used[*kind as usize])
                .and_then(|kind| self.for_kind(kind))
            {
                out.put(6, 3); // DCT distance bands.
                out.put((bands[0].len() - 1) as u16, 4);
                for &value in bands.iter().flatten() {
                    out.put(value, 16);
                }
            } else {
                out.put(0, 3); // Library quantization table.
            }
        }
    }
}

pub(crate) fn kind_for_table(index: usize) -> Option<Kind> {
    match index {
        0 => Some(Kind::Dct8),
        4 => Some(Kind::Dct16),
        5 => Some(Kind::Dct32),
        _ => None,
    }
}

pub(crate) fn multiplier(delta: f32) -> f32 {
    if delta > 0.0 {
        1.0 + delta
    } else {
        (1.0 - delta).recip()
    }
}

pub(crate) fn from_half(value: u16) -> f32 {
    let exponent = (value >> 10) & 31;
    let fraction = f32::from(value & 1023);
    let unsigned = match exponent {
        0 => fraction * (1.0 / 16_777_216.0),
        31 => f32::NAN,
        _ => (1.0 + fraction * (1.0 / 1024.0)) * 2.0f32.powi(i32::from(exponent) - 15),
    };
    if value & 0x8000 == 0 {
        unsigned
    } else {
        -unsigned
    }
}

pub(super) fn to_half(value: f32) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let absolute = value.abs();
    if absolute < 2.0f32.powi(-14) {
        return sign | (absolute * 16_777_216.0).round_ties_even() as u16;
    }
    let exponent = ((absolute.to_bits() >> 23) & 255) as i32 - 127;
    let significand = (absolute * 2.0f32.powi(-exponent) * 1024.0).round_ties_even() as u16;
    sign | ((((exponent + 14) as u16) << 10) + significand)
}
