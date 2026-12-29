//! Lossless coefficient coding for 4×4 transforms in 8×8 4:4:4 intra blocks.

#[path = "residual_probability.rs"]
mod probability;

use super::range::{RangeReader, RangeWriter};

const SCAN: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
pub(super) const DC_SIGN: [[[u16; 3]; 3]; 2] = probability::DC_SIGN;

#[derive(Clone, Copy, Default)]
pub(super) struct Neighbor {
    pub(super) level: u8,
    pub(super) dc_sign: i8,
}

pub(super) struct ResidualCoder {
    stride: usize,
    neighbors: Vec<[Neighbor; 3]>,
    skip: [[u16; 3]; 13],
    dc_sign: [[[u16; 3]; 3]; 2],
    coefficients: CoefficientCdfs<6, 3>,
}

impl ResidualCoder {
    pub(super) fn new(coded_width: usize, coded_height: usize) -> Self {
        let stride = coded_width.div_ceil(4);
        Self {
            stride,
            neighbors: vec![[Neighbor::default(); 3]; stride * coded_height.div_ceil(4)],
            skip: probability::TXB_SKIP,
            dc_sign: DC_SIGN,
            coefficients: CoefficientCdfs {
                eob_point: probability::EOB_POINT,
                eob_extra: probability::EOB_EXTRA,
                base_eob: probability::BASE_EOB,
                base_level: probability::BASE_LEVEL,
                base_range: probability::BASE_RANGE,
            },
        }
    }

    pub(super) fn write_coeffs(
        &mut self,
        writer: &mut RangeWriter,
        plane: usize,
        x: usize,
        y: usize,
        coeffs: &[i32; 16],
    ) {
        let (cell, skip_context, dc_context) = self.context(plane, x, y);
        let ptype = usize::from(plane != 0);
        let Some(last) = SCAN.iter().rposition(|&index| coeffs[index] != 0) else {
            writer.symbol(1, &mut self.skip[skip_context]);
            return;
        };
        writer.symbol(0, &mut self.skip[skip_context]);
        self.neighbors[cell][plane] = self.coefficients.write::<4, 16, 36>(
            writer,
            coeffs,
            &SCAN[..=last],
            &mut self.dc_sign[ptype][dc_context],
            ptype,
        );
    }

    pub(super) fn read(
        &mut self,
        reader: &mut RangeReader<'_>,
        plane: usize,
        x: usize,
        y: usize,
    ) -> Option<[i32; 16]> {
        let (cell, skip_context, dc_context) = self.context(plane, x, y);
        if reader.symbol(&mut self.skip[skip_context]) != 0 {
            return Some([0; 16]);
        }
        let ptype = usize::from(plane != 0);
        let (coefficients, _, neighbor) =
            self.coefficients
                .read(reader, &SCAN, &mut self.dc_sign[ptype][dc_context], ptype)?;
        self.neighbors[cell][plane] = neighbor;
        Some(inverse_wht(coefficients))
    }

    fn context(&self, plane: usize, x: usize, y: usize) -> (usize, usize, usize) {
        debug_assert_eq!((x | y) & 3, 0);
        let cell = (y / 4) * self.stride + x / 4;
        let above = if y == 0 {
            Neighbor::default()
        } else {
            self.neighbors[cell - self.stride][plane]
        };
        let left = if x == 0 {
            Neighbor::default()
        } else {
            self.neighbors[cell - 1][plane]
        };
        let skip = if plane == 0 {
            luma_skip_context(above.level, left.level)
        } else {
            // Each 8×8 chroma plane block contains four 4×4 transforms.
            10 + usize::from(above.level != 0) + usize::from(left.level != 0)
        };
        (
            cell,
            skip,
            sign_context(i32::from(above.dc_sign + left.dc_sign)),
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct CoefficientCdfs<const EOB: usize, const EXTRA: usize> {
    pub(super) eob_point: [[u16; EOB]; 2],
    pub(super) eob_extra: [[[u16; 3]; EXTRA]; 2],
    pub(super) base_eob: [[[u16; 4]; 4]; 2],
    pub(super) base_level: [[[u16; 5]; 26]; 2],
    pub(super) base_range: [[[u16; 5]; 21]; 2],
}

impl<const EOB: usize, const EXTRA: usize> CoefficientCdfs<EOB, EXTRA> {
    pub(super) fn read<const COUNT: usize>(
        &mut self,
        reader: &mut RangeReader<'_>,
        scan: &[usize; COUNT],
        dc_sign: &mut [u16; 3],
        ptype: usize,
    ) -> Option<([i32; COUNT], usize, Neighbor)> {
        let point = reader.symbol(&mut self.eob_point[ptype]);
        let last = if point < 2 {
            point
        } else {
            let bits = point - 2;
            (2 << bits)
                | (reader.symbol(&mut self.eob_extra[ptype][bits]) << bits)
                | reader.literal(bits) as usize
        };
        let scan = scan.get(..=last)?;
        let side = 1 << (COUNT.ilog2() / 2);
        let mut levels = [0; COUNT];
        for scan_index in (0..=last).rev() {
            let index = scan[scan_index];
            let base = if scan_index == last {
                let context = eob_context(last, COUNT);
                1 + reader.symbol(&mut self.base_eob[ptype][context])
            } else {
                let context = coeff_base_context(&levels, side, index);
                reader.symbol(&mut self.base_level[ptype][context])
            };
            let mut level = base as u32;
            if base == 3 {
                let context = coeff_br_context(&levels, side, index);
                for _ in 0..4 {
                    let excess = reader.symbol(&mut self.base_range[ptype][context]);
                    level += excess as u32;
                    if excess < 3 {
                        break;
                    }
                }
            }
            levels[index] = level;
        }

        let mut coefficients = [0; COUNT];
        let mut level_sum = 0;
        for &index in scan {
            let mut level = levels[index];
            if level == 0 {
                continue;
            }
            let negative = if index == 0 {
                reader.symbol(dc_sign) != 0
            } else {
                reader.bit()
            };
            if level == 15 {
                let mut bits = 0;
                while !reader.bit() {
                    bits += 1;
                    if bits > 14 {
                        return None;
                    }
                }
                level = 14 + (1 << bits) + reader.literal(bits);
            }
            level_sum += level;
            coefficients[index] = if negative {
                -(level as i32)
            } else {
                level as i32
            };
        }
        Some((
            coefficients,
            last + 1,
            Neighbor {
                level: level_sum.min(7) as u8,
                dc_sign: coefficients[0].signum() as i8,
            },
        ))
    }
    pub(super) fn write<const SIDE: usize, const COUNT: usize, const PADDED: usize>(
        &mut self,
        writer: &mut RangeWriter,
        coeffs: &[i32; COUNT],
        scan: &[usize],
        dc_sign: &mut [u16; 3],
        ptype: usize,
    ) -> Neighbor {
        const {
            assert!(SIDE * SIDE == COUNT);
            assert!((SIDE + 2) * (SIDE + 2) == PADDED);
        }
        let last = scan.len() - 1;
        self.write_eob(writer, ptype, last);
        let log2_side = SIDE.ilog2();
        let mask = SIDE - 1;
        let stride = SIDE + 2;
        let mut padded = [0u32; PADDED];
        for &index in scan {
            let row = index >> log2_side;
            let col = index & mask;
            padded[row * stride + col] = coeffs[index].unsigned_abs();
        }
        for scan_index in (0..=last).rev() {
            let index = scan[scan_index];
            let row = index >> log2_side;
            let col = index & mask;
            let p = row * stride + col;
            let level = padded[p] as usize;
            if scan_index == last {
                let context = eob_context(last, COUNT);
                writer.symbol(level.min(3) - 1, &mut self.base_eob[ptype][context]);
            } else {
                let context = coeff_base_context_padded::<SIDE>(&padded, p, index, row, col);
                writer.symbol(level.min(3), &mut self.base_level[ptype][context]);
            }

            if level >= 3 {
                let context = coeff_br_context_padded::<SIDE>(&padded, p, index, row, col);
                let mut excess = level - 3;
                for _ in 0..4 {
                    writer.symbol(excess.min(3), &mut self.base_range[ptype][context]);
                    if excess < 3 {
                        break;
                    }
                    excess -= 3;
                }
            }
        }

        // Signs and Golomb remainders are read forward after every base level.
        let mut level_sum = 0;
        for &index in scan {
            let coeff = coeffs[index];
            if coeff == 0 {
                continue;
            }
            let level = coeff.unsigned_abs();
            level_sum += level;
            let negative = coeff < 0;
            if index == 0 {
                writer.symbol(usize::from(negative), dc_sign);
            } else {
                writer.bit(negative);
            }
            if level >= 15 {
                let code = level - 14;
                let prefix = code.ilog2() as usize;
                writer.literal(0, prefix);
                writer.literal(code, prefix + 1);
            }
        }

        Neighbor {
            level: level_sum.min(7) as u8,
            dc_sign: coeffs[0].signum() as i8,
        }
    }

    fn write_eob(&mut self, writer: &mut RangeWriter, ptype: usize, last: usize) {
        let point = if last < 2 {
            last
        } else {
            last.ilog2() as usize + 1
        };
        writer.symbol(point, &mut self.eob_point[ptype]);
        if point >= 2 {
            let bits = point - 2;
            let extra = last - (2 << bits);
            writer.symbol(extra >> bits, &mut self.eob_extra[ptype][bits]);
            writer.literal((extra & ((1 << bits) - 1)) as u32, bits);
        }
    }
}

fn eob_context(last: usize, count: usize) -> usize {
    if last == 0 {
        0
    } else if last <= count / 8 {
        1
    } else if last <= count / 4 {
        2
    } else {
        3
    }
}

pub(super) fn sign_context(sum: i32) -> usize {
    match sum {
        ..=-1 => 1,
        0 => 0,
        _ => 2,
    }
}

fn luma_skip_context(above: u8, left: u8) -> usize {
    match (above.min(left), above.max(left)) {
        (0, 0) => 1,
        (0, 1..=3) => 2,
        (0, _) => 3,
        (_, 1..=3) => 4,
        (1..=3, _) => 5,
        _ => 6,
    }
}

#[inline(always)]
fn coeff_base_context_padded<const SIDE: usize>(
    padded: &[u32],
    p: usize,
    index: usize,
    row: usize,
    col: usize,
) -> usize {
    if index == 0 {
        return 0;
    }
    let s = SIDE + 2;
    let magnitude = padded[p + 1].min(3)
        + padded[p + s].min(3)
        + padded[p + s + 1].min(3)
        + padded[p + 2].min(3)
        + padded[p + 2 * s].min(3);
    let offset = match row + col {
        0..=1 => 1,
        2..=3 => 6,
        _ => 21,
    };
    offset + magnitude.div_ceil(2).min(4) as usize
}

#[inline(always)]
fn coeff_br_context_padded<const SIDE: usize>(
    padded: &[u32],
    p: usize,
    index: usize,
    row: usize,
    col: usize,
) -> usize {
    let s = SIDE + 2;
    let magnitude = padded[p + 1] + padded[p + s] + padded[p + s + 1];
    let offset = if index == 0 {
        0
    } else if row < 2 && col < 2 {
        7
    } else {
        14
    };
    // Uncoded Golomb levels cannot affect this context. The sum saturates
    // below the minimum magnitude that needs a Golomb remainder.
    offset + magnitude.div_ceil(2).min(6) as usize
}

fn reference_level(levels: &[u32], side: usize, row: usize, col: usize) -> u32 {
    if row < side && col < side {
        levels[row * side + col]
    } else {
        0
    }
}

fn coeff_base_context(levels: &[u32], side: usize, index: usize) -> usize {
    if index == 0 {
        return 0;
    }
    let row = index / side;
    let col = index % side;
    let magnitude = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]
        .into_iter()
        .map(|(y, x)| reference_level(levels, side, row + y, col + x).min(3))
        .sum::<u32>();
    let offset = match row + col {
        0..=1 => 1,
        2..=3 => 6,
        _ => 21,
    };
    offset + magnitude.div_ceil(2).min(4) as usize
}

fn coeff_br_context(levels: &[u32], side: usize, index: usize) -> usize {
    let row = index / side;
    let col = index % side;
    let magnitude = reference_level(levels, side, row, col + 1)
        + reference_level(levels, side, row + 1, col)
        + reference_level(levels, side, row + 1, col + 1);
    let offset = if index == 0 {
        0
    } else if row < 2 && col < 2 {
        7
    } else {
        14
    };
    // Uncoded Golomb levels cannot affect this context. The sum saturates
    // below the minimum magnitude that needs a Golomb remainder.
    offset + magnitude.div_ceil(2).min(6) as usize
}

/// Rank intra predictions by the sparsity and magnitude of their coefficients,
/// returning both the bit estimate and the computed WHT coefficients so the
/// winning mode does not have to transform the 4×4 block a second time.
pub(super) fn estimate_with_coeffs(samples: [i16; 16]) -> (u32, [i32; 16]) {
    let coeffs = forward_wht(samples);
    let bits = coeffs
        .iter()
        .map(|level| match level.unsigned_abs() {
            0 => 0,
            magnitude => 3 + 2 * magnitude.ilog2(),
        })
        .sum();
    (bits, coeffs)
}

fn forward_wht(samples: [i16; 16]) -> [i32; 16] {
    let mut coeffs = samples.map(i32::from);
    // AV1 inverts rows before columns. The forward lift reverses that order.
    for col in 0..4 {
        let [a, b, c, d] = lift_wht([
            coeffs[col],
            coeffs[4 + col],
            coeffs[8 + col],
            coeffs[12 + col],
        ]);
        coeffs[col] = a;
        coeffs[4 + col] = b;
        coeffs[8 + col] = c;
        coeffs[12 + col] = d;
    }
    for row in coeffs.chunks_exact_mut(4) {
        let lifted = lift_wht([row[0], row[1], row[2], row[3]]);
        row.copy_from_slice(&lifted);
    }
    // At q=0, dequantization supplies the factor of four removed by the
    // decoder's first inverse WHT pass.
    coeffs
}

fn lift_wht([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    let top = a + b;
    let bottom = d - c;
    let midpoint = (top - bottom) >> 1;
    let encoded_c = midpoint - c;
    let encoded_b = midpoint - b;
    [top - encoded_c, encoded_c, bottom + encoded_b, encoded_b]
}

fn inverse_wht(mut values: [i32; 16]) -> [i32; 16] {
    for row in values.chunks_exact_mut(4) {
        row.copy_from_slice(&unlift_wht(*row.first_chunk::<4>().unwrap()));
    }
    for col in 0..4 {
        let inverse = unlift_wht(std::array::from_fn(|row| values[row * 4 + col]));
        for row in 0..4 {
            values[row * 4 + col] = inverse[row];
        }
    }
    values
}

fn unlift_wht([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    let top = a + b;
    let bottom = c - d;
    let middle = (top - bottom) >> 1;
    let y = middle - d;
    let z = middle - b;
    [top - y, y, z, bottom + z]
}
