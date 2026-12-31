//! Directional deringing for one 4:4:4 tile with a shared frame strength.

use super::Cdef;
use crate::{encode::EncodedBlock, DecodeError};

const OFFSETS: [[(isize, isize); 2]; 8] = [
    [(1, -1), (2, -2)],
    [(1, 0), (2, -1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, 1)],
    [(1, 1), (2, 2)],
    [(0, 1), (1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (-1, 2)],
];

const fn bins(row: usize, col: usize) -> [usize; 8] {
    [
        row + col,
        row + col / 2,
        row,
        3 + row - col / 2,
        7 + row - col,
        3 + col - row / 2,
        col,
        row / 2 + col,
    ]
}

const WEIGHTS: [[i32; 15]; 8] = {
    let mut counts = [[0; 15]; 8];
    let mut i = 0;
    while i < 64 {
        let paths = bins(i / 8, i % 8);
        let mut dir = 0;
        while dir < 8 {
            counts[dir][paths[dir]] += 1;
            dir += 1;
        }
        i += 1;
    }
    let mut dir = 0;
    while dir < 8 {
        let mut line = 0;
        while line < 15 {
            if counts[dir][line] != 0 {
                counts[dir][line] = 840 / counts[dir][line];
            }
            line += 1;
        }
        dir += 1;
    }
    counts
};

impl Cdef {
    pub(super) fn precompute_dirs(
        pixels: &[[u16; 3]],
        [width, height]: [usize; 2],
        depth: u8,
        blocks: &[EncodedBlock],
    ) -> Vec<Option<(usize, u32)>> {
        let frame = Frame {
            pixels,
            width,
            height,
        };
        let shift = depth - 8;
        let bcols = width / 8;
        let brows = height / 8;
        let mut dirs = Vec::with_capacity(bcols * brows);
        for by in 0..brows {
            let y = by * 8;
            for bx in 0..bcols {
                let x = bx * 8;
                if blocks[by * bcols + bx].skip {
                    dirs.push(None);
                } else {
                    dirs.push(Some(frame.direction(x, y, shift)));
                }
            }
        }
        dirs
    }

    pub(super) fn eval_luma_sse(
        pixels: &[[u16; 3]],
        src_y: &[i16],
        [vis_w, vis_h]: [usize; 2],
        [width, height]: [usize; 2],
        depth: u8,
        dirs: &[Option<(usize, u32)>],
        damping_raw: u8,
        pri: u8,
        sec: u8,
        step_blocks: usize,
    ) -> u64 {
        let frame = Frame {
            pixels,
            width,
            height,
        };
        let shift = depth - 8;
        let damping = u32::from(damping_raw + shift);
        let bcols = width / 8;
        let brows = height / 8;
        let sec_val = secondary(sec, shift);
        let mut sse = 0u64;
        for by in (0..brows).step_by(step_blocks) {
            let y = by * 8;
            let row_end = (y + 8).min(vis_h);
            for bx in (0..bcols).step_by(step_blocks) {
                let x = bx * 8;
                let col_end = (x + 8).min(vis_w);
                let Some((direction, variance)) = dirs[by * bcols + bx] else {
                    for row in y..row_end {
                        for col in x..col_end {
                            let at = row * width + col;
                            let d = i32::from(pixels[at][0]) - i32::from(src_y[at]);
                            sse += (d * d) as u64;
                        }
                    }
                    continue;
                };
                let var_shift = (variance >> 6).checked_ilog2().unwrap_or(0).min(12) as i32;
                let luma_primary = if variance == 0 {
                    0
                } else {
                    (((i32::from(pri) << shift) * (4 + var_shift)) + 8) >> 4
                };
                let kernel = Kernel::new(
                    if pri == 0 { 0 } else { direction },
                    luma_primary,
                    sec_val,
                    shift,
                    damping,
                );
                let interior = x >= 2 && y >= 2 && x + 10 <= width && y + 10 <= height;
                for row in y..row_end {
                    for col in x..col_end {
                        let at = row * width + col;
                        let val = if !kernel.enabled {
                            pixels[at][0]
                        } else if interior {
                            kernel.sample::<true>(&frame, col, row, 0)
                        } else {
                            kernel.sample::<false>(&frame, col, row, 0)
                        };
                        let d = i32::from(val) - i32::from(src_y[at]);
                        sse += (d * d) as u64;
                    }
                }
            }
        }
        sse
    }

    pub(super) fn eval_chroma_sse(
        pixels: &[[u16; 3]],
        src_u: &[i16],
        src_v: &[i16],
        [vis_w, vis_h]: [usize; 2],
        [width, height]: [usize; 2],
        depth: u8,
        dirs: &[Option<(usize, u32)>],
        damping_raw: u8,
        pri: u8,
        sec: u8,
        step_blocks: usize,
    ) -> u64 {
        let frame = Frame {
            pixels,
            width,
            height,
        };
        let shift = depth - 8;
        let damping = u32::from(damping_raw + shift);
        let bcols = width / 8;
        let brows = height / 8;
        let pri_val = i32::from(pri) << shift;
        let sec_val = secondary(sec, shift);
        let mut sse = 0u64;
        for by in (0..brows).step_by(step_blocks) {
            let y = by * 8;
            let row_end = (y + 8).min(vis_h);
            for bx in (0..bcols).step_by(step_blocks) {
                let x = bx * 8;
                let col_end = (x + 8).min(vis_w);
                let Some((direction, _)) = dirs[by * bcols + bx] else {
                    for row in y..row_end {
                        for col in x..col_end {
                            let at = row * width + col;
                            let du = i32::from(pixels[at][1]) - i32::from(src_u[at]);
                            let dv = i32::from(pixels[at][2]) - i32::from(src_v[at]);
                            sse += (du * du + dv * dv) as u64;
                        }
                    }
                    continue;
                };
                let kernel = Kernel::new(
                    if pri == 0 { 0 } else { direction },
                    pri_val,
                    sec_val,
                    shift,
                    damping - 1,
                );
                let interior = x >= 2 && y >= 2 && x + 10 <= width && y + 10 <= height;
                for row in y..row_end {
                    for col in x..col_end {
                        let at = row * width + col;
                        let (vu, vv) = if !kernel.enabled {
                            (pixels[at][1], pixels[at][2])
                        } else if interior {
                            (
                                kernel.sample::<true>(&frame, col, row, 1),
                                kernel.sample::<true>(&frame, col, row, 2),
                            )
                        } else {
                            (
                                kernel.sample::<false>(&frame, col, row, 1),
                                kernel.sample::<false>(&frame, col, row, 2),
                            )
                        };
                        let du = i32::from(vu) - i32::from(src_u[at]);
                        let dv = i32::from(vv) - i32::from(src_v[at]);
                        sse += (du * du + dv * dv) as u64;
                    }
                }
            }
        }
        sse
    }

    pub(super) fn apply(
        &self,
        pixels: &mut [[u16; 3]],
        [width, height]: [usize; 2],
        depth: u8,
        blocks: &[EncodedBlock],
    ) -> Result<(), DecodeError> {
        if self.luma == [0; 2] && self.chroma == [0; 2] {
            return Ok(());
        }
        let mut original = Vec::new();
        original
            .try_reserve_exact(pixels.len())
            .map_err(|_| DecodeError::Allocation)?;
        original.extend_from_slice(pixels);
        let frame = Frame {
            pixels: &original,
            width,
            height,
        };
        let shift = depth - 8;
        let damping = u32::from(self.damping + shift);
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                if blocks[(y / 8) * (width / 8) + x / 8].skip {
                    continue;
                }
                let (direction, variance) = frame.direction(x, y, shift);
                let var_shift = (variance >> 6).checked_ilog2().unwrap_or(0).min(12) as i32;
                let luma_primary = if variance == 0 {
                    0
                } else {
                    (((i32::from(self.luma[0]) << shift) * (4 + var_shift)) + 8) >> 4
                };
                let luma = Kernel::new(
                    if self.luma[0] == 0 { 0 } else { direction },
                    luma_primary,
                    secondary(self.luma[1], shift),
                    shift,
                    damping,
                );
                let chroma = Kernel::new(
                    if self.chroma[0] == 0 { 0 } else { direction },
                    i32::from(self.chroma[0]) << shift,
                    secondary(self.chroma[1], shift),
                    shift,
                    damping - 1,
                );
                // Interior blocks only access in-frame neighbors.
                let interior = x >= 2 && y >= 2 && x + 10 <= width && y + 10 <= height;
                for (plane, kernel) in [(0, &luma), (1, &chroma), (2, &chroma)] {
                    if !kernel.enabled {
                        continue;
                    }
                    for row in y..y + 8 {
                        for col in x..x + 8 {
                            let at = row * width + col;
                            pixels[at][plane] = if interior {
                                kernel.sample::<true>(&frame, col, row, plane)
                            } else {
                                kernel.sample::<false>(&frame, col, row, plane)
                            };
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn secondary(raw: u8, shift: u8) -> i32 {
    i32::from(if raw == 3 { 4 } else { raw }) << shift
}

struct Frame<'a> {
    pixels: &'a [[u16; 3]],
    width: usize,
    height: usize,
}

impl Frame<'_> {
    fn direction(&self, x: usize, y: usize, shift: u8) -> (usize, u32) {
        let mut sums = [[0; 15]; 8];
        for row in 0..8 {
            for col in 0..8 {
                let value =
                    i32::from(self.pixels[(y + row) * self.width + x + col][0] >> shift) - 128;
                for (partial, band) in sums.iter_mut().zip(bins(row, col)) {
                    partial[band] += value;
                }
            }
        }
        let cost: [i32; 8] = std::array::from_fn(|dir| {
            sums[dir]
                .iter()
                .zip(WEIGHTS[dir])
                .map(|(&sum, weight)| sum * sum * weight)
                .sum()
        });
        let mut direction = 0;
        for i in 1..8 {
            if cost[i] > cost[direction] {
                direction = i;
            }
        }
        (
            direction,
            ((cost[direction] - cost[(direction + 4) & 7]) >> 10) as u32,
        )
    }
}

#[derive(Clone, Copy)]
struct Limit {
    strength: i32,
    shift: u32,
}

impl Limit {
    fn new(strength: i32, damping: u32) -> Self {
        let shift = damping.saturating_sub(strength.checked_ilog2().unwrap_or(0));
        Self { strength, shift }
    }

    fn constrain(self, delta: i32) -> i32 {
        let magnitude = delta.abs();
        delta.signum() * magnitude.min((self.strength - (magnitude >> self.shift)).max(0))
    }
}

struct Kernel {
    neighbors: [(isize, isize, i32, Limit); 6],
    enabled: bool,
}

impl Kernel {
    fn new(direction: usize, primary: i32, secondary: i32, shift: u8, damping: u32) -> Self {
        let primary_taps = if (primary >> shift) & 1 == 0 {
            [4, 2]
        } else {
            [3, 3]
        };
        let limits = [Limit::new(primary, damping), Limit::new(secondary, damping)];
        let neighbors = std::array::from_fn(|i| {
            let k = i % 2;
            let (dir, taps, limit) = match i / 2 {
                0 => (direction, primary_taps, limits[0]),
                1 => ((direction + 2) & 7, [2, 1], limits[1]),
                _ => ((direction + 6) & 7, [2, 1], limits[1]),
            };
            let (dx, dy) = OFFSETS[dir][k];
            (dx, dy, taps[k], limit)
        });
        Self {
            neighbors,
            enabled: primary | secondary != 0,
        }
    }

    fn sample<const INTERIOR: bool>(
        &self,
        frame: &Frame<'_>,
        x: usize,
        y: usize,
        plane: usize,
    ) -> u16 {
        let center = i32::from(frame.pixels[y * frame.width + x][plane]);
        let (mut low, mut high, mut sum) = (center, center, 0);
        for &(dx, dy, weight, limit) in &self.neighbors {
            for sign in [1, -1] {
                let sx = x.wrapping_add_signed(sign * dx);
                let sy = y.wrapping_add_signed(sign * dy);
                if INTERIOR || (sx < frame.width && sy < frame.height) {
                    let sample = i32::from(frame.pixels[sy * frame.width + sx][plane]);
                    low = low.min(sample);
                    high = high.max(sample);
                    sum += weight * limit.constrain(sample - center);
                }
            }
        }
        (center + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(low, high) as u16
    }
}
