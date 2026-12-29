//! Coefficient geometry and inverse transforms for still VarDCT readback.

use super::{afv, DecodeError, Result};
use crate::vardct::matrix::{multiplier, Matrices};
use crate::vardct::transform::{Kind, Tables};
use crate::vardct::{FrameOptions, BAND_COUNT, ORDER_COUNT};

#[derive(Clone, Copy)]
pub(super) struct Strategy {
    pub(super) raw: u8,
    pub(super) cells: (usize, usize),
    pub(super) order: usize,
}

const ORDER_SHAPES: [(usize, usize); ORDER_COUNT] = [
    (8, 8),
    (8, 8),
    (16, 16),
    (32, 32),
    (16, 8),
    (32, 8),
    (32, 16),
    (64, 64),
    (64, 32),
    (128, 128),
    (128, 64),
    (256, 256),
    (256, 128),
];

pub(super) fn coefficients(order: usize) -> usize {
    let (width, height) = ORDER_SHAPES[order];
    width * height
}

impl Strategy {
    pub(super) fn read(raw: i16) -> Result<Self> {
        let (w, h, order) = match raw {
            0 => (1, 1, 0),
            1..=3 | 12..=17 => (1, 1, 1),
            4 => (2, 2, 2),
            5 => (4, 4, 3),
            6 => (1, 2, 4),
            7 => (2, 1, 4),
            8 => (1, 4, 5),
            9 => (4, 1, 5),
            10 => (2, 4, 6),
            11 => (4, 2, 6),
            18 => (8, 8, 7),
            19 => (4, 8, 8),
            20 => (8, 4, 8),
            21..=26 => return Err(DecodeError::Unsupported),
            _ => return Err(DecodeError::Invalid),
        };
        Ok(Self {
            raw: raw as u8,
            cells: (w, h),
            order,
        })
    }

    pub(super) fn size(self) -> (usize, usize) {
        (8 * self.cells.0, 8 * self.cells.1)
    }
}

pub(super) fn scan(order: usize) -> Vec<usize> {
    let (width, height) = ORDER_SHAPES[order];
    let low_w = width / 8;
    let low_h = height / 8;
    let mut result = Vec::with_capacity(width * height);
    for y in 0..low_h {
        result.extend((0..low_w).map(|x| y * width + x));
    }
    let aspect = width / height;
    for diagonal in 0..2 * width - 1 {
        let lo = diagonal.saturating_sub(width - 1);
        let hi = diagonal.min(width - 1);
        for i in lo..=hi {
            let j = diagonal - i;
            let (x, y) = if diagonal % 2 == 0 { (i, j) } else { (j, i) };
            let row = y / aspect;
            if y % aspect == 0 && (x >= low_w || row >= low_h) {
                result.push(row * width + x);
            }
        }
    }
    result
}

pub(super) struct Transforms {
    squares: Tables,
    basis: [Vec<f32>; 7],
    weights: [Option<[Vec<f32>; BAND_COUNT]>; 21],
}

impl Transforms {
    pub(super) fn new(frame: FrameOptions, matrices: &Matrices, used: &[bool; 21]) -> Self {
        let chroma = [frame.chroma[0], 2, frame.chroma[1]]
            .map(|exponent| 1.25f32.powi(i32::from(exponent) - 2));
        let mut weights = std::array::from_fn(|_| None);
        for (raw, &needed) in used.iter().enumerate() {
            if !needed || Kind::read(raw as i16).is_some() {
                continue;
            }
            let strategy = Strategy::read(raw as i16).unwrap();
            weights[raw] = Some(library_weights(strategy, chroma));
        }
        let basis = std::array::from_fn(|log| {
            let side = 1 << log;
            (0..side * side)
                .map(|index| {
                    let (frequency, spatial) = (index / side, index % side);
                    if frequency == 0 {
                        1.0
                    } else {
                        let angle = std::f32::consts::PI * ((2 * spatial + 1) * frequency) as f32
                            / (2 * side) as f32;
                        std::f32::consts::SQRT_2 * angle.cos()
                    }
                })
                .collect()
        });
        Self {
            squares: Tables::new(frame, matrices),
            basis,
            weights,
        }
    }

    pub(super) fn weights(&self, strategy: Strategy) -> &[Vec<f32>; BAND_COUNT] {
        if let Some(kind) = Kind::read(i16::from(strategy.raw)) {
            return self.squares.weights(kind);
        }
        self.weights[usize::from(strategy.raw)].as_ref().unwrap()
    }

    pub(super) fn set_dc(&self, strategy: Strategy, dc: &[f32], out: &mut [f32]) {
        if let Some(kind) = Kind::read(i16::from(strategy.raw)) {
            self.squares.set_dc(kind, dc, out);
            return;
        }
        let (cw, ch) = strategy.cells;
        if (cw, ch) == (1, 1) {
            out[0] = dc[0];
            return;
        }
        let cols = self.basis(cw);
        let rows = self.basis(ch);
        for v in 0..ch {
            for u in 0..cw {
                let sum: f32 = dc[..cw * ch]
                    .chunks_exact(cw)
                    .enumerate()
                    .map(|(y, line)| {
                        line.iter()
                            .zip(&cols[u * cw..][..cw])
                            .map(|(value, basis)| value * basis)
                            .sum::<f32>()
                            * rows[v * ch + y]
                    })
                    .sum();
                let scale = dc_scale(u, 8 * cw) * dc_scale(v, 8 * ch);
                let index = if cw > ch {
                    v * cw * 8 + u
                } else {
                    u * ch * 8 + v
                };
                out[index] = sum / ((cw * ch) as f32 * scale);
            }
        }
    }

    fn basis(&self, side: usize) -> &[f32] {
        &self.basis[side.ilog2() as usize]
    }

    pub(super) fn inverse_into(&self, strategy: Strategy, data: &[f32], out: &mut [f32]) {
        if let Some(kind) = Kind::read(i16::from(strategy.raw)) {
            self.squares.inverse_into(kind, data, out);
            return;
        }
        let pixels = self.inverse(strategy, data);
        out[..pixels.len()].copy_from_slice(&pixels);
    }

    pub(super) fn inverse(&self, strategy: Strategy, data: &[f32]) -> Vec<f32> {
        if let Some(kind) = Kind::read(i16::from(strategy.raw)) {
            return self.squares.inverse(kind, data);
        }
        match strategy.raw {
            1 => inverse_identity(data),
            2 => inverse_hierarchy(data),
            3 => self.inverse_split(data, 4, 4),
            12 => self.inverse_split(data, 8, 4),
            13 => self.inverse_split(data, 4, 8),
            14..=17 => self.inverse_afv(data, strategy.raw - 14),
            _ => {
                let (width, height) = strategy.size();
                self.inverse_dct(data, width, height)
            }
        }
    }

    fn inverse_dct(&self, data: &[f32], width: usize, height: usize) -> Vec<f32> {
        let rows = self.basis(height);
        let cols = self.basis(width);
        let mut vertical = vec![0.0; width * height];
        for (u, line) in vertical.chunks_exact_mut(height).enumerate() {
            for (y, out) in line.iter_mut().enumerate() {
                *out = (0..height)
                    .map(|v| {
                        let at = if width > height {
                            v * width + u
                        } else {
                            u * height + v
                        };
                        data[at] * rows[v * height + y]
                    })
                    .sum();
            }
        }
        (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                (0..width)
                    .map(|u| vertical[u * height + y] * cols[u * width + x])
                    .sum()
            })
            .collect()
    }

    fn inverse_split(&self, data: &[f32], width: usize, height: usize) -> Vec<f32> {
        let mut output = vec![0.0; 64];
        let coeff_width = width.max(height);
        let horizontal = 8 / width;
        let vertical = 8 / height;
        for tile_y in 0..vertical {
            for tile_x in 0..horizontal {
                let mut tile = Vec::with_capacity(width * height);
                for row in 0..width * height / coeff_width {
                    let start = if height == 8 {
                        (row * 2 + tile_x) * 8
                    } else {
                        (row * vertical + tile_y) * 8 + tile_x
                    };
                    let step = if height == 8 { 1 } else { horizontal };
                    tile.extend((0..coeff_width).map(|column| data[start + column * step]));
                }
                let dc0 = data[0];
                let dc1 = data[8];
                tile[0] = if horizontal == 2 && vertical == 2 {
                    let sign_x = if tile_x == 0 { 1.0 } else { -1.0 };
                    let sign_y = if tile_y == 0 { 1.0 } else { -1.0 };
                    dc0 + sign_x * dc1 + sign_y * data[1] + sign_x * sign_y * data[9]
                } else if tile_x + tile_y == 0 {
                    dc0 + dc1
                } else {
                    dc0 - dc1
                };
                let pixels = self.inverse_dct(&tile, width, height);
                for (row, line) in pixels.chunks_exact(width).enumerate() {
                    let at = (tile_y * height + row) * 8 + tile_x * width;
                    output[at..at + width].copy_from_slice(line);
                }
            }
        }
        output
    }

    fn inverse_afv(&self, data: &[f32], orientation: u8) -> Vec<f32> {
        let corner_x = usize::from(orientation % 2);
        let corner_y = usize::from(orientation / 2);
        let low = data[0] + data[8];
        let mut corners = std::array::from_fn(|i| data[16 * (i / 4) + 2 * (i % 4)]);
        corners[0] = 4.0 * (low + data[1]);
        let corner = afv::inverse(corners);
        let mut side: Vec<_> = (0..16)
            .map(|i| data[16 * (i / 4) + 2 * (i % 4) + 1])
            .collect();
        side[0] = low - data[1];
        let side = self.inverse_dct(&side, 4, 4);
        let mut opposite: Vec<_> = (0..32).map(|i| data[16 * (i / 8) + 8 + i % 8]).collect();
        opposite[0] = data[0] - data[8];
        let opposite = self.inverse_dct(&opposite, 8, 4);

        let mut output = vec![0.0; 64];
        for y in 0..4 {
            let row = (4 * corner_y + y) * 8;
            let source_y = if corner_y == 0 { y } else { 3 - y };
            for x in 0..4 {
                let source_x = if corner_x == 0 { x } else { 3 - x };
                output[row + 4 * corner_x + x] = corner[4 * source_y + source_x];
                output[row + 4 * (1 - corner_x) + x] = side[4 * y + x];
            }
            let target = (4 * (1 - corner_y) + y) * 8;
            output[target..target + 8].copy_from_slice(&opposite[8 * y..8 * y + 8]);
        }
        output
    }
}

fn dc_scale(frequency: usize, side: usize) -> f32 {
    let phase = std::f32::consts::PI * frequency as f32 / side as f32;
    (phase * 0.5).cos() * phase.cos() * (phase * 2.0).cos()
}

fn haar(a: f32, b: f32, c: f32, d: f32) -> [f32; 4] {
    [a + b + c + d, a + b - c - d, a - b + c - d, a - b - c + d]
}

fn inverse_hierarchy(data: &[f32]) -> Vec<f32> {
    let mut current = data.to_vec();
    for half in [1, 2, 4] {
        let mut next = current.clone();
        for y in 0..half {
            for x in 0..half {
                let at = 8 * y + x;
                let [a, b, c, d] = haar(
                    current[at],
                    current[at + half],
                    current[at + 8 * half],
                    current[at + 9 * half],
                );
                let target = 16 * y + 2 * x;
                next[target] = a;
                next[target + 1] = b;
                next[target + 8] = c;
                next[target + 9] = d;
            }
        }
        current = next;
    }
    current
}

fn inverse_identity(data: &[f32]) -> Vec<f32> {
    let means = haar(data[0], data[1], data[8], data[9]);
    let mut pixels = vec![0.0; 64];
    for tile_y in 0..2 {
        for tile_x in 0..2 {
            let at = 8 * tile_y + tile_x;
            let residual = (1..16)
                .map(|i| data[at + 16 * (i / 4) + 2 * (i % 4)])
                .sum::<f32>();
            let base = means[2 * tile_y + tile_x] - residual / 16.0;
            let target = 32 * tile_y + 4 * tile_x;
            for i in 0..16 {
                let sample = match i {
                    0 => data[at + 18],
                    5 => 0.0,
                    _ => data[at + 16 * (i / 4) + 2 * (i % 4)],
                };
                pixels[target + 8 * (i / 4) + i % 4] = base + sample;
            }
        }
    }
    pixels
}

fn library_weights(strategy: Strategy, chroma: [f32; BAND_COUNT]) -> [Vec<f32>; BAND_COUNT] {
    const ID: [[f32; 3]; 3] = [
        [280.0, 3160.0, 3160.0],
        [60.0, 864.0, 864.0],
        [18.0, 200.0, 200.0],
    ];
    const DCT2: [[f32; 6]; 3] = [
        [3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0],
        [960.0, 640.0, 320.0, 180.0, 140.0, 120.0],
        [640.0, 320.0, 128.0, 64.0, 32.0, 16.0],
    ];
    let (width, height) = ORDER_SHAPES[strategy.order];
    std::array::from_fn(|channel| {
        let scale = chroma[channel];
        let bands = match strategy.raw {
            1 => {
                return (0..64)
                    .map(|i| {
                        scale
                            * ID[channel][match i {
                                1 | 8 => 1,
                                9 => 2,
                                _ => 0,
                            }]
                    })
                    .collect()
            }
            2 => {
                return (0..64)
                    .map(|i| {
                        let (x, y) = (i % 8, i / 8);
                        let band = match x.max(y) {
                            0 | 1 => usize::from(x == y),
                            2 | 3 => 2 + usize::from(x.min(y) >= 2),
                            _ => 4 + usize::from(x.min(y) >= 4),
                        };
                        scale * DCT2[channel][band]
                    })
                    .collect()
            }
            14..=17 => return afv_weights(channel, scale),
            _ => dct_bands(strategy)[channel],
        };
        let (cols, rows) = match strategy.raw {
            3 => (4, 4),
            12 | 13 => (8, 4),
            _ => (width, height),
        };
        let radial = radial_weights(cols, rows, bands);
        (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                scale * radial[(y * rows / height) * cols + (x * cols / width)]
            })
            .collect()
    })
}

fn radial_weights(cols: usize, rows: usize, bands: &[f32]) -> Vec<f32> {
    let mut table = bands.to_vec();
    for i in 1..table.len() {
        table[i] = table[i - 1] * multiplier(table[i]);
    }
    let radial = (table.len() - 1) as f32 / (std::f32::consts::SQRT_2 + 1e-6);
    let sx = radial / (cols - 1) as f32;
    let sy = radial / (rows - 1) as f32;
    (0..cols * rows)
        .map(|i| {
            let x = (i % cols) as f32 * sx;
            let y = (i / cols) as f32 * sy;
            interpolate(&table, (x * x + y * y).sqrt())
        })
        .collect()
}

fn interpolate(table: &[f32], d: f32) -> f32 {
    let i = (d as usize).min(table.len() - 2);
    table[i] * (table[i + 1] / table[i]).powf(d - i as f32)
}

fn afv_weights(channel: usize, scale: f32) -> Vec<f32> {
    const FREQUENCIES: [f32; 16] = [
        0.0, 0.0, 0.8517779, 5.3777843, 0.0, 0.0, 4.734748, 5.4492455, 1.659827, 4.0, 7.275749,
        10.423227, 2.6629324, 7.630658, 8.962388, 12.9716625,
    ];
    let small = radial_weights(4, 4, split_bands()[channel]);
    let wide = radial_weights(8, 4, half_bands()[channel]);
    let low = [0.8517779, 12.9716625];
    let frequency_scale = 3.0 / (low[1] - low[0] + 1e-6);
    let signaled_low = [3072.0, 1024.0, 384.0][channel];
    let special = [256.0, 50.0, 12.0][channel];
    let base = [414.0, 58.0, 22.0][channel];
    let band_scale = if channel == 2 { 0.8f32 } else { 1.0 };
    let bands = std::array::from_fn::<_, 4, _>(|i| base * band_scale.powi(i as i32));
    (0..64)
        .map(|i| {
            let (x, y) = (i % 8, i / 8);
            let weight = match i {
                0 => 1.0,
                1 | 8 => signaled_low,
                2 | 16 | 18 => special,
                _ if y % 2 != 0 => wide[8 * (y / 2) + x],
                _ if x % 2 != 0 => small[4 * (y / 2) + x / 2],
                _ => {
                    let frequency = FREQUENCIES[4 * (y / 2) + x / 2];
                    interpolate(&bands, (frequency - low[0]) * frequency_scale)
                }
            };
            scale * weight
        })
        .collect()
}

fn dct_bands(strategy: Strategy) -> [&'static [f32]; BAND_COUNT] {
    // ISO/IEC 18181-1 default distance bands for the additional strategies.
    match strategy.raw {
        3 => split_bands(),
        6 | 7 => [
            &[7240.7734, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5],
            &[1448.1547, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
            &[506.85413, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6],
        ],
        8 | 9 => [
            &[
                16283.249, -1.7812846, -1.6309059, -1.0382179, -0.85, -0.7, -0.9, -1.2360638,
            ],
            &[
                5089.1577, -0.3200494, -0.3536285, -0.3034, -0.61, -0.5, -0.5, -0.6,
            ],
            &[
                3397.7761,
                -0.32132736,
                -0.3450762,
                -0.7034,
                -0.9,
                -1.0,
                -1.0,
                -1.1754606,
            ],
        ],
        10 | 11 => [
            &[
                13844.971, -0.971138, -0.658, -0.42026, -0.22712, -0.2206, -0.226, -0.6,
            ],
            &[
                4798.964,
                -0.6112531,
                -0.8377079,
                -0.7901486,
                -0.26927274,
                -0.38272768,
                -0.22924222,
                -0.20719099,
            ],
            &[1807.2369, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5],
        ],
        12 | 13 => half_bands(),
        18 => [
            &[
                23966.166,
                -1.025,
                -0.78,
                -0.65012,
                -0.19041574,
                -0.20819396,
                -0.421064,
                -0.32733846,
            ],
            &[
                8380.191,
                -0.30419582,
                -0.36330366,
                -0.3566038,
                -0.34430745,
                -0.33699593,
                -0.30180866,
                -0.27321684,
            ],
            &[4493.024, -1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5],
        ],
        19 | 20 => [
            &[
                15358.898,
                -1.025,
                -0.78,
                -0.65012,
                -0.19041574,
                -0.20819396,
                -0.421064,
                -0.32733846,
            ],
            &[
                5597.3604,
                -0.30419582,
                -0.36330366,
                -0.3566038,
                -0.34430745,
                -0.33699593,
                -0.30180866,
                -0.27321684,
            ],
            &[2920.9617, -1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5],
        ],
        _ => unreachable!(),
    }
}

fn split_bands() -> [&'static [f32]; BAND_COUNT] {
    [
        &[2200.0, 0.0, 0.0, 0.0],
        &[392.0, 0.0, 0.0, 0.0],
        &[112.0, -0.25, -0.25, -0.5],
    ]
}

fn half_bands() -> [&'static [f32]; BAND_COUNT] {
    [
        &[2198.0505, -0.96269625, -0.7619425, -0.65511405],
        &[764.36554, -0.926302, -0.96752298, -0.2784529],
        &[527.1076, -1.4594386, -1.4500821, -1.5843723],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_cover_rectangles_and_reserve_the_low_frequencies() {
        for (order, (width, height)) in ORDER_SHAPES.into_iter().enumerate() {
            let scan = scan(order);
            let low = (0..height / 8)
                .flat_map(|y| (0..width / 8).map(move |x| y * width + x))
                .collect::<Vec<_>>();
            assert_eq!(scan[..low.len()], low);
            let mut sorted = scan;
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..width * height));
        }
    }
}
