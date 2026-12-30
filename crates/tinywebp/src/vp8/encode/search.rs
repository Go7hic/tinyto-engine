use super::super::{
    pixels::{inverse, walsh, Plane},
    Context, Quant, B_MODES, DC, HORIZONTAL, TRUE_MOTION, VERTICAL,
};
use super::color::Source;
use super::entropy::{Levels, Probabilities, Rate};

pub(super) struct Block {
    pub(super) y_mode: Option<u8>,
    pub(super) y_small: [u8; 16],
    pub(super) uv_mode: u8,
    pub(super) y_dc: Levels,
    pub(super) levels: [Levels; 24],
    pub(super) segment: usize,
}

impl Block {
    pub(super) fn skip(&self) -> bool {
        self.y_dc == [0; 16] && self.levels.iter().all(|levels| *levels == [0; 16])
    }
}

#[derive(Clone, Copy)]
struct Target {
    samples: [u8; 16],
    weight: [f32; 16],
}

impl Target {
    fn new(source: &[u8], weight: &[f32], dims: (usize, usize), x: usize, y: usize) -> Self {
        let (width, height) = dims;
        let at = |i: usize| (y + i / 4).min(height - 1) * width + (x + i % 4).min(width - 1);
        Self {
            samples: std::array::from_fn(|i| source[at(i)]),
            weight: std::array::from_fn(|i| weight[at(i)]),
        }
    }

    fn transform(&self, plane: &Plane, x: usize, y: usize) -> [f32; 16] {
        let rows: [[f32; 4]; 4] = std::array::from_fn(|dy| {
            let start = (y + dy) * plane.stride + x;
            forward_1d(std::array::from_fn(|dx| {
                f32::from(self.samples[4 * dy + dx]) - f32::from(plane.pixels[start + dx])
            }))
        });
        let cols: [[f32; 4]; 4] = std::array::from_fn(|x| forward_1d(rows.map(|row| row[x])));
        std::array::from_fn(|i| cols[i % 4][i / 4] * 0.5)
    }

    fn mean_weight(&self) -> f32 {
        self.weight.iter().sum::<f32>() / 16.0
    }

    fn error(&self, plane: &Plane, x: usize, y: usize, psy: f32) -> f32 {
        let mut sse = 0.0f32;
        if psy <= 0.0 {
            for j in 0..4 {
                let start = (y + j) * plane.stride + x;
                for i in 0..4 {
                    let d =
                        f32::from(self.samples[j * 4 + i]) - f32::from(plane.pixels[start + i]);
                    sse += self.weight[j * 4 + i] * d * d;
                }
            }
            return sse;
        }
        let mut sum_s = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut sum_s2 = 0.0f32;
        let mut sum_r2 = 0.0f32;
        let mut sum_w = 0.0f32;
        for j in 0..4 {
            let start = (y + j) * plane.stride + x;
            for i in 0..4 {
                let s = f32::from(self.samples[j * 4 + i]);
                let r = f32::from(plane.pixels[start + i]);
                let w = self.weight[j * 4 + i];
                let d = s - r;
                sse += w * d * d;
                sum_s += s;
                sum_r += r;
                sum_s2 += s * s;
                sum_r2 += r * r;
                sum_w += w;
            }
        }
        let var_s = (sum_s2 - sum_s * sum_s * (1.0 / 16.0)).max(0.0);
        let var_r = (sum_r2 - sum_r * sum_r * (1.0 / 16.0)).max(0.0);
        let contrast_loss = (var_s.sqrt() - var_r.sqrt()).powi(2);
        sse + psy * (sum_w * (1.0 / 16.0)) * contrast_loss
    }
}

fn forward_1d([a, b, c, d]: [f32; 4]) -> [f32; 4] {
    let outer = a + d;
    let inner = b + c;
    let a = a - d;
    let b = b - c;
    [
        outer + inner,
        a * 1.306_563 + b * 0.541_196_1,
        outer - inner,
        a * 0.541_196_1 - b * 1.306_563,
    ]
}

fn fwht(dc: [f32; 16]) -> [f32; 16] {
    let input = dc.map(|x| x.round() as i32);
    let rows: [[i32; 4]; 4] =
        std::array::from_fn(|i| walsh(std::array::from_fn(|j| input[4 * i + j])));
    let cols: [[i32; 4]; 4] = std::array::from_fn(|i| walsh(rows.map(|row| row[i])));
    std::array::from_fn(|i| cols[i % 4][i / 4] as f32 * 0.5)
}

fn dequantize(levels: Levels, step: [i32; 2]) -> [i32; 16] {
    std::array::from_fn(|i| i32::from(levels[i]) * step[usize::from(i != 0)])
}

fn nonzero(values: &Levels, first: usize) -> bool {
    values[first..].iter().any(|&level| level != 0)
}

fn plane_copy<const N: usize>(plane: &Plane, x: usize, y: usize, side: usize) -> [u8; N] {
    std::array::from_fn(|i| plane.pixels[(y + i / side) * plane.stride + x + i % side])
}

fn plane_restore(plane: &mut Plane, x: usize, y: usize, side: usize, values: &[u8]) {
    for (i, row) in values.chunks_exact(side).enumerate() {
        let start = (y + i) * plane.stride + x;
        plane.pixels[start..][..side].copy_from_slice(row);
    }
}

pub(super) fn mode_path(mode: u8) -> &'static [(usize, bool)] {
    match mode {
        DC => &[(0, false)],
        TRUE_MOTION => &[(0, true), (1, false)],
        VERTICAL => &[(0, true), (1, true), (2, false)],
        HORIZONTAL => &[(0, true), (1, true), (2, true), (3, false), (4, false)],
        4 => &[(0, true), (1, true), (2, true), (3, true), (6, false)],
        5 => &[
            (0, true),
            (1, true),
            (2, true),
            (3, false),
            (4, true),
            (5, false),
        ],
        6 => &[
            (0, true),
            (1, true),
            (2, true),
            (3, false),
            (4, true),
            (5, true),
        ],
        7 => &[
            (0, true),
            (1, true),
            (2, true),
            (3, true),
            (6, true),
            (7, false),
        ],
        8 => &[
            (0, true),
            (1, true),
            (2, true),
            (3, true),
            (6, true),
            (7, true),
            (8, false),
        ],
        9 => &[
            (0, true),
            (1, true),
            (2, true),
            (3, true),
            (6, true),
            (7, true),
            (8, true),
        ],
        _ => unreachable!(),
    }
}

pub(super) fn small_mode_probs(top: u8, left: u8) -> &'static [u8] {
    let at = 9 * (10 * usize::from(top) + usize::from(left));
    &B_MODES[at..][..9]
}

pub(super) fn large_mode_path(mode: u8) -> &'static [(u8, bool)] {
    match mode {
        DC => &[(156, false), (163, false)],
        VERTICAL => &[(156, false), (163, true)],
        HORIZONTAL => &[(156, true), (128, false)],
        TRUE_MOTION => &[(156, true), (128, true)],
        _ => unreachable!(),
    }
}

pub(super) fn chroma_mode_path(mode: u8) -> &'static [(u8, bool)] {
    match mode {
        DC => &[(142, false)],
        VERTICAL => &[(142, true), (114, false)],
        HORIZONTAL => &[(142, true), (114, true), (183, false)],
        TRUE_MOTION => &[(142, true), (114, true), (183, true)],
        _ => unreachable!(),
    }
}

pub(super) struct Search<'a> {
    pub(super) probabilities: &'a Probabilities,
    pub(super) rate: &'a Rate,
    pub(super) lambda: f32,
    pub(super) deadzone: f32,
    pub(super) mode_bias: f32,
    pub(super) chroma_weight: f32,
    pub(super) skip_probability: Option<u8>,
}

impl Search<'_> {
    fn quantize(
        &self,
        input: [f32; 16],
        step: [i32; 2],
        plane: usize,
        first: usize,
        above: bool,
        left: bool,
        weight: f32,
    ) -> Levels {
        self.rate.trellis(
            input,
            step,
            plane,
            first,
            usize::from(above) + usize::from(left),
            self.probabilities,
            self.lambda / weight,
            (self.deadzone - 0.35).max(0.0),
        )
    }

    fn score(&self, error: f32, rate: f32) -> f32 {
        error + self.lambda * self.mode_bias * rate
    }

    fn bits(&self, levels: &Levels, plane: usize, first: usize, above: bool, left: bool) -> f32 {
        self.rate.block(
            levels,
            plane,
            first,
            usize::from(above) + usize::from(left),
            self.probabilities,
        )
    }

    pub(super) fn choose(
        &self,
        source: &Source,
        y_weight: &[f32],
        u_weight: &[f32],
        v_weight: &[f32],
        planes: [&mut Plane; 3],
        x: usize,
        y: usize,
        segment: usize,
        quant: Quant,
        above: &Context,
        left: &Context,
    ) -> Block {
        let [py, pu, pv] = planes;
        let y_targets: [Target; 16] = std::array::from_fn(|i| {
            Target::new(
                &source.y,
                y_weight,
                (source.width, source.height),
                x + 4 * (i % 4),
                y + 4 * (i / 4),
            )
        });
        let uv_dims = (source.width.div_ceil(2), source.height.div_ceil(2));
        let make_uv = |data: &[u8], w: &[f32]| -> [Target; 4] {
            std::array::from_fn(|i| {
                Target::new(
                    data,
                    w,
                    uv_dims,
                    x / 2 + 4 * (i % 2),
                    y / 2 + 4 * (i / 2),
                )
            })
        };
        let u_targets = make_uv(&source.u, u_weight);
        let v_targets = make_uv(&source.v, v_weight);

        let mut out = Block {
            y_mode: Some(DC),
            y_small: [DC; 16],
            uv_mode: DC,
            y_dc: [0; 16],
            levels: [[0; 16]; 24],
            segment,
        };
        const LUMA_PSY: f32 = 0.35;
        let mut large_error = f32::INFINITY;
        let mut image16 = [0; 256];
        for mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
            py.pred_large(x, y, 16, mode);
            let spectra = std::array::from_fn::<_, 16, _>(|i| {
                y_targets[i].transform(py, x + 4 * (i % 4), y + 4 * (i / 4))
            });
            let dc = self.quantize(
                fwht(spectra.map(|d| d[0])),
                quant.y_dc,
                1,
                0,
                above.y_dc,
                left.y_dc,
                y_targets.iter().map(Target::mean_weight).sum::<f32>() / 16.0,
            );
            let reconstructed = inverse(dequantize(dc, quant.y_dc), walsh, 3);
            let mut top = above.nz;
            let mut side = left.nz;
            let mut error = 0.0;
            let mut rate = self.rate.bit(145, true)
                + large_mode_path(mode)
                    .iter()
                    .map(|&(p, b)| self.rate.bit(p, b))
                    .sum::<f32>()
                + self.bits(&dc, 1, 0, above.y_dc, left.y_dc);
            let blocks = std::array::from_fn::<_, 16, _>(|i| {
                let row = i / 4;
                let col = i % 4;
                let local = self.quantize(
                    spectra[i],
                    quant.y,
                    0,
                    1,
                    top[col],
                    side[row],
                    y_targets[i].mean_weight(),
                );
                rate += self.bits(&local, 0, 1, top[col], side[row]);
                let has = nonzero(&local, 1);
                top[col] = has;
                side[row] = has;
                let mut coeff = dequantize(local, quant.y);
                coeff[0] = reconstructed[i];
                let (qx, qy) = (x + 4 * col, y + 4 * row);
                py.add(qx, qy, coeff);
                error += y_targets[i].error(py, qx, qy, LUMA_PSY);
                local
            });
            let cost = self.score(error, rate);
            if cost < large_error {
                large_error = cost;
                out.y_mode = Some(mode);
                out.y_dc = dc;
                out.levels[..16].copy_from_slice(&blocks);
                image16 = plane_copy(py, x, y, 16);
            }
        }
        let mut score4 = self.lambda * self.mode_bias * self.rate.bit(145, false);
        let mut modes_top = above.modes;
        let mut modes_left = left.modes;
        let mut top = above.nz;
        let mut side = left.nz;
        let mut modes = [DC; 16];
        let mut levels = [[0; 16]; 16];
        for (i, target) in y_targets.iter().enumerate() {
            let (row, col) = (i / 4, i % 4);
            let (qx, qy) = (x + 4 * col, y + 4 * row);
            let probabilities = small_mode_probs(modes_top[col], modes_left[row]);
            let mut best = (f32::INFINITY, DC, [0; 16], [0; 16]);
            for mode in 0..10 {
                py.pred_small(qx, qy, mode);
                let local = self.quantize(
                    target.transform(py, qx, qy),
                    quant.y,
                    3,
                    0,
                    top[col],
                    side[row],
                    target.mean_weight(),
                );
                py.add(qx, qy, dequantize(local, quant.y));
                let bits = mode_path(mode)
                    .iter()
                    .map(|&(node, bit)| self.rate.bit(probabilities[node], bit))
                    .sum::<f32>()
                    + self.bits(&local, 3, 0, top[col], side[row]);
                let score = self.score(target.error(py, qx, qy, LUMA_PSY), bits);
                if score < best.0 {
                    best = (score, mode, local, plane_copy(py, qx, qy, 4));
                }
            }
            let (score, mode, local, raster) = best;
            plane_restore(py, qx, qy, 4, &raster);
            score4 += score;
            modes[i] = mode;
            modes_top[col] = mode;
            modes_left[row] = mode;
            top[col] = nonzero(&local, 0);
            side[row] = top[col];
            levels[i] = local;
        }
        let y_cost = if score4 < large_error {
            out.y_mode = None;
            out.y_small = modes;
            out.y_dc = [0; 16];
            out.levels[..16].copy_from_slice(&levels);
            score4
        } else {
            plane_restore(py, x, y, 16, &image16);
            large_error
        };
        let (cx, cy) = (x / 2, y / 2);
        let mut chroma_score = f32::INFINITY;
        let mut best_u = [0; 64];
        let mut best_v = [0; 64];
        for mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
            pu.pred_large(cx, cy, 8, mode);
            pv.pred_large(cx, cy, 8, mode);
            let mut top = above.nz;
            let mut side = left.nz;
            let mut error = 0.0;
            let mut bits = chroma_mode_path(mode)
                .iter()
                .map(|&(p, b)| self.rate.bit(p, b))
                .sum::<f32>();
            let mut blocks = [[0; 16]; 8];
            for (begin, plane, targets) in [(4, &mut *pu, &u_targets), (6, &mut *pv, &v_targets)] {
                for (i, target) in targets.iter().enumerate() {
                    let (row, col) = (i / 2, i % 2);
                    let (qx, qy) = (cx + 4 * col, cy + 4 * row);
                    let local = self.quantize(
                        target.transform(plane, qx, qy),
                        quant.uv,
                        2,
                        0,
                        top[begin + col],
                        side[begin + row],
                        target.mean_weight() * self.chroma_weight,
                    );
                    bits += self.bits(&local, 2, 0, top[begin + col], side[begin + row]);
                    top[begin + col] = nonzero(&local, 0);
                    side[begin + row] = top[begin + col];
                    plane.add(qx, qy, dequantize(local, quant.uv));
                    error += target.error(plane, qx, qy, 0.0);
                    blocks[2 * (begin - 4) + i] = local;
                }
            }
            let cost = self.score(error * self.chroma_weight, bits);
            if cost < chroma_score {
                chroma_score = cost;
                out.uv_mode = mode;
                out.levels[16..].copy_from_slice(&blocks);
                best_u = plane_copy(pu, cx, cy, 8);
                best_v = plane_copy(pv, cx, cy, 8);
            }
        }
        plane_restore(pu, cx, cy, 8, &best_u);
        plane_restore(pv, cx, cy, 8, &best_v);

        // Evaluate macroblock skip (zero residuals -> omits all 25 EOB tokens).
        if !out.skip() {
            let saved_y: [u8; 256] = plane_copy(py, x, y, 16);
            let skip_p = self.skip_probability.unwrap_or(240);
            let coded_cost =
                y_cost + chroma_score + self.lambda * self.mode_bias * self.rate.bit(skip_p, false);
            let mut best_skip_cost = coded_cost;
            let mut chosen_skip: Option<(u8, u8)> = None;
            let uv_skip_mode = out.uv_mode;
            pu.pred_large(cx, cy, 8, uv_skip_mode);
            pv.pred_large(cx, cy, 8, uv_skip_mode);
            let skip_uv_err: f32 = u_targets
                .iter()
                .enumerate()
                .map(|(i, t)| t.error(pu, cx + 4 * (i % 2), cy + 4 * (i / 2), 0.0))
                .sum::<f32>()
                + v_targets
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.error(pv, cx + 4 * (i % 2), cy + 4 * (i / 2), 0.0))
                    .sum::<f32>();
            let uv_mode_rate: f32 = chroma_mode_path(uv_skip_mode)
                .iter()
                .map(|&(p, b)| self.rate.bit(p, b))
                .sum();
            let base_skip_rate = self.rate.bit(skip_p, true) + self.rate.bit(145, true) + uv_mode_rate;
            let mut best_skip_y = [0u8; 256];
            for y_skip_mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
                py.pred_large(x, y, 16, y_skip_mode);
                let skip_y_err: f32 = y_targets
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.error(py, x + 4 * (i % 4), y + 4 * (i / 4), LUMA_PSY))
                    .sum();
                let skip_rate = base_skip_rate
                    + large_mode_path(y_skip_mode)
                        .iter()
                        .map(|&(p, b)| self.rate.bit(p, b))
                        .sum::<f32>();
                let skip_cost =
                    self.score(skip_y_err + skip_uv_err * self.chroma_weight, skip_rate);
                if skip_cost < best_skip_cost {
                    best_skip_cost = skip_cost;
                    chosen_skip = Some((y_skip_mode, uv_skip_mode));
                    best_skip_y = plane_copy(py, x, y, 16);
                }
            }
            if let Some((ym, uvm)) = chosen_skip {
                plane_restore(py, x, y, 16, &best_skip_y);
                out.y_mode = Some(ym);
                out.uv_mode = uvm;
                out.y_dc = [0; 16];
                out.levels = [[0; 16]; 24];
            } else {
                plane_restore(py, x, y, 16, &saved_y);
                plane_restore(pu, cx, cy, 8, &best_u);
                plane_restore(pv, cx, cy, 8, &best_v);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8::INTRA_TREE;

    #[test]
    fn maps_block_modes_to_the_decoder_tree() {
        for mode in 0..10 {
            let mut node = 0;
            let mut next = 0;
            for &(parent, branch) in mode_path(mode) {
                assert_eq!(parent, node / 2);
                next = INTRA_TREE[node + usize::from(branch)];
                node = next.max(0) as usize;
            }
            assert_eq!((-next) as u8, mode);
        }
    }
}
