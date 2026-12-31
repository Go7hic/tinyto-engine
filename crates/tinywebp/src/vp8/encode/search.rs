use super::super::{
    pixels::{chroma_position, inverse, rgb, walsh, Plane},
    Context, Quant, B_MODES, DC, HORIZONTAL, TRUE_MOTION, VERTICAL, ZIGZAG,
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
    mean_w: f32,
    std_s: f32,
}

impl Target {
    fn from_samples(samples: [u8; 16], weight: [f32; 16]) -> Self {
        let mut sum_s = 0.0f32;
        let mut sum_s2 = 0.0f32;
        let mut sum_w = 0.0f32;
        for i in 0..16 {
            let s = f32::from(samples[i]);
            sum_s += s;
            sum_s2 += s * s;
            sum_w += weight[i];
        }
        let var_s = (sum_s2 - sum_s * sum_s * (1.0 / 16.0)).max(0.0);
        Self {
            samples,
            weight,
            mean_w: sum_w * (1.0 / 16.0),
            std_s: var_s.sqrt(),
        }
    }

    fn new(source: &[u8], weight: &[f32], dims: (usize, usize), x: usize, y: usize) -> Self {
        let (width, height) = dims;
        let at = |i: usize| (y + i / 4).min(height - 1) * width + (x + i % 4).min(width - 1);
        let samples = std::array::from_fn(|i| source[at(i)]);
        let weight = std::array::from_fn(|i| weight[at(i)]);
        Self::from_samples(samples, weight)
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
        self.mean_w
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
        let mut sum_r = 0.0f32;
        let mut sum_r2 = 0.0f32;
        for j in 0..4 {
            let start = (y + j) * plane.stride + x;
            for i in 0..4 {
                let s = f32::from(self.samples[j * 4 + i]);
                let r = f32::from(plane.pixels[start + i]);
                let d = s - r;
                sse += self.weight[j * 4 + i] * d * d;
                sum_r += r;
                sum_r2 += r * r;
            }
        }
        let var_r = (sum_r2 - sum_r * sum_r * (1.0 / 16.0)).max(0.0);
        let contrast_loss = (self.std_s - var_r.sqrt()).powi(2);
        sse + psy * self.mean_w * contrast_loss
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

fn walsh_f32([a, b, c, d]: [f32; 4]) -> [f32; 4] {
    let sum = a + d;
    let diff = a - d;
    [sum + b + c, diff + b - c, sum - b - c, diff - b + c]
}

fn fwht(dc: [f32; 16]) -> [f32; 16] {
    let rows: [[f32; 4]; 4] =
        std::array::from_fn(|i| walsh_f32(std::array::from_fn(|j| dc[4 * i + j])));
    let cols: [[f32; 4]; 4] = std::array::from_fn(|i| walsh_f32(rows.map(|row| row[i])));
    std::array::from_fn(|i| cols[i % 4][i / 4] * 0.5)
}

fn dequantize(levels: Levels, step: [i32; 2]) -> [i32; 16] {
    std::array::from_fn(|i| i32::from(levels[i]) * step[usize::from(i != 0)])
}

fn nonzero(values: &Levels, first: usize) -> bool {
    values[first..].iter().any(|&level| level != 0)
}

pub(super) fn plane_copy<const N: usize>(plane: &Plane, x: usize, y: usize, side: usize) -> [u8; N] {
    std::array::from_fn(|i| plane.pixels[(y + i / side) * plane.stride + x + i % side])
}

pub(super) fn plane_restore(plane: &mut Plane, x: usize, y: usize, side: usize, values: &[u8]) {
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
    pub(super) max_i4_modes: usize,
    pub(super) polish: bool,
}

fn satd_4x4(target: &[u8; 16], plane: &Plane, x: usize, y: usize) -> f32 {
    let mut m = [[0i32; 4]; 4];
    for dy in 0..4 {
        let start = (y + dy) * plane.stride + x;
        let a = i32::from(target[dy * 4]) - i32::from(plane.pixels[start]);
        let b = i32::from(target[dy * 4 + 1]) - i32::from(plane.pixels[start + 1]);
        let c = i32::from(target[dy * 4 + 2]) - i32::from(plane.pixels[start + 2]);
        let d = i32::from(target[dy * 4 + 3]) - i32::from(plane.pixels[start + 3]);
        let s0 = a + b;
        let s1 = c + d;
        let d0 = a - b;
        let d1 = c - d;
        m[dy] = [s0 + s1, d0 + d1, s0 - s1, d0 - d1];
    }
    let mut sum = 0i32;
    for dx in 0..4 {
        let a = m[0][dx];
        let b = m[1][dx];
        let c = m[2][dx];
        let d = m[3][dx];
        let s0 = a + b;
        let s1 = c + d;
        let d0 = a - b;
        let d1 = c - d;
        sum += (s0 + s1).abs() + (d0 + d1).abs() + (s0 - s1).abs() + (d0 - d1).abs();
    }
    sum as f32 * 0.5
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

    /// Exact pixel-domain coordinate descent on a single 4x4 block's quantized levels,
    /// capturing integer IDCT rounding, `[0, 255]` clamping, per-pixel weights, and psy contrast.
    #[allow(clippy::too_many_arguments)]
    fn polish_block4(
        &self,
        plane: &mut Plane,
        x: usize,
        y: usize,
        pred: &[u8; 16],
        target: &Target,
        spectrum: &[f32; 16],
        levels: &mut Levels,
        step: [i32; 2],
        kind: usize,
        first: usize,
        above: bool,
        left: bool,
        dc_override: Option<i32>,
        psy: f32,
        err_scale: f32,
    ) -> (f32, f32) {
        let eval_block = |lv: &Levels, plane: &mut Plane| -> (f32, f32) {
            plane_restore(plane, x, y, 4, pred);
            let mut coeff = dequantize(*lv, step);
            if let Some(dc) = dc_override {
                coeff[0] = dc;
            }
            plane.add(x, y, coeff);
            let err = target.error(plane, x, y, psy) * err_scale;
            let bits = self.bits(lv, kind, first, above, left);
            (err, bits)
        };
        let (mut best_err, mut best_bits) = eval_block(levels, plane);
        let mut best_cost = self.score(best_err, best_bits);
        let mut best_raster: [u8; 16] = plane_copy(plane, x, y, 4);

        for _pass in 0..2 {
            let mut improved = false;
            let last_nz = (first..16)
                .rfind(|&z| levels[ZIGZAG[z]] != 0)
                .unwrap_or(first);
            let end_z = last_nz.max(first + 7).min(15);
            for z in (first..=end_z).rev() {
                let idx = ZIGZAG[z];
                let cur = levels[idx];
                let mut cands = [0i16; 3];
                let mut n = 0usize;
                if cur != 0 {
                    cands[n] = cur - cur.signum();
                    n += 1;
                    if cur.abs() < 2047 {
                        cands[n] = cur + cur.signum();
                        n += 1;
                    }
                    if cur.abs() == 2 {
                        cands[n] = 0;
                        n += 1;
                    }
                } else {
                    let s = spectrum[idx];
                    let q = step[usize::from(idx != 0)] as f32;
                    if s.abs() > 0.40 * q {
                        cands[n] = if s < 0.0 { -1 } else { 1 };
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                let mut best_val = cur;
                for &cand in &cands[..n] {
                    levels[idx] = cand;
                    let (err, bits) = eval_block(levels, plane);
                    let cost = self.score(err, bits);
                    if cost < best_cost {
                        best_cost = cost;
                        best_err = err;
                        best_bits = bits;
                        best_val = cand;
                        best_raster = plane_copy(plane, x, y, 4);
                        improved = true;
                    }
                }
                levels[idx] = best_val;
            }
            if !improved {
                break;
            }
        }
        plane_restore(plane, x, y, 4, &best_raster);
        (best_err, best_bits)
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
    ) -> (Block, f32) {
        let [py, pu, pv] = planes;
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

        // 1. Encode Chroma (U, V) first (independent of Y) so Y can compensate
        //    closed-loop for quantized chroma RGB error.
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
                    plane.add(qx, qy, dequantize(local, quant.uv));
                    error += target.error(plane, qx, qy, 0.0);
                    top[begin + col] = nonzero(&local, 0);
                    side[begin + row] = top[begin + col];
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
        if self.polish {
            // Polish only the winning UV mode (4x faster than polishing all 4 modes).
            pu.pred_large(cx, cy, 8, out.uv_mode);
            pv.pred_large(cx, cy, 8, out.uv_mode);
            let mut top = above.nz;
            let mut side = left.nz;
            let mut error = 0.0;
            let mut bits = chroma_mode_path(out.uv_mode)
                .iter()
                .map(|&(p, b)| self.rate.bit(p, b))
                .sum::<f32>();
            for (begin, plane, targets) in [(4, &mut *pu, &u_targets), (6, &mut *pv, &v_targets)] {
                for (i, target) in targets.iter().enumerate() {
                    let (row, col) = (i / 2, i % 2);
                    let (qx, qy) = (cx + 4 * col, cy + 4 * row);
                    let pred: [u8; 16] = plane_copy(plane, qx, qy, 4);
                    let spec = target.transform(plane, qx, qy);
                    let idx = 16 + 2 * (begin - 4) + i;
                    let (e_scaled, b) = self.polish_block4(
                        plane,
                        qx,
                        qy,
                        &pred,
                        target,
                        &spec,
                        &mut out.levels[idx],
                        quant.uv,
                        2,
                        0,
                        top[begin + col],
                        side[begin + row],
                        None,
                        0.0,
                        self.chroma_weight,
                    );
                    bits += b;
                    error += e_scaled / self.chroma_weight;
                    top[begin + col] = nonzero(&out.levels[idx], 0);
                    side[begin + row] = top[begin + col];
                }
            }
            chroma_score = self.score(error * self.chroma_weight, bits);
            best_u = plane_copy(pu, cx, cy, 8);
            best_v = plane_copy(pv, cx, cy, 8);
        } else {
            plane_restore(pu, cx, cy, 8, &best_u);
            plane_restore(pv, cx, cy, 8, &best_v);
        }

        // 2. Build closed-loop chroma-compensated 16x16 luma targets.
        let (cw, ch) = uv_dims;
        let (cx_end, cy_end) = (cx + 8, cy + 8);
        let mut y_cl = [0u8; 256];
        for dy in 0..16 {
            let py_c = (y + dy).min(source.height - 1);
            let (cy0, ny0) = chroma_position(py_c, ch);
            for dx in 0..16 {
                let px_c = (x + dx).min(source.width - 1);
                let (cx0, nx0) = chroma_position(px_c, cw);
                let get_u = |ux: usize, uy: usize| -> i32 {
                    if ux < cx_end && uy < cy_end {
                        i32::from(pu.pixels[uy * pu.stride + ux])
                    } else {
                        i32::from(source.u[uy * cw + ux])
                    }
                };
                let get_v = |ux: usize, uy: usize| -> i32 {
                    if ux < cx_end && uy < cy_end {
                        i32::from(pv.pixels[uy * pv.stride + ux])
                    } else {
                        i32::from(source.v[uy * cw + ux])
                    }
                };
                let u_hat = (9 * get_u(cx0, cy0)
                    + 3 * get_u(nx0, cy0)
                    + 3 * get_u(cx0, ny0)
                    + get_u(nx0, ny0)
                    + 8)
                    >> 4;
                let v_hat = (9 * get_v(cx0, cy0)
                    + 3 * get_v(nx0, cy0)
                    + 3 * get_v(cx0, ny0)
                    + get_v(nx0, ny0)
                    + 8)
                    >> 4;
                let base_y = i32::from(source.y[py_c * source.width + px_c]);
                let [sr, sg, sb] = source.rgb[py_c * source.width + px_c].map(i32::from);
                let [r0, g0, b0] = rgb(base_y, u_hat, v_hat).map(i32::from);
                let sum_d = (sr - r0) + (sg - g0) + (sb - b0);
                let adj = if sum_d.abs() < 4 {
                    base_y
                } else {
                    let dy_comp = (0.70 * 0.286_28 * sum_d as f32).round() as i32;
                    (base_y + dy_comp.clamp(-12, 12)).clamp(0, 255)
                };
                y_cl[dy * 16 + dx] = adj as u8;
            }
        }
        let y_targets: [Target; 16] = std::array::from_fn(|i| {
            let bx = 4 * (i % 4);
            let by = 4 * (i / 4);
            let samples = std::array::from_fn(|k| y_cl[(by + k / 4) * 16 + bx + k % 4]);
            let weight = std::array::from_fn(|k| {
                let px_c = (x + bx + k % 4).min(source.width - 1);
                let py_c = (y + by + k / 4).min(source.height - 1);
                y_weight[py_c * source.width + px_c]
            });
            Target::from_samples(samples, weight)
        });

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
                let (qx, qy) = (x + 4 * col, y + 4 * row);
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
                let mut coeff = dequantize(local, quant.y);
                coeff[0] = reconstructed[i];
                py.add(qx, qy, coeff);
                error += y_targets[i].error(py, qx, qy, LUMA_PSY);
                let has = nonzero(&local, 1);
                top[col] = has;
                side[row] = has;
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
        if self.polish {
            // Polish the winning I16x16 mode's Y2 Walsh DC and 16 AC blocks in pixel domain.
            let mode = out.y_mode.unwrap();
            py.pred_large(x, y, 16, mode);
            let pred16: [u8; 256] = plane_copy(py, x, y, 16);
            let spectra = std::array::from_fn::<_, 16, _>(|i| {
                y_targets[i].transform(py, x + 4 * (i % 4), y + 4 * (i / 4))
            });
            let dc_spec = fwht(spectra.map(|d| d[0]));
            let mode_rate = self.rate.bit(145, true)
                + large_mode_path(mode)
                    .iter()
                    .map(|&(p, b)| self.rate.bit(p, b))
                    .sum::<f32>();
            let eval_dc = |dc_lv: &Levels, ac_blocks: &[Levels; 16], py: &mut Plane| -> (f32, f32) {
                plane_restore(py, x, y, 16, &pred16);
                let rec_dc = inverse(dequantize(*dc_lv, quant.y_dc), walsh, 3);
                let mut err = 0.0f32;
                for i in 0..16 {
                    let (qx, qy) = (x + 4 * (i % 4), y + 4 * (i / 4));
                    let mut coeff = dequantize(ac_blocks[i], quant.y);
                    coeff[0] = rec_dc[i];
                    py.add(qx, qy, coeff);
                    err += y_targets[i].error(py, qx, qy, LUMA_PSY);
                }
                let bits = self.bits(dc_lv, 1, 0, above.y_dc, left.y_dc);
                (err, bits)
            };
            let mut ac_blocks: [Levels; 16] = std::array::from_fn(|i| out.levels[i]);
            let (mut best_dc_err, mut best_dc_bits) = eval_dc(&out.y_dc, &ac_blocks, py);
            let mut best_dc_cost = self.score(best_dc_err, best_dc_bits);
            let last_dc_nz = (0..16).rfind(|&z| out.y_dc[ZIGZAG[z]] != 0).unwrap_or(0);
            let end_dc = last_dc_nz.max(5).min(15);
            for z in (0..=end_dc).rev() {
                let idx = ZIGZAG[z];
                let cur = out.y_dc[idx];
                let mut cands = [0i16; 3];
                let mut n = 0usize;
                if cur != 0 {
                    cands[n] = cur - cur.signum();
                    n += 1;
                    if cur.abs() < 2047 {
                        cands[n] = cur + cur.signum();
                        n += 1;
                    }
                    if cur.abs() == 2 {
                        cands[n] = 0;
                        n += 1;
                    }
                } else if z <= 5 {
                    let s = dc_spec[idx];
                    let q = quant.y_dc[usize::from(idx != 0)] as f32;
                    if s.abs() > 0.35 * q {
                        cands[n] = if s < 0.0 { -1 } else { 1 };
                        n += 1;
                    }
                }
                let mut best_val = cur;
                for &cand in &cands[..n] {
                    out.y_dc[idx] = cand;
                    let (err, bits) = eval_dc(&out.y_dc, &ac_blocks, py);
                    let cost = self.score(err, bits);
                    if cost < best_dc_cost {
                        best_dc_cost = cost;
                        best_dc_err = err;
                        best_dc_bits = bits;
                        best_val = cand;
                    }
                }
                out.y_dc[idx] = best_val;
            }
            let _ = best_dc_err;
            plane_restore(py, x, y, 16, &pred16);
            let rec_dc = inverse(dequantize(out.y_dc, quant.y_dc), walsh, 3);
            let mut top = above.nz;
            let mut side = left.nz;
            let mut error = 0.0f32;
            let mut rate = mode_rate + best_dc_bits;
            for i in 0..16 {
                let row = i / 4;
                let col = i % 4;
                let (qx, qy) = (x + 4 * col, y + 4 * row);
                let pred4: [u8; 16] = plane_copy(py, qx, qy, 4);
                let (e, b) = self.polish_block4(
                    py,
                    qx,
                    qy,
                    &pred4,
                    &y_targets[i],
                    &spectra[i],
                    &mut ac_blocks[i],
                    quant.y,
                    0,
                    1,
                    top[col],
                    side[row],
                    Some(rec_dc[i]),
                    LUMA_PSY,
                    1.0,
                );
                error += e;
                rate += b;
                let has = nonzero(&ac_blocks[i], 1);
                top[col] = has;
                side[row] = has;
            }
            large_error = self.score(error, rate);
            out.levels[..16].copy_from_slice(&ac_blocks);
            image16 = plane_copy(py, x, y, 16);
        }
        let mut score4 = self.lambda * self.mode_bias * self.rate.bit(145, false);
        let mut modes_top = above.modes;
        let mut modes_left = left.modes;
        let mut top = above.nz;
        let mut side = left.nz;
        let mut modes = [DC; 16];
        let mut levels = [[0; 16]; 16];
        // Boundary-boosted weights for I4x4 (exact mean = 1.000): right column (dx==3)
        // and bottom row (dy==3) serve as intra prediction references for downstream blocks.
        const BOUNDARY_BOOST: [f32; 16] = [
            0.942, 0.942, 0.942, 1.056,
            0.942, 0.942, 0.942, 1.056,
            0.942, 0.942, 0.942, 1.056,
            1.056, 1.056, 1.056, 1.186,
        ];
        let y_targets_i4: [Target; 16] = std::array::from_fn(|i| {
            let t = y_targets[i];
            let weight = std::array::from_fn(|k| t.weight[k] * BOUNDARY_BOOST[k]);
            Target::from_samples(t.samples, weight)
        });

        for (i, target) in y_targets_i4.iter().enumerate() {
            let (row, col) = (i / 4, i % 4);
            let (qx, qy) = (x + 4 * col, y + 4 * row);
            let probabilities = small_mode_probs(modes_top[col], modes_left[row]);
            let mut mode_bits = [0.0f32; 10];
            for mode in 0u8..10 {
                mode_bits[usize::from(mode)] = mode_path(mode)
                    .iter()
                    .map(|&(node, bit)| self.rate.bit(probabilities[node], bit))
                    .sum::<f32>();
            }
            let mut order: [u8; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
            let eval_count = self.max_i4_modes.min(10);
            if eval_count < 10 {
                let satd_lambda = (self.lambda * self.mode_bias / target.mean_w.max(0.25))
                    .sqrt()
                    * 2.2;
                let mut rough = [0.0f32; 10];
                for mode in 0u8..10 {
                    py.pred_small(qx, qy, mode);
                    rough[usize::from(mode)] =
                        satd_4x4(&target.samples, py, qx, qy)
                            + satd_lambda * mode_bits[usize::from(mode)];
                }
                order.sort_unstable_by(|&a, &b| {
                    rough[usize::from(a)].total_cmp(&rough[usize::from(b)])
                });
            }
            let mut best = (f32::INFINITY, DC, [0; 16], [0; 16]);
            let mut second = (f32::INFINITY, DC, [0; 16], [0; 16]);
            for &mode in &order[..eval_count] {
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
                let bits = mode_bits[usize::from(mode)]
                    + self.bits(&local, 3, 0, top[col], side[row]);
                let score = self.score(target.error(py, qx, qy, LUMA_PSY), bits);
                if score < best.0 {
                    second = best;
                    best = (score, mode, local, plane_copy(py, qx, qy, 4));
                } else if score < second.0 {
                    second = (score, mode, local, plane_copy(py, qx, qy, 4));
                }
            }
            // 1-step I4x4 lookahead on close mode races: account for how the chosen mode
            // and right-edge pixels affect the immediate right neighbor's mode cost + SATD.
            if self.polish && col < 3 && second.0 < best.0 * 1.08 + 10.0 {
                let next_target = &y_targets_i4[i + 1];
                let (nx, ny) = (qx + 4, qy);
                let satd_lambda =
                    (self.lambda * self.mode_bias / next_target.mean_w.max(0.25)).sqrt() * 2.2;
                let mut lookahead_cost = |cand: &(f32, u8, Levels, [u8; 16])| -> f32 {
                    plane_restore(py, qx, qy, 4, &cand.3);
                    let next_probs = small_mode_probs(modes_top[col + 1], cand.1);
                    let mut best_next = f32::INFINITY;
                    for nm in 0u8..10 {
                        py.pred_small(nx, ny, nm);
                        let mb: f32 = mode_path(nm)
                            .iter()
                            .map(|&(node, bit)| self.rate.bit(next_probs[node], bit))
                            .sum();
                        let r = satd_4x4(&next_target.samples, py, nx, ny) + satd_lambda * mb;
                        if r < best_next {
                            best_next = r;
                        }
                    }
                    cand.0 + 0.25 * best_next * satd_lambda * 0.45
                };
                if lookahead_cost(&second) < lookahead_cost(&best) {
                    best = second;
                }
            }
            let (mut score, mode, mut local, mut raster) = best;
            if self.polish {
                py.pred_small(qx, qy, mode);
                let pred: [u8; 16] = plane_copy(py, qx, qy, 4);
                let spec = target.transform(py, qx, qy);
                let (e, b) = self.polish_block4(
                    py,
                    qx,
                    qy,
                    &pred,
                    target,
                    &spec,
                    &mut local,
                    quant.y,
                    3,
                    0,
                    top[col],
                    side[row],
                    None,
                    LUMA_PSY,
                    1.0,
                );
                score = self.score(e, mode_bits[usize::from(mode)] + b);
                raster = plane_copy(py, qx, qy, 4);
            } else {
                plane_restore(py, qx, qy, 4, &raster);
            }
            let _ = raster;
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

        let mut total_cost = y_cost + chroma_score;
        // Evaluate macroblock skip (zero residuals -> omits all 25 EOB tokens).
        if !out.skip() {
            let saved_y: [u8; 256] = plane_copy(py, x, y, 16);
            let skip_p = self.skip_probability.unwrap_or(240);
            let coded_cost =
                total_cost + self.lambda * self.mode_bias * self.rate.bit(skip_p, false);
            let mut best_skip_uv = (f32::INFINITY, DC, [0u8; 64], [0u8; 64]);
            for uv_skip_mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
                pu.pred_large(cx, cy, 8, uv_skip_mode);
                pv.pred_large(cx, cy, 8, uv_skip_mode);
                let uv_err: f32 = u_targets
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.error(pu, cx + 4 * (i % 2), cy + 4 * (i / 2), 0.0))
                    .sum::<f32>()
                    + v_targets
                        .iter()
                        .enumerate()
                        .map(|(i, t)| t.error(pv, cx + 4 * (i % 2), cy + 4 * (i / 2), 0.0))
                        .sum::<f32>();
                let uv_rate: f32 = chroma_mode_path(uv_skip_mode)
                    .iter()
                    .map(|&(p, b)| self.rate.bit(p, b))
                    .sum();
                let uv_cost = self.score(uv_err * self.chroma_weight, uv_rate);
                if uv_cost < best_skip_uv.0 {
                    best_skip_uv = (
                        uv_cost,
                        uv_skip_mode,
                        plane_copy(pu, cx, cy, 8),
                        plane_copy(pv, cx, cy, 8),
                    );
                }
            }
            let (best_uv_cost, uv_skip_mode, skip_u, skip_v) = best_skip_uv;
            let base_skip_rate = self.rate.bit(skip_p, true) + self.rate.bit(145, true);
            let mut best_skip_cost = coded_cost;
            let mut chosen_skip: Option<u8> = None;
            let mut best_skip_y = [0u8; 256];
            for y_skip_mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
                py.pred_large(x, y, 16, y_skip_mode);
                let skip_y_err: f32 = y_targets
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.error(py, x + 4 * (i % 4), y + 4 * (i / 4), LUMA_PSY))
                    .sum();
                let skip_y_rate = base_skip_rate
                    + large_mode_path(y_skip_mode)
                        .iter()
                        .map(|&(p, b)| self.rate.bit(p, b))
                        .sum::<f32>();
                let skip_cost = self.score(skip_y_err, skip_y_rate) + best_uv_cost;
                if skip_cost < best_skip_cost {
                    best_skip_cost = skip_cost;
                    chosen_skip = Some(y_skip_mode);
                    best_skip_y = plane_copy(py, x, y, 16);
                }
            }
            if let Some(ym) = chosen_skip {
                plane_restore(py, x, y, 16, &best_skip_y);
                plane_restore(pu, cx, cy, 8, &skip_u);
                plane_restore(pv, cx, cy, 8, &skip_v);
                out.y_mode = Some(ym);
                out.uv_mode = uv_skip_mode;
                out.y_dc = [0; 16];
                out.levels = [[0; 16]; 24];
                total_cost = best_skip_cost;
            } else {
                plane_restore(py, x, y, 16, &saved_y);
                plane_restore(pu, cx, cy, 8, &best_u);
                plane_restore(pv, cx, cy, 8, &best_v);
                total_cost = if self.skip_probability.is_some() {
                    coded_cost
                } else {
                    y_cost + chroma_score
                };
            }
        } else if let Some(skip_p) = self.skip_probability {
            total_cost += self.lambda * self.mode_bias * self.rate.bit(skip_p, true);
        }
        (out, total_cost)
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
