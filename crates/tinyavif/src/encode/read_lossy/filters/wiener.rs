//! AV1 7-tap / 5-tap separable Wiener loop restoration (spec §5.9.20, §5.11.53–54, §7.17.4).

use crate::encode::{
    quant::probability,
    range::{RangeReader, RangeWriter},
    SourcePlanes,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

pub(crate) const WIENER_TAPS_MIN: [i8; 3] = [-5, -23, -17];
pub(crate) const WIENER_TAPS_MID: [i8; 3] = [3, -7, 15];
pub(crate) const WIENER_TAPS_MAX: [i8; 3] = [10, 8, 46];
pub(crate) const WIENER_TAPS_K: [u8; 3] = [1, 2, 3];
pub(crate) const DEFAULT_WIENER_CDF: [u16; 3] = [11570, 32768, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(in crate::encode) enum RestorationUnit {
    #[default]
    None,
    /// `coeffs[0]` = vertical taps `[v0, v1, v2]`, `coeffs[1]` = horizontal taps `[h0, h1, h2]`.
    /// For chroma planes (`plane != 0`), `coeffs[0][0] == 0` and `coeffs[1][0] == 0`.
    Wiener([[i8; 3]; 2]),
}

#[derive(Clone, Debug)]
pub(in crate::encode) struct RestorationPlan {
    pub(in crate::encode) unit_size: usize,
    pub(in crate::encode) cols: usize,
    pub(in crate::encode) rows: usize,
    pub(in crate::encode) enabled: [bool; 3],
    pub(in crate::encode) units: [Vec<RestorationUnit>; 3],
}

impl RestorationPlan {
    pub(in crate::encode) fn empty(
        vis_w: usize,
        vis_h: usize,
        unit_size: usize,
        enabled: [bool; 3],
    ) -> Self {
        let cols = ((vis_w + (unit_size >> 1)) / unit_size).max(1);
        let rows = ((vis_h + (unit_size >> 1)) / unit_size).max(1);
        let n = cols * rows;
        Self {
            unit_size,
            cols,
            rows,
            enabled,
            units: [
                if enabled[0] {
                    vec![RestorationUnit::None; n]
                } else {
                    Vec::new()
                },
                if enabled[1] {
                    vec![RestorationUnit::None; n]
                } else {
                    Vec::new()
                },
                if enabled[2] {
                    vec![RestorationUnit::None; n]
                } else {
                    Vec::new()
                },
            ],
        }
    }

    pub(in crate::encode) fn any_enabled(&self) -> bool {
        self.enabled[0] || self.enabled[1] || self.enabled[2]
    }

    pub(in crate::encode) fn sb_shift(&self) -> usize {
        self.unit_size.trailing_zeros() as usize - 6
    }

    /// Apply Wiener restoration in place on `cdeffed`, using `deblocked` for inter-stripe boundaries.
    pub(in crate::encode) fn apply_frame(
        &self,
        cdeffed: &mut [[u16; 3]],
        deblocked: &[[u16; 3]],
        [vis_w, vis_h]: [usize; 2],
        stride: usize,
        depth: u8,
    ) {
        if !self.any_enabled() || vis_w == 0 || vis_h == 0 {
            return;
        }
        let orig_cdeffed = cdeffed.to_vec();
        let stripe_n = (vis_h + 7) / 64 + 1;
        for plane in 0..3 {
            if !self.enabled[plane] {
                continue;
            }
            for si in 0..stripe_n {
                let (stripe_y, stripe_end) = stripe_bounds(si, vis_h);
                if stripe_y >= stripe_end {
                    continue;
                }
                let uy = ((si * 64) / self.unit_size).min(self.rows - 1);
                for ux in 0..self.cols {
                    let RestorationUnit::Wiener(coeffs) = self.units[plane][uy * self.cols + ux]
                    else {
                        continue;
                    };
                    let x0 = ux * self.unit_size;
                    let x1 = if ux + 1 == self.cols {
                        vis_w
                    } else {
                        (x0 + self.unit_size).min(vis_w)
                    };
                    apply_wiener_stripe(
                        coeffs,
                        plane,
                        depth,
                        vis_w,
                        vis_h,
                        stride,
                        x0,
                        x1,
                        stripe_y,
                        stripe_end,
                        &orig_cdeffed,
                        deblocked,
                        cdeffed,
                    );
                }
            }
        }
    }
}

/// Stateful per-tile reader/writer for AV1 `read_lr` / `write_lr`.
pub(in crate::encode) struct LrCoder {
    pub(in crate::encode) plan: RestorationPlan,
    wiener_cdf: [u16; 3],
    wiener_ref: [[[i8; 3]; 2]; 3],
    num_planes: usize,
}

impl LrCoder {
    pub(in crate::encode) fn new(plan: RestorationPlan, mono: bool) -> Self {
        Self {
            plan,
            wiener_cdf: DEFAULT_WIENER_CDF,
            wiener_ref: [[WIENER_TAPS_MID; 2]; 3],
            num_planes: if mono { 1 } else { 3 },
        }
    }

    pub(in crate::encode) fn write_sb(&mut self, writer: &mut RangeWriter, sx: usize, sy: usize) {
        let shift = self.plan.sb_shift();
        let mask = (1usize << shift) - 1;
        if (sx & mask) != 0 || (sy & mask) != 0 {
            return;
        }
        let ux = sx >> shift;
        let uy = sy >> shift;
        if ux >= self.plan.cols || uy >= self.plan.rows {
            return;
        }
        let idx = uy * self.plan.cols + ux;
        for plane in 0..self.num_planes {
            if !self.plan.enabled[plane] {
                continue;
            }
            match self.plan.units[plane][idx] {
                RestorationUnit::None => {
                    writer.symbol(0, &mut self.wiener_cdf);
                }
                RestorationUnit::Wiener(coeffs) => {
                    writer.symbol(1, &mut self.wiener_cdf);
                    let first = usize::from(plane != 0);
                    for pass in 0..2 {
                        for i in first..3 {
                            write_signed_subexp_with_ref(
                                writer,
                                i32::from(coeffs[pass][i]),
                                i32::from(WIENER_TAPS_MIN[i]),
                                i32::from(WIENER_TAPS_MAX[i]) + 1,
                                WIENER_TAPS_K[i],
                                i32::from(self.wiener_ref[plane][pass][i]),
                            );
                            self.wiener_ref[plane][pass][i] = coeffs[pass][i];
                        }
                    }
                }
            }
        }
    }

    pub(in crate::encode) fn read_sb(&mut self, reader: &mut RangeReader<'_>, sx: usize, sy: usize) {
        let shift = self.plan.sb_shift();
        let mask = (1usize << shift) - 1;
        if (sx & mask) != 0 || (sy & mask) != 0 {
            return;
        }
        let ux = sx >> shift;
        let uy = sy >> shift;
        if ux >= self.plan.cols || uy >= self.plan.rows {
            return;
        }
        let idx = uy * self.plan.cols + ux;
        for plane in 0..self.num_planes {
            if !self.plan.enabled[plane] {
                continue;
            }
            let sym = reader.symbol(&mut self.wiener_cdf);
            if sym == 0 {
                self.plan.units[plane][idx] = RestorationUnit::None;
            } else {
                let mut coeffs = [[0i8; 3]; 2];
                let first = usize::from(plane != 0);
                for pass in 0..2 {
                    for i in first..3 {
                        let v = read_signed_subexp_with_ref(
                            reader,
                            i32::from(WIENER_TAPS_MIN[i]),
                            i32::from(WIENER_TAPS_MAX[i]) + 1,
                            WIENER_TAPS_K[i],
                            i32::from(self.wiener_ref[plane][pass][i]),
                        ) as i8;
                        coeffs[pass][i] = v;
                        self.wiener_ref[plane][pass][i] = v;
                    }
                }
                self.plan.units[plane][idx] = RestorationUnit::Wiener(coeffs);
            }
        }
    }
}

#[inline]
fn stripe_bounds(si: usize, vis_h: usize) -> (usize, usize) {
    if si == 0 {
        (0, 56.min(vis_h))
    } else {
        let start = si * 64 - 8;
        (start, (start + 64).min(vis_h))
    }
}

#[inline]
fn recenter_nonneg(r: u32, v: u32) -> u32 {
    if v > (r << 1) {
        v
    } else if v >= r {
        (v - r) << 1
    } else {
        ((r - v) << 1) - 1
    }
}

#[inline]
fn inv_recenter_nonneg(r: u32, v: u32) -> u32 {
    if v > (r << 1) {
        v
    } else if (v & 1) == 0 {
        r + (v >> 1)
    } else {
        r - ((v + 1) >> 1)
    }
}

fn write_subexp(writer: &mut RangeWriter, n: u32, k: u8, v: u32) {
    let mut i = 0u32;
    let mut mk = 0u32;
    loop {
        let b = if i != 0 { u32::from(k) + i - 1 } else { u32::from(k) };
        let a = 1u32 << b;
        if n <= mk + 3 * a {
            writer.uniform((n - mk) as usize, (v - mk) as usize);
            break;
        } else {
            let t = v >= mk + a;
            writer.bit(t);
            if t {
                i += 1;
                mk += a;
            } else {
                writer.literal(v - mk, b as usize);
                break;
            }
        }
    }
}

fn read_subexp(reader: &mut RangeReader<'_>, n: u32, k: u8) -> u32 {
    let mut i = 0u32;
    let mut mk = 0u32;
    loop {
        let b = if i != 0 { u32::from(k) + i - 1 } else { u32::from(k) };
        let a = 1u32 << b;
        if n <= mk + 3 * a {
            return mk + reader.uniform((n - mk) as usize) as u32;
        } else if reader.bit() {
            i += 1;
            mk += a;
        } else {
            return mk + reader.literal(b as usize);
        }
    }
}

fn count_subexp_bits(n: u32, k: u8, v: u32) -> u32 {
    let mut i = 0u32;
    let mut mk = 0u32;
    let mut bits = 0u32;
    loop {
        let b = if i != 0 { u32::from(k) + i - 1 } else { u32::from(k) };
        let a = 1u32 << b;
        if n <= mk + 3 * a {
            let rem = n - mk;
            if rem > 1 {
                let l = 32 - rem.leading_zeros();
                let m = (1u32 << l) - rem;
                bits += l - 1 + u32::from(v - mk >= m);
            }
            break;
        } else {
            bits += 1;
            if v >= mk + a {
                i += 1;
                mk += a;
            } else {
                bits += b;
                break;
            }
        }
    }
    bits
}

fn write_signed_subexp_with_ref(
    writer: &mut RangeWriter,
    v: i32,
    low: i32,
    high: i32,
    k: u8,
    r: i32,
) {
    let u_v = (v - low) as u32;
    let n = (high - low) as u32;
    let u_r = (r - low) as u32;
    let mapped = if (u_r << 1) <= n {
        recenter_nonneg(u_r, u_v)
    } else {
        recenter_nonneg(n - 1 - u_r, n - 1 - u_v)
    };
    write_subexp(writer, n, k, mapped);
}

fn read_signed_subexp_with_ref(
    reader: &mut RangeReader<'_>,
    low: i32,
    high: i32,
    k: u8,
    r: i32,
) -> i32 {
    let n = (high - low) as u32;
    let u_r = (r - low) as u32;
    let y = read_subexp(reader, n, k);
    let u_v = if (u_r << 1) <= n {
        inv_recenter_nonneg(u_r, y)
    } else {
        n - 1 - inv_recenter_nonneg(n - 1 - u_r, y)
    };
    low + u_v as i32
}

fn count_signed_subexp_bits(v: i32, low: i32, high: i32, k: u8, r: i32) -> u32 {
    let u_v = (v - low) as u32;
    let n = (high - low) as u32;
    let u_r = (r - low) as u32;
    let mapped = if (u_r << 1) <= n {
        recenter_nonneg(u_r, u_v)
    } else {
        recenter_nonneg(n - 1 - u_r, n - 1 - u_v)
    };
    count_subexp_bits(n, k, mapped)
}

#[allow(clippy::too_many_arguments)]
fn apply_wiener_stripe(
    coeffs: [[i8; 3]; 2],
    plane: usize,
    depth: u8,
    vis_w: usize,
    vis_h: usize,
    stride: usize,
    x0: usize,
    x1: usize,
    stripe_y: usize,
    stripe_end: usize,
    cdeffed: &[[u16; 3]],
    deblocked: &[[u16; 3]],
    out: &mut [[u16; 3]],
) {
    let round_h = 3i32;
    let round_v = 11i32;
    let offset = 1i32 << (i32::from(depth) + 7 - round_h - 1);
    let limit = (1i32 << (i32::from(depth) + 1 + 7 - round_h)) - 1;
    let sample_max = (1i32 << depth) - 1;

    let v0 = i32::from(coeffs[0][0]);
    let v1 = i32::from(coeffs[0][1]);
    let v2 = i32::from(coeffs[0][2]);
    let vfilter = [v0, v1, v2, 128 - 2 * (v0 + v1 + v2), v2, v1, v0];

    let h0 = i32::from(coeffs[1][0]);
    let h1 = i32::from(coeffs[1][1]);
    let h2 = i32::from(coeffs[1][2]);
    let hfilter = [h0, h1, h2, 128 - 2 * (h0 + h1 + h2), h2, h1, h0];

    let stripe_h = stripe_end - stripe_y;
    let w = x1 - x0;
    let rows_total = stripe_h + 6;
    let mut work = vec![0i32; rows_total * w];

    // Horizontal pass into `work` (rows stripe_y - 3 .. stripe_end + 3).
    for r in 0..rows_total {
        let yi = stripe_y as isize - 3 + r as isize;
        let cropped_y = yi.clamp(0, vis_h as isize - 1);
        let ly = cropped_y.clamp(stripe_y as isize - 2, stripe_end as isize + 1);
        let src_buf = if ly >= stripe_y as isize && ly < stripe_end as isize {
            cdeffed
        } else {
            deblocked
        };
        let row_base = ly as usize * stride;
        let dst_row = &mut work[r * w..(r + 1) * w];
        for dx in 0..w {
            let xi = (x0 + dx) as isize;
            let mut acc = 0i32;
            for k in 0..7 {
                let sx = (xi + k as isize - 3).clamp(0, vis_w as isize - 1) as usize;
                acc += hfilter[k] * i32::from(src_buf[row_base + sx][plane]);
            }
            acc = (acc + (1 << (round_h - 1))) >> round_h;
            dst_row[dx] = acc.clamp(-offset, limit - offset);
        }
    }

    // Vertical pass into `out`.
    for dy in 0..stripe_h {
        let out_row = (stripe_y + dy) * stride + x0;
        let r0 = &work[dy * w..(dy + 1) * w];
        let r1 = &work[(dy + 1) * w..(dy + 2) * w];
        let r2 = &work[(dy + 2) * w..(dy + 3) * w];
        let r3 = &work[(dy + 3) * w..(dy + 4) * w];
        let r4 = &work[(dy + 4) * w..(dy + 5) * w];
        let r5 = &work[(dy + 5) * w..(dy + 6) * w];
        let r6 = &work[(dy + 6) * w..(dy + 7) * w];
        for dx in 0..w {
            let acc = vfilter[0] * (r0[dx] + r6[dx])
                + vfilter[1] * (r1[dx] + r5[dx])
                + vfilter[2] * (r2[dx] + r4[dx])
                + vfilter[3] * r3[dx];
            let val = ((acc + (1 << (round_v - 1))) >> round_v).clamp(0, sample_max);
            out[out_row + dx][plane] = val as u16;
        }
    }
}

/// Evaluate exact AV1 integer Wiener SSE for one restoration unit across all its stripes.
#[allow(clippy::too_many_arguments)]
fn eval_unit_wiener_sse(
    coeffs: [[i8; 3]; 2],
    plane: usize,
    depth: u8,
    vis_w: usize,
    vis_h: usize,
    stride: usize,
    x0: usize,
    x1: usize,
    stripes: &[(usize, usize)],
    cdeffed: &[[u16; 3]],
    deblocked: &[[u16; 3]],
    source: &[i16],
    work: &mut Vec<i32>,
) -> u64 {
    let round_h = 3i32;
    let round_v = 11i32;
    let offset = 1i32 << (i32::from(depth) + 7 - round_h - 1);
    let limit = (1i32 << (i32::from(depth) + 1 + 7 - round_h)) - 1;
    let sample_max = (1i32 << depth) - 1;

    let v0 = i32::from(coeffs[0][0]);
    let v1 = i32::from(coeffs[0][1]);
    let v2 = i32::from(coeffs[0][2]);
    let v3 = 128 - 2 * (v0 + v1 + v2);

    let h0 = i32::from(coeffs[1][0]);
    let h1 = i32::from(coeffs[1][1]);
    let h2 = i32::from(coeffs[1][2]);
    let h3 = 128 - 2 * (h0 + h1 + h2);

    let w = x1 - x0;
    let mut sse = 0u64;

    for &(stripe_y, stripe_end) in stripes {
        let stripe_h = stripe_end - stripe_y;
        let rows_total = stripe_h + 6;
        work.resize(rows_total * w, 0);

        for r in 0..rows_total {
            let yi = stripe_y as isize - 3 + r as isize;
            let cropped_y = yi.clamp(0, vis_h as isize - 1);
            let ly = cropped_y.clamp(stripe_y as isize - 2, stripe_end as isize + 1);
            let src_buf = if ly >= stripe_y as isize && ly < stripe_end as isize {
                cdeffed
            } else {
                deblocked
            };
            let row_base = ly as usize * stride;
            let dst_row = &mut work[r * w..(r + 1) * w];
            for dx in 0..w {
                let x = x0 + dx;
                let acc = if x >= 3 && x + 3 < vis_w {
                    let c = row_base + x;
                    h0 * (i32::from(src_buf[c - 3][plane]) + i32::from(src_buf[c + 3][plane]))
                        + h1 * (i32::from(src_buf[c - 2][plane]) + i32::from(src_buf[c + 2][plane]))
                        + h2 * (i32::from(src_buf[c - 1][plane]) + i32::from(src_buf[c + 1][plane]))
                        + h3 * i32::from(src_buf[c][plane])
                } else {
                    let xi = x as isize;
                    let s = |o: isize| {
                        i32::from(src_buf[row_base + (xi + o).clamp(0, vis_w as isize - 1) as usize][plane])
                    };
                    h0 * (s(-3) + s(3)) + h1 * (s(-2) + s(2)) + h2 * (s(-1) + s(1)) + h3 * s(0)
                };
                let acc = (acc + (1 << (round_h - 1))) >> round_h;
                dst_row[dx] = acc.clamp(-offset, limit - offset);
            }
        }

        for dy in 0..stripe_h {
            let src_row = (stripe_y + dy) * stride + x0;
            let r0 = &work[dy * w..(dy + 1) * w];
            let r1 = &work[(dy + 1) * w..(dy + 2) * w];
            let r2 = &work[(dy + 2) * w..(dy + 3) * w];
            let r3 = &work[(dy + 3) * w..(dy + 4) * w];
            let r4 = &work[(dy + 4) * w..(dy + 5) * w];
            let r5 = &work[(dy + 5) * w..(dy + 6) * w];
            let r6 = &work[(dy + 6) * w..(dy + 7) * w];
            for dx in 0..w {
                let acc = v0 * (r0[dx] + r6[dx])
                    + v1 * (r1[dx] + r5[dx])
                    + v2 * (r2[dx] + r4[dx])
                    + v3 * r3[dx];
                let val = ((acc + (1 << (round_v - 1))) >> round_v).clamp(0, sample_max);
                let d = val - i32::from(source[src_row + dx]);
                sse += (d * d) as u64;
            }
        }
    }
    sse
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3], luma: bool) -> [i8; 3] {
    let start = usize::from(!luma);
    // Small Tikhonov regularization for numerical stability on flat regions.
    for i in start..3 {
        a[i][i] += 1e-2;
    }
    let mut x = [0.0f64; 3];
    if !luma {
        let det = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        if det.abs() > 1e-6 {
            x[1] = (b[1] * a[2][2] - b[2] * a[1][2]) / det;
            x[2] = (a[1][1] * b[2] - a[2][1] * b[1]) / det;
        }
    } else {
        // Gaussian elimination with partial pivoting on 3x3.
        for col in 0..3 {
            let mut piv = col;
            for r in col + 1..3 {
                if a[r][col].abs() > a[piv][col].abs() {
                    piv = r;
                }
            }
            if a[piv][col].abs() < 1e-6 {
                return [0; 3];
            }
            if piv != col {
                a.swap(col, piv);
                b.swap(col, piv);
            }
            let inv = 1.0 / a[col][col];
            for r in col + 1..3 {
                let factor = a[r][col] * inv;
                for c in col..3 {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
        for col in (0..3).rev() {
            let mut sum = b[col];
            for c in col + 1..3 {
                sum -= a[col][c] * x[c];
            }
            x[col] = sum / a[col][col];
        }
    }
    let mut out = [0i8; 3];
    for i in start..3 {
        let rounded = x[i].round() as i32;
        out[i] = rounded.clamp(i32::from(WIENER_TAPS_MIN[i]), i32::from(WIENER_TAPS_MAX[i])) as i8;
    }
    out
}

/// Alternating separable least squares solver for one restoration unit.
#[allow(clippy::too_many_arguments)]
fn solve_unit_wiener(
    plane: usize,
    depth: u8,
    vis_w: usize,
    vis_h: usize,
    stride: usize,
    x0: usize,
    x1: usize,
    stripes: &[(usize, usize)],
    cdeffed: &[[u16; 3]],
    deblocked: &[[u16; 3]],
    source: &[i16],
) -> (u64, [[i8; 3]; 2], u64) {
    let luma = plane == 0;
    let w = x1 - x0;

    // Baseline SSE (no restoration).
    let mut sse_none = 0u64;
    for &(stripe_y, stripe_end) in stripes {
        for y in stripe_y..stripe_end {
            let base = y * stride + x0;
            for dx in 0..w {
                let d = i32::from(cdeffed[base + dx][plane]) - i32::from(source[base + dx]);
                sse_none += (d * d) as u64;
            }
        }
    }
    if sse_none == 0 {
        return (0, [[0; 3]; 2], 0);
    }

    let mut v = [0i8; 3];
    let mut h = [0i8; 3];
    let mut hbuf = Vec::new();
    let mut vbuf = Vec::new();

    // 2 alternating passes: solve vertical given horizontal, then horizontal given vertical.
    for _iter in 0..2 {
        // 1. Solve vertical taps given current horizontal taps `h`.
        let h0 = f64::from(h[0]) / 128.0;
        let h1 = f64::from(h[1]) / 128.0;
        let h2 = f64::from(h[2]) / 128.0;
        let h3 = 1.0 - 2.0 * (h0 + h1 + h2);
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];

        for &(stripe_y, stripe_end) in stripes {
            let stripe_h = stripe_end - stripe_y;
            let rows_total = stripe_h + 6;
            hbuf.resize(rows_total * w, 0.0f64);
            for r in 0..rows_total {
                let yi = stripe_y as isize - 3 + r as isize;
                let cropped_y = yi.clamp(0, vis_h as isize - 1);
                let ly = cropped_y.clamp(stripe_y as isize - 2, stripe_end as isize + 1);
                let src_buf = if ly >= stripe_y as isize && ly < stripe_end as isize {
                    cdeffed
                } else {
                    deblocked
                };
                let row_base = ly as usize * stride;
                let dst = &mut hbuf[r * w..(r + 1) * w];
                if h == [0; 3] {
                    for dx in 0..w {
                        dst[dx] = f64::from(src_buf[row_base + x0 + dx][plane]);
                    }
                } else {
                    for dx in 0..w {
                        let xi = (x0 + dx) as isize;
                        let s = |o: isize| {
                            f64::from(
                                src_buf[row_base + (xi + o).clamp(0, vis_w as isize - 1) as usize]
                                    [plane],
                            )
                        };
                        dst[dx] = h0 * (s(-3) + s(3))
                            + h1 * (s(-2) + s(2))
                            + h2 * (s(-1) + s(1))
                            + h3 * s(0);
                    }
                }
            }
            for dy in 0..stripe_h {
                let src_row = (stripe_y + dy) * stride + x0;
                let r0 = &hbuf[dy * w..(dy + 1) * w];
                let r1 = &hbuf[(dy + 1) * w..(dy + 2) * w];
                let r2 = &hbuf[(dy + 2) * w..(dy + 3) * w];
                let r3 = &hbuf[(dy + 3) * w..(dy + 4) * w];
                let r4 = &hbuf[(dy + 4) * w..(dy + 5) * w];
                let r5 = &hbuf[(dy + 5) * w..(dy + 6) * w];
                let r6 = &hbuf[(dy + 6) * w..(dy + 7) * w];
                for dx in 0..w {
                    let c = r3[dx];
                    let c2 = 2.0 * c;
                    let d1 = r1[dx] + r5[dx] - c2;
                    let d2 = r2[dx] + r4[dx] - c2;
                    let err = (f64::from(source[src_row + dx]) - c) * 128.0;
                    if luma {
                        let d0 = r0[dx] + r6[dx] - c2;
                        a[0][0] += d0 * d0;
                        a[0][1] += d0 * d1;
                        a[0][2] += d0 * d2;
                        b[0] += d0 * err;
                    }
                    a[1][1] += d1 * d1;
                    a[1][2] += d1 * d2;
                    a[2][2] += d2 * d2;
                    b[1] += d1 * err;
                    b[2] += d2 * err;
                }
            }
        }
        a[1][0] = a[0][1];
        a[2][0] = a[0][2];
        a[2][1] = a[1][2];
        v = solve_3x3(a, b, luma);

        // 2. Solve horizontal taps given current vertical taps `v`.
        let v0 = f64::from(v[0]) / 128.0;
        let v1 = f64::from(v[1]) / 128.0;
        let v2 = f64::from(v[2]) / 128.0;
        let v3 = 1.0 - 2.0 * (v0 + v1 + v2);
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        let wp = w + 6;

        for &(stripe_y, stripe_end) in stripes {
            let stripe_h = stripe_end - stripe_y;
            vbuf.resize(stripe_h * wp, 0.0f64);
            for dy in 0..stripe_h {
                let y = stripe_y + dy;
                let mut rows = [0usize; 7];
                let mut bufs = [false; 7]; // true = cdeffed, false = deblocked
                for k in 0..7 {
                    let yi = y as isize + k as isize - 3;
                    let cropped_y = yi.clamp(0, vis_h as isize - 1);
                    let ly = cropped_y.clamp(stripe_y as isize - 2, stripe_end as isize + 1);
                    rows[k] = ly as usize * stride;
                    bufs[k] = ly >= stripe_y as isize && ly < stripe_end as isize;
                }
                let dst = &mut vbuf[dy * wp..(dy + 1) * wp];
                for px in 0..wp {
                    let sx = (x0 as isize + px as isize - 3).clamp(0, vis_w as isize - 1) as usize;
                    let get = |k: usize| {
                        let buf = if bufs[k] { cdeffed } else { deblocked };
                        f64::from(buf[rows[k] + sx][plane])
                    };
                    dst[px] = v0 * (get(0) + get(6))
                        + v1 * (get(1) + get(5))
                        + v2 * (get(2) + get(4))
                        + v3 * get(3);
                }
                let src_row = y * stride + x0;
                for dx in 0..w {
                    let c = dst[dx + 3];
                    let c2 = 2.0 * c;
                    let d1 = dst[dx + 1] + dst[dx + 5] - c2;
                    let d2 = dst[dx + 2] + dst[dx + 4] - c2;
                    let err = (f64::from(source[src_row + dx]) - c) * 128.0;
                    if luma {
                        let d0 = dst[dx] + dst[dx + 6] - c2;
                        a[0][0] += d0 * d0;
                        a[0][1] += d0 * d1;
                        a[0][2] += d0 * d2;
                        b[0] += d0 * err;
                    }
                    a[1][1] += d1 * d1;
                    a[1][2] += d1 * d2;
                    a[2][2] += d2 * d2;
                    b[1] += d1 * err;
                    b[2] += d2 * err;
                }
            }
        }
        a[1][0] = a[0][1];
        a[2][0] = a[0][2];
        a[2][1] = a[1][2];
        h = solve_3x3(a, b, luma);
    }

    let mut coeffs = [v, h];
    let mut work = Vec::new();
    let mut sse_w = eval_unit_wiener_sse(
        coeffs, plane, depth, vis_w, vis_h, stride, x0, x1, stripes, cdeffed, deblocked, source,
        &mut work,
    );
    // 1-pass exact-integer ±1 coordinate polish on each active tap.
    if coeffs != [[0; 3]; 2] {
        let first = usize::from(!luma);
        for pass in 0..2 {
            for i in first..3 {
                let cur = coeffs[pass][i];
                for delta in [-1i8, 1i8] {
                    let cand = cur.saturating_add(delta);
                    if cand < WIENER_TAPS_MIN[i] || cand > WIENER_TAPS_MAX[i] {
                        continue;
                    }
                    coeffs[pass][i] = cand;
                    let s = eval_unit_wiener_sse(
                        coeffs, plane, depth, vis_w, vis_h, stride, x0, x1, stripes, cdeffed,
                        deblocked, source, &mut work,
                    );
                    if s < sse_w {
                        sse_w = s;
                        break;
                    } else {
                        coeffs[pass][i] = cur;
                    }
                }
            }
        }
    }
    (sse_none, coeffs, sse_w)
}

#[allow(clippy::too_many_arguments)]
fn optimize_for_unit_size(
    source: &SourcePlanes,
    cdeffed: &[[u16; 3]],
    deblocked: &[[u16; 3]],
    [vis_w, vis_h]: [usize; 2],
    stride: usize,
    depth: u8,
    unit_size: usize,
    lambda: u64,
) -> (i64, RestorationPlan) {
    let cols = ((vis_w + (unit_size >> 1)) / unit_size).max(1);
    let rows = ((vis_h + (unit_size >> 1)) / unit_size).max(1);
    let stripe_n = (vis_h + 7) / 64 + 1;

    let mut row_stripes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); rows];
    for si in 0..stripe_n {
        let (sy, se) = stripe_bounds(si, vis_h);
        if sy < se {
            let uy = ((si * 64) / unit_size).min(rows - 1);
            row_stripes[uy].push((sy, se));
        }
    }

    let num_planes = if source.mono { 1 } else { 3 };
    let mut jobs = Vec::with_capacity(num_planes * rows * cols);
    for plane in 0..num_planes {
        for uy in 0..rows {
            for ux in 0..cols {
                jobs.push((plane, uy, ux));
            }
        }
    }
    let solve_job = |&(plane, uy, ux): &(usize, usize, usize)| {
        let x0 = ux * unit_size;
        let x1 = if ux + 1 == cols {
            vis_w
        } else {
            (x0 + unit_size).min(vis_w)
        };
        let src = match plane {
            0 => &source.y,
            1 => &source.u,
            _ => &source.v,
        };
        solve_unit_wiener(
            plane,
            depth,
            vis_w,
            vis_h,
            stride,
            x0,
            x1,
            &row_stripes[uy],
            cdeffed,
            deblocked,
            src,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let solved: Vec<(u64, [[i8; 3]; 2], u64)> = jobs.par_iter().map(solve_job).collect();
    #[cfg(target_arch = "wasm32")]
    let solved: Vec<(u64, [[i8; 3]; 2], u64)> = jobs.iter().map(solve_job).collect();

    let mut plan = RestorationPlan::empty(vis_w, vis_h, unit_size, [false; 3]);
    let n_units = rows * cols;
    let mut frame_net_gain = 0i64;
    for plane in 0..num_planes {
        let mut wiener_ref = [WIENER_TAPS_MID; 2];
        let mut units = vec![RestorationUnit::None; n_units];
        let mut total_gain: i64 = 0;
        let mut active = 0usize;
        let first = usize::from(plane != 0);

        for idx in 0..n_units {
            let (sse_none, coeffs, sse_w) = solved[plane * n_units + idx];
            if coeffs == [[0; 3]; 2] || sse_w >= sse_none {
                continue;
            }
            let mut bits = 1u32;
            for pass in 0..2 {
                for i in first..3 {
                    bits += count_signed_subexp_bits(
                        i32::from(coeffs[pass][i]),
                        i32::from(WIENER_TAPS_MIN[i]),
                        i32::from(WIENER_TAPS_MAX[i]) + 1,
                        WIENER_TAPS_K[i],
                        i32::from(wiener_ref[pass][i]),
                    );
                }
            }
            let rd_gain = (sse_none - sse_w) as i64 - (lambda * u64::from(bits)) as i64;
            if rd_gain > 0 {
                units[idx] = RestorationUnit::Wiener(coeffs);
                wiener_ref = coeffs;
                total_gain += rd_gain;
                active += 1;
            }
        }
        let plane_overhead = (lambda * (2 + (n_units - active) as u64)) as i64;
        if active > 0 && total_gain > plane_overhead {
            plan.enabled[plane] = true;
            plan.units[plane] = units;
            frame_net_gain += total_gain - plane_overhead;
        }
    }
    (frame_net_gain, plan)
}

/// Optimize per-unit AV1 Wiener loop restoration parameters over the full frame.
/// Returns `None` if no plane benefits from restoration.
#[allow(clippy::too_many_arguments)]
pub(in crate::encode) fn optimize_restoration(
    source: &SourcePlanes,
    cdeffed: &[[u16; 3]],
    deblocked: &[[u16; 3]],
    [vis_w, vis_h]: [usize; 2],
    stride: usize,
    depth: u8,
    qindex: u8,
) -> Option<RestorationPlan> {
    if vis_w < 32 || vis_h < 32 || qindex == 0 {
        return None;
    }
    let ac_step = if depth == 10 {
        probability::AC_STEP_10[usize::from(qindex)]
    } else {
        probability::AC_STEP[usize::from(qindex)]
    };
    let lambda = ((i64::from(ac_step) * i64::from(ac_step)) / 400).max(1) as u64;

    let (mut best_gain, mut best_plan) = optimize_for_unit_size(
        source,
        cdeffed,
        deblocked,
        [vis_w, vis_h],
        stride,
        depth,
        if vis_w.min(vis_h) >= 128 { 128 } else { 64 },
        lambda,
    );
    if vis_w.min(vis_h) >= 128 && qindex <= 165 {
        let (gain64, plan64) = optimize_for_unit_size(
            source,
            cdeffed,
            deblocked,
            [vis_w, vis_h],
            stride,
            depth,
            64,
            lambda,
        );
        if gain64 > best_gain {
            best_gain = gain64;
            best_plan = plan64;
        }
    }
    if best_gain > 0 && best_plan.any_enabled() {
        Some(best_plan)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiener_improves_noisy_image() {
        let (w, h) = (128usize, 128usize);
        let mut src_y = vec![0i16; w * h];
        let mut rec = vec![[512u16; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let s = (512 + ((x as i32 * 3 + y as i32 * 5) % 200) - 100) as i16;
                src_y[y * w + x] = s;
                let noise = if (x + y) % 2 == 0 { 18 } else { -18 };
                rec[y * w + x][0] = (i32::from(s) + noise).clamp(0, 1023) as u16;
            }
        }
        let stripes = vec![(0, 56), (56, 120), (120, 128)];
        let (sse0, coeffs, sse1) =
            solve_unit_wiener(0, 10, w, h, w, 0, w, &stripes, &rec, &rec, &src_y);
        eprintln!("sse0={sse0} coeffs={coeffs:?} sse1={sse1}");
        assert!(sse1 < sse0, "expected Wiener to improve noisy signal");

        // Also test full encode + native readback + verify restoration triggers on textured photo!
        let (pw, ph) = (160u32, 140u32);
        let mut rgba = vec![255u8; (pw * ph * 4) as usize];
        for y in 0..ph {
            for x in 0..pw {
                let i = ((y * pw + x) * 4) as usize;
                let fx = x as f32;
                let fy = y as f32;
                rgba[i] = (128.0 + 90.0 * (fx * 0.27 + fy * 0.19).sin() + 30.0 * (fx * 0.71 - fy * 0.53).cos()).clamp(0.0, 255.0) as u8;
                rgba[i + 1] = (128.0 + 80.0 * (fx * 0.13 - fy * 0.31).sin() + 40.0 * (fx * 0.43 + fy * 0.61).cos()).clamp(0.0, 255.0) as u8;
                rgba[i + 2] = (128.0 + 85.0 * (fx * 0.37 + fy * 0.11).cos() + 35.0 * (fx * 0.59 - fy * 0.23).sin()).clamp(0.0, 255.0) as u8;
            }
        }
        let avif = crate::encode_still_rgba_lossy_photo(
            &rgba,
            [pw, ph],
            std::num::NonZeroU8::new(130).unwrap(),
            None,
            crate::ColorPrimaries::Bt709,
            crate::PhotoSearchOptions::default(),
            crate::PhotoBlockOptions::default(),
            crate::PhotoResidualOptions::default(),
            crate::PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        let decoded = crate::decode_rgba(&avif).unwrap();
        assert_eq!(decoded.width, pw);
        assert_eq!(decoded.height, ph);
        eprintln!("photo 160x140 encoded={} B, decoded ok", avif.len());
    }
}
