//! Exact-CDF AV1 backward-pass Trellis / RDOQ coefficient quantizer.
//!
//! Uses the normative AV1 q-context CDF tables (`TX8`, `TX16`, `TX32`) to compute
//! Q8 (1/256-bit) symbol bit costs for `txb_skip`, `eob_point`, `eob_extra`,
//! `base_eob`, `base_level`, `base_range`, sign, and Exp-Golomb tails, then
//! minimizes `D + lambda * R` over both coefficient levels and EOB placement.

use std::sync::OnceLock;

use super::probability as eprob;
use super::quant::probability as qprob;
use super::residual::CoefficientCdfs;

pub(super) struct TxCostTable<const COUNT: usize> {
    /// Q8 bits for [ptype][is_skip] (0 = coded, 1 = skip).
    pub(super) skip: [[u16; 2]; 2],
    /// Q8 bits for EOB position `last` (`eob_point + eob_extra + extra literals`).
    pub(super) eob: [[u16; COUNT]; 2],
    /// Q8 bits for `base_eob[ptype][eob_ctx][min(level, 3) - 1]`.
    pub(super) base_eob: [[[u16; 3]; 4]; 2],
    /// Q8 bits for `base_level[ptype][ctx][min(level, 3)]`.
    pub(super) base_level: [[[u16; 4]; 26]; 2],
    /// Q8 bits for `base_range[ptype][ctx][min(excess, 3)]`.
    pub(super) base_range: [[[u16; 4]; 21]; 2],
}

pub(super) struct CostTables {
    pub(super) tx8: [TxCostTable<64>; 4],
    pub(super) tx16: [TxCostTable<256>; 4],
    pub(super) tx32: [TxCostTable<1024>; 4],
    pub(super) tx_type8: [[u16; 5]; 13],
    pub(super) tx_type16: [[u16; 5]; 13],
    pub(super) luma_mode: [[[u16; 13]; 5]; 5],
    pub(super) chroma_mode: [[u16; 14]; 13],
    pub(super) angle: [[u16; 7]; 8],
    pub(super) cfl_sign: [u16; 8],
    pub(super) cfl_alpha: [[u16; 16]; 6],
}

static TABLES: OnceLock<CostTables> = OnceLock::new();

pub(super) fn tables() -> &'static CostTables {
    TABLES.get_or_init(|| {
        CostTables {
            tx8: std::array::from_fn(|ctx| {
                build_tx_table::<64, 8, 5>(&qprob::TX8[ctx].skip, &qprob::TX8[ctx].coefficients)
            }),
            tx16: std::array::from_fn(|ctx| {
                build_tx_table::<256, 10, 7>(&qprob::TX16[ctx].skip, &qprob::TX16[ctx].coefficients)
            }),
            tx32: std::array::from_fn(|ctx| {
                build_tx_table::<1024, 12, 9>(&qprob::TX32[ctx].skip, &qprob::TX32[ctx].coefficients)
            }),
            tx_type8: std::array::from_fn(|m| {
                std::array::from_fn(|s| sym_cost_q8(&eprob::INTRA_TX_8[m], s))
            }),
            tx_type16: std::array::from_fn(|m| {
                std::array::from_fn(|s| sym_cost_q8(&eprob::INTRA_TX_16[m], s))
            }),
            luma_mode: std::array::from_fn(|a| {
                std::array::from_fn(|l| {
                    std::array::from_fn(|s| sym_cost_q8(&eprob::LUMA[a][l], s))
                })
            }),
            chroma_mode: std::array::from_fn(|y| {
                std::array::from_fn(|s| sym_cost_q8(&eprob::CHROMA_WITH_CFL[y], s))
            }),
            angle: std::array::from_fn(|c| {
                std::array::from_fn(|s| sym_cost_q8(&eprob::ANGLE[c], s))
            }),
            cfl_sign: std::array::from_fn(|s| sym_cost_q8(&super::cfl::SIGNS, s)),
            cfl_alpha: std::array::from_fn(|c| {
                std::array::from_fn(|s| sym_cost_q8(&super::cfl::ALPHAS[c], s))
            }),
        }
    })
}

impl CostTables {
    #[inline]
    pub(super) fn cfl_alphas_cost_q8(&self, alphas: [i8; 2]) -> i64 {
        let signs = alphas.map(|alpha| match alpha {
            0 => 0usize,
            ..=-1 => 1,
            _ => 2,
        });
        let mut cost = i64::from(self.cfl_sign[3 * signs[0] + signs[1] - 1]);
        for plane in 0..2 {
            if signs[plane] != 0 {
                let ctx = 3 * (signs[plane] - 1) + signs[1 - plane];
                cost += i64::from(self.cfl_alpha[ctx][usize::from(alphas[plane].unsigned_abs()) - 1]);
            }
        }
        cost
    }
}

#[inline]
fn prob_cost_q8(prob: u16) -> u16 {
    let p = prob.max(1) as f64 / 32768.0;
    (-256.0 * p.log2()).round().clamp(0.0, 4096.0) as u16
}

#[inline]
fn sym_cost_q8(cdf: &[u16], sym: usize) -> u16 {
    let prev = if sym == 0 { 0 } else { cdf[sym - 1] };
    prob_cost_q8(cdf[sym].saturating_sub(prev))
}

fn build_tx_table<const COUNT: usize, const EOB: usize, const EXTRA: usize>(
    skip_cdf: &[[u16; 3]; 4],
    cdfs: &CoefficientCdfs<EOB, EXTRA>,
) -> TxCostTable<COUNT> {
    let skip = [
        [sym_cost_q8(&skip_cdf[0], 0), sym_cost_q8(&skip_cdf[0], 1)],
        // Average of chroma skip contexts 1 and 2 (mid-context estimate).
        [sym_cost_q8(&skip_cdf[2], 0), sym_cost_q8(&skip_cdf[2], 1)],
    ];

    let mut eob = [[0u16; COUNT]; 2];
    for ptype in 0..2 {
        for last in 0..COUNT {
            let point = if last < 2 {
                last
            } else {
                last.ilog2() as usize + 1
            };
            let mut cost = sym_cost_q8(&cdfs.eob_point[ptype], point);
            if point >= 2 {
                let bits = point - 2;
                let extra = last - (2 << bits);
                cost = cost.saturating_add(sym_cost_q8(&cdfs.eob_extra[ptype][bits], extra >> bits));
                cost = cost.saturating_add((bits as u16) * 256);
            }
            eob[ptype][last] = cost;
        }
    }

    let mut base_eob = [[[0u16; 3]; 4]; 2];
    for ptype in 0..2 {
        for ctx in 0..4 {
            for s in 0..3 {
                base_eob[ptype][ctx][s] = sym_cost_q8(&cdfs.base_eob[ptype][ctx], s);
            }
        }
    }

    let mut base_level = [[[0u16; 4]; 26]; 2];
    for ptype in 0..2 {
        for ctx in 0..26 {
            for s in 0..4 {
                base_level[ptype][ctx][s] = sym_cost_q8(&cdfs.base_level[ptype][ctx], s);
            }
        }
    }

    let mut base_range = [[[0u16; 4]; 21]; 2];
    for ptype in 0..2 {
        for ctx in 0..21 {
            for s in 0..4 {
                base_range[ptype][ctx][s] = sym_cost_q8(&cdfs.base_range[ptype][ctx], s);
            }
        }
    }

    TxCostTable {
        skip,
        eob,
        base_eob,
        base_level,
        base_range,
    }
}

impl<const COUNT: usize> TxCostTable<COUNT> {
    #[inline(always)]
    fn excess_cost(&self, ptype: usize, br_ctx: usize, level: u32) -> u32 {
        debug_assert!(level >= 3);
        let br = &self.base_range[ptype][br_ctx];
        let mut excess = level - 3;
        let mut cost = 0u32;
        for _ in 0..4 {
            let s = excess.min(3) as usize;
            cost += u32::from(br[s]);
            if excess < 3 {
                return cost;
            }
            excess -= 3;
        }
        // Exp-Golomb remainder for level >= 15.
        let code = level - 14;
        let prefix = code.ilog2();
        cost + (2 * prefix + 1) * 256
    }

    #[inline(always)]
    pub(super) fn level_cost(
        &self,
        ptype: usize,
        base_ctx: usize,
        br_ctx: usize,
        level: u32,
    ) -> u32 {
        if level == 0 {
            u32::from(self.base_level[ptype][base_ctx][0])
        } else if level < 3 {
            u32::from(self.base_level[ptype][base_ctx][level as usize]) + 256
        } else {
            u32::from(self.base_level[ptype][base_ctx][3])
                + 256
                + self.excess_cost(ptype, br_ctx, level)
        }
    }

    #[inline(always)]
    pub(super) fn eob_level_cost(&self, ptype: usize, last: usize, index: usize, row: usize, col: usize, level: u32) -> u32 {
        debug_assert!(level >= 1);
        let eob_ctx = if last == 0 {
            0
        } else if last <= COUNT / 8 {
            1
        } else if last <= COUNT / 4 {
            2
        } else {
            3
        };
        let base = u32::from(self.eob[ptype][last])
            + u32::from(self.base_eob[ptype][eob_ctx][level.min(3) as usize - 1])
            + 256;
        if level < 3 {
            base
        } else {
            // At EOB, all higher-diagonal neighbors are zero, so br_ctx is purely positional.
            let br_ctx = if index == 0 {
                0
            } else if row < 2 && col < 2 {
                7
            } else {
                14
            };
            base + self.excess_cost(ptype, br_ctx, level)
        }
    }
}

#[inline(always)]
fn base_ctx_padded<const SIDE: usize>(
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
    let mag = padded[p + 1].min(3)
        + padded[p + s].min(3)
        + padded[p + s + 1].min(3)
        + padded[p + 2].min(3)
        + padded[p + 2 * s].min(3);
    let offset = match row + col {
        0..=1 => 1,
        2..=3 => 6,
        _ => 21,
    };
    offset + mag.div_ceil(2).min(4) as usize
}

#[inline(always)]
fn br_ctx_padded<const SIDE: usize>(
    padded: &[u32],
    p: usize,
    index: usize,
    row: usize,
    col: usize,
) -> usize {
    let s = SIDE + 2;
    let mag = padded[p + 1] + padded[p + s] + padded[p + s + 1];
    let offset = if index == 0 {
        0
    } else if row < 2 && col < 2 {
        7
    } else {
        14
    };
    offset + mag.div_ceil(2).min(6) as usize
}

/// Exact-CDF AV1 backward-pass RDOQ for a single square transform block.
///
/// Returns `(coefficients, end, rd_cost)` where `rd_cost` is in transform-domain
/// distortion units (`64 * pixel_SSE + lambda * bits`).
/// `extra_rate_q8` is the signaling rate (e.g. mode + angle bits) in Q8 bits,
/// and `tx_type_rate_q8` is the transform-type rate charged only when `end > 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_rdoq<const SIDE: usize, const COUNT: usize, const PADDED: usize>(
    raw: &[i32; COUNT],
    scan: &[usize; COUNT],
    steps: &[i32; COUNT],
    table: &TxCostTable<COUNT>,
    ptype: usize,
    lambda_tx: i64,
    extra_rate_q8: i64,
    tx_type_rate_q8: i64,
) -> ([i32; COUNT], usize, i64) {
    let scale = if SIDE == 32 { 2i64 } else { 1i64 };
    let scale_sq = scale * scale;
    let log2_side = SIDE.ilog2();
    let mask = SIDE - 1;
    let stride = SIDE + 2;

    // 1. Find maximum plausible nonzero scan position and total all-zero distortion.
    let mut all_zero_dist = 0i64;
    let mut max_nz: isize = -1;
    let mut hi_levels = [0i32; COUNT];
    for pos in 0..COUNT {
        let idx = scan[pos];
        let v = i64::from(raw[idx]);
        all_zero_dist += v * v;
        let abs_v = v.abs() * scale;
        let step = i64::from(steps[idx]);
        // Only nonzero if rounding up could possibly beat 0 (abs_v > step / 3).
        if abs_v * 3 > step {
            let mag = ((abs_v + (step >> 1)) / step).max(1) as i32;
            hi_levels[pos] = if v < 0 { -mag } else { mag };
            max_nz = pos as isize;
        }
    }
    let all_zero_dist_scaled = all_zero_dist * scale_sq;
    let skip_yes_q8 = i64::from(table.skip[ptype][1]);
    let skip_rd = all_zero_dist_scaled + ((lambda_tx * (extra_rate_q8 + skip_yes_q8)) >> 8);
    if max_nz < 0 {
        return ([0; COUNT], 0, skip_rd);
    }
    let max_nz = max_nz as usize;

    // 2. Single backward pass from max_nz down to 0 to pick optimal interior levels
    //    and record per-position EOB candidates.
    let mut padded = [0u32; PADDED];
    let mut opt_level = [0i32; COUNT];
    let mut opt_rd_delta = [0i64; COUNT]; // (d_opt - d_zero) + lambda * r_opt / 256
    let mut eob_level = [0i32; COUNT];
    let mut eob_rd_delta = [i64::MAX / 4; COUNT]; // (d_eob - d_zero) + lambda * r_eob / 256

    for pos in (0..=max_nz).rev() {
        let idx = scan[pos];
        let row = idx >> log2_side;
        let col = idx & mask;
        let p = row * stride + col;
        let v = i64::from(raw[idx]);
        let d_zero = v * v * scale_sq;
        let step = i64::from(steps[idx]);
        let base_ctx = base_ctx_padded::<SIDE>(&padded, p, idx, row, col);
        let br_ctx = br_ctx_padded::<SIDE>(&padded, p, idx, row, col);

        let hi = hi_levels[pos];
        if hi == 0 {
            let r0 = i64::from(table.base_level[ptype][base_ctx][0]);
            opt_rd_delta[pos] = (lambda_tx * r0) >> 8;
            continue;
        }
        let sign = if hi < 0 { -1i64 } else { 1i64 };
        let hi_mag = hi.unsigned_abs();
        let lo_mag = hi_mag - 1;

        // Evaluate candidate magnitudes for interior coding: hi_mag, lo_mag, and 0 (if lo_mag > 0).
        let eval_interior = |mag: u32| -> i64 {
            let recon = (sign * i64::from(mag) * step) / scale;
            let err = v - recon;
            let d = err * err * scale_sq;
            let r = i64::from(table.level_cost(ptype, base_ctx, br_ctx, mag));
            (d - d_zero) + ((lambda_tx * r) >> 8)
        };

        let mut best_mag = hi_mag;
        let mut best_delta = eval_interior(hi_mag);
        let lo_delta = eval_interior(lo_mag);
        if lo_delta < best_delta {
            best_mag = lo_mag;
            best_delta = lo_delta;
        }
        if lo_mag == 1 {
            let z_delta = eval_interior(0);
            if z_delta < best_delta {
                best_mag = 0;
                best_delta = z_delta;
            }
        }
        // Also check hi_mag + 1 only if floor was rounded down (not needed when hi_mag = round(|v|/step)).
        opt_level[pos] = (sign * i64::from(best_mag)) as i32;
        opt_rd_delta[pos] = best_delta;
        padded[p] = best_mag;

        // Evaluate candidate magnitudes if `pos` is chosen as the EOB (must be >= 1).
        let eval_eob = |mag: u32| -> i64 {
            let recon = (sign * i64::from(mag) * step) / scale;
            let err = v - recon;
            let d = err * err * scale_sq;
            let r = i64::from(table.eob_level_cost(ptype, pos, idx, row, col, mag));
            (d - d_zero) + ((lambda_tx * r) >> 8)
        };
        let mut best_eob_mag = hi_mag;
        let mut best_eob = eval_eob(hi_mag);
        if lo_mag >= 1 {
            let lo_eob = eval_eob(lo_mag);
            if lo_eob < best_eob {
                best_eob_mag = lo_mag;
                best_eob = lo_eob;
            }
        }
        eob_level[pos] = (sign * i64::from(best_eob_mag)) as i32;
        eob_rd_delta[pos] = best_eob;
    }

    // 3. Forward sweep over all candidate EOB positions to minimize total RD cost.
    let skip_no_overhead =
        (lambda_tx * (extra_rate_q8 + i64::from(table.skip[ptype][0]) + tx_type_rate_q8)) >> 8;
    let mut best_rd = skip_rd;
    let mut best_eob_pos: Option<usize> = None;
    let mut prefix_delta = 0i64;

    for pos in 0..=max_nz {
        if hi_levels[pos] != 0 {
            let cand_rd =
                all_zero_dist_scaled + skip_no_overhead + prefix_delta + eob_rd_delta[pos];
            if cand_rd < best_rd {
                best_rd = cand_rd;
                best_eob_pos = Some(pos);
            }
        }
        prefix_delta += opt_rd_delta[pos];
    }

    let Some(last) = best_eob_pos else {
        return ([0; COUNT], 0, skip_rd);
    };

    // 4. Assemble final coefficients. If EOB was pulled inward from max_nz, do a quick
    //    exact context refresh on the positions just before `last` whose neighbors changed.
    let mut coefficients = [0i32; COUNT];
    if last < max_nz {
        padded.fill(0);
        let last_idx = scan[last];
        let last_lvl = eob_level[last];
        coefficients[last_idx] = last_lvl;
        padded[(last_idx >> log2_side) * stride + (last_idx & mask)] = last_lvl.unsigned_abs();
        let mut total_delta = eob_rd_delta[last];
        for pos in (0..last).rev() {
            let idx = scan[pos];
            let row = idx >> log2_side;
            let col = idx & mask;
            let p = row * stride + col;
            let v = i64::from(raw[idx]);
            let d_zero = v * v * scale_sq;
            let step = i64::from(steps[idx]);
            let base_ctx = base_ctx_padded::<SIDE>(&padded, p, idx, row, col);
            let br_ctx = br_ctx_padded::<SIDE>(&padded, p, idx, row, col);
            let hi = hi_levels[pos];
            if hi == 0 {
                total_delta += (lambda_tx * i64::from(table.base_level[ptype][base_ctx][0])) >> 8;
                continue;
            }
            let sign = if hi < 0 { -1i64 } else { 1i64 };
            let hi_mag = hi.unsigned_abs();
            let lo_mag = hi_mag - 1;
            let eval_interior = |mag: u32| -> i64 {
                let recon = (sign * i64::from(mag) * step) / scale;
                let err = v - recon;
                let d = err * err * scale_sq;
                let r = i64::from(table.level_cost(ptype, base_ctx, br_ctx, mag));
                (d - d_zero) + ((lambda_tx * r) >> 8)
            };
            let mut best_mag = hi_mag;
            let mut best_delta = eval_interior(hi_mag);
            let lo_delta = eval_interior(lo_mag);
            if lo_delta < best_delta {
                best_mag = lo_mag;
                best_delta = lo_delta;
            }
            if lo_mag == 1 {
                let z_delta = eval_interior(0);
                if z_delta < best_delta {
                    best_mag = 0;
                    best_delta = z_delta;
                }
            }
            coefficients[idx] = (sign * i64::from(best_mag)) as i32;
            padded[p] = best_mag;
            total_delta += best_delta;
        }
        let refined_rd = all_zero_dist_scaled + skip_no_overhead + total_delta;
        if refined_rd >= skip_rd {
            return ([0; COUNT], 0, skip_rd);
        }
        best_rd = refined_rd;
    } else {
        for pos in 0..last {
            coefficients[scan[pos]] = opt_level[pos];
        }
        coefficients[scan[last]] = eob_level[last];
    }

    (coefficients, last + 1, best_rd)
}
