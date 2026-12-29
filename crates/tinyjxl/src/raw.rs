//! Pure-Rust 8..=16-bit lossless JPEG XL Modular encoder and decoder for DNG 1.7
//! (`Compression = 52546`) tiles (1-channel Gray/CFA and 3-channel RGB/LinearRaw).
//!
//! Uses 32-bit Modular intermediates (`modular_16bit_sufficient = false`) so 10/12/14/16-bit
//! samples with Reversible Color Transforms (YCoCg / SubtractGreen), multi-context MA decision
//! trees (trained with data-driven quantile thresholds), and Weighted/Gradient/Bayer predictors
//! round-trip bit-identically with zero overflow, encoded via JPEG XL's 12-bit rANS entropy coder.

use std::collections::VecDeque;

use tinyimg_entropy::BitWriter;

use crate::{
    ans::{
        self, Encoder as AnsEncoder, Model as AnsModel, PRECISION as ANS_PRECISION,
        SIGNATURE as ANS_SIGNATURE, TOTAL as ANS_TOTAL,
    },
    dimension,
    photo::{write_tree, Uint},
    toc_entry, write_still_frame_tail, DecodeError, EncodeError, MAX_PIXELS, MAX_SIDE,
};

const UINT_RAW: Uint = Uint(4, 2, 0);
const CANDIDATE_UINTS: [Uint; 5] = [
    Uint(4, 1, 0),
    Uint(4, 2, 0),
    Uint(5, 2, 0),
    Uint(6, 2, 0),
    Uint(4, 2, 1),
];
const ALPHABET: usize = 160;
const TRAIN_ALPHA: usize = 76;
const MAX_LEAVES: usize = 24;
const MAX_CLUSTERS: usize = 8;
const MAX_TRAIN_SAMPLES_PER_CH: usize = 6_000;
const MIN_SPLIT_SAMPLES: usize = 160;
const MIN_CHILD_SAMPLES: usize = 48;
const SPLIT_OVERHEAD_BITS: f64 = 220.0;
const CLUSTER_MERGE_PENALTY_BITS: f64 = 220.0;

const SPLIT_PROPS_BAYER: [u8; 8] = [14, 13, 15, 4, 5, 10, 11, 12];
const SPLIT_PROPS_SMOOTH: [u8; 8] = [15, 4, 5, 10, 11, 12, 13, 14];
const PREDS_BAYER: [RawPredictor; 5] = [
    RawPredictor::LeftLeft,
    RawPredictor::Weighted,
    RawPredictor::TopLeft,
    RawPredictor::TopRight,
    RawPredictor::Gradient,
];
const PREDS_SMOOTH: [RawPredictor; 5] = [
    RawPredictor::Weighted,
    RawPredictor::Gradient,
    RawPredictor::AvgWN,
    RawPredictor::Average4,
    RawPredictor::Zero,
];

/// Decoded 8..=16-bit lossless JXL raster (1-channel Gray/CFA or 3-channel RGB/LinearRaw).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawRaster {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub bits_per_sample: u8,
    pub samples: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RctMode {
    Identity,
    YCoCg,         // rct_type = 6
    SubtractGreen, // rct_type = 10
    BayerSqueeze,  // 1-level H + 1-level V Squeeze on 1ch Bayer CFA -> 4 phase-aligned bands
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RawPredictor {
    Zero = 0,
    Left = 1,     // W
    Top = 2,      // N
    AvgWN = 3,    // (W + N) / 2
    Gradient = 5, // MED: clamp(W + N - NW, min(W, N), max(W, N))
    Weighted = 6, // Stateful 4-predictor weighted (WP)
    TopRight = 7, // NE
    TopLeft = 8,  // NW
    LeftLeft = 9, // WW (2 pixels left = exact same Bayer CFA color)
    AvgTopNW = 11,
    AvgTopNE = 12,
    Average4 = 13,
}

impl RawPredictor {
    fn from_id(id: u32) -> Result<Self, DecodeError> {
        match id {
            0 => Ok(Self::Zero),
            1 => Ok(Self::Left),
            2 => Ok(Self::Top),
            3 => Ok(Self::AvgWN),
            5 => Ok(Self::Gradient),
            6 => Ok(Self::Weighted),
            7 => Ok(Self::TopRight),
            8 => Ok(Self::TopLeft),
            9 => Ok(Self::LeftLeft),
            11 => Ok(Self::AvgTopNW),
            12 => Ok(Self::AvgTopNE),
            13 => Ok(Self::Average4),
            _ => Err(DecodeError::Unsupported),
        }
    }
}

#[inline(always)]
fn zigzag_encode(delta: i32) -> usize {
    if delta >= 0 {
        (delta as usize) << 1
    } else {
        ((-delta) as usize * 2) - 1
    }
}

#[inline(always)]
fn zigzag_decode(u: u32) -> i32 {
    let half = (u >> 1) as i32;
    if u & 1 == 0 {
        half
    } else {
        -half - 1
    }
}

// ============================================================================
// 32-bit Modular Weighted Predictor (ISO/IEC 18181-1 default parameters)
// ============================================================================

const fn wp_reciprocals() -> [i64; 64] {
    let mut values = [0i64; 64];
    let mut i = 0;
    while i < values.len() {
        values[i] = (1 << 24) / (i as i64 + 1);
        i += 1;
    }
    values
}

const WP_RECIPROCAL: [i64; 64] = wp_reciprocals();

#[derive(Clone, Copy, Default)]
struct WpError {
    signed: i64,
    magnitude: [u64; 4],
}

#[derive(Clone, Copy)]
struct WpEstimate {
    candidates: [i64; 4],
    raw: i64,
    context: i32,
}

impl WpEstimate {
    #[inline(always)]
    fn sample(self) -> i32 {
        ((self.raw + 3) >> 3) as i32
    }
}

struct Weighted32 {
    prev: Vec<WpError>,
    row: Vec<WpError>,
}

impl Weighted32 {
    fn new(width: usize) -> Self {
        Self {
            prev: vec![WpError::default(); width + 1],
            row: vec![WpError::default(); width + 1],
        }
    }

    #[inline(always)]
    fn estimate(&self, x: usize, west: i32, north: i32, north_right: i32) -> WpEstimate {
        let width = self.row.len() - 1;
        let left = if x != 0 { self.row[x - 1].signed } else { 0 };
        let above = self.prev[x];
        let northwest = self.prev[x.saturating_sub(1)];
        let northeast = self.prev[(x + 1).min(width - 1)];
        let [n, w, ne] = [north, west, north_right].map(|v| i64::from(v) * 8);

        let sum = left + above.signed;
        let candidates = [
            w + ne - n,
            n - ((sum + northeast.signed) >> 1),
            w - (((sum + northwest.signed) * 10) >> 5),
            n - (((northwest.signed + above.signed + northeast.signed) * 7) >> 5),
        ];
        let mut weights = [0u64; 4];
        for i in 0..4 {
            let error = above.magnitude[i] + northwest.magnitude[i] + northeast.magnitude[i];
            let shift = (error + 1).ilog2().saturating_sub(5);
            let nominal: u64 = if i == 0 { 13 } else { 12 };
            weights[i] = 4 + ((nominal * WP_RECIPROCAL[(error >> shift) as usize] as u64) >> shift);
        }
        let sum_w: u64 = weights.iter().sum();
        let shift = sum_w.ilog2() - 4;
        for wt in &mut weights {
            *wt >>= shift;
        }
        let weight_sum = weights.iter().sum::<u64>() as usize;
        let weighted: i64 = candidates
            .into_iter()
            .zip(weights)
            .map(|(p, wt)| p * wt as i64)
            .sum();
        let weighted = (weighted + (weight_sum as i64 >> 1) - 1) * WP_RECIPROCAL[weight_sum - 1];
        let mut prediction = weighted >> 24;
        if ((above.signed ^ left) | (above.signed ^ northwest.signed)) <= 0 {
            prediction = prediction.clamp(w.min(ne).min(n), w.max(ne).max(n));
        }

        let context = [left, above.signed, northwest.signed, northeast.signed]
            .into_iter()
            .reduce(|a, b| if a.abs() >= b.abs() { a } else { b })
            .unwrap();
        WpEstimate {
            candidates,
            raw: prediction,
            context: context.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        }
    }

    #[inline(always)]
    fn update(&mut self, x: usize, sample: i32, estimate: &WpEstimate) {
        let actual = i64::from(sample) * 8;
        self.row[x].signed = estimate.raw - actual;
        for (i, candidate) in estimate.candidates.into_iter().enumerate() {
            let error = (candidate.abs_diff(actual) + 3) >> 3;
            self.row[x].magnitude[i] = error;
            self.prev[x + 1].magnitude[i] += error;
        }
    }

    #[inline(always)]
    fn end_row(&mut self) {
        std::mem::swap(&mut self.row, &mut self.prev);
    }
}

#[derive(Clone, Copy)]
struct PixelCtx {
    channel: i32,
    w: i32,
    n: i32,
    nw: i32,
    ne: i32,
    nee: i32,
    ww: i32,
    nn: i32,
    wp_sample: i32,
    wp_err: i32,
    ch0_val: i32,
    ch0_err: i32,
}

impl PixelCtx {
    #[inline(always)]
    fn property(self, prop: u8) -> i32 {
        match prop {
            0 => self.channel,
            4 => self.n.abs(),
            5 => self.w.abs(),
            6 => self.n,
            7 => self.w,
            10 => self.w - self.nw,
            11 => self.nw - self.n,
            12 => self.n - self.ne,
            13 => self.n - self.nn,
            14 => self.w - self.ww,
            15 => self.wp_err,
            p if p >= 16 => {
                let k = usize::from((p - 16) / 4);
                if self.channel > 0 && k == (self.channel as usize - 1) {
                    match (p - 16) % 4 {
                        0 => self.ch0_val.abs(),
                        1 => self.ch0_val,
                        2 => self.ch0_err.abs(),
                        _ => self.ch0_err,
                    }
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    #[inline(always)]
    fn predict(self, pred: RawPredictor) -> i32 {
        match pred {
            RawPredictor::Zero => 0,
            RawPredictor::Left => self.w,
            RawPredictor::Top => self.n,
            RawPredictor::AvgWN => (self.w + self.n) / 2,
            RawPredictor::Gradient => (self.w + self.n - self.nw).clamp(self.w.min(self.n), self.w.max(self.n)),
            RawPredictor::Weighted => self.wp_sample,
            RawPredictor::TopRight => self.ne,
            RawPredictor::TopLeft => self.nw,
            RawPredictor::LeftLeft => self.ww,
            RawPredictor::AvgTopNW => (self.n + self.nw) / 2,
            RawPredictor::AvgTopNE => (self.n + self.ne) / 2,
            RawPredictor::Average4 => {
                ((6 * i64::from(self.n) - 2 * i64::from(self.nn)
                    + 7 * i64::from(self.w)
                    + i64::from(self.ww)
                    + i64::from(self.nee)
                    + 3 * i64::from(self.ne)
                    + 8)
                    / 16) as i32
            }
        }
    }
}

/// ISO/IEC 18181-1 previous-channel clamped-gradient residual property (`16 + 4*k + 2/3`).
/// Uses zero left/diagonal neighbors at the start of each row per the Modular specification.
fn compute_ref_grad_residuals(plane: &[i32], width: usize, height: usize) -> Vec<i32> {
    let mut residuals = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        if y == 0 {
            let mut left = 0i32;
            for &value in row {
                residuals.push(value - left);
                left = value;
            }
        } else {
            let prev = &plane[(y - 1) * width..y * width];
            let mut left = 0i32;
            let mut diag = 0i32;
            for (&value, &top) in row.iter().zip(prev) {
                let pred = (left + top - diag).clamp(left.min(top), left.max(top));
                residuals.push(value - pred);
                left = value;
                diag = top;
            }
        }
    }
    residuals
}

#[inline(always)]
fn sample_neighbors(
    plane: &[i32],
    width: usize,
    x: usize,
    y: usize,
    channel: usize,
    wp: Option<&Weighted32>,
    ch0_val: i32,
    ch0_err: i32,
) -> (PixelCtx, Option<WpEstimate>) {
    let at = y * width + x;
    let w = if x > 0 {
        plane[at - 1]
    } else if y > 0 {
        plane[at - width]
    } else {
        0
    };
    let n = if y > 0 { plane[at - width] } else { w };
    let nw = if x > 0 && y > 0 { plane[at - width - 1] } else { w };
    let ne = if y > 0 && x + 1 < width {
        plane[at - width + 1]
    } else {
        n
    };
    let nee = if y > 0 && x + 2 < width {
        plane[at - width + 2]
    } else {
        ne
    };
    let ww = if x > 1 { plane[at - 2] } else { w };
    let nn = if y > 1 { plane[at - 2 * width] } else { n };
    let est = wp.map(|p| p.estimate(x, w, n, ne));
    let (wp_sample, wp_err) = match est {
        Some(e) => (e.sample(), e.context),
        None => (0, 0),
    };
    (
        PixelCtx {
            channel: channel as i32,
            w,
            n,
            nw,
            ne,
            nee,
            ww,
            nn,
            wp_sample,
            wp_err,
            ch0_val,
            ch0_err,
        },
        est,
    )
}

// ============================================================================
// Multi-Context MA Decision Tree Trainer
// ============================================================================

#[derive(Clone)]
enum MaNode {
    Split {
        prop: u8,
        thresh: i32,
        high: usize, // val > thresh
        low: usize,  // val <= thresh
    },
    Leaf {
        pred: RawPredictor,
        ctx: usize,
    },
}

#[derive(Clone)]
struct MaTree {
    nodes: Vec<MaNode>,
    num_leaves: usize,
    uses_weighted: bool,
}

impl MaTree {
    #[inline(always)]
    fn eval(&self, ctx: PixelCtx) -> (RawPredictor, usize) {
        let mut idx = 0usize;
        loop {
            match self.nodes[idx] {
                MaNode::Split { prop, thresh, high, low } => {
                    idx = if ctx.property(prop) > thresh { high } else { low };
                }
                MaNode::Leaf { pred, ctx } => return (pred, ctx),
            }
        }
    }

    /// Serialize the tree in ISO/IEC 18181-1 BFS order and return `(fields, bfs_tree)` where
    /// leaf context indices are renumbered `0..num_leaves` in BFS encounter order.
    fn to_bfs_fields(&self) -> (Vec<u16>, MaTree) {
        let mut queue = VecDeque::new();
        queue.push_back(0usize);
        let mut bfs_nodes: Vec<MaNode> = Vec::with_capacity(self.nodes.len());
        let mut fields: Vec<u16> = Vec::with_capacity(self.nodes.len() * 5);
        let mut next_slot = 1usize;
        let mut leaf_id = 0usize;
        let mut uses_weighted = false;

        while let Some(orig_idx) = queue.pop_front() {
            match self.nodes[orig_idx] {
                MaNode::Split { prop, thresh, high, low } => {
                    if prop == 15 {
                        uses_weighted = true;
                    }
                    let clamped = thresh.clamp(-32767, 32767);
                    let zz = zigzag_encode(clamped) as u16;
                    fields.push(u16::from(prop) + 1);
                    fields.push(zz);
                    let h_slot = next_slot;
                    let l_slot = next_slot + 1;
                    next_slot += 2;
                    queue.push_back(high);
                    queue.push_back(low);
                    bfs_nodes.push(MaNode::Split {
                        prop,
                        thresh: clamped,
                        high: h_slot,
                        low: l_slot,
                    });
                }
                MaNode::Leaf { pred, .. } => {
                    if pred == RawPredictor::Weighted {
                        uses_weighted = true;
                    }
                    fields.push(0);
                    fields.push(pred as u16);
                    fields.push(0);
                    fields.push(0);
                    fields.push(0);
                    bfs_nodes.push(MaNode::Leaf { pred, ctx: leaf_id });
                    leaf_id += 1;
                }
            }
        }
        (
            fields,
            MaTree {
                nodes: bfs_nodes,
                num_leaves: leaf_id,
                uses_weighted,
            },
        )
    }
}

struct TrainSample {
    props: [i32; 10],
    syms: [u8; 5],
    extras: [u8; 5],
}

fn entropy_cost_bits(counts: &[u32; TRAIN_ALPHA], total: u32, extra_bits: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut bits = t * t.log2() + extra_bits as f64;
    for &c in counts {
        if c > 1 {
            let cf = c as f64;
            bits -= cf * cf.log2();
        }
    }
    bits
}

fn best_pred_cost(samples: &[TrainSample], indices: &[usize], num_preds: usize) -> (usize, f64) {
    let mut best_p = 0usize;
    let mut best_cost = f64::INFINITY;
    for p in 0..num_preds {
        let mut counts = [0u32; TRAIN_ALPHA];
        let mut extra = 0u64;
        for &idx in indices {
            let s = &samples[idx];
            counts[usize::from(s.syms[p]).min(TRAIN_ALPHA - 1)] += 1;
            extra += u64::from(s.extras[p]);
        }
        let cost = entropy_cost_bits(&counts, indices.len() as u32, extra);
        if cost < best_cost {
            best_cost = cost;
            best_p = p;
        }
    }
    (best_p, best_cost)
}

fn collect_channel_samples(
    plane: &[i32],
    ch0_plane: Option<&[i32]>,
    width: usize,
    height: usize,
    group_size: usize,
    channel: usize,
    props_list: &[u8],
    preds: &[RawPredictor],
) -> Vec<TrainSample> {
    let area = width * height;
    // Odd stride guarantees all 4 Bayer phases (R, Gr, Gb, B) are sampled equally.
    let stride = ((area / MAX_TRAIN_SAMPLES_PER_CH).max(1)) | 1;
    let mut out = Vec::with_capacity((area / stride).min(MAX_TRAIN_SAMPLES_PER_CH) + 64);

    let mut global_idx = 0usize;
    for gy in (0..height).step_by(group_size) {
        let gh = group_size.min(height - gy);
        for gx in (0..width).step_by(group_size) {
            let gw = group_size.min(width - gx);
            let mut sub = vec![0i32; gw * gh];
            for r in 0..gh {
                let src = (gy + r) * width + gx;
                sub[r * gw..r * gw + gw].copy_from_slice(&plane[src..src + gw]);
            }
            let (ch0_sub, ch0_err) = if let Some(ref_plane) = ch0_plane {
                let mut rsub = vec![0i32; gw * gh];
                for r in 0..gh {
                    let src = (gy + r) * width + gx;
                    rsub[r * gw..r * gw + gw].copy_from_slice(&ref_plane[src..src + gw]);
                }
                let rerr = compute_ref_grad_residuals(&rsub, gw, gh);
                (rsub, rerr)
            } else {
                (Vec::new(), Vec::new())
            };
            let mut wp = Weighted32::new(gw);
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let cur = sub[at];
                    let (cv, ce) = if !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub, gw, col, r, channel, Some(&wp), cv, ce);
                    if let Some(e) = est {
                        wp.update(col, cur, &e);
                    }
                    if global_idx % stride == 0 {
                        let mut pvals = [0i32; 10];
                        for (pi, &prop) in props_list.iter().enumerate() {
                            pvals[pi] = pctx.property(prop).clamp(-32767, 32767);
                        }
                        let mut syms = [0u8; 5];
                        let mut extras = [0u8; 5];
                        for (k, &pred) in preds.iter().enumerate() {
                            let u = zigzag_encode(cur - pctx.predict(pred));
                            let (sym, _, eb) = UINT_RAW.token(u);
                            syms[k] = sym as u8;
                            extras[k] = eb;
                        }
                        out.push(TrainSample {
                            props: pvals,
                            syms,
                            extras,
                        });
                    }
                    global_idx += 1;
                }
                wp.end_row();
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct LeafSplit {
    prop: u8,
    thresh: i32,
    high_p: usize,
    low_p: usize,
    gain: f64,
    high_cost: f64,
    low_cost: f64,
}

fn find_best_leaf_split(
    samples: &[TrainSample],
    indices: &[usize],
    leaf_cost: f64,
    scale: f64,
    props_list: &[u8],
    num_preds: usize,
    vals_scratch: &mut Vec<i32>,
) -> Option<LeafSplit> {
    if indices.len() < MIN_SPLIT_SAMPLES {
        return None;
    }
    let n = indices.len();
    let mut best: Option<LeafSplit> = None;

    for (pi, &prop) in props_list.iter().enumerate() {
        vals_scratch.clear();
        vals_scratch.extend(indices.iter().map(|&idx| samples[idx].props[pi]));
        vals_scratch.sort_unstable();
        if vals_scratch[0] == vals_scratch[n - 1] {
            continue;
        }

        // Up to 7 data-driven quantile thresholds (plus 0 if strictly inside range).
        let mut threshs = [0i32; 8];
        let mut nt = 0usize;
        for q in 1..=7 {
            let t = vals_scratch[n * q / 8];
            if t < vals_scratch[n - 1] && (nt == 0 || threshs[nt - 1] != t) {
                threshs[nt] = t;
                nt += 1;
            }
        }
        if vals_scratch[0] <= 0 && 0 < vals_scratch[n - 1] && !threshs[..nt].contains(&0) && nt < 8
        {
            threshs[nt] = 0;
            nt += 1;
            threshs[..nt].sort_unstable();
        }
        if nt == 0 {
            continue;
        }

        let nb = nt + 1;
        let mut bin_counts = vec![[[0u32; TRAIN_ALPHA]; 5]; nb];
        let mut bin_extras = vec![[0u64; 5]; nb];
        let mut bin_totals = vec![0u32; nb];

        for &idx in indices {
            let s = &samples[idx];
            let v = s.props[pi];
            let mut b = 0usize;
            while b < nt && v > threshs[b] {
                b += 1;
            }
            bin_totals[b] += 1;
            for p in 0..num_preds {
                bin_counts[b][p][usize::from(s.syms[p]).min(TRAIN_ALPHA - 1)] += 1;
                bin_extras[b][p] += u64::from(s.extras[p]);
            }
        }

        let mut tot_counts = [[0u32; TRAIN_ALPHA]; 5];
        let mut tot_extras = [0u64; 5];
        for b in 0..nb {
            for p in 0..num_preds {
                for sym in 0..TRAIN_ALPHA {
                    tot_counts[p][sym] += bin_counts[b][p][sym];
                }
                tot_extras[p] += bin_extras[b][p];
            }
        }

        let mut low_counts = [[0u32; TRAIN_ALPHA]; 5];
        let mut low_extras = [0u64; 5];
        let mut low_total = 0u32;
        let all_total = n as u32;

        for ti in 0..nt {
            low_total += bin_totals[ti];
            for p in 0..num_preds {
                for sym in 0..TRAIN_ALPHA {
                    low_counts[p][sym] += bin_counts[ti][p][sym];
                }
                low_extras[p] += bin_extras[ti][p];
            }
            let high_total = all_total - low_total;
            if (low_total as usize) < MIN_CHILD_SAMPLES || (high_total as usize) < MIN_CHILD_SAMPLES
            {
                continue;
            }

            let mut best_low_p = 0usize;
            let mut best_low_c = f64::INFINITY;
            let mut best_high_p = 0usize;
            let mut best_high_c = f64::INFINITY;

            for p in 0..num_preds {
                let lc = entropy_cost_bits(&low_counts[p], low_total, low_extras[p]);
                if lc < best_low_c {
                    best_low_c = lc;
                    best_low_p = p;
                }
                let mut high_c_arr = [0u32; TRAIN_ALPHA];
                for sym in 0..TRAIN_ALPHA {
                    high_c_arr[sym] = tot_counts[p][sym] - low_counts[p][sym];
                }
                let hc = entropy_cost_bits(&high_c_arr, high_total, tot_extras[p] - low_extras[p]);
                if hc < best_high_c {
                    best_high_c = hc;
                    best_high_p = p;
                }
            }

            let gain = (leaf_cost - (best_low_c + best_high_c)) * scale;
            if gain > SPLIT_OVERHEAD_BITS && best.is_none_or(|m| gain > m.gain) {
                best = Some(LeafSplit {
                    prop,
                    thresh: threshs[ti],
                    high_p: best_high_p,
                    low_p: best_low_p,
                    gain,
                    high_cost: best_high_c,
                    low_cost: best_low_c,
                });
            }
        }
    }
    best
}

fn train_ma_tree(
    planes: &[Vec<i32>],
    width: usize,
    height: usize,
    group_size: usize,
    cfa_bayer: bool,
) -> MaTree {
    let channels = planes.len();
    let is_bayer = cfa_bayer && channels == 1;
    let ch_props: Vec<Vec<u8>> = (0..channels)
        .map(|c| {
            let mut p = if is_bayer {
                SPLIT_PROPS_BAYER.to_vec()
            } else {
                SPLIT_PROPS_SMOOTH.to_vec()
            };
            // Channels c > 0 can split on channel 0's clamped-gradient residual magnitude & sign
            // (ISO/IEC 18181-1 properties `16 + 4*(c-1) + 2` and `+3`).
            if channels > 1 && c > 0 {
                let base = 16u8 + 4u8 * ((c - 1) as u8);
                p.push(base + 2);
                p.push(base + 3);
            }
            p
        })
        .collect();
    let preds: &[RawPredictor] = if is_bayer { &PREDS_BAYER } else { &PREDS_SMOOTH };
    let num_preds = preds.len();
    let area = width * height;

    let ch_samples: Vec<Vec<TrainSample>> = (0..channels)
        .map(|c| {
            let ch0 = (channels > 1 && c > 0).then(|| planes[0].as_slice());
            collect_channel_samples(&planes[c], ch0, width, height, group_size, c, &ch_props[c], preds)
        })
        .collect();

    struct ActiveLeaf {
        node_idx: usize,
        channel: usize,
        indices: Vec<usize>,
        scale: f64,
        best_split: Option<LeafSplit>,
    }

    let mut nodes: Vec<MaNode> = Vec::with_capacity(MAX_LEAVES * 2);
    let mut active: Vec<ActiveLeaf> = Vec::with_capacity(MAX_LEAVES);
    let mut vals_scratch: Vec<i32> = Vec::new();

    if channels == 1 {
        let idxs: Vec<usize> = (0..ch_samples[0].len()).collect();
        let (bp, cost) = best_pred_cost(&ch_samples[0], &idxs, num_preds);
        let scale = area as f64 / idxs.len().max(1) as f64;
        let best_split = find_best_leaf_split(
            &ch_samples[0],
            &idxs,
            cost,
            scale,
            &ch_props[0],
            num_preds,
            &mut vals_scratch,
        );
        nodes.push(MaNode::Leaf { pred: preds[bp], ctx: 0 });
        active.push(ActiveLeaf {
            node_idx: 0,
            channel: 0,
            indices: idxs,
            scale,
            best_split,
        });
    } else if channels == 3 {
        nodes.push(MaNode::Split { prop: 0, thresh: 0, high: 1, low: 2 });
        nodes.push(MaNode::Split { prop: 0, thresh: 1, high: 3, low: 4 });
        let ch_order = [(0usize, 2usize), (2usize, 3usize), (1usize, 4usize)];
        for _ in 0..3 {
            nodes.push(MaNode::Leaf { pred: preds[0], ctx: 0 });
        }
        for (c, slot) in ch_order {
            let idxs: Vec<usize> = (0..ch_samples[c].len()).collect();
            let (bp, cost) = best_pred_cost(&ch_samples[c], &idxs, num_preds);
            let scale = area as f64 / idxs.len().max(1) as f64;
            let best_split = find_best_leaf_split(
                &ch_samples[c],
                &idxs,
                cost,
                scale,
                &ch_props[c],
                num_preds,
                &mut vals_scratch,
            );
            nodes[slot] = MaNode::Leaf { pred: preds[bp], ctx: c };
            active.push(ActiveLeaf {
                node_idx: slot,
                channel: c,
                indices: idxs,
                scale,
                best_split,
            });
        }
    } else {
        nodes.push(MaNode::Split { prop: 0, thresh: 1, high: 1, low: 2 });
        nodes.push(MaNode::Split { prop: 0, thresh: 2, high: 3, low: 4 });
        nodes.push(MaNode::Split { prop: 0, thresh: 0, high: 5, low: 6 });
        for _ in 0..4 {
            nodes.push(MaNode::Leaf { pred: preds[0], ctx: 0 });
        }
        for (c, slot) in [(3usize, 3usize), (2, 4), (1, 5), (0, 6)] {
            let idxs: Vec<usize> = (0..ch_samples[c].len()).collect();
            let (bp, cost) = best_pred_cost(&ch_samples[c], &idxs, num_preds);
            let scale = area as f64 / idxs.len().max(1) as f64;
            let best_split = find_best_leaf_split(
                &ch_samples[c],
                &idxs,
                cost,
                scale,
                &ch_props[c],
                num_preds,
                &mut vals_scratch,
            );
            nodes[slot] = MaNode::Leaf { pred: preds[bp], ctx: c };
            active.push(ActiveLeaf {
                node_idx: slot,
                channel: c,
                indices: idxs,
                scale,
                best_split,
            });
        }
    }

    // Greedy best-first splitting up to MAX_LEAVES total leaves (only rescoring new children).
    while active.len() < MAX_LEAVES {
        let mut best_pos: Option<usize> = None;
        let mut best_gain = 0.0f64;
        for (leaf_pos, leaf) in active.iter().enumerate() {
            if let Some(sp) = leaf.best_split {
                if sp.gain > best_gain {
                    best_gain = sp.gain;
                    best_pos = Some(leaf_pos);
                }
            }
        }
        let Some(leaf_pos) = best_pos else {
            break;
        };

        let leaf = active.swap_remove(leaf_pos);
        let sp = leaf.best_split.unwrap();
        let props_list = &ch_props[leaf.channel];
        let pi = props_list.iter().position(|&x| x == sp.prop).unwrap();
        let samples = &ch_samples[leaf.channel];
        let mut high_idxs = Vec::with_capacity(leaf.indices.len() / 2);
        let mut low_idxs = Vec::with_capacity(leaf.indices.len() / 2);
        for idx in leaf.indices {
            if samples[idx].props[pi] > sp.thresh {
                high_idxs.push(idx);
            } else {
                low_idxs.push(idx);
            }
        }

        let high_slot = nodes.len();
        let low_slot = high_slot + 1;
        nodes.push(MaNode::Leaf { pred: preds[sp.high_p], ctx: 0 });
        nodes.push(MaNode::Leaf { pred: preds[sp.low_p], ctx: 0 });
        nodes[leaf.node_idx] = MaNode::Split {
            prop: sp.prop,
            thresh: sp.thresh,
            high: high_slot,
            low: low_slot,
        };
        let high_split = find_best_leaf_split(
            samples,
            &high_idxs,
            sp.high_cost,
            leaf.scale,
            props_list,
            num_preds,
            &mut vals_scratch,
        );
        let low_split = find_best_leaf_split(
            samples,
            &low_idxs,
            sp.low_cost,
            leaf.scale,
            props_list,
            num_preds,
            &mut vals_scratch,
        );
        active.push(ActiveLeaf {
            node_idx: high_slot,
            channel: leaf.channel,
            indices: high_idxs,
            scale: leaf.scale,
            best_split: high_split,
        });
        active.push(ActiveLeaf {
            node_idx: low_slot,
            channel: leaf.channel,
            indices: low_idxs,
            scale: leaf.scale,
            best_split: low_split,
        });
    }

    let uses_weighted = nodes.iter().any(|n| match *n {
        MaNode::Leaf { pred, .. } => pred == RawPredictor::Weighted,
        MaNode::Split { prop, .. } => prop == 15,
    });
    MaTree {
        nodes,
        num_leaves: active.len(),
        uses_weighted,
    }
}

// ============================================================================
// 32-bit Lossless 1-level Horizontal + Vertical Squeeze for 1ch Bayer CFA
// ============================================================================

#[inline(always)]
fn squeeze_tendency(left: i64, mid: i64, right: i64) -> i64 {
    let direction = (left - right).signum();
    if !(left.min(right)..=left.max(right)).contains(&mid) {
        return 0;
    }
    let a = (left - mid).abs();
    let b = (mid - right).abs();
    let ideal = (4 * a + 3 * b + 6) / 12;
    let toward_left = 2 * a + 1;
    let toward_right = 2 * b;
    let limited = ideal.min(toward_left);
    direction * if limited + (limited & 1) > toward_right { toward_right } else { limited }
}

fn squeeze_h_forward(plane: &[i32], width: usize, height: usize) -> (Vec<i32>, Vec<i32>) {
    let hw = width / 2;
    let mut avg = vec![0i32; hw * height];
    let mut res = vec![0i32; hw * height];
    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        let a_row = &mut avg[y * hw..(y + 1) * hw];
        for x in 0..hw {
            let a = i64::from(row[x * 2]);
            let b = i64::from(row[x * 2 + 1]);
            a_row[x] = (a - (a - b) / 2) as i32;
        }
        let r_row = &mut res[y * hw..(y + 1) * hw];
        let mut prev = i64::from(a_row[0]);
        for x in 0..hw {
            let a = i64::from(row[x * 2]);
            let b = i64::from(row[x * 2 + 1]);
            let mean = i64::from(a_row[x]);
            let next = i64::from(a_row[(x + 1).min(hw - 1)]);
            let t = squeeze_tendency(prev, mean, next);
            r_row[x] = ((a - b) - t) as i32;
            prev = b;
        }
    }
    (avg, res)
}

fn squeeze_v_forward(plane: &[i32], width: usize, height: usize) -> (Vec<i32>, Vec<i32>) {
    let hh = height / 2;
    let mut avg = vec![0i32; width * hh];
    let mut res = vec![0i32; width * hh];
    for x in 0..width {
        for y in 0..hh {
            let a = i64::from(plane[(y * 2) * width + x]);
            let b = i64::from(plane[(y * 2 + 1) * width + x]);
            avg[y * width + x] = (a - (a - b) / 2) as i32;
        }
        let mut prev = i64::from(avg[x]);
        for y in 0..hh {
            let a = i64::from(plane[(y * 2) * width + x]);
            let b = i64::from(plane[(y * 2 + 1) * width + x]);
            let mean = i64::from(avg[y * width + x]);
            let next = i64::from(avg[(y + 1).min(hh - 1) * width + x]);
            let t = squeeze_tendency(prev, mean, next);
            res[y * width + x] = ((a - b) - t) as i32;
            prev = b;
        }
    }
    (avg, res)
}

fn squeeze_h_inverse(avg: &[i32], res: &[i32], width: usize, height: usize) -> Vec<i32> {
    let hw = width / 2;
    let mut out = vec![0i32; width * height];
    for y in 0..height {
        let a_row = &avg[y * hw..(y + 1) * hw];
        let r_row = &res[y * hw..(y + 1) * hw];
        let o_row = &mut out[y * width..(y + 1) * width];
        let mut prev = i64::from(a_row[0]);
        for x in 0..hw {
            let mean = i64::from(a_row[x]);
            let next = i64::from(a_row[(x + 1).min(hw - 1)]);
            let diff = i64::from(r_row[x]) + squeeze_tendency(prev, mean, next);
            let first = mean + diff / 2;
            let second = first - diff;
            o_row[x * 2] = first as i32;
            o_row[x * 2 + 1] = second as i32;
            prev = second;
        }
    }
    out
}

fn squeeze_v_inverse(avg: &[i32], res: &[i32], width: usize, height: usize) -> Vec<i32> {
    let hh = height / 2;
    let mut out = vec![0i32; width * height];
    for x in 0..width {
        let mut prev = i64::from(avg[x]);
        for y in 0..hh {
            let mean = i64::from(avg[y * width + x]);
            let next = i64::from(avg[(y + 1).min(hh - 1) * width + x]);
            let diff = i64::from(res[y * width + x]) + squeeze_tendency(prev, mean, next);
            let first = mean + diff / 2;
            let second = first - diff;
            out[(y * 2) * width + x] = first as i32;
            out[(y * 2 + 1) * width + x] = second as i32;
            prev = second;
        }
    }
    out
}

/// Decompose an even-dimensioned 1-channel Bayer plane into 4 phase-aligned `(W/2) x (H/2)` bands
/// matching ISO/IEC 18181-1 in-place Squeeze order: `[LL, HL, LH, HH]`.
fn bayer_squeeze_forward(samples: &[u16], width: usize, height: usize) -> Vec<Vec<i32>> {
    let raw: Vec<i32> = samples.iter().map(|&s| i32::from(s)).collect();
    let (h_avg, h_res) = squeeze_h_forward(&raw, width, height);
    let hw = width / 2;
    let (ll, lh) = squeeze_v_forward(&h_avg, hw, height);
    let (hl, hh) = squeeze_v_forward(&h_res, hw, height);
    vec![ll, hl, lh, hh]
}

fn bayer_squeeze_inverse(bands: &[Vec<i32>], width: usize, height: usize) -> Vec<u16> {
    let hw = width / 2;
    let h_avg = squeeze_v_inverse(&bands[0], &bands[2], hw, height);
    let h_res = squeeze_v_inverse(&bands[1], &bands[3], hw, height);
    let full = squeeze_h_inverse(&h_avg, &h_res, width, height);
    full.into_iter().map(|v| v as u16).collect()
}

fn transform_planes(
    samples: &[u16],
    width: usize,
    height: usize,
    channels: usize,
    rct: RctMode,
) -> Vec<Vec<i32>> {
    let area = width * height;
    let mut planes = vec![vec![0i32; area]; channels];
    if channels == 1 {
        for (dst, &s) in planes[0].iter_mut().zip(samples) {
            *dst = i32::from(s);
        }
        return planes;
    }
    for (idx, px) in samples.chunks_exact(3).enumerate() {
        let r = i32::from(px[0]);
        let g = i32::from(px[1]);
        let b = i32::from(px[2]);
        let [c0, c1, c2] = match rct {
            RctMode::Identity => [r, g, b],
            RctMode::YCoCg => {
                let co = r - b;
                let mid = b + (co >> 1);
                let cg = g - mid;
                [mid + (cg >> 1), co, cg]
            }
            RctMode::SubtractGreen => [g, b - g, r - g],
            RctMode::BayerSqueeze => unreachable!("BayerSqueeze uses bayer_squeeze_forward"),
        };
        planes[0][idx] = c0;
        planes[1][idx] = c1;
        planes[2][idx] = c2;
    }
    planes
}

fn write_raw_image_header(
    out: &mut BitWriter,
    width: usize,
    height: usize,
    channels: usize,
    bits_per_sample: u8,
) {
    out.put(0x0aff, 16);
    out.put(0, 1); // Explicit dimensions.
    dimension(out, height);
    out.put(0, 3); // No aspect ratio shortcut.
    dimension(out, width);
    out.put(0, 1); // Explicit ImageMetadata.
    out.put(0, 1); // No extra_fields.
    out.put(0, 1); // Integer bit_depth (floating_point_sample = false).
    match bits_per_sample {
        8 => out.put(0, 2),
        10 => out.put(1, 2),
        12 => out.put(2, 2),
        b => {
            out.put(3, 2);
            out.put(u16::from(b - 1), 6);
        }
    }
    out.put(0, 1); // modular_16bit_sufficient = false (use 32-bit Modular intermediates).
    out.put(0, 2); // num_extra_channels = 0.
    out.put(0, 1); // xyb_encoded = false (exact lossless).

    if channels == 3 {
        out.put(1, 1); // Default sRGB ColorEncoding (3 channels).
    } else {
        // Explicit kGrey ColorEncoding (1 channel).
        out.put(0, 1); // all_default = false
        out.put(0, 1); // want_icc = false
        out.put(1, 2); // colour_space = Enum(1) = kGrey
        out.put(1, 2); // white_point = Enum(1) = kD65
        out.put(0, 1); // have_gamma = false
        out.put(2, 2); // transfer_function = Enum(13) = kSRGB
        out.put(11, 4);
        out.put(1, 2); // rendering_intent = Enum(1) = kRelative
    }
    out.put(0, 2); // extensions = 0.
    out.put(1, 1); // default_transform_data = true.
    out.align();
}

fn write_raw_frame_header(out: &mut BitWriter, group_size: usize) {
    out.put(0, 1); // Explicit frame header.
    out.put(0, 2); // Regular frame.
    out.put(1, 1); // Modular encoding.
    out.put(0, 2); // Default flags = 0.
    out.put(0, 1); // do_YCbCr = false.
    out.put(0, 2); // upsampling = 1x.
    out.put((group_size / 128).ilog2() as u16, 2);
    write_still_frame_tail(out, false, false, 0);
}

fn write_raw_modular_header(out: &mut BitWriter, rct: RctMode) {
    out.put(1, 1); // use_global_tree = true.
    out.put(1, 1); // wp_default = true.
    match rct {
        RctMode::Identity => {
            out.put(0, 2); // nb_transforms = 0.
        }
        RctMode::YCoCg => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(0, 2); // id = 0 (RCT).
            out.put(0, 5); // begin_c = 0.
            out.put(0, 2); // rct_type = 6 (YCoCg).
        }
        RctMode::SubtractGreen => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(0, 2); // id = 0 (RCT).
            out.put(0, 5); // begin_c = 0.
            out.put(2, 2); // rct_type = 10.
            out.put(8, 4);
        }
        RctMode::BayerSqueeze => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(2, 2); // id = 2 (Squeeze).
            out.put(1, 2); // num_squeezes = 1 + u(4) -> 2 squeezes.
            out.put(1, 4);
            // Step 0: horizontal, in_place, begin_c = 0, num_c = 1.
            out.put(1, 1);
            out.put(1, 1);
            out.put(0, 5);
            out.put(0, 2);
            // Step 1: vertical, in_place, begin_c = 0, num_c = 2.
            out.put(0, 1);
            out.put(1, 1);
            out.put(0, 5);
            out.put(1, 2);
        }
    }
}

fn slice_entropy_bits(counts: &[u32], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let t = f64::from(total);
    let mut bits = t * t.log2();
    for &c in counts {
        if c > 1 {
            let cf = f64::from(c);
            bits -= cf * cf.log2();
        }
    }
    bits
}

/// Greedily cluster MA tree leaves into at most `max_clusters` rANS histograms (and merge any
/// pair whose entropy increase is cheaper than an extra ANS distribution header).
fn cluster_histograms(leaf_counts: &[[u32; TRAIN_ALPHA]], max_clusters: usize) -> (Vec<usize>, usize) {
    let n = leaf_counts.len();
    if n <= 1 {
        return (vec![0; n], 1);
    }

    struct Cluster {
        members: Vec<usize>,
        counts: [u32; TRAIN_ALPHA],
        total: u32,
        entropy: f64,
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(n);
    let mut empty_leaves: Vec<usize> = Vec::new();
    for (leaf, counts) in leaf_counts.iter().enumerate() {
        let total: u32 = counts.iter().sum();
        if total == 0 {
            empty_leaves.push(leaf);
        } else {
            let entropy = slice_entropy_bits(counts, total);
            clusters.push(Cluster {
                members: vec![leaf],
                counts: *counts,
                total,
                entropy,
            });
        }
    }
    if clusters.is_empty() {
        return (vec![0; n], 1);
    }

    while clusters.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_delta = f64::INFINITY;
        let mut best_merged_entropy = 0.0f64;

        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let merged_total = clusters[a].total + clusters[b].total;
                let mut merged = [0u32; TRAIN_ALPHA];
                for i in 0..TRAIN_ALPHA {
                    merged[i] = clusters[a].counts[i] + clusters[b].counts[i];
                }
                let ent = slice_entropy_bits(&merged, merged_total);
                let delta = ent - (clusters[a].entropy + clusters[b].entropy);
                if delta < best_delta {
                    best_delta = delta;
                    best_pair = (a, b);
                    best_merged_entropy = ent;
                }
            }
        }

        if clusters.len() > max_clusters || best_delta < CLUSTER_MERGE_PENALTY_BITS {
            let (a, b) = best_pair;
            let removed = clusters.swap_remove(b);
            let dst = &mut clusters[a];
            dst.members.extend(removed.members);
            for i in 0..TRAIN_ALPHA {
                dst.counts[i] += removed.counts[i];
            }
            dst.total += removed.total;
            dst.entropy = best_merged_entropy;
        } else {
            break;
        }
    }

    let mut ctx_map = vec![0usize; n];
    for (cl, cluster) in clusters.iter().enumerate() {
        for &leaf in &cluster.members {
            ctx_map[leaf] = cl;
        }
    }
    for leaf in empty_leaves {
        ctx_map[leaf] = 0;
    }
    (ctx_map, clusters.len())
}

fn uint_supports_max(u: Uint, max_val: u32) -> bool {
    if max_val < (1u32 << u.0) {
        return true;
    }
    let log = max_val.ilog2() as u8;
    let width = log.saturating_sub(u.1 + u.2);
    if width > 15 {
        return false;
    }
    let (sym, _, _) = u.token(max_val as usize);
    sym < ALPHABET
}

fn encode_with_tree(
    planes: &[Vec<i32>],
    img_width: usize,
    img_height: usize,
    img_channels: usize,
    plane_width: usize,
    plane_height: usize,
    bits_per_sample: u8,
    rct: RctMode,
    tree_in: &MaTree,
    group_size: usize,
) -> Vec<u8> {
    let coded_channels = planes.len();
    let single_group = img_width <= group_size && img_height <= group_size;
    let (tree_fields, tree) = tree_in.to_bfs_fields();
    let num_leaves = tree.num_leaves;

    let mut leaf_counts = vec![[0u32; TRAIN_ALPHA]; num_leaves];
    let mut group_coords = Vec::new();
    for gy in (0..plane_height).step_by(group_size) {
        for gx in (0..plane_width).step_by(group_size) {
            group_coords.push((gx, gy));
        }
    }

    let mut group_tokens: Vec<Vec<(u8, u32)>> = Vec::with_capacity(group_coords.len());
    for &(gx, gy) in &group_coords {
        let gw = group_size.min(plane_width - gx);
        let gh = group_size.min(plane_height - gy);
        let mut tokens = Vec::with_capacity(gw * gh * coded_channels);
        let mut sub_plane = vec![0i32; gw * gh];
        let mut ch0_sub: Vec<i32> = Vec::new();
        let mut ch0_err: Vec<i32> = Vec::new();
        for c in 0..coded_channels {
            for r in 0..gh {
                let src = (gy + r) * plane_width + gx;
                let dst = r * gw;
                sub_plane[dst..dst + gw].copy_from_slice(&planes[c][src..src + gw]);
            }
            let mut wp = tree.uses_weighted.then(|| Weighted32::new(gw));
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let cur = sub_plane[at];
                    let (cv, ce) = if c > 0 && !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub_plane, gw, col, r, c, wp.as_ref(), cv, ce);
                    let (pred, leaf_ctx) = tree.eval(pctx);
                    let p = pctx.predict(pred);
                    if let (Some(w), Some(e)) = (&mut wp, est) {
                        w.update(col, cur, &e);
                    }
                    let u = zigzag_encode(cur - p);
                    let (sym, _, _) = UINT_RAW.token(u);
                    leaf_counts[leaf_ctx][sym.min(TRAIN_ALPHA - 1)] += 1;
                    tokens.push((leaf_ctx as u8, u as u32));
                }
                if let Some(w) = &mut wp {
                    w.end_row();
                }
            }
            if c == 0 && coded_channels > 1 {
                ch0_sub = sub_plane.clone();
                ch0_err = compute_ref_grad_residuals(&sub_plane, gw, gh);
            }
        }
        group_tokens.push(tokens);
    }

    let (ctx_map, num_clusters) = cluster_histograms(&leaf_counts, MAX_CLUSTERS);

    // Measure per-cluster max value and evaluate candidate HybridUint configs in one pass.
    let mut cluster_max_u = vec![0u32; num_clusters];
    for tokens in &group_tokens {
        for &(leaf_ctx, u) in tokens {
            let cl = ctx_map[usize::from(leaf_ctx)];
            if u > cluster_max_u[cl] {
                cluster_max_u[cl] = u;
            }
        }
    }

    let mut cand_counts = vec![vec![vec![0u32; ALPHABET]; CANDIDATE_UINTS.len()]; num_clusters];
    let mut cand_extra = vec![[0u64; CANDIDATE_UINTS.len()]; num_clusters];
    let mut cluster_totals = vec![0u32; num_clusters];
    let mut allowed = vec![[false; CANDIDATE_UINTS.len()]; num_clusters];
    for cl in 0..num_clusters {
        for (ui, &u_cfg) in CANDIDATE_UINTS.iter().enumerate() {
            allowed[cl][ui] = uint_supports_max(u_cfg, cluster_max_u[cl]);
        }
    }
    for tokens in &group_tokens {
        for &(leaf_ctx, u) in tokens {
            let cl = ctx_map[usize::from(leaf_ctx)];
            cluster_totals[cl] += 1;
            for (ui, &u_cfg) in CANDIDATE_UINTS.iter().enumerate() {
                if allowed[cl][ui] {
                    let (sym, _, eb) = u_cfg.token(u as usize);
                    cand_counts[cl][ui][sym] += 1;
                    cand_extra[cl][ui] += u64::from(eb);
                }
            }
        }
    }

    let mut cluster_uints = Vec::with_capacity(num_clusters);
    let mut models = Vec::with_capacity(num_clusters);
    for cl in 0..num_clusters {
        let mut best_ui = 1usize; // Uint(4, 2, 0) default fallback
        let mut best_cost = f64::INFINITY;
        for (ui, _) in CANDIDATE_UINTS.iter().enumerate() {
            if !allowed[cl][ui] {
                continue;
            }
            let counts = &cand_counts[cl][ui];
            let distinct = counts.iter().filter(|&&c| c != 0).count();
            let cost = slice_entropy_bits(counts, cluster_totals[cl])
                + cand_extra[cl][ui] as f64
                + (distinct as f64) * 7.0;
            if cost < best_cost {
                best_cost = cost;
                best_ui = ui;
            }
        }
        cluster_uints.push(CANDIDATE_UINTS[best_ui]);
        models.push(AnsModel::new(&cand_counts[cl][best_ui]));
    }

    // Global modular section: default LF dequant, global MA tree, ANS distribution headers.
    let mut global = BitWriter::default();
    global.put(1, 1); // Default LF dequantization.
    global.put(1, 1); // Global modular tree present.
    write_tree(&tree_fields, &mut global);

    // Entropy coding header (ANS, no LZ77).
    global.put(0, 1); // use_lz77 = false.
    if num_leaves > 1 {
        global.put(1, 1); // simple context map (supports up to 8 clusters).
        let bits = (num_clusters - 1).checked_ilog2().map_or(0, |n| n as u8 + 1);
        global.put(u16::from(bits), 2);
        if bits > 0 {
            for &cl in &ctx_map {
                global.put(cl as u16, bits);
            }
        }
    }
    global.put(0, 1); // use_prefix_code = false (use rANS!).
    global.put(3, 2); // log_alpha_size = 5 + 3 = 8 (alphabet <= 256).
    for &u_cfg in &cluster_uints {
        u_cfg.header(&mut global);
    }
    for model in &models {
        model.header(&mut global);
    }
    write_raw_modular_header(&mut global, rct);

    let mut groups: Vec<Vec<u8>> = Vec::with_capacity(group_tokens.len());
    for tokens in group_tokens {
        let mut writer = if single_group {
            std::mem::take(&mut global)
        } else {
            let mut g = BitWriter::default();
            write_raw_modular_header(&mut g, RctMode::Identity);
            g
        };
        let mut enc = AnsEncoder::new();
        for &(leaf_ctx, u) in tokens.iter().rev() {
            let cl = ctx_map[usize::from(leaf_ctx)];
            let (sym, extra, extra_bits) = cluster_uints[cl].token(u as usize);
            enc.push(&models[cl], sym, extra, extra_bits);
        }
        enc.finish(&mut writer);
        writer.align();
        groups.push(writer.output);
    }

    // Assemble final bare JXL codestream.
    let mut header = BitWriter::default();
    write_raw_image_header(&mut header, img_width, img_height, img_channels, bits_per_sample);
    write_raw_frame_header(&mut header, group_size);
    if !single_group {
        global.align();
        toc_entry(&mut header, global.output.len());
        let lf_side = 8 * group_size;
        let lf_groups = img_width.div_ceil(lf_side) * img_height.div_ceil(lf_side);
        for _ in 0..=lf_groups {
            toc_entry(&mut header, 0);
        }
    }
    for g in &groups {
        toc_entry(&mut header, g.len());
    }
    header.align();

    let mut out = header.output;
    out.extend_from_slice(&global.output);
    for g in groups {
        out.extend_from_slice(&g);
    }
    out
}

fn choose_group_size(width: usize, height: usize) -> usize {
    let max_side = width.max(height);
    if max_side <= 128 {
        128
    } else if max_side <= 256 {
        256
    } else if max_side <= 512 {
        512
    } else if max_side <= 1024 {
        1024
    } else {
        512
    }
}

fn quick_rct_score(planes: &[Vec<i32>], width: usize, height: usize) -> f64 {
    let area = width * height;
    let stride = ((area / 4096).max(1)) | 1;
    let mut total_bits = 0.0f64;
    for plane in planes {
        let mut counts = [0u32; TRAIN_ALPHA];
        let mut extra = 0u64;
        let mut n = 0u32;
        let mut i = 0usize;
        while i < area {
            let y = i / width;
            let x = i % width;
            let w = if x > 0 { plane[i - 1] } else if y > 0 { plane[i - width] } else { 0 };
            let north = if y > 0 { plane[i - width] } else { w };
            let nw = if x > 0 && y > 0 { plane[i - width - 1] } else { w };
            let pred = (w + north - nw).clamp(w.min(north), w.max(north));
            let u = zigzag_encode(plane[i] - pred);
            let (sym, _, eb) = UINT_RAW.token(u);
            counts[sym.min(TRAIN_ALPHA - 1)] += 1;
            extra += u64::from(eb);
            n += 1;
            i += stride;
        }
        total_bits += entropy_cost_bits(&counts, n, extra);
    }
    total_bits
}

/// Encode an 8..=16-bit 1-channel (Gray/CFA) or 3-channel (RGB/LinearRaw) raster as a
/// bare JPEG XL Modular lossless codestream (`0xFF 0x0A ...`), training a multi-context MA tree
/// with Weighted/Gradient/Bayer predictors and racing Reversible Color Transforms.
pub fn encode_lossless_u16(
    samples: &[u16],
    width: u32,
    height: u32,
    channels: u8,
    bits_per_sample: u8,
    cfa_bayer: bool,
) -> Result<Vec<u8>, EncodeError> {
    let w = width as usize;
    let h = height as usize;
    let ch = usize::from(channels);
    if !(1..=MAX_SIDE).contains(&w)
        || !(1..=MAX_SIDE).contains(&h)
        || w.saturating_mul(h) > MAX_PIXELS
    {
        return Err(EncodeError::Dimensions);
    }
    if !matches!(ch, 1 | 3) || !(8..=16).contains(&bits_per_sample) {
        return Err(EncodeError::Unsupported);
    }
    if samples.len() != w * h * ch {
        return Err(EncodeError::RasterLength);
    }

    let group_size = choose_group_size(w, h);

    // For single-group even-dimensioned 1-channel Bayer CFA tiles, 1-level Horizontal + Vertical
    // Squeeze produces 4 phase-aligned, color-decorrelated (W/2)x(H/2) bands [LL, HL, LH, HH]
    // inside standard ISO/IEC 18181-1 1-channel JXL Modular!
    if ch == 1 && cfa_bayer && w >= 4 && h >= 4 && w % 2 == 0 && h % 2 == 0 && w <= group_size && h <= group_size {
        let bands = bayer_squeeze_forward(samples, w, h);
        let bw = w / 2;
        let bh = h / 2;
        let tree = train_ma_tree(&bands, bw, bh, group_size, false);
        return Ok(encode_with_tree(
            &bands,
            w,
            h,
            1,
            bw,
            bh,
            bits_per_sample,
            RctMode::BayerSqueeze,
            &tree,
            group_size,
        ));
    }

    let rct = if ch == 1 {
        RctMode::Identity
    } else {
        // Fast subsample pre-screen selects the best RCT (YCoCg vs SubtractGreen vs Identity).
        let mut best_rct = RctMode::YCoCg;
        let mut best_score = f64::INFINITY;
        for cand in [RctMode::YCoCg, RctMode::SubtractGreen, RctMode::Identity] {
            let planes = transform_planes(samples, w, h, ch, cand);
            let score = quick_rct_score(&planes, w, h);
            if score < best_score {
                best_score = score;
                best_rct = cand;
            }
        }
        best_rct
    };

    let planes = transform_planes(samples, w, h, ch, rct);
    let tree = train_ma_tree(&planes, w, h, group_size, cfa_bayer);
    Ok(encode_with_tree(
        &planes,
        w,
        h,
        ch,
        w,
        h,
        bits_per_sample,
        rct,
        &tree,
        group_size,
    ))
}

// ============================================================================
// Self-contained decoder for 8..=16-bit 1ch/3ch lossless JXL Modular tiles
// ============================================================================

#[derive(Clone, Copy)]
struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, width: u8) -> Result<u32, DecodeError> {
        let w = usize::from(width);
        if w == 0 {
            return Ok(0);
        }
        if w > 32 || self.pos + w > self.bytes.len() * 8 {
            return Err(DecodeError::Truncated);
        }
        let off = self.pos / 8;
        let shift = self.pos % 8;
        let tail = &self.bytes[off..];
        let mut buf = [0u8; 8];
        let take_bytes = ((shift + w).div_ceil(8)).min(tail.len());
        buf[..take_bytes].copy_from_slice(&tail[..take_bytes]);
        let word = u64::from_le_bytes(buf);
        self.pos += w;
        Ok(((word >> shift) & ((1u64 << w) - 1)) as u32)
    }

    fn u32_dist(&mut self, choices: [(u32, u8); 4]) -> Result<u32, DecodeError> {
        let sel = self.take(2)? as usize;
        let (off, w) = choices[sel];
        self.take(w)?
            .checked_add(off)
            .ok_or(DecodeError::Invalid)
    }

    fn enumeration(&mut self) -> Result<u32, DecodeError> {
        self.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    fn u64_var(&mut self) -> Result<u64, DecodeError> {
        match self.take(2)? {
            0 => Ok(0),
            1 => Ok(1 + u64::from(self.take(4)?)),
            2 => Ok(17 + u64::from(self.take(8)?)),
            _ => {
                let mut v = u64::from(self.take(12)?);
                for shift in (12..=60).step_by(8) {
                    if self.take(1)? == 0 {
                        break;
                    }
                    v |= u64::from(self.take(if shift == 60 { 4 } else { 8 })?) << shift;
                }
                Ok(v)
            }
        }
    }

    fn align(&mut self) -> Result<(), DecodeError> {
        let pad = (8 - (self.pos % 8)) % 8;
        if self.take(pad as u8)? != 0 {
            return Err(DecodeError::Invalid);
        }
        Ok(())
    }

    fn remainder(&self) -> &'a [u8] {
        &self.bytes[self.pos / 8..]
    }
}

fn read_varuint(bits: &mut BitReader<'_>) -> Result<usize, DecodeError> {
    if bits.take(1)? == 0 {
        return Ok(0);
    }
    let log = bits.take(3)? as u8;
    Ok((1usize << log) + bits.take(log)? as usize)
}

fn read_prefix_decoder(
    bits: &mut BitReader<'_>,
    alphabet: usize,
    max_bits: u8,
) -> Result<PrefixDecoder, DecodeError> {
    if alphabet == 0 {
        return Err(DecodeError::Invalid);
    }
    if alphabet == 1 {
        return Ok(PrefixDecoder::Single(0));
    }
    let hskip = bits.take(2)? as usize;
    if hskip == 1 {
        let nsym = bits.take(2)? as usize + 1;
        let sym_bits = (alphabet - 1).ilog2() as u8 + 1;
        let mut syms = Vec::with_capacity(nsym);
        for _ in 0..nsym {
            let s = bits.take(sym_bits)? as usize;
            if s >= alphabet {
                return Err(DecodeError::Invalid);
            }
            syms.push(s);
        }
        if nsym == 1 {
            return Ok(PrefixDecoder::Single(syms[0] as u16));
        }
        let tree_select = if nsym == 4 { bits.take(1)? } else { 0 };
        let mut table = vec![(0u16, 0u8); alphabet];
        let codes: &[(u16, u8)] = match (nsym, tree_select) {
            (2, _) => &[(0, 1), (1, 1)],
            (3, _) => &[(0, 1), (1, 2), (3, 2)],
            (4, 0) => &[(0, 2), (2, 2), (1, 2), (3, 2)],
            (4, 1) => &[(0, 1), (1, 2), (3, 3), (7, 3)],
            _ => return Err(DecodeError::Invalid),
        };
        for (&s, &(code, len)) in syms.iter().zip(codes) {
            table[s] = (code, len);
        }
        return build_prefix_decoder_from_assigned(&table, max_bits);
    }
    const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut code_lens = [0u8; 18];
    let mut space = 32i32;
    let mut non_zero = 0usize;
    let mut last_nonzero_sym = 0usize;
    for &sym in &ORDER[hskip..] {
        let l = read_len_code(bits)?;
        code_lens[sym] = l;
        if l != 0 {
            non_zero += 1;
            last_nonzero_sym = sym;
            space -= 32 >> l;
            if space <= 0 {
                break;
            }
        }
    }
    if non_zero == 0 || (non_zero > 1 && space != 0) {
        return Err(DecodeError::Invalid);
    }
    let cl_table = if non_zero == 1 {
        PrefixDecoder::Single(last_nonzero_sym as u16)
    } else {
        build_prefix_lookup(&code_lens, 5)?
    };
    let mut lens = vec![0u8; alphabet];
    let mut idx = 0usize;
    let mut prev_nonzero = 8u8;
    let mut repeat_zero = 0usize;
    let mut repeat_prev = 0usize;
    while idx < alphabet {
        let sym = decode_prefix_sym(bits, &cl_table)?;
        match sym {
            0..=15 => {
                lens[idx] = sym as u8;
                idx += 1;
                if sym != 0 {
                    prev_nonzero = sym as u8;
                }
                repeat_zero = 0;
                repeat_prev = 0;
            }
            16 => {
                let extra = bits.take(2)? as usize;
                let count = if repeat_prev == 0 {
                    3 + extra
                } else {
                    (repeat_prev - 2) * 4 + extra + 3 - repeat_prev
                };
                repeat_prev = if repeat_prev == 0 {
                    3 + extra
                } else {
                    (repeat_prev - 2) * 4 + extra + 3
                };
                for _ in 0..count {
                    if idx >= alphabet {
                        return Err(DecodeError::Invalid);
                    }
                    lens[idx] = prev_nonzero;
                    idx += 1;
                }
                repeat_zero = 0;
            }
            17 => {
                let extra = bits.take(3)? as usize;
                let count = if repeat_zero == 0 {
                    3 + extra
                } else {
                    (repeat_zero - 2) * 8 + extra + 3 - repeat_zero
                };
                repeat_zero = if repeat_zero == 0 {
                    3 + extra
                } else {
                    (repeat_zero - 2) * 8 + extra + 3
                };
                for _ in 0..count {
                    if idx >= alphabet {
                        return Err(DecodeError::Invalid);
                    }
                    lens[idx] = 0;
                    idx += 1;
                }
                repeat_prev = 0;
            }
            _ => return Err(DecodeError::Invalid),
        }
    }
    let mut nz_count = 0usize;
    let mut nz_sym = 0usize;
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            nz_count += 1;
            nz_sym = s;
        }
    }
    if nz_count == 0 {
        return Err(DecodeError::Invalid);
    }
    if nz_count == 1 {
        return Ok(PrefixDecoder::Single(nz_sym as u16));
    }
    let table: Vec<(u16, u8)> = lens.into_iter().map(|l| (0, l)).collect();
    let assigned = assign_canonical_prefix(&table);
    build_prefix_decoder_from_assigned(&assigned, max_bits)
}

fn read_len_code(bits: &mut BitReader<'_>) -> Result<u8, DecodeError> {
    let b2 = bits.take(2)?;
    match b2 {
        0 => Ok(0),
        2 => Ok(3),
        1 => Ok(4),
        3 => {
            let b1 = bits.take(1)?;
            if b1 == 0 {
                Ok(2)
            } else {
                let b1b = bits.take(1)?;
                Ok(if b1b == 0 { 1 } else { 5 })
            }
        }
        _ => unreachable!(),
    }
}

fn assign_canonical_prefix(table: &[(u16, u8)]) -> Vec<(u16, u8)> {
    let mut out = table.to_vec();
    let mut code = 0u32;
    for len in 1..=15u8 {
        for entry in &mut out {
            if entry.1 == len {
                entry.0 = (code as u16).reverse_bits() >> (16 - len);
                code += 1;
            }
        }
        code <<= 1;
    }
    out
}

enum PrefixDecoder {
    Single(u16),
    Table {
        table: Vec<(u16, u8)>,
        max_bits: u8,
    },
}

fn build_prefix_lookup(lens: &[u8], max_bits: u8) -> Result<PrefixDecoder, DecodeError> {
    let raw: Vec<(u16, u8)> = lens.iter().map(|&l| (0, l)).collect();
    let assigned = assign_canonical_prefix(&raw);
    build_prefix_decoder_from_assigned(&assigned, max_bits)
}

fn build_prefix_decoder_from_assigned(
    assigned: &[(u16, u8)],
    max_bits: u8,
) -> Result<PrefixDecoder, DecodeError> {
    let max_l = assigned.iter().map(|&(_, l)| l).max().unwrap_or(0);
    if max_l == 0 {
        return Err(DecodeError::Invalid);
    }
    let width = max_l.min(max_bits);
    let mut table = vec![(0u16, 0u8); 1usize << width];
    for (sym, &(code, len)) in assigned.iter().enumerate() {
        if len == 0 {
            continue;
        }
        if len > width {
            return Err(DecodeError::Unsupported);
        }
        let step = 1usize << len;
        let mut slot = usize::from(code);
        while slot < table.len() {
            table[slot] = (sym as u16, len);
            slot += step;
        }
    }
    Ok(PrefixDecoder::Table {
        table,
        max_bits: width,
    })
}

fn decode_prefix_sym(bits: &mut BitReader<'_>, dec: &PrefixDecoder) -> Result<usize, DecodeError> {
    match dec {
        PrefixDecoder::Single(sym) => Ok(usize::from(*sym)),
        PrefixDecoder::Table { table, max_bits } => {
            let avail = (bits.bytes.len() * 8).saturating_sub(bits.pos);
            let peek_bits = usize::from(*max_bits).min(avail);
            let saved = bits.pos;
            let v = bits.take(peek_bits as u8)? as usize;
            bits.pos = saved;
            let (sym, len) = table[v];
            if len == 0 || usize::from(len) > avail {
                return Err(DecodeError::Invalid);
            }
            bits.pos += usize::from(len);
            Ok(usize::from(sym))
        }
    }
}

#[derive(Clone, Copy)]
struct DecUint {
    split_exp: u8,
    msb: u8,
    lsb: u8,
}

impl DecUint {
    fn read(bits: &mut BitReader<'_>, log_alpha_size: u8) -> Result<Self, DecodeError> {
        let exp_bits = (usize::from(log_alpha_size) + 1).next_power_of_two().ilog2() as u8;
        let split_exp = bits.take(exp_bits)? as u8;
        if split_exp > log_alpha_size {
            return Err(DecodeError::Invalid);
        }
        if split_exp == 0 {
            return Ok(Self { split_exp: 0, msb: 0, lsb: 0 });
        }
        let msb_bits = (usize::from(split_exp) + 1).next_power_of_two().ilog2() as u8;
        let msb = bits.take(msb_bits)? as u8;
        if msb > split_exp {
            return Err(DecodeError::Invalid);
        }
        let rem = split_exp - msb;
        let lsb_bits = if rem == 0 {
            0
        } else {
            (usize::from(rem) + 1).next_power_of_two().ilog2() as u8
        };
        let lsb = if lsb_bits == 0 { 0 } else { bits.take(lsb_bits)? as u8 };
        if lsb > rem {
            return Err(DecodeError::Invalid);
        }
        Ok(Self { split_exp, msb, lsb })
    }

    fn decode(&self, token: u32, bits: &mut BitReader<'_>) -> Result<u32, DecodeError> {
        let split = 1u32 << self.split_exp;
        if token < split {
            return Ok(token);
        }
        let extra_tok = token - split;
        let n = self.split_exp as u32 + (extra_tok >> (self.msb + self.lsb));
        if n >= 31 {
            return Err(DecodeError::Invalid);
        }
        let low = extra_tok & ((1u32 << self.lsb) - 1);
        let high = (extra_tok >> self.lsb) & ((1u32 << self.msb) - 1);
        let extra_bits = n.checked_sub(u32::from(self.msb + self.lsb)).ok_or(DecodeError::Invalid)?;
        let extra = if extra_bits > 0 { bits.take(extra_bits as u8)? } else { 0 };
        let val = (((1u32 << self.msb) | high) << (extra_bits + u32::from(self.lsb)))
            | (extra << self.lsb)
            | low;
        Ok(val)
    }
}

fn read_ans_distribution(bits: &mut BitReader<'_>, alphabet: usize) -> Result<Vec<(u16, u16)>, DecodeError> {
    let mut freqs = vec![0u32; alphabet];
    if bits.take(1)? != 0 {
        let two = bits.take(1)? != 0;
        let s0 = read_varuint(bits)?;
        if s0 >= alphabet {
            return Err(DecodeError::Invalid);
        }
        if !two {
            freqs[s0] = ANS_TOTAL as u32;
        } else {
            let s1 = read_varuint(bits)?;
            if s1 >= alphabet {
                return Err(DecodeError::Invalid);
            }
            let f0 = bits.take(12)?;
            if f0 == 0 || f0 >= ANS_TOTAL as u32 {
                return Err(DecodeError::Invalid);
            }
            freqs[s0] = f0;
            freqs[s1] = ANS_TOTAL as u32 - f0;
        }
        return Ok(ans::slot_symbols(&freqs, alphabet));
    }
    if bits.take(1)? != 0 {
        let n = read_varuint(bits)? + 1;
        if n > alphabet {
            return Err(DecodeError::Invalid);
        }
        let base = (ANS_TOTAL / n) as u32;
        let rem = ANS_TOTAL % n;
        for i in 0..n {
            freqs[i] = base + u32::from(i < rem);
        }
        return Ok(ans::slot_symbols(&freqs, alphabet));
    }

    let mut len = 0u8;
    while len < 3 && bits.take(1)? != 0 {
        len += 1;
    }
    let shift = ((1u8 << len) + bits.take(len)? as u8)
        .checked_sub(1)
        .ok_or(DecodeError::Invalid)?;
    if shift > 13 {
        return Err(DecodeError::Invalid);
    }
    let n = read_varuint(bits)? + 3;
    if n > alphabet {
        return Err(DecodeError::Invalid);
    }

    let mut logs = vec![0u8; n];
    let mut i = 0usize;
    let mut omit_pos = 0usize;
    let mut omit_log = 0u8;
    while i < n {
        let code = decode_log_symbol(bits)?;
        if code == 13 {
            let run = read_varuint(bits)? + 4;
            if i == 0 || i + run > n {
                return Err(DecodeError::Invalid);
            }
            i += run;
        } else {
            logs[i] = code;
            if code > omit_log {
                omit_log = code;
                omit_pos = i;
            }
            i += 1;
        }
    }

    let mut sum = 0u32;
    for idx in 0..n {
        let l = logs[idx];
        if l == 0 || idx == omit_pos {
            continue;
        }
        let f = if l == 1 {
            1
        } else {
            let exp = l - 1;
            let mb = ans::Model::mantissa_bits(exp, shift);
            let m = bits.take(mb)?;
            (1u32 << exp) + (m << (exp - mb))
        };
        freqs[idx] = f;
        sum = sum.checked_add(f).ok_or(DecodeError::Invalid)?;
    }
    if sum >= ANS_TOTAL as u32 {
        return Err(DecodeError::Invalid);
    }
    freqs[omit_pos] = ANS_TOTAL as u32 - sum;
    Ok(ans::slot_symbols(&freqs, alphabet))
}

fn decode_log_symbol(bits: &mut BitReader<'_>) -> Result<u8, DecodeError> {
    let b3 = bits.take(3)?;
    match b3 {
        0 => Ok(10),
        2 => Ok(7),
        4 => Ok(6),
        5 => Ok(8),
        6 => Ok(9),
        3 => {
            let b1 = bits.take(1)?;
            Ok(if b1 == 0 { 3 } else { 1 })
        }
        7 => {
            let b1 = bits.take(1)?;
            Ok(if b1 == 0 { 5 } else { 2 })
        }
        1 => {
            let b1 = bits.take(1)?;
            if b1 == 1 {
                return Ok(4);
            }
            let b1b = bits.take(1)?;
            if b1b == 1 {
                return Ok(0);
            }
            let b1c = bits.take(1)?;
            if b1c == 1 {
                return Ok(11);
            }
            let b1d = bits.take(1)?;
            Ok(if b1d == 0 { 12 } else { 13 })
        }
        _ => unreachable!(),
    }
}

fn read_ma_tree(bits: &mut BitReader<'_>) -> Result<MaTree, DecodeError> {
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported); // LZ77 in MA tree
    }
    let simple_map = bits.take(1)? != 0;
    if !simple_map {
        return Err(DecodeError::Unsupported);
    }
    let map_bits = bits.take(2)? as u8;
    let mut map = [0usize; 6];
    let mut num_clusters = 1usize;
    if map_bits > 0 {
        for slot in &mut map {
            let c = bits.take(map_bits)? as usize;
            *slot = c;
            num_clusters = num_clusters.max(c + 1);
        }
    }
    let use_prefix = bits.take(1)? != 0;
    if !use_prefix {
        return Err(DecodeError::Unsupported);
    }
    let mut uints = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        uints.push(DecUint::read(bits, 15)?);
    }
    let mut alphabets = Vec::with_capacity(num_clusters);
    const MAX_ALPHABET: usize = 4096;
    for _ in 0..num_clusters {
        let alpha = if bits.take(1)? == 0 {
            1
        } else {
            let b = bits.take(4)? as u8;
            (1usize << b) + bits.take(b)? as usize + 1
        };
        if alpha > MAX_ALPHABET {
            return Err(DecodeError::Invalid);
        }
        alphabets.push(alpha);
    }
    let mut decs = Vec::with_capacity(num_clusters);
    for &alpha in &alphabets {
        decs.push(read_prefix_decoder(bits, alpha, 15)?);
    }

    let read_val = |bits: &mut BitReader<'_>, ctx: usize| -> Result<u32, DecodeError> {
        let cl = map[ctx];
        let sym = decode_prefix_sym(bits, &decs[cl])? as u32;
        uints[cl].decode(sym, bits)
    };

    const MAX_TREE_NODES: usize = 4095;
    let mut nodes = Vec::new();
    let mut expected = 1usize;
    let mut leaves = 0usize;
    let mut uses_weighted = false;
    while nodes.len() < expected {
        if expected > MAX_TREE_NODES || nodes.len() >= MAX_TREE_NODES {
            return Err(DecodeError::Invalid);
        }
        let kind = read_val(bits, 1)?;
        if kind == 0 {
            let pred_id = read_val(bits, 2)?;
            let offset = read_val(bits, 3)?;
            let exp = read_val(bits, 4)?;
            let mult = read_val(bits, 5)?;
            if offset != 0 || exp != 0 || mult != 0 {
                return Err(DecodeError::Unsupported);
            }
            let pred = RawPredictor::from_id(pred_id)?;
            if pred == RawPredictor::Weighted {
                uses_weighted = true;
            }
            nodes.push(MaNode::Leaf { pred, ctx: leaves });
            leaves += 1;
        } else {
            let prop = (kind - 1) as u8;
            if prop == 15 {
                uses_weighted = true;
            }
            let thresh = zigzag_decode(read_val(bits, 0)?);
            let high = expected;
            let low = expected + 1;
            expected += 2;
            nodes.push(MaNode::Split { prop, thresh, high, low });
        }
    }
    Ok(MaTree {
        nodes,
        num_leaves: leaves,
        uses_weighted,
    })
}

fn read_modular_rct(bits: &mut BitReader<'_>) -> Result<RctMode, DecodeError> {
    let use_global = bits.take(1)?;
    let wp_default = bits.take(1)?;
    if use_global != 1 || wp_default != 1 {
        return Err(DecodeError::Unsupported);
    }
    let nb = bits.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])?;
    match nb {
        0 => Ok(RctMode::Identity),
        1 => {
            let id = bits.take(2)?;
            match id {
                0 => {
                    let first = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    if first != 0 {
                        return Err(DecodeError::Unsupported);
                    }
                    let kind = bits.u32_dist([(6, 0), (0, 2), (2, 4), (10, 6)])?;
                    match kind {
                        6 => Ok(RctMode::YCoCg),
                        10 => Ok(RctMode::SubtractGreen),
                        _ => Err(DecodeError::Unsupported),
                    }
                }
                2 => {
                    let num_sq = bits.u32_dist([(0, 0), (1, 4), (9, 6), (41, 8)])?;
                    if num_sq != 2 {
                        return Err(DecodeError::Unsupported);
                    }
                    // Step 0: horizontal=1, in_place=1, begin_c=0, num_c=1.
                    let h0 = bits.take(1)?;
                    let ip0 = bits.take(1)?;
                    let bc0 = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    let nc0 = bits.u32_dist([(1, 0), (2, 0), (3, 0), (4, 4)])?;
                    // Step 1: horizontal=0, in_place=1, begin_c=0, num_c=2.
                    let h1 = bits.take(1)?;
                    let ip1 = bits.take(1)?;
                    let bc1 = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    let nc1 = bits.u32_dist([(1, 0), (2, 0), (3, 0), (4, 4)])?;
                    if (h0, ip0, bc0, nc0, h1, ip1, bc1, nc1) != (1, 1, 0, 1, 0, 1, 0, 2) {
                        return Err(DecodeError::Unsupported);
                    }
                    Ok(RctMode::BayerSqueeze)
                }
                _ => Err(DecodeError::Unsupported),
            }
        }
        _ => Err(DecodeError::Unsupported),
    }
}

/// Decode an 8..=16-bit 1-channel or 3-channel lossless JXL Modular bare codestream
/// (produced by [`encode_lossless_u16`]).
pub fn decode_lossless_u16(input: &[u8]) -> Result<RawRaster, DecodeError> {
    let mut bits = BitReader::new(input);
    if bits.take(16)? != 0x0aff {
        return Err(DecodeError::Invalid);
    }
    let small = bits.take(1)? != 0;
    let read_dim = |b: &mut BitReader<'_>| -> Result<usize, DecodeError> {
        if small {
            Ok(8 * (b.take(5)? as usize + 1))
        } else {
            let sel = b.take(2)? as usize;
            Ok(b.take([9, 13, 18, 30][sel])? as usize + 1)
        }
    };
    let height = read_dim(&mut bits)?;
    let ratio = bits.take(3)?;
    if ratio != 0 {
        return Err(DecodeError::Unsupported);
    }
    let width = read_dim(&mut bits)?;
    if width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS {
        return Err(DecodeError::Dimensions);
    }
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0 || bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let bits_per_sample = match bits.take(2)? {
        0 => 8u8,
        1 => 10u8,
        2 => 12u8,
        3 => (bits.take(6)? + 1) as u8,
        _ => unreachable!(),
    };
    if bits_per_sample > 16 {
        return Err(DecodeError::Unsupported);
    }
    let _mod16 = bits.take(1)?;
    if bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let channels = if bits.take(1)? != 0 {
        3usize
    } else {
        if bits.take(1)? != 0 {
            return Err(DecodeError::Unsupported);
        }
        let cs = bits.enumeration()?;
        let _wp = bits.enumeration()?;
        let ch = match cs {
            0 => {
                let _prim = bits.enumeration()?;
                3usize
            }
            1 => 1usize,
            _ => return Err(DecodeError::Unsupported),
        };
        if bits.take(1)? != 0 {
            return Err(DecodeError::Unsupported);
        }
        let _tf = bits.enumeration()?;
        let _ri = bits.enumeration()?;
        ch
    };
    if bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    bits.align()?;

    // Frame header.
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    if bits.u64_var()? != 0 || bits.take(1)? != 0 || bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let group_size = 128usize << bits.take(2)?;
    if bits.take(2)? != 0 || bits.take(1)? != 0 || bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0
        || bits.take(1)? != 0
        || bits.take(2)? != 0
        || bits.take(2)? != 0
        || bits.take(2)? != 0
        || bits.take(1)? != 0
    {
        return Err(DecodeError::Unsupported);
    }
    bits.align()?;

    // TOC.
    let gx_cnt = width.div_ceil(group_size);
    let gy_cnt = height.div_ceil(group_size);
    let num_groups = gx_cnt * gy_cnt;
    let lf_side = 8 * group_size;
    let lf_groups = width.div_ceil(lf_side) * height.div_ceil(lf_side);
    let toc_entries = if num_groups == 1 { 1 } else { num_groups + lf_groups + 2 };
    let mut sizes = Vec::with_capacity(toc_entries);
    for _ in 0..toc_entries {
        let sz = bits.u32_dist([(0, 10), (1024, 14), (17_408, 22), (4_211_712, 30)])? as usize;
        sizes.push(sz);
    }
    bits.align()?;

    let mut rem = bits.remainder();
    let mut sections = Vec::with_capacity(toc_entries);
    for sz in sizes {
        let (sec, tail) = rem.split_at_checked(sz).ok_or(DecodeError::Truncated)?;
        sections.push(sec);
        rem = tail;
    }

    // Parse global section.
    let mut gbits = BitReader::new(sections[0]);
    if gbits.take(1)? != 1 || gbits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    let tree = read_ma_tree(&mut gbits)?;
    if gbits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let mut ctx_map = vec![0usize; tree.num_leaves];
    let mut num_clusters = 1usize;
    if tree.num_leaves > 1 {
        if gbits.take(1)? != 1 {
            return Err(DecodeError::Unsupported);
        }
        let mb = gbits.take(2)? as u8;
        if mb > 0 {
            for slot in &mut ctx_map {
                let cl = gbits.take(mb)? as usize;
                *slot = cl;
                num_clusters = num_clusters.max(cl + 1);
            }
        }
    }
    if gbits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let log_alpha_size = gbits.take(2)? as u8 + 5;
    let alphabet = 1usize << log_alpha_size;
    let mut uints = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        uints.push(DecUint::read(&mut gbits, log_alpha_size)?);
    }
    let mut ans_tables = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        ans_tables.push(read_ans_distribution(&mut gbits, alphabet)?);
    }
    let rct = read_modular_rct(&mut gbits)?;

    // Decode each group.
    let (coded_channels, plane_w, plane_h) = if rct == RctMode::BayerSqueeze {
        if channels != 1 || num_groups != 1 || width % 2 != 0 || height % 2 != 0 {
            return Err(DecodeError::Unsupported);
        }
        (4usize, width / 2, height / 2)
    } else {
        (channels, width, height)
    };
    let plane_len = plane_w
        .checked_mul(plane_h)
        .ok_or(DecodeError::Dimensions)?;
    let mut planes = Vec::with_capacity(coded_channels);
    for _ in 0..coded_channels {
        let mut p = Vec::new();
        p.try_reserve_exact(plane_len)
            .map_err(|_| DecodeError::Dimensions)?;
        p.resize(plane_len, 0i32);
        planes.push(p);
    }
    let group_start_idx = if num_groups == 1 { 0 } else { lf_groups + 2 };
    let ans_freqs: Vec<Vec<u32>> = ans_tables
        .iter()
        .map(|tbl| {
            let mut f = vec![0u32; alphabet];
            for &(sym, _) in tbl {
                f[usize::from(sym)] += 1;
            }
            f
        })
        .collect();

    for g_idx in 0..num_groups {
        let gx = (g_idx % gx_cnt) * group_size;
        let gy = (g_idx / gx_cnt) * group_size;
        let gw = group_size.min(plane_w - gx);
        let gh = group_size.min(plane_h - gy);

        let mut dbits = if num_groups == 1 {
            gbits
        } else {
            let mut b = BitReader::new(sections[group_start_idx + g_idx]);
            let _ = read_modular_rct(&mut b)?;
            b
        };

        let mut state = dbits.take(16)? | (dbits.take(16)? << 16);
        let mut sub_plane = vec![0i32; gw * gh];
        let mut ch0_sub: Vec<i32> = Vec::new();
        let mut ch0_err: Vec<i32> = Vec::new();
        for c in 0..coded_channels {
            let mut wp = tree.uses_weighted.then(|| Weighted32::new(gw));
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let (cv, ce) = if c > 0 && !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub_plane, gw, col, r, c, wp.as_ref(), cv, ce);
                    let (pred, leaf_ctx) = tree.eval(pctx);
                    let cl = ctx_map[leaf_ctx];
                    let table = &ans_tables[cl];
                    let freqs = &ans_freqs[cl];
                    let uint = uints[cl];

                    let slot = (state & ((1 << ANS_PRECISION) - 1)) as usize;
                    let (sym, offset) = table[slot];
                    let freq = freqs[usize::from(sym)];
                    state = (state >> ANS_PRECISION) * freq + u32::from(offset);
                    if state < (1 << 16) {
                        state = (state << 16) | dbits.take(16)?;
                    }
                    let u = uint.decode(u32::from(sym), &mut dbits)?;
                    let delta = zigzag_decode(u);
                    let val = pctx.predict(pred) + delta;
                    sub_plane[at] = val;
                    if let (Some(w), Some(e)) = (&mut wp, est) {
                        w.update(col, val, &e);
                    }
                }
                if let Some(w) = &mut wp {
                    w.end_row();
                }
            }
            if c == 0 && coded_channels > 1 {
                ch0_sub = sub_plane.clone();
                ch0_err = compute_ref_grad_residuals(&sub_plane, gw, gh);
            }
            for r in 0..gh {
                let dst = (gy + r) * plane_w + gx;
                let src = r * gw;
                planes[c][dst..dst + gw].copy_from_slice(&sub_plane[src..src + gw]);
            }
        }
        if state != ANS_SIGNATURE {
            return Err(DecodeError::Invalid);
        }
    }

    // Undo RCT / Squeeze and pack to u16.
    let area = width * height;
    let samples = if rct == RctMode::BayerSqueeze {
        bayer_squeeze_inverse(&planes, width, height)
    } else if channels == 1 {
        planes[0].iter().map(|&v| v as u16).collect()
    } else {
        let mut out = Vec::with_capacity(area * channels);
        for i in 0..area {
            let a = planes[0][i];
            let b = planes[1][i];
            let c = planes[2][i];
            let [r, g, b_out] = match rct {
                RctMode::Identity => [a, b, c],
                RctMode::YCoCg => {
                    let mid = a - (c >> 1);
                    let blue = mid - (b >> 1);
                    [blue + b, mid + c, blue]
                }
                RctMode::SubtractGreen => [c + a, a, b + a],
                RctMode::BayerSqueeze => unreachable!(),
            };
            out.push(r as u16);
            out.push(g as u16);
            out.push(b_out as u16);
        }
        out
    };

    Ok(RawRaster {
        width: width as u32,
        height: height as u32,
        channels: channels as u8,
        bits_per_sample,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_u16_roundtrip_1ch_and_3ch() {
        for (w, h, ch, bps, cfa) in [
            (16usize, 16usize, 3u8, 8u8, false),
            (128, 96, 1, 8, false),
            (128, 96, 1, 12, true),
            (256, 192, 3, 12, false),
            (128, 128, 3, 16, false),
            (256, 256, 1, 14, true),
        ] {
            let mut samples = vec![0u16; w * h * usize::from(ch)];
            let max_v = ((1u32 << bps) - 1) as u16;
            for y in 0..h {
                for x in 0..w {
                    if ch == 1 {
                        // Realistic Bayer-like pattern with distinct R/G/B gains + smooth & noisy halves.
                        let base = if cfa {
                            match (y & 1, x & 1) {
                                (0, 0) => 900,  // R
                                (1, 1) => 700,  // B
                                _ => 1800,      // G
                            }
                        } else {
                            1200
                        };
                        let grad = ((x * 5 + y * 3) as u32) & 0x3ff;
                        let noise = if x > w / 2 {
                            ((x * 131 + y * 97) & 63) as u32
                        } else {
                            ((x * 7 + y * 5) & 3) as u32
                        };
                        samples[y * w + x] = ((base + grad + noise) as u16).min(max_v);
                    } else {
                        let base = ((x * 9 + y * 7) as u32) % u32::from(max_v / 2 + 1);
                        let noise = if x > w / 2 { ((x * 73 + y * 41) & 31) as u32 } else { 0 };
                        let idx = (y * w + x) * 3;
                        samples[idx] = (base + noise).min(u32::from(max_v)) as u16;
                        samples[idx + 1] = (base * 3 / 2 + noise).min(u32::from(max_v)) as u16;
                        samples[idx + 2] = (base / 2 + noise).min(u32::from(max_v)) as u16;
                    }
                }
            }
            let encoded = encode_lossless_u16(&samples, w as u32, h as u32, ch, bps, cfa).unwrap();
            let decoded = decode_lossless_u16(&encoded)
                .unwrap_or_else(|e| panic!("failed w={w} h={h} ch={ch} bps={bps} cfa={cfa}: {e:?}"));
            assert_eq!(decoded.samples, samples);
        }
    }

    #[test]
    fn ma_tree_single_nonzero_predictor_and_many_leaves_roundtrip() {
        // Build a valid BST-ordered 16-leaf binary tree (15 splits + 16 leaves -> fields.len() = 110 >= 64)
        // where EVERY leaf uses the same non-zero predictor (Weighted = 6). This specifically
        // triggers `write_tree`'s 4-context separated prefix code with a single non-zero symbol
        // (`hskip=1, nsym=1, sym=6`) in context 2, and verifies both our decoder and libjxl `djxl`.
        // BFS-ordered thresholds of a balanced BST over [-700, -600, ..., +700] (note high > thresh,
        // low <= thresh, so high child gets the upper half and low child gets the lower half):
        const BST_THRESHS: [i32; 15] = [
            0,
            400, -400,
            600, 200, -200, -600,
            700, 500, 300, 100, -100, -300, -500, -700,
        ];
        let mut nodes = Vec::new();
        for (i, &thresh) in BST_THRESHS.iter().enumerate() {
            nodes.push(MaNode::Split {
                prop: 15,
                thresh,
                high: 2 * i + 1,
                low: 2 * i + 2,
            });
        }
        for leaf in 0..16usize {
            nodes.push(MaNode::Leaf {
                pred: RawPredictor::Weighted,
                ctx: leaf,
            });
        }
        let tree = MaTree {
            nodes,
            num_leaves: 16,
            uses_weighted: true,
        };
        let (fields, _) = tree.to_bfs_fields();
        assert!(fields.len() >= 64);

        let w = 128usize;
        let h = 96usize;
        let samples: Vec<u16> = (0..w * h)
            .map(|i| ((i * 37 + (i / w) * 19) % 16384) as u16)
            .collect();
        let planes = vec![samples.iter().map(|&v| i32::from(v)).collect()];
        let encoded = encode_with_tree(
            &planes,
            w,
            h,
            1,
            w,
            h,
            14,
            RctMode::Identity,
            &tree,
            128,
        );
        let decoded = decode_lossless_u16(&encoded).expect("16-leaf single-predictor tree must decode");
        assert_eq!(decoded.samples, samples);
        assert_djxl_matches(&encoded, &samples, w, h, 1, 14);
    }

    fn assert_djxl_matches(
        jxl: &[u8],
        expected: &[u16],
        w: usize,
        h: usize,
        ch: usize,
        bps: u8,
    ) {
        let Ok(djxl) = std::env::var("TINYIMG_DJXL") else {
            return;
        };
        let tmp_dir = std::env::temp_dir().join(format!(
            "tinyjxl_raw_djxl_{}_{}_{}_{}_{}",
            std::process::id(),
            w,
            h,
            ch,
            bps
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let in_path = tmp_dir.join("in.jxl");
        let ext = if ch == 1 { "pgm" } else { "ppm" };
        let out_path = tmp_dir.join(format!("out.{ext}"));
        std::fs::write(&in_path, jxl).unwrap();
        let status = std::process::Command::new(&djxl)
            .arg(&in_path)
            .arg(&out_path)
            .status()
            .expect("spawn TINYIMG_DJXL");
        assert!(status.success(), "djxl failed on {w}x{h} ch={ch} bps={bps}");
        let pnm = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Parse binary P5/P6 PNM header (magic, width, height, maxval).
        let mut tokens = Vec::new();
        let mut pos = 0usize;
        while tokens.len() < 4 && pos < pnm.len() {
            while pos < pnm.len() && pnm[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < pnm.len() && pnm[pos] == b'#' {
                while pos < pnm.len() && pnm[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            let start = pos;
            while pos < pnm.len() && !pnm[pos].is_ascii_whitespace() {
                pos += 1;
            }
            tokens.push(std::str::from_utf8(&pnm[start..pos]).unwrap().to_string());
            if tokens.len() == 4 {
                pos += 1; // single whitespace delimiter before binary payload
            }
        }
        assert_eq!(tokens[0], if ch == 1 { "P5" } else { "P6" });
        assert_eq!(tokens[1].parse::<usize>().unwrap(), w);
        assert_eq!(tokens[2].parse::<usize>().unwrap(), h);
        let maxval = tokens[3].parse::<u32>().unwrap();
        let payload = &pnm[pos..];
        let mut actual = Vec::with_capacity(w * h * ch);
        if maxval > 255 {
            assert_eq!(payload.len(), w * h * ch * 2);
            for pair in payload.chunks_exact(2) {
                actual.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
        } else {
            assert_eq!(payload.len(), w * h * ch);
            for &b in payload {
                actual.push(u16::from(b));
            }
        }
        assert_eq!(
            actual, expected,
            "djxl output mismatch for {w}x{h} ch={ch} bps={bps}"
        );
    }

    #[test]
    fn raw_u16_matches_external_djxl_when_configured() {
        if std::env::var("TINYIMG_DJXL").is_err() {
            return;
        }
        for (w, h, ch, bps, cfa) in [
            (256usize, 256usize, 1u8, 14u8, true),
            (480, 416, 1, 14, true),
            (256, 192, 3, 12, false),
            (128, 128, 3, 16, false),
            (64, 64, 1, 12, true),
            (18, 10, 1, 14, true),
        ] {
            let max_v = ((1u32 << bps) - 1) as u16;
            let mut samples = vec![0u16; w * h * usize::from(ch)];
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (w as u64);
            for y in 0..h {
                for x in 0..w {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let noise = ((rng >> 48) as u32) & 0x3F;
                    if ch == 1 {
                        let base = if cfa {
                            match (y & 1, x & 1) {
                                (0, 0) => 1200,
                                (1, 1) => 800,
                                _ => 2400,
                            }
                        } else {
                            1500
                        };
                        let grad = ((x * 11 + y * 7) as u32) & 0x7FF;
                        samples[y * w + x] = ((base + grad + noise) as u16).min(max_v);
                    } else {
                        let i = (y * w + x) * 3;
                        let g = (((x * 13 + y * 9) as u32) + noise).min(u32::from(max_v)) as u16;
                        samples[i] = g.saturating_add(120).min(max_v);
                        samples[i + 1] = g;
                        samples[i + 2] = g.saturating_sub(90);
                    }
                }
            }
            let encoded = encode_lossless_u16(&samples, w as u32, h as u32, ch, bps, cfa).unwrap();
            let decoded = decode_lossless_u16(&encoded).unwrap();
            assert_eq!(decoded.samples, samples);
            assert_djxl_matches(&encoded, &samples, w, h, usize::from(ch), bps);
        }
        // Constant tiles (all 0 and all 1000)
        for fill in [0u16, 1000u16, 65535u16] {
            let samples = vec![fill; 64 * 64];
            let encoded = encode_lossless_u16(&samples, 64, 64, 1, 16, true).unwrap();
            let decoded = decode_lossless_u16(&encoded).unwrap();
            assert_eq!(decoded.samples, samples);
            assert_djxl_matches(&encoded, &samples, 64, 64, 1, 16);
        }

        // Explicitly force cross-channel properties `18` (|ch0_err| on c=1) and `22` (|ch0_err| on c=2)
        // on a 3-channel 12-bit YCoCg image and verify both internal decode and libjxl `djxl`.
        let (w, h) = (96usize, 64usize);
        let mut rgb12 = vec![0u16; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let edge = if x > w / 2 { 2400 } else { 600 };
                let i = (y * w + x) * 3;
                rgb12[i] = (edge + ((x * 7 + y * 5) & 127)) as u16;
                rgb12[i + 1] = (edge + 200 + ((x * 3 + y * 11) & 127)) as u16;
                rgb12[i + 2] = (edge.saturating_sub(150) + ((x * 5 + y * 9) & 127)) as u16;
            }
        }
        let planes = transform_planes(&rgb12, w, h, 3, RctMode::YCoCg);
        let xch_tree = MaTree {
            nodes: vec![
                MaNode::Split { prop: 0, thresh: 0, high: 1, low: 2 },
                MaNode::Split { prop: 0, thresh: 1, high: 3, low: 4 },
                MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 0 }, // c=0
                MaNode::Split { prop: 22, thresh: 32, high: 5, low: 6 }, // c=2 splits on |ch0_err|
                MaNode::Split { prop: 18, thresh: 32, high: 7, low: 8 }, // c=1 splits on |ch0_err|
                MaNode::Leaf { pred: RawPredictor::Gradient, ctx: 1 },
                MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 2 },
                MaNode::Leaf { pred: RawPredictor::Gradient, ctx: 3 },
                MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 4 },
            ],
            num_leaves: 5,
            uses_weighted: true,
        };
        let enc_xch = encode_with_tree(&planes, w, h, 3, w, h, 12, RctMode::YCoCg, &xch_tree, 128);
        let dec_xch = decode_lossless_u16(&enc_xch).unwrap();
        assert_eq!(dec_xch.samples, rgb12);
        assert_djxl_matches(&enc_xch, &rgb12, w, h, 3, 12);
    }
}
