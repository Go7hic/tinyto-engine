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


mod decode;
mod encode;
mod ma_tree;
#[cfg(test)]
mod tests;

pub use decode::decode_lossless_u16;
use encode::*;
pub use encode::encode_lossless_u16;
use ma_tree::*;
