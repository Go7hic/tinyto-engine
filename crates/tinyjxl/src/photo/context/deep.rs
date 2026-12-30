//! Best-first multi-predictor MA tree trainer for continuous-tone Modular coding.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::*;

const DEEP_PROPS: usize = 19;
const DEEP_BUCKETS: usize = 32;
const DEEP_CUTOFFS: usize = DEEP_BUCKETS - 1;
const DEEP_PRED_COUNT: usize = 8;
const DEEP_PREDICTORS: [Predictor; DEEP_PRED_COUNT] = [
    Predictor::Weighted,
    Predictor::Gradient,
    Predictor::Average4,
    Predictor::Average,
    Predictor::Select,
    Predictor::TopRight,
    Predictor::Left,
    Predictor::Top,
];

fn active_props(channel: usize) -> usize {
    match channel {
        0 => 15,
        1 => 17,
        2 => 19,
        _ => 15,
    }
}

fn property_code(channel: usize, prop: usize) -> u16 {
    match prop {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 5,
        5 => 6,
        6 => 7,
        7 => 8,
        8 => 9,
        9 => 10,
        10 => 11,
        11 => 12,
        12 => 13,
        13 => 14,
        14 => 15,
        15 => {
            if channel == 1 {
                18
            } else {
                22
            }
        }
        16 => {
            if channel == 1 {
                19
            } else {
                23
            }
        }
        17 => 18,
        18 => 19,
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
enum DeepBranch {
    Leaf {
        predictor: Predictor,
        offset: i16,
        context: usize,
    },
    Split {
        property: usize,
        threshold: i16,
        high: usize,
        low: usize,
    },
}

#[derive(Clone, Copy)]
struct DeepSample {
    buckets: [u8; DEEP_PROPS],
    deltas: [i16; DEEP_PRED_COUNT],
    symbols: [u8; DEEP_PRED_COUNT],
    extra: [u8; DEEP_PRED_COUNT],
}

#[derive(Clone, Copy, Default)]
struct DeepCounts {
    symbols: [u32; TOKENS],
    extra: u32,
    total: u32,
}

impl DeepCounts {
    #[inline(always)]
    fn add(&mut self, sym: u8, extra: u8) {
        self.symbols[sym as usize] += 1;
        self.extra += u32::from(extra);
        self.total += 1;
    }

    #[inline(always)]
    fn merge(&mut self, other: &Self, symbols: usize) {
        for (a, &b) in self.symbols[..symbols].iter_mut().zip(&other.symbols) {
            *a += b;
        }
        self.extra += other.extra;
        self.total += other.total;
    }

    #[inline(always)]
    fn subtract(&mut self, other: &Self, symbols: usize) {
        for (a, &b) in self.symbols[..symbols].iter_mut().zip(&other.symbols) {
            *a -= b;
        }
        self.extra -= other.extra;
        self.total -= other.total;
    }

    #[inline(always)]
    fn cost(&self, n_log_n: &[f64], symbols: usize) -> f64 {
        n_log_n[self.total as usize]
            - self.symbols[..symbols]
                .iter()
                .map(|&n| n_log_n[n as usize])
                .sum::<f64>()
            + f64::from(self.extra)
    }
}

struct SplitChoice {
    gain: f64,
    property: usize,
    cutoff: usize,
    low_pred: usize,
    high_pred: usize,
}

struct HeapItem {
    gain: f64,
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
    property: usize,
    cutoff: usize,
    low_pred: usize,
    high_pred: usize,
    hist: Vec<[DeepCounts; DEEP_PRED_COUNT]>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.node.cmp(&self.node))
    }
}

struct DeepTrainer<'a> {
    samples: Vec<DeepSample>,
    thresholds: [[i16; DEEP_CUTOFFS]; DEEP_PROPS],
    n_log_n: &'a [f64],
    props: usize,
    tree: Vec<DeepBranch>,
    leaf_ranges: Vec<(usize, usize, usize, usize)>, // (node_idx, start, end, pred_idx)
    max_depth: usize,
    min_samples: usize,
    min_leaf: usize,
    split_cost: f64,
    pool: Vec<Vec<[DeepCounts; DEEP_PRED_COUNT]>>,
}

impl<'a> DeepTrainer<'a> {
    fn build_histogram(&mut self, start: usize, end: usize) -> Vec<[DeepCounts; DEEP_PRED_COUNT]> {
        let props = self.props;
        let mut hist = self
            .pool
            .pop()
            .unwrap_or_else(|| vec![[DeepCounts::default(); DEEP_PRED_COUNT]; props * DEEP_BUCKETS]);
        hist.fill([DeepCounts::default(); DEEP_PRED_COUNT]);
        for sample in &self.samples[start..end] {
            for p in 0..props {
                let row = &mut hist[p * DEEP_BUCKETS + sample.buckets[p] as usize];
                for pred in 0..DEEP_PRED_COUNT {
                    row[pred].add(sample.symbols[pred], sample.extra[pred]);
                }
            }
        }
        hist
    }

    fn best_split(
        &self,
        hist: &[[DeepCounts; DEEP_PRED_COUNT]],
        len: usize,
    ) -> (usize, Option<SplitChoice>) {
        let mut totals = [DeepCounts::default(); DEEP_PRED_COUNT];
        for bucket in &hist[..DEEP_BUCKETS] {
            for (t, b) in totals.iter_mut().zip(bucket) {
                t.merge(b, TOKENS);
            }
        }
        let symbols = totals
            .iter()
            .filter_map(|c| c.symbols.iter().rposition(|&n| n != 0))
            .max()
            .map_or(1, |last| last + 1);
        let (best_pred, leaf_cost) = (0..DEEP_PRED_COUNT)
            .map(|pred| (pred, totals[pred].cost(self.n_log_n, symbols)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if len < self.min_samples {
            return (best_pred, None);
        }
        let mut best_gain = self.split_cost;
        let mut choice = None;
        for prop in 0..self.props {
            let base = prop * DEEP_BUCKETS;
            let mut low = [DeepCounts::default(); DEEP_PRED_COUNT];
            let mut high = totals;
            let mut lower = 0usize;
            for cutoff in 0..DEEP_CUTOFFS {
                let bucket = &hist[base + cutoff];
                if bucket[0].total == 0 {
                    continue;
                }
                lower += bucket[0].total as usize;
                let upper = len - lower;
                for pred in 0..DEEP_PRED_COUNT {
                    low[pred].merge(&bucket[pred], symbols);
                    high[pred].subtract(&bucket[pred], symbols);
                }
                if lower < self.min_leaf || upper < self.min_leaf {
                    continue;
                }
                let (lp, low_bits) = (0..DEEP_PRED_COUNT)
                    .map(|p| (p, low[p].cost(self.n_log_n, symbols)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                let (hp, high_bits) = (0..DEEP_PRED_COUNT)
                    .map(|p| (p, high[p].cost(self.n_log_n, symbols)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                let gain = leaf_cost - (low_bits + high_bits);
                if gain > best_gain {
                    best_gain = gain;
                    choice = Some(SplitChoice {
                        gain,
                        property: prop,
                        cutoff,
                        low_pred: lp,
                        high_pred: hp,
                    });
                }
            }
        }
        (best_pred, choice)
    }

    fn grow_best_first(&mut self, max_leaves: usize, offset_gain_min: f64) {
        let len = self.samples.len();
        if len == 0 {
            self.tree.push(DeepBranch::Leaf {
                predictor: Predictor::Gradient,
                offset: 0,
                context: 0,
            });
            return;
        }
        let root_hist = self.build_histogram(0, len);
        let (root_pred, root_choice) = self.best_split(&root_hist, len);
        self.tree.push(DeepBranch::Leaf {
            predictor: DEEP_PREDICTORS[root_pred],
            offset: 0,
            context: 0,
        });
        let mut heap = BinaryHeap::new();
        let mut leaf_ranges: Vec<Option<(usize, usize, usize)>> = vec![Some((0, len, root_pred))];
        if let Some(ch) = root_choice {
            heap.push(HeapItem {
                gain: ch.gain,
                node: 0,
                start: 0,
                end: len,
                depth: 0,
                property: ch.property,
                cutoff: ch.cutoff,
                low_pred: ch.low_pred,
                high_pred: ch.high_pred,
                hist: root_hist,
            });
        } else {
            self.pool.push(root_hist);
        }
        let mut leaves = 1usize;
        while leaves < max_leaves {
            let Some(mut item) = heap.pop() else {
                break;
            };
            let mut mid = item.start;
            for i in item.start..item.end {
                if self.samples[i].buckets[item.property] as usize <= item.cutoff {
                    self.samples.swap(i, mid);
                    mid += 1;
                }
            }
            let left_len = mid - item.start;
            let right_len = item.end - mid;
            if left_len < self.min_leaf || right_len < self.min_leaf {
                self.pool.push(item.hist);
                continue;
            }
            let low_node = self.tree.len();
            self.tree.push(DeepBranch::Leaf {
                predictor: DEEP_PREDICTORS[item.low_pred],
                offset: 0,
                context: 0,
            });
            let high_node = self.tree.len();
            self.tree.push(DeepBranch::Leaf {
                predictor: DEEP_PREDICTORS[item.high_pred],
                offset: 0,
                context: 0,
            });
            self.tree[item.node] = DeepBranch::Split {
                property: item.property,
                threshold: self.thresholds[item.property][item.cutoff],
                low: low_node,
                high: high_node,
            };
            leaf_ranges[item.node] = None;
            leaf_ranges.push(Some((item.start, mid, item.low_pred)));
            leaf_ranges.push(Some((mid, item.end, item.high_pred)));
            leaves += 1;

            let next_depth = item.depth + 1;
            let can_left = next_depth < self.max_depth && left_len >= self.min_samples;
            let can_right = next_depth < self.max_depth && right_len >= self.min_samples;
            if can_left && can_right {
                // Parent-minus-smaller trick: scan only the smaller child.
                let (small_hist, large_hist, left_is_small) = if left_len <= right_len {
                    let s = self.build_histogram(item.start, mid);
                    for (tot, rem) in item.hist.iter_mut().zip(&s) {
                        for (t, r) in tot.iter_mut().zip(rem) {
                            t.subtract(r, TOKENS);
                        }
                    }
                    (s, item.hist, true)
                } else {
                    let s = self.build_histogram(mid, item.end);
                    for (tot, rem) in item.hist.iter_mut().zip(&s) {
                        for (t, r) in tot.iter_mut().zip(rem) {
                            t.subtract(r, TOKENS);
                        }
                    }
                    (s, item.hist, false)
                };
                let (lh, rh) = if left_is_small {
                    (small_hist, large_hist)
                } else {
                    (large_hist, small_hist)
                };
                let (_, lc) = self.best_split(&lh, left_len);
                if let Some(ch) = lc {
                    heap.push(HeapItem {
                        gain: ch.gain,
                        node: low_node,
                        start: item.start,
                        end: mid,
                        depth: next_depth,
                        property: ch.property,
                        cutoff: ch.cutoff,
                        low_pred: ch.low_pred,
                        high_pred: ch.high_pred,
                        hist: lh,
                    });
                } else {
                    self.pool.push(lh);
                }
                let (_, rc) = self.best_split(&rh, right_len);
                if let Some(ch) = rc {
                    heap.push(HeapItem {
                        gain: ch.gain,
                        node: high_node,
                        start: mid,
                        end: item.end,
                        depth: next_depth,
                        property: ch.property,
                        cutoff: ch.cutoff,
                        low_pred: ch.low_pred,
                        high_pred: ch.high_pred,
                        hist: rh,
                    });
                } else {
                    self.pool.push(rh);
                }
            } else {
                self.pool.push(item.hist);
                if can_left {
                    let lh = self.build_histogram(item.start, mid);
                    let (_, lc) = self.best_split(&lh, left_len);
                    if let Some(ch) = lc {
                        heap.push(HeapItem {
                            gain: ch.gain,
                            node: low_node,
                            start: item.start,
                            end: mid,
                            depth: next_depth,
                            property: ch.property,
                            cutoff: ch.cutoff,
                            low_pred: ch.low_pred,
                            high_pred: ch.high_pred,
                            hist: lh,
                        });
                    } else {
                        self.pool.push(lh);
                    }
                }
                if can_right {
                    let rh = self.build_histogram(mid, item.end);
                    let (_, rc) = self.best_split(&rh, right_len);
                    if let Some(ch) = rc {
                        heap.push(HeapItem {
                            gain: ch.gain,
                            node: high_node,
                            start: mid,
                            end: item.end,
                            depth: next_depth,
                            property: ch.property,
                            cutoff: ch.cutoff,
                            low_pred: ch.low_pred,
                            high_pred: ch.high_pred,
                            hist: rh,
                        });
                    } else {
                        self.pool.push(rh);
                    }
                }
            }
        }
        // Assign sequential leaf contexts and optimize per-leaf signed offsets.
        let mut ctx = 0usize;
        for (node_idx, slot) in leaf_ranges.into_iter().enumerate() {
            if let Some((start, end, pred_idx)) = slot {
                self.leaf_ranges.push((node_idx, start, end, pred_idx));
                let offset = self.optimize_offset(start, end, pred_idx, offset_gain_min);
                if let DeepBranch::Leaf {
                    context,
                    offset: leaf_off,
                    ..
                } = &mut self.tree[node_idx]
                {
                    *context = ctx;
                    *leaf_off = offset;
                    ctx += 1;
                }
            }
        }
    }

    fn optimize_offset(
        &self,
        start: usize,
        end: usize,
        pred_idx: usize,
        min_gain: f64,
    ) -> i16 {
        let len = end - start;
        if len < 32 {
            return 0;
        }
        let mut sum = 0i64;
        for s in &self.samples[start..end] {
            sum += i64::from(s.deltas[pred_idx]);
        }
        let mean = ((sum as f64) / (len as f64)).round().clamp(-32.0, 32.0) as i16;
        if mean == 0 {
            // Still check ±1 in case median differs from mean.
            let mut pos = 0usize;
            let mut neg = 0usize;
            for s in &self.samples[start..end] {
                let d = s.deltas[pred_idx];
                if d > 0 {
                    pos += 1;
                } else if d < 0 {
                    neg += 1;
                }
            }
            if pos.abs_diff(neg) * 4 < len {
                return 0;
            }
        }
        let eval = |off: i16| -> f64 {
            let mut counts = [0u32; TOKENS];
            let mut extra = 0u32;
            for s in &self.samples[start..end] {
                let d = s.deltas[pred_idx] - off;
                let z = ((d << 1) ^ (d >> 15)) as u16 as usize;
                let (sym, _, width) = UINT.token(z);
                counts[sym] += 1;
                extra += u32::from(width);
            }
            self.n_log_n[len]
                - counts
                    .iter()
                    .map(|&n| self.n_log_n[n as usize])
                    .sum::<f64>()
                + f64::from(extra)
        };
        let base_cost = eval(0);
        let mut best_off = 0i16;
        let mut best_cost = base_cost - min_gain;
        for delta in -2..=2 {
            let cand = (mean + delta).clamp(-32, 32);
            if cand == 0 {
                continue;
            }
            let c = eval(cand);
            if c < best_cost {
                best_cost = c;
                best_off = cand;
            }
        }
        best_off
    }
}

fn build_thresholds(
    raw_props: &[[i16; DEEP_PROPS]],
    props: usize,
    size: usize,
    first_stream: i16,
    groups: usize,
) -> [[i16; DEEP_CUTOFFS]; DEEP_PROPS] {
    let mut out = [[i16::MAX; DEEP_CUTOFFS]; DEEP_PROPS];
    let step = (raw_props.len() / 4096).max(1);
    let mut vals = Vec::with_capacity((raw_props.len() / step) + 1);
    for p in 0..props {
        let mut cuts: Vec<i16> = match p {
            0 => {
                if groups <= 1 {
                    vec![first_stream]
                } else {
                    (0..DEEP_CUTOFFS)
                        .map(|i| {
                            first_stream
                                + ((i + 1) * groups / DEEP_BUCKETS).saturating_sub(1) as i16
                        })
                        .collect()
                }
            }
            1 | 2 => (0..DEEP_CUTOFFS)
                .map(|i| (((i + 1) * size / DEEP_BUCKETS).saturating_sub(1)) as i16)
                .collect(),
            3 | 4 | 15 | 17 => vec![0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128],
            14 => vec![
                -129, -65, -33, -17, -9, -5, -3, -1, 0, 2, 4, 8, 16, 32, 64, 128,
            ],
            _ => vec![-33, -17, -9, -5, -3, -2, -1, 0, 1, 2, 4, 8, 16, 32],
        };
        if p >= 3 && !raw_props.is_empty() {
            vals.clear();
            for row in raw_props.iter().step_by(step) {
                vals.push(row[p]);
            }
            vals.sort_unstable();
            let slots = DEEP_CUTOFFS.saturating_sub(cuts.len()).max(16);
            for i in 1..=slots {
                let idx = (i * vals.len() / (slots + 1)).min(vals.len() - 1);
                cuts.push(vals[idx]);
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        if cuts.len() > DEEP_CUTOFFS {
            let mut sub = Vec::with_capacity(DEEP_CUTOFFS);
            for i in 0..DEEP_CUTOFFS {
                sub.push(cuts[i * (cuts.len() - 1) / (DEEP_CUTOFFS - 1)]);
            }
            cuts = sub;
        }
        for (dst, &v) in out[p].iter_mut().zip(&cuts) {
            *dst = v;
        }
    }
    out
}

enum BucketMap {
    Lut { lo: i16, hi: i16, table: Vec<u8> },
    Search,
}

fn bucket_maps(
    thresholds: &[[i16; DEEP_CUTOFFS]; DEEP_PROPS],
    props: usize,
) -> [BucketMap; DEEP_PROPS] {
    std::array::from_fn(|p| {
        if p >= props {
            return BucketMap::Search;
        }
        let lo = thresholds[p][0].saturating_sub(1);
        let hi = thresholds[p]
            .iter()
            .copied()
            .rfind(|&t| t != i16::MAX)
            .unwrap_or(lo)
            .saturating_add(1);
        let span = i32::from(hi) - i32::from(lo);
        if (0..=1024).contains(&span) {
            let table = (0..=span as usize)
                .map(|i| {
                    let v = (i32::from(lo) + i as i32) as i16;
                    thresholds[p].partition_point(|&t| v > t) as u8
                })
                .collect();
            BucketMap::Lut { lo, hi, table }
        } else {
            BucketMap::Search
        }
    })
}

#[derive(Clone, Copy)]
struct DeepLookup {
    threshold: i16,
    property: u8,
    child: u16,
    predictor: u8,
    offset: i16,
    context: u16,
}

fn compile_deep(
    tree: &[DeepBranch],
    index: usize,
    stream: i16,
    lookup: &mut Vec<DeepLookup>,
    at: usize,
) -> bool {
    match tree[index] {
        DeepBranch::Leaf {
            predictor,
            offset,
            context,
        } => {
            lookup[at] = DeepLookup {
                threshold: 0,
                property: LEAF,
                child: 0,
                predictor: predictor as u8,
                offset,
                context: context as u16,
            };
            predictor == Predictor::Weighted
        }
        DeepBranch::Split {
            property,
            threshold,
            high,
            low,
        } => {
            if property == 0 {
                let chosen = if stream > threshold { high } else { low };
                return compile_deep(tree, chosen, stream, lookup, at);
            }
            let child = lookup.len();
            lookup.resize(child + 2, lookup[at]);
            lookup[at] = DeepLookup {
                threshold,
                property: property as u8,
                child: child as u16,
                predictor: 0,
                offset: 0,
                context: 0,
            };
            let low_w = compile_deep(tree, low, stream, lookup, child);
            let high_w = compile_deep(tree, high, stream, lookup, child + 1);
            property == 14 || low_w || high_w
        }
    }
}

#[derive(Default)]
struct DeepScanBuffers {
    lookup: Vec<DeepLookup>,
    residuals: Vec<u32>,
    ref0: Vec<i16>,
    ref1: Vec<i16>,
}

fn scan_deep(
    tree: &[DeepBranch],
    plane: &[i16],
    width: usize,
    stream: i16,
    ch0: Option<&[i16]>,
    ch1: Option<&[i16]>,
    buffers: &mut DeepScanBuffers,
) {
    buffers.residuals.clear();
    buffers.residuals.reserve(plane.len());
    buffers.lookup.clear();
    buffers.lookup.push(DeepLookup {
        threshold: 0,
        property: LEAF,
        child: 0,
        predictor: 0,
        offset: 0,
        context: 0,
    });
    let weighted = compile_deep(tree, 0, stream, &mut buffers.lookup, 0);
    let mut used_mask = 0u32;
    let mut pred_mask = 0u16;
    for node in &buffers.lookup {
        if node.property != LEAF {
            used_mask |= 1u32 << node.property;
        } else {
            pred_mask |= 1u16 << node.predictor;
        }
    }
    let need_ref0 = (used_mask & ((1 << 15) | (1 << 16))) != 0;
    let need_ref1 = (used_mask & ((1 << 17) | (1 << 18))) != 0;
    if need_ref0 && buffers.ref0.is_empty() {
        fill_reference_residuals(ch0.expect("ch0 required"), width, &mut buffers.ref0);
    }
    if need_ref1 && buffers.ref1.is_empty() {
        fill_reference_residuals(ch1.expect("ch1 required"), width, &mut buffers.ref1);
    }
    let ref0 = need_ref0.then_some(buffers.ref0.as_slice());
    let ref1 = need_ref1.then_some(buffers.ref1.as_slice());
    if weighted {
        scan_deep_rows::<true>(
            &buffers.lookup,
            used_mask,
            pred_mask,
            plane,
            width,
            ref0,
            ref1,
            &mut buffers.residuals,
        );
    } else {
        scan_deep_rows::<false>(
            &buffers.lookup,
            used_mask,
            pred_mask,
            plane,
            width,
            ref0,
            ref1,
            &mut buffers.residuals,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_deep_rows<const WEIGHTED: bool>(
    lookup: &[DeepLookup],
    used_mask: u32,
    pred_mask: u16,
    plane: &[i16],
    width: usize,
    ref0: Option<&[i16]>,
    ref1: Option<&[i16]>,
    residuals: &mut Vec<u32>,
) {
    let mut weighted = WEIGHTED.then(|| super::super::super::weighted::Predictor::new(width));
    if used_mask == 0 {
        let leaf = lookup[0];
        let ctx_bits = u32::from(leaf.context) << CONTEXT_SHIFT;
        let off = leaf.offset;
        for (y, row) in plane.chunks_exact(width).enumerate() {
            let prior = &plane[y.saturating_sub(1) * width..][..width];
            let prior2 = &plane[y.saturating_sub(2) * width..][..width];
            let mut left = if y == 0 { 0 } else { prior[0] };
            let mut left_left = left;
            let mut diagonal = left;
            for (x, &value) in row.iter().enumerate() {
                let top = if y == 0 { left } else { prior[x] };
                let pred = match leaf.predictor {
                    6 => {
                        let tr = if y > 0 && x + 1 < width {
                            prior[x + 1]
                        } else {
                            top
                        };
                        weighted
                            .as_mut()
                            .unwrap()
                            .predict(x, value, left, top, tr)
                            .0
                    }
                    5 => (left + top - diagonal).clamp(left.min(top), left.max(top)),
                    1 => left,
                    2 => top,
                    3 => (left + top) / 2,
                    4 => {
                        if top.abs_diff(diagonal) < left.abs_diff(diagonal) {
                            left
                        } else {
                            top
                        }
                    }
                    7 => {
                        if y > 0 && x + 1 < width {
                            prior[x + 1]
                        } else {
                            top
                        }
                    }
                    13 => {
                        let tr = if y > 0 && x + 1 < width {
                            prior[x + 1]
                        } else {
                            top
                        };
                        let fr = if y > 0 && x + 2 < width {
                            prior[x + 2]
                        } else {
                            tr
                        };
                        let tt = if y > 1 { prior2[x] } else { top };
                        let ww = if x > 1 { left_left } else { left };
                        ((6 * i32::from(top) - 2 * i32::from(tt)
                            + 7 * i32::from(left)
                            + i32::from(ww)
                            + i32::from(fr)
                            + 3 * i32::from(tr)
                            + 8)
                            / 16) as i16
                    }
                    _ => unreachable!(),
                };
                let d = value - pred - off;
                let z = ((d << 1) ^ (d >> 15)) as u16;
                residuals.push(u32::from(z) | ctx_bits);
                left_left = left;
                left = value;
                diagonal = if y == 0 { left } else { top };
            }
            if let Some(wp) = &mut weighted {
                wp.end_row();
            }
        }
        return;
    }

    let need_avg4 = (pred_mask & (1 << 13)) != 0;
    let need_top_right =
        WEIGHTED || need_avg4 || (pred_mask & (1 << 7)) != 0 || (used_mask & (1 << 11)) != 0;
    let need_prev = (used_mask & (1 << 7)) != 0;
    let need_grad = need_prev || (used_mask & (1 << 8)) != 0 || (pred_mask & (1 << 5)) != 0;
    let need_left_left = need_avg4 || (used_mask & (1 << 13)) != 0;

    for (y, row) in plane.chunks_exact(width).enumerate() {
        let prior = &plane[y.saturating_sub(1) * width..][..width];
        let prior2 = &plane[y.saturating_sub(2) * width..][..width];
        let r0_row = ref0.map(|r| &r[y * width..][..width]);
        let r1_row = ref1.map(|r| &r[y * width..][..width]);
        let row_y = y as i16;
        let has_prior2 = y > 1;
        let mut left = if y == 0 { 0 } else { prior[0] };
        let mut left_left = left;
        let mut diagonal = left;
        let mut prev_grad = 0i16;
        for (x, &value) in row.iter().enumerate() {
            let top = if y == 0 { left } else { prior[x] };
            let top_right = if need_top_right {
                if y > 0 && x + 1 < width {
                    prior[x + 1]
                } else {
                    top
                }
            } else {
                0
            };
            let (wp_pred, wp_err) = if let Some(wp) = &mut weighted {
                wp.predict(x, value, left, top, top_right)
            } else {
                (0, 0)
            };
            let gradient = if need_grad { left + top - diagonal } else { 0 };
            let mut node = lookup[0];
            while node.property != LEAF {
                let prop = match node.property {
                    1 => row_y,
                    2 => x as i16,
                    3 => top.abs(),
                    4 => left.abs(),
                    5 => top,
                    6 => left,
                    7 => left - prev_grad,
                    8 => gradient,
                    9 => left - diagonal,
                    10 => diagonal - top,
                    11 => top - top_right,
                    12 => {
                        if has_prior2 {
                            top - prior2[x]
                        } else {
                            0
                        }
                    }
                    13 => {
                        if x > 1 {
                            left - left_left
                        } else {
                            0
                        }
                    }
                    14 => wp_err,
                    15 => r0_row.map_or(0, |r| r[x].abs()),
                    16 => r0_row.map_or(0, |r| r[x]),
                    17 => r1_row.map_or(0, |r| r[x].abs()),
                    18 => r1_row.map_or(0, |r| r[x]),
                    _ => 0,
                };
                node = lookup[node.child as usize + usize::from(prop > node.threshold)];
            }
            let pred = match node.predictor {
                6 => wp_pred,
                5 => gradient.clamp(left.min(top), left.max(top)),
                1 => left,
                2 => top,
                3 => (left + top) / 2,
                4 => {
                    if top.abs_diff(diagonal) < left.abs_diff(diagonal) {
                        left
                    } else {
                        top
                    }
                }
                7 => top_right,
                13 => {
                    let fr = if y > 0 && x + 2 < width {
                        prior[x + 2]
                    } else {
                        top_right
                    };
                    let tt = if has_prior2 { prior2[x] } else { top };
                    let ww = if x > 1 { left_left } else { left };
                    ((6 * i32::from(top) - 2 * i32::from(tt)
                        + 7 * i32::from(left)
                        + i32::from(ww)
                        + i32::from(fr)
                        + 3 * i32::from(top_right)
                        + 8)
                        / 16) as i16
                }
                _ => unreachable!(),
            };
            let d = value - pred - node.offset;
            let z = ((d << 1) ^ (d >> 15)) as u16;
            residuals.push(u32::from(z) | (u32::from(node.context) << CONTEXT_SHIFT));
            if need_prev {
                prev_grad = gradient;
            }
            if need_left_left {
                left_left = left;
            }
            left = value;
            diagonal = if y == 0 { left } else { top };
        }
        if let Some(wp) = &mut weighted {
            wp.end_row();
        }
    }
}

fn prune_redundant_splits(tree: &mut [DeepBranch], index: usize, remap: &[usize]) {
    if let DeepBranch::Split { low, high, .. } = tree[index] {
        prune_redundant_splits(tree, low, remap);
        prune_redundant_splits(tree, high, remap);
        if let (
            DeepBranch::Leaf {
                predictor: p1,
                offset: o1,
                context: c1,
            },
            DeepBranch::Leaf {
                predictor: p2,
                offset: o2,
                context: c2,
            },
        ) = (tree[low], tree[high])
        {
            if p1 == p2 && o1 == o2 && remap[c1] == remap[c2] {
                tree[index] = tree[low];
            }
        }
    }
}

fn write_deep_contexts(trees: &[Vec<DeepBranch>], out: &mut BitWriter) -> Vec<usize> {
    enum Node {
        Channels(usize, usize),
        Context(usize, usize),
    }
    let mut nodes = vec![Node::Channels(0, trees.len())];
    let mut fields = Vec::new();
    let mut map = Vec::new();
    let mut i = 0;
    while i < nodes.len() {
        let (channel, index) = match nodes[i] {
            Node::Channels(lo, hi) if hi - lo > 1 => {
                let mid = (lo + hi) / 2;
                fields.extend([1, (2 * (mid - 1)) as u16]);
                nodes.extend([Node::Channels(mid, hi), Node::Channels(lo, mid)]);
                i += 1;
                continue;
            }
            Node::Channels(channel, _) => (channel, 0),
            Node::Context(channel, index) => (channel, index),
        };
        match trees[channel][index] {
            DeepBranch::Leaf {
                predictor,
                offset,
                context,
            } => {
                let off_u = ((offset << 1) ^ (offset >> 15)) as u16;
                fields.extend([0, predictor as u16, off_u, 0, 0]);
                map.push(context);
            }
            DeepBranch::Split {
                property,
                threshold,
                high,
                low,
            } => {
                fields.extend([
                    1 + property_code(channel, property),
                    ((threshold << 1) ^ (threshold >> 15)) as u16,
                ]);
                nodes.extend([Node::Context(channel, high), Node::Context(channel, low)]);
            }
        }
        i += 1;
    }
    write_tree(&fields, out);
    map
}

fn train_deep(image: &Image<'_>, transform: Transform, size: usize) -> (Vec<Vec<DeepBranch>>, usize) {
    let groups: Vec<_> = image.groups(size).collect();
    let first_stream = first_stream(image, size);
    let total_pixels = image.width * image.height;
    let target_samples = 200_000usize;
    let use_full_groups = total_pixels <= 1_600_000;
    let stride = if use_full_groups {
        (total_pixels / target_samples).max(1)
    } else {
        1
    };

    // Collect raw samples for all channels together in one pass over groups.
    let mut raw_props: Vec<Vec<[i16; DEEP_PROPS]>> = (0..image.channels)
        .map(|_| Vec::with_capacity(target_samples.min(total_pixels) + 1024))
        .collect();
    let mut raw_deltas: Vec<Vec<[i16; DEEP_PRED_COUNT]>> = (0..image.channels)
        .map(|_| Vec::with_capacity(target_samples.min(total_pixels) + 1024))
        .collect();
    let mut is_const = vec![true; image.channels];
    let mut first_val = vec![None::<i16>; image.channels];

    let mut planes = vec![Vec::new(); image.channels];
    let mut ref0 = Vec::new();
    let mut ref1 = Vec::new();

    for (index, &(gx, gy)) in groups.iter().enumerate() {
        let gw = size.min(image.width - gx);
        let gh = size.min(image.height - gy);
        let stream = first_stream + index as i16;
        let slices: Vec<(usize, usize, usize, usize)> = if use_full_groups {
            vec![(0, 0, gw, gh)]
        } else {
            let pw = gw.min(256);
            let ph = gh.min(64);
            let x0 = (gw - pw) / 4;
            let x1 = (gw - pw) * 3 / 4;
            let y0 = (gh - ph) / 4;
            let y1 = (gh - ph) * 3 / 4;
            vec![(x0, y0, pw, ph), (x1, y1, pw, ph)]
        };
        for (dx, dy, pw, ph) in slices {
            fill_planes(image, transform, gx + dx, gy + dy, pw, ph, &mut planes);
            for (c, plane) in planes.iter().enumerate() {
                if is_const[c] && !plane.is_empty() {
                    let v0 = *first_val[c].get_or_insert(plane[0]);
                    if plane.iter().any(|&v| v != v0) {
                        is_const[c] = false;
                    }
                }
            }
            if image.channels > 1 {
                fill_reference_residuals(&planes[0], pw, &mut ref0);
            }
            if image.channels > 2 {
                fill_reference_residuals(&planes[1], pw, &mut ref1);
            }
            for channel in 0..image.channels {
                if is_const[channel] {
                    continue;
                }
                let plane = &planes[channel];
                let mut wp = super::super::super::weighted::Predictor::new(pw);
                let use_r0 = channel == 1 || channel == 2;
                let use_r1 = channel == 2;
                let mut step_counter = (index * 17 + channel * 31) % stride;
                for y in 0..ph {
                    let prior = &plane[y.saturating_sub(1) * pw..][..pw];
                    let prior2 = &plane[y.saturating_sub(2) * pw..][..pw];
                    let mut left = if y == 0 { 0 } else { prior[0] };
                    let mut left_left = left;
                    let mut diagonal = left;
                    let mut prev_grad = 0i16;
                    let row = &plane[y * pw..][..pw];
                    for (x, &value) in row.iter().enumerate() {
                        let top = if y == 0 { left } else { prior[x] };
                        let top_right = if y > 0 && x + 1 < pw {
                            prior[x + 1]
                        } else {
                            top
                        };
                        let (wp_pred, wp_err) = wp.predict(x, value, left, top, top_right);
                        let gradient = left + top - diagonal;
                        let sample_here = step_counter == 0;
                        step_counter += 1;
                        if step_counter >= stride {
                            step_counter = 0;
                        }
                        if sample_here && x >= 2 && y >= 2 && x + 2 < pw {
                            let far_right = prior[x + 2];
                            let top_top = prior2[x];
                            let ww = left_left;
                            let grad_pred = gradient.clamp(left.min(top), left.max(top));
                            let avg4_pred = ((6 * i32::from(top) - 2 * i32::from(top_top)
                                + 7 * i32::from(left)
                                + i32::from(ww)
                                + i32::from(far_right)
                                + 3 * i32::from(top_right)
                                + 8)
                                / 16) as i16;
                            let avg_pred = (left + top) / 2;
                            let sel_pred = if top.abs_diff(diagonal) < left.abs_diff(diagonal) {
                                left
                            } else {
                                top
                            };
                            let r0 = if use_r0 { ref0[y * pw + x] } else { 0 };
                            let r1 = if use_r1 { ref1[y * pw + x] } else { 0 };
                            raw_props[channel].push([
                                stream,
                                (dy + y) as i16,
                                (dx + x) as i16,
                                top.abs(),
                                left.abs(),
                                top,
                                left,
                                left - prev_grad,
                                gradient,
                                left - diagonal,
                                diagonal - top,
                                top - top_right,
                                top - top_top,
                                left - ww,
                                wp_err,
                                r0.abs(),
                                r0,
                                r1.abs(),
                                r1,
                            ]);
                            raw_deltas[channel].push([
                                value - wp_pred,
                                value - grad_pred,
                                value - avg4_pred,
                                value - avg_pred,
                                value - sel_pred,
                                value - top_right,
                                value - left,
                                value - top,
                            ]);
                        }
                        prev_grad = gradient;
                        left_left = left;
                        left = value;
                        diagonal = if y == 0 { left } else { top };
                    }
                    wp.end_row();
                }
            }
        }
    }

    let max_n = raw_props.iter().map(Vec::len).max().unwrap_or(0);
    let n_log_n: Vec<f64> = (0..=max_n)
        .map(|n| (n as f64) * (n.max(1) as f64).log2())
        .collect();

    let train_channel = |channel: usize,
                         props_vec: Vec<[i16; DEEP_PROPS]>,
                         deltas_vec: Vec<[i16; DEEP_PRED_COUNT]>|
     -> Vec<DeepBranch> {
        if is_const[channel] || props_vec.is_empty() {
            return vec![DeepBranch::Leaf {
                predictor: Predictor::Gradient,
                offset: 0,
                context: 0,
            }];
        }
        let n_props = active_props(channel);
        let thresholds = build_thresholds(&props_vec, n_props, size, first_stream, groups.len());
        let maps = bucket_maps(&thresholds, n_props);
        let samples: Vec<DeepSample> = props_vec
            .into_iter()
            .zip(deltas_vec)
            .map(|(rp, deltas)| {
                let mut buckets = [0u8; DEEP_PROPS];
                for p in 0..n_props {
                    buckets[p] = match &maps[p] {
                        BucketMap::Lut { lo, hi, table } => {
                            let c = rp[p].clamp(*lo, *hi);
                            table[(i32::from(c) - i32::from(*lo)) as usize]
                        }
                        BucketMap::Search => {
                            thresholds[p].partition_point(|&t| rp[p] > t) as u8
                        }
                    };
                }
                let mut symbols = [0u8; DEEP_PRED_COUNT];
                let mut extra = [0u8; DEEP_PRED_COUNT];
                for pred in 0..DEEP_PRED_COUNT {
                    let d = deltas[pred];
                    let z = ((d << 1) ^ (d >> 15)) as u16 as usize;
                    let (sym, _, width) = UINT.token(z);
                    symbols[pred] = sym as u8;
                    extra[pred] = width;
                }
                DeepSample {
                    buckets,
                    deltas,
                    symbols,
                    extra,
                }
            })
            .collect();
        let sample_ratio = (total_pixels as f64 / samples.len().max(1) as f64).max(1.0);
        // Scale split cost to the sampled fraction; clustering merges redundant leaves later.
        let split_cost = (20.0 / sample_ratio).clamp(7.0, 18.0);
        let offset_gain_min = (18.0 / sample_ratio).clamp(5.0, 16.0);
        let max_leaves = if total_pixels >= 128_000 { 256 } else { 144 };
        let mut trainer = DeepTrainer {
            samples,
            thresholds,
            n_log_n: &n_log_n,
            props: n_props,
            tree: Vec::new(),
            leaf_ranges: Vec::new(),
            max_depth: 16,
            min_samples: 64,
            min_leaf: 24,
            split_cost,
            pool: Vec::new(),
        };
        trainer.grow_best_first(max_leaves, offset_gain_min);
        trainer.tree
    };

    let channel_inputs: Vec<_> = raw_props
        .into_iter()
        .zip(raw_deltas)
        .enumerate()
        .collect();

    #[cfg(feature = "parallel")]
    let mut trees: Vec<Vec<DeepBranch>> = {
        use rayon::prelude::*;
        channel_inputs
            .into_par_iter()
            .map(|(c, (rp, rd))| train_channel(c, rp, rd))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let mut trees: Vec<Vec<DeepBranch>> = channel_inputs
        .into_iter()
        .map(|(c, (rp, rd))| train_channel(c, rp, rd))
        .collect();

    let mut contexts = 0usize;
    for tree in &mut trees {
        let offset = contexts;
        for branch in tree {
            if let DeepBranch::Leaf { context, .. } = branch {
                *context += offset;
                contexts += 1;
            }
        }
    }
    (trees, contexts)
}

pub(super) fn encode(image: &Image<'_>, transform: Transform, size: usize) -> Vec<u8> {
    let (trees, contexts) = train_deep(image, transform, size);
    let groups: Vec<_> = image.groups(size).collect();
    let count = groups.len();
    let first_stream = first_stream(image, size);
    let compact = image.samples.len() * std::mem::size_of::<u32>() > TOKEN_BUDGET;

    // First choose run floor quickly on a strip sample (or full single group).
    let floor = choose_run_floor(image, transform, size, &trees, contexts, first_stream);
    let cache_owned = floor == LITERALS_ONLY && !compact;

    let make_scanner = || {
        let mut planes = vec![Vec::new(); image.channels];
        let mut buffers = DeepScanBuffers::default();
        let trees = &trees;
        let groups = &groups;
        move |index: usize, mut populations: Option<&mut [Population]>, group: &mut Vec<u32>| {
            let (x, y) = groups[index];
            let width = size.min(image.width - x);
            let height = size.min(image.height - y);
            fill_planes(image, transform, x, y, width, height, &mut planes);
            buffers.ref0.clear();
            buffers.ref1.clear();
            group.clear();
            if cache_owned || size >= 2 * GROUP {
                group.reserve_exact(width * height * image.channels);
            }
            for (channel, (plane, tree)) in planes.iter().zip(trees).enumerate() {
                scan_deep(
                    tree,
                    plane,
                    width,
                    first_stream + index as i16,
                    (channel >= 1).then(|| planes[0].as_slice()),
                    (channel >= 2).then(|| planes[1].as_slice()),
                    &mut buffers,
                );
                pack_runs(&buffers.residuals, floor, populations.as_deref_mut(), group);
            }
        }
    };

    let batch_size = count.div_ceil(group_workers(image.width * image.height));
    let ranges: Vec<_> = (0..count)
        .step_by(batch_size)
        .map(|start| start..(start + batch_size).min(count))
        .collect();
    let budget = TOKEN_BUDGET / ranges.len().max(1);
    let batches = ordered_batches(ranges, |range| {
        let mut populations = vec![Population::default(); contexts];
        let mut cache = TokenCache::new(budget, compact);
        let mut scan = make_scanner();
        let mut scratch = Vec::new();
        let start = range.start;
        for index in range {
            scan(index, Some(&mut populations), &mut scratch);
            if cache_owned {
                cache.push_wide(std::mem::take(&mut scratch));
            } else {
                cache.push(&scratch);
            }
        }
        (start, cache, populations)
    });
    let mut caches = Vec::with_capacity(batches.len());
    let mut batches = batches.into_iter();
    let (start, cache, mut populations) = batches.next().unwrap();
    caches.push((start, cache));
    for (start, cache, batch_populations) in batches {
        for (total, local) in populations.iter_mut().zip(&batch_populations) {
            total.add(local);
        }
        caches.push((start, cache));
    }
    let copies = has_copies(&populations);
    let (mut histograms, mut remap) = cluster(populations);
    let mut pruned = trees.clone();
    for tree in &mut pruned {
        prune_redundant_splits(tree, 0, &remap);
    }
    let mut global = BitWriter::default();
    global.put(1, 1);
    global.put(1, 1);
    let mut map = write_deep_contexts(&pruned, &mut global);
    for index in &mut map {
        *index = remap[*index];
    }
    // Canonicalize cluster IDs in order of first appearance for tighter MTF context maps.
    let mut order = vec![usize::MAX; histograms.len()];
    let mut next_id = 0usize;
    for &id in &map {
        if order[id] == usize::MAX {
            order[id] = next_id;
            next_id += 1;
        }
    }
    if next_id == histograms.len() {
        let mut reordered: Vec<Option<Histogram>> = (0..histograms.len()).map(|_| None).collect();
        for (old, h) in histograms.into_iter().enumerate() {
            reordered[order[old]] = Some(h);
        }
        histograms = reordered.into_iter().map(Option::unwrap).collect();
        for id in &mut map {
            *id = order[*id];
        }
        for id in &mut remap {
            *id = order[*id];
        }
    }
    config(&mut global, &map, &histograms, copies);
    write_header(&mut global, transform);
    let mut single_header = (count == 1).then(|| std::mem::take(&mut global));
    let batches = caches
        .into_iter()
        .map(|(start, cache)| (start, cache, single_header.take()))
        .collect();
    let encoded = ordered_batches(batches, |(start, cache, mut single_header)| {
        let mut scan = make_scanner();
        let mut scratch = Vec::new();
        let mut encoder = ans::Encoder::new();
        cache
            .groups
            .into_iter()
            .enumerate()
            .map(|(offset, tokens)| {
                let mut writer = single_header.take().unwrap_or_else(|| {
                    let mut writer = BitWriter::default();
                    super::super::super::write_modular_header(&mut writer, false, None);
                    writer
                });
                if let Some(tokens) = tokens {
                    tokens.encode(&histograms, &remap, &mut writer, &mut encoder);
                } else {
                    scan(start + offset, None, &mut scratch);
                    encode_group(
                        scratch.iter().rev().copied(),
                        &histograms,
                        &remap,
                        &mut writer,
                        &mut encoder,
                    );
                }
                writer.output
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    image.assemble(size, global, encoded)
}

fn choose_run_floor(
    image: &Image<'_>,
    transform: Transform,
    size: usize,
    trees: &[Vec<DeepBranch>],
    contexts: usize,
    first_stream: i16,
) -> usize {
    let mut plans = PlanCounts::new(contexts);
    let mut planes = vec![Vec::new(); image.channels];
    let mut buffers = DeepScanBuffers::default();
    for (index, (x, y)) in image.groups(size).enumerate().take(8) {
        let width = size.min(image.width - x);
        let height = size.min(image.height - y);
        let pw = width.min(384);
        let ph = height.min(16);
        let dx = (width - pw) / 2;
        let dy = (height - ph) / 2;
        fill_planes(image, transform, x + dx, y + dy, pw, ph, &mut planes);
        buffers.ref0.clear();
        buffers.ref1.clear();
        for (channel, (plane, tree)) in planes.iter().zip(trees).enumerate() {
            scan_deep(
                tree,
                plane,
                pw,
                first_stream + index as i16,
                (channel >= 1).then(|| planes[0].as_slice()),
                (channel >= 2).then(|| planes[1].as_slice()),
                &mut buffers,
            );
            plans.add(&buffers.residuals, 1);
        }
    }
    let costs = plans.costs();
    RUN_FLOORS
        .iter()
        .zip(&costs)
        .min_by(|&(f1, c1), &(f2, c2)| {
            // Slight preference for LITERALS_ONLY when tied (saves copy header & distance model).
            let a = c1.iter().sum::<f64>() + if *f1 == LITERALS_ONLY { 0.0 } else { 40.0 };
            let b = c2.iter().sum::<f64>() + if *f2 == LITERALS_ONLY { 0.0 } else { 40.0 };
            a.total_cmp(&b)
        })
        .map(|(&f, _)| f)
        .unwrap_or(LITERALS_ONLY)
}
