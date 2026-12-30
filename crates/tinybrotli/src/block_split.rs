//! RFC 7932 block splitting, cross-block histogram clustering, and MTF+RLE context maps.

use super::{
    bits::Writer,
    format::{self, BLOCK_BASE, BLOCK_BITS},
    prefix_write::{exact_byte_tree_cost, exact_tree_cost, Codebook},
};
use std::sync::OnceLock;

const XLOG2X_LEN: usize = 65537;

pub(super) fn xlog2x_table() -> &'static [f64] {
    static TABLE: OnceLock<Box<[f64]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(XLOG2X_LEN);
        table.push(0.0);
        for n in 1..XLOG2X_LEN {
            let f = n as f64;
            table.push(f * f.log2());
        }
        table.into_boxed_slice()
    })
}

#[inline(always)]
pub(super) fn xlog2x(n: usize, table: &[f64]) -> f64 {
    if n < table.len() {
        table[n]
    } else {
        let f = n as f64;
        f * f.log2()
    }
}

#[inline(always)]
pub(super) fn block_len_code(length: usize) -> (usize, u32, u8) {
    debug_assert!(length >= 1);
    let idx = BLOCK_BASE.partition_point(|&base| base <= length) - 1;
    let extra = (length - BLOCK_BASE[idx]) as u32;
    (idx, extra, BLOCK_BITS[idx])
}

/// Sequence of block segments for one Brotli symbol category (literals, commands, or distances).
#[derive(Clone)]
pub(super) struct BlockSplit {
    pub(super) num_types: usize,
    pub(super) types: Vec<u8>,
    pub(super) lengths: Vec<usize>,
}

impl BlockSplit {
    pub(super) fn single(total: usize) -> Self {
        Self {
            num_types: 1,
            types: vec![0],
            lengths: vec![total.max(1)],
        }
    }

    /// Coalesce adjacent same-type segments and relabel types in order of first appearance
    /// so that `types[0] == 0` and all `0..num_types` are used.
    pub(super) fn normalize(&mut self) {
        if self.types.is_empty() {
            self.num_types = 1;
            self.types.push(0);
            self.lengths.push(1);
            return;
        }
        let mut new_types = Vec::with_capacity(self.types.len());
        let mut new_lengths = Vec::with_capacity(self.lengths.len());
        let mut remap = [u8::MAX; 256];
        let mut next_id = 0u8;
        for (&t, &len) in self.types.iter().zip(&self.lengths) {
            if len == 0 {
                continue;
            }
            let r = remap[usize::from(t)];
            let id = if r == u8::MAX {
                let assigned = next_id;
                remap[usize::from(t)] = assigned;
                next_id += 1;
                assigned
            } else {
                r
            };
            if let Some(&last) = new_types.last() {
                if last == id {
                    *new_lengths.last_mut().unwrap() += len;
                    continue;
                }
            }
            new_types.push(id);
            new_lengths.push(len);
        }
        if new_types.is_empty() {
            self.num_types = 1;
            self.types = vec![0];
            self.lengths = vec![1];
        } else {
            self.num_types = usize::from(next_id);
            self.types = new_types;
            self.lengths = new_lengths;
        }
    }

    /// Exact bit cost of the block-type header and all block switches.
    pub(super) fn overhead_bits(&self) -> usize {
        if self.num_types <= 1 {
            return 1;
        }
        let count_bits = 4 + (self.num_types - 1).ilog2() as usize;
        let mut type_counts = vec![0u32; self.num_types + 2];
        let mut len_counts = [0u32; 26];
        let mut extra_bits = 0usize;

        let (lc0, _, lb0) = block_len_code(self.lengths[0]);
        len_counts[lc0] += 1;
        extra_bits += usize::from(lb0);

        let mut cur = 0usize;
        let mut prev = 1usize;
        for i in 1..self.types.len() {
            let next = usize::from(self.types[i]);
            let sym = if next == prev {
                0
            } else if next == (cur + 1) % self.num_types {
                1
            } else {
                next + 2
            };
            type_counts[sym] += 1;
            prev = cur;
            cur = next;

            let (lc, _, lb) = block_len_code(self.lengths[i]);
            len_counts[lc] += 1;
            extra_bits += usize::from(lb);
        }
        count_bits
            + exact_tree_cost(&type_counts, 15)
            + exact_tree_cost(&len_counts, 15)
            + extra_bits
    }

    /// Write the block stream header and return a stateful encoder for the symbol loop.
    pub(super) fn start_encoding(&self, bits: &mut Writer) -> BlockEncoder {
        if self.num_types <= 1 {
            format::write_count(bits, 1);
            return BlockEncoder {
                single: true,
                seg_idx: 0,
                remaining: usize::MAX,
                cur_type: 0,
                types: Vec::new(),
                lengths: Vec::new(),
                type_symbols: Vec::new(),
                len_codes: Vec::new(),
                type_tree: None,
                len_tree: None,
            };
        }
        format::write_count(bits, self.num_types);
        let mut type_counts = vec![0u32; self.num_types + 2];
        let mut len_counts = [0u32; 26];
        let mut type_symbols = Vec::with_capacity(self.types.len().saturating_sub(1));
        let mut len_codes = Vec::with_capacity(self.lengths.len());

        let first_lc = block_len_code(self.lengths[0]);
        len_counts[first_lc.0] += 1;
        len_codes.push(first_lc);

        let mut cur = 0usize;
        let mut prev = 1usize;
        for i in 1..self.types.len() {
            let next = usize::from(self.types[i]);
            let sym = if next == prev {
                0
            } else if next == (cur + 1) % self.num_types {
                1
            } else {
                next + 2
            };
            type_counts[sym] += 1;
            type_symbols.push(sym);
            prev = cur;
            cur = next;

            let lc = block_len_code(self.lengths[i]);
            len_counts[lc.0] += 1;
            len_codes.push(lc);
        }

        let type_tree = Codebook::new(&type_counts, 15);
        let len_tree = Codebook::new(&len_counts, 15);
        type_tree.write(bits);
        len_tree.write(bits);
        len_tree.put(bits, first_lc.0);
        bits.put(first_lc.1, first_lc.2);

        BlockEncoder {
            single: false,
            seg_idx: 0,
            remaining: self.lengths[0],
            cur_type: usize::from(self.types[0]),
            types: self.types.clone(),
            lengths: self.lengths.clone(),
            type_symbols,
            len_codes,
            type_tree: Some(type_tree),
            len_tree: Some(len_tree),
        }
    }
}

pub(super) struct BlockEncoder {
    single: bool,
    seg_idx: usize,
    remaining: usize,
    cur_type: usize,
    types: Vec<u8>,
    lengths: Vec<usize>,
    type_symbols: Vec<usize>,
    len_codes: Vec<(usize, u32, u8)>,
    type_tree: Option<Codebook>,
    len_tree: Option<Codebook>,
}

impl BlockEncoder {
    #[inline(always)]
    pub(super) fn next_type(&mut self, bits: &mut Writer) -> usize {
        if self.single {
            return 0;
        }
        if self.remaining == 0 {
            let sw = self.seg_idx;
            self.seg_idx += 1;
            let tt = self.type_tree.as_ref().unwrap();
            let lt = self.len_tree.as_ref().unwrap();
            tt.put(bits, self.type_symbols[sw]);
            let (lc, le, lb) = self.len_codes[self.seg_idx];
            lt.put(bits, lc);
            bits.put(le, lb);
            self.cur_type = usize::from(self.types[self.seg_idx]);
            self.remaining = self.lengths[self.seg_idx];
        }
        self.remaining -= 1;
        self.cur_type
    }
}

/// Fast sparse histogram for clustering over arbitrary alphabet sizes (up to 704).
struct SparseHist {
    counts: Vec<u32>,
    nonzero: Vec<u16>,
    total: usize,
    entropy_bits: f64, // total * log2(total) - sum(c * log2(c)) + nonzero * sym_cost
}

impl SparseHist {
    fn from_counts(counts: Vec<u32>, sym_cost: f64, table: &[f64]) -> Self {
        let mut nonzero = Vec::new();
        let mut total = 0usize;
        let mut sum_x = 0.0f64;
        for (i, &c) in counts.iter().enumerate() {
            if c != 0 {
                nonzero.push(i as u16);
                total += c as usize;
                sum_x += xlog2x(c as usize, table);
            }
        }
        let entropy_bits = if total == 0 {
            0.0
        } else {
            xlog2x(total, table) - sum_x + (nonzero.len() as f64) * sym_cost
        };
        Self {
            counts,
            nonzero,
            total,
            entropy_bits,
        }
    }

    fn merge_delta(&self, other: &Self, sym_cost: f64, table: &[f64]) -> f64 {
        let new_total = self.total + other.total;
        let mut delta =
            xlog2x(new_total, table) - xlog2x(self.total, table) - xlog2x(other.total, table);
        // Iterate over the smaller nonzero list.
        let (small, large) = if self.nonzero.len() <= other.nonzero.len() {
            (self, other)
        } else {
            (other, self)
        };
        for &sym_u16 in &small.nonzero {
            let s = usize::from(sym_u16);
            let cl = large.counts[s] as usize;
            if cl != 0 {
                let cs = small.counts[s] as usize;
                delta -= xlog2x(cs + cl, table) - xlog2x(cs, table) - xlog2x(cl, table) + sym_cost;
            }
        }
        delta
    }

    fn add_assign(&mut self, other: &Self, sym_cost: f64, table: &[f64]) {
        for &sym_u16 in &other.nonzero {
            let s = usize::from(sym_u16);
            let prev = self.counts[s];
            if prev == 0 {
                self.nonzero.push(sym_u16);
            }
            self.counts[s] = prev + other.counts[s];
        }
        self.total += other.total;
        let mut sum_x = 0.0f64;
        for &sym_u16 in &self.nonzero {
            sum_x += xlog2x(self.counts[usize::from(sym_u16)] as usize, table);
        }
        self.entropy_bits =
            xlog2x(self.total, table) - sum_x + (self.nonzero.len() as f64) * sym_cost;
    }
}

/// Split a symbol sequence `syms` (alphabet `0..alphabet`) into optimal block types
/// using adjacent chunk merging + agglomerative seed clustering + O(N*K) Viterbi DP
/// + exact single-symbol boundary polish.
pub(super) fn split_symbols(
    syms: &[u16],
    alphabet: usize,
    max_types: usize,
    min_chunk: usize,
    granule: usize,
    switch_cost: f64,
    tree_overhead: f64,
    sym_cost: f64,
) -> BlockSplit {
    let n = syms.len();
    if n < min_chunk * 2 || max_types <= 1 {
        return BlockSplit::single(n);
    }
    let table = xlog2x_table();

    // Step 1: Partition into up to ~192 initial contiguous chunks.
    let chunk_size = (n / 192).clamp(min_chunk, 4096);
    let mut chunks: Vec<SparseHist> = Vec::with_capacity(n.div_ceil(chunk_size));
    let mut pos = 0;
    while pos < n {
        let end = (pos + chunk_size).min(n);
        let mut counts = vec![0u32; alphabet];
        for &s in &syms[pos..end] {
            counts[usize::from(s)] += 1;
        }
        chunks.push(SparseHist::from_counts(counts, sym_cost, table));
        pos = end;
    }

    // Step 2: Fast greedy adjacent merge to collapse uniform regions down to <= 64 seeds.
    let adj_threshold = tree_overhead * 0.6;
    loop {
        if chunks.len() <= 2 {
            break;
        }
        let mut best_i = usize::MAX;
        let mut best_delta = f64::INFINITY;
        for i in 0..chunks.len() - 1 {
            let d = chunks[i].merge_delta(&chunks[i + 1], sym_cost, table);
            if d < best_delta {
                best_delta = d;
                best_i = i;
            }
        }
        if best_delta < adj_threshold || chunks.len() > 64 {
            let right = chunks.remove(best_i + 1);
            chunks[best_i].add_assign(&right, sym_cost, table);
        } else {
            break;
        }
    }

    // Step 3: Global agglomerative clustering of remaining seeds down to <= max_types.
    let mut active: Vec<bool> = vec![true; chunks.len()];
    let mut num_active = chunks.len();
    let m = chunks.len();
    let mut pairs = vec![f64::INFINITY; m * m];
    for a in 0..m {
        for b in a + 1..m {
            pairs[a * m + b] = chunks[a].merge_delta(&chunks[b], sym_cost, table);
        }
    }
    while num_active > 1 {
        let mut best_a = 0;
        let mut best_b = 0;
        let mut best_d = f64::INFINITY;
        for a in 0..m {
            if !active[a] {
                continue;
            }
            let row = a * m;
            for b in a + 1..m {
                if active[b] && pairs[row + b] < best_d {
                    best_d = pairs[row + b];
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if num_active <= max_types && best_d >= tree_overhead {
            break;
        }
        // Merge best_b into best_a.
        let (left, right) = chunks.split_at_mut(best_b);
        left[best_a].add_assign(&right[0], sym_cost, table);
        active[best_b] = false;
        num_active -= 1;
        for other in 0..m {
            if !active[other] || other == best_a {
                continue;
            }
            let (lo, hi) = if other < best_a {
                (other, best_a)
            } else {
                (best_a, other)
            };
            pairs[lo * m + hi] = chunks[lo].merge_delta(&chunks[hi], sym_cost, table);
        }
    }

    let mut seeds: Vec<Vec<u32>> = chunks
        .into_iter()
        .zip(active)
        .filter_map(|(h, keep)| keep.then_some(h.counts))
        .collect();
    if seeds.len() <= 1 {
        return BlockSplit::single(n);
    }

    // Step 4: Two iterations of O((N/G)*K) Viterbi DP + histogram update.
    let g = granule.max(1);
    let num_granules = n.div_ceil(g);
    let mut assign = vec![0u8; num_granules];

    for _iter in 0..2 {
        let k = seeds.len();
        if k <= 1 {
            return BlockSplit::single(n);
        }
        let mut cost_tables = vec![0.0f32; k * alphabet];
        for (ci, hist) in seeds.iter().enumerate() {
            let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
            let log_tot = (total.max(1) as f32).log2();
            let unseen = (log_tot + 2.5).min(16.0);
            let row = &mut cost_tables[ci * alphabet..(ci + 1) * alphabet];
            for (s, &c) in hist.iter().enumerate() {
                row[s] = if c != 0 {
                    (log_tot - (c as f32).log2()).clamp(0.5, 16.0)
                } else {
                    unseen
                };
            }
        }

        let mut dp = vec![0.0f32; k];
        let mut next_dp = vec![0.0f32; k];
        let mut bp = vec![0u8; num_granules * k];
        let sw_pen = switch_cost as f32;

        for gi in 0..num_granules {
            let start = gi * g;
            let end = (start + g).min(n);
            let slice = &syms[start..end];

            let mut best_prev = 0usize;
            let mut best_prev_val = f32::INFINITY;
            if gi > 0 {
                for j in 0..k {
                    if dp[j] < best_prev_val {
                        best_prev_val = dp[j];
                        best_prev = j;
                    }
                }
            }
            let sw_base = if gi == 0 { 0.0 } else { best_prev_val + sw_pen };
            let bp_row = &mut bp[gi * k..(gi + 1) * k];

            for ci in 0..k {
                let row = &cost_tables[ci * alphabet..(ci + 1) * alphabet];
                let mut sym_cost_sum = 0.0f32;
                for &s in slice {
                    sym_cost_sum += row[usize::from(s)];
                }
                if gi == 0 {
                    next_dp[ci] = sym_cost_sum;
                    bp_row[ci] = ci as u8;
                } else if dp[ci] <= sw_base {
                    next_dp[ci] = dp[ci] + sym_cost_sum;
                    bp_row[ci] = ci as u8;
                } else {
                    next_dp[ci] = sw_base + sym_cost_sum;
                    bp_row[ci] = best_prev as u8;
                }
            }
            // Keep values centered near zero to avoid f32 precision loss on huge streams.
            let min_v = next_dp.iter().copied().fold(f32::INFINITY, f32::min);
            for v in &mut next_dp {
                *v -= min_v;
            }
            std::mem::swap(&mut dp, &mut next_dp);
        }

        // Backtrack.
        let mut cur = (0..k)
            .min_by(|&a, &b| dp[a].total_cmp(&dp[b]))
            .unwrap_or(0);
        for gi in (0..num_granules).rev() {
            assign[gi] = cur as u8;
            cur = usize::from(bp[gi * k + cur]);
        }

        // Rebuild histograms and drop empty clusters.
        let mut new_hists = vec![vec![0u32; alphabet]; k];
        let mut used = vec![false; k];
        for gi in 0..num_granules {
            let t = usize::from(assign[gi]);
            used[t] = true;
            let start = gi * g;
            let end = (start + g).min(n);
            let h = &mut new_hists[t];
            for &s in &syms[start..end] {
                h[usize::from(s)] += 1;
            }
        }
        seeds = new_hists
            .into_iter()
            .zip(used)
            .filter_map(|(h, u)| u.then_some(h))
            .collect();
    }

    // Build initial segments from granule assignments.
    let mut types = Vec::new();
    let mut lengths = Vec::new();
    for (gi, &t) in assign.iter().enumerate() {
        let len = ((gi + 1) * g).min(n) - gi * g;
        if let Some(&last_t) = types.last() {
            if last_t == t {
                *lengths.last_mut().unwrap() += len;
                continue;
            }
        }
        types.push(t);
        lengths.push(len);
    }

    let mut split = BlockSplit {
        num_types: 0,
        types,
        lengths,
    };
    split.normalize();

    if split.num_types <= 1 {
        return BlockSplit::single(n);
    }

    // Step 5: Exact single-symbol boundary polish within +-g around each switch.
    if g > 1 && split.types.len() > 1 {
        let k = split.num_types;
        let mut hists = vec![vec![0u32; alphabet]; k];
        let mut offset = 0usize;
        for (&t, &len) in split.types.iter().zip(&split.lengths) {
            let h = &mut hists[usize::from(t)];
            for &s in &syms[offset..offset + len] {
                h[usize::from(s)] += 1;
            }
            offset += len;
        }
        let mut cost_tables = vec![0.0f32; k * alphabet];
        for (ci, hist) in hists.iter().enumerate() {
            let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
            let log_tot = (total.max(1) as f32).log2();
            let unseen = (log_tot + 2.5).min(16.0);
            let row = &mut cost_tables[ci * alphabet..(ci + 1) * alphabet];
            for (s, &c) in hist.iter().enumerate() {
                row[s] = if c != 0 {
                    (log_tot - (c as f32).log2()).clamp(0.5, 16.0)
                } else {
                    unseen
                };
            }
        }

        let mut boundary = 0usize;
        for seg in 0..split.types.len() - 1 {
            boundary += split.lengths[seg];
            let left_t = usize::from(split.types[seg]);
            let right_t = usize::from(split.types[seg + 1]);
            let left_row = &cost_tables[left_t * alphabet..(left_t + 1) * alphabet];
            let right_row = &cost_tables[right_t * alphabet..(right_t + 1) * alphabet];
            let max_left = (split.lengths[seg].saturating_sub(1)).min(g);
            let max_right = (split.lengths[seg + 1].saturating_sub(1)).min(g);

            // Evaluate shifting boundary by delta in [-max_left ..= +max_right].
            let mut best_delta = 0isize;
            let mut best_gain = 0.0f32;
            let mut acc = 0.0f32;
            for step in 1..=max_left {
                let s = usize::from(syms[boundary - step]);
                acc += left_row[s] - right_row[s]; // positive means right_t is cheaper
                if acc > best_gain {
                    best_gain = acc;
                    best_delta = -(step as isize);
                }
            }
            acc = 0.0;
            for step in 0..max_right {
                let s = usize::from(syms[boundary + step]);
                acc += right_row[s] - left_row[s]; // positive means left_t is cheaper
                if acc > best_gain {
                    best_gain = acc;
                    best_delta = (step + 1) as isize;
                }
            }
            if best_delta != 0 {
                split.lengths[seg] = (split.lengths[seg] as isize + best_delta) as usize;
                split.lengths[seg + 1] = (split.lengths[seg + 1] as isize - best_delta) as usize;
                boundary = (boundary as isize + best_delta) as usize;
            }
        }
        split.normalize();
    }

    split
}

/// Prune block types in a Command block split using exact Huffman tree + switch overhead costs.
pub(super) fn prune_command_split(
    split: &mut BlockSplit,
    syms: &[u16],
    alphabet: usize,
) -> Vec<Vec<u32>> {
    let build_hists = |sp: &BlockSplit| -> Vec<Vec<u32>> {
        let mut hists = vec![vec![0u32; alphabet]; sp.num_types];
        let mut off = 0;
        for (&t, &len) in sp.types.iter().zip(&sp.lengths) {
            let h = &mut hists[usize::from(t)];
            for &s in &syms[off..off + len] {
                h[usize::from(s)] += 1;
            }
            off += len;
        }
        hists
    };

    let mut hists = build_hists(split);
    if split.num_types <= 1 {
        return hists;
    }

    let mut tree_costs: Vec<usize> = hists.iter().map(|h| exact_tree_cost(h, 15)).collect();
    let mut combined = vec![0u32; alphabet];
    loop {
        if split.num_types <= 1 {
            break;
        }
        let k = split.num_types;
        let cur_overhead = split.overhead_bits();
        let cur_trees: usize = tree_costs.iter().sum();
        let cur_total = cur_overhead + cur_trees;

        // First find the best merge candidate by fast entropy estimate, then verify exact cost.
        let mut best_merge: Option<(usize, usize, usize)> = None;
        for a in 0..k {
            for b in a + 1..k {
                for i in 0..alphabet {
                    combined[i] = hists[a][i] + hists[b][i];
                }
                let merged_tree = exact_tree_cost(&combined, 15);
                let new_trees = cur_trees - tree_costs[a] - tree_costs[b] + merged_tree;
                // Quick lower bound: overhead cannot drop below 1 bit.
                if new_trees + 1 >= cur_total {
                    continue;
                }
                let mut trial = split.clone();
                for t in &mut trial.types {
                    if usize::from(*t) == b {
                        *t = a as u8;
                    }
                }
                trial.normalize();
                let new_total = trial.overhead_bits() + new_trees;
                if new_total <= cur_total {
                    if best_merge.map_or(true, |(_, _, cost)| new_total < cost) {
                        best_merge = Some((a, b, new_total));
                    }
                }
            }
        }
        let Some((a, b, _)) = best_merge else {
            break;
        };
        for t in &mut split.types {
            if usize::from(*t) == b {
                *t = a as u8;
            }
        }
        split.normalize();
        hists = build_hists(split);
        tree_costs = hists.iter().map(|h| exact_tree_cost(h, 15)).collect();
    }
    hists
}

/// Bitmask-accelerated histogram clusterer for 256-byte literal histograms (any count up to 1024+).
/// Uses two-stage hierarchical clustering (per-64 batch, then global) + HistogramRemap.
pub(super) fn cluster_byte_histograms(
    tallies: &[[u32; 256]],
    max_trees: usize,
) -> (Vec<[u32; 256]>, Vec<u8>) {
    let n = tallies.len();
    if n == 0 {
        return (vec![[0u32; 256]], Vec::new());
    }
    let table = xlog2x_table();

    // Stage 1: Cluster in chunks of at most 64 histograms so pairwise cost is tiny.
    let mut stage1_groups: Vec<ByteGroup> = Vec::new();
    let mut orig_to_stage1 = vec![usize::MAX; n];

    for chunk_start in (0..n).step_by(64) {
        let chunk_end = (chunk_start + 64).min(n);
        let (sub_groups, sub_map) = cluster_byte_batch(&tallies[chunk_start..chunk_end], 64, table);
        let base = stage1_groups.len();
        for (local_idx, mapped) in sub_map.into_iter().enumerate() {
            if mapped != usize::MAX {
                orig_to_stage1[chunk_start + local_idx] = base + mapped;
            }
        }
        stage1_groups.extend(sub_groups);
    }

    if stage1_groups.is_empty() {
        return (vec![[0u32; 256]], vec![0u8; n]);
    }

    // Stage 2: Global clustering across all stage-1 groups.
    let stage1_counts: Vec<[u32; 256]> = stage1_groups.iter().map(|g| g.counts).collect();
    let (mut final_groups, s1_to_final) =
        cluster_byte_batch(&stage1_counts, max_trees.min(256), table);

    // Stage 2.5: Exact-cost pairwise merge polish on the surviving clusters (usually <= 32).
    if final_groups.len() > 1 && final_groups.len() <= 64 {
        let mut exact_costs: Vec<usize> = final_groups
            .iter()
            .map(|g| exact_byte_tree_cost(&g.counts, 15))
            .collect();
        let mut active = vec![true; final_groups.len()];
        let mut remap_polish: Vec<usize> = (0..final_groups.len()).collect();
        let mut merged_counts = [0u32; 256];
        // Allow up to a few profitable merges; check pairs sorted by entropy estimate.
        let mut num_active = final_groups.len();
        while num_active > 1 {
            // Find top 6 cheapest entropy merges and check exact Huffman cost.
            let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
            for a in 0..final_groups.len() {
                if !active[a] {
                    continue;
                }
                for b in a + 1..final_groups.len() {
                    if !active[b] {
                        continue;
                    }
                    let d = byte_merge_cost(&final_groups[a], &final_groups[b], 8.0, table);
                    if d < 120.0 {
                        candidates.push((d, a, b));
                    }
                }
            }
            if candidates.is_empty() {
                break;
            }
            candidates.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            let mut best_exact: Option<(usize, usize, usize)> = None;
            for &(_, a, b) in candidates.iter().take(8) {
                for i in 0..256 {
                    merged_counts[i] = final_groups[a].counts[i] + final_groups[b].counts[i];
                }
                let mc = exact_byte_tree_cost(&merged_counts, 15);
                if mc <= exact_costs[a] + exact_costs[b] + 16 {
                    let saving = (exact_costs[a] + exact_costs[b] + 16) - mc;
                    if best_exact.map_or(true, |(_, _, s)| saving > s) {
                        best_exact = Some((a, b, saving));
                    }
                }
            }
            let Some((a, b, _)) = best_exact else {
                break;
            };
            let (left, right) = final_groups.split_at_mut(b);
            left[a].merge_from(&right[0]);
            exact_costs[a] = exact_byte_tree_cost(&final_groups[a].counts, 15);
            active[b] = false;
            num_active -= 1;
            for r in &mut remap_polish {
                if *r == b {
                    *r = a;
                }
            }
        }
        // Compact surviving clusters.
        let mut compact_id = vec![0usize; final_groups.len()];
        let mut compacted = Vec::with_capacity(num_active);
        for (i, g) in final_groups.into_iter().enumerate() {
            if active[i] {
                compact_id[i] = compacted.len();
                compacted.push(g);
            }
        }
        final_groups = compacted;
        for m in &mut orig_to_stage1 {
            if *m != usize::MAX {
                let f = s1_to_final[*m];
                *m = compact_id[remap_polish[f]];
            }
        }
    } else {
        for m in &mut orig_to_stage1 {
            if *m != usize::MAX {
                *m = s1_to_final[*m];
            }
        }
    }

    // Stage 3: HistogramRemap — assign every non-empty original context to its cheapest final cluster.
    let k = final_groups.len();
    if k > 1 {
        let mut bit_costs = vec![[0.0f32; 256]; k];
        for (ci, g) in final_groups.iter().enumerate() {
            let log_tot = (g.total.max(1) as f32).log2();
            let unseen = (log_tot + 2.5).min(15.0);
            for s in 0..256 {
                let c = g.counts[s];
                bit_costs[ci][s] = if c != 0 {
                    (log_tot - (c as f32).log2()).clamp(0.5, 15.0)
                } else {
                    unseen
                };
            }
        }
        for (idx, tally) in tallies.iter().enumerate() {
            if orig_to_stage1[idx] == usize::MAX {
                continue;
            }
            let mut best_c = orig_to_stage1[idx];
            let mut best_bits = f32::INFINITY;
            for ci in 0..k {
                let row = &bit_costs[ci];
                let mut bits = 0.0f32;
                for (s, &cnt) in tally.iter().enumerate() {
                    if cnt != 0 {
                        bits += (cnt as f32) * row[s];
                    }
                }
                if bits < best_bits {
                    best_bits = bits;
                    best_c = ci;
                }
            }
            orig_to_stage1[idx] = best_c;
        }
    }

    // Rebuild final histograms from remapped assignments, and assign empty contexts to nearest neighbor
    // (to maximize MTF/RLE zero runs in the context map!).
    let mut rebuilt = vec![[0u32; 256]; k];
    let mut used = vec![false; k];
    for (idx, tally) in tallies.iter().enumerate() {
        let c = orig_to_stage1[idx];
        if c != usize::MAX {
            used[c] = true;
            for s in 0..256 {
                rebuilt[c][s] += tally[s];
            }
        }
    }
    let mut compact_map = vec![0u8; k];
    let mut trees = Vec::with_capacity(k);
    for (ci, hist) in rebuilt.into_iter().enumerate() {
        if used[ci] {
            compact_map[ci] = trees.len() as u8;
            trees.push(hist);
        }
    }
    if trees.is_empty() {
        return (vec![[0u32; 256]], vec![0u8; n]);
    }
    let mut map = vec![0u8; n];
    let mut last_id = 0u8;
    for i in 0..n {
        if orig_to_stage1[i] != usize::MAX {
            last_id = compact_map[orig_to_stage1[i]];
        }
        map[i] = last_id;
    }
    // Back-fill leading empty contexts with the first non-empty ID for cleaner RLE.
    if let Some(first_nonempty) = orig_to_stage1.iter().position(|&x| x != usize::MAX) {
        let first_id = map[first_nonempty];
        for m in &mut map[..first_nonempty] {
            *m = first_id;
        }
    }
    (trees, map)
}

struct ByteGroup {
    counts: [u32; 256],
    mask: [u64; 4],
    total: usize,
}

impl ByteGroup {
    fn from_counts(counts: &[u32; 256]) -> Option<Self> {
        let mut total = 0usize;
        let mut mask = [0u64; 4];
        for (sym, &c) in counts.iter().enumerate() {
            if c != 0 {
                total += c as usize;
                mask[sym >> 6] |= 1u64 << (sym & 63);
            }
        }
        (total != 0).then_some(Self {
            counts: *counts,
            mask,
            total,
        })
    }

    fn merge_from(&mut self, other: &Self) {
        for w in 0..4 {
            let mut m = other.mask[w];
            self.mask[w] |= m;
            let base = w << 6;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let sym = base | bit;
                self.counts[sym] += other.counts[sym];
            }
        }
        self.total += other.total;
    }
}

#[inline]
fn byte_merge_cost(a: &ByteGroup, b: &ByteGroup, sym_cost: f64, table: &[f64]) -> f64 {
    let mut delta =
        xlog2x(a.total + b.total, table) - xlog2x(a.total, table) - xlog2x(b.total, table);
    for w in 0..4 {
        let mut overlap = a.mask[w] & b.mask[w];
        let base = w << 6;
        while overlap != 0 {
            let bit = overlap.trailing_zeros() as usize;
            overlap &= overlap - 1;
            let sym = base | bit;
            let ca = a.counts[sym] as usize;
            let cb = b.counts[sym] as usize;
            delta -= xlog2x(ca + cb, table) - xlog2x(ca, table) - xlog2x(cb, table) + sym_cost;
        }
    }
    delta
}

fn cluster_byte_batch(
    tallies: &[[u32; 256]],
    max_clusters: usize,
    table: &[f64],
) -> (Vec<ByteGroup>, Vec<usize>) {
    const SYMBOL_COST: f64 = 7.5;
    let mut groups: Vec<ByteGroup> = Vec::with_capacity(tallies.len());
    let mut members: Vec<Vec<usize>> = Vec::with_capacity(tallies.len());
    let mut orig_map = vec![usize::MAX; tallies.len()];

    for (idx, counts) in tallies.iter().enumerate() {
        if let Some(g) = ByteGroup::from_counts(counts) {
            members.push(vec![idx]);
            groups.push(g);
        }
    }
    let size = groups.len();
    if size == 0 {
        return (Vec::new(), orig_map);
    }
    if size == 1 {
        for &idx in &members[0] {
            orig_map[idx] = 0;
        }
        return (groups, orig_map);
    }

    let mut pairs = vec![f64::INFINITY; size * size];
    let mut row_min = vec![(f64::INFINITY, 0usize); size];
    for a in 0..size {
        let mut best_c = f64::INFINITY;
        let mut best_b = 0;
        let row = a * size;
        for b in a + 1..size {
            let c = byte_merge_cost(&groups[a], &groups[b], SYMBOL_COST, table);
            pairs[row + b] = c;
            if c < best_c {
                best_c = c;
                best_b = b;
            }
        }
        row_min[a] = (best_c, best_b);
    }

    let mut num_active = size;
    while num_active > 1 {
        let mut best_a = 0;
        let mut best_b = 0;
        let mut best_cost = f64::INFINITY;
        for a in 0..size {
            if groups[a].total != 0 && row_min[a].0 < best_cost {
                best_cost = row_min[a].0;
                best_a = a;
                best_b = row_min[a].1;
            }
        }
        if num_active <= max_clusters && best_cost >= 0.0 {
            break;
        }
        let (a, b) = (best_a, best_b);
        let (previous, losing) = groups.split_at_mut(b);
        previous[a].merge_from(&losing[0]);
        losing[0].total = 0;
        let mut moved = std::mem::take(&mut members[b]);
        members[a].append(&mut moved);
        row_min[b] = (f64::INFINITY, 0);
        num_active -= 1;

        for other in 0..b {
            pairs[other * size + b] = f64::INFINITY;
        }
        let mut new_a_min = f64::INFINITY;
        let mut new_a_partner = 0;
        let row_a = a * size;
        for other in a + 1..size {
            if groups[other].total != 0 {
                let c = byte_merge_cost(&groups[a], &groups[other], SYMBOL_COST, table);
                pairs[row_a + other] = c;
                if c < new_a_min {
                    new_a_min = c;
                    new_a_partner = other;
                }
            } else {
                pairs[row_a + other] = f64::INFINITY;
            }
        }
        row_min[a] = (new_a_min, new_a_partner);

        for other in 0..b {
            if other == a || groups[other].total == 0 {
                continue;
            }
            let row_o = other * size;
            if other < a {
                let c = byte_merge_cost(&groups[other], &groups[a], SYMBOL_COST, table);
                pairs[row_o + a] = c;
                let (cur_min, cur_partner) = row_min[other];
                if cur_partner == a || cur_partner == b {
                    let mut m = f64::INFINITY;
                    let mut p = 0;
                    for col in other + 1..size {
                        let v = pairs[row_o + col];
                        if v < m {
                            m = v;
                            p = col;
                        }
                    }
                    row_min[other] = (m, p);
                } else if c < cur_min {
                    row_min[other] = (c, a);
                }
            } else if row_min[other].1 == b {
                let mut m = f64::INFINITY;
                let mut p = 0;
                for col in other + 1..size {
                    let v = pairs[row_o + col];
                    if v < m {
                        m = v;
                        p = col;
                    }
                }
                row_min[other] = (m, p);
            }
        }
    }

    let mut out_groups = Vec::with_capacity(num_active);
    for (g, mems) in groups.into_iter().zip(members) {
        if g.total != 0 {
            let id = out_groups.len();
            for idx in mems {
                orig_map[idx] = id;
            }
            out_groups.push(g);
        }
    }
    (out_groups, orig_map)
}

/// Fast clustered bit-cost estimate for a single 64-context literal block mode.
pub(super) fn estimate_clustered_mode_cost(tallies: &[[u32; 256]; 64]) -> f64 {
    let table = xlog2x_table();
    let (groups, _) = cluster_byte_batch(tallies, 16, table);
    let mut est = 0.0f64;
    for g in &groups {
        let mut sx = 0.0f64;
        let mut nz = 0usize;
        for &c in &g.counts {
            if c != 0 {
                nz += 1;
                sx += xlog2x(c as usize, table);
            }
        }
        est += xlog2x(g.total, table) - sx + (nz as f64) * 5.0 + 32.0;
    }
    est
}

/// Cluster arbitrary-alphabet histograms (e.g. distance histograms across block types * 4 contexts).
pub(super) fn cluster_generic_histograms(
    tallies: &[Vec<u32>],
    alphabet: usize,
    max_trees: usize,
) -> (Vec<Vec<u32>>, Vec<u8>) {
    let n = tallies.len();
    if n == 0 {
        return (vec![vec![0u32; alphabet]], Vec::new());
    }
    let table = xlog2x_table();
    const SYM_COST: f64 = 7.5;

    let mut groups: Vec<SparseHist> = Vec::with_capacity(n);
    let mut members: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut orig_map = vec![usize::MAX; n];

    for (idx, counts) in tallies.iter().enumerate() {
        let h = SparseHist::from_counts(counts.clone(), SYM_COST, table);
        if h.total != 0 {
            members.push(vec![idx]);
            groups.push(h);
        }
    }
    let size = groups.len();
    if size == 0 {
        return (vec![vec![0u32; alphabet]], vec![0u8; n]);
    }
    if size == 1 {
        return (vec![groups[0].counts.clone()], vec![0u8; n]);
    }

    let mut active = vec![true; size];
    let mut num_active = size;
    let mut pairs = vec![f64::INFINITY; size * size];
    for a in 0..size {
        for b in a + 1..size {
            pairs[a * size + b] = groups[a].merge_delta(&groups[b], SYM_COST, table);
        }
    }
    while num_active > 1 {
        let mut best_a = 0;
        let mut best_b = 0;
        let mut best_d = f64::INFINITY;
        for a in 0..size {
            if !active[a] {
                continue;
            }
            let row = a * size;
            for b in a + 1..size {
                if active[b] && pairs[row + b] < best_d {
                    best_d = pairs[row + b];
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if num_active <= max_trees && best_d >= 0.0 {
            break;
        }
        let (left, right) = groups.split_at_mut(best_b);
        left[best_a].add_assign(&right[0], SYM_COST, table);
        let mut moved = std::mem::take(&mut members[best_b]);
        members[best_a].append(&mut moved);
        active[best_b] = false;
        num_active -= 1;
        for other in 0..size {
            if !active[other] || other == best_a {
                continue;
            }
            let (lo, hi) = if other < best_a {
                (other, best_a)
            } else {
                (best_a, other)
            };
            pairs[lo * size + hi] = groups[lo].merge_delta(&groups[hi], SYM_COST, table);
        }
    }

    // Exact-cost pairwise merge polish on the surviving distance clusters.
    let mut exact_costs: Vec<usize> = groups
        .iter()
        .zip(&active)
        .map(|(g, &act)| if act { exact_tree_cost(&g.counts, 15) } else { 0 })
        .collect();
    let mut merged_buf = vec![0u32; alphabet];
    while num_active > 1 {
        let mut best: Option<(usize, usize, usize)> = None;
        for a in 0..size {
            if !active[a] {
                continue;
            }
            for b in a + 1..size {
                if !active[b] || pairs[a * size + b] >= 120.0 {
                    continue;
                }
                for i in 0..alphabet {
                    merged_buf[i] = groups[a].counts[i] + groups[b].counts[i];
                }
                let mc = exact_tree_cost(&merged_buf, 15);
                if mc <= exact_costs[a] + exact_costs[b] + 12 {
                    let saving = (exact_costs[a] + exact_costs[b] + 12) - mc;
                    if best.map_or(true, |(_, _, s)| saving > s) {
                        best = Some((a, b, saving));
                    }
                }
            }
        }
        let Some((a, b, _)) = best else {
            break;
        };
        let (left, right) = groups.split_at_mut(b);
        left[a].add_assign(&right[0], SYM_COST, table);
        let mut moved = std::mem::take(&mut members[b]);
        members[a].append(&mut moved);
        exact_costs[a] = exact_tree_cost(&groups[a].counts, 15);
        active[b] = false;
        num_active -= 1;
        for other in 0..size {
            if !active[other] || other == a {
                continue;
            }
            let (lo, hi) = if other < a { (other, a) } else { (a, other) };
            pairs[lo * size + hi] = groups[lo].merge_delta(&groups[hi], SYM_COST, table);
        }
    }

    let mut out_trees = Vec::with_capacity(num_active);
    for ((g, mems), act) in groups.into_iter().zip(members).zip(active) {
        if act {
            let id = out_trees.len();
            for idx in mems {
                orig_map[idx] = id;
            }
            out_trees.push(g.counts);
        }
    }

    let mut map = vec![0u8; n];
    let mut last_id = 0u8;
    for i in 0..n {
        if orig_map[i] != usize::MAX {
            last_id = orig_map[i] as u8;
        }
        map[i] = last_id;
    }
    if let Some(first_nonempty) = orig_map.iter().position(|&x| x != usize::MAX) {
        let first_id = map[first_nonempty];
        for m in &mut map[..first_nonempty] {
            *m = first_id;
        }
    }
    (out_trees, map)
}

/// Encode a Brotli context map, choosing the smallest among raw/MTF and Zero-RLE (`max_run` 0..=16).
pub(super) fn write_context_map_optimal(map: &[u8], count: usize) -> Writer {
    let mut best = Writer::default();
    format::write_count(&mut best, count);
    if count <= 1 {
        return best;
    }

    let mtf = move_to_front(map);
    let mut best_bits = usize::MAX;
    let mut best_cfg = (false, 0usize);

    for (use_mtf, seq) in [(false, map), (true, mtf.as_slice())] {
        let max_zero_run = longest_zero_run(seq);
        let max_rle_try = if max_zero_run >= 2 {
            (max_zero_run.ilog2() as usize).min(16)
        } else {
            0
        };
        for max_run in 0..=max_rle_try {
            let bits = context_map_cost(seq, count, max_run);
            if bits < best_bits {
                best_bits = bits;
                best_cfg = (use_mtf, max_run);
            }
        }
    }

    let (use_mtf, max_run) = best_cfg;
    let seq = if use_mtf { mtf.as_slice() } else { map };
    write_context_map_with_cfg(seq, count, max_run, use_mtf)
}

fn move_to_front(map: &[u8]) -> Vec<u8> {
    let mut front: [u8; 256] = std::array::from_fn(|i| i as u8);
    let mut out = Vec::with_capacity(map.len());
    for &val in map {
        let pos = front.iter().position(|&x| x == val).unwrap();
        out.push(pos as u8);
        front[..=pos].rotate_right(1);
    }
    out
}

fn longest_zero_run(seq: &[u8]) -> usize {
    let mut best = 0usize;
    let mut cur = 0usize;
    for &b in seq {
        if b == 0 {
            cur += 1;
            if cur > best {
                best = cur;
            }
        } else {
            cur = 0;
        }
    }
    best
}

fn context_map_cost(seq: &[u8], count: usize, max_run: usize) -> usize {
    let alpha = count + max_run;
    let mut tally = vec![0u32; alpha];
    let mut extra_bits = 0usize;
    let mut i = 0;
    while i < seq.len() {
        let v = usize::from(seq[i]);
        if v == 0 && max_run > 0 {
            let mut run = 1;
            while i + run < seq.len() && seq[i + run] == 0 {
                run += 1;
            }
            i += run;
            while run >= 2 {
                let k = (run.ilog2() as usize).min(max_run);
                let chunk = if k == max_run && run >= (1usize << (max_run + 1)) {
                    (1usize << (max_run + 1)) - 1
                } else {
                    run
                };
                tally[k] += 1;
                extra_bits += k;
                run -= chunk;
            }
            if run == 1 {
                tally[0] += 1;
            }
        } else {
            tally[if v == 0 { 0 } else { v + max_run }] += 1;
            i += 1;
        }
    }
    let rle_header = if max_run == 0 { 1 } else { 5 };
    rle_header + exact_tree_cost(&tally, 15) + extra_bits + 1
}

fn write_context_map_with_cfg(seq: &[u8], count: usize, max_run: usize, use_mtf: bool) -> Writer {
    let alpha = count + max_run;
    let mut tally = vec![0u32; alpha];
    let mut tokens: Vec<(usize, u32, u8)> = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        let v = usize::from(seq[i]);
        if v == 0 && max_run > 0 {
            let mut run = 1;
            while i + run < seq.len() && seq[i + run] == 0 {
                run += 1;
            }
            i += run;
            while run >= 2 {
                let k = (run.ilog2() as usize).min(max_run);
                let chunk = if k == max_run && run >= (1usize << (max_run + 1)) {
                    (1usize << (max_run + 1)) - 1
                } else {
                    run
                };
                let extra = (chunk - (1usize << k)) as u32;
                tally[k] += 1;
                tokens.push((k, extra, k as u8));
                run -= chunk;
            }
            if run == 1 {
                tally[0] += 1;
                tokens.push((0, 0, 0));
            }
        } else {
            let sym = if v == 0 { 0 } else { v + max_run };
            tally[sym] += 1;
            tokens.push((sym, 0, 0));
            i += 1;
        }
    }

    let mut bits = Writer::default();
    format::write_count(&mut bits, count);
    if max_run == 0 {
        bits.put(0, 1);
    } else {
        bits.put(1, 1);
        bits.put((max_run - 1) as u32, 4);
    }
    let model = Codebook::new(&tally, 15);
    model.write(&mut bits);
    for (sym, extra, width) in tokens {
        model.put(&mut bits, sym);
        if width != 0 {
            bits.put(extra, width);
        }
    }
    bits.put(u32::from(use_mtf), 1);
    bits
}
