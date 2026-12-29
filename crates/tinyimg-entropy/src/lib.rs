//! Canonical prefix codes and least-significant-bit-first bit writing.

#![forbid(unsafe_code)]

const ABSENT: usize = usize::MAX;
const ABSENT_U16: u16 = u16::MAX;
const SMALL_MAX: usize = 32;
const STACK_MAX: usize = 288;

/// Builds length-limited Huffman widths for the byte alphabet.
pub fn byte_code_lengths(counts: &[u32; 256], limit: u8) -> Option<[u8; 256]> {
    if !(1..=15).contains(&limit)
        || counts.iter().map(|&count| u64::from(count)).sum::<u64>() > u32::MAX as u64
    {
        return None;
    }
    let mut lengths = [0u8; 256];
    build_lengths_stack::<STACK_MAX, { STACK_MAX * 2 }>(counts, limit, true, &mut lengths)
        .then_some(lengths)
}

/// Builds length-limited Huffman widths for a caller's symbol alphabet.
pub fn prefix_code_lengths(counts: &[u32], limit: u8) -> Option<Vec<u8>> {
    if counts.is_empty()
        || !(1..=15).contains(&limit)
        || counts.iter().map(|&count| u64::from(count)).sum::<u64>() > u32::MAX as u64
    {
        return None;
    }
    build_lengths(counts, limit, true)
}

#[derive(Clone, Default)]
pub struct BitWriter {
    pub output: Vec<u8>,
    pub pending: u64,
    pub bits: u8,
}

impl BitWriter {
    #[inline(always)]
    pub fn put(&mut self, value: u16, width: u8) {
        self.pending |= u64::from(value) << self.bits;
        self.bits += width;
        if self.bits >= 16 {
            self.output
                .extend_from_slice(&(self.pending as u16).to_le_bytes());
            self.pending >>= 16;
            self.bits -= 16;
        }
        if self.bits >= 8 {
            self.output.push(self.pending as u8);
            self.pending >>= 8;
            self.bits -= 8;
        }
    }

    /// Buffers bits in the 64-bit accumulator and flushes 4 bytes at a time.
    /// Call `flush_bytes` or `align` before inspecting `output` or `bits < 8`.
    #[inline(always)]
    pub fn put_buffered(&mut self, value: u16, width: u8) {
        self.pending |= u64::from(value) << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.output
                .extend_from_slice(&(self.pending as u32).to_le_bytes());
            self.pending >>= 32;
            self.bits -= 32;
        }
    }

    /// Flushes all whole bytes from the accumulator so `self.bits < 8`.
    #[inline(always)]
    pub fn flush_bytes(&mut self) {
        if self.bits >= 32 {
            self.output
                .extend_from_slice(&(self.pending as u32).to_le_bytes());
            self.pending >>= 32;
            self.bits -= 32;
        }
        if self.bits >= 16 {
            self.output
                .extend_from_slice(&(self.pending as u16).to_le_bytes());
            self.pending >>= 16;
            self.bits -= 16;
        }
        if self.bits >= 8 {
            self.output.push(self.pending as u8);
            self.pending >>= 8;
            self.bits -= 8;
        }
    }

    /// Appends a slice of whole bytes at the current bit offset, flushing 4 bytes at a time.
    #[inline]
    pub fn put_bytes(&mut self, bytes: &[u8]) {
        self.flush_bytes();
        if self.bits == 0 {
            self.output.extend_from_slice(bytes);
            return;
        }
        self.output.reserve(bytes.len());
        let shift = self.bits;
        let mut pending = self.pending;
        let chunks = bytes.chunks_exact(4);
        let remainder = chunks.remainder();
        for chunk in chunks {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            pending |= u64::from(word) << shift;
            self.output
                .extend_from_slice(&(pending as u32).to_le_bytes());
            pending >>= 32;
        }
        for &byte in remainder {
            pending |= u64::from(byte) << shift;
            self.output.push(pending as u8);
            pending >>= 8;
        }
        self.pending = pending;
    }

    #[inline(always)]
    pub fn align(&mut self) {
        self.flush_bytes();
        if self.bits != 0 {
            self.output.push(self.pending as u8);
            self.pending = 0;
            self.bits = 0;
        }
    }
}

pub struct Huffman {
    pub lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Huffman {
    pub fn from_lengths(lengths: Vec<u8>) -> Self {
        let mut counts = [0u16; 16];
        for &length in &lengths {
            if length != 0 {
                counts[usize::from(length)] += 1;
            }
        }
        let mut next = [0u16; 16];
        for length in 1..next.len() {
            next[length] = (next[length - 1] + counts[length - 1]) << 1;
        }

        let mut codes = vec![0u16; lengths.len()];
        for (code_out, &length) in codes.iter_mut().zip(&lengths) {
            if length != 0 {
                let code = &mut next[usize::from(length)];
                // Reverse the canonical code for a least-significant-bit-first writer.
                *code_out = code.reverse_bits() >> (16 - length);
                *code += 1;
            }
        }
        Self { lengths, codes }
    }

    pub fn from_counts(counts: &[u32], max_length: u8) -> Option<Self> {
        Some(Self::from_lengths(build_lengths(counts, max_length, false)?))
    }

    pub fn from_counts_bounded(counts: &[u32], max_length: u8) -> Option<Self> {
        Some(Self::from_lengths(build_lengths(counts, max_length, true)?))
    }

    #[inline(always)]
    pub fn write(&self, writer: &mut BitWriter, symbol: usize) {
        debug_assert_ne!(self.lengths[symbol], 0);
        writer.put(self.codes[symbol], self.lengths[symbol]);
    }

    #[inline(always)]
    pub fn write_buffered(&self, writer: &mut BitWriter, symbol: usize) {
        debug_assert_ne!(self.lengths[symbol], 0);
        writer.put_buffered(self.codes[symbol], self.lengths[symbol]);
    }

    #[inline]
    pub fn encoded_bits(&self, counts: &[u32]) -> usize {
        counts
            .iter()
            .zip(&self.lengths)
            .map(|(&count, &length)| count as usize * usize::from(length))
            .sum()
    }
}

fn build_lengths(counts: &[u32], max_length: u8, bounded: bool) -> Option<Vec<u8>> {
    let n = counts.len();
    if n <= SMALL_MAX {
        let mut buf = [0u8; SMALL_MAX];
        let ok = build_lengths_stack::<SMALL_MAX, { SMALL_MAX * 2 }>(
            counts,
            max_length,
            bounded,
            &mut buf[..n],
        );
        return ok.then(|| buf[..n].to_vec());
    }
    if n <= STACK_MAX {
        let mut buf = [0u8; STACK_MAX];
        let ok = build_lengths_stack::<STACK_MAX, { STACK_MAX * 2 }>(
            counts,
            max_length,
            bounded,
            &mut buf[..n],
        );
        return ok.then(|| buf[..n].to_vec());
    }
    build_lengths_heap(counts, max_length, bounded)
}

fn build_lengths_stack<const MAX_SYMS: usize, const MAX_NODES: usize>(
    counts: &[u32],
    max_length: u8,
    bounded: bool,
    lengths: &mut [u8],
) -> bool {
    let n = counts.len();
    let mut nodes = [(0u32, 0u16, 0u16); MAX_NODES];
    let mut node_len = 0usize;
    for (symbol, &count) in counts.iter().enumerate() {
        if count != 0 {
            nodes[node_len] = (count, symbol as u16, symbol as u16);
            node_len += 1;
        }
    }
    if node_len <= 1 {
        let symbol = if node_len == 1 {
            nodes[0].1 as usize
        } else {
            0
        };
        if !lengths.is_empty() {
            lengths[symbol] = 1;
        }
        return true;
    }

    nodes[..node_len].sort_unstable();
    let leaf_count = node_len;
    let total_nodes = n + leaf_count - 1;
    let mut parents = [ABSENT_U16; MAX_NODES];
    let mut parent_len = n;
    let mut leaf = 0usize;
    let mut branch = leaf_count;

    // The two cheapest nodes are the heads of the sorted leaves and
    // the branches in creation order. Equal branch weights require
    // equal child weights, which preserve the lowest-symbol tie order.
    for _ in 1..leaf_count {
        let first = if leaf < leaf_count && (branch == node_len || nodes[leaf] <= nodes[branch]) {
            let node = nodes[leaf];
            leaf += 1;
            node
        } else {
            let node = nodes[branch];
            branch += 1;
            node
        };
        let second = if leaf < leaf_count && (branch == node_len || nodes[leaf] <= nodes[branch]) {
            let node = nodes[leaf];
            leaf += 1;
            node
        } else {
            let node = nodes[branch];
            branch += 1;
            node
        };
        let parent = parent_len as u16;
        parents[usize::from(first.2)] = parent;
        parents[usize::from(second.2)] = parent;
        parent_len += 1;
        nodes[node_len] = (first.0 + second.0, first.1.min(second.1), parent);
        node_len += 1;
    }

    debug_assert_eq!(parent_len, total_nodes);
    // A parent is appended after both children, so its depth is available
    // before either child is visited.
    for node in (0..total_nodes).rev() {
        let parent = parents[node];
        if parent == ABSENT_U16 {
            continue;
        }
        let p = usize::from(parent);
        let depth = if parents[p] == ABSENT_U16 {
            1u16
        } else {
            parents[p] + 1
        };
        if depth > u16::from(max_length) {
            lengths.fill(0);
            return bounded && length_limited_into(counts, max_length, lengths);
        }
        if node < n {
            lengths[node] = depth as u8;
        } else {
            parents[node] = depth;
        }
    }
    true
}

fn build_lengths_heap(counts: &[u32], max_length: u8, bounded: bool) -> Option<Vec<u8>> {
    let mut nodes = Vec::with_capacity(counts.len());
    let mut parents = vec![ABSENT; counts.len()];
    let mut lengths = vec![0; counts.len()];
    for (symbol, &count) in counts.iter().enumerate() {
        if count != 0 {
            nodes.push((count, symbol, symbol));
        }
    }
    if nodes.len() <= 1 {
        let symbol = nodes.pop().map_or(0, |(_, symbol, _)| symbol);
        lengths[symbol] = 1;
        return Some(lengths);
    }

    nodes.sort_unstable();
    let leaf_count = nodes.len();
    let mut leaf = 0;
    let mut branch = leaf_count;
    nodes.reserve(leaf_count - 1);
    for _ in 1..leaf_count {
        let mut take = || {
            if leaf < leaf_count && (branch == nodes.len() || nodes[leaf] <= nodes[branch]) {
                let node = nodes[leaf];
                leaf += 1;
                node
            } else {
                let node = nodes[branch];
                branch += 1;
                node
            }
        };
        let (first_count, first_symbol, first) = take();
        let (second_count, second_symbol, second) = take();
        let parent = parents.len();
        parents[first] = parent;
        parents[second] = parent;
        parents.push(ABSENT);
        nodes.push((
            first_count + second_count,
            first_symbol.min(second_symbol),
            parent,
        ));
    }
    for node in (0..parents.len()).rev() {
        let parent = parents[node];
        if parent == ABSENT {
            continue;
        }
        let depth = if parents[parent] == ABSENT {
            1
        } else {
            parents[parent] + 1
        };
        if depth > usize::from(max_length) {
            if !bounded {
                return None;
            }
            lengths.fill(0);
            return length_limited_into(counts, max_length, &mut lengths).then_some(lengths);
        }
        if let Some(length) = lengths.get_mut(node) {
            *length = depth as u8;
        } else {
            parents[node] = depth;
        }
    }
    Some(lengths)
}

// Package-merge constructs an optimal tree under the width limit.
fn length_limited_into(counts: &[u32], max_length: u8, lengths: &mut [u8]) -> bool {
    const PACKAGE: u32 = u32::MAX;
    #[derive(Clone, Copy)]
    struct Item {
        weight: u64,
        symbol: u32,
    }
    let mut leaves: Vec<Item> = counts
        .iter()
        .enumerate()
        .filter_map(|(symbol, &count)| {
            (count != 0).then_some(Item {
                weight: u64::from(count),
                symbol: symbol as u32,
            })
        })
        .collect();
    if max_length == 0 || usize::from(max_length) > 16 || leaves.len() > (1usize << max_length) {
        return false;
    }
    leaves.sort_unstable_by_key(|leaf| (leaf.weight, leaf.symbol));
    let required = 2 * leaves.len() - 2;
    let depth = usize::from(max_length);
    // Single flat allocation holding all package-merge levels.
    let mut flat = Vec::with_capacity(depth * required.max(leaves.len()));
    let mut level_ranges = [(0usize, 0usize); 16];
    flat.extend_from_slice(&leaves);
    level_ranges[0] = (0, leaves.len());
    for lvl in 1..depth {
        let (prev_start, prev_end) = level_ranges[lvl - 1];
        let prev_pairs = (prev_end - prev_start) / 2;
        let cur_start = flat.len();
        let mut li = 0usize;
        let mut pi = 0usize;
        let leaf_len = leaves.len();
        while flat.len() - cur_start < required {
            let take_leaf = if li < leaf_len && pi < prev_pairs {
                let pkg_weight =
                    flat[prev_start + 2 * pi].weight + flat[prev_start + 2 * pi + 1].weight;
                leaves[li].weight <= pkg_weight
            } else if li < leaf_len {
                true
            } else if pi < prev_pairs {
                false
            } else {
                break;
            };
            if take_leaf {
                flat.push(leaves[li]);
                li += 1;
            } else {
                let pkg_weight =
                    flat[prev_start + 2 * pi].weight + flat[prev_start + 2 * pi + 1].weight;
                flat.push(Item {
                    weight: pkg_weight,
                    symbol: PACKAGE,
                });
                pi += 1;
            }
        }
        level_ranges[lvl] = (cur_start, flat.len());
    }
    let mut take = required;
    for lvl in (0..depth).rev() {
        let (start, _) = level_ranges[lvl];
        let mut below = 0usize;
        for item in &flat[start..start + take] {
            if item.symbol != PACKAGE {
                lengths[item.symbol as usize] += 1;
            } else {
                below += 2;
            }
        }
        take = below;
    }
    debug_assert_eq!(take, 0);
    true
}

#[cfg(test)]
mod tests {
    use super::{build_lengths_heap, byte_code_lengths, BitWriter, Huffman};

    #[test]
    fn finds_the_optimal_tree_with_a_length_limit() {
        let counts = [1, 1, 0, 2, 3, 5, 8];
        assert!(Huffman::from_counts(&counts, 3).is_none());
        let tree = Huffman::from_counts_bounded(&counts, 3).unwrap();
        // The only complete shape for six leaves at depth three has two
        // two-bit codes and four three-bit codes.
        assert_eq!(tree.lengths, [3, 3, 0, 3, 3, 2, 2]);
        assert_eq!(tree.encoded_bits(&counts), 47);
    }

    #[test]
    fn stack_and_heap_huffman_agree_across_sizes() {
        for n in [1usize, 2, 7, 19, 30, 32, 33, 256, 286, 288] {
            let mut counts = vec![0u32; n];
            let mut state = (n as u32).wrapping_mul(0x9e37_79b9) ^ 0x1234_5678;
            for c in &mut counts {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *c = if (state & 3) == 0 { 0 } else { (state % 500) + 1 };
            }
            for limit in [7u8, 11, 15] {
                if n <= (1usize << limit) {
                    let stack = Huffman::from_counts_bounded(&counts, limit).unwrap();
                    let heap = build_lengths_heap(&counts, limit, true).unwrap();
                    assert_eq!(stack.lengths, heap, "mismatch for n={n}, limit={limit}");
                }
            }
            if n == 256 {
                let arr: [u32; 256] = counts.as_slice().try_into().unwrap();
                let direct = byte_code_lengths(&arr, 11).unwrap();
                let heap = build_lengths_heap(&counts, 11, true).unwrap();
                assert_eq!(direct.as_slice(), heap.as_slice());
            }
        }
    }

    #[test]
    fn buffered_and_byte_writers_match_put() {
        let mut a = BitWriter::default();
        let mut b = BitWriter::default();
        let mut state = 0xdead_beefu32;
        for _ in 0..200 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let width = ((state % 16) + 1) as u8;
            let val = (state >> 8) as u16 & ((1u32 << width) - 1) as u16;
            a.put(val, width);
            b.put_buffered(val, width);
        }
        b.flush_bytes();
        assert_eq!(a.output, b.output);
        assert_eq!(a.bits, b.bits);
        assert_eq!(a.pending, b.pending);

        let payload: Vec<u8> = (0..37u8).map(|i| i.wrapping_mul(73)).collect();
        for &byte in &payload {
            a.put(u16::from(byte), 8);
        }
        b.put_bytes(&payload);
        a.align();
        b.align();
        assert_eq!(a.output, b.output);
    }
}

// Shared WebP VP8L and JPEG XL Modular spatial distance codes.
pub const SPATIAL_DISTANCES: [(isize, isize); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];
