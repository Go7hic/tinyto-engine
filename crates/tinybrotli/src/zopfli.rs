//! Binary-tree match finder (Brotli H10-style) and multi-pass Zopfli shortest-path DP parser.

use super::{
    decode::{byte_before, context},
    dictionary,
    encode::{copy_code, encode_distance_sym, insert_code},
    format::{self, COPY_BITS, INSERT_BITS},
    matches::{fixup_recent, Command},
};

const MISSING: u32 = u32::MAX;
const HASH4_BITS: u32 = 18;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH3_BITS: u32 = 16;
const HASH3_SIZE: usize = 1 << HASH3_BITS;

/// Compact 8-byte match candidate.
/// - `length_and_delta`: low 24 bits = actual output bytes matched (`out_len`),
///   high 8 bits = signed `copy_code_len - out_len` (`0` for normal history matches).
/// - `distance`: history distance (`<= max_hist`) or static dictionary distance (`> max_hist`).
#[derive(Clone, Copy)]
pub(super) struct MatchCand {
    length_and_delta: u32,
    distance: u32,
}

impl MatchCand {
    #[inline(always)]
    fn history(length: usize, distance: usize) -> Self {
        Self {
            length_and_delta: length as u32,
            distance: distance as u32,
        }
    }

    #[inline(always)]
    fn dict(out_len: usize, copy_code_len: usize, distance: usize) -> Self {
        let delta = (copy_code_len as isize - out_len as isize) as i8 as u8;
        Self {
            length_and_delta: (out_len as u32) | (u32::from(delta) << 24),
            distance: distance as u32,
        }
    }

    #[inline(always)]
    fn out_len(self) -> usize {
        (self.length_and_delta & 0x00FF_FFFF) as usize
    }

    #[inline(always)]
    fn copy_code_len(self) -> usize {
        let out = self.out_len() as isize;
        let delta = (self.length_and_delta >> 24) as u8 as i8 as isize;
        (out + delta) as usize
    }

    #[inline(always)]
    fn distance(self) -> usize {
        self.distance as usize
    }
}

/// Precomputed Pareto match list for every byte position in a meta-block.
pub(super) struct MatchStore {
    pub(super) offsets: Vec<u32>,
    pub(super) cands: Vec<MatchCand>,
}

/// Learned entropy cost model from a previous encoding pass, used by Zopfli DP.
pub(super) struct BlockCostModel {
    pub(super) lit_segments: Vec<(usize, u8)>,
    pub(super) lit_modes: Vec<u8>,
    pub(super) lit_map: Vec<u8>,
    pub(super) lit_costs: Vec<[f32; 256]>,
    pub(super) cmd_segments: Vec<(usize, u8)>,
    pub(super) cmd_costs: Vec<[f32; 704]>,
    pub(super) direct: usize,
    pub(super) postfix: u8,
    pub(super) dist_segments: Vec<(usize, u8)>,
    pub(super) dist_map: Vec<u8>,
    pub(super) dist_costs: Vec<Vec<f32>>,
}

#[inline(always)]
fn hash4(data: &[u8], pos: usize) -> usize {
    let w = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
    ((u64::from(w).wrapping_mul(0x1e35_a7bd_9e37_79b1)) >> (64 - HASH4_BITS)) as usize
}

#[inline(always)]
fn hash3(data: &[u8], pos: usize) -> usize {
    let v = u32::from(data[pos])
        | (u32::from(data[pos + 1]) << 8)
        | (u32::from(data[pos + 2]) << 16);
    ((v.wrapping_mul(0x1e35_a7bd)) >> (32 - HASH3_BITS)) as usize
}

#[inline(always)]
fn common_prefix(left: &[u8], right: &[u8]) -> usize {
    let mut length = 0;
    for (a, b) in left.chunks_exact(8).zip(right.chunks_exact(8)) {
        let diff =
            u64::from_le_bytes(a.try_into().unwrap()) ^ u64::from_le_bytes(b.try_into().unwrap());
        if diff != 0 {
            return length + (diff.trailing_zeros() as usize >> 3);
        }
        length += 8;
    }
    length
        + left[length..]
            .iter()
            .zip(&right[length..])
            .take_while(|(a, b)| a == b)
            .count()
}

/// Binary search tree match finder (Brotli H10 / LZMA style) + 3-byte short-match hash.
pub(super) struct BtFinder {
    window_limit: usize,
    tree_size: usize,
    tree_mask: usize,
    max_depth: usize,
    nice_len: usize,
    use_dict: bool,
    roots: Vec<u32>,
    forest: Vec<u32>,
    hash3: Vec<[u32; 4]>,
    hash2: Vec<u32>,
}

impl BtFinder {
    pub(super) fn new(
        window_limit: usize,
        max_depth: usize,
        nice_len: usize,
        use_dict: bool,
    ) -> Self {
        let tree_size = window_limit.next_power_of_two().clamp(1 << 10, 1 << 22);
        Self {
            window_limit,
            tree_size,
            tree_mask: tree_size - 1,
            max_depth,
            nice_len,
            use_dict,
            roots: vec![MISSING; HASH4_SIZE],
            forest: vec![MISSING; tree_size * 2],
            hash3: vec![[MISSING; 4]; HASH3_SIZE],
            hash2: vec![MISSING; 1 << 16],
        }
    }

    /// Insert `pos` into the BST without collecting matches (used for warmup or skipping uniform runs).
    fn insert_only(&mut self, data: &[u8], pos: usize, end: usize) {
        if pos + 2 <= end {
            let h2 = usize::from(data[pos]) | (usize::from(data[pos + 1]) << 8);
            self.hash2[h2] = pos as u32;
        }
        if pos + 3 <= end {
            let h3 = hash3(data, pos);
            let s = self.hash3[h3];
            self.hash3[h3] = [pos as u32, s[0], s[1], s[2]];
        }
        if pos + 4 > end {
            return;
        }
        let h4 = hash4(data, pos);
        let mut cur = self.roots[h4];
        self.roots[h4] = pos as u32;
        let bt_min_pos = pos.saturating_sub(self.window_limit.min(self.tree_size - 1));
        let mut left_slot = (pos & self.tree_mask) * 2;
        let mut right_slot = left_slot + 1;
        let mut left_len = 0usize;
        let mut right_len = 0usize;
        let max_len = end - pos;

        for _ in 0..self.max_depth.min(32) {
            if cur == MISSING || (cur as usize) < bt_min_pos {
                self.forest[left_slot] = MISSING;
                self.forest[right_slot] = MISSING;
                return;
            }
            let cur_pos = cur as usize;
            let cur_node = (cur_pos & self.tree_mask) * 2;
            let mut len = left_len.min(right_len);
            if len < max_len {
                len += common_prefix(&data[cur_pos + len..], &data[pos + len..end]);
            }
            if len >= self.nice_len || len == max_len {
                self.forest[left_slot] = self.forest[cur_node];
                self.forest[right_slot] = self.forest[cur_node + 1];
                return;
            }
            if data[cur_pos + len] < data[pos + len] {
                self.forest[left_slot] = cur;
                left_slot = cur_node + 1;
                cur = self.forest[left_slot];
                left_len = len;
            } else {
                self.forest[right_slot] = cur;
                right_slot = cur_node;
                cur = self.forest[right_slot];
                right_len = len;
            }
        }
        self.forest[left_slot] = MISSING;
        self.forest[right_slot] = MISSING;
    }

    /// Precompute all Pareto-optimal history + 3-byte + static-dictionary matches for `block_start..block_end`.
    pub(super) fn build_matches(
        &mut self,
        data: &[u8],
        block_start: usize,
        block_end: usize,
    ) -> MatchStore {
        let n = block_end - block_start;
        let mut offsets = Vec::with_capacity(n + 1);
        let mut cands = Vec::with_capacity(n * 3);
        let mut dict_buf = Vec::with_capacity(8);
        let bt_limit = self.window_limit.min(self.tree_size - 1);

        let mut i = 0usize;
        while i < n {
            let pos = block_start + i;
            offsets.push(cands.len() as u32);
            let max_len = block_end - pos;

            // Fast-path for long uniform runs (e.g. zero padding in binaries).
            if max_len >= 64 {
                let b = data[pos];
                let w = u64::from_ne_bytes([b; 8]);
                if u64::from_ne_bytes(data[pos..pos + 8].try_into().unwrap()) == w
                    && u64::from_ne_bytes(data[pos + 8..pos + 16].try_into().unwrap()) == w
                    && pos > 0
                    && data[pos - 1] == b
                {
                    let mut run = 16usize;
                    while run + 8 <= max_len
                        && u64::from_ne_bytes(data[pos + run..pos + run + 8].try_into().unwrap())
                            == w
                    {
                        run += 8;
                    }
                    while run < max_len && data[pos + run] == b {
                        run += 1;
                    }
                    if run >= 32 {
                        cands.push(MatchCand::history(run, 1));
                        // Index head + tail of the run and skip interior.
                        self.insert_only(data, pos, block_end);
                        let skip = run.saturating_sub(8);
                        for k in 1..skip {
                            offsets.push(cands.len() as u32);
                            if k < 4 {
                                self.insert_only(data, pos + k, block_end);
                            }
                        }
                        i += skip;
                        continue;
                    }
                }
            }

            // 0. Close 2-byte match check (distance <= 32, helps structured binaries & tables).
            let min_pos = pos.saturating_sub(self.window_limit);
            let mut best_len = 1usize;
            if max_len >= 2 {
                let h2 = usize::from(data[pos]) | (usize::from(data[pos + 1]) << 8);
                let prev2 = self.hash2[h2];
                self.hash2[h2] = pos as u32;
                if prev2 != MISSING {
                    let p = prev2 as usize;
                    if p >= min_pos && pos - p <= 32 {
                        let len = if max_len >= 3 && data[p + 2] == data[pos + 2] {
                            3 + common_prefix(&data[p + 3..], &data[pos + 3..block_end])
                        } else {
                            2
                        };
                        best_len = len;
                        cands.push(MatchCand::history(len, pos - p));
                    }
                }
            }

            // 1. 3-byte hash check for short matches.
            best_len = best_len.max(2);
            if max_len >= 3 {
                let h3 = hash3(data, pos);
                let slots = self.hash3[h3];
                self.hash3[h3] = [pos as u32, slots[0], slots[1], slots[2]];
                for &p32 in &slots {
                    if p32 == MISSING {
                        break;
                    }
                    let p = p32 as usize;
                    if p < min_pos {
                        break;
                    }
                    if data[p] == data[pos]
                        && data[p + 1] == data[pos + 1]
                        && data[p + 2] == data[pos + 2]
                    {
                        let len = if max_len >= 4 && data[p + 3] == data[pos + 3] {
                            4 + common_prefix(&data[p + 4..], &data[pos + 4..block_end])
                        } else {
                            3
                        };
                        if len > best_len {
                            best_len = len;
                            cands.push(MatchCand::history(len, pos - p));
                        }
                        if best_len >= 4 {
                            break;
                        }
                    }
                }
            }

            // 2. 4-byte BST search + insert.
            if max_len >= 4 {
                let h4 = hash4(data, pos);
                let mut cur = self.roots[h4];
                self.roots[h4] = pos as u32;
                let bt_min_pos = pos.saturating_sub(bt_limit);
                let mut left_slot = (pos & self.tree_mask) * 2;
                let mut right_slot = left_slot + 1;
                let mut left_len = 0usize;
                let mut right_len = 0usize;
                let mut bt_best_len = best_len.max(3);
                let mut spliced = false;

                for _ in 0..self.max_depth {
                    if cur == MISSING || (cur as usize) < bt_min_pos {
                        self.forest[left_slot] = MISSING;
                        self.forest[right_slot] = MISSING;
                        spliced = true;
                        break;
                    }
                    let cur_pos = cur as usize;
                    let cur_node = (cur_pos & self.tree_mask) * 2;
                    let mut len = left_len.min(right_len);
                    if len < max_len {
                        len += common_prefix(&data[cur_pos + len..], &data[pos + len..block_end]);
                    }
                    if len > bt_best_len {
                        bt_best_len = len;
                        cands.push(MatchCand::history(len, pos - cur_pos));
                        if len >= self.nice_len || len == max_len {
                            self.forest[left_slot] = self.forest[cur_node];
                            self.forest[right_slot] = self.forest[cur_node + 1];
                            spliced = true;
                            break;
                        }
                    }
                    if len == max_len {
                        self.forest[left_slot] = self.forest[cur_node];
                        self.forest[right_slot] = self.forest[cur_node + 1];
                        spliced = true;
                        break;
                    }
                    if data[cur_pos + len] < data[pos + len] {
                        self.forest[left_slot] = cur;
                        left_slot = cur_node + 1;
                        cur = self.forest[left_slot];
                        left_len = len;
                    } else {
                        self.forest[right_slot] = cur;
                        right_slot = cur_node;
                        cur = self.forest[right_slot];
                        right_len = len;
                    }
                }
                if !spliced {
                    self.forest[left_slot] = MISSING;
                    self.forest[right_slot] = MISSING;
                }
                best_len = bt_best_len;
            }

            // 3. Static dictionary matches (when history didn't already find a long match).
            if self.use_dict && best_len < 36 && max_len >= 4 {
                dict_buf.clear();
                dictionary::lookup_all(&data[pos..block_end], best_len, &mut dict_buf);
                let max_hist = self.window_limit.min(pos);
                for &(out_len, base_len, word_id) in &dict_buf {
                    let dist = max_hist + 1 + word_id;
                    cands.push(MatchCand::dict(out_len, base_len, dist));
                }
            }

            i += 1;
        }
        offsets.push(cands.len() as u32);
        MatchStore { offsets, cands }
    }
}

/// Fast initial lazy parse over precomputed `MatchStore` to seed Pass 1's exact Huffman models.
pub(super) fn seed_parse(
    data: &[u8],
    block_start: usize,
    block_end: usize,
    window_limit: usize,
    store: &MatchStore,
    recent: &mut [usize; 4],
    lit_bits: usize,
) -> Vec<Command> {
    let n = block_end - block_start;
    let mut commands = Vec::with_capacity(n / 8);
    let mut pending = 0usize;
    let mut i = 0usize;

    let best_at = |idx: usize, rec: &[usize; 4]| -> (usize, usize, usize, usize, Option<usize>) {
        // Returns (saving, out_len, copy_code_len, distance, short_code).
        let abs_pos = block_start + idx;
        let max_hist = window_limit.min(abs_pos);
        let max_len = n - idx;
        let mut best = (0usize, 0usize, 0usize, 0usize, None);

        // Check recent distances first.
        for code in 0..4 {
            let d = rec[code];
            if d > 0 && d <= max_hist && max_len >= 2 {
                let left = &data[abs_pos - d..];
                let right = &data[abs_pos..block_end];
                if left[0] == right[0] && left[1] == right[1] {
                    let len = 2 + common_prefix(&left[2..], &right[2..]);
                    let ov = if code == 0 { 3 } else { 7 };
                    let sav = (len * lit_bits).saturating_sub(ov);
                    if sav > best.0 {
                        best = (sav, len, len, d, Some(code));
                    }
                }
            }
        }

        let start = store.offsets[idx] as usize;
        let end = store.offsets[idx + 1] as usize;
        for &cand in &store.cands[start..end] {
            let out_len = cand.out_len();
            let dist = cand.distance();
            let is_dict = dist > max_hist;
            let short = if is_dict {
                None
            } else {
                (0..16).find(|&c| format::short_distance(rec, c) == Some(dist))
            };
            let ov = match short {
                Some(0) => 3,
                Some(1..=3) => 7,
                Some(_) => 9,
                None if is_dict => 15 + dist.ilog2() as usize,
                None => 12 + dist.ilog2() as usize,
            };
            let sav = (out_len * lit_bits).saturating_sub(ov);
            if sav > best.0 {
                best = (sav, out_len, cand.copy_code_len(), dist, short);
            }
        }
        best
    };

    while i < n {
        let cur = best_at(i, recent);
        if cur.0 == 0 {
            i += 1;
            continue;
        }
        // 1-step lazy lookahead.
        if cur.1 < 64 && i + 1 < n {
            let next = best_at(i + 1, recent);
            if next.0 > cur.0 + lit_bits + 2 {
                i += 1;
                continue;
            }
        }
        let (_, out_len, copy_code_len, dist, short) = cur;
        let abs_pos = block_start + i;
        let max_hist = window_limit.min(abs_pos);
        if dist <= max_hist && short != Some(0) {
            format::push_distance(recent, dist);
        }
        commands.push(Command {
            start: block_start + pending,
            insert: i - pending,
            length: copy_code_len,
            out_len,
            distance: dist,
            short,
        });
        i += out_len;
        pending = i;
    }

    if pending < n {
        commands.push(Command {
            start: block_start + pending,
            insert: n - pending,
            length: 2,
            out_len: 0,
            distance: 0,
            short: None,
        });
    }
    commands
}

#[derive(Clone, Copy)]
struct DpNode {
    cost: f32,
    length_and_delta: u32,
    distance: u32,
    dcode_insert: u32,
    prev_copy: u32,
    shortcut: u32,
}

impl DpNode {
    const INF: Self = Self {
        cost: f32::INFINITY,
        length_and_delta: 0,
        distance: 0,
        dcode_insert: 0,
        prev_copy: 0,
        shortcut: MISSING,
    };
}

#[derive(Clone, Copy)]
struct QueueEntry {
    pos: u32,
    key: f32,
    recent: [u32; 4],
}

#[inline(always)]
fn reconstruct_recent(nodes: &[DpNode], pos: usize, initial_recent: &[usize; 4]) -> [u32; 4] {
    let mut recent = [0u32; 4];
    let mut filled = 0usize;
    let mut p = nodes[pos].shortcut;
    while filled < 4 && p != MISSING {
        let node = nodes[p as usize];
        recent[filled] = node.distance;
        filled += 1;
        p = nodes[node.prev_copy as usize].shortcut;
    }
    let mut init_i = 0;
    while filled < 4 {
        recent[filled] = initial_recent[init_i] as u32;
        filled += 1;
        init_i += 1;
    }
    recent
}

#[inline(always)]
fn short_dist_u32(recent: &[u32; 4], code: usize) -> Option<usize> {
    const BIASES: [isize; 6] = [-1, 1, -2, 2, -3, 3];
    let d = match code {
        0..=3 => recent[code] as usize,
        4..=9 => (recent[0] as usize).checked_add_signed(BIASES[code - 4])?,
        10..=15 => (recent[1] as usize).checked_add_signed(BIASES[code - 10])?,
        _ => return None,
    };
    (d != 0).then_some(d)
}

#[inline(always)]
fn find_short_code_u32(recent: &[u32; 4], dist: usize) -> usize {
    let d32 = dist as u32;
    if d32 == recent[0] {
        return 0;
    }
    if d32 == recent[1] {
        return 1;
    }
    if d32 == recent[2] {
        return 2;
    }
    if d32 == recent[3] {
        return 3;
    }
    let r0 = recent[0] as usize;
    if dist.abs_diff(r0) <= 3 {
        let diff = dist as isize - r0 as isize;
        return match diff {
            -1 => 4,
            1 => 5,
            -2 => 6,
            2 => 7,
            -3 => 8,
            3 => 9,
            _ => 16,
        };
    }
    let r1 = recent[1] as usize;
    if dist.abs_diff(r1) <= 3 {
        let diff = dist as isize - r1 as isize;
        return match diff {
            -1 => 10,
            1 => 11,
            -2 => 12,
            2 => 13,
            -3 => 14,
            3 => 15,
            _ => 16,
        };
    }
    16
}

/// Exact Zopfli-style shortest-path DP over `block_start..block_end` using the learned `BlockCostModel`.
pub(super) fn zopfli_dp(
    data: &[u8],
    block_start: usize,
    block_end: usize,
    window_limit: usize,
    store: &MatchStore,
    model: &BlockCostModel,
    initial_recent: &[usize; 4],
    queue_cap: usize,
    max_trunc_len: usize,
) -> Vec<Command> {
    let n = block_end - block_start;
    if n == 0 {
        return Vec::new();
    }

    // 1. Precompute context-aware & block-type-aware literal bit-cost prefix sums.
    let mut lit_prefix = vec![0.0f32; n + 1];
    {
        let mut prev = byte_before(data, block_start, 1);
        let mut earlier = byte_before(data, block_start, 2);
        let mut seg_idx = 0usize;
        let mut cur_ltype = model.lit_segments.first().map_or(0usize, |&(_, t)| usize::from(t));
        let mut acc = 0.0f32;
        for i in 0..n {
            while seg_idx + 1 < model.lit_segments.len() && model.lit_segments[seg_idx + 1].0 <= i {
                seg_idx += 1;
                cur_ltype = usize::from(model.lit_segments[seg_idx].1);
            }
            let b = data[block_start + i];
            let mode = model.lit_modes[cur_ltype];
            let ctx = cur_ltype * 64 + context(mode, prev, earlier);
            let tree = usize::from(model.lit_map[ctx]);
            acc += model.lit_costs[tree][usize::from(b)];
            lit_prefix[i + 1] = acc;
            earlier = prev;
            prev = b;
        }
    }

    let mut nodes = vec![DpNode::INF; n + 1];
    nodes[0].cost = 0.0;
    nodes[0].shortcut = MISSING;

    let q_cap = queue_cap.clamp(1, 8);
    let mut queue: [QueueEntry; 8] = [QueueEntry {
        pos: 0,
        key: f32::INFINITY,
        recent: [0; 4],
    }; 8];
    let mut q_len = 0usize;

    let direct_count = model.direct << model.postfix;
    let postfix = model.postfix;

    let mut cmd_seg_idx = 0usize;
    let mut cur_ctype = model.cmd_segments.first().map_or(0usize, |&(_, t)| usize::from(t));
    let mut dist_seg_idx = 0usize;
    let mut cur_dtype = model.dist_segments.first().map_or(0usize, |&(_, t)| usize::from(t));

    // Precompute small copy_code + extra bits table for fast inner loop.
    let mut copy_code_lut = [0u8; 65];
    let mut copy_extra_lut = [0.0f32; 65];
    for l in 2..=64usize {
        let cc = copy_code(l);
        copy_code_lut[l] = cc as u8;
        copy_extra_lut[l] = f32::from(COPY_BITS[cc]);
    }

    let mut pos = 0usize;
    while pos < n {
        while cmd_seg_idx + 1 < model.cmd_segments.len()
            && model.cmd_segments[cmd_seg_idx + 1].0 <= pos
        {
            cmd_seg_idx += 1;
            cur_ctype = usize::from(model.cmd_segments[cmd_seg_idx].1);
        }
        while dist_seg_idx + 1 < model.dist_segments.len()
            && model.dist_segments[dist_seg_idx + 1].0 <= pos
        {
            dist_seg_idx += 1;
            cur_dtype = usize::from(model.dist_segments[dist_seg_idx].1);
        }

        let lit_pref_pos = lit_prefix[pos];
        let mut self_entry: Option<QueueEntry> = None;

        // Push `pos` into StartPosQueue if reachable via a copy (or pos == 0).
        if nodes[pos].cost < f32::INFINITY {
            let key = nodes[pos].cost - lit_pref_pos;
            let rec = reconstruct_recent(&nodes, pos, initial_recent);
            let entry = QueueEntry {
                pos: pos as u32,
                key,
                recent: rec,
            };
            // Insert sorted by key ascending.
            let mut inserted = false;
            if q_len < q_cap {
                let mut idx = q_len;
                while idx > 0 && key < queue[idx - 1].key {
                    queue[idx] = queue[idx - 1];
                    idx -= 1;
                }
                queue[idx] = entry;
                q_len += 1;
                inserted = true;
            } else if key < queue[q_cap - 1].key {
                let mut idx = q_cap - 1;
                while idx > 0 && key < queue[idx - 1].key {
                    queue[idx] = queue[idx - 1];
                    idx -= 1;
                }
                queue[idx] = entry;
                inserted = true;
            }
            if !inserted {
                // Always keep `pos` itself (insert_len == 0) as an extra candidate!
                self_entry = Some(entry);
            }
        }

        if q_len == 0 && self_entry.is_none() {
            pos += 1;
            continue;
        }

        let abs_pos = block_start + pos;
        let max_hist = window_limit.min(abs_pos);
        let max_len = n - pos;
        let cmd_row = &model.cmd_costs[cur_ctype];
        let dist_trees = [
            &model.dist_costs[usize::from(model.dist_map[cur_dtype * 4])],
            &model.dist_costs[usize::from(model.dist_map[cur_dtype * 4 + 1])],
            &model.dist_costs[usize::from(model.dist_map[cur_dtype * 4 + 2])],
            &model.dist_costs[usize::from(model.dist_map[cur_dtype * 4 + 3])],
        ];

        // Pack all active start positions into a contiguous stack array and hoist per-entry invariants.
        let mut entries = [QueueEntry {
            pos: 0,
            key: f32::INFINITY,
            recent: [0; 4],
        }; 9];
        let mut n_entries = q_len;
        entries[..q_len].copy_from_slice(&queue[..q_len]);
        if let Some(se) = self_entry {
            entries[n_entries] = se;
            n_entries += 1;
        }
        let mut ins_lens = [0usize; 9];
        let mut ics = [0usize; 9];
        let mut base_costs = [0.0f32; 9];
        for ei in 0..n_entries {
            let ins = pos - entries[ei].pos as usize;
            let ic = insert_code(ins);
            ins_lens[ei] = ins;
            ics[ei] = ic;
            base_costs[ei] = entries[ei].key + lit_pref_pos + f32::from(INSERT_BITS[ic]);
        }

        // Hoisted relaxation for a history distance `dist` over lengths in `lo..=hi` (and optional extras).
        let relax_history_dist = |nodes: &mut [DpNode],
                                  dist: usize,
                                  lo: usize,
                                  hi: usize,
                                  extra_start: usize,
                                  full_len: usize| {
            let mut dcodes = [16usize; 9];
            let mut any_explicit = false;
            for ei in 0..n_entries {
                let dc = find_short_code_u32(&entries[ei].recent, dist);
                dcodes[ei] = dc;
                any_explicit |= dc >= 16;
            }
            let exp_dcost = if any_explicit {
                let (dsym, _, dw) = encode_distance_sym(dist, direct_count, postfix);
                let dw_f = f32::from(dw);
                [
                    (if dsym < dist_trees[0].len() { dist_trees[0][dsym] } else { 15.0 }) + dw_f,
                    (if dsym < dist_trees[1].len() { dist_trees[1][dsym] } else { 15.0 }) + dw_f,
                    (if dsym < dist_trees[2].len() { dist_trees[2][dsym] } else { 15.0 }) + dw_f,
                    (if dsym < dist_trees[3].len() { dist_trees[3][dsym] } else { 15.0 }) + dw_f,
                ]
            } else {
                [0.0f32; 4]
            };

            let mut eval_len = |l: usize| {
                let (cc, copy_extra) = if l <= 64 {
                    (usize::from(copy_code_lut[l]), copy_extra_lut[l])
                } else {
                    let c = copy_code(l);
                    (c, f32::from(COPY_BITS[c]))
                };
                let dctx = (l - 2).min(3);
                let dt = dist_trees[dctx];
                let exp_d = exp_dcost[dctx];
                let target = pos + l;
                let mut cur_best = nodes[target].cost;
                let mut best_ei = usize::MAX;

                for ei in 0..n_entries {
                    let dc = dcodes[ei];
                    let sym = format::command_symbol(ics[ei], cc, dc == 0);
                    let mut step_cost = base_costs[ei] + cmd_row[sym] + copy_extra;
                    if sym >= 128 {
                        step_cost += if dc < 16 { dt[dc] } else { exp_d };
                    }
                    if step_cost < cur_best {
                        cur_best = step_cost;
                        best_ei = ei;
                    }
                }
                if best_ei != usize::MAX {
                    let dc = dcodes[best_ei];
                    let epos = entries[best_ei].pos;
                    let shortcut = if dc != 0 {
                        target as u32
                    } else {
                        nodes[epos as usize].shortcut
                    };
                    nodes[target] = DpNode {
                        cost: cur_best,
                        length_and_delta: l as u32,
                        distance: dist as u32,
                        dcode_insert: ((ins_lens[best_ei] as u32) << 5) | (dc as u32),
                        prev_copy: epos,
                        shortcut,
                    };
                }
            };

            for l in lo..=hi {
                eval_len(l);
            }
            if full_len > hi {
                for l in extra_start..=full_len {
                    eval_len(l);
                }
            }
        };

        // Track longest match seen at `pos` for fast-forward on huge runs.
        let mut longest_match = 0usize;
        let mut checked_dists = [0usize; 32];
        let mut num_checked = 0usize;

        // 1. Check short/recent distances (length >= 2!) for queue entries.
        if max_len >= 2 {
            let check_e = n_entries.min(4);
            for ei in 0..check_e {
                let rec = entries[ei].recent;
                let max_code = if ei == 0 { 16 } else { 4 };
                for code in 0..max_code {
                    let Some(d) = short_dist_u32(&rec, code) else {
                        continue;
                    };
                    if d > max_hist || checked_dists[..num_checked].contains(&d) {
                        continue;
                    }
                    if num_checked < checked_dists.len() {
                        checked_dists[num_checked] = d;
                        num_checked += 1;
                    }
                    let left = &data[abs_pos - d..];
                    let right = &data[abs_pos..block_end];
                    if left[0] == right[0] && left[1] == right[1] {
                        let mlen = 2 + common_prefix(&left[2..], &right[2..]);
                        if mlen > longest_match {
                            longest_match = mlen;
                        }
                        let trunc_hi = mlen.min(max_trunc_len);
                        let extra_start = (mlen - 1).max(trunc_hi + 1);
                        relax_history_dist(&mut nodes, d, 2, trunc_hi, extra_start, mlen);
                    }
                }
            }
        }

        // 2. Evaluate precomputed Pareto history matches and static dictionary matches.
        let c_start = store.offsets[pos] as usize;
        let c_end = store.offsets[pos + 1] as usize;
        let mut prev_hist_len = 2usize;
        for &cand in &store.cands[c_start..c_end] {
            let out_len = cand.out_len();
            let dist = cand.distance();
            let is_dict = dist > max_hist;
            if is_dict {
                let ccl = cand.copy_code_len();
                let (cc, copy_extra) = if ccl <= 64 {
                    (usize::from(copy_code_lut[ccl]), copy_extra_lut[ccl])
                } else {
                    let c = copy_code(ccl);
                    (c, f32::from(COPY_BITS[c]))
                };
                let dctx = (ccl - 2).min(3);
                let dt = dist_trees[dctx];
                let (dsym, _, dw) = encode_distance_sym(dist, direct_count, postfix);
                let d_cost = (if dsym < dt.len() { dt[dsym] } else { 15.0 }) + f32::from(dw);
                let target = pos + out_len;
                let mut cur_best = nodes[target].cost;
                let mut best_ei = usize::MAX;
                for ei in 0..n_entries {
                    let sym = format::command_symbol(ics[ei], cc, false);
                    let step_cost = base_costs[ei] + cmd_row[sym] + copy_extra + d_cost;
                    if step_cost < cur_best {
                        cur_best = step_cost;
                        best_ei = ei;
                    }
                }
                if best_ei != usize::MAX {
                    let epos = entries[best_ei].pos;
                    let delta = (ccl as isize - out_len as isize) as i8 as u8;
                    nodes[target] = DpNode {
                        cost: cur_best,
                        length_and_delta: (out_len as u32) | (u32::from(delta) << 24),
                        distance: dist as u32,
                        dcode_insert: ((ins_lens[best_ei] as u32) << 5) | 16u32,
                        prev_copy: epos,
                        shortcut: nodes[epos as usize].shortcut,
                    };
                }
            } else {
                if out_len > longest_match {
                    longest_match = out_len;
                }
                if !checked_dists[..num_checked].contains(&dist) {
                    let lo = if out_len == 2 {
                        2
                    } else {
                        (prev_hist_len + 1).max(3)
                    };
                    let hi = out_len.min(max_trunc_len);
                    let extra_start = (out_len - 1).max(hi + 1);
                    if lo <= hi || out_len > hi {
                        relax_history_dist(&mut nodes, dist, lo, hi, extra_start, out_len);
                    }
                }
                if out_len > prev_hist_len {
                    prev_hist_len = out_len;
                }
            }
        }

        // Fast-forward over huge matches (>= 256 bytes) to stay O(N) on uniform/repetitive data.
        if longest_match >= 256 && nodes[pos + longest_match].cost < f32::INFINITY {
            // Reset queue to the end of this huge match so we don't pay stale literal paths.
            pos += longest_match;
            q_len = 0;
        } else {
            pos += 1;
        }
    }

    // 3. Pick optimal ending: either directly at `nodes[n]` (ended on a copy)
    //    or trailing literals from the best `queue` entry.
    let mut best_end_cost = nodes[n].cost;
    let mut trailing_from: Option<usize> = None;
    let last_ctype = model.cmd_segments.last().map_or(0usize, |&(_, t)| usize::from(t));
    let last_cmd_row = &model.cmd_costs[last_ctype];
    let lit_pref_end = lit_prefix[n];

    for qi in 0..q_len {
        let e = queue[qi];
        let ins = n - e.pos as usize;
        let ic = insert_code(ins);
        let sym = format::command_symbol(ic, 0, false);
        let c = e.key + lit_pref_end + last_cmd_row[sym] + f32::from(INSERT_BITS[ic]);
        if c < best_end_cost {
            best_end_cost = c;
            trailing_from = Some(e.pos as usize);
        }
    }

    // 4. Backtrack commands.
    let mut commands = Vec::with_capacity(n / 8);
    let mut cur = if let Some(from) = trailing_from {
        commands.push(Command {
            start: block_start + from,
            insert: n - from,
            length: 2,
            out_len: 0,
            distance: 0,
            short: None,
        });
        from
    } else {
        n
    };

    while cur > 0 {
        let node = nodes[cur];
        let out_len = (node.length_and_delta & 0x00FF_FFFF) as usize;
        let delta = (node.length_and_delta >> 24) as u8 as i8 as isize;
        let copy_len = (out_len as isize + delta) as usize;
        let ins_len = (node.dcode_insert >> 5) as usize;
        let dcode_raw = (node.dcode_insert & 31) as usize;
        let short = (dcode_raw < 16).then_some(dcode_raw);
        let prev = node.prev_copy as usize;
        debug_assert_eq!(prev + ins_len + out_len, cur);
        commands.push(Command {
            start: block_start + prev,
            insert: ins_len,
            length: copy_len,
            out_len,
            distance: node.distance as usize,
            short,
        });
        cur = prev;
    }

    commands.reverse();
    let mut check_recent = *initial_recent;
    fixup_recent(&mut commands, window_limit, &mut check_recent);
    commands
}
