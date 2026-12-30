//! Binary-tree match finder (`bt4` + `hash3`), 2-state exact-cost iterative forward-DP optimal
//! parser, entropy-aware block splitting with local re-optimization, and cross-chunk block merging.

use super::super::{framing::MAX_BLOCK_SIZE as MAX_BLOCK, FrameHeader};
use super::{
    block_header, fse, literals, match_length, offset_code, raw_to_sequences, update_offsets,
    RawSeq, LITERAL_WIDTHS, MATCH_WIDTHS, NO_POSITION,
};
use fse::{PreviousFse, PRICE_SCALE, PRICE_SHIFT};

#[derive(Clone, Copy)]
pub(super) struct OptConfig {
    pub(super) history: usize,
    pub(super) bt_depth: usize,
    pub(super) warmup_depth: usize,
    pub(super) sufficient_len: usize,
    pub(super) max_sub_len: usize,
    pub(super) dp_passes: usize,
    pub(super) split_depth: usize,
    pub(super) split_candidates: usize,
    pub(super) reparse_splits_passes: usize,
}

#[derive(Clone, Copy)]
struct RawMatch {
    len: u32,
    dist: u32,
}

struct BlockMatches {
    matches: Vec<RawMatch>,
    offsets: Vec<u32>,
}

impl BlockMatches {
    fn new() -> Self {
        Self {
            matches: Vec::with_capacity(MAX_BLOCK * 3),
            offsets: Vec::with_capacity(MAX_BLOCK + 1),
        }
    }

    #[inline(always)]
    fn at(&self, pos: usize) -> &[RawMatch] {
        let s = self.offsets[pos] as usize;
        let e = self.offsets[pos + 1] as usize;
        &self.matches[s..e]
    }
}

struct BtFinder {
    hash4_shift: u32,
    hash4: Vec<u32>,
    hash3_shift: u32,
    hash3: Vec<[u32; 4]>,
    bt: Vec<u32>,
    win_size: usize,
    win_mask: usize,
    distance_limit: usize,
    bt_depth: usize,
    warmup_depth: usize,
    sufficient_len: usize,
}

impl BtFinder {
    fn new(distance_limit: usize, cfg: OptConfig) -> Self {
        let distance_limit = distance_limit.min(cfg.history).max(1);
        let win_size = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 23);
        let hash4_len = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 20);
        let hash3_len = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 16);
        Self {
            hash4_shift: 32 - hash4_len.ilog2(),
            hash4: vec![NO_POSITION; hash4_len],
            hash3_shift: 32 - hash3_len.ilog2(),
            hash3: vec![[NO_POSITION; 4]; hash3_len],
            bt: vec![NO_POSITION; win_size * 2],
            win_size,
            win_mask: win_size - 1,
            distance_limit,
            bt_depth: cfg.bt_depth,
            warmup_depth: cfg.warmup_depth,
            sufficient_len: cfg.sufficient_len,
        }
    }

    #[inline(always)]
    fn h4(&self, input: &[u8], pos: usize) -> usize {
        let v = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
        (v.wrapping_mul(0x9e37_79b1) >> self.hash4_shift) as usize
    }

    #[inline(always)]
    fn h3(&self, input: &[u8], pos: usize) -> usize {
        let v = u32::from(input[pos])
            | (u32::from(input[pos + 1]) << 8)
            | (u32::from(input[pos + 2]) << 16);
        (v.wrapping_mul(0x1e35_a7bd) >> self.hash3_shift) as usize
    }

    #[inline(always)]
    fn update_hash3(&mut self, input: &[u8], pos: usize) -> [u32; 4] {
        let h = self.h3(input, pos);
        let prev = self.hash3[h];
        self.hash3[h] = [pos as u32, prev[0], prev[1], prev[2]];
        prev
    }

    fn insert_bt_only(&mut self, input: &[u8], pos: usize, max_depth: usize) {
        let input_end = input.len();
        if pos + 4 > input_end {
            if pos + 3 <= input_end {
                self.update_hash3(input, pos);
            }
            return;
        }
        self.update_hash3(input, pos);
        let h = self.h4(input, pos);
        let mut cur = self.hash4[h];
        self.hash4[h] = pos as u32;

        let pos_slot = pos & self.win_mask;
        let mut left_slot = pos_slot * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let min_pos = pos.saturating_sub(self.distance_limit);
        let max_cmp = (input_end - pos).min(self.sufficient_len);
        let mut prev_cur = pos as u32;

        for _ in 0..max_depth {
            if cur == NO_POSITION || cur >= prev_cur {
                self.bt[left_slot] = NO_POSITION;
                self.bt[right_slot] = NO_POSITION;
                return;
            }
            let mpos = cur as usize;
            if mpos < min_pos || pos - mpos >= self.win_size {
                self.bt[left_slot] = NO_POSITION;
                self.bt[right_slot] = NO_POSITION;
                return;
            }
            prev_cur = cur;
            let base = len_left.min(len_right);
            let len = base
                + match_length(
                    &input[mpos + base..mpos + max_cmp],
                    &input[pos + base..pos + max_cmp],
                );
            let mslot = mpos & self.win_mask;
            if len >= max_cmp {
                let ml = self.bt[mslot * 2];
                let mr = self.bt[mslot * 2 + 1];
                self.bt[left_slot] = ml;
                self.bt[right_slot] = mr;
                return;
            }
            if input[mpos + len] < input[pos + len] {
                self.bt[left_slot] = cur;
                left_slot = mslot * 2 + 1;
                cur = self.bt[left_slot];
                len_left = len;
            } else {
                self.bt[right_slot] = cur;
                right_slot = mslot * 2;
                cur = self.bt[right_slot];
                len_right = len;
            }
        }
        self.bt[left_slot] = NO_POSITION;
        self.bt[right_slot] = NO_POSITION;
    }

    fn warmup(&mut self, input: &[u8], start: usize, end: usize) {
        let mut pos = start;
        let depth = self.warmup_depth;
        while pos < end {
            if pos + 32 <= end {
                let b = input[pos];
                let w = u64::from_ne_bytes([b; 8]);
                if u64::from_ne_bytes(input[pos..pos + 8].try_into().unwrap()) == w
                    && u64::from_ne_bytes(input[pos + 8..pos + 16].try_into().unwrap()) == w
                {
                    let run_start = pos;
                    pos += 16;
                    while pos + 8 <= end
                        && u64::from_ne_bytes(input[pos..pos + 8].try_into().unwrap()) == w
                    {
                        pos += 8;
                    }
                    while pos < end && input[pos] == b {
                        pos += 1;
                    }
                    for p in run_start..(run_start + 4).min(end) {
                        self.insert_bt_only(input, p, depth);
                    }
                    for p in pos.saturating_sub(16).max(run_start + 4)..pos {
                        self.insert_bt_only(input, p, depth);
                    }
                    continue;
                }
            }
            self.insert_bt_only(input, pos, depth);
            pos += 1;
        }
    }

    fn insert_and_find(
        &mut self,
        input: &[u8],
        pos: usize,
        end: usize,
        out: &mut Vec<RawMatch>,
    ) -> usize {
        if pos + 3 > end {
            return 0;
        }
        let prev3 = self.update_hash3(input, pos);

        let mut h3_dist = usize::MAX;
        let max_d3 = self.distance_limit.min(65_536);
        let b0 = input[pos];
        let b1 = input[pos + 1];
        let b2 = input[pos + 2];
        for &p3 in &prev3 {
            if p3 == NO_POSITION {
                break;
            }
            let p = p3 as usize;
            let d = pos - p;
            if d > max_d3 {
                break;
            }
            if input[p] == b0 && input[p + 1] == b1 && input[p + 2] == b2 {
                h3_dist = d;
                break;
            }
        }

        if pos + 4 > input.len() {
            if h3_dist != usize::MAX {
                out.push(RawMatch {
                    len: 3,
                    dist: h3_dist as u32,
                });
                return 3;
            }
            return 0;
        }

        let start_out = out.len();
        let h = self.h4(input, pos);
        let mut cur = self.hash4[h];
        self.hash4[h] = pos as u32;

        let pos_slot = pos & self.win_mask;
        let mut left_slot = pos_slot * 2;
        let mut right_slot = left_slot + 1;
        let mut len_left = 0usize;
        let mut len_right = 0usize;
        let mut best_len = 3usize;
        let min_pos = pos.saturating_sub(self.distance_limit);
        let block_max_len = end - pos;
        let max_cmp = (input.len() - pos).min(self.sufficient_len);
        let mut prev_cur = pos as u32;
        let mut first_bt_dist = usize::MAX;

        for _ in 0..self.bt_depth {
            if cur == NO_POSITION || cur >= prev_cur {
                self.bt[left_slot] = NO_POSITION;
                self.bt[right_slot] = NO_POSITION;
                break;
            }
            let mpos = cur as usize;
            if mpos < min_pos || pos - mpos >= self.win_size {
                self.bt[left_slot] = NO_POSITION;
                self.bt[right_slot] = NO_POSITION;
                break;
            }
            prev_cur = cur;
            let base = len_left.min(len_right);
            let cmp_len = base
                + match_length(
                    &input[mpos + base..mpos + max_cmp],
                    &input[pos + base..pos + max_cmp],
                );
            let mslot = mpos & self.win_mask;
            let mut rec_len = cmp_len.min(block_max_len);
            if cmp_len >= max_cmp && block_max_len > max_cmp {
                rec_len = max_cmp
                    + match_length(
                        &input[mpos + max_cmp..mpos + block_max_len],
                        &input[pos + max_cmp..end],
                    );
            }
            if rec_len > best_len {
                let dist = pos - mpos;
                if first_bt_dist == usize::MAX {
                    first_bt_dist = dist;
                    if h3_dist < first_bt_dist {
                        out.push(RawMatch {
                            len: 3,
                            dist: h3_dist as u32,
                        });
                    }
                }
                out.push(RawMatch {
                    len: rec_len as u32,
                    dist: dist as u32,
                });
                best_len = rec_len;
            }
            if cmp_len >= max_cmp {
                let ml = self.bt[mslot * 2];
                let mr = self.bt[mslot * 2 + 1];
                self.bt[left_slot] = ml;
                self.bt[right_slot] = mr;
                return if best_len > 3 { best_len } else { 0 };
            }
            if input[mpos + cmp_len] < input[pos + cmp_len] {
                self.bt[left_slot] = cur;
                left_slot = mslot * 2 + 1;
                cur = self.bt[left_slot];
                len_left = cmp_len;
            } else {
                self.bt[right_slot] = cur;
                right_slot = mslot * 2;
                cur = self.bt[right_slot];
                len_right = cmp_len;
            }
        }
        if cur != NO_POSITION && cur < prev_cur {
            self.bt[left_slot] = NO_POSITION;
            self.bt[right_slot] = NO_POSITION;
        }

        if out.len() == start_out && h3_dist != usize::MAX {
            out.push(RawMatch {
                len: 3,
                dist: h3_dist as u32,
            });
            return 3;
        }
        if best_len > 3 {
            best_len
        } else {
            0
        }
    }

    fn collect_block(&mut self, input: &[u8], start: usize, end: usize, dst: &mut BlockMatches) {
        let block_len = end - start;
        dst.matches.clear();
        dst.offsets.clear();
        dst.offsets.reserve(block_len + 1);

        let mut cur = 0usize;
        while cur < block_len {
            let pos = start + cur;
            dst.offsets.push(dst.matches.len() as u32);
            let best_len = self.insert_and_find(input, pos, end, &mut dst.matches);
            cur += 1;

            let last_dist = dst.matches.last().map_or(0, |m| m.dist as usize);
            let should_skip = (last_dist == 1 && best_len >= 256) || best_len >= 1024;
            if should_skip {
                let skip_end = (cur - 1 + best_len).min(block_len);
                if last_dist == 1 {
                    let tail_start = skip_end.saturating_sub(16).max(cur);
                    while cur < tail_start {
                        dst.offsets.push(dst.matches.len() as u32);
                        cur += 1;
                    }
                    while cur < skip_end {
                        dst.offsets.push(dst.matches.len() as u32);
                        self.insert_bt_only(input, start + cur, 4);
                        cur += 1;
                    }
                } else {
                    let upd = self.warmup_depth.min(16);
                    while cur < skip_end {
                        dst.offsets.push(dst.matches.len() as u32);
                        self.insert_bt_only(input, start + cur, upd);
                        cur += 1;
                    }
                }
            }
        }
        dst.offsets.push(dst.matches.len() as u32);
    }
}

struct PriceModel {
    lit: [u32; 256],
    ll_small: [u32; 64],
    ll_sym: [u32; 36],
    of_total: [u32; 32],
    ml_small: [u32; 131],
    ml_sym: [u32; 53],
}

impl PriceModel {
    fn from_stats(
        lit_counts: &[u32; 256],
        ll_freqs: Option<&[u32; 36]>,
        of_freqs: Option<&[u32; 32]>,
        ml_freqs: Option<&[u32; 53]>,
    ) -> Self {
        let mut lit = [0u32; 256];
        literals::literal_symbol_prices(lit_counts, &mut lit);

        let mut ll_sym = [0u32; 36];
        fse::axis_symbol_prices(0, ll_freqs.map(|f| &f[..]), &mut ll_sym);
        let mut ll_small = [0u32; 64];
        for (v, slot) in ll_small.iter_mut().enumerate() {
            let sym = usize::from(super::LL_SYMBOL[v]);
            *slot = ll_sym[sym] + (u32::from(LITERAL_WIDTHS[sym]) << PRICE_SHIFT);
        }

        let mut of_sym = [0u32; 32];
        fse::axis_symbol_prices(1, of_freqs.map(|f| &f[..29]), &mut of_sym[..29]);
        for s in 29..32 {
            of_sym[s] = 9 * PRICE_SCALE;
        }
        let mut of_total = [0u32; 32];
        for (bits, slot) in of_total.iter_mut().enumerate() {
            *slot = of_sym[bits] + ((bits as u32) << PRICE_SHIFT);
        }

        let mut ml_sym = [0u32; 53];
        fse::axis_symbol_prices(2, ml_freqs.map(|f| &f[..]), &mut ml_sym);
        let mut ml_small = [0u32; 131];
        for ml in 3..131 {
            let sym = usize::from(super::ML_SYMBOL[ml - 3]);
            ml_small[ml] = ml_sym[sym] + (u32::from(MATCH_WIDTHS[sym]) << PRICE_SHIFT);
        }

        Self {
            lit,
            ll_small,
            ll_sym,
            of_total,
            ml_small,
            ml_sym,
        }
    }

    #[inline(always)]
    fn ll_price(&self, ll: usize) -> u32 {
        if ll < 64 {
            self.ll_small[ll]
        } else {
            let sym = (19 + ll.ilog2() as usize).min(35);
            self.ll_sym[sym] + (u32::from(LITERAL_WIDTHS[sym]) << PRICE_SHIFT)
        }
    }

    #[inline(always)]
    fn ml_price(&self, ml: usize) -> u32 {
        if ml < 131 {
            self.ml_small[ml]
        } else {
            let v = ml - 3;
            let sym = (36 + v.ilog2() as usize).min(52);
            self.ml_sym[sym] + (u32::from(MATCH_WIDTHS[sym]) << PRICE_SHIFT)
        }
    }

    #[inline(always)]
    fn of_price(&self, offset: usize) -> u32 {
        self.of_total[offset.ilog2() as usize]
    }
}

#[derive(Clone, Copy)]
struct OptMatch {
    price: u32,
    mlen: u32,
    dist: u32,
    rep: [u32; 3],
    from_lit: bool,
}

impl OptMatch {
    const INF: Self = Self {
        price: u32::MAX,
        mlen: 0,
        dist: 0,
        rep: [1, 4, 8],
        from_lit: false,
    };
}

#[derive(Clone, Copy)]
struct OptLit {
    price: u32,
    litlen: u32,
    rep: [u32; 3],
}

impl OptLit {
    const INF: Self = Self {
        price: u32::MAX,
        litlen: 0,
        rep: [1, 4, 8],
    };
}

struct OptScratch {
    m: Vec<OptMatch>,
    l: Vec<OptLit>,
}

impl OptScratch {
    fn new(cap: usize) -> Self {
        Self {
            m: Vec::with_capacity(cap),
            l: Vec::with_capacity(cap),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn relax_match(
    opt_m: &mut [OptMatch],
    cur: usize,
    mlen: usize,
    dist: u32,
    m_start: usize,
    base: u32,
    next_rep: [u32; 3],
    from_lit: bool,
    prices: &PriceModel,
    max_sub_len: usize,
) {
    let cap = mlen.min(max_sub_len);
    for m in m_start..=cap {
        let cost = base + prices.ml_price(m);
        let dst = &mut opt_m[cur + m];
        if cost < dst.price {
            *dst = OptMatch {
                price: cost,
                mlen: m as u32,
                dist,
                rep: next_rep,
                from_lit,
            };
        }
    }
    if mlen > cap {
        let tail_start = (mlen - 4).max(cap + 1).max(m_start);
        for m in tail_start..=mlen {
            let cost = base + prices.ml_price(m);
            let dst = &mut opt_m[cur + m];
            if cost < dst.price {
                *dst = OptMatch {
                    price: cost,
                    mlen: m as u32,
                    dist,
                    rep: next_rep,
                    from_lit,
                };
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn expand_reps(
    input: &[u8],
    end: usize,
    cur: usize,
    cur_abs: usize,
    max_dist: usize,
    base_cur: u32,
    rep: [u32; 3],
    has_lits: bool,
    prices: &PriceModel,
    max_sub_len: usize,
    opt_m: &mut [OptMatch],
) {
    let rep_cands: [(u32, usize, [u32; 3]); 3] = if has_lits {
        [
            (rep[0], 1, rep),
            (rep[1], 2, [rep[1], rep[0], rep[2]]),
            (rep[2], 3, [rep[2], rep[0], rep[1]]),
        ]
    } else {
        let r0m1 = rep[0].saturating_sub(1);
        [
            (rep[1], 1, [rep[1], rep[0], rep[2]]),
            (rep[2], 2, [rep[2], rep[0], rep[1]]),
            (r0m1, 3, [r0m1, rep[0], rep[1]]),
        ]
    };

    let b0 = input[cur_abs];
    let b1 = input[cur_abs + 1];
    let b2 = input[cur_abs + 2];
    for &(rdist_u32, rcode, next_rep) in &rep_cands {
        let rdist = rdist_u32 as usize;
        if rdist >= 1 && rdist <= max_dist {
            let src = cur_abs - rdist;
            if input[src] == b0 && input[src + 1] == b1 && input[src + 2] == b2 {
                let rlen = 3 + match_length(&input[src + 3..], &input[cur_abs + 3..end]);
                let base = base_cur + prices.of_price(rcode);
                relax_match(
                    opt_m,
                    cur,
                    rlen,
                    rdist_u32,
                    3,
                    base,
                    next_rep,
                    has_lits,
                    prices,
                    max_sub_len,
                );
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn expand_bt_matches(
    m_slice: &[RawMatch],
    cur: usize,
    remaining: usize,
    base_cur: u32,
    rep: [u32; 3],
    has_lits: bool,
    prices: &PriceModel,
    max_sub_len: usize,
    opt_m: &mut [OptMatch],
) {
    let rep_usize = [rep[0] as usize, rep[1] as usize, rep[2] as usize];
    let mut prev_len = 2usize;
    for &rm in m_slice {
        let mlen = (rm.len as usize).min(remaining);
        if mlen <= prev_len {
            continue;
        }
        let m_start = prev_len + 1;
        prev_len = mlen;
        let dist = rm.dist as usize;
        let oc = offset_code(dist, has_lits, &rep_usize);
        if oc <= 3 {
            continue;
        }
        let next_rep = [rm.dist, rep[0], rep[1]];
        let base = base_cur + prices.of_price(oc);
        relax_match(
            opt_m,
            cur,
            mlen,
            rm.dist,
            m_start,
            base,
            next_rep,
            has_lits,
            prices,
            max_sub_len,
        );
    }
}

/// Runs one 2-state forward-DP optimal parsing pass over `[start..end]`, keeping separate best
/// paths for match-ending (`ll == 0`) and literal-ending (`ll > 0`) arrivals at every position.
#[allow(clippy::too_many_arguments)]
fn dp_parse_pass(
    input: &[u8],
    chunk_start: usize,
    start: usize,
    end: usize,
    distance_limit: usize,
    bm: &BlockMatches,
    prices: &PriceModel,
    initial_recent: [usize; 3],
    max_sub_len: usize,
    opt: &mut OptScratch,
) -> (Vec<u8>, Vec<RawSeq>, [usize; 3]) {
    let block_len = end - start;
    let bm_offset = start - chunk_start;
    opt.m.clear();
    opt.m.resize(block_len + 1, OptMatch::INF);
    opt.l.clear();
    opt.l.resize(block_len + 1, OptLit::INF);

    let init_rep = [
        initial_recent[0] as u32,
        initial_recent[1] as u32,
        initial_recent[2] as u32,
    ];
    opt.m[0] = OptMatch {
        price: 0,
        mlen: 0,
        dist: 0,
        rep: init_rep,
        from_lit: false,
    };

    let ll0 = prices.ll_price(0);
    let ll1_delta = prices.ll_price(1) as i64 - ll0 as i64;
    const REP_WINDOW: u32 = 16 * PRICE_SCALE;
    const BT_TIE_WINDOW: u32 = 4 * PRICE_SCALE;

    for cur in 0..block_len {
        let m_node = opt.m[cur];
        let l_node = opt.l[cur];
        let m_valid = m_node.price != u32::MAX;
        let l_valid = l_node.price != u32::MAX;
        if !m_valid && !l_valid {
            continue;
        }
        let cur_abs = start + cur;
        let lit_p = prices.lit[usize::from(input[cur_abs])] as i64;

        // 1. Literal transitions -> opt.l[cur + 1]
        if m_valid {
            let next_p = (m_node.price as i64 + lit_p + ll1_delta).max(0) as u32;
            if next_p < opt.l[cur + 1].price {
                opt.l[cur + 1] = OptLit {
                    price: next_p,
                    litlen: 1,
                    rep: m_node.rep,
                };
            }
        }
        if l_valid {
            let ll = l_node.litlen as usize;
            let delta = prices.ll_price(ll + 1) as i64 - prices.ll_price(ll) as i64;
            let next_p = (l_node.price as i64 + lit_p + delta).max(0) as u32;
            if next_p < opt.l[cur + 1].price {
                opt.l[cur + 1] = OptLit {
                    price: next_p,
                    litlen: l_node.litlen + 1,
                    rep: l_node.rep,
                };
            }
        }

        if cur + 3 > block_len {
            continue;
        }

        let max_dist = cur_abs.min(distance_limit);
        let remaining = block_len - cur;
        let m_slice = bm.at(bm_offset + cur);

        // 2. Match transitions -> opt.m[cur + m]
        let expand_m_rep = m_valid && (!l_valid || m_node.price < l_node.price.saturating_add(REP_WINDOW));
        let expand_l_rep = l_valid && (!m_valid || l_node.price < m_node.price.saturating_add(REP_WINDOW));
        if expand_m_rep {
            expand_reps(
                input,
                end,
                cur,
                cur_abs,
                max_dist,
                m_node.price + ll0,
                m_node.rep,
                false,
                prices,
                max_sub_len,
                &mut opt.m,
            );
        }
        if expand_l_rep {
            expand_reps(
                input,
                end,
                cur,
                cur_abs,
                max_dist,
                l_node.price + ll0,
                l_node.rep,
                true,
                prices,
                max_sub_len,
                &mut opt.m,
            );
        }

        if !m_slice.is_empty() {
            let expand_m_bt = m_valid && (!l_valid || m_node.price <= l_node.price.saturating_add(BT_TIE_WINDOW));
            let expand_l_bt = l_valid && (!m_valid || l_node.price <= m_node.price.saturating_add(BT_TIE_WINDOW));
            if expand_m_bt {
                expand_bt_matches(
                    m_slice,
                    cur,
                    remaining,
                    m_node.price + ll0,
                    m_node.rep,
                    false,
                    prices,
                    max_sub_len,
                    &mut opt.m,
                );
            }
            if expand_l_bt {
                expand_bt_matches(
                    m_slice,
                    cur,
                    remaining,
                    l_node.price + ll0,
                    l_node.rep,
                    true,
                    prices,
                    max_sub_len,
                    &mut opt.m,
                );
            }
        }
    }

    // Exact trailing-literal termination from any match-ending node (including pos == 0).
    let mut best_end = 0usize;
    let mut best_total = u64::MAX;
    let mut tail_lit_cost = 0u64;
    for pos in (0..=block_len).rev() {
        if opt.m[pos].price != u32::MAX {
            let total = u64::from(opt.m[pos].price) + tail_lit_cost;
            if total < best_total {
                best_total = total;
                best_end = pos;
            }
        }
        if pos > 0 {
            tail_lit_cost += u64::from(prices.lit[usize::from(input[start + pos - 1])]);
        }
    }

    // Backtrack from `(best_end, in_match = true)` down to `0`.
    let mut rev_matches: Vec<(usize, u32, u32)> = Vec::new();
    let mut idx = best_end;
    let mut in_match = true;
    while idx > 0 {
        if in_match {
            let node = opt.m[idx];
            debug_assert!(node.mlen > 0);
            let mlen = node.mlen as usize;
            let mstart = idx - mlen;
            rev_matches.push((start + mstart, node.dist, node.mlen));
            idx = mstart;
            in_match = !node.from_lit;
        } else {
            let node = opt.l[idx];
            debug_assert!(node.litlen >= 1);
            idx -= 1;
            in_match = node.litlen == 1;
        }
    }

    let mut literals_out = Vec::with_capacity(block_len / 2);
    let mut seqs_out = Vec::with_capacity(rev_matches.len());
    let mut pending = start;
    let mut recent = initial_recent;
    for (at, dist, mlen) in rev_matches.into_iter().rev() {
        literals_out.extend_from_slice(&input[pending..at]);
        let ll = at - pending;
        let oc = offset_code(dist as usize, ll != 0, &recent);
        update_offsets(&mut recent, dist as usize, oc, ll != 0);
        seqs_out.push(RawSeq {
            lit_len: ll as u32,
            distance: dist,
            match_len: mlen,
        });
        pending = at + mlen as usize;
    }
    literals_out.extend_from_slice(&input[pending..end]);
    (literals_out, seqs_out, recent)
}

struct ParseFreqs {
    lit: [u32; 256],
    ll: [u32; 36],
    of: [u32; 32],
    ml: [u32; 53],
}

impl ParseFreqs {
    fn from_parse(literals: &[u8], raw_seqs: &[RawSeq], initial_recent: [usize; 3]) -> Self {
        let mut lit = [0u32; 256];
        for &b in literals {
            lit[usize::from(b)] += 1;
        }
        let mut recent = initial_recent;
        let mut ll = [0u32; 36];
        let mut of = [0u32; 32];
        let mut ml = [0u32; 53];
        for s in raw_seqs {
            let l = s.lit_len as usize;
            let dist = s.distance as usize;
            let m = s.match_len as usize;
            let oc = offset_code(dist, l != 0, &recent);
            update_offsets(&mut recent, dist, oc, l != 0);
            ll[usize::from(super::Code::literal(l).symbol)] += 1;
            of[oc.ilog2() as usize] += 1;
            ml[usize::from(super::Code::matched(m).symbol)] += 1;
        }
        Self { lit, ll, of, ml }
    }

    fn blend_with(&mut self, prev: &Self) {
        for (a, &b) in self.lit.iter_mut().zip(&prev.lit) {
            *a = (*a * 3 + b) / 4;
        }
        for (a, &b) in self.ll.iter_mut().zip(&prev.ll) {
            *a = (*a * 3 + b) / 4;
        }
        for (a, &b) in self.of.iter_mut().zip(&prev.of) {
            *a = (*a * 3 + b) / 4;
        }
        for (a, &b) in self.ml.iter_mut().zip(&prev.ml) {
            *a = (*a * 3 + b) / 4;
        }
    }

    fn to_prices(&self) -> PriceModel {
        PriceModel::from_stats(&self.lit, Some(&self.ll), Some(&self.of), Some(&self.ml))
    }
}

fn measure_block_bytes(
    input: &[u8],
    start: usize,
    end: usize,
    lits: &[u8],
    raw_seqs: &[RawSeq],
    state: &CoderState,
) -> usize {
    let (blk, _) = encode_sub_block(input, start, end, lits, raw_seqs, state);
    blk.body_len()
}

/// Multi-pass iterative optimal parsing of `[start..end]`, keeping the strictly smallest parse.
#[allow(clippy::too_many_arguments)]
fn parse_range_iterative(
    input: &[u8],
    chunk_start: usize,
    start: usize,
    end: usize,
    distance_limit: usize,
    bm: &BlockMatches,
    state: &CoderState,
    passes: usize,
    max_sub_len: usize,
    opt: &mut OptScratch,
) -> (Vec<u8>, Vec<RawSeq>, [usize; 3]) {
    let mut raw_counts = [0u32; 256];
    for &b in &input[start..end] {
        raw_counts[usize::from(b)] += 1;
    }
    let init_prices = PriceModel::from_stats(&raw_counts, None, None, None);
    let mut cur = dp_parse_pass(
        input,
        chunk_start,
        start,
        end,
        distance_limit,
        bm,
        &init_prices,
        state.recent,
        max_sub_len,
        opt,
    );

    if passes <= 1 || cur.1.is_empty() {
        return cur;
    }

    let mut best_size = measure_block_bytes(input, start, end, &cur.0, &cur.1, state);
    let mut best = (cur.0.clone(), cur.1.clone(), cur.2);

    let mut prev_freqs: Option<ParseFreqs> = None;
    for pass in 1..passes {
        let mut freqs = ParseFreqs::from_parse(&cur.0, &cur.1, state.recent);
        if pass >= 2 {
            if let Some(ref pf) = prev_freqs {
                freqs.blend_with(pf);
            }
        }
        let prices = freqs.to_prices();
        prev_freqs = Some(freqs);

        let next = dp_parse_pass(
            input,
            chunk_start,
            start,
            end,
            distance_limit,
            bm,
            &prices,
            state.recent,
            max_sub_len,
            opt,
        );
        let sz = measure_block_bytes(input, start, end, &next.0, &next.1, state);
        if sz < best_size {
            best_size = sz;
            best = (next.0.clone(), next.1.clone(), next.2);
        }
        cur = next;
    }
    best
}

// ---------------------------------------------------------------------------
// Entropy-aware block splitting, local sub-block re-optimization, and merging
// ---------------------------------------------------------------------------

enum EncodedSubBlock {
    Rle { raw_len: usize, byte: u8 },
    Raw { start: usize, end: usize },
    Compressed { payload: Vec<u8> },
}

impl EncodedSubBlock {
    fn body_len(&self) -> usize {
        match self {
            Self::Rle { .. } => 1,
            Self::Raw { start, end } => end - start,
            Self::Compressed { payload } => payload.len(),
        }
    }

    fn write(&self, input: &[u8], last: bool, coded: &mut Vec<u8>) {
        match self {
            Self::Rle { raw_len, byte } => {
                block_header(coded, *raw_len, 1, last);
                coded.push(*byte);
            }
            Self::Raw { start, end } => {
                block_header(coded, end - start, 0, last);
                coded.extend_from_slice(&input[*start..*end]);
            }
            Self::Compressed { payload } => {
                block_header(coded, payload.len(), 2, last);
                coded.extend_from_slice(payload);
            }
        }
    }
}

#[derive(Clone)]
struct CoderState {
    recent: [usize; 3],
    huf: Option<literals::Huffman>,
    fse: PreviousFse,
}

impl Default for CoderState {
    fn default() -> Self {
        Self {
            recent: [1, 4, 8],
            huf: None,
            fse: PreviousFse::default(),
        }
    }
}

fn encode_sub_block(
    input: &[u8],
    raw_start: usize,
    raw_end: usize,
    lits: &[u8],
    raw_seqs: &[RawSeq],
    state: &CoderState,
) -> (EncodedSubBlock, CoderState) {
    let raw = &input[raw_start..raw_end];
    if !raw.is_empty() && raw.iter().all(|&b| b == raw[0]) {
        return (
            EncodedSubBlock::Rle {
                raw_len: raw.len(),
                byte: raw[0],
            },
            state.clone(),
        );
    }

    let mut next_recent = state.recent;
    let sequences = raw_to_sequences(raw_seqs, &mut next_recent);
    let (mut payload, new_tree) = literals::encode_with_previous(lits, state.huf.as_ref());
    let mut next_fse = state.fse.clone();
    fse::write_sequences_with_previous(&mut payload, &sequences, Some(&mut next_fse));

    if payload.len() < raw.len() {
        let next_huf = new_tree.or_else(|| state.huf.clone());
        (
            EncodedSubBlock::Compressed { payload },
            CoderState {
                recent: next_recent,
                huf: next_huf,
                fse: next_fse,
            },
        )
    } else {
        (
            EncodedSubBlock::Raw {
                start: raw_start,
                end: raw_end,
            },
            state.clone(),
        )
    }
}

struct SplitPoint {
    seq_idx: usize,
    lit_idx: usize,
    raw_pos: usize,
}

fn shannon_bits(counts: &[u32; 256], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let tot_f = f64::from(total);
    let mut sum = 0.0f64;
    let mut active = 0usize;
    for &c in counts {
        if c != 0 {
            active += 1;
            let cf = f64::from(c);
            sum += cf * (tot_f / cf).log2();
        }
    }
    let hdr_bits = (active.min(128) as f64) * 4.5 + 32.0;
    let raw_bits = tot_f * 8.0 + 24.0;
    (sum + hdr_bits).min(raw_bits)
}

fn seq_entropy_bits(ll: &[u32; 36], of: &[u32; 32], ml: &[u32; 53], n: u32) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let nf = f64::from(n);
    let axis = |arr: &[u32]| -> f64 {
        let mut s = 0.0f64;
        let mut act = 0usize;
        for &c in arr {
            if c != 0 {
                act += 1;
                let cf = f64::from(c);
                s += cf * (nf / cf).log2();
            }
        }
        s + (act as f64) * 4.0
    };
    axis(ll) + axis(of) + axis(ml)
}

#[derive(Clone)]
struct BucketStats {
    lit_hist: [u32; 256],
    lit_total: u32,
    ll_hist: [u32; 36],
    of_hist: [u32; 32],
    ml_hist: [u32; 53],
    seq_total: u32,
    extra_bits: u32,
    raw_bytes: u32,
}

impl BucketStats {
    fn zero() -> Self {
        Self {
            lit_hist: [0; 256],
            lit_total: 0,
            ll_hist: [0; 36],
            of_hist: [0; 32],
            ml_hist: [0; 53],
            seq_total: 0,
            extra_bits: 0,
            raw_bytes: 0,
        }
    }

    fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.lit_hist.iter_mut().zip(&other.lit_hist) {
            *a += b;
        }
        self.lit_total += other.lit_total;
        for (a, &b) in self.ll_hist.iter_mut().zip(&other.ll_hist) {
            *a += b;
        }
        for (a, &b) in self.of_hist.iter_mut().zip(&other.of_hist) {
            *a += b;
        }
        for (a, &b) in self.ml_hist.iter_mut().zip(&other.ml_hist) {
            *a += b;
        }
        self.seq_total += other.seq_total;
        self.extra_bits += other.extra_bits;
        self.raw_bytes += other.raw_bytes;
    }

    fn sub_assign(&mut self, other: &Self) {
        for (a, &b) in self.lit_hist.iter_mut().zip(&other.lit_hist) {
            *a -= b;
        }
        self.lit_total -= other.lit_total;
        for (a, &b) in self.ll_hist.iter_mut().zip(&other.ll_hist) {
            *a -= b;
        }
        for (a, &b) in self.of_hist.iter_mut().zip(&other.of_hist) {
            *a -= b;
        }
        for (a, &b) in self.ml_hist.iter_mut().zip(&other.ml_hist) {
            *a -= b;
        }
        self.seq_total -= other.seq_total;
        self.extra_bits -= other.extra_bits;
        self.raw_bytes -= other.raw_bytes;
    }

    fn est_bits(&self) -> f64 {
        let comp = shannon_bits(&self.lit_hist, self.lit_total)
            + seq_entropy_bits(&self.ll_hist, &self.of_hist, &self.ml_hist, self.seq_total)
            + f64::from(self.extra_bits);
        let raw = f64::from(self.raw_bytes) * 8.0 + 24.0;
        comp.min(raw)
    }
}

struct SubRange {
    start: usize,
    end: usize,
    lit_start: usize,
    lit_end: usize,
    seq_start: usize,
    seq_end: usize,
}

#[allow(clippy::too_many_arguments)]
fn find_splits_recursive(
    input: &[u8],
    lits: &[u8],
    raw_seqs: &[RawSeq],
    cuts: &[SplitPoint],
    buckets: &[BucketStats],
    b_start: usize,
    b_end: usize,
    depth: usize,
    max_candidates: usize,
    state: &CoderState,
) -> (Vec<SubRange>, usize, CoderState) {
    let p0 = &cuts[b_start];
    let p1 = &cuts[b_end];
    let (whole_blk, whole_state) = encode_sub_block(
        input,
        p0.raw_pos,
        p1.raw_pos,
        &lits[p0.lit_idx..p1.lit_idx],
        &raw_seqs[p0.seq_idx..p1.seq_idx],
        state,
    );
    let whole_cost = whole_blk.body_len() + 3;
    let whole_range = SubRange {
        start: p0.raw_pos,
        end: p1.raw_pos,
        lit_start: p0.lit_idx,
        lit_end: p1.lit_idx,
        seq_start: p0.seq_idx,
        seq_end: p1.seq_idx,
    };

    if depth == 0 || b_end - b_start < 2 || p1.raw_pos - p0.raw_pos < 5120 {
        return (vec![whole_range], whole_cost, whole_state);
    }

    let mut right = BucketStats::zero();
    for b in &buckets[b_start..b_end] {
        right.add_assign(b);
    }
    let whole_est = right.est_bits();
    let mut left = BucketStats::zero();

    let mut top: Vec<(f64, usize)> = Vec::with_capacity(b_end - b_start);
    for mid in (b_start + 1)..b_end {
        left.add_assign(&buckets[mid - 1]);
        right.sub_assign(&buckets[mid - 1]);
        let split_est = left.est_bits() + right.est_bits() + 24.0;
        let saving = whole_est - split_est;
        if saving > 24.0 {
            top.push((saving, mid));
        }
    }
    if top.is_empty() {
        return (vec![whole_range], whole_cost, whole_state);
    }
    top.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut best_mid = None;
    let mut best_cost = whole_cost;
    for &(_, mid) in top.iter().take(max_candidates) {
        let pm = &cuts[mid];
        let (l_blk, l_state) = encode_sub_block(
            input,
            p0.raw_pos,
            pm.raw_pos,
            &lits[p0.lit_idx..pm.lit_idx],
            &raw_seqs[p0.seq_idx..pm.seq_idx],
            state,
        );
        let (r_blk, _) = encode_sub_block(
            input,
            pm.raw_pos,
            p1.raw_pos,
            &lits[pm.lit_idx..p1.lit_idx],
            &raw_seqs[pm.seq_idx..p1.seq_idx],
            &l_state,
        );
        let cost = l_blk.body_len() + 3 + r_blk.body_len() + 3;
        if cost < best_cost {
            best_cost = cost;
            best_mid = Some(mid);
        }
    }

    if let Some(mid) = best_mid {
        let (mut l_ranges, l_cost, l_state) = find_splits_recursive(
            input,
            lits,
            raw_seqs,
            cuts,
            buckets,
            b_start,
            mid,
            depth - 1,
            max_candidates,
            state,
        );
        let (r_ranges, r_cost, r_state) = find_splits_recursive(
            input,
            lits,
            raw_seqs,
            cuts,
            buckets,
            mid,
            b_end,
            depth - 1,
            max_candidates,
            &l_state,
        );
        if l_cost + r_cost < whole_cost {
            l_ranges.extend(r_ranges);
            return (l_ranges, l_cost + r_cost, r_state);
        }
    }

    (vec![whole_range], whole_cost, whole_state)
}

enum ParsedSubChunk {
    Rle(usize, usize, u8),
    Block(usize, usize, Vec<u8>, Vec<RawSeq>),
}

#[allow(clippy::too_many_arguments)]
fn split_and_reparse_chunk(
    input: &[u8],
    start: usize,
    end: usize,
    distance_limit: usize,
    bm: &BlockMatches,
    lits: Vec<u8>,
    raw_seqs: Vec<RawSeq>,
    cfg: OptConfig,
    local_state: &mut CoderState,
    opt: &mut OptScratch,
    out: &mut Vec<ParsedSubChunk>,
) {
    let raw_len = end - start;
    if cfg.split_depth == 0 || raw_len < 5120 || raw_seqs.len() < 32 {
        let (_, next_state) = encode_sub_block(input, start, end, &lits, &raw_seqs, local_state);
        *local_state = next_state;
        out.push(ParsedSubChunk::Block(start, end, lits, raw_seqs));
        return;
    }

    const TARGET_BUCKET: usize = 1024;
    let mut cuts = Vec::with_capacity(raw_len / TARGET_BUCKET + 4);
    cuts.push(SplitPoint {
        seq_idx: 0,
        lit_idx: 0,
        raw_pos: start,
    });

    let mut cur_raw = start;
    let mut cur_lit = 0usize;
    let mut next_target = start + TARGET_BUCKET;
    let mut buckets = Vec::with_capacity(raw_len / TARGET_BUCKET + 4);
    let mut cur_bucket = BucketStats::zero();
    let mut recent = local_state.recent;

    for (i, seq) in raw_seqs.iter().enumerate() {
        let ll = seq.lit_len as usize;
        let dist = seq.distance as usize;
        let ml = seq.match_len as usize;
        for &b in &lits[cur_lit..cur_lit + ll] {
            cur_bucket.lit_hist[usize::from(b)] += 1;
        }
        cur_bucket.lit_total += ll as u32;
        let oc = offset_code(dist, ll != 0, &recent);
        update_offsets(&mut recent, dist, oc, ll != 0);
        let ll_c = super::Code::literal(ll);
        let of_b = oc.ilog2() as u8;
        let ml_c = super::Code::matched(ml);
        cur_bucket.ll_hist[usize::from(ll_c.symbol)] += 1;
        cur_bucket.of_hist[usize::from(of_b)] += 1;
        cur_bucket.ml_hist[usize::from(ml_c.symbol)] += 1;
        cur_bucket.seq_total += 1;
        cur_bucket.extra_bits += u32::from(ll_c.bits) + u32::from(of_b) + u32::from(ml_c.bits);
        cur_bucket.raw_bytes += (ll + ml) as u32;

        cur_lit += ll;
        cur_raw += ll + ml;

        if cur_raw >= next_target && end - cur_raw >= 1024 {
            buckets.push(cur_bucket);
            cur_bucket = BucketStats::zero();
            cuts.push(SplitPoint {
                seq_idx: i + 1,
                lit_idx: cur_lit,
                raw_pos: cur_raw,
            });
            next_target = cur_raw + TARGET_BUCKET;
        }
    }

    let tail_lits = lits.len() - cur_lit;
    if tail_lits >= 1024 && cur_bucket.raw_bytes >= 1024 {
        buckets.push(cur_bucket);
        cur_bucket = BucketStats::zero();
        cuts.push(SplitPoint {
            seq_idx: raw_seqs.len(),
            lit_idx: cur_lit,
            raw_pos: cur_raw,
        });
    }
    if tail_lits > 0 {
        for &b in &lits[cur_lit..] {
            cur_bucket.lit_hist[usize::from(b)] += 1;
        }
        cur_bucket.lit_total += tail_lits as u32;
        cur_bucket.raw_bytes += tail_lits as u32;
    }
    if cur_bucket.raw_bytes > 0 || buckets.is_empty() {
        buckets.push(cur_bucket);
        cuts.push(SplitPoint {
            seq_idx: raw_seqs.len(),
            lit_idx: lits.len(),
            raw_pos: end,
        });
    } else if let Some(last) = cuts.last_mut() {
        last.seq_idx = raw_seqs.len();
        last.lit_idx = lits.len();
        last.raw_pos = end;
    }

    let (ranges, _, next_state) = find_splits_recursive(
        input,
        &lits,
        &raw_seqs,
        &cuts,
        &buckets,
        0,
        buckets.len(),
        cfg.split_depth,
        cfg.split_candidates,
        local_state,
    );

    if ranges.len() == 1 {
        *local_state = next_state;
        out.push(ParsedSubChunk::Block(start, end, lits, raw_seqs));
        return;
    }

    let mut sub_state = local_state.clone();
    for r in ranges {
        let orig_lits = &lits[r.lit_start..r.lit_end];
        let orig_seqs = &raw_seqs[r.seq_start..r.seq_end];
        if cfg.reparse_splits_passes > 0 && r.end - r.start >= 3072 {
            let (orig_enc, orig_next_state) =
                encode_sub_block(input, r.start, r.end, orig_lits, orig_seqs, &sub_state);
            let mut best_lits = orig_lits.to_vec();
            let mut best_seqs = orig_seqs.to_vec();
            let mut best_len = orig_enc.body_len();
            let mut best_next_state = orig_next_state;

            let mut freqs = ParseFreqs::from_parse(orig_lits, orig_seqs, sub_state.recent);
            for _ in 0..cfg.reparse_splits_passes {
                let prices = freqs.to_prices();
                let (rlits, rseqs, _) = dp_parse_pass(
                    input,
                    start,
                    r.start,
                    r.end,
                    distance_limit,
                    bm,
                    &prices,
                    sub_state.recent,
                    cfg.max_sub_len,
                    opt,
                );
                let (enc, ns) = encode_sub_block(input, r.start, r.end, &rlits, &rseqs, &sub_state);
                let len = enc.body_len();
                let next_freqs = ParseFreqs::from_parse(&rlits, &rseqs, sub_state.recent);
                if len < best_len {
                    best_len = len;
                    best_lits = rlits;
                    best_seqs = rseqs;
                    best_next_state = ns;
                }
                freqs = next_freqs;
            }
            sub_state = best_next_state;
            out.push(ParsedSubChunk::Block(r.start, r.end, best_lits, best_seqs));
        } else {
            let (_, ns) = encode_sub_block(input, r.start, r.end, orig_lits, orig_seqs, &sub_state);
            sub_state = ns;
            out.push(ParsedSubChunk::Block(
                r.start,
                r.end,
                orig_lits.to_vec(),
                orig_seqs.to_vec(),
            ));
        }
    }
    *local_state = sub_state;
}

fn process_group(
    input: &[u8],
    starts: &[usize],
    block_size: usize,
    distance_limit: usize,
    cfg: OptConfig,
) -> Vec<ParsedSubChunk> {
    let first_start = starts[0];
    let mut finder = BtFinder::new(distance_limit, cfg);
    let mut bm = BlockMatches::new();
    let mut opt = OptScratch::new(block_size + 1);
    let mut local_state = CoderState::default();

    let warmup_from = first_start.saturating_sub(distance_limit);
    if warmup_from < first_start {
        finder.warmup(input, warmup_from, first_start);
    }

    let mut out = Vec::with_capacity(starts.len() * 2);
    for &start in starts {
        let end = (start + block_size).min(input.len());
        let block = &input[start..end];
        if block.iter().all(|&b| b == block[0]) {
            finder.warmup(input, start.max(end.saturating_sub(16)), end);
            out.push(ParsedSubChunk::Rle(start, end, block[0]));
            continue;
        }
        finder.collect_block(input, start, end, &mut bm);
        let (lits, raw_seqs, _) = parse_range_iterative(
            input,
            start,
            start,
            end,
            distance_limit,
            &bm,
            &local_state,
            cfg.dp_passes,
            cfg.max_sub_len,
            &mut opt,
        );
        split_and_reparse_chunk(
            input,
            start,
            end,
            distance_limit,
            &bm,
            lits,
            raw_seqs,
            cfg,
            &mut local_state,
            &mut opt,
            &mut out,
        );
    }
    out
}

fn merge_parsed_blocks(
    s1: usize,
    e1: usize,
    lits1: &[u8],
    seqs1: &[RawSeq],
    lits2: &[u8],
    seqs2: &[RawSeq],
) -> (Vec<u8>, Vec<RawSeq>) {
    let covered1: usize = seqs1
        .iter()
        .map(|s| s.lit_len as usize + s.match_len as usize)
        .sum();
    let tail1 = (e1 - s1) - covered1;

    let mut merged_lits = Vec::with_capacity(lits1.len() + lits2.len());
    merged_lits.extend_from_slice(lits1);
    merged_lits.extend_from_slice(lits2);

    let mut merged_seqs = Vec::with_capacity(seqs1.len() + seqs2.len());
    merged_seqs.extend_from_slice(seqs1);
    if let Some((&first2, rest2)) = seqs2.split_first() {
        merged_seqs.push(RawSeq {
            lit_len: first2.lit_len + tail1 as u32,
            distance: first2.distance,
            match_len: first2.match_len,
        });
        merged_seqs.extend_from_slice(rest2);
    }
    (merged_lits, merged_seqs)
}

pub(super) fn encode_frame_opt(
    source: &[u8],
    header: FrameHeader,
    input: &[u8],
    cfg: OptConfig,
    limit: usize,
) -> Result<Vec<u8>, usize> {
    let body_limit = limit - if header.checksum { 4 } else { 0 };
    let mut coded = Vec::with_capacity(limit.min(input.len() + 64));
    coded.extend_from_slice(&source[..header.header_len]);

    if input.is_empty() {
        block_header(&mut coded, 0, 0, true);
    } else {
        let window = header.window as usize;
        let block_size = window.clamp(1, MAX_BLOCK);
        let distance_limit = input.len().min(window).min(cfg.history);
        let starts: Vec<usize> = (0..input.len()).step_by(block_size).collect();

        let sub_chunks: Vec<ParsedSubChunk> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let win_size = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 23);
                let mem_cap_groups = if win_size <= (1 << 21) {
                    4
                } else if win_size <= (1 << 22) {
                    2
                } else {
                    1
                };
                let num_groups = starts
                    .len()
                    .min(mem_cap_groups)
                    .min(rayon::current_num_threads().max(1));

                if starts.len() >= 2 && num_groups >= 2 {
                    use rayon::prelude::*;
                    let group_size = starts.len().div_ceil(num_groups);
                    let group_ranges: Vec<(usize, usize)> = (0..starts.len())
                        .step_by(group_size)
                        .map(|g| (g, (g + group_size).min(starts.len())))
                        .collect();

                    group_ranges
                        .par_iter()
                        .flat_map(|&(g_start, g_end)| {
                            process_group(
                                input,
                                &starts[g_start..g_end],
                                block_size,
                                distance_limit,
                                cfg,
                            )
                        })
                        .collect()
                } else {
                    process_group(input, &starts, block_size, distance_limit, cfg)
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                process_group(input, &starts, block_size, distance_limit, cfg)
            }
        };

        // Emit sub-blocks sequentially with exact cross-block Huffman/FSE reuse and
        // greedy merging of adjacent sub-blocks across chunk seams when strictly smaller.
        let mut state = CoderState::default();
        let mut i = 0usize;
        let total = sub_chunks.len();
        while i < total {
            match &sub_chunks[i] {
                ParsedSubChunk::Rle(start, end, byte) => {
                    if coded.len() >= body_limit {
                        return Err(*start);
                    }
                    let last = i + 1 == total;
                    block_header(&mut coded, end - start, 1, last);
                    coded.push(*byte);
                    i += 1;
                }
                ParsedSubChunk::Block(s0, e0, lits0, seqs0) => {
                    if coded.len() >= body_limit {
                        return Err(*s0);
                    }
                    let cur_s = *s0;
                    let mut cur_e = *e0;
                    let mut cur_lits: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(lits0);
                    let mut cur_seqs: std::borrow::Cow<'_, [RawSeq]> =
                        std::borrow::Cow::Borrowed(seqs0);
                    let (mut cur_blk, mut cur_next_state) =
                        encode_sub_block(input, cur_s, cur_e, &cur_lits, &cur_seqs, &state);
                    i += 1;

                    // Try merging with subsequent sub-block(s) across artificial 128 KiB seams.
                    while i < total {
                        if let ParsedSubChunk::Block(s2, e2, lits2, seqs2) = &sub_chunks[i] {
                            if *s2 == cur_e && *e2 - cur_s <= block_size {
                                let (blk2, _) = encode_sub_block(
                                    input,
                                    *s2,
                                    *e2,
                                    lits2,
                                    seqs2,
                                    &cur_next_state,
                                );
                                let sep_cost = cur_blk.body_len() + 3 + blk2.body_len() + 3;
                                let (mlits, mseqs) = merge_parsed_blocks(
                                    cur_s, cur_e, &cur_lits, &cur_seqs, lits2, seqs2,
                                );
                                let (mblk, mstate) =
                                    encode_sub_block(input, cur_s, *e2, &mlits, &mseqs, &state);
                                if mblk.body_len() + 3 < sep_cost {
                                    cur_e = *e2;
                                    cur_lits = std::borrow::Cow::Owned(mlits);
                                    cur_seqs = std::borrow::Cow::Owned(mseqs);
                                    cur_blk = mblk;
                                    cur_next_state = mstate;
                                    i += 1;
                                    continue;
                                }
                            }
                        }
                        break;
                    }

                    let last = i == total;
                    cur_blk.write(input, last, &mut coded);
                    state = cur_next_state;
                }
            }
        }
    }

    if coded.len() >= body_limit {
        return Err(input.len());
    }
    if header.checksum {
        coded.extend_from_slice(&source[source.len() - 4..]);
    }
    Ok(coded)
}
