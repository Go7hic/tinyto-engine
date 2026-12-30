//! Writes ordinary Zstandard frames with the source frame's header and checksum.

pub(super) mod decoder;
mod fse;
mod literals;
mod opt;

use super::{framing::MAX_BLOCK_SIZE as MAX_BLOCK, Effort, FrameHeader};
const NO_POSITION: u32 = u32::MAX;
const SHORTEST_LITERAL_BITS: usize = 7;

#[derive(Clone, Copy)]
struct Search {
    history: usize,
    probes: usize,
    lazy_limit: usize,
    text_literal_bits: usize,
    match_bits: usize,
    lookahead_margin: usize, // In half-literal increments.
    second_lookahead: bool,
}

pub(super) fn encode(
    source: &[u8],
    header: FrameHeader,
    input: &[u8],
    effort: Effort,
) -> Option<Vec<u8>> {
    match effort {
        Effort::Smart => {
            let cfg = opt::OptConfig {
                history: 4 << 20,
                bt_depth: 96,
                warmup_depth: 32,
                sufficient_len: 512,
                max_sub_len: 56,
                dp_passes: 3,
                split_depth: 2,
                split_candidates: 2,
                reparse_splits_passes: 1,
            };
            return opt::encode_frame_opt(source, header, input, cfg, source.len()).ok();
        }
        Effort::Archive => {
            let cfg = opt::OptConfig {
                history: 8 << 20,
                bt_depth: 384,
                warmup_depth: 128,
                sufficient_len: 1024,
                max_sub_len: 80,
                dp_passes: 4,
                split_depth: 3,
                split_candidates: 4,
                reparse_splits_passes: 2,
            };
            return opt::encode_frame_opt(source, header, input, cfg, source.len()).ok();
        }
        Effort::Fast => {}
    }

    let (history, probes, lazy_limit) = (1024 << 10, 2, 16);
    let search = Search {
        history,
        probes,
        lazy_limit,
        text_literal_bits: 5,
        match_bits: 12,
        lookahead_margin: 2,
        second_lookahead: false,
    };
    // The wider prefix search is bounded to medium-sized text frames. It
    // exposes longer matches without adding a second encode pass.
    let medium_text = (8 << 20..=24 << 20).contains(&input.len())
        && is_text_frame(input)
        && !has_short_period(input);
    if medium_text {
        let search = match effort {
            Effort::Fast => Search {
                history: 2048 << 10,
                match_bits: 8,
                ..search
            },
            Effort::Archive => Search {
                probes: 24,
                text_literal_bits: 6,
                match_bits: 8,
                lookahead_margin: 1,
                second_lookahead: true,
                ..search
            },
            _ => Search {
                history: 4096 << 10,
                probes: 12,
                lookahead_margin: 0,
                ..search
            },
        };
        return encode_frame::<12, 2>(source, header, input, search, source.len()).ok();
    }
    if input.len() >= 64 << 10
        && matches!(effort, Effort::Fast | Effort::Archive)
        && is_text_frame(input)
        && !has_short_period(input)
    {
        return encode_text(source, header, input, effort, search);
    }
    if matches!(effort, Effort::Smart)
        && (1024..=8 * 1024 * 1024).contains(&input.len())
        && is_text_frame(input)
    {
        let deeper = Search {
            probes: 40,
            text_literal_bits: 6,
            ..search
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (base, deep) = rayon::join(
                || encode_frame::<8, 1>(source, header, input, search, source.len()),
                || encode_frame::<8, 1>(source, header, input, deeper, source.len()),
            );
            return match (base.ok(), deep.ok()) {
                (Some(a), Some(b)) => Some(if b.len() < a.len() { b } else { a }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
        }
        #[cfg(target_arch = "wasm32")]
        {
            let best = encode_frame::<8, 1>(source, header, input, search, source.len());
            let promising = match &best {
                Ok(_) => true,
                Err(processed) => *processed >= input.len() - input.len() / 8,
            };
            if promising {
                let limit = best.as_ref().map_or(source.len(), Vec::len);
                return encode_frame::<8, 1>(source, header, input, deeper, limit)
                    .or(best)
                    .ok();
            }
            return best.ok();
        }
    }
    encode_frame::<8, 1>(source, header, input, search, source.len()).ok()
}

fn is_text_frame(input: &[u8]) -> bool {
    let sample = input.iter().step_by(97);
    let sampled = sample.len();
    let text = sample
        .filter(|&&byte| byte.is_ascii_graphic() || byte.is_ascii_whitespace())
        .count();
    text * 5 >= sampled * 4
}

// A repeating short stride already gives the basic search cheap matches.
fn has_short_period(input: &[u8]) -> bool {
    const MAX_STRIDE: usize = 128;
    const SAMPLE: usize = 512;
    let first = input.len() / 7 + MAX_STRIDE;
    let second = input.len() * 3 / 7 + MAX_STRIDE;
    let matches_at = |start: usize, stride: usize| {
        input[start..start + SAMPLE]
            .iter()
            .step_by(4)
            .zip(input[start - stride..].iter().step_by(4))
            .filter(|&(&a, &b)| a != 0 && a == b)
            .count()
            >= 96
    };
    (8..=MAX_STRIDE).any(|stride| matches_at(first, stride) && matches_at(second, stride))
}

fn encode_text(
    source: &[u8],
    header: FrameHeader,
    input: &[u8],
    effort: Effort,
    search: Search,
) -> Option<Vec<u8>> {
    if matches!(effort, Effort::Fast) {
        if input.len() >= 8 << 20 {
            let search = Search {
                history: 2048 << 10,
                ..search
            };
            return encode_frame::<12, 2>(source, header, input, search, source.len()).ok();
        }
        let search = Search {
            history: 2048 << 10,
            probes: 4,
            lazy_limit: 24,
            text_literal_bits: 6,
            ..search
        };
        return encode_frame::<12, 1>(source, header, input, search, source.len()).ok();
    }

    // Bound the work of the per-byte parser to frames no longer than 256 KiB.
    if input.len() <= 2 * MAX_BLOCK {
        let search = Search {
            probes: 6,
            text_literal_bits: SHORTEST_LITERAL_BITS,
            match_bits: 10,
            ..search
        };
        return encode_frame::<16, 2>(source, header, input, search, source.len()).ok();
    }

    let search = if input.len() >= 8 << 20 {
        Search {
            probes: 12,
            text_literal_bits: 5,
            lookahead_margin: 0,
            ..search
        }
    } else {
        Search {
            probes: 18,
            text_literal_bits: 6,
            match_bits: 8,
            lookahead_margin: 1,
            second_lookahead: true,
            ..search
        }
    };
    encode_frame::<12, 2>(source, header, input, search, source.len()).ok()
}

#[inline(always)]
fn div_lit_bits(x: usize, literal_bits: usize) -> usize {
    match literal_bits {
        8 => x >> 3,
        5 => ((x as u64 * 0xCCCC_CCCD) >> 34) as usize,
        6 => ((x as u64 * 0xAAAA_AAAB) >> 34) as usize,
        7 => ((x as u64 * 0x9249_2493) >> 34) as usize,
        _ => x / literal_bits,
    }
}

fn raw_to_sequences(raw_seqs: &[RawSeq], recent: &mut [usize; 3]) -> Vec<Sequence> {
    let mut sequences = Vec::with_capacity(raw_seqs.len());
    for seq in raw_seqs {
        let ll = seq.lit_len as usize;
        let dist = seq.distance as usize;
        let ml = seq.match_len as usize;
        let offset = offset_code(dist, ll != 0, recent);
        update_offsets(recent, dist, offset, ll != 0);
        sequences.push(Sequence::new(ll, offset, ml));
    }
    sequences
}

#[derive(Clone, Copy)]
struct RawSeq {
    lit_len: u32,
    distance: u32,
    match_len: u32,
}

// Returns the input position at which the frame reached its byte budget.
fn encode_frame<const PREFIX: usize, const LONG_SLOTS: usize>(
    source: &[u8],
    header: FrameHeader,
    input: &[u8],
    search: Search,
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
        let starts: Vec<usize> = (0..input.len()).step_by(block_size).collect();

        #[cfg(not(target_arch = "wasm32"))]
        if starts.len() >= 4 && search.probes >= 8 {
            use rayon::prelude::*;

            let distance_limit = input.len().min(window).min(search.history);
            let num_groups = starts.len().min(4).min(rayon::current_num_threads().max(1));
            let group_size = starts.len().div_ceil(num_groups);
            let group_ranges: Vec<(usize, usize)> = (0..starts.len())
                .step_by(group_size)
                .map(|g| (g, (g + group_size).min(starts.len())))
                .collect();

            enum ParsedBlock {
                Rle(u8, usize),
                Compressed(Vec<u8>, Vec<RawSeq>),
            }

            let groups: Vec<Vec<(usize, usize, bool, ParsedBlock)>> = group_ranges
                .par_iter()
                .map(|&(g_start, g_end)| {
                    let first_start = starts[g_start];
                    let mut finder = MatchFinder::<PREFIX, LONG_SLOTS>::new(distance_limit, search);
                    let mut local_recent = [1, 4, 8];
                    let warmup_from = first_start.saturating_sub(distance_limit);
                    if warmup_from < first_start {
                        let prime_from = first_start.saturating_sub(256).max(warmup_from);
                        if warmup_from < prime_from {
                            finder.warmup(input, warmup_from, prime_from);
                        }
                        let _ = finder.parse_raw(input, prime_from, first_start, &mut local_recent);
                    }
                    let mut out = Vec::with_capacity(g_end - g_start);
                    for &start in &starts[g_start..g_end] {
                        let end = (start + block_size).min(input.len());
                        let block = &input[start..end];
                        let last = end == input.len();
                        if block.iter().all(|&byte| byte == block[0]) {
                            finder.index(input, start.max(end.saturating_sub(4)), end);
                            out.push((start, end, last, ParsedBlock::Rle(block[0], block.len())));
                            continue;
                        }
                        let mut offsets = local_recent;
                        let (lits, raw_seqs) = if PREFIX == 16 {
                            finder.parse_shortest_raw(input, start, end, &mut offsets)
                        } else {
                            finder.parse_raw(input, start, end, &mut offsets)
                        };
                        local_recent = offsets;
                        out.push((start, end, last, ParsedBlock::Compressed(lits, raw_seqs)));
                    }
                    out
                })
                .collect();

            // Resolve cross-block repeat offsets sequentially (microseconds), then FSE-encode
            // all sequence sections in parallel while literal Huffman reuse runs in block order.
            enum ResolvedBlock {
                Rle(usize, bool, u8, usize),
                Compressed(
                    usize,
                    usize,
                    bool,
                    Vec<u8>,
                    Vec<RawSeq>,
                    Vec<Sequence>,
                    [usize; 3],
                    [usize; 3],
                ),
            }
            let mut resolved = Vec::with_capacity(starts.len());
            let mut spec_recent = [1, 4, 8];
            for group in groups {
                for (start, end, last, parsed) in group {
                    match parsed {
                        ParsedBlock::Rle(byte, len) => {
                            resolved.push(ResolvedBlock::Rle(start, last, byte, len));
                        }
                        ParsedBlock::Compressed(lits, raw_seqs) => {
                            let before = spec_recent;
                            let mut offsets = spec_recent;
                            let sequences = raw_to_sequences(&raw_seqs, &mut offsets);
                            spec_recent = offsets;
                            resolved.push(ResolvedBlock::Compressed(
                                start, end, last, lits, raw_seqs, sequences, before, offsets,
                            ));
                        }
                    }
                }
            }

            let seq_bytes: Vec<Vec<u8>> = resolved
                .par_iter()
                .map(|blk| match blk {
                    ResolvedBlock::Rle(..) => Vec::new(),
                    ResolvedBlock::Compressed(_, _, _, _, _, sequences, _, _) => {
                        let mut buf = Vec::with_capacity(sequences.len() * 4 + 32);
                        fse::write_sequences(&mut buf, sequences);
                        buf
                    }
                })
                .collect();

            let mut recent = [1, 4, 8];
            let mut previous_tree: Option<literals::Huffman> = None;
            for (blk, seq_buf) in resolved.into_iter().zip(seq_bytes) {
                match blk {
                    ResolvedBlock::Rle(start, last, byte, len) => {
                        if coded.len() >= body_limit {
                            return Err(start);
                        }
                        block_header(&mut coded, len, 1, last);
                        coded.push(byte);
                    }
                    ResolvedBlock::Compressed(
                        start,
                        end,
                        last,
                        lits,
                        raw_seqs,
                        _,
                        before,
                        after,
                    ) => {
                        if coded.len() >= body_limit {
                            return Err(start);
                        }
                        let block = &input[start..end];
                        let (lit_buf, tree) =
                            literals::encode_with_previous(&lits, previous_tree.as_ref());
                        let (seq_buf, next_recent) = if before == recent {
                            (seq_buf, after)
                        } else {
                            let mut offsets = recent;
                            let seqs = raw_to_sequences(&raw_seqs, &mut offsets);
                            let mut buf = Vec::with_capacity(seqs.len() * 4 + 32);
                            fse::write_sequences(&mut buf, &seqs);
                            (buf, offsets)
                        };
                        let total_len = lit_buf.len() + seq_buf.len();
                        if total_len < block.len() {
                            block_header(&mut coded, total_len, 2, last);
                            coded.extend_from_slice(&lit_buf);
                            coded.extend_from_slice(&seq_buf);
                            if tree.is_some() {
                                previous_tree = tree;
                            }
                            recent = next_recent;
                        } else {
                            block_header(&mut coded, block.len(), 0, last);
                            coded.extend_from_slice(block);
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
            return Ok(coded);
        }

        let mut finder = MatchFinder::<PREFIX, LONG_SLOTS>::new(input.len().min(window), search);
        let mut recent = [1, 4, 8];
        let mut previous_tree: Option<literals::Huffman> = None;
        for &start in &starts {
            // The rest of this frame can only add bytes.
            if coded.len() >= body_limit {
                return Err(start);
            }
            let end = (start + block_size).min(input.len());
            let block = &input[start..end];
            let last = end == input.len();
            if block.iter().all(|&byte| byte == block[0]) {
                block_header(&mut coded, block.len(), 1, last);
                coded.push(block[0]);
                // Keep a suffix of a uniform block available as match history.
                finder.index(input, start.max(end.saturating_sub(4)), end);
                continue;
            }

            let mut offsets = recent;
            let (literals, raw_seqs) = if PREFIX == 16 {
                finder.parse_shortest_raw(input, start, end, &mut offsets)
            } else {
                finder.parse_raw(input, start, end, &mut offsets)
            };
            let mut seq_offsets = recent;
            let sequences = raw_to_sequences(&raw_seqs, &mut seq_offsets);
            debug_assert_eq!(offsets, seq_offsets);
            let (mut candidate, tree) =
                literals::encode_with_previous(&literals, previous_tree.as_ref());
            fse::write_sequences(&mut candidate, &sequences);
            if candidate.len() < block.len() {
                block_header(&mut coded, candidate.len(), 2, last);
                coded.extend_from_slice(&candidate);
                if tree.is_some() {
                    previous_tree = tree;
                }
                recent = offsets;
            } else {
                block_header(&mut coded, block.len(), 0, last);
                coded.extend_from_slice(block);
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

fn block_header(output: &mut Vec<u8>, size: usize, kind: u32, last: bool) {
    let header = (size as u32) << 3 | kind << 1 | u32::from(last);
    output.extend_from_slice(&header.to_le_bytes()[..3]);
}

#[derive(Default)]
struct Match {
    length: usize,
    distance: usize,
    saving: usize,
}

// A bucket holds the latest offsets for one prefix, or one offset per prefix
// when the shortest-path parser uses both eight- and sixteen-byte prefixes.
type HashKeys<const LONG_SLOTS: usize> = (usize, Option<[usize; LONG_SLOTS]>);

struct MatchFinder<const PREFIX: usize, const LONG_SLOTS: usize> {
    hash_shift: u32,
    heads: Vec<u32>,
    long: Vec<[u32; LONG_SLOTS]>,
    links: Vec<u32>,
    distance_limit: usize,
    probes: usize,
    lazy_limit: usize,
    text_literal_bits: usize,
    match_bits: usize,
    lookahead_margin: usize,
    second_lookahead: bool,
}

impl<const PREFIX: usize, const LONG_SLOTS: usize> MatchFinder<PREFIX, LONG_SLOTS> {
    fn new(distance_limit: usize, search: Search) -> Self {
        let distance_limit = distance_limit.min(search.history);
        let buckets = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 18);
        let links_len = distance_limit.next_power_of_two().clamp(1 << 10, 1 << 22);
        Self {
            hash_shift: 64 - buckets.ilog2(),
            heads: vec![NO_POSITION; buckets],
            long: vec![[NO_POSITION; LONG_SLOTS]; buckets],
            links: vec![NO_POSITION; links_len],
            distance_limit,
            probes: search.probes,
            lazy_limit: search.lazy_limit,
            text_literal_bits: search.text_literal_bits,
            match_bits: search.match_bits,
            lookahead_margin: search.lookahead_margin,
            second_lookahead: search.second_lookahead,
        }
    }

    #[inline(always)]
    fn hash(&self, word: u64) -> usize {
        (word.wrapping_mul(0xc2b2_ae3d_27d4_eb4f) >> self.hash_shift) as usize
    }

    #[inline(always)]
    fn window_keys(&self, bytes: &[u8]) -> HashKeys<LONG_SLOTS> {
        let word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let suffix = match PREFIX {
            12 => u64::from(u32::from_le_bytes(bytes[8..12].try_into().unwrap())),
            16 => u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            _ => 0,
        };
        let short = self.hash(u64::from(word as u32));
        let long = self.hash(word ^ suffix.rotate_left(23));
        let keys = std::array::from_fn(|slot| {
            if PREFIX == 16 && slot == 0 {
                self.hash(word)
            } else {
                long
            }
        });
        (short, Some(keys))
    }

    #[inline(always)]
    fn keys(&self, input: &[u8], at: usize) -> HashKeys<LONG_SLOTS> {
        if let Some(bytes) = input.get(at..at + PREFIX) {
            self.window_keys(bytes)
        } else {
            let word = u32::from_le_bytes(input[at..at + 4].try_into().unwrap());
            (self.hash(u64::from(word)), None)
        }
    }

    #[inline(always)]
    fn candidates(&self, (short, long): HashKeys<LONG_SLOTS>) -> (u32, [u32; LONG_SLOTS]) {
        let older = long.map_or([NO_POSITION; LONG_SLOTS], |keys| {
            if PREFIX == 16 {
                std::array::from_fn(|slot| self.long[keys[slot]][slot])
            } else {
                self.long[keys[0]]
            }
        });
        (self.heads[short], older)
    }

    #[inline(always)]
    fn insert(&mut self, input: &[u8], at: usize) -> (u32, [u32; LONG_SLOTS]) {
        self.insert_keys(at, self.keys(input, at))
    }

    #[inline(always)]
    fn insert_keys(
        &mut self,
        at: usize,
        (short, long): HashKeys<LONG_SLOTS>,
    ) -> (u32, [u32; LONG_SLOTS]) {
        let prior = std::mem::replace(&mut self.heads[short], at as u32);
        let older = long.map_or([NO_POSITION; LONG_SLOTS], |keys| {
            if PREFIX == 16 {
                std::array::from_fn(|slot| {
                    std::mem::replace(&mut self.long[keys[slot]][slot], at as u32)
                })
            } else {
                let entries = &mut self.long[keys[0]];
                let previous = *entries;
                if LONG_SLOTS == 2 {
                    entries[1] = previous[0];
                }
                entries[0] = at as u32;
                previous
            }
        });
        let slot = at & (self.links.len() - 1);
        self.links[slot] = prior;
        (prior, older)
    }

    fn find(
        &self,
        input: &[u8],
        at: usize,
        end: usize,
        candidates: (u32, [u32; LONG_SLOTS]),
        has_literals: bool,
        recent: &[usize; 3],
        literal_bits: usize,
    ) -> Match {
        let literal_bits = if PREFIX == 16 {
            SHORTEST_LITERAL_BITS
        } else {
            literal_bits
        };
        let (mut prior, older) = candidates;
        let right = &input[at..end];
        let word = u32::from_le_bytes(right[..4].try_into().unwrap());
        let mut best = Match::default();
        let match_bits = match PREFIX {
            8 => 12,
            // Let the shortest-path parser consider matches near its price cutoff.
            16 => self.match_bits - 2,
            _ => self.match_bits,
        };
        // Callers check the candidate's history window before comparing bytes.
        let consider = |best: &mut Match, back: u32| {
            let distance = at - back as usize;
            let left = &input[back as usize..];
            let different = u32::from_le_bytes(left[..4].try_into().unwrap()) ^ word;
            if different & 0x00ff_ffff != 0 {
                return 0;
            }
            let offset = offset_code(distance, has_literals, recent);
            // A repeat offset can make a three-byte copy pay for itself.
            if offset > 3 && different != 0 {
                return 0;
            }
            let overhead = match_bits + offset.ilog2() as usize;
            let useful = div_lit_bits(best.saving + overhead, literal_bits) + 1;
            if useful > right.len() || (useful > 4 && left[useful - 1] != right[useful - 1]) {
                return 0;
            }
            let length = if different == 0 {
                4 + match_length(&left[4..], &right[4..])
            } else {
                3
            };
            let saving = (length * literal_bits).saturating_sub(overhead);
            if saving > best.saving {
                *best = Match {
                    length,
                    distance,
                    saving,
                };
            }
            length
        };
        let first = if has_literals {
            recent[0]
        } else {
            recent[0] - 1
        };
        let last = if has_literals { 0 } else { recent[0] };
        let recent_limit = at.min(self.distance_limit);
        for distance in [first, recent[1], recent[2], last] {
            if (1..=recent_limit).contains(&distance)
                && consider(&mut best, (at - distance) as u32) == right.len()
            {
                return best;
            }
        }
        for previous in older {
            if previous != NO_POSITION
                && at - previous as usize <= self.distance_limit
                && consider(&mut best, previous) == right.len()
            {
                return best;
            }
        }
        let min_chain_overhead = match_bits + 2;
        let mut min_useful = div_lit_bits(best.saving + min_chain_overhead, literal_bits) + 1;
        if min_useful <= right.len() {
            let mut check_byte = right[min_useful - 1];
            let links_len = self.links.len();
            let links_mask = links_len - 1;
            for _ in 0..self.probes {
                if prior == NO_POSITION {
                    break;
                }
                let p = prior as usize;
                let dist = at - p;
                if dist > self.distance_limit {
                    break;
                }
                if (min_useful <= 4 || input[p + min_useful - 1] == check_byte)
                    && !older.contains(&prior)
                {
                    let old_saving = best.saving;
                    if consider(&mut best, prior) == right.len() || dist >= links_len {
                        break;
                    }
                    if best.saving != old_saving {
                        min_useful =
                            div_lit_bits(best.saving + min_chain_overhead, literal_bits) + 1;
                        if min_useful > right.len() {
                            break;
                        }
                        check_byte = right[min_useful - 1];
                    }
                } else if dist >= links_len {
                    break;
                }
                prior = self.links[p & links_mask];
            }
        }
        best
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn warmup(&mut self, input: &[u8], start: usize, end: usize) {
        let mut pos = start;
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
                    self.index(input, run_start, run_start + 4);
                    self.index(input, pos.saturating_sub(16).max(run_start + 4), pos);
                    continue;
                }
            }
            let next = (pos + 256).min(end);
            self.index(input, pos, next);
            pos = next;
        }
    }

    fn index(&mut self, input: &[u8], start: usize, end: usize) {
        let full_end = end.min(input.len().saturating_sub(PREFIX - 1));
        if start < full_end {
            for (index, bytes) in input[start..full_end + PREFIX - 1]
                .windows(PREFIX)
                .enumerate()
            {
                self.insert_keys(start + index, self.window_keys(bytes));
            }
        }
        for at in start.max(full_end)..end.min(input.len().saturating_sub(3)) {
            self.insert(input, at);
        }
    }

    // Keep the cheapest path at each byte, including its repeat offsets. Try
    // short trims of each match so the path can use a better following match.
    fn parse_shortest_raw(
        &mut self,
        input: &[u8],
        start: usize,
        end: usize,
        recent: &mut [usize; 3],
    ) -> (Vec<u8>, Vec<RawSeq>) {
        #[derive(Clone, Copy)]
        struct Choice {
            cost: u32,
            parent: u32,
            distance: u32,
            run: u32,
            recent: [u32; 3],
        }
        let mut paths = vec![
            Choice {
                cost: u32::MAX,
                parent: 0,
                distance: 0,
                run: 0,
                recent: recent.map(|offset| offset as u32),
            };
            end - start + 1
        ];
        paths[0].cost = 0;
        let literal_price = self.text_literal_bits;
        let match_bits = self.match_bits;
        for at in start..end {
            let index = at - start;
            let state = paths[index];
            let cost = state.cost + literal_price as u32;
            if cost < paths[index + 1].cost {
                paths[index + 1] = Choice {
                    cost,
                    parent: index as u32,
                    distance: 0,
                    run: state.run + 1,
                    recent: state.recent,
                };
            }
            if at + 4 > end {
                continue;
            }
            let candidates = self.insert(input, at);
            let mut next_recent = state.recent.map(|distance| distance as usize);
            let found = self.find(
                input,
                at,
                end,
                candidates,
                state.run != 0,
                &next_recent,
                literal_price,
            );
            if found.length == 0 {
                continue;
            }
            let offset = offset_code(found.distance, state.run != 0, &next_recent);
            let ll_bits = if state.run < 16 {
                0
            } else {
                Code::literal(state.run as usize).bits
            };
            let coding_cost = match_bits + offset.ilog2() as usize + usize::from(ll_bits);
            update_offsets(&mut next_recent, found.distance, offset, state.run != 0);
            let next_recent = next_recent.map(|distance| distance as u32);
            for length in found.length.saturating_sub(3).max(3)..=found.length {
                let ml_bits = if length < 35 {
                    0
                } else {
                    Code::matched(length).bits
                };
                let cost = state.cost + (coding_cost + usize::from(ml_bits)) as u32;
                if cost < paths[index + length].cost {
                    paths[index + length] = Choice {
                        cost,
                        parent: index as u32,
                        distance: found.distance as u32,
                        run: 0,
                        recent: next_recent,
                    };
                }
            }
        }
        self.index(input, start.max(end.saturating_sub(3)), end);

        let mut matches = Vec::new();
        let mut index = end - start;
        while index != 0 {
            let state = paths[index];
            let parent = state.parent as usize;
            if state.distance != 0 {
                matches.push((start + parent, state.distance as usize, index - parent));
            }
            index = parent;
        }
        let mut literals = Vec::new();
        let mut sequences = Vec::with_capacity(matches.len());
        let mut pending = start;
        for (at, distance, length) in matches.into_iter().rev() {
            literals.extend_from_slice(&input[pending..at]);
            let offset = offset_code(distance, at != pending, recent);
            update_offsets(recent, distance, offset, at != pending);
            sequences.push(RawSeq {
                lit_len: (at - pending) as u32,
                distance: distance as u32,
                match_len: length as u32,
            });
            pending = at + length;
        }
        literals.extend_from_slice(&input[pending..end]);
        (literals, sequences)
    }

    // Short copies need to beat the cost of entropy-coded literals.
    // Text can afford to keep more short runs as literals.
    fn parse_raw(
        &mut self,
        input: &[u8],
        start: usize,
        end: usize,
        recent: &mut [usize; 3],
    ) -> (Vec<u8>, Vec<RawSeq>) {
        let sample = input[start..end].iter().step_by(17);
        let sample_count = sample.len();
        let text = sample
            .filter(|&&byte| byte.is_ascii_graphic() || byte.is_ascii_whitespace())
            .count();
        let literal_bits = if text * 10 >= sample_count * 9 {
            self.text_literal_bits
        } else {
            8
        };
        let mut pending = start;
        let mut at = start;
        let mut literals = Vec::new();
        let mut sequences = Vec::new();
        let mut lookahead = None;
        while at + 4 <= end {
            let found = if let Some((found, keys)) = lookahead.take() {
                self.insert_keys(at, keys);
                found
            } else {
                let candidates = self.insert(input, at);
                self.find(
                    input,
                    at,
                    end,
                    candidates,
                    at != pending,
                    recent,
                    literal_bits,
                )
            };
            if (3..self.lazy_limit).contains(&found.length) && at + 5 <= end {
                let keys = self.keys(input, at + 1);
                let next = self.find(
                    input,
                    at + 1,
                    end,
                    self.candidates(keys),
                    true,
                    recent,
                    literal_bits,
                );
                let margin = if PREFIX == 8 {
                    literal_bits
                } else {
                    literal_bits * self.lookahead_margin / 2
                };
                if next.saving > found.saving + margin {
                    lookahead = Some((next, keys));
                    at += 1;
                    continue;
                }
                if LONG_SLOTS > 1 && self.second_lookahead && at + 6 <= end {
                    let later_keys = self.keys(input, at + 2);
                    let later = self.find(
                        input,
                        at + 2,
                        end,
                        self.candidates(later_keys),
                        true,
                        recent,
                        literal_bits,
                    );
                    if later.saving > found.saving + literal_bits * self.lookahead_margin {
                        self.insert_keys(at + 1, keys);
                        lookahead = Some((later, later_keys));
                        at += 2;
                        continue;
                    }
                }
            }
            let Match {
                length, distance, ..
            } = found;
            if length == 0 {
                at += 1;
                continue;
            }
            let mut match_start = at;
            if PREFIX != 8 {
                while match_start > pending
                    && match_start > distance
                    && input[match_start - 1] == input[match_start - distance - 1]
                {
                    match_start -= 1;
                }
            }
            literals.extend_from_slice(&input[pending..match_start]);
            let has_literals = match_start != pending;
            let offset = offset_code(distance, has_literals, recent);
            update_offsets(recent, distance, offset, has_literals);
            sequences.push(RawSeq {
                lit_len: (match_start - pending) as u32,
                distance: distance as u32,
                match_len: (length + at - match_start) as u32,
            });
            if distance == 1 && length > 24 {
                self.index(input, at + 1, at + 5);
                self.index(
                    input,
                    (at + length).saturating_sub(16).max(at + 5),
                    at + length,
                );
            } else {
                self.index(input, at + 1, at + length);
            }
            at += length;
            pending = at;
        }
        self.index(input, at, end);
        literals.extend_from_slice(&input[pending..end]);
        (literals, sequences)
    }
}

#[inline(always)]
fn match_length(left: &[u8], right: &[u8]) -> usize {
    let mut matched = 0;
    for (a, b) in left.chunks_exact(8).zip(right.chunks_exact(8)) {
        let difference =
            u64::from_le_bytes(a.try_into().unwrap()) ^ u64::from_le_bytes(b.try_into().unwrap());
        if difference != 0 {
            return matched + (difference.trailing_zeros() as usize >> 3);
        }
        matched += 8;
    }
    matched
        + left[matched..]
            .iter()
            .zip(&right[matched..])
            .take_while(|(a, b)| a == b)
            .count()
}

fn offset_code(distance: usize, has_literals: bool, recent: &[usize; 3]) -> usize {
    let first = usize::from(!has_literals);
    if let Some(index) = recent[first..].iter().position(|&past| past == distance) {
        index + 1
    } else if !has_literals && recent[0] == distance + 1 {
        3
    } else {
        distance + 3
    }
}

fn update_offsets(recent: &mut [usize; 3], distance: usize, code: usize, has_literals: bool) {
    if code <= 3 && (has_literals || code <= 2) {
        let index = code - usize::from(has_literals);
        recent[..=index].rotate_right(1);
    } else {
        recent.rotate_right(1);
        recent[0] = distance;
    }
}

const LITERAL_WIDTHS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];
const MATCH_WIDTHS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const LITERAL_BASES: [usize; 36] = bases(0, LITERAL_WIDTHS);
const MATCH_BASES: [usize; 53] = bases(3, MATCH_WIDTHS);

const fn bases<const N: usize>(first: usize, widths: [u8; N]) -> [usize; N] {
    let mut values = [first; N];
    let mut i = 1;
    while i < N {
        values[i] = values[i - 1] + (1 << widths[i - 1]);
        i += 1;
    }
    values
}

const LL_SYMBOL: [u8; 64] = {
    let mut lut = [0u8; 64];
    let mut v = 0usize;
    while v < 64 {
        let mut s = 0usize;
        while s + 1 < LITERAL_BASES.len() && LITERAL_BASES[s + 1] <= v {
            s += 1;
        }
        lut[v] = s as u8;
        v += 1;
    }
    lut
};

const ML_SYMBOL: [u8; 128] = {
    let mut lut = [0u8; 128];
    let mut v = 0usize;
    while v < 128 {
        let target = v + 3;
        let mut s = 0usize;
        while s + 1 < MATCH_BASES.len() && MATCH_BASES[s + 1] <= target {
            s += 1;
        }
        lut[v] = s as u8;
        v += 1;
    }
    lut
};

#[derive(Clone, Copy)]
struct Code {
    symbol: u8,
    bits: u8,
    extra: u32,
}

impl Code {
    #[inline(always)]
    fn literal(value: usize) -> Self {
        let symbol = if value < 64 {
            usize::from(LL_SYMBOL[value])
        } else {
            (19 + value.ilog2() as usize).min(35)
        };
        Self {
            symbol: symbol as u8,
            bits: LITERAL_WIDTHS[symbol],
            extra: (value - LITERAL_BASES[symbol]) as u32,
        }
    }

    #[inline(always)]
    fn matched(value: usize) -> Self {
        let v = value - 3;
        let symbol = if v < 128 {
            usize::from(ML_SYMBOL[v])
        } else {
            (36 + v.ilog2() as usize).min(52)
        };
        Self {
            symbol: symbol as u8,
            bits: MATCH_WIDTHS[symbol],
            extra: (value - MATCH_BASES[symbol]) as u32,
        }
    }
}

struct Sequence([Code; 3]);

impl Sequence {
    #[inline(always)]
    fn new(literals: usize, offset: usize, length: usize) -> Self {
        let offset_bits = offset.ilog2() as u8;
        Self([
            Code::literal(literals),
            Code {
                symbol: offset_bits,
                bits: offset_bits,
                extra: (offset - (1 << offset_bits)) as u32,
            },
            Code::matched(length),
        ])
    }
}

#[derive(Default)]
struct Bits {
    output: Vec<u8>,
    pending: u64,
    bits: u8,
}

impl Bits {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            output: Vec::with_capacity(capacity),
            pending: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn put(&mut self, value: u32, bits: u8) {
        debug_assert!(bits <= 32 && (bits == 32 || value < (1u32 << bits)));
        self.pending |= u64::from(value) << self.bits;
        self.bits += bits;
        if self.bits >= 32 {
            self.output
                .extend_from_slice(&(self.pending as u32).to_le_bytes());
            self.pending >>= 32;
            self.bits -= 32;
        }
    }

    fn finish(mut self, reverse: bool) -> Vec<u8> {
        if reverse {
            self.put(1, 1);
        }
        while self.bits >= 8 {
            self.output.push(self.pending as u8);
            self.pending >>= 8;
            self.bits -= 8;
        }
        if self.bits != 0 {
            self.output.push(self.pending as u8);
        }
        self.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use zstd::zstd_safe::CParameter;

    #[test]
    fn text_search_preserves_frame_content_and_header() {
        let mut text = String::new();
        let mut state = 1u32;
        for row in 0..8_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let event = match state % 3 {
                0 => "retrieved cached record",
                1 => "reloaded settings after a change",
                _ => "started local job with fresh options",
            };
            writeln!(&mut text, "job {row} {event} account={}", state % 1777).unwrap();
        }

        for size in [MAX_BLOCK + 3, 2 * MAX_BLOCK + 3] {
            let input = &text.as_bytes()[..size];
            assert!(is_text_frame(input));
            assert!(!has_short_period(input));
            let mut compressor = zstd::bulk::Compressor::new(-15).unwrap();
            compressor
                .set_parameter(CParameter::ChecksumFlag(true))
                .unwrap();
            compressor
                .set_parameter(CParameter::ContentSizeFlag(size <= 2 * MAX_BLOCK))
                .unwrap();
            let source = compressor.compress(input).unwrap();
            let header = FrameHeader::read(&source).unwrap();
            for effort in [Effort::Fast, Effort::Archive] {
                let encoded = encode(&source, header, input, effort).unwrap();
                let result = FrameHeader::read(&encoded).unwrap();
                assert!(encoded.len() < source.len());
                assert_eq!(result.size, header.size);
                assert_eq!(result.window, header.window);
                assert!(result.checksum);
                assert_eq!(&encoded[encoded.len() - 4..], &source[source.len() - 4..]);
                assert_eq!(zstd::stream::decode_all(&encoded[..]).unwrap(), input);
            }
        }
    }

    #[test]
    fn length_luts_and_fast_div_match_reference() {
        for v in 0..=131_071usize {
            let sym = LITERAL_BASES.partition_point(|&b| b <= v) - 1;
            let c = Code::literal(v);
            assert_eq!(usize::from(c.symbol), sym, "literal symbol for {v}");
            assert_eq!(c.bits, LITERAL_WIDTHS[sym], "literal bits for {v}");
            assert_eq!(c.extra, (v - LITERAL_BASES[sym]) as u32, "literal extra for {v}");
        }
        for v in 3..=131_074usize {
            let sym = MATCH_BASES.partition_point(|&b| b <= v) - 1;
            let c = Code::matched(v);
            assert_eq!(usize::from(c.symbol), sym, "match symbol for {v}");
            assert_eq!(c.bits, MATCH_WIDTHS[sym], "match bits for {v}");
            assert_eq!(c.extra, (v - MATCH_BASES[sym]) as u32, "match extra for {v}");
        }
        for d in [5usize, 6, 7, 8] {
            for x in 0..=200_000usize {
                assert_eq!(div_lit_bits(x, d), x / d, "div_lit_bits({x}, {d})");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn reuses_a_tree_for_the_next_block_without_changing_literals() {
    let payload = b"aaabbbccde".repeat(80);
    let (mut first, tree) = literals::encode(&payload);
    let mut second = tree.unwrap().reuse(&payload, first.len()).unwrap();
    assert_eq!(first[0] & 3, 2);
    assert_eq!(second[0] & 3, 3);
    assert!(second.len() < first.len());
    first.push(0);
    second.push(0);
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0x28];
    block_header(&mut frame, first.len(), 2, false);
    frame.extend(first);
    block_header(&mut frame, second.len(), 2, true);
    frame.extend(second);
    assert_eq!(
        zstd::stream::decode_all(&frame[..]).unwrap(),
        payload.repeat(2)
    );
}
