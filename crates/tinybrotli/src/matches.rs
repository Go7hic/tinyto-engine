//! Bounded history search for Brotli's insert-and-copy commands.

use super::format;

const MISSING: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct Command {
    pub(super) start: usize,
    pub(super) insert: usize,
    pub(super) length: usize,
    #[allow(dead_code)]
    pub(super) out_len: usize,
    pub(super) distance: usize,
    pub(super) short: Option<usize>,
}

#[derive(Default)]
struct Match {
    distance: usize,
    length: usize,
    saving: usize,
    is_dict: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Search {
    pub(super) literal_bits: usize,
    pub(super) short_matches: bool,
    pub(super) use_dict: bool,
}

#[derive(Clone, Copy)]
struct Keys {
    tag: u32,
    short: usize,
    long: Option<usize>,
    far: Option<usize>,
    farthest: Option<usize>,
}

#[inline(always)]
fn div_lit_bits(x: usize, literal_bits: usize) -> usize {
    match literal_bits {
        4 => x >> 2,
        8 => x >> 3,
        5 => ((x as u64 * 0xCCCC_CCCD) >> 34) as usize,
        6 => ((x as u64 * 0xAAAA_AAAB) >> 34) as usize,
        _ => x / literal_bits,
    }
}

pub(super) struct Finder {
    limit: usize,
    depth: usize,
    lazy: bool,
    shift: u32,
    long_shift: u32,
    far_shift: u32,
    farthest_shift: u32,
    search: Search,
    heads: Vec<u32>,
    long: Vec<[u32; 4]>,
    farther: Vec<[u32; 2]>,
    farthest: Vec<u32>,
    links: Vec<u32>,
}

impl Finder {
    pub(super) fn new(limit: usize, depth: usize, lazy: bool, search: Search) -> Self {
        let max_buckets = if depth >= 32 { 1 << 19 } else { 1 << 18 };
        let buckets = limit.next_power_of_two().clamp(1 << 10, max_buckets);
        let far_buckets = buckets.min(1 << 18);
        let farthest_buckets = buckets.min(1 << 18);
        let max_links = if depth >= 32 { 1 << 22 } else { 1 << 21 };
        let links_len = limit.next_power_of_two().clamp(1 << 10, max_links);
        Self {
            limit,
            depth,
            lazy,
            shift: 64 - buckets.ilog2(),
            long_shift: 64 - buckets.ilog2(),
            far_shift: 64 - far_buckets.ilog2(),
            farthest_shift: 64 - farthest_buckets.ilog2(),
            search,
            heads: vec![MISSING; buckets],
            long: vec![[MISSING; 4]; buckets],
            farther: vec![[MISSING; 2]; far_buckets],
            farthest: vec![MISSING; farthest_buckets],
            links: vec![MISSING; links_len],
        }
    }

    #[inline(always)]
    fn hash_with(word: u64, shift: u32) -> usize {
        (word.wrapping_mul(0x9e37_79b1_85eb_ca87) >> shift) as usize
    }

    #[inline(always)]
    fn keys(&self, data: &[u8], at: usize) -> Option<Keys> {
        let bytes = &data[at..];
        let tag = u32::from_le_bytes(*bytes.first_chunk::<4>()?);
        let short = Self::hash_with(
            u64::from(if self.search.short_matches {
                tag & 0x00ff_ffff
            } else {
                tag
            }),
            self.shift,
        );
        let mut keys = Keys {
            tag,
            short,
            long: None,
            far: None,
            farthest: None,
        };
        if let Some(prefix) = bytes.first_chunk::<12>() {
            let head = u64::from_le_bytes(prefix[..8].try_into().unwrap());
            let tail = u32::from_le_bytes(prefix[8..].try_into().unwrap());
            keys.long = Some(Self::hash_with(
                head ^ u64::from(tail).rotate_left(23),
                self.long_shift,
            ));
            if let Some(prefix) = bytes.first_chunk::<32>() {
                let first_middle = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
                let second_middle = u64::from_le_bytes(prefix[24..32].try_into().unwrap());
                keys.far = Some(Self::hash_with(
                    head ^ first_middle.rotate_left(13) ^ second_middle.rotate_left(31),
                    self.far_shift,
                ));
                if let Some(prefix) = bytes.first_chunk::<64>() {
                    let tail = u64::from_le_bytes(prefix[56..64].try_into().unwrap());
                    keys.farthest = Some(Self::hash_with(
                        head ^ second_middle.rotate_left(13) ^ tail.rotate_left(31),
                        self.farthest_shift,
                    ));
                }
            }
        }
        Some(keys)
    }

    #[inline(always)]
    fn index(&mut self, keys: Keys, at: usize) {
        let previous = std::mem::replace(&mut self.heads[keys.short], at as u32);
        let link = at & (self.links.len() - 1);
        self.links[link] = previous;
        if let Some(far) = keys.farthest {
            self.farthest[far] = at as u32;
        }
        if let Some(far) = keys.far {
            let slots = &mut self.farther[far];
            *slots = [at as u32, slots[0]];
        }
        if let Some(long) = keys.long {
            let slots = &mut self.long[long];
            *slots = [at as u32, slots[0], slots[1], slots[2]];
        }
    }

    pub(super) fn warmup(&mut self, data: &[u8], start: usize, end: usize) {
        let mut pos = start;
        while pos < end {
            // Skip dense interior indexing of long uniform runs during warmup too.
            if pos + 32 <= end {
                let b = data[pos];
                let w = u64::from_ne_bytes([b; 8]);
                if u64::from_ne_bytes(data[pos..pos + 8].try_into().unwrap()) == w
                    && u64::from_ne_bytes(data[pos + 8..pos + 16].try_into().unwrap()) == w
                {
                    let run_start = pos;
                    pos += 16;
                    while pos + 8 <= end
                        && u64::from_ne_bytes(data[pos..pos + 8].try_into().unwrap()) == w
                    {
                        pos += 8;
                    }
                    while pos < end && data[pos] == b {
                        pos += 1;
                    }
                    self.index_range(data, run_start..pos, 1);
                    continue;
                }
            }
            let Some(keys) = self.keys(data, pos) else {
                break;
            };
            self.index(keys, pos);
            pos += 1;
        }
    }

    fn index_range(&mut self, data: &[u8], positions: std::ops::Range<usize>, distance: usize) {
        let len = positions.len();
        if len == 0 {
            return;
        }
        let is_uniform = (distance == 1 && len > 16)
            || (distance <= 4
                && len > 64
                && data[positions.start..positions.start + 4]
                    == data[positions.start + 4..positions.start + 8]);
        if is_uniform {
            let head_end = positions.start + 4;
            let tail_start = positions.end.saturating_sub(16).max(head_end);
            for position in positions.start..head_end {
                let Some(keys) = self.keys(data, position) else {
                    return;
                };
                self.index(keys, position);
            }
            for position in tail_start..positions.end {
                let Some(keys) = self.keys(data, position) else {
                    return;
                };
                self.index(keys, position);
            }
            return;
        }
        if len > 512 {
            let head_end = positions.start + 32;
            let tail_start = positions.end - 32;
            let step = (len >> 6).max(2);
            for position in positions.start..head_end {
                let Some(keys) = self.keys(data, position) else {
                    return;
                };
                self.index(keys, position);
            }
            let mut position = head_end;
            while position < tail_start {
                let Some(keys) = self.keys(data, position) else {
                    return;
                };
                self.index(keys, position);
                position += step;
            }
            for position in tail_start..positions.end {
                let Some(keys) = self.keys(data, position) else {
                    return;
                };
                self.index(keys, position);
            }
            return;
        }
        for position in positions {
            let Some(keys) = self.keys(data, position) else {
                break;
            };
            self.index(keys, position);
        }
    }

    fn find(&self, data: &[u8], at: usize, end: usize, recent: &[usize; 4], keys: Keys) -> Match {
        let mut best = Match::default();
        let right = &data[at..end];
        let first = keys.tag;
        let limit = at.min(self.limit);
        let lit_bits = self.search.literal_bits;
        let short_matches = self.search.short_matches;
        let consider = |best: &mut Match, distance: usize, cheap: bool| {
            if distance == 0 || distance > limit {
                return false;
            }
            let left = &data[at - distance..];
            let diff = u32::from_le_bytes(left[..4].try_into().unwrap()) ^ first;
            if short_matches {
                if diff & 0x00ff_ffff != 0 {
                    return false;
                }
            } else if diff != 0 {
                return false;
            }
            let overhead = if distance == recent[0] {
                4
            } else if cheap {
                8
            } else if short_matches
                && (distance.abs_diff(recent[0]) <= 3 || distance.abs_diff(recent[1]) <= 3)
            {
                9
            } else {
                12 + distance.ilog2() as usize
            };
            let needed = div_lit_bits(best.saving + overhead, lit_bits) + 1;
            if needed > right.len() || (needed > 4 && left[needed - 1] != right[needed - 1]) {
                return false;
            }
            let length = if diff == 0 {
                4 + common_prefix(&left[4..], &right[4..])
            } else {
                3
            };
            let saving = (length * lit_bits).saturating_sub(overhead);
            if saving > best.saving {
                *best = Match {
                    distance,
                    length,
                    saving,
                    is_dict: false,
                };
            }
            length == right.len()
        };
        for &distance in recent {
            if consider(&mut best, distance, true) {
                return best;
            }
        }
        if let Some(key) = keys.long {
            for &found in &self.long[key] {
                if found != MISSING && consider(&mut best, at - found as usize, false) {
                    return best;
                }
            }
        }
        if let Some(key) = keys.farthest {
            let found = self.farthest[key];
            if found != MISSING && consider(&mut best, at - found as usize, false) {
                return best;
            }
        }
        if let Some(key) = keys.far {
            for &found in &self.farther[key] {
                if found != MISSING && consider(&mut best, at - found as usize, false) {
                    return best;
                }
            }
        }

        let min_chain_overhead = if short_matches { 9 } else { 12 };
        let mut chain_needed = div_lit_bits(best.saving + min_chain_overhead, lit_bits) + 1;
        if chain_needed <= right.len() {
            let mut check_byte = right[chain_needed - 1];
            let mut previous = self.heads[keys.short];
            let links_len = self.links.len();
            let links_mask = links_len - 1;
            for _ in 0..self.depth {
                if previous == MISSING {
                    break;
                }
                let prev = previous as usize;
                let dist = at - prev;
                if dist > limit {
                    break;
                }
                if chain_needed <= 4 || data[prev + chain_needed - 1] == check_byte {
                    let old_saving = best.saving;
                    if consider(&mut best, dist, false) || dist >= links_len {
                        break;
                    }
                    if best.saving != old_saving {
                        chain_needed = div_lit_bits(best.saving + min_chain_overhead, lit_bits) + 1;
                        if chain_needed > right.len() {
                            break;
                        }
                        check_byte = right[chain_needed - 1];
                    }
                } else if dist >= links_len {
                    break;
                }
                previous = self.links[prev & links_mask];
            }
        }

        if short_matches
            && best.length > 0
            && best.length < 32
            && best.distance.abs_diff(recent[0]) > 3
            && best.distance.abs_diff(recent[1]) > 3
        {
            for code in 4..16 {
                if let Some(distance) = format::short_distance(recent, code) {
                    if consider(&mut best, distance, true) {
                        break;
                    }
                }
            }
        }
        if self.search.use_dict && best.saving < 16 && right.len() >= 5 {
            let min_overhead = 14 + (limit + 1).ilog2() as usize;
            let min_dict_len = div_lit_bits(best.saving + min_overhead, lit_bits) + 1;
            if let Some((dict_len, word_id)) = super::dictionary::lookup(right, min_dict_len) {
                let dict_distance = limit + 1 + word_id;
                let overhead = 14 + dict_distance.ilog2() as usize;
                let saving = (dict_len * lit_bits).saturating_sub(overhead);
                if saving > best.saving {
                    best = Match {
                        distance: dict_distance,
                        length: dict_len,
                        saving,
                        is_dict: true,
                    };
                }
            }
        }
        best
    }

    pub(super) fn parse(
        &mut self,
        data: &[u8],
        start: usize,
        end: usize,
        recent: &mut [usize; 4],
    ) -> Vec<Command> {
        let mut pending = start;
        let mut at = start;
        let mut commands = Vec::new();
        let mut lookahead = None;
        let lazy_limit = if self.depth >= 32 { 64 } else { 32 };
        while at + 4 <= end {
            let (keys, found) = lookahead.take().unwrap_or_else(|| {
                let keys = self.keys(data, at).unwrap();
                (keys, self.find(data, at, end, recent, keys))
            });
            self.index(keys, at);
            if found.saving == 0 {
                at += 1;
                continue;
            }
            if self.lazy && found.length < lazy_limit && at + 5 <= end {
                let next_keys = self.keys(data, at + 1).unwrap();
                let next = self.find(data, at + 1, end, recent, next_keys);
                if next.saving > found.saving + self.search.literal_bits + 2 {
                    lookahead = Some((next_keys, next));
                    at += 1;
                    continue;
                }
                if self.depth >= 32 && found.length < 12 && at + 6 <= end {
                    let next2_keys = self.keys(data, at + 2).unwrap();
                    let next2 = self.find(data, at + 2, end, recent, next2_keys);
                    if next2.saving > found.saving + 2 * self.search.literal_bits + 4 {
                        self.index(next_keys, at + 1);
                        lookahead = Some((next2_keys, next2));
                        at += 2;
                        continue;
                    }
                }
            }
            let (short, match_start) = if found.is_dict {
                (None, at)
            } else {
                let short = (0..16)
                    .find(|&code| format::short_distance(recent, code) == Some(found.distance));
                if short != Some(0) {
                    format::push_distance(recent, found.distance);
                }
                let mut match_start = at;
                while match_start > pending
                    && match_start > found.distance
                    && data[match_start - 1] == data[match_start - 1 - found.distance]
                {
                    match_start -= 1;
                }
                (short, match_start)
            };
            let stop = at + found.length;
            commands.push(Command {
                start: pending,
                insert: match_start - pending,
                length: stop - match_start,
                out_len: stop - match_start,
                distance: found.distance,
                short,
            });
            self.index_range(data, at + 1..stop, found.distance);
            at = stop;
            pending = at;
        }
        self.index_range(data, at..end, 0);
        if pending != end {
            commands.push(Command {
                start: pending,
                insert: end - pending,
                length: 2,
                out_len: 0,
                distance: 0,
                short: None,
            });
        }
        commands
    }
}

/// Recomputes `Command::short` codes across a block's commands using the exact incoming
/// `recent` distance ring buffer, preserving dictionary commands (`distance > window_limit.min(pos)`).
pub(super) fn fixup_recent(commands: &mut [Command], window_limit: usize, recent: &mut [usize; 4]) {
    for cmd in commands {
        if cmd.distance == 0 {
            cmd.short = None;
            continue;
        }
        let max_hist = window_limit.min(cmd.start + cmd.insert);
        if cmd.distance > max_hist {
            cmd.short = None;
        } else {
            let short = (0..16)
                .find(|&code| format::short_distance(recent, code) == Some(cmd.distance));
            if short != Some(0) {
                format::push_distance(recent, cmd.distance);
            }
            cmd.short = short;
        }
    }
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
