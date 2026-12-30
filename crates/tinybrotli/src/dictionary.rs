//! Runtime interpretation and full 121-transform lookup of the RFC 7932 static dictionary.

use super::invalid;
use std::{io, sync::OnceLock};

const WORDS: &[u8; 122_784] = include_bytes!("dictionary.bin");
const TRANSFORMS: &[u8; 648] = include_bytes!("transforms.bin");

const WORD_BITS: [u8; 25] = [
    0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
];
const WORD_OFFSETS: [usize; 25] = {
    let mut offsets = [0; 25];
    let mut i = 4;
    while i < 24 {
        offsets[i + 1] = offsets[i] + i * (1 << WORD_BITS[i]);
        i += 1;
    }
    offsets
};

const TRANSFORM_OFFSETS: [usize; 121] = {
    let mut offsets = [0; 121];
    let mut at = 0;
    let mut id = 0;
    while id < offsets.len() {
        offsets[id] = at;
        while TRANSFORMS[at] != 0 {
            at += 1;
        }
        at += 2;
        while TRANSFORMS[at] != 0 {
            at += 1;
        }
        at += 1;
        id += 1;
    }
    offsets
};

pub(super) fn word(length: usize, id: usize, out: &mut [u8; 37]) -> io::Result<usize> {
    if !(4..=24).contains(&length) {
        return Err(invalid("Brotli dictionary word length is invalid"));
    }
    let width = WORD_BITS[length];
    let transform = id >> width;
    let index = id & ((1 << width) - 1);
    let offset = WORD_OFFSETS[length] + index * length;
    let base = &WORDS[offset..offset + length];
    let at = *TRANSFORM_OFFSETS
        .get(transform)
        .ok_or_else(|| invalid("Brotli dictionary transformation is out of range"))?;
    let mut strings = TRANSFORMS[at..].split(|&byte| byte == 0);
    let prefix = strings.next().unwrap();
    // The opcode may itself be zero, so start the suffix after its fixed field.
    let opcode = TRANSFORMS[at + prefix.len() + 1];
    let suffix_at = at + prefix.len() + 2;
    let suffix = TRANSFORMS[suffix_at..].split(|&b| b == 0).next().unwrap();
    let base = match opcode {
        3..=11 => &base[usize::from(opcode - 2).min(length)..],
        12..=20 => &base[..length.saturating_sub(usize::from(opcode - 11))],
        _ => base,
    };
    let start = prefix.len();
    let end = start + base.len();
    let size = end + suffix.len();
    out[..start].copy_from_slice(prefix);
    out[start..end].copy_from_slice(base);
    out[end..size].copy_from_slice(suffix);
    if matches!(opcode, 1 | 2) {
        let mut span = &mut out[start..end];
        while let Some((&initial, _)) = span.split_first() {
            let period = match initial {
                b'a'..=b'z' => {
                    span[0] ^= 32;
                    1
                }
                0..=191 => 1,
                192..=223 => {
                    if let Some(second) = span.get_mut(1) {
                        *second ^= 32;
                    }
                    2
                }
                _ => {
                    if let Some(third) = span.get_mut(2) {
                        *third ^= 5;
                    }
                    3
                }
            };
            if opcode == 1 {
                break;
            }
            let consumed = period.min(span.len());
            span = &mut span[consumed..];
        }
    }
    Ok(size)
}

const DICT_BUCKETS: usize = 1 << 15;
const DICT_MASK: usize = DICT_BUCKETS - 1;

// Unique prefixes across all 121 RFC 7932 transforms:
// 0: ""
// 1: " "
// 2: " the "
// 3: ", "
// 4: "."
// 5: ".com/"
// 6: "e "
// 7: "s "
// 8: "\xc2\xa0"
const PREFIXES: [&[u8]; 9] = [
    b"",
    b" ",
    b" the ",
    b", ",
    b".",
    b".com/",
    b"e ",
    b"s ",
    b"\xc2\xa0",
];

#[derive(Clone, Copy)]
struct SuffixRule {
    transform_id: u8,
    suffix: &'static [u8],
}

struct FullDictIndex {
    // Exact 4-byte prefix index (lengths 5..=24, longest first) for fast verbatim `lookup()`.
    verbatim_offsets: Vec<u32>,
    verbatim_entries: Vec<(u8, u16)>,

    // Lowercase 4-byte prefix index (lengths 4..=24, all 13,440 words).
    lc_offsets: Vec<u32>,
    lc_entries: Vec<(u8, u16)>,

    // Omit-first exact 4-byte prefix index: `(base_len, word_idx, omit_k, transform_id)`.
    omit_first_offsets: Vec<u32>,
    omit_first_entries: Vec<(u8, u16, u8, u8)>,

    // Grouped by [prefix_id][opcode in 0..=2]: list of (transform_id, suffix) sorted by suffix.len() desc.
    rules: [[Vec<SuffixRule>; 3]; 9],

    // Omit-last transform ID for k = 1..=9 (with empty prefix & suffix), plus transform 49 (omit_last 1 + "ing ").
    omit_last_plain: [Option<u8>; 10],
    omit_last_1_ing: Option<u8>,
}

#[inline(always)]
fn dict_hash(prefix: u32) -> usize {
    (prefix.wrapping_mul(0x9e37_79b1) >> 17) as usize & DICT_MASK
}

#[inline(always)]
fn lowercase_word4(b: &[u8]) -> u32 {
    let b0 = b[0].to_ascii_lowercase();
    let b1 = b[1].to_ascii_lowercase();
    let b2 = b[2].to_ascii_lowercase();
    let b3 = b[3].to_ascii_lowercase();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn full_dict_index() -> &'static FullDictIndex {
    static INDEX: OnceLock<FullDictIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        // 1. Parse all 121 transforms from TRANSFORMS.
        let mut rules: [[Vec<SuffixRule>; 3]; 9] =
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        let mut omit_first_tid = [None::<u8>; 10];
        let mut omit_last_plain = [None::<u8>; 10];
        let mut omit_last_1_ing = None;

        for tid in 0..121usize {
            let at = TRANSFORM_OFFSETS[tid];
            let p_end = at + TRANSFORMS[at..].iter().position(|&b| b == 0).unwrap();
            let prefix = &TRANSFORMS[at..p_end];
            let opcode = TRANSFORMS[p_end + 1];
            let s_start = p_end + 2;
            let s_end = s_start + TRANSFORMS[s_start..].iter().position(|&b| b == 0).unwrap();
            let suffix = &TRANSFORMS[s_start..s_end];

            match opcode {
                0..=2 => {
                    if let Some(pid) = PREFIXES.iter().position(|&p| p == prefix) {
                        rules[pid][usize::from(opcode)].push(SuffixRule {
                            transform_id: tid as u8,
                            suffix,
                        });
                    }
                }
                3..=11 => {
                    let k = usize::from(opcode - 2);
                    if prefix.is_empty() && suffix.is_empty() && k < 10 {
                        omit_first_tid[k] = Some(tid as u8);
                    }
                }
                12..=20 => {
                    let k = usize::from(opcode - 11);
                    if prefix.is_empty() && suffix.is_empty() && k < 10 {
                        omit_last_plain[k] = Some(tid as u8);
                    } else if k == 1 && prefix.is_empty() && suffix == b"ing " {
                        omit_last_1_ing = Some(tid as u8);
                    }
                }
                _ => {}
            }
        }
        // Sort rules by suffix length descending (and transform_id ascending for tie-break).
        for p in &mut rules {
            for op_list in p {
                op_list.sort_by(|a, b| {
                    b.suffix
                        .len()
                        .cmp(&a.suffix.len())
                        .then_with(|| a.transform_id.cmp(&b.transform_id))
                });
            }
        }

        // 2. Build verbatim index (lengths 5..=24, longest first).
        let mut v_counts = vec![0u32; DICT_BUCKETS];
        for length in 5..=24usize {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                v_counts[dict_hash(prefix)] += 1;
            }
        }
        let mut verbatim_offsets = Vec::with_capacity(DICT_BUCKETS + 1);
        let mut v_total = 0u32;
        for &c in &v_counts {
            verbatim_offsets.push(v_total);
            v_total += c;
        }
        verbatim_offsets.push(v_total);
        let mut v_write = verbatim_offsets[..DICT_BUCKETS].to_vec();
        let mut verbatim_entries = vec![(0u8, 0u16); v_total as usize];
        for length in (5..=24usize).rev() {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                let b = dict_hash(prefix);
                let pos = v_write[b] as usize;
                v_write[b] += 1;
                verbatim_entries[pos] = (length as u8, idx as u16);
            }
        }

        // 3. Build lowercase 4-byte index for all lengths 4..=24.
        let mut lc_counts = vec![0u32; DICT_BUCKETS];
        for length in 4..=24usize {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let key = lowercase_word4(&WORDS[start..start + 4]);
                lc_counts[dict_hash(key)] += 1;
            }
        }
        let mut lc_offsets = Vec::with_capacity(DICT_BUCKETS + 1);
        let mut lc_total = 0u32;
        for &c in &lc_counts {
            lc_offsets.push(lc_total);
            lc_total += c;
        }
        lc_offsets.push(lc_total);
        let mut lc_write = lc_offsets[..DICT_BUCKETS].to_vec();
        let mut lc_entries = vec![(0u8, 0u16); lc_total as usize];
        for length in (4..=24usize).rev() {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let key = lowercase_word4(&WORDS[start..start + 4]);
                let b = dict_hash(key);
                let pos = lc_write[b] as usize;
                lc_write[b] += 1;
                lc_entries[pos] = (length as u8, idx as u16);
            }
        }

        // 4. Build omit-first index for all valid (length, k) where length - k >= 4.
        let mut of_counts = vec![0u32; DICT_BUCKETS];
        for length in 5..=24usize {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            let max_k = (length - 4).min(9);
            for k in 1..=max_k {
                if omit_first_tid[k].is_none() {
                    continue;
                }
                for idx in 0..count {
                    let start = base + idx * length + k;
                    let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                    of_counts[dict_hash(prefix)] += 1;
                }
            }
        }
        let mut omit_first_offsets = Vec::with_capacity(DICT_BUCKETS + 1);
        let mut of_total = 0u32;
        for &c in &of_counts {
            omit_first_offsets.push(of_total);
            of_total += c;
        }
        omit_first_offsets.push(of_total);
        let mut of_write = omit_first_offsets[..DICT_BUCKETS].to_vec();
        let mut omit_first_entries = vec![(0u8, 0u16, 0u8, 0u8); of_total as usize];
        for length in (5..=24usize).rev() {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            let max_k = (length - 4).min(9);
            for k in 1..=max_k {
                let Some(tid) = omit_first_tid[k] else {
                    continue;
                };
                for idx in 0..count {
                    let start = base + idx * length + k;
                    let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                    let b = dict_hash(prefix);
                    let pos = of_write[b] as usize;
                    of_write[b] += 1;
                    omit_first_entries[pos] = (length as u8, idx as u16, k as u8, tid);
                }
            }
        }

        FullDictIndex {
            verbatim_offsets,
            verbatim_entries,
            lc_offsets,
            lc_entries,
            omit_first_offsets,
            omit_first_entries,
            rules,
            omit_last_plain,
            omit_last_1_ing,
        }
    })
}

/// Find the longest verbatim (transform 0) static Brotli dictionary word (length `min_len..=24`)
/// matching the start of `bytes`. Returns `(length, word_id)`.
pub(super) fn lookup(bytes: &[u8], min_len: usize) -> Option<(usize, usize)> {
    let min_len = min_len.max(5);
    if min_len > 24 || bytes.len() < min_len {
        return None;
    }
    let prefix = u32::from_le_bytes(bytes[..4].try_into().ok()?);
    let table = full_dict_index();
    let bucket = dict_hash(prefix);
    let slice = &table.verbatim_entries
        [table.verbatim_offsets[bucket] as usize..table.verbatim_offsets[bucket + 1] as usize];
    for &(len_u8, idx_u16) in slice {
        let length = usize::from(len_u8);
        if length < min_len {
            break;
        }
        if length > bytes.len() {
            continue;
        }
        let idx = usize::from(idx_u16);
        let start = WORD_OFFSETS[length] + idx * length;
        if &WORDS[start..start + length] == &bytes[..length] {
            return Some((length, idx));
        }
    }
    None
}

/// Check how `word_bytes` (all ASCII) matches `target`:
/// returns `Some(opcode)` where `0 = exact`, `1 = UppercaseFirst`, `2 = UppercaseAll`,
/// or `None` if not a full match.
#[inline(always)]
fn match_case_opcode(word_bytes: &[u8], target: &[u8]) -> Option<usize> {
    if word_bytes == target {
        return Some(0);
    }
    // Check UppercaseFirst (opcode 1) and UppercaseAll (opcode 2) for ASCII words.
    let w0 = word_bytes[0];
    let t0 = target[0];
    let first_up = if w0.is_ascii_lowercase() { w0 ^ 32 } else { w0 };
    if t0 != first_up {
        return None;
    }
    if !word_bytes.is_ascii() {
        return None;
    }
    if &word_bytes[1..] == &target[1..] {
        return Some(1);
    }
    // Check UppercaseAll.
    for (&w, &t) in word_bytes[1..].iter().zip(&target[1..]) {
        let wu = if w.is_ascii_lowercase() { w ^ 32 } else { w };
        if t != wu {
            return None;
        }
    }
    Some(2)
}

#[inline(always)]
fn record_best(best: &mut [(usize, usize); 38], out_len: usize, base_len: usize, word_id: usize) {
    if out_len < best.len() && word_id < best[out_len].1 {
        best[out_len] = (base_len, word_id);
    }
}

fn search_with_prefix(
    table: &FullDictIndex,
    bytes: &[u8],
    pid: usize,
    best: &mut [(usize, usize); 38],
) {
    let prefix = PREFIXES[pid];
    let plen = prefix.len();
    if bytes.len() < plen + 4 {
        return;
    }
    let rest = &bytes[plen..];
    let key = lowercase_word4(&rest[..4]);
    let bucket = dict_hash(key);
    let slice = &table.lc_entries
        [table.lc_offsets[bucket] as usize..table.lc_offsets[bucket + 1] as usize];
    let allow_omit_last = pid == 0;

    for &(len_u8, idx_u16) in slice {
        let base_len = usize::from(len_u8);
        let idx = usize::from(idx_u16);
        let w_start = WORD_OFFSETS[base_len] + idx * base_len;
        let w = &WORDS[w_start..w_start + base_len];

        if rest.len() >= base_len {
            if let Some(op) = match_case_opcode(w, &rest[..base_len]) {
                let after = &rest[base_len..];
                let width = WORD_BITS[base_len];
                for rule in &table.rules[pid][op] {
                    if rule.suffix.is_empty() || after.starts_with(rule.suffix) {
                        let out_len = plen + base_len + rule.suffix.len();
                        let word_id = (usize::from(rule.transform_id) << width) | idx;
                        record_best(best, out_len, base_len, word_id);
                    }
                }
                continue;
            }
        }

        // Check omit_last (k = 1..=9) when prefix is empty and at least 4 verbatim bytes match.
        if allow_omit_last && base_len >= 5 && &w[..4] == &rest[..4] {
            let max_m = base_len.min(rest.len());
            let mut m = 4;
            while m < max_m && w[m] == rest[m] {
                m += 1;
            }
            if m < base_len {
                let k = base_len - m;
                if k <= 9 {
                    let width = WORD_BITS[base_len];
                    if let Some(tid) = table.omit_last_plain[k] {
                        let word_id = (usize::from(tid) << width) | idx;
                        record_best(best, m, base_len, word_id);
                    }
                    if k == 1 {
                        if let Some(tid) = table.omit_last_1_ing {
                            if rest[m..].starts_with(b"ing ") {
                                let word_id = (usize::from(tid) << width) | idx;
                                record_best(best, m + 4, base_len, word_id);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Find static dictionary matches `(out_len, base_len, word_id)` across ALL 121 RFC 7932 transforms
/// starting at `bytes` with `out_len > min_hist_len`.
pub(super) fn lookup_all(
    bytes: &[u8],
    min_hist_len: usize,
    out: &mut Vec<(usize, usize, usize)>,
) {
    if bytes.len() < 4 || min_hist_len >= 37 {
        return;
    }
    let table = full_dict_index();
    let mut best = [(0usize, usize::MAX); 38];

    // 1. Prefix = "" (all identity, uppercase, suffix, and omit-last transforms).
    search_with_prefix(table, bytes, 0, &mut best);

    // 2. Omit-first transforms (prefix = "", suffix = "", k = 1..=9).
    {
        let key = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let bucket = dict_hash(key);
        let slice = &table.omit_first_entries
            [table.omit_first_offsets[bucket] as usize..table.omit_first_offsets[bucket + 1] as usize];
        for &(len_u8, idx_u16, k_u8, tid) in slice {
            let base_len = usize::from(len_u8);
            let k = usize::from(k_u8);
            let out_len = base_len - k;
            if out_len <= min_hist_len || out_len > bytes.len() {
                continue;
            }
            let idx = usize::from(idx_u16);
            let w_start = WORD_OFFSETS[base_len] + idx * base_len + k;
            if &WORDS[w_start..w_start + out_len] == &bytes[..out_len] {
                let word_id = (usize::from(tid) << WORD_BITS[base_len]) | idx;
                record_best(&mut best, out_len, base_len, word_id);
            }
        }
    }

    // 3. Non-empty prefixes dispatched by leading byte.
    match bytes[0] {
        b' ' => {
            search_with_prefix(table, bytes, 1, &mut best);
            if bytes.starts_with(b" the ") {
                search_with_prefix(table, bytes, 2, &mut best);
            }
        }
        b',' => {
            if bytes.starts_with(b", ") {
                search_with_prefix(table, bytes, 3, &mut best);
            }
        }
        b'.' => {
            search_with_prefix(table, bytes, 4, &mut best);
            if bytes.starts_with(b".com/") {
                search_with_prefix(table, bytes, 5, &mut best);
            }
        }
        b'e' => {
            if bytes.starts_with(b"e ") {
                search_with_prefix(table, bytes, 6, &mut best);
            }
        }
        b's' => {
            if bytes.starts_with(b"s ") {
                search_with_prefix(table, bytes, 7, &mut best);
            }
        }
        0xc2 => {
            if bytes.starts_with(b"\xc2\xa0") {
                search_with_prefix(table, bytes, 8, &mut best);
            }
        }
        _ => {}
    }

    // Emit strictly useful matches (longer than `min_hist_len` and >= 4).
    let start_len = (min_hist_len + 1).max(4);
    for out_len in start_len..best.len() {
        let (base_len, word_id) = best[out_len];
        if word_id != usize::MAX {
            out.push((out_len, base_len, word_id));
        }
    }
}
