//! Runtime interpretation of the static data in RFC 7932 appendices A and B.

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

struct DictIndex {
    offsets: Vec<u32>,
    entries: Vec<(u8, u16)>, // (length in 5..=24, word index)
}

#[inline]
fn dict_hash(prefix: u32) -> usize {
    (prefix.wrapping_mul(0x9e37_79b1) >> 17) as usize & DICT_MASK
}

fn dict_index() -> &'static DictIndex {
    static INDEX: OnceLock<DictIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut counts = vec![0u32; DICT_BUCKETS];
        for length in 5..=24usize {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                counts[dict_hash(prefix)] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(DICT_BUCKETS + 1);
        let mut total = 0u32;
        for &c in &counts {
            offsets.push(total);
            total += c;
        }
        offsets.push(total);
        let mut write_pos = offsets[..DICT_BUCKETS].to_vec();
        let mut entries = vec![(0u8, 0u16); total as usize];
        // Insert longer words first so lookups hit the longest verbatim match early.
        for length in (5..=24usize).rev() {
            let count = 1usize << WORD_BITS[length];
            let base = WORD_OFFSETS[length];
            for idx in 0..count {
                let start = base + idx * length;
                let prefix = u32::from_le_bytes(WORDS[start..start + 4].try_into().unwrap());
                let bucket = dict_hash(prefix);
                let pos = write_pos[bucket] as usize;
                write_pos[bucket] += 1;
                entries[pos] = (length as u8, idx as u16);
            }
        }
        DictIndex { offsets, entries }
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
    let table = dict_index();
    let bucket = dict_hash(prefix);
    let slice = &table.entries[table.offsets[bucket] as usize..table.offsets[bucket + 1] as usize];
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
