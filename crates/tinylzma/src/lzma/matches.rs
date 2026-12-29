use super::model::Token;

const MAX_MATCH: usize = 273;
const MAX_PHRASE: usize = 16 << 10;
const WINDOW: usize = 16;
const HASH_BASE: u64 = 0x9e37_79b1_85eb_ca87;

pub(super) struct Refined {
    pub(super) tokens: Vec<Token>,
    pub(super) dictionary: usize,
}

/// Index content-dependent anchors so long matches survive a sparse, bounded index.
/// The original parse still supplies the short matches and literal decisions.
pub(super) fn refine(
    bytes: &[u8],
    original: &[Token],
    limit: usize,
    dictionary: usize,
) -> Option<Refined> {
    if bytes.len() < 64 << 10 {
        return None;
    }
    let mut index = Index::new(bytes);
    let mut tokens = Vec::with_capacity(original.len());
    let mut position = 0;
    let mut next = 0;
    let mut edits = 0;
    let mut needed = dictionary;
    while next < original.len() {
        let token = original[next];
        let minimum = 20.max(token.len() + 8);
        if minimum <= MAX_MATCH {
            if let Some((length, distance)) = index
                .find(position, limit)
                .filter(|&(length, _)| length >= minimum)
            {
                let mut remaining = length;
                let mut replaced = 0;
                for old in &original[next..] {
                    if old.len() > remaining {
                        break;
                    }
                    remaining -= old.len();
                    replaced += 1;
                }
                // Ending on the original token boundary lets later references
                // retain their lengths and absolute distances.
                let used = length - remaining;
                if used >= minimum && replaced > used.div_ceil(MAX_MATCH) {
                    let mut copied = 0;
                    while copied < used {
                        let remaining = used - copied;
                        let next = remaining.min(MAX_MATCH);
                        // Avoid a length-one tail when we can share two bytes
                        // across the last two references.
                        let length = next - usize::from(remaining == MAX_MATCH + 1);
                        tokens.push(Token::Copy {
                            distance,
                            length: length as u16,
                        });
                        copied += length;
                    }
                    needed = needed.max(distance as usize + 1);
                    position += used;
                    next += replaced;
                    edits += 1;
                    continue;
                }
            }
        }
        tokens.push(token);
        position += token.len();
        next += 1;
    }
    (edits != 0).then_some(Refined {
        tokens,
        dictionary: needed,
    })
}

#[derive(Clone, Copy, Default)]
struct Entry {
    tag: u32,
    recent: u32,
    earlier: u32,
}

struct Index<'a> {
    bytes: &'a [u8],
    entries: Vec<Entry>,
    extended: Vec<Entry>,
    leaving: [u64; 256],
    hash: u64,
    scanned: usize,
    anchor: Option<(usize, u64)>,
}

impl<'a> Index<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let size = (bytes.len() / 8)
            .next_power_of_two()
            .clamp(1 << 14, 1 << 21);
        let leading_power = HASH_BASE.wrapping_pow(WINDOW as u32 - 1);
        let mut index = Self {
            bytes,
            entries: vec![Entry::default(); size],
            extended: vec![Entry::default(); size],
            leaving: std::array::from_fn(|byte| leading_power.wrapping_mul(byte as u64)),
            hash: bytes[..WINDOW].iter().fold(0u64, |hash, &byte| {
                hash.wrapping_mul(HASH_BASE).wrapping_add(u64::from(byte))
            }),
            scanned: 0,
            anchor: None,
        };
        index.anchor = index.next_anchor();
        index
    }

    #[inline]
    fn next_anchor(&mut self) -> Option<(usize, u64)> {
        let bytes = self.bytes;
        let leaving = &self.leaving;
        let limit = bytes.len().saturating_sub(WINDOW);
        let mut scanned = self.scanned;
        let mut hash = self.hash;
        while scanned < limit {
            let position = scanned;
            let fingerprint = hash ^ hash.rotate_right(27);
            hash = hash
                .wrapping_sub(leaving[bytes[position] as usize])
                .wrapping_mul(HASH_BASE)
                .wrapping_add(u64::from(bytes[position + WINDOW]));
            scanned += 1;
            if fingerprint & 7 == 1 {
                self.scanned = scanned;
                self.hash = hash;
                return Some((position, fingerprint));
            }
        }
        self.scanned = scanned;
        self.hash = hash;
        None
    }

    fn find(&mut self, position: usize, dictionary: usize) -> Option<(usize, u32)> {
        while let Some((previous, key)) = self.anchor {
            if previous >= position {
                break;
            }
            insert(&mut self.entries, key, previous);
            if let Some(wide) = extended_key(self.bytes, previous, key) {
                insert(&mut self.extended, wide, previous);
            }
            self.anchor = self.next_anchor();
        }
        let (anchor, key) = self.anchor?;
        let skip = anchor - position;
        if skip > 24 {
            return None;
        }
        let short = lookup(&self.entries, key);
        let wide = extended_key(self.bytes, anchor, key)
            .map(|key| lookup(&self.extended, key))
            .unwrap_or_default();
        let len = MAX_PHRASE.min(self.bytes.len() - position);
        let hits = [short.recent, short.earlier, wide.recent, wide.earlier];
        let mut best = None::<(usize, u32)>;
        for (rank, &encoded) in hits.iter().enumerate() {
            let Some(start) = (encoded as usize).checked_sub(skip + 1) else {
                continue;
            };
            let distance = position - start;
            if distance > dictionary || hits[..rank].contains(&encoded) {
                continue;
            }
            let distance = (distance - 1) as u32;
            if best.is_some_and(|(size, earlier)| size == len && earlier <= distance) {
                continue;
            }
            let size = equal_prefix(
                &self.bytes[start..start + len],
                &self.bytes[position..position + len],
            );
            if best.is_none_or(|(length, earlier)| {
                size > length || (size == length && distance < earlier)
            }) {
                best = Some((size, distance));
            }
        }
        best
    }
}

#[inline(always)]
fn extended_key(bytes: &[u8], position: usize, key: u64) -> Option<u64> {
    let tail = bytes.get(position + WINDOW..position + 80)?;
    let mut hash = key;
    for offset in [8, 32, 56] {
        let word = u64::from_le_bytes(tail[offset..offset + 8].try_into().unwrap());
        hash = (hash ^ word).wrapping_mul(HASH_BASE).rotate_right(19);
    }
    Some(hash)
}

#[inline(always)]
fn slot(entries: &[Entry], key: u64) -> usize {
    let mask = entries.len() - 1;
    let first = (key >> 32) as usize & mask;
    let tag = key as u32;
    for offset in 0..4 {
        let index = (first + offset) & mask;
        let entry = entries[index];
        if entry.recent == 0 || entry.tag == tag {
            return index;
        }
    }
    first
}

#[inline(always)]
fn insert(entries: &mut [Entry], key: u64, position: usize) {
    let entry = &mut entries[slot(entries, key)];
    let recent = (position + 1) as u32;
    let tag = key as u32;
    if entry.recent == 0 || entry.tag != tag {
        *entry = Entry {
            tag,
            recent,
            earlier: recent,
        };
    } else {
        entry.recent = recent;
    }
}

#[inline(always)]
fn lookup(entries: &[Entry], key: u64) -> Entry {
    let entry = entries[slot(entries, key)];
    if entry.tag == key as u32 {
        entry
    } else {
        Entry::default()
    }
}

#[inline]
pub(super) fn equal_prefix(first: &[u8], second: &[u8]) -> usize {
    let len = first.len().min(second.len());
    let mut offset = 0;
    while offset + 8 <= len {
        let difference = u64::from_le_bytes(first[offset..offset + 8].try_into().unwrap())
            ^ u64::from_le_bytes(second[offset..offset + 8].try_into().unwrap());
        if difference != 0 {
            return offset + difference.trailing_zeros() as usize / 8;
        }
        offset += 8;
    }
    while offset < len && first[offset] == second[offset] {
        offset += 1;
    }
    offset
}
