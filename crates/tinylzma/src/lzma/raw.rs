use std::io;

use super::{invalid, lzma2::MAX_TOKENS, matches::equal_prefix, model::Token, Effort};

const MAX_MATCH: usize = 273;

pub(super) fn tokens(bytes: &[u8], dictionary: usize, effort: Effort) -> io::Result<Vec<Token>> {
    let mut finder = Finder::new(bytes, dictionary, effort);
    let mut output = Vec::new();
    let mut position = 0;
    while position < bytes.len() {
        if output.len() == MAX_TOKENS {
            return Err(invalid("LZMA raw parse exceeds the token budget"));
        }
        let found = finder.find(position);
        finder.index(position);
        let token = match found {
            Some((length, distance)) => {
                if length < 32
                    && finder
                        .find(position + 1)
                        .is_some_and(|(next, _)| next > length + 2)
                {
                    Token::Literal(bytes[position])
                } else {
                    for next in position + 1..position + length {
                        finder.index(next);
                    }
                    Token::Copy {
                        length: length as u16,
                        distance,
                    }
                }
            }
            None => Token::Literal(bytes[position]),
        };
        position += token.len();
        output.push(token);
    }
    Ok(output)
}

struct Finder<'a> {
    bytes: &'a [u8],
    heads: Vec<u32>,
    previous: Vec<u32>,
    prev_mask: usize,
    hash_shift: u32,
    dictionary: usize,
    depth: usize,
    nice: usize,
}

impl<'a> Finder<'a> {
    fn new(bytes: &'a [u8], dictionary: usize, effort: Effort) -> Self {
        let buckets = bytes.len().next_power_of_two().clamp(256, 1 << 18);
        let prev_len = dictionary.min(bytes.len()).max(1).next_power_of_two();
        let (depth, nice) = match effort {
            Effort::Fast => (8, 64),
            Effort::Smart => (16, 128),
            Effort::Archive => (32, MAX_MATCH),
        };
        Self {
            bytes,
            heads: vec![0; buckets],
            previous: vec![0; prev_len],
            prev_mask: prev_len - 1,
            hash_shift: 32 - buckets.ilog2(),
            dictionary,
            depth,
            nice,
        }
    }

    #[inline(always)]
    fn bucket(&self, position: usize) -> Option<(usize, u32)> {
        let prefix = u32::from_le_bytes(self.bytes.get(position..position + 4)?.try_into().unwrap());
        let hash = prefix.wrapping_mul(0x9e37_79b1);
        Some(((hash >> self.hash_shift) as usize, prefix))
    }

    #[inline(always)]
    fn index(&mut self, position: usize) {
        if let Some((bucket, _)) = self.bucket(position) {
            let slot = position & self.prev_mask;
            self.previous[slot] = self.heads[bucket];
            self.heads[bucket] = (position + 1) as u32;
        }
    }

    fn find(&self, position: usize) -> Option<(usize, u32)> {
        let (bucket, prefix) = self.bucket(position)?;
        let limit = MAX_MATCH.min(self.bytes.len() - position);
        let window = &self.bytes[position..position + limit];
        let floor = position.saturating_sub(self.dictionary);
        let prev_mask = self.prev_mask;
        let bytes = self.bytes;
        let previous = self.previous.as_slice();
        let mut encoded = self.heads[bucket];
        let mut best = 3;
        let mut distance = 0;
        for _ in 0..self.depth {
            let Some(prior) = (encoded as usize).checked_sub(1) else {
                break;
            };
            if prior < floor || prior >= position {
                break;
            }
            if bytes[prior + best] == window[best]
                && u32::from_le_bytes(bytes[prior..prior + 4].try_into().unwrap()) == prefix
            {
                let length = 4 + equal_prefix(&bytes[prior + 4..prior + limit], &window[4..]);
                if length > best {
                    best = length;
                    distance = (position - prior - 1) as u32;
                    if best == limit || best >= self.nice {
                        break;
                    }
                }
            }
            let next = previous[prior & prev_mask];
            if next >= encoded {
                break;
            }
            encoded = next;
        }
        (best >= 4).then_some((best, distance))
    }
}
