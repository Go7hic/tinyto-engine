//! Canonical prefix tables and Brotli's length descriptions.

use super::{bits::Reader, invalid};
use std::io;

pub(super) const LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
pub(super) const LENGTH_CODES: [(u32, u8); 6] = [(0, 2), (7, 4), (3, 3), (2, 2), (1, 2), (15, 4)];

const PREFIX_BITS: u8 = 10;
const MAX_WIDTH: u8 = 15;
type BitCode = (u16, u8);

pub(super) fn canonical(widths: &[u8]) -> Vec<BitCode> {
    let mut counts = [0u16; 16];
    for &width in widths {
        if width != 0 {
            counts[usize::from(width)] += 1;
        }
    }
    let mut next = [0u16; 16];
    for i in 1..next.len() {
        next[i] = (next[i - 1] + counts[i - 1]) << 1;
    }
    widths
        .iter()
        .map(|&width| {
            if width == 0 {
                return (0, 0);
            }
            let index = usize::from(width);
            let canonical = next[index];
            next[index] += 1;
            (canonical, width)
        })
        .collect()
}

pub(super) enum Tree {
    One(usize),
    Coded(Box<Table>),
}

pub(super) struct Table {
    lookup: Box<[u16]>,
    sub: Box<[u16]>,
    width: u8,
    mask: usize,
}

fn read_fixed_length(bits: &mut Reader<'_>) -> io::Result<u8> {
    match bits.take(2)? {
        0 => Ok(0),
        1 => Ok(4),
        2 => Ok(3),
        _ if bits.take(1)? == 0 => Ok(2),
        _ if bits.take(1)? == 0 => Ok(1),
        _ => Ok(5),
    }
}

impl Tree {
    pub(super) fn read(bits: &mut Reader<'_>, alphabet: usize) -> io::Result<Self> {
        let skip = bits.take(2)? as usize;
        let mut widths = vec![0; alphabet];
        if skip == 1 {
            let count = bits.take(2)? as usize + 1;
            let symbol_bits = (alphabet - 1).ilog2() as u8 + 1;
            let mut symbols = [0; 4];
            for i in 0..count {
                let value = bits.take(symbol_bits)? as usize;
                if value >= alphabet || symbols[..i].contains(&value) {
                    return Err(invalid("invalid Brotli simple prefix symbol"));
                }
                symbols[i] = value;
            }
            if count == 1 {
                return Ok(Self::One(symbols[0]));
            }
            let lengths = match count {
                2 => [1, 1, 0, 0],
                3 => [1, 2, 2, 0],
                _ if bits.take(1)? == 0 => [2, 2, 2, 2],
                _ => [1, 2, 3, 3],
            };
            for (&symbol, width) in symbols[..count].iter().zip(lengths) {
                widths[symbol] = width;
            }
        } else {
            let mut remaining = 32usize;
            let mut length_widths = [0; 18];
            for &symbol in &LENGTH_ORDER[skip..] {
                let width = read_fixed_length(bits)?;
                length_widths[symbol] = width;
                if width != 0 {
                    remaining = remaining
                        .checked_sub(32 >> width)
                        .ok_or_else(|| invalid("Brotli code-length description is overfull"))?;
                    if remaining == 0 {
                        break;
                    }
                }
            }
            let tree = Self::from_widths(&length_widths, true)?;
            let mut filled = 0;
            let mut space = 1usize << MAX_WIDTH;
            let mut last = 8;
            let mut repeat = 0usize;
            let mut prior_token = 0;
            while space != 0 {
                let token = tree.take(bits)?;
                let (width, count) = match token {
                    0..=15 => {
                        let width = token as u8;
                        if width != 0 {
                            last = width;
                        }
                        (width, 1)
                    }
                    16 | 17 => {
                        let extra_width = (token - 14) as u8;
                        let value = 3 + bits.take(extra_width)? as usize;
                        let prior = if prior_token == token { repeat } else { 0 };
                        repeat = (prior.saturating_sub(2) << extra_width) + value;
                        (if token == 16 { last } else { 0 }, repeat - prior)
                    }
                    _ => unreachable!(),
                };
                prior_token = token;
                let target = widths
                    .get_mut(filled..filled + count)
                    .ok_or_else(|| invalid("Brotli prefix length run exceeds its alphabet"))?;
                target.fill(width);
                if width != 0 {
                    space = space
                        .checked_sub(count * (1 << (MAX_WIDTH - width)))
                        .ok_or_else(|| invalid("Brotli prefix tree is overfull"))?;
                }
                filled += count;
            }
        }
        Self::from_widths(&widths, false)
    }

    fn from_widths(widths: &[u8], allow_one: bool) -> io::Result<Self> {
        let mut nonzero = 0usize;
        let mut kraft = 0usize;
        let mut max_width = 0u8;
        let mut first_sym = 0usize;
        for (sym, &width) in widths.iter().enumerate() {
            if width != 0 {
                if nonzero == 0 {
                    first_sym = sym;
                }
                nonzero += 1;
                kraft += 1usize << (MAX_WIDTH - width);
                if width > max_width {
                    max_width = width;
                }
            }
        }
        if allow_one && nonzero == 1 {
            return Ok(Self::One(first_sym));
        }
        if nonzero < 2 || kraft != 1 << MAX_WIDTH {
            return Err(invalid("incomplete Brotli prefix tree"));
        }
        let width = max_width.min(PREFIX_BITS);
        let root_len = 1usize << width;
        let mask = root_len - 1;
        let mut lookup = vec![0u16; root_len].into_boxed_slice();

        let mut counts = [0u16; 16];
        for &w in widths {
            if w != 0 {
                counts[usize::from(w)] += 1;
            }
        }
        let mut next = [0u16; 16];
        for i in 1..next.len() {
            next[i] = (next[i - 1] + counts[i - 1]) << 1;
        }

        if max_width <= PREFIX_BITS {
            for (symbol, &code_bits) in widths.iter().enumerate() {
                if code_bits == 0 {
                    continue;
                }
                let idx = usize::from(code_bits);
                let code = next[idx];
                next[idx] += 1;
                let start = usize::from(code.reverse_bits() >> (16 - code_bits));
                let entry = ((symbol as u16) << 4) | u16::from(code_bits);
                let step = 1usize << code_bits;
                let mut pos = start;
                while pos < root_len {
                    lookup[pos] = entry;
                    pos += step;
                }
            }
            return Ok(Self::Coded(Box::new(Table {
                lookup,
                sub: Box::new([]),
                width,
                mask,
            })));
        }

        let mut sub_widths = [0u8; 1 << PREFIX_BITS];
        let mut long_entries: Vec<(u16, u16, u8, u16)> = Vec::new();
        for (symbol, &code_bits) in widths.iter().enumerate() {
            if code_bits == 0 {
                continue;
            }
            let idx = usize::from(code_bits);
            let code = next[idx];
            next[idx] += 1;
            let rev = code.reverse_bits() >> (16 - code_bits);
            if code_bits <= PREFIX_BITS {
                let start = usize::from(rev);
                let entry = ((symbol as u16) << 4) | u16::from(code_bits);
                let step = 1usize << code_bits;
                let mut pos = start;
                while pos < root_len {
                    lookup[pos] = entry;
                    pos += step;
                }
            } else {
                let prefix = usize::from(rev) & mask;
                let rem = code_bits - PREFIX_BITS;
                if rem > sub_widths[prefix] {
                    sub_widths[prefix] = rem;
                }
                long_entries.push((prefix as u16, rev >> PREFIX_BITS, code_bits, symbol as u16));
            }
        }

        let mut sub_offsets = [0u16; 1 << PREFIX_BITS];
        let mut sub_len = 0usize;
        for prefix in 0..root_len {
            let sw = sub_widths[prefix];
            if sw != 0 {
                debug_assert_eq!(sub_len & 1, 0);
                lookup[prefix] = (((sub_len >> 1) as u16) << 4) | u16::from(PREFIX_BITS + sw);
                sub_offsets[prefix] = sub_len as u16;
                sub_len += 1usize << sw;
            }
        }
        let mut sub = vec![0u16; sub_len].into_boxed_slice();
        for (prefix, suffix, code_bits, symbol) in long_entries {
            let p = usize::from(prefix);
            let off = usize::from(sub_offsets[p]);
            let sw = sub_widths[p];
            let rem = code_bits - PREFIX_BITS;
            let entry = (symbol << 4) | u16::from(code_bits);
            let step = 1usize << rem;
            let end = off + (1usize << sw);
            let mut pos = off + usize::from(suffix);
            while pos < end {
                sub[pos] = entry;
                pos += step;
            }
        }
        Ok(Self::Coded(Box::new(Table {
            lookup,
            sub,
            width,
            mask,
        })))
    }

    #[inline(always)]
    pub(super) fn take(&self, bits: &mut Reader<'_>) -> io::Result<usize> {
        let table = match self {
            Self::One(symbol) => return Ok(*symbol),
            Self::Coded(table) => table,
        };
        let raw = bits.peek_raw() as usize;
        let entry = table.lookup[raw & table.mask];
        let low = (entry & 15) as u8;
        if low <= PREFIX_BITS {
            bits.advance(low)?;
            return Ok(usize::from(entry >> 4));
        }
        let sub_width = low - PREFIX_BITS;
        let sub_offset = usize::from(entry >> 4) << 1;
        let sub_idx = (raw >> table.width) & ((1usize << sub_width) - 1);
        let sub_entry = table.sub[sub_offset + sub_idx];
        bits.advance((sub_entry & 15) as u8)?;
        Ok(usize::from(sub_entry >> 4))
    }
}
