use super::{Bits, DecodeError, Result};
use crate::prefix::{LENGTH_CODES, LENGTH_ORDER};

const MAX_ALPHABET: usize = 4096;
const FAST_WIDTH: u8 = 8;

#[derive(Clone, Copy, Default)]
struct Quick {
    symbol: u16,
    width: u8,
}

pub(super) enum Prefix {
    Constant(u16),
    Tree(Box<Canonical>),
}

pub(super) struct Canonical {
    quick: [Quick; 1 << FAST_WIDTH],
    first: [u32; 16],
    start: [usize; 16],
    counts: [usize; 16],
    symbols: Vec<u16>,
    last: usize,
}

impl Prefix {
    pub(super) fn read(bits: &mut Bits<'_>, alphabet: usize) -> Result<Self> {
        if alphabet == 0 || alphabet > MAX_ALPHABET {
            return Err(DecodeError::Invalid);
        }
        if alphabet == 1 {
            return Ok(Self::Constant(0));
        }
        let skip = bits.take(2)? as usize;
        if skip == 1 {
            return Self::simple(bits, alphabet);
        }
        let mut lengths = [0; 18];
        let mut remaining = 1usize << 5;
        for &symbol in &LENGTH_ORDER[skip..] {
            let width = fixed_symbol(bits, &LENGTH_CODES)? as u8;
            lengths[symbol] = width;
            if width != 0 {
                remaining = remaining
                    .checked_sub(1 << (5 - width))
                    .ok_or(DecodeError::Invalid)?;
            }
            if remaining == 0 {
                break;
            }
        }
        let lengths_code = Self::from_lengths(&lengths)?;
        let mut lengths = Vec::with_capacity(alphabet);
        let mut remaining = 1usize << 15;
        let mut previous = 8;
        let mut repeat_width = 0;
        let mut repeated = 0usize;
        while lengths.len() < alphabet && remaining != 0 {
            let symbol = lengths_code.symbol(bits)? as u8;
            let (width, count) = match symbol {
                0..=15 => {
                    repeated = 0;
                    if symbol != 0 {
                        previous = symbol;
                    }
                    (symbol, 1)
                }
                16 | 17 => {
                    let width = if symbol == 16 { previous } else { 0 };
                    let extra = symbol - 14;
                    if width != repeat_width {
                        repeated = 0;
                        repeat_width = width;
                    }
                    let old = repeated;
                    repeated = repeated.saturating_sub(2) << extra;
                    repeated += bits.take(extra)? as usize + 3;
                    (width, repeated - old)
                }
                _ => return Err(DecodeError::Invalid),
            };
            if count > alphabet - lengths.len() {
                return Err(DecodeError::Invalid);
            }
            if width != 0 {
                remaining = remaining
                    .checked_sub(count << (15 - width))
                    .ok_or(DecodeError::Invalid)?;
            }
            lengths.extend(std::iter::repeat_n(width, count));
        }
        if remaining != 0 {
            return Err(DecodeError::Invalid);
        }
        Self::from_lengths(&lengths)
    }

    fn simple(bits: &mut Bits<'_>, alphabet: usize) -> Result<Self> {
        let count = (bits.take(2)? + 1) as usize;
        let width = (alphabet - 1).ilog2() as u8 + 1;
        let mut symbols = [0usize; 4];
        for index in 0..count {
            let symbol = bits.take(width)? as usize;
            if symbol >= alphabet || symbols[..index].contains(&symbol) {
                return Err(DecodeError::Invalid);
            }
            symbols[index] = symbol;
        }
        if count == 1 {
            return Ok(Self::Constant(symbols[0] as u16));
        }
        let widths: &[u8] = match count {
            2 => &[1, 1],
            3 => &[1, 2, 2],
            _ if bits.take(1)? == 0 => &[2, 2, 2, 2],
            _ => &[1, 2, 3, 3],
        };
        let mut lengths = vec![0; alphabet];
        for (&symbol, &width) in symbols.iter().zip(widths) {
            lengths[symbol] = width;
        }
        Self::from_lengths(&lengths)
    }

    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0usize; 16];
        let mut used = 0;
        let mut last_symbol = 0;
        for (symbol, &width) in lengths.iter().enumerate().filter(|(_, w)| **w != 0) {
            counts[usize::from(width)] += 1;
            used += 1;
            last_symbol = symbol;
        }
        if used == 1 {
            return Ok(Self::Constant(last_symbol as u16));
        }
        if used == 0 {
            return Err(DecodeError::Invalid);
        }
        let mut first = [0u32; 16];
        let mut start = [0usize; 16];
        for width in 1..16 {
            first[width] = (first[width - 1] + counts[width - 1] as u32) << 1;
            start[width] = start[width - 1] + counts[width - 1];
        }
        if first[15] + counts[15] as u32 != 1 << 15 {
            return Err(DecodeError::Invalid);
        }
        let mut next = start;
        let mut symbols = vec![0; used];
        let mut quick = [Quick::default(); 1 << FAST_WIDTH];
        for (symbol, &width) in lengths.iter().enumerate().filter(|(_, w)| **w != 0) {
            let index = usize::from(width);
            let code = first[index] + (next[index] - start[index]) as u32;
            if width <= FAST_WIDTH {
                let reversed = (code.reverse_bits() >> (32 - width)) as usize;
                for entry in quick.iter_mut().skip(reversed).step_by(1 << width) {
                    *entry = Quick {
                        symbol: symbol as u16,
                        width,
                    };
                }
            }
            symbols[next[index]] = symbol as u16;
            next[index] += 1;
        }
        Ok(Self::Tree(Box::new(Canonical {
            quick,
            first,
            start,
            counts,
            symbols,
            last: counts.iter().rposition(|&count| count != 0).unwrap(),
        })))
    }

    pub(super) fn symbol(&self, bits: &mut Bits<'_>) -> Result<u16> {
        let Self::Tree(tree) = self else {
            if let Self::Constant(symbol) = self {
                return Ok(*symbol);
            }
            unreachable!()
        };
        if let Ok(code) = bits.peek(FAST_WIDTH) {
            let entry = tree.quick[code as usize];
            if entry.width != 0 {
                bits.position += usize::from(entry.width);
                return Ok(entry.symbol);
            }
        }
        let mut code = 0;
        for width in 1..=tree.last {
            code = (code << 1) | bits.take(1)?;
            let at = code.wrapping_sub(tree.first[width]) as usize;
            if at < tree.counts[width] {
                return Ok(tree.symbols[tree.start[width] + at]);
            }
        }
        Err(DecodeError::Invalid)
    }
}

pub(super) fn alphabet(bits: &mut Bits<'_>) -> Result<usize> {
    if bits.take(1)? == 0 {
        return Ok(1);
    }
    let width = bits.take(4)? as u8;
    Ok(1 + (1 << width) + bits.take(width)? as usize)
}

pub(super) fn fixed_symbol(bits: &mut Bits<'_>, codes: &[(u16, u8)]) -> Result<usize> {
    let mut code = 0;
    for width in 1..=codes.iter().map(|&(_, width)| width).max().unwrap_or(0) {
        code |= (bits.take(1)? as u16) << (width - 1);
        if let Some(symbol) = codes.iter().position(|&entry| entry == (code, width)) {
            return Ok(symbol);
        }
    }
    Err(DecodeError::Invalid)
}
