//! Decoder state shared by the compressed blocks of one Zstandard frame.

mod bits;
mod fse;
mod literals;

use super::super::{framing::Output, invalid};
use super::{update_offsets, LITERAL_BASES, LITERAL_WIDTHS, MATCH_BASES, MATCH_WIDTHS};
use bits::ReverseBits;
use fse::Table;
use literals::Literals;
use std::{io, sync::OnceLock};

struct Alphabet {
    log: u8,
    max_log: u8,
    max_symbol: usize,
    counts: &'static [i16],
}

const ALPHABETS: [Alphabet; 3] = [
    Alphabet {
        log: 6,
        max_log: 9,
        max_symbol: 35,
        counts: &super::fse::LITERAL_COUNTS,
    },
    Alphabet {
        log: 5,
        max_log: 8,
        max_symbol: 31,
        counts: &super::fse::OFFSET_COUNTS,
    },
    Alphabet {
        log: 6,
        max_log: 9,
        max_symbol: 52,
        counts: &super::fse::MATCH_COUNTS,
    },
];

static DEFAULT_TABLES: OnceLock<[Table; 3]> = OnceLock::new();

enum Model {
    Default(&'static Table),
    Custom(Table),
}

impl Model {
    fn table(&self) -> &Table {
        match self {
            Self::Default(table) => table,
            Self::Custom(table) => table,
        }
    }
}

pub(in super::super) struct BlockDecoder {
    literals: Literals,
    models: [Option<Model>; 3],
    offsets: [usize; 3],
}

impl Default for BlockDecoder {
    fn default() -> Self {
        Self {
            literals: Literals::default(),
            models: [None, None, None],
            offsets: [1, 4, 8],
        }
    }
}

impl BlockDecoder {
    pub(in super::super) fn decode(
        &mut self,
        block: &[u8],
        output: &mut Output<'_>,
        limit: usize,
        window: usize,
    ) -> io::Result<()> {
        let (literals, sequences) = self.literals.read(block, limit)?;
        let (count, sequences) = sequence_count(sequences)?;
        if count > limit / 3 {
            return Err(invalid("sequences exceed the decoded block limit"));
        }
        if count == 0 {
            if !sequences.is_empty() {
                return Err(invalid("unused bytes after the zero sequence count"));
            }
            return output.write(literals);
        }
        let (tables, sequences) = read_models(&mut self.models, sequences)?;
        let [literal, offset, matched] = tables;
        let mut bits = ReverseBits::new(sequences)?;
        let mut ll = literal.start(&mut bits)?;
        let mut of = offset.start(&mut bits)?;
        let mut ml = matched.start(&mut bits)?;
        let mut literals = literals;
        let mut remaining = limit;

        for index in 0..count {
            let l = literal.state(ll);
            let o = offset.state(of);
            let m = matched.state(ml);
            let reference = (1 << o.symbol) + bits.take(o.symbol as u8)?;
            let match_len = MATCH_BASES[m.symbol] + bits.take(MATCH_WIDTHS[m.symbol])?;
            let literal_len = LITERAL_BASES[l.symbol] + bits.take(LITERAL_WIDTHS[l.symbol])?;
            remaining = remaining
                .checked_sub(literal_len + match_len)
                .ok_or_else(|| invalid("sequences exceed the decoded block limit"))?;
            let (prefix, rest) = literals
                .split_at_checked(literal_len)
                .ok_or_else(|| invalid("sequence consumes more literals than available"))?;
            literals = rest;

            let has_literals = literal_len != 0;
            let distance = match (reference, has_literals) {
                (1..=3, true) => self.offsets[reference - 1],
                (1..=2, false) => self.offsets[reference],
                (3, false) => self.offsets[0] - 1,
                _ => reference - 3,
            };
            if distance == 0 || distance > window || distance > output.len() + literal_len {
                return Err(invalid("sequence offset lies outside the decoded history"));
            }
            output.write(prefix)?;
            output.copy_match(distance, match_len)?;
            update_offsets(&mut self.offsets, distance, reference, has_literals);
            if index + 1 != count {
                ll = l.next(&mut bits)?;
                ml = m.next(&mut bits)?;
                of = o.next(&mut bits)?;
            }
        }
        if bits.remaining() != 0 || literals.len() > remaining {
            return Err(invalid("sequence section does not match its decoded block"));
        }
        output.write(literals)
    }
}

fn sequence_count(data: &[u8]) -> io::Result<(usize, &[u8])> {
    let (&first, data) = data
        .split_first()
        .ok_or_else(|| invalid("missing sequence count"))?;
    let (count, rest) = match first {
        0..=127 => (usize::from(first), data),
        128..=254 => {
            let (&low, rest) = data
                .split_first()
                .ok_or_else(|| invalid("truncated two-byte sequence count"))?;
            (usize::from(first - 128) * 256 + usize::from(low), rest)
        }
        255 => {
            let (low, rest) = data
                .split_first_chunk::<2>()
                .ok_or_else(|| invalid("truncated three-byte sequence count"))?;
            (0x7f00 + usize::from(u16::from_le_bytes(*low)), rest)
        }
    };
    Ok((count, rest))
}

fn read_models<'a, 'b>(
    models: &'a mut [Option<Model>; 3],
    data: &'b [u8],
) -> io::Result<([&'a Table; 3], &'b [u8])> {
    let (&modes, mut data) = data
        .split_first()
        .ok_or_else(|| invalid("missing sequence modes"))?;
    if modes & 3 != 0 {
        return Err(invalid("reserved sequence mode bits are set"));
    }
    let mut tables = [None; 3];
    for (index, (slot, table)) in models.iter_mut().zip(&mut tables).enumerate() {
        let alphabet = &ALPHABETS[index];
        match (modes >> (6 - index * 2)) & 3 {
            0 => {
                let defaults = DEFAULT_TABLES
                    .get_or_init(|| ALPHABETS.each_ref().map(|a| Table::new(a.log, a.counts)));
                *slot = Some(Model::Default(&defaults[index]));
            }
            1 => {
                let (&symbol, remaining) = data
                    .split_first()
                    .filter(|(symbol, _)| usize::from(**symbol) <= alphabet.max_symbol)
                    .ok_or_else(|| invalid("invalid sequence RLE symbol"))?;
                *slot = Some(Model::Custom(Table::single(symbol)));
                data = remaining;
            }
            2 => {
                let (model, consumed) = Table::read(data, alphabet.max_log, alphabet.max_symbol)?;
                *slot = Some(Model::Custom(model));
                data = &data[consumed..];
            }
            _ => {}
        }
        *table = Some(
            slot.as_ref()
                .ok_or_else(|| invalid("missing previous FSE model"))?
                .table(),
        );
    }
    Ok((tables.map(Option::unwrap), data))
}
