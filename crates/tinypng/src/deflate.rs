//! Zlib framing (RFC 1950) and DEFLATE blocks (RFC 1951).

use tinyimg_entropy::{BitWriter, Huffman};
use std::sync::OnceLock;

pub mod archive;

const BLOCK_SIZE: usize = u16::MAX as usize;
const BLOCKS_PER_PLAN: usize = 4;
const WINDOW: usize = 32_768;
const MAX_MATCH: usize = 258;
const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_PROBES: usize = 32;
const ABSENT: usize = usize::MAX;
const END: usize = 256;

pub fn compress(input: &[u8]) -> Vec<u8> {
    compress_with_blocks::<true>(input, true)
}

/// Wraps the fast archive parser's DEFLATE stream for a PNG image.
pub(super) fn bmp_zlib(input: &[u8]) -> Vec<u8> {
    let mut output = vec![0x78, 0x9c];
    output.extend(archive::compress(input, archive::Effort::Fast, false));
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

#[cfg(feature = "apng-native")]
pub(super) fn archive_zlib(input: &[u8]) -> Vec<u8> {
    let mut output = vec![0x78, 0xda];
    output.extend(archive::compress_entry(input, archive::Effort::Archive, true));
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

/// Uses the archive match parser for indexed PNG rows.
pub(super) fn indexed_zlib(input: &[u8], effort: archive::Effort) -> Vec<u8> {
    let mut output = vec![0x78, 0x9c];
    output.extend(archive::compress_entry(input, effort, true));
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

pub(super) fn indexed_scanlines_zlib(input: &[u8], line: usize) -> Vec<u8> {
    let mut output = vec![0x78, 0x9c];
    output.extend(archive::compress_indexed_rows(input, line));
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

pub(super) fn indexed_single_tree_zlib(input: &[u8]) -> Vec<u8> {
    let mut output = vec![0x78, 0x9c];
    output.extend(archive::compress(input, archive::Effort::Fast, true));
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

/// Creates a PNG staging stream without running a redundant match search.
pub(super) fn stored_zlib(input: &[u8]) -> Vec<u8> {
    debug_assert!(!input.is_empty());
    let blocks = input.len().div_ceil(BLOCK_SIZE);
    let mut output = Vec::with_capacity(input.len() + 5 * blocks + 6);
    output.extend_from_slice(&[0x78, 0x01]);
    for (index, block) in input.chunks(BLOCK_SIZE).enumerate() {
        let len = block.len() as u16;
        output.push(u8::from(index + 1 == blocks));
        output.extend_from_slice(&len.to_le_bytes());
        output.extend_from_slice(&(!len).to_le_bytes());
        output.extend_from_slice(block);
    }
    output.extend_from_slice(&adler32(input).to_be_bytes());
    output
}

/// Writes a raw RFC 1951 stream for containers that provide their own framing.
pub fn compress_raw(input: &[u8]) -> Vec<u8> {
    compress_with_blocks::<true>(input, false)
}

/// A small, single-probe parser for ranking row schedules. The encoder
/// still checks the actual compressed sizes of the selected streams.
pub fn quick_bits(input: &[u8]) -> usize {
    const TABLE: usize = 4096;
    let mut heads = [usize::MAX; TABLE];
    let mut position = 0;
    let mut literals = [0u32; 256];
    let mut matched_bits = 0;
    let hash = |position| {
        let word =
            u32::from_le_bytes([input[position], input[position + 1], input[position + 2], 0]);
        (word.wrapping_mul(0x9e37_79b1) >> 20) as usize
    };
    while input.len() - position >= 3 {
        let key = hash(position);
        let prior = heads[key];
        heads[key] = position;
        if prior != usize::MAX
            && position - prior <= WINDOW
            && input[prior..prior + 3] == input[position..position + 3]
        {
            let end = (position + MAX_MATCH).min(input.len());
            let length = match_length(input, prior, position, end - position);
            matched_bits +=
                8 + usize::from(LENGTHS[length].width + distance_symbol(position - prior).width);
            position += length;
        } else {
            literals[input[position] as usize] += 1;
            position += 1;
        }
    }
    for &byte in &input[position..] {
        literals[byte as usize] += 1;
    }
    let count: u32 = literals.iter().sum();
    matched_bits
        + literals
            .into_iter()
            .filter(|&n| n != 0)
            .map(|n| {
                let ratio = count.div_ceil(n).next_power_of_two();
                n as usize * (ratio.ilog2() as usize).max(1)
            })
            .sum::<usize>()
}

#[cfg(test)]
pub fn compress_fixed_blocks(input: &[u8]) -> Vec<u8> {
    compress_with_blocks::<false>(input, true)
}

fn compress_with_blocks<const ADAPTIVE: bool>(input: &[u8], zlib: bool) -> Vec<u8> {
    let mut writer = BitWriter::default();
    if zlib {
        writer.output.extend([0x78, 0x9c]);
    }
    if input.is_empty() {
        writer.put(0b011, 3);
        fixed_tables().0.write(&mut writer, END);
    } else {
        let mut finder = MatchFinder::new(input);
        let mut tokens = Vec::new();
        let group_size = BLOCK_SIZE * if ADAPTIVE { BLOCKS_PER_PLAN } else { 1 };
        let mut segments = Vec::new();
        for (group, samples) in input.chunks(group_size).enumerate() {
            let group_start = group * group_size;
            tokens.clear();
            segments.clear();
            let mut start = group_start;
            for samples in samples.chunks(BLOCK_SIZE) {
                let end = start + samples.len();
                let first = tokens.len();
                let mut counts = finder.parse(start, end, &mut tokens);
                if ADAPTIVE && samples.len() >= BLOCK_SIZE / 2 {
                    let mut split = start;
                    let mut prefix = Counts::new();
                    for (offset, token) in tokens[first..].iter().enumerate() {
                        split += token.sample_count();
                        prefix.add_token(token);
                        if split >= start + samples.len() / 2 {
                            counts.remove(&prefix);
                            segments.push(Segment {
                                end: split,
                                token_end: first + offset + 1,
                                counts: prefix,
                            });
                            break;
                        }
                    }
                }
                segments.push(Segment {
                    end,
                    token_end: tokens.len(),
                    counts,
                });
                start = end;
            }
            write_group(&mut writer, input, group_start, &segments, &tokens);
        }
    }

    writer.align();
    if zlib {
        writer.output.extend(adler32(input).to_be_bytes());
    }
    writer.output
}

struct Segment {
    end: usize,
    token_end: usize,
    counts: Counts,
}

enum BlockEncoding {
    Stored,
    Fixed,
    Dynamic(DynamicBlock),
}

impl BlockEncoding {
    fn choose(counts: &Counts, size: usize, before: usize) -> (usize, Self) {
        Self::choose_with(counts, size, before, false)
    }

    fn choose_bounded(counts: &Counts, size: usize, before: usize) -> (usize, Self) {
        Self::choose_with(counts, size, before, true)
    }

    fn choose_with(counts: &Counts, size: usize, before: usize, bounded: bool) -> (usize, Self) {
        let (literals, distances) = fixed_tables();
        let fixed_end = before + 3 + counts.encoded_bits(literals, distances);
        let stored_end = if size <= BLOCK_SIZE {
            (before + 3).next_multiple_of(8) + 32 + 8 * size
        } else {
            usize::MAX
        };
        if let Some(dynamic) = DynamicBlock::new(counts, bounded) {
            let end = before + dynamic.bits;
            if end < fixed_end.min(stored_end) {
                return (end, Self::Dynamic(dynamic));
            }
        }
        if fixed_end <= stored_end {
            (fixed_end, Self::Fixed)
        } else {
            (stored_end, Self::Stored)
        }
    }

    fn write(&self, writer: &mut BitWriter, samples: &[u8], tokens: &[Token], last: bool) {
        let final_bit = u16::from(last);
        match self {
            Self::Stored => {
                writer.put(final_bit, 3);
                writer.align();
                let len = samples.len() as u16;
                writer.output.extend(len.to_le_bytes());
                writer.output.extend((!len).to_le_bytes());
                writer.output.extend_from_slice(samples);
            }
            Self::Fixed => {
                writer.put(0b010 | final_bit, 3);
                let (literals, distances) = fixed_tables();
                write_tokens(writer, tokens, literals, distances);
            }
            Self::Dynamic(block) => {
                writer.put(0b100 | final_bit, 3);
                block.write_header(writer);
                write_tokens(writer, tokens, &block.literals, &block.distances);
            }
        }
    }
}

struct BlockPlan {
    from: usize,
    bits: usize,
    encoding: BlockEncoding,
}

fn write_group(
    writer: &mut BitWriter,
    input: &[u8],
    group_start: usize,
    segments: &[Segment],
    tokens: &[Token],
) {
    let boundary = |index: usize| {
        if index == 0 {
            (group_start, 0)
        } else {
            let segment = &segments[index - 1];
            (segment.end, segment.token_end)
        }
    };
    let mut plans = Vec::<BlockPlan>::with_capacity(segments.len());
    for end in 1..=segments.len() {
        let mut counts = Counts::new();
        let mut best: Option<BlockPlan> = None;
        for from in (0..end).rev() {
            counts.add(&segments[from].counts);
            let before = if from == 0 {
                usize::from(writer.bits)
            } else {
                plans[from - 1].bits
            };
            let size = boundary(end).0 - boundary(from).0;
            let (bits, encoding) = BlockEncoding::choose(&counts, size, before);
            // Costs are cumulative. Aligning a stored block is monotone in the
            // incoming bit position, so a longer prefix cannot improve a suffix.
            if best.as_ref().is_none_or(|best| bits <= best.bits) {
                best = Some(BlockPlan {
                    from,
                    bits,
                    encoding,
                });
            }
        }
        plans.push(best.expect("every segment can be encoded"));
    }

    let mut route = [0; BLOCKS_PER_PLAN * 2];
    let mut count = 0;
    let mut end = segments.len();
    while end != 0 {
        route[count] = end;
        count += 1;
        end = plans[end - 1].from;
    }
    for &end in route[..count].iter().rev() {
        let plan = &plans[end - 1];
        let (start, first) = boundary(plan.from);
        let (end, last) = boundary(end);
        plan.encoding.write(
            writer,
            &input[start..end],
            &tokens[first..last],
            end == input.len(),
        );
    }
}

fn adler32(input: &[u8]) -> u32 {
    const MODULUS: u32 = 65_521;
    let (mut a, mut b) = (1, 0);
    // This interval bounds both sums to u32 before the modular reduction.
    for chunk in input.chunks(5_552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MODULUS;
        b %= MODULUS;
    }
    (b << 16) | a
}

#[derive(Clone, Copy)]
struct Match {
    length: u16,
    distance: u16,
}

#[derive(Clone, Copy)]
enum Token {
    Literal(u8),
    Match(Match),
}

impl Token {
    fn sample_count(&self) -> usize {
        match self {
            Self::Literal(_) => 1,
            Self::Match(found) => usize::from(found.length),
        }
    }
}

struct MatchFinder<'a> {
    input: &'a [u8],
    heads: Vec<usize>,
    previous: Vec<usize>,
}

impl<'a> MatchFinder<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            heads: vec![ABSENT; HASH_SIZE],
            previous: vec![ABSENT; WINDOW],
        }
    }

    fn hash(&self, position: usize) -> usize {
        let word = u32::from_le_bytes([
            self.input[position],
            self.input[position + 1],
            self.input[position + 2],
            0,
        ]);
        (word.wrapping_mul(0x9e37_79b1) >> (32 - HASH_BITS)) as usize
    }

    fn insert(&mut self, position: usize) {
        if self.input.len() - position >= 3 {
            let hash = self.hash(position);
            self.previous[position % WINDOW] = self.heads[hash];
            self.heads[hash] = position;
        }
    }

    fn longest(&self, position: usize, end: usize) -> Option<Match> {
        let limit = (end - position).min(MAX_MATCH);
        if limit < 3 {
            return None;
        }

        let mut candidate = self.heads[self.hash(position)];
        let mut best = Match {
            length: 2,
            distance: 0,
        };
        for _ in 0..MAX_PROBES {
            if candidate == ABSENT || position - candidate > WINDOW {
                break;
            }

            if self.input[candidate + usize::from(best.length)]
                == self.input[position + usize::from(best.length)]
                && self.input[candidate..candidate + 3] == self.input[position..position + 3]
            {
                let length = match_length(self.input, candidate, position, limit);
                if length > usize::from(best.length) {
                    best = Match {
                        length: length as u16,
                        distance: (position - candidate) as u16,
                    };
                    if length == limit {
                        break;
                    }
                }
            }

            // An in-window candidate still owns its ring slot until the current insert.
            candidate = self.previous[candidate % WINDOW];
        }
        (best.length >= 3).then_some(best)
    }

    fn parse(&mut self, start: usize, end: usize, tokens: &mut Vec<Token>) -> Counts {
        let mut counts = Counts::new();
        let mut position = start;
        let mut next_match = self.longest(position, end);
        while position < end {
            let current = next_match;
            self.insert(position);

            if let Some(found) = current {
                if usize::from(found.length) < MAX_MATCH
                    && end - position > usize::from(found.length) + 1
                {
                    next_match = self.longest(position + 1, end);
                    if next_match.is_some_and(|next| next.length > found.length + 1) {
                        counts.literal(self.input[position], tokens);
                        position += 1;
                        continue;
                    }
                }

                for offset in 1..usize::from(found.length) {
                    self.insert(position + offset);
                }
                counts.backreference(found, tokens);
                position += usize::from(found.length);
            } else {
                counts.literal(self.input[position], tokens);
                position += 1;
            }
            next_match = self.longest(position, end);
        }
        counts
    }
}

#[inline]
fn match_length(input: &[u8], candidate: usize, position: usize, limit: usize) -> usize {
    let first = &input[candidate + 3..candidate + limit];
    let second = &input[position + 3..position + limit];
    let mut length = 3;
    let first_chunks = first.chunks_exact(8);
    let second_chunks = second.chunks_exact(8);
    let first_rem = first_chunks.remainder();
    let second_rem = second_chunks.remainder();
    for (a, b) in first_chunks.zip(second_chunks) {
        let diff = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]])
            ^ u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        if diff != 0 {
            return length + (diff.trailing_zeros() as usize >> 3);
        }
        length += 8;
    }
    length
        + first_rem
            .iter()
            .zip(second_rem)
            .take_while(|(a, b)| a == b)
            .count()
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

#[derive(Clone, Copy)]
struct Symbol {
    code: usize,
    extra: u16,
    width: u8,
}

const LENGTHS: [Symbol; MAX_MATCH + 1] = {
    let mut values = [Symbol {
        code: 0,
        extra: 0,
        width: 0,
    }; MAX_MATCH + 1];
    let mut length = 3;
    let mut index = 0;
    while length <= MAX_MATCH {
        if index + 1 < LENGTH_BASE.len() && length >= LENGTH_BASE[index + 1] as usize {
            index += 1;
        }
        values[length] = Symbol {
            code: 257 + index,
            extra: length as u16 - LENGTH_BASE[index],
            width: LENGTH_EXTRA[index],
        };
        length += 1;
    }
    values
};

const fn distance_symbol(distance: usize) -> Symbol {
    let value = distance - 1;
    if value < 4 {
        return Symbol {
            code: value,
            extra: 0,
            width: 0,
        };
    }
    let exponent = value.ilog2() as u8;
    let width = exponent - 1;
    Symbol {
        code: 2 * exponent as usize + ((value >> width) & 1),
        extra: (value & ((1 << width) - 1)) as u16,
        width,
    }
}

#[derive(Clone)]
struct Counts {
    literals: [u32; 286],
    distances: [u32; 30],
    extra_bits: usize,
}

impl Counts {
    fn new() -> Self {
        let mut literals = [0; 286];
        literals[END] = 1;
        Self {
            literals,
            distances: [0; 30],
            extra_bits: 0,
        }
    }

    fn literal(&mut self, byte: u8, tokens: &mut Vec<Token>) {
        self.literals[usize::from(byte)] += 1;
        tokens.push(Token::Literal(byte));
    }

    fn backreference(&mut self, found: Match, tokens: &mut Vec<Token>) {
        self.add_match(found);
        tokens.push(Token::Match(found));
    }

    fn add_match(&mut self, found: Match) {
        let length = LENGTHS[usize::from(found.length)];
        let distance = distance_symbol(usize::from(found.distance));
        self.literals[length.code] += 1;
        self.distances[distance.code] += 1;
        self.extra_bits += usize::from(length.width + distance.width);
    }

    fn add_token(&mut self, token: &Token) {
        match *token {
            Token::Literal(byte) => self.literals[usize::from(byte)] += 1,
            Token::Match(found) => self.add_match(found),
        }
    }

    fn add(&mut self, other: &Self) {
        for (count, &addition) in self.literals.iter_mut().zip(&other.literals) {
            *count += addition;
        }
        // The merged block needs just one end symbol.
        self.literals[END] -= 1;
        for (count, &addition) in self.distances.iter_mut().zip(&other.distances) {
            *count += addition;
        }
        self.extra_bits += other.extra_bits;
    }

    fn remove(&mut self, other: &Self) {
        for (count, &subtraction) in self.literals.iter_mut().zip(&other.literals) {
            *count -= subtraction;
        }
        self.literals[END] = 1;
        for (count, &subtraction) in self.distances.iter_mut().zip(&other.distances) {
            *count -= subtraction;
        }
        self.extra_bits -= other.extra_bits;
    }

    fn encoded_bits(&self, literals: &Huffman, distances: &Huffman) -> usize {
        self.extra_bits
            + literals.encoded_bits(&self.literals)
            + distances.encoded_bits(&self.distances)
    }
}

fn write_tokens(writer: &mut BitWriter, tokens: &[Token], literals: &Huffman, distances: &Huffman) {
    for token in tokens {
        match token {
            Token::Literal(byte) => literals.write_buffered(writer, usize::from(*byte)),
            Token::Match(found) => {
                let length = LENGTHS[usize::from(found.length)];
                let distance = distance_symbol(usize::from(found.distance));
                literals.write_buffered(writer, length.code);
                writer.put_buffered(length.extra, length.width);
                distances.write_buffered(writer, distance.code);
                writer.put_buffered(distance.extra, distance.width);
            }
        }
    }
    literals.write_buffered(writer, END);
    writer.flush_bytes();
}

fn fixed_tables() -> &'static (Huffman, Huffman) {
    static TABLES: OnceLock<(Huffman, Huffman)> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut lengths = vec![8; 288];
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        (
            Huffman::from_lengths(lengths),
            Huffman::from_lengths(vec![5; 32]),
        )
    })
}

const CODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct DynamicBlock {
    literals: Huffman,
    distances: Huffman,
    codes: Huffman,
    lengths: Vec<Symbol>,
    code_count: usize,
    bits: usize,
}

impl DynamicBlock {
    fn new(counts: &Counts, bounded: bool) -> Option<Self> {
        let build = if bounded {
            Huffman::from_counts_bounded
        } else {
            Huffman::from_counts
        };
        let literals = build(trim(&counts.literals, END + 1), 15)?;
        let distances = build(trim(&counts.distances, 1), 15)?;
        let joined: Vec<_> = literals
            .lengths
            .iter()
            .chain(&distances.lengths)
            .copied()
            .collect();
        let lengths = run_length_encode(&joined);
        let (codes, code_count) = code_length_tree(&lengths, bounded)?;
        let bits = 17
            + code_length_bits(&lengths, &codes, code_count)
            + counts.encoded_bits(&literals, &distances);
        Some(Self {
            literals,
            distances,
            codes,
            lengths,
            code_count,
            bits,
        })
    }

    fn refine_header(&mut self) {
        let tree_lengths: Vec<_> = self
            .literals
            .lengths
            .iter()
            .chain(&self.distances.lengths)
            .copied()
            .collect();
        let mut widths: [u8; 19] = self.codes.lengths.as_slice().try_into().unwrap();
        let mut best = self.header_bits();
        for _ in 0..2 {
            let symbols = code_length_path(&tree_lengths, &widths);
            let (codes, used) = code_length_tree(&symbols, true).unwrap();
            let stable = codes.lengths == widths;
            widths.copy_from_slice(&codes.lengths);
            let bits = code_length_bits(&symbols, &codes, used);
            if bits < best {
                self.bits -= best - bits;
                best = bits;
                self.lengths = symbols;
                self.codes = codes;
                self.code_count = used;
            }
            if stable {
                break;
            }
        }
    }

    fn header_bits(&self) -> usize {
        code_length_bits(&self.lengths, &self.codes, self.code_count)
    }

    fn write_header(&self, writer: &mut BitWriter) {
        writer.put_buffered((self.literals.lengths.len() - 257) as u16, 5);
        writer.put_buffered((self.distances.lengths.len() - 1) as u16, 5);
        writer.put_buffered((self.code_count - 4) as u16, 4);
        for &symbol in &CODE_ORDER[..self.code_count] {
            writer.put_buffered(u16::from(self.codes.lengths[symbol]), 3);
        }
        for length in &self.lengths {
            self.codes.write_buffered(writer, length.code);
            writer.put_buffered(length.extra, length.width);
        }
        writer.flush_bytes();
    }
}

fn code_length_bits(symbols: &[Symbol], codes: &Huffman, used: usize) -> usize {
    used * 3
        + symbols
            .iter()
            .map(|s| usize::from(codes.lengths[s.code] + s.width))
            .sum::<usize>()
}

fn code_length_tree(symbols: &[Symbol], bounded: bool) -> Option<(Huffman, usize)> {
    let mut counts = [0; 19];
    for sym in symbols {
        counts[sym.code] += 1;
    }
    if counts.iter().filter(|&&n| n != 0).count() == 1 {
        let extra = usize::from(counts[0] > 0);
        counts[extra] = 1;
    }
    let codes = if bounded {
        Huffman::from_counts_bounded(&counts, 7)?
    } else {
        Huffman::from_counts(&counts, 7)?
    };
    let used = (CODE_ORDER
        .iter()
        .rposition(|&code| codes.lengths[code] != 0)?
        + 1)
    .max(4);
    Some((codes, used))
}

fn code_length_path(lengths: &[u8], prices: &[u8; 19]) -> Vec<Symbol> {
    let mut prior = vec![0usize; lengths.len() + 1];
    let mut orders = vec![(0usize, 1usize); lengths.len()];
    let charge = prices.map(|price| usize::from(if price == 0 { 6 } else { price }));
    let mut run = 0;
    let mut last = 0xff;
    for (at, &value) in lengths.iter().enumerate().rev() {
        if value == last {
            run += 1;
        } else {
            run = 1;
            last = value;
        }
        let mut best = (
            charge[usize::from(value)] + prior[at + 1],
            usize::from(value),
            1,
        );
        let mut consider = |code: usize, minimum: usize, maximum: usize, extra: usize| {
            let cost = charge[code] + extra;
            for len in minimum..=run.min(maximum) {
                let candidate = (cost + prior[at + len], code, len);
                if candidate.0 < best.0 {
                    best = candidate;
                }
            }
        };
        if at != 0 && value == lengths[at - 1] {
            consider(16, 3, 6, 2);
        }
        if value == 0 {
            consider(17, 3, 10, 3);
            consider(18, 11, 138, 7);
        }
        prior[at] = best.0;
        orders[at] = (best.1, best.2);
    }
    let mut at = 0;
    let mut symbols = Vec::new();
    while at < lengths.len() {
        let (code, len) = orders[at];
        let (width, base) = match code {
            16 => (2, 3),
            17 => (3, 3),
            18 => (7, 11),
            _ => (0, 1),
        };
        symbols.push(Symbol {
            code,
            extra: (len - base) as u16,
            width,
        });
        at += len;
    }
    symbols
}

fn trim(counts: &[u32], minimum: usize) -> &[u32] {
    let used = counts
        .iter()
        .rposition(|&count| count != 0)
        .map_or(0, |index| index + 1);
    &counts[..used.max(minimum)]
}

fn run_length_encode(mut lengths: &[u8]) -> Vec<Symbol> {
    let mut stream = Vec::new();
    while let Some((&length, _)) = lengths.split_first() {
        let mut run = lengths.iter().take_while(|&&next| next == length).count();
        lengths = &lengths[run..];
        if length == 0 {
            while run >= 11 {
                let repeat = run.min(138);
                stream.push(Symbol {
                    code: 18,
                    extra: (repeat - 11) as u16,
                    width: 7,
                });
                run -= repeat;
            }
            if run >= 3 {
                stream.push(Symbol {
                    code: 17,
                    extra: (run - 3) as u16,
                    width: 3,
                });
                run = 0;
            }
        } else {
            stream.push(Symbol {
                code: usize::from(length),
                extra: 0,
                width: 0,
            });
            run -= 1;
            while run >= 3 {
                let repeat = run.min(6);
                stream.push(Symbol {
                    code: 16,
                    extra: (repeat - 3) as u16,
                    width: 2,
                });
                run -= repeat;
            }
        }
        stream.extend((0..run).map(|_| Symbol {
            code: usize::from(length),
            extra: 0,
            width: 0,
        }));
    }
    stream
}

#[cfg(test)]
mod tests {
    use super::{compress, compress_fixed_blocks, compress_raw, BLOCK_SIZE};
    use libdeflater::Decompressor;

    #[test]
    fn chooses_block_types_and_roundtrips() {
        let mut state = 0x1234_5678u32;
        let random: Vec<u8> = (0..BLOCK_SIZE + 1024)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let repeated = vec![0; BLOCK_SIZE + 1024];

        for (source, block_type) in [
            (b"".as_slice(), 1),
            (b"abc".as_slice(), 1),
            (random.as_slice(), 0),
            (repeated.as_slice(), 2),
        ] {
            let encoded = compress(source);
            assert_eq!((encoded[2] >> 1) & 0b11, block_type);
            if source.len() <= BLOCK_SIZE {
                assert_eq!(encoded[2] & 1, 1);
            }

            let mut decoded = vec![0; source.len() + 1];
            let size = Decompressor::new()
                .zlib_decompress(&encoded, &mut decoded)
                .unwrap();
            assert_eq!(&decoded[..size], source);

            let raw = compress_raw(source);
            assert_eq!(raw, encoded[2..encoded.len() - 4]);
            let size = Decompressor::new()
                .deflate_decompress(&raw, &mut decoded)
                .unwrap();
            assert_eq!(&decoded[..size], source);
        }
    }

    #[test]
    fn joins_compressed_blocks_beyond_the_stored_block_limit() {
        let source = vec![0; BLOCK_SIZE * 3 + 50];
        let encoded = compress(&source);
        assert_eq!(encoded[2] & 0b111, 0b101);
        assert!(encoded.len() < compress_fixed_blocks(&source).len());
        let mut decoded = vec![0; source.len()];
        assert_eq!(
            Decompressor::new().zlib_decompress(&encoded, &mut decoded),
            Ok(source.len())
        );
        assert_eq!(decoded, source);
    }
}
