//! Zlib and DEFLATE decoding for PNG IDAT streams (RFC 1950 and RFC 1951).

use std::fmt;
use std::sync::OnceLock;

const MAX_CODE_WIDTH: u8 = 15;
const QUICK_WIDTH: u8 = 9;
const END_OF_BLOCK: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InflateError {
    InvalidHeader,
    Truncated,
    InvalidBlock,
    InvalidHuffman,
    InvalidReference,
    OutputLength,
    Allocation,
    TrailingData,
    Checksum,
}

impl fmt::Display for InflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidHeader => "invalid zlib header",
            Self::Truncated => "truncated DEFLATE stream",
            Self::InvalidBlock => "invalid DEFLATE block",
            Self::InvalidHuffman => "invalid DEFLATE Huffman code",
            Self::InvalidReference => "invalid DEFLATE backreference",
            Self::OutputLength => "unexpected inflated data length",
            Self::Allocation => "could not allocate inflated data buffer",
            Self::TrailingData => "trailing data after DEFLATE stream",
            Self::Checksum => "zlib Adler-32 checksum mismatch",
        })
    }
}

impl std::error::Error for InflateError {}

pub fn decompress(input: &[u8], expected_len: usize) -> Result<Vec<u8>, InflateError> {
    decode_zlib(input, expected_len, true)
}

/// Reads one zlib stream with a hard output limit when its expanded length is unknown.
pub fn decompress_bounded(input: &[u8], limit: usize) -> Result<Vec<u8>, InflateError> {
    decode_zlib(input, limit, false)
}

fn decode_zlib(input: &[u8], limit: usize, exact_length: bool) -> Result<Vec<u8>, InflateError> {
    if input.len() < 6 {
        return Err(InflateError::Truncated);
    }
    let [method, flags] = [input[0], input[1]];
    let window_code = method >> 4;
    if method & 0x0f != 8
        || window_code > 7
        || flags & 0x20 != 0
        || u16::from_be_bytes([method, flags]) % 31 != 0
    {
        return Err(InflateError::InvalidHeader);
    }
    let window = 1 << (window_code + 8);
    let (payload, trailer) = input[2..].split_at(input.len() - 6);
    // Cap upfront allocation before decoding any DEFLATE bits so a tiny corrupt header declaring
    // a huge dimension cannot force a multi-hundred-MiB allocation before failing on bit 0.
    let capacity = input
        .len()
        .saturating_mul(if exact_length { 4 } else { 2 })
        .min(limit)
        .min(1 << 20);
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|_| InflateError::Allocation)?;
    let consumed = inflate(payload, &mut output, limit, window)?;
    if consumed != payload.len() {
        return Err(InflateError::TrailingData);
    }
    if exact_length && output.len() != limit {
        return Err(InflateError::OutputLength);
    }
    if adler32(&output).to_be_bytes() != trailer {
        return Err(InflateError::Checksum);
    }
    Ok(output)
}

/// Inflates one raw DEFLATE stream with a hard output limit. Returns the number
/// of whole input bytes it occupied, including padding in the final byte.
pub fn decompress_raw(input: &[u8], limit: usize) -> Result<(Vec<u8>, usize), InflateError> {
    let mut output = Vec::new();
    let initial_capacity = input.len().saturating_mul(2).min(limit).min(1 << 20);
    output
        .try_reserve_exact(initial_capacity)
        .map_err(|_| InflateError::Allocation)?;
    let consumed = inflate(input, &mut output, limit, 32_768)?;
    Ok((output, consumed))
}

fn inflate(
    input: &[u8],
    output: &mut Vec<u8>,
    limit: usize,
    window: usize,
) -> Result<usize, InflateError> {
    let mut bits = BitReader::new(input);
    loop {
        let last = bits.read(1)? != 0;
        match bits.read(2)? {
            0 => read_stored(&mut bits, output, limit)?,
            1 => {
                let (literals, distances) = fixed_tables();
                read_compressed(&mut bits, output, limit, window, literals, distances)?;
            }
            2 => {
                let (literals, distances) = dynamic_tables(&mut bits)?;
                read_compressed(&mut bits, output, limit, window, &literals, &distances)?;
            }
            _ => return Err(InflateError::InvalidBlock),
        }
        if last {
            break;
        }
    }

    bits.align();
    Ok(input.len() - bits.input.len() - usize::from(bits.available / 8))
}

struct BitReader<'a> {
    input: &'a [u8],
    buffered: u32,
    available: u8,
}

impl<'a> BitReader<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            buffered: 0,
            available: 0,
        }
    }

    fn fill(&mut self, width: u8) -> bool {
        while self.available < width {
            let Some((&byte, rest)) = self.input.split_first() else {
                return false;
            };
            self.buffered |= u32::from(byte) << self.available;
            self.input = rest;
            self.available += 8;
        }
        true
    }

    fn advance(&mut self, width: u8) {
        self.buffered >>= width;
        self.available -= width;
    }

    fn read(&mut self, width: u8) -> Result<u16, InflateError> {
        if !self.fill(width) {
            return Err(InflateError::Truncated);
        }
        let value = self.buffered & ((1 << width) - 1);
        self.advance(width);
        Ok(value as u16)
    }

    fn align(&mut self) {
        self.advance(self.available % 8);
    }
}

fn read_stored(
    bits: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    expected_len: usize,
) -> Result<(), InflateError> {
    bits.align();
    let length = bits.read(16)?;
    if bits.read(16)? != !length {
        return Err(InflateError::InvalidBlock);
    }
    let length = usize::from(length);
    if length > expected_len - output.len() {
        return Err(InflateError::OutputLength);
    }
    // Both 16-bit fields consumed any bytes prefetched from the previous block.
    let (bytes, rest) = bits
        .input
        .split_at_checked(length)
        .ok_or(InflateError::Truncated)?;
    bits.input = rest;
    output.extend_from_slice(bytes);
    Ok(())
}

#[derive(Clone, Copy)]
enum Alphabet {
    CodeLength,
    Literal,
    Distance,
}

struct Huffman {
    quick: [u16; 1 << QUICK_WIDTH],
    counts: [u16; 16],
    starts: [u16; 16],
    offsets: [u16; 16],
    symbols: [u16; 288],
    max_width: u8,
}

impl Huffman {
    fn new(lengths: &[u8], alphabet: Alphabet) -> Result<Self, InflateError> {
        let mut counts = [0u16; 16];
        let mut max_width = 0;
        for &width in lengths {
            if width > MAX_CODE_WIDTH {
                return Err(InflateError::InvalidHuffman);
            }
            if width != 0 {
                counts[usize::from(width)] += 1;
                max_width = max_width.max(width);
            }
        }

        let mut unassigned = 1i32;
        let mut starts = [0u16; 16];
        let mut offsets = [0u16; 16];
        for width in 1..=usize::from(max_width) {
            unassigned = unassigned * 2 - i32::from(counts[width]);
            if unassigned < 0 {
                return Err(InflateError::InvalidHuffman);
            }
            starts[width] = (starts[width - 1] + counts[width - 1]) << 1;
            offsets[width] = offsets[width - 1] + counts[width - 1];
        }
        let allowed_incomplete = match alphabet {
            Alphabet::CodeLength => false,
            Alphabet::Literal => max_width == 1 && counts[1] == 1,
            Alphabet::Distance => max_width <= 1,
        };
        if unassigned != 0 && !allowed_incomplete {
            return Err(InflateError::InvalidHuffman);
        }

        let mut next = offsets;
        let mut symbols = [0; 288];
        let mut quick = [0; 1 << QUICK_WIDTH];
        for (symbol, &width) in lengths.iter().enumerate() {
            if width == 0 {
                continue;
            }
            let index = usize::from(width);
            symbols[usize::from(next[index])] = symbol as u16;
            if width <= QUICK_WIDTH {
                let code = starts[index] + next[index] - offsets[index];
                let prefix = usize::from(code.reverse_bits() >> (16 - width));
                let entry = (u16::from(width) << QUICK_WIDTH) | symbol as u16;
                for slot in quick[prefix..].iter_mut().step_by(1 << width) {
                    *slot = entry;
                }
            }
            next[index] += 1;
        }

        Ok(Self {
            quick,
            counts,
            starts,
            offsets,
            symbols,
            max_width,
        })
    }

    fn read(&self, bits: &mut BitReader<'_>) -> Result<usize, InflateError> {
        const MASK: u16 = (1 << QUICK_WIDTH) - 1;
        if bits.fill(QUICK_WIDTH) {
            let entry = self.quick[usize::from(bits.buffered as u16 & MASK)];
            if entry != 0 {
                bits.advance((entry >> QUICK_WIDTH) as u8);
                return Ok(usize::from(entry & MASK));
            }
        }

        let mut code = 0u16;
        for width in 1..=usize::from(self.max_width) {
            code = (code << 1) | bits.read(1)?;
            if let Some(offset) = code.checked_sub(self.starts[width]) {
                if offset < self.counts[width] {
                    return Ok(usize::from(
                        self.symbols[usize::from(self.offsets[width] + offset)],
                    ));
                }
            }
        }
        Err(InflateError::InvalidHuffman)
    }
}

fn fixed_tables() -> &'static (Huffman, Huffman) {
    static TABLES: OnceLock<(Huffman, Huffman)> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut lengths = [8; 288];
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        (
            Huffman::new(&lengths, Alphabet::Literal).expect("fixed literal codes are valid"),
            Huffman::new(&[5; 32], Alphabet::Distance).expect("fixed distance codes are valid"),
        )
    })
}

fn dynamic_tables(bits: &mut BitReader<'_>) -> Result<(Huffman, Huffman), InflateError> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let literal_count = usize::from(bits.read(5)?) + 257;
    let distance_count = usize::from(bits.read(5)?) + 1;
    let code_count = usize::from(bits.read(4)?) + 4;
    if literal_count > 286 {
        return Err(InflateError::InvalidHuffman);
    }
    let mut widths = [0u8; 19];
    for &symbol in &ORDER[..code_count] {
        widths[symbol] = bits.read(3)? as u8;
    }
    let codes = Huffman::new(&widths, Alphabet::CodeLength)?;

    let mut lengths = [0u8; 286 + 32];
    let lengths = &mut lengths[..literal_count + distance_count];
    let mut position = 0;
    while position < lengths.len() {
        let (value, repeat) = match codes.read(bits)? {
            width @ 0..=15 => (width as u8, 1),
            16 if position != 0 => (lengths[position - 1], usize::from(bits.read(2)?) + 3),
            17 => (0, usize::from(bits.read(3)?) + 3),
            18 => (0, usize::from(bits.read(7)?) + 11),
            _ => return Err(InflateError::InvalidHuffman),
        };
        let end = position + repeat;
        lengths
            .get_mut(position..end)
            .ok_or(InflateError::InvalidHuffman)?
            .fill(value);
        position = end;
    }
    if lengths[END_OF_BLOCK] == 0 {
        return Err(InflateError::InvalidHuffman);
    }
    let (literal_lengths, distance_lengths) = lengths.split_at(literal_count);
    Ok((
        Huffman::new(literal_lengths, Alphabet::Literal)?,
        Huffman::new(distance_lengths, Alphabet::Distance)?,
    ))
}

fn read_compressed(
    bits: &mut BitReader<'_>,
    output: &mut Vec<u8>,
    expected_len: usize,
    window: usize,
    literals: &Huffman,
    distances: &Huffman,
) -> Result<(), InflateError> {
    const LENGTH_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LENGTH_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    loop {
        match literals.read(bits)? {
            literal @ 0..=255 => {
                if output.len() == expected_len {
                    return Err(InflateError::OutputLength);
                }
                output.push(literal as u8);
            }
            END_OF_BLOCK => return Ok(()),
            code @ 257..=285 => {
                let index = code - 257;
                let length = usize::from(LENGTH_BASE[index] + bits.read(LENGTH_EXTRA[index])?);
                let distance = read_distance(bits, distances)?;
                if distance > window || distance > output.len() {
                    return Err(InflateError::InvalidReference);
                }
                if length > expected_len - output.len() {
                    return Err(InflateError::OutputLength);
                }
                copy_reference(output, distance, length);
            }
            _ => return Err(InflateError::InvalidHuffman),
        }
    }
}

fn read_distance(bits: &mut BitReader<'_>, distances: &Huffman) -> Result<usize, InflateError> {
    let code = distances.read(bits)?;
    match code {
        0..=3 => Ok(code + 1),
        4..=29 => {
            let width = (code / 2 - 1) as u8;
            let base = ((2 + (code & 1)) << width) + 1;
            Ok(base + usize::from(bits.read(width)?))
        }
        _ => Err(InflateError::InvalidReference),
    }
}

fn copy_reference(output: &mut Vec<u8>, distance: usize, length: usize) {
    let start = output.len() - distance;
    let mut remaining = length;
    while remaining != 0 {
        let count = (output.len() - start).min(remaining);
        output.extend_from_within(start..start + count);
        remaining -= count;
    }
}

fn adler32(input: &[u8]) -> u32 {
    const MODULUS: u32 = 65_521;
    let (mut a, mut b) = (1, 0);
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

#[cfg(test)]
mod tests {
    use super::{decompress, decompress_raw, InflateError};

    // Generated with Python zlib using level 0, Z_FIXED, and the default strategy.
    const STORED: &[u8] = &[
        0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, 0x61, 0x62, 0x63, 0x02, 0x4d, 0x01, 0x27,
    ];
    const FIXED: &[u8] = &[
        0x78, 0x01, 0x4b, 0x4c, 0x4a, 0x06, 0x00, 0x02, 0x4d, 0x01, 0x27,
    ];
    const DYNAMIC: &[u8] = &[
        0x78, 0x9c, 0xed, 0xc1, 0x01, 0x0d, 0x00, 0x00, 0x00, 0xc2, 0xa0, 0xf7, 0x4f, 0x6d, 0x0e,
        0x37, 0xa0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0xdf, 0x00, 0x27,
        0x10, 0x00, 0x01,
    ];

    #[test]
    fn decodes_independent_stored_fixed_and_dynamic_blocks() {
        assert_eq!(decompress(STORED, 3).unwrap(), b"abc");
        assert_eq!(decompress(FIXED, 3).unwrap(), b"abc");
        assert_eq!(decompress(DYNAMIC, 10_000).unwrap(), vec![0; 10_000]);
    }

    #[test]
    fn raw_stream_stops_before_the_wrapper_trailer() {
        for (stream, expected) in [
            (STORED, b"abc".to_vec()),
            (FIXED, b"abc".to_vec()),
            (DYNAMIC, vec![0; 10_000]),
        ] {
            let (output, consumed) = decompress_raw(&stream[2..], expected.len()).unwrap();
            assert_eq!(output, expected);
            assert_eq!(consumed, stream.len() - 6);
        }
    }

    #[test]
    fn rejects_size_checksum_and_trailing_data() {
        assert_eq!(decompress(FIXED, 2), Err(InflateError::OutputLength));
        assert_eq!(decompress(FIXED, 4), Err(InflateError::OutputLength));
        assert_eq!(decompress(STORED, 2), Err(InflateError::OutputLength));
        assert_eq!(decompress(DYNAMIC, 9_999), Err(InflateError::OutputLength));

        let mut damaged = FIXED.to_vec();
        damaged[FIXED.len() - 1] ^= 1;
        assert_eq!(decompress(&damaged, 3), Err(InflateError::Checksum));

        let mut extra = FIXED.to_vec();
        extra.insert(FIXED.len() - 4, 0);
        assert_eq!(decompress(&extra, 3), Err(InflateError::TrailingData));
    }

    #[test]
    fn rejects_truncation_reserved_blocks_and_early_references() {
        for stream in [STORED, FIXED, DYNAMIC] {
            for length in 0..stream.len() {
                assert!(decompress(&stream[..length], 3).is_err());
            }
        }
        let reserved = [0x78, 0x01, 0x07, 0, 0, 0, 1];
        assert_eq!(decompress(&reserved, 0), Err(InflateError::InvalidBlock));

        // Fixed length code 257 and distance code 0 refer back before any literal.
        let early_reference = [0x78, 0x01, 0x03, 0x02, 0x00, 0, 0, 0, 1];
        assert_eq!(
            decompress(&early_reference, 3),
            Err(InflateError::InvalidReference)
        );
    }
}
