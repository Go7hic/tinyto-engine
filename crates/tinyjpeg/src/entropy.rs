//! Image-specific canonical Huffman tables and JPEG bit writer.

use std::{cmp::Reverse, collections::BinaryHeap};

pub(super) struct Table {
    counts: [u8; 16],
    symbols: Vec<u8>,
    pub(super) codes: [(u16, u8); 256],
}

impl Table {
    pub(super) fn symbols(&self) -> &[u8] {
        &self.symbols
    }

    pub(super) fn build(frequencies: &[u32; 256]) -> Self {
        const DUMMY: usize = 256;
        let mut symbols: Vec<_> = frequencies
            .iter()
            .enumerate()
            .filter_map(|(symbol, &count)| (count != 0).then_some(symbol as u8))
            .collect();
        let mut leaves = Vec::with_capacity(symbols.len() + 1);
        leaves.extend(symbols.iter().map(|&symbol| {
            let symbol = usize::from(symbol);
            Reverse((frequencies[symbol], Reverse(symbol), symbol))
        }));
        leaves.push(Reverse((1, Reverse(DUMMY), DUMMY)));
        let mut heap = BinaryHeap::from(leaves);
        let mut parent = [u16::MAX; DUMMY * 2 + 1];
        let mut next = DUMMY + 1;
        while heap.len() > 1 {
            let Reverse((a, Reverse(a_max), left)) = heap.pop().unwrap();
            let Reverse((b, Reverse(b_max), right)) = heap.pop().unwrap();
            parent[left] = next as u16;
            parent[right] = next as u16;
            heap.push(Reverse((a + b, Reverse(a_max.max(b_max)), next)));
            next += 1;
        }
        let mut counts = [0usize; DUMMY + 1];
        let mut deepest = 0;
        for symbol in symbols.iter().map(|&s| s as usize).chain([DUMMY]) {
            let mut length = 0;
            let mut node = symbol;
            while parent[node] != u16::MAX {
                node = usize::from(parent[node]);
                length += 1;
            }
            counts[length] += 1;
            deepest = deepest.max(length);
        }
        // Annex K.2. Pair the deepest leaves and move one shorter leaf down
        // to keep a complete prefix tree while limiting codes to 16 bits.
        for length in (17..=deepest).rev() {
            while counts[length] != 0 {
                let shorter = (1..length - 1).rev().find(|&i| counts[i] != 0).unwrap();
                counts[length] -= 2;
                counts[length - 1] += 1;
                counts[shorter + 1] += 2;
                counts[shorter] -= 1;
            }
        }
        let longest = (1..=16).rev().find(|&length| counts[length] != 0).unwrap();
        counts[longest] -= 1; // reserve the all-ones code for padding
        let counts: [u8; 16] = std::array::from_fn(|i| counts[i + 1] as u8);
        symbols.sort_unstable_by_key(|&symbol| (Reverse(frequencies[symbol as usize]), symbol));
        let mut codes = [(0, 0); 256];
        let mut next = 0u32;
        let mut sorted = symbols.iter();
        for (length, &count) in (1..=16u8).zip(&counts) {
            for _ in 0..count {
                let &symbol = sorted.next().unwrap();
                codes[symbol as usize] = (next as u16, length);
                next += 1;
            }
            next <<= 1;
        }
        debug_assert!(sorted.next().is_none());
        Self {
            counts,
            symbols,
            codes,
        }
    }

    pub(super) fn append(&self, output: &mut Vec<u8>, id: u8) {
        output.push(id);
        output.extend_from_slice(&self.counts);
        output.extend_from_slice(&self.symbols);
    }

    pub(super) fn coded_bits(
        &self,
        frequencies: &[u32; 256],
        extra_width: impl Fn(u8) -> u8,
    ) -> (usize, usize) {
        let mut events = 0;
        let mut bits = 0;
        for &symbol in &self.symbols {
            let frequency = frequencies[symbol as usize] as usize;
            let width = self.codes[symbol as usize].1 + extra_width(symbol);
            events += frequency;
            bits += frequency * usize::from(width);
        }
        (events, bits)
    }
}

pub(super) struct Bits<'a> {
    output: &'a mut Vec<u8>,
    pending: u64,
    width: u8,
}

impl<'a> Bits<'a> {
    pub(super) fn new(output: &'a mut Vec<u8>) -> Self {
        Self {
            output,
            pending: 0,
            width: 0,
        }
    }

    pub(super) fn write(&mut self, value: u16, width: u8) {
        self.write_bits(u32::from(value), width);
    }

    pub(super) fn write_bits(&mut self, value: u32, width: u8) {
        debug_assert!(width <= 32);
        self.pending = (self.pending << width) | u64::from(value);
        self.width += width;
        if self.width >= 32 {
            self.width -= 32;
            let word = (self.pending >> self.width) as u32;
            let bytes = word.to_be_bytes();
            if bytes.contains(&0xff) {
                for byte in bytes {
                    self.write_byte(byte);
                }
            } else {
                self.output.extend_from_slice(&bytes);
            }
        }
    }

    fn write_byte(&mut self, byte: u8) {
        self.output.push(byte);
        if byte == 0xff {
            self.output.push(0);
        }
    }

    pub(super) fn finish(mut self) {
        let remainder = self.width % 8;
        if remainder != 0 {
            let padding = 8 - remainder;
            self.write((1 << padding) - 1, padding);
        }
        while self.width != 0 {
            self.width -= 8;
            self.write_byte((self.pending >> self.width) as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_word_and_tail_with_jpeg_stuffing() {
        let mut output = Vec::new();
        let mut bits = Bits::new(&mut output);
        bits.write_bits(0xff00_aaff, 32);
        bits.write_bits(0b1101, 4);
        bits.write_bits(0b101011, 6);
        bits.finish();
        assert_eq!(output, [0xff, 0, 0, 0xaa, 0xff, 0, 0xda, 0xff, 0]);
    }

    #[test]
    fn caps_skewed_huffman_tables_and_reserves_the_padding_code() {
        let mut counts = [0u32; 256];
        let (mut a, mut b) = (1, 1);
        for count in &mut counts[..24] {
            *count = a;
            (a, b) = (b, a + b);
        }
        let table = Table::build(&counts);
        assert_eq!(table.symbols.len(), 24);
        assert_eq!(table.codes.iter().map(|code| code.1).max(), Some(16));
        for (index, &(code, width)) in table.codes[..24].iter().enumerate() {
            assert_ne!(width, 0);
            assert_ne!(u32::from(code), (1u32 << width) - 1);
            for &(other, other_width) in &table.codes[..index] {
                let (short, long) = if width <= other_width {
                    ((code, width), (other, other_width))
                } else {
                    ((other, other_width), (code, width))
                };
                assert_ne!(short.0, long.0 >> (long.1 - short.1));
            }
        }
    }
}
