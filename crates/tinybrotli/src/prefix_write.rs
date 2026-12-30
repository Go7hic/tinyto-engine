//! Writing the same canonical prefix representation the decoder reads.

use super::{
    bits::Writer,
    prefix::{canonical, LENGTH_CODES, LENGTH_ORDER},
};
use tinyimg_entropy::{byte_code_lengths, prefix_code_lengths};

pub(super) struct Codebook {
    widths: Vec<u8>,
    codes: Vec<(u16, u8)>,
}

impl Codebook {
    pub(super) fn new(counts: &[u32], limit: u8) -> Self {
        let widths = prefix_code_lengths(counts, limit).unwrap();
        Self::from_widths(widths)
    }

    pub(super) fn from_byte_counts(counts: &[u32; 256], limit: u8) -> Self {
        let widths = byte_code_lengths(counts, limit).unwrap();
        Self::from_widths(widths.to_vec())
    }

    /// Build a Huffman codebook with Brotli-style RLE count smoothing, keeping the smoothed
    /// tree only when its exact serialized cost (`header + data`) is strictly smaller.
    pub(super) fn new_rle_opt(counts: &[u32], limit: u8) -> Self {
        let orig_widths = prefix_code_lengths(counts, limit).unwrap();
        let orig_cost = exact_cost_from_widths(&orig_widths, counts);
        let mut smoothed = counts.to_vec();
        if optimize_counts_for_rle(&mut smoothed) {
            if let Some(opt_widths) = prefix_code_lengths(&smoothed, limit) {
                if exact_cost_from_widths(&opt_widths, counts) < orig_cost {
                    return Self::from_widths(opt_widths);
                }
            }
        }
        Self::from_widths(orig_widths)
    }

    /// Byte-alphabet version of `new_rle_opt`.
    pub(super) fn from_byte_counts_rle_opt(counts: &[u32; 256], limit: u8) -> Self {
        let orig_widths = byte_code_lengths(counts, limit).unwrap();
        let orig_cost = exact_cost_from_widths(&orig_widths, counts);
        let mut smoothed = *counts;
        if optimize_counts_for_rle(&mut smoothed) {
            if let Some(opt_widths) = byte_code_lengths(&smoothed, limit) {
                if exact_cost_from_widths(&opt_widths, counts) < orig_cost {
                    return Self::from_widths(opt_widths.to_vec());
                }
            }
        }
        Self::from_widths(orig_widths.to_vec())
    }

    #[inline(always)]
    pub(super) fn widths(&self) -> &[u8] {
        &self.widths
    }

    fn from_widths(widths: Vec<u8>) -> Self {
        let mut codes = canonical(&widths);
        if widths.iter().filter(|&&width| width != 0).count() == 1 {
            codes.fill((0, 0));
        } else {
            for (bits, width) in &mut codes {
                if *width != 0 {
                    *bits = bits.reverse_bits() >> (16 - *width);
                }
            }
        }
        Self { widths, codes }
    }

    #[inline(always)]
    pub(super) fn put(&self, bits: &mut Writer, symbol: usize) {
        let (code, width) = self.codes[symbol];
        bits.put(u32::from(code), width);
    }

    pub(super) fn data_size(&self, counts: &[u32]) -> usize {
        self.codes
            .iter()
            .zip(counts)
            .map(|((_, width), &count)| usize::from(*width) * count as usize)
            .sum()
    }

    pub(super) fn write(&self, bits: &mut Writer) {
        let mut symbols: Vec<_> = self
            .widths
            .iter()
            .enumerate()
            .filter(|&(_, &width)| width != 0)
            .map(|(symbol, &width)| (width, symbol))
            .collect();
        if symbols.len() <= 4 {
            let width = (self.widths.len() - 1).ilog2() as u8 + 1;
            bits.put(1, 2);
            bits.put((symbols.len() - 1) as u32, 2);
            symbols.sort_unstable();
            for &(_, symbol) in &symbols {
                bits.put(symbol as u32, width);
            }
            if symbols.len() == 4 {
                bits.put(u32::from(symbols[0].0 == 1), 1);
            }
            return;
        }
        self.write_complex(bits);
    }

    fn write_complex(&self, bits: &mut Writer) {
        let end = self.widths.iter().rposition(|&width| width != 0).unwrap() + 1;
        let lengths = &self.widths[..end];
        let mut tokens = Vec::with_capacity(end);
        let mut at = 0;
        let mut last_width = 8;
        let mut frequencies = [0u32; 18];
        while at < end {
            let value = lengths[at];
            let mut run = lengths[at..]
                .iter()
                .take_while(|&&width| width == value)
                .count();
            at += run;
            if value != 0 && value != last_width {
                tokens.push((value, 0, 0));
                last_width = value;
                run -= 1;
            }
            if run < 3 {
                tokens.extend(std::iter::repeat_n((value, 0, 0), run));
            } else {
                let symbol = if value == 0 { 17 } else { 16 };
                let width = symbol - 14;
                let mask = (1usize << width) - 1;
                let start = tokens.len();
                while run - 3 > mask {
                    tokens.push((symbol, ((run - 3) & mask) as u32, width));
                    run = ((run - 3) >> width) + 2;
                }
                tokens.push((symbol, (run - 3) as u32, width));
                tokens[start..].reverse();
            }
        }
        for (symbol, _, _) in &tokens {
            frequencies[usize::from(*symbol)] += 1;
        }

        let lengths = Self::new(&frequencies, 5);
        let active = frequencies.iter().filter(|&&count| count != 0).count();
        let first = LENGTH_ORDER
            .iter()
            .position(|&s| lengths.widths[s] != 0)
            .unwrap();
        let skip = match first {
            0..=1 => 0,
            2 => 2,
            _ => 3,
        };
        let last = if active == 1 {
            17
        } else {
            LENGTH_ORDER
                .iter()
                .rposition(|&s| lengths.widths[s] != 0)
                .unwrap()
        };
        bits.put(skip as u32, 2);
        for &symbol in &LENGTH_ORDER[skip..=last] {
            let width = lengths.widths[symbol];
            let (code, length) = LENGTH_CODES[usize::from(width)];
            bits.put(code, length);
        }
        for (symbol, extra, width) in tokens {
            lengths.put(bits, usize::from(symbol));
            bits.put(extra, width);
        }
    }
}

/// Exact serialized bit cost (tree description + coded symbol bits) without building
/// canonical codes or writing a bitstream.
pub(super) fn exact_byte_tree_cost(counts: &[u32; 256], limit: u8) -> usize {
    let widths = byte_code_lengths(counts, limit).unwrap();
    exact_cost_from_widths(&widths, counts)
}

/// Exact serialized bit cost (tree description + coded symbol bits) for an arbitrary alphabet.
pub(super) fn exact_tree_cost(counts: &[u32], limit: u8) -> usize {
    let widths = prefix_code_lengths(counts, limit).unwrap();
    exact_cost_from_widths(&widths, counts)
}

fn exact_cost_from_widths(widths: &[u8], counts: &[u32]) -> usize {
    let mut nonzero = 0usize;
    let mut last_nonzero = 0usize;
    let mut data_bits = 0usize;
    for (i, (&w, &c)) in widths.iter().zip(counts).enumerate() {
        if w != 0 {
            nonzero += 1;
            last_nonzero = i;
            data_bits += usize::from(w) * c as usize;
        }
    }
    if nonzero == 1 {
        data_bits = 0;
    }
    let header_bits = if nonzero <= 4 {
        let sym_width = (widths.len() - 1).ilog2() as usize + 1;
        4 + nonzero * sym_width + usize::from(nonzero == 4)
    } else {
        complex_header_bits(&widths[..=last_nonzero])
    };
    header_bits + data_bits
}

fn complex_header_bits(lengths: &[u8]) -> usize {
    let end = lengths.len();
    let mut at = 0;
    let mut last_width = 8u8;
    let mut frequencies = [0u32; 18];
    let mut extra_bits = 0usize;
    while at < end {
        let value = lengths[at];
        let mut run = 1usize;
        while at + run < end && lengths[at + run] == value {
            run += 1;
        }
        at += run;
        if value != 0 && value != last_width {
            frequencies[usize::from(value)] += 1;
            last_width = value;
            run -= 1;
        }
        if run < 3 {
            frequencies[usize::from(value)] += run as u32;
        } else {
            let symbol = if value == 0 { 17usize } else { 16usize };
            let width = symbol - 14;
            let mask = (1usize << width) - 1;
            let mut n_tokens = 1usize;
            while run - 3 > mask {
                n_tokens += 1;
                run = ((run - 3) >> width) + 2;
            }
            frequencies[symbol] += n_tokens as u32;
            extra_bits += n_tokens * width;
        }
    }

    let len_widths = prefix_code_lengths(&frequencies, 5).unwrap();
    let active = frequencies.iter().filter(|&&count| count != 0).count();
    let first = LENGTH_ORDER
        .iter()
        .position(|&s| len_widths[s] != 0)
        .unwrap();
    let skip = match first {
        0..=1 => 0,
        2 => 2,
        _ => 3,
    };
    let last = if active == 1 {
        17
    } else {
        LENGTH_ORDER
            .iter()
            .rposition(|&s| len_widths[s] != 0)
            .unwrap()
    };
    let mut bits = 2usize;
    for &symbol in &LENGTH_ORDER[skip..=last] {
        bits += usize::from(LENGTH_CODES[usize::from(len_widths[symbol])].1);
    }
    if active > 1 {
        for (&freq, &w) in frequencies.iter().zip(&len_widths) {
            bits += freq as usize * usize::from(w);
        }
    }
    bits + extra_bits
}

/// Smooth runs of similar non-zero frequencies (and tiny zero gaps) to encourage longer RLE
/// runs in the Brotli code-length header (inspired by Brotli's `OptimizeHuffmanCountsForRle`).
/// Returns `true` if any count was modified.
fn optimize_counts_for_rle(counts: &mut [u32]) -> bool {
    let mut len = counts.len();
    while len > 0 && counts[len - 1] == 0 {
        len -= 1;
    }
    if len < 8 {
        return false;
    }
    // Only beneficial when symbol frequencies are modest-to-medium relative to header cost.
    let mut good_for_rle = vec![false; len];
    let mut symbol = counts[0];
    let mut stride = 0usize;
    for i in 0..=len {
        if i == len || counts[i] != symbol {
            if (symbol == 0 && stride >= 5) || (symbol != 0 && stride >= 7) {
                for g in &mut good_for_rle[i - stride..i] {
                    *g = true;
                }
            }
            stride = 1;
            if i != len {
                symbol = counts[i];
            }
        } else {
            stride += 1;
        }
    }

    let mut changed = false;
    let mut stride = 0usize;
    let mut limit =
        256u64 * (u64::from(counts[0]) + u64::from(counts[1]) + u64::from(counts[2])) / 3 + 420;
    let mut sum = 0u64;
    for i in 0..=len {
        if i == len
            || good_for_rle[i]
            || (counts[i] != 0 && (u64::from(counts[i]) * 256).abs_diff(limit) >= 1200)
            || (counts[i] == 0 && limit >= 1200)
        {
            if stride >= 4 || (stride >= 3 && sum == 0) {
                let mut count = (sum + (stride as u64) / 2) / (stride as u64);
                if count < 1 && sum > 0 {
                    count = 1;
                }
                if sum == 0 {
                    count = 0;
                }
                let c32 = count.min(u32::MAX as u64) as u32;
                for c in &mut counts[i - stride..i] {
                    if *c != c32 {
                        *c = c32;
                        changed = true;
                    }
                }
            }
            stride = 0;
            sum = 0;
            if i < len.saturating_sub(2) {
                limit = 256u64
                    * (u64::from(counts[i]) + u64::from(counts[i + 1]) + u64::from(counts[i + 2]))
                    / 3
                    + 420;
            } else if i < len {
                limit = 256u64 * u64::from(counts[i]);
            } else {
                limit = 0;
            }
        }
        if i < len {
            stride += 1;
            sum += u64::from(counts[i]);
            if stride >= 4 {
                limit = (256u64 * sum + (stride as u64) / 2) / (stride as u64);
            }
            if stride == 4 {
                limit = limit.saturating_add(120);
            }
        }
    }
    changed
}
