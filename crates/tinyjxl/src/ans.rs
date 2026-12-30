//! JPEG XL's 12-bit alias-table ANS for Modular symbols.

use super::BitWriter;

pub(super) const PRECISION: u32 = 12;
pub(super) const TOTAL: usize = 1 << PRECISION;
const FULL_SHIFT: u8 = PRECISION as u8 + 1;
const ALPHABET: usize = 256;
pub(super) const SIGNATURE: u32 = 0x13 << 16;
pub(super) const LOG_CODES: [(u16, u8); 14] = [
    (17, 5),
    (11, 4),
    (15, 4),
    (3, 4),
    (9, 4),
    (7, 4),
    (4, 3),
    (2, 3),
    (5, 3),
    (6, 3),
    (0, 3),
    (33, 6),
    (1, 7),
    (65, 7),
];

pub(super) struct Model {
    frequencies: Vec<u32>,
    shift: u8,
    symbols: Vec<Symbol>,
    slots: Vec<u16>,
}

struct Symbol {
    reciprocal: u64,
    frequency: u32,
    start: usize,
}

impl Model {
    fn normalize_counts_into(counts: &[u32], out: &mut [u32]) {
        let len = counts.len();
        let present = counts.iter().filter(|&&count| count != 0).count();
        let total = counts.iter().map(|&c| u64::from(c)).sum::<u64>().max(1);

        // Distribute the remaining slots by cumulative proportion after
        // reserving one for every symbol that occurs.
        let scale = (TOTAL - present) as u64;
        let mut cumulative = 0;
        let mut allocated = 0;
        for (dst, &count) in out[..len].iter_mut().zip(counts) {
            if count == 0 {
                *dst = 0;
            } else {
                cumulative += u64::from(count);
                let next = cumulative * scale / total;
                let added = 1 + next - allocated;
                allocated = next;
                *dst = added as u32;
            }
        }
        if present == 0 {
            out[0] = TOTAL as u32;
        } else if present > 1 {
            if len <= ALPHABET {
                let mut optimized = [0u32; ALPHABET];
                normalize_into(counts, total, &mut optimized[..len]);
                if Self::estimated_bits(&optimized[..len], counts, FULL_SHIFT)
                    < Self::estimated_bits(&out[..len], counts, FULL_SHIFT)
                {
                    out[..len].copy_from_slice(&optimized[..len]);
                }
            } else {
                let optimized = normalize(counts, total);
                if Self::estimated_bits(&optimized, counts, FULL_SHIFT)
                    < Self::estimated_bits(&out[..len], counts, FULL_SHIFT)
                {
                    out[..len].copy_from_slice(&optimized);
                }
            }
        }
    }

    fn normalize_counts(counts: &[u32]) -> Vec<u32> {
        let last = counts.iter().rposition(|&count| count != 0).unwrap_or(0);
        let counts = &counts[..=last];
        let mut frequencies = vec![0u32; counts.len()];
        Self::normalize_counts_into(counts, &mut frequencies);
        frequencies
    }

    pub fn new(counts: &[u32]) -> Self {
        let (frequencies, shift) = Self::choose_precision(Self::normalize_counts(counts), counts);
        let symbols = symbols(&frequencies);
        let slots = inverse_alias(&symbols, ALPHABET);
        Self {
            frequencies,
            shift,
            symbols,
            slots,
        }
    }

    pub fn header(&self, out: &mut BitWriter) {
        Self::write_header(&self.frequencies, self.shift, out);
    }

    pub(super) fn frequency(&self, symbol: usize) -> u32 {
        self.frequencies.get(symbol).copied().unwrap_or(0)
    }

    pub(super) fn mantissa_bits(log: u8, shift: u8) -> u8 {
        log.min(shift.saturating_sub((PRECISION as u8 - log) / 2))
    }

    fn omitted(frequencies: &[u32]) -> usize {
        let highest_log = frequencies.iter().copied().max().unwrap().ilog2();
        frequencies
            .iter()
            .position(|&f| f >= 1 << highest_log)
            .unwrap()
    }

    fn choose_precision(frequencies: Vec<u32>, counts: &[u32]) -> (Vec<u32>, u8) {
        if frequencies.iter().filter(|&&f| f > 0).take(3).count() < 3 {
            return (frequencies, FULL_SHIFT);
        }
        let omitted = Self::omitted(&frequencies);
        let exact_shift = Self::exact_shift(&frequencies, omitted);
        let mut best = frequencies.clone();
        let mut best_shift = exact_shift;
        let mut best_bits = Self::estimated_bits(&frequencies, counts, exact_shift);
        let mut stack_rounded = [0u32; ALPHABET];
        let mut heap_rounded = if frequencies.len() > ALPHABET {
            vec![0u32; frequencies.len()]
        } else {
            Vec::new()
        };
        let rounded: &mut [u32] = if frequencies.len() <= ALPHABET {
            &mut stack_rounded[..frequencies.len()]
        } else {
            &mut heap_rounded
        };
        for shift in 0..exact_shift {
            if !Self::round_frequencies(&frequencies, omitted, shift, rounded) {
                continue;
            }
            let bits = Self::estimated_bits(rounded, counts, shift);
            if bits < best_bits {
                best.copy_from_slice(rounded);
                best_shift = shift;
                best_bits = bits;
            }
        }
        (best, best_shift)
    }

    fn exact_shift(frequencies: &[u32], omitted: usize) -> u8 {
        frequencies
            .iter()
            .enumerate()
            .filter_map(|(index, &frequency)| {
                if frequency == 0 || frequency.is_power_of_two() || index == omitted {
                    return None;
                }
                let log = frequency.ilog2() as u8;
                Some(log - frequency.trailing_zeros() as u8 + (PRECISION as u8 - log) / 2)
            })
            .max()
            .unwrap_or(0)
    }

    fn round_frequencies(frequencies: &[u32], omitted: usize, shift: u8, rounded: &mut [u32]) -> bool {
        rounded.copy_from_slice(frequencies);
        let mut remaining = TOTAL as u32;
        for (index, frequency) in rounded.iter_mut().enumerate() {
            if index == omitted {
                continue;
            }
            if *frequency > 1 {
                let log = frequency.ilog2() as u8;
                let step = 1 << (log - Self::mantissa_bits(log, shift));
                *frequency = (*frequency + step / 2) & !(step - 1);
            }
            remaining = remaining.saturating_sub(*frequency);
        }
        if remaining == 0 {
            return false;
        }
        // The decoder infers one count from the total and chooses its
        // position from the frequency exponents written in the header.
        rounded[omitted] = remaining;
        Self::omitted(rounded) == omitted
    }

    fn best_estimated_bits(frequencies: &[u32], counts: &[u32]) -> f64 {
        if frequencies.iter().filter(|&&f| f > 0).take(3).count() < 3 {
            return Self::estimated_bits(frequencies, counts, FULL_SHIFT);
        }
        let omitted = Self::omitted(frequencies);
        let exact_shift = Self::exact_shift(frequencies, omitted);
        let mut best_bits = Self::estimated_bits(frequencies, counts, exact_shift);
        let mut stack_rounded = [0u32; ALPHABET];
        let mut heap_rounded = if frequencies.len() > ALPHABET {
            vec![0u32; frequencies.len()]
        } else {
            Vec::new()
        };
        let rounded: &mut [u32] = if frequencies.len() <= ALPHABET {
            &mut stack_rounded[..frequencies.len()]
        } else {
            &mut heap_rounded
        };
        for shift in 0..exact_shift {
            if !Self::round_frequencies(frequencies, omitted, shift, rounded) {
                continue;
            }
            let bits = Self::estimated_bits(rounded, counts, shift);
            if bits < best_bits {
                best_bits = bits;
            }
        }
        best_bits
    }

    fn write_header(frequencies: &[u32], shift: u8, out: &mut BitWriter) {
        let mut present = frequencies.iter().enumerate().filter(|&(_, &f)| f != 0);
        let (first, &first_frequency) = present.next().unwrap();
        let second = present.next();
        if present.next().is_none() {
            out.put(1, 1); // One or two nonzero frequencies.
            out.put(u16::from(second.is_some()), 1);
            varuint(out, first);
            if let Some((second, _)) = second {
                varuint(out, second);
                out.put(first_frequency as u16, 12);
            }
            return;
        }
        out.put(0, 1); // General histogram.
        out.put(0, 1); // Nonuniform frequencies.
        let exponent = (shift + 1).ilog2() as u8;
        out.put((1 << exponent) - 1, exponent);
        if exponent < 3 {
            out.put(0, 1);
        }
        out.put(u16::from(shift + 1 - (1 << exponent)), exponent);
        varuint(out, frequencies.len() - 3);

        let log_symbol = |f: u32| f.checked_ilog2().map_or(0, |log| log as usize + 1);
        let omitted = Self::omitted(frequencies);
        let mut index = 0;
        while index < frequencies.len() {
            let frequency = frequencies[index];
            let (code, width) = LOG_CODES[log_symbol(frequency)];
            out.put(code, width);
            let zeros = if frequency == 0 {
                frequencies[index..].iter().take_while(|&&f| f == 0).count()
            } else {
                0
            };
            if zeros >= 5 {
                out.put(65, 7); // Repeat the preceding log-frequency.
                varuint(out, zeros - 5);
                index += zeros;
            } else {
                index += 1;
            }
        }
        for (symbol, &frequency) in frequencies.iter().enumerate() {
            if frequency > 1 && symbol != omitted {
                let log = frequency.ilog2() as u8;
                let bits = Self::mantissa_bits(log, shift);
                let dropped = log - bits;
                debug_assert_eq!(frequency & ((1 << dropped) - 1), 0);
                out.put(((frequency >> dropped) - (1 << bits)) as u16, bits);
            }
        }
    }

    fn header_bits(frequencies: &[u32], shift: u8) -> usize {
        let mut present = frequencies.iter().enumerate().filter(|&(_, &f)| f != 0);
        let (first, _) = present.next().unwrap();
        let second = present.next();
        if present.next().is_none() {
            let mut bits = 2 + varuint_bits(first);
            if let Some((second, _)) = second {
                bits += varuint_bits(second) + 12;
            }
            return bits;
        }
        let exponent = (shift + 1).ilog2() as usize;
        let mut bits = 2
            + exponent
            + usize::from(exponent < 3)
            + exponent
            + varuint_bits(frequencies.len() - 3);

        let omitted = Self::omitted(frequencies);
        let mut index = 0;
        while index < frequencies.len() {
            let frequency = frequencies[index];
            if frequency == 0 {
                bits += usize::from(LOG_CODES[0].1);
                let mut end = index + 1;
                while end < frequencies.len() && frequencies[end] == 0 {
                    end += 1;
                }
                let zeros = end - index;
                if zeros >= 5 {
                    bits += 7 + varuint_bits(zeros - 5);
                    index = end;
                } else {
                    index += 1;
                }
            } else {
                let log = frequency.ilog2() as u8;
                bits += usize::from(LOG_CODES[usize::from(log) + 1].1);
                if frequency > 1 && index != omitted {
                    bits += usize::from(Self::mantissa_bits(log, shift));
                }
                index += 1;
            }
        }
        bits
    }

    pub(super) fn population_cost(counts: &[u32]) -> f64 {
        let last = counts.iter().rposition(|&count| count != 0).unwrap_or(0);
        let trimmed = &counts[..=last];
        if trimmed.len() <= ALPHABET {
            let mut frequencies = [0u32; ALPHABET];
            let frequencies = &mut frequencies[..trimmed.len()];
            Self::normalize_counts_into(trimmed, frequencies);
            Self::best_estimated_bits(frequencies, trimmed)
        } else {
            let frequencies = Self::normalize_counts(trimmed);
            Self::best_estimated_bits(&frequencies, trimmed)
        }
    }

    fn estimated_bits(frequencies: &[u32], counts: &[u32], shift: u8) -> f64 {
        static COSTS: std::sync::OnceLock<[f64; TOTAL + 1]> = std::sync::OnceLock::new();
        let costs = COSTS.get_or_init(|| std::array::from_fn(|f| (TOTAL as f64 / f as f64).log2()));
        Self::header_bits(frequencies, shift) as f64
            + counts
                .iter()
                .zip(frequencies)
                .filter(|&(&n, _)| n != 0)
                .map(|(&n, &f)| f64::from(n) * costs[f as usize])
                .sum::<f64>()
    }
}

#[inline]
fn heap_gt(a: (f64, u16), b: (f64, u16)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 > b.1)
}

#[inline]
fn sift_down(heap: &mut [(f64, u16)], mut i: usize) {
    let len = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best = if right < len && heap_gt(heap[right], heap[left]) {
            right
        } else {
            left
        };
        if heap_gt(heap[best], heap[i]) {
            heap.swap(i, best);
            i = best;
        } else {
            break;
        }
    }
}

fn normalize_into(counts: &[u32], total: u64, frequencies: &mut [u32]) {
    // Start at proportional integer frequencies, then minimize coding cost
    // one slot at a time while retaining every symbol that occurs.
    static GAINS: std::sync::OnceLock<[f64; TOTAL]> = std::sync::OnceLock::new();
    let gains = GAINS.get_or_init(|| {
        std::array::from_fn(|f| {
            if f == 0 {
                0.0
            } else {
                (1.0 / f as f64).ln_1p()
            }
        })
    });
    let mut sum = 0u32;
    for (dst, &count) in frequencies.iter_mut().zip(counts) {
        let f = if count == 0 {
            0
        } else {
            (u64::from(count) * TOTAL as u64 / total).max(1) as u32
        };
        *dst = f;
        sum += f;
    }
    if sum == TOTAL as u32 {
        return;
    }
    let adding = sum < TOTAL as u32;
    let mut stack_heap = [(0.0f64, 0u16); ALPHABET];
    let mut vec_heap = if counts.len() > ALPHABET {
        Vec::with_capacity(counts.len())
    } else {
        Vec::new()
    };
    let mut heap_len = 0usize;
    if counts.len() <= ALPHABET {
        for (i, (&count, &f)) in counts.iter().zip(frequencies.iter()).enumerate() {
            if count != 0 && (adding || f > 1) {
                let gain = if adding {
                    f64::from(count) * gains[f as usize]
                } else {
                    -f64::from(count) * gains[f as usize - 1]
                };
                stack_heap[heap_len] = (gain, i as u16);
                heap_len += 1;
            }
        }
        for i in (0..heap_len / 2).rev() {
            sift_down(&mut stack_heap[..heap_len], i);
        }
        while sum != TOTAL as u32 {
            let best = stack_heap[0].1 as usize;
            if adding {
                frequencies[best] += 1;
                sum += 1;
                if sum == TOTAL as u32 {
                    break;
                }
                stack_heap[0].0 = f64::from(counts[best]) * gains[frequencies[best] as usize];
                sift_down(&mut stack_heap[..heap_len], 0);
            } else {
                frequencies[best] -= 1;
                sum -= 1;
                if sum == TOTAL as u32 {
                    break;
                }
                let f = frequencies[best];
                if f > 1 {
                    stack_heap[0].0 = -f64::from(counts[best]) * gains[f as usize - 1];
                    sift_down(&mut stack_heap[..heap_len], 0);
                } else {
                    heap_len -= 1;
                    if heap_len > 0 {
                        stack_heap[0] = stack_heap[heap_len];
                        sift_down(&mut stack_heap[..heap_len], 0);
                    }
                }
            }
        }
    } else {
        for (i, (&count, &f)) in counts.iter().zip(frequencies.iter()).enumerate() {
            if count != 0 && (adding || f > 1) {
                let gain = if adding {
                    f64::from(count) * gains[f as usize]
                } else {
                    -f64::from(count) * gains[f as usize - 1]
                };
                vec_heap.push((gain, i as u16));
            }
        }
        heap_len = vec_heap.len();
        for i in (0..heap_len / 2).rev() {
            sift_down(&mut vec_heap[..heap_len], i);
        }
        while sum != TOTAL as u32 {
            let best = vec_heap[0].1 as usize;
            if adding {
                frequencies[best] += 1;
                sum += 1;
                if sum == TOTAL as u32 {
                    break;
                }
                vec_heap[0].0 = f64::from(counts[best]) * gains[frequencies[best] as usize];
                sift_down(&mut vec_heap[..heap_len], 0);
            } else {
                frequencies[best] -= 1;
                sum -= 1;
                if sum == TOTAL as u32 {
                    break;
                }
                let f = frequencies[best];
                if f > 1 {
                    vec_heap[0].0 = -f64::from(counts[best]) * gains[f as usize - 1];
                    sift_down(&mut vec_heap[..heap_len], 0);
                } else {
                    heap_len -= 1;
                    if heap_len > 0 {
                        vec_heap[0] = vec_heap[heap_len];
                        sift_down(&mut vec_heap[..heap_len], 0);
                    }
                }
            }
        }
    }
}

fn normalize(counts: &[u32], total: u64) -> Vec<u32> {
    let mut frequencies = vec![0u32; counts.len()];
    normalize_into(counts, total, &mut frequencies);
    frequencies
}

fn varuint(out: &mut BitWriter, value: usize) {
    out.put(u16::from(value != 0), 1);
    if value != 0 {
        let log = value.ilog2() as u8;
        out.put(u16::from(log), 3);
        out.put((value - (1 << log)) as u16, log);
    }
}

#[inline]
fn varuint_bits(value: usize) -> usize {
    if value == 0 {
        1
    } else {
        4 + value.ilog2() as usize
    }
}

fn symbols(frequencies: &[u32]) -> Vec<Symbol> {
    let mut start = 0;
    frequencies
        .iter()
        .map(|&frequency| {
            let symbol = Symbol {
                reciprocal: (1u64 << (32 + PRECISION)).div_ceil(u64::from(frequency.max(1))),
                frequency,
                start,
            };
            start += frequency as usize;
            symbol
        })
        .collect()
}

/// Invert the encoder's symbol-to-slot layout for the decoded frequencies.
/// The caller validates the alphabet and total before building the table.
pub(super) fn slot_symbols(frequencies: &[u32], alphabet: usize) -> Vec<(u16, u16)> {
    let symbols = symbols(frequencies);
    let inverse = inverse_alias(&symbols, alphabet);
    let mut result = vec![(0, 0); TOTAL];
    for (symbol, span) in symbols.iter().enumerate() {
        for (rank, &slot) in inverse[span.start..span.start + span.frequency as usize]
            .iter()
            .enumerate()
        {
            result[usize::from(slot)] = (symbol as u16, rank as u16);
        }
    }
    result
}

// Build the inverse of the codestream's alias table. Each bucket first
// supplies its own symbol and borrows its remaining slots from one donor.
fn inverse_alias(symbols: &[Symbol], alphabet: usize) -> Vec<u16> {
    if symbols
        .iter()
        .any(|symbol| symbol.frequency as usize == TOTAL)
    {
        return (0..TOTAL as u16).collect();
    }
    let slots_per_bucket = TOTAL / alphabet;
    let mut slots = vec![0; TOTAL];
    let mut own = [0; ALPHABET];
    let mut under = Vec::new();
    let mut over = Vec::new();
    for (bucket, used) in own[..alphabet].iter_mut().enumerate() {
        *used = symbols
            .get(bucket)
            .map_or(0, |symbol| symbol.frequency as usize);
        match (*used).cmp(&slots_per_bucket) {
            std::cmp::Ordering::Less => under.push(bucket),
            std::cmp::Ordering::Greater => over.push(bucket),
            std::cmp::Ordering::Equal => {}
        }
    }
    while let Some(donor) = over.pop() {
        let receiver = under.pop().unwrap();
        let extra = slots_per_bucket - own[receiver];
        own[donor] -= extra;
        let start = symbols[donor].start + own[donor];
        for (rank, position) in slots[start..start + extra].iter_mut().enumerate() {
            *position = (receiver * slots_per_bucket + own[receiver] + rank) as u16;
        }
        match own[donor].cmp(&slots_per_bucket) {
            std::cmp::Ordering::Less => under.push(donor),
            std::cmp::Ordering::Greater => over.push(donor),
            std::cmp::Ordering::Equal => {}
        }
    }
    for (bucket, symbol) in symbols.iter().enumerate() {
        for (rank, position) in slots[symbol.start..symbol.start + own[bucket]]
            .iter_mut()
            .enumerate()
        {
            *position = (bucket * slots_per_bucket + rank) as u16;
        }
    }
    slots
}

pub(super) struct Encoder {
    state: u32,
    fragments: Vec<(u16, u8)>,
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            state: SIGNATURE,
            fragments: Vec::new(),
        }
    }

    pub fn push(&mut self, model: &Model, symbol: usize, extra: u16, width: u8) {
        if width != 0 {
            self.fragments.push((extra, width));
        }
        let symbol = &model.symbols[symbol];
        if self.state >> (32 - PRECISION) >= symbol.frequency {
            self.fragments.push((self.state as u16, 16));
            self.state >>= 16;
        }
        // Renormalization bounds state below frequency * 2^20, so the
        // 44-bit reciprocal gives the exact integer quotient for 12-bit counts.
        let quotient = ((u64::from(self.state) * symbol.reciprocal) >> (32 + PRECISION)) as u32;
        let rank = self.state - quotient * symbol.frequency;
        self.state = (quotient << PRECISION) | u32::from(model.slots[symbol.start + rank as usize]);
    }

    pub fn finish(&mut self, writer: &mut BitWriter) {
        writer.put(self.state as u16, 16);
        writer.put((self.state >> 16) as u16, 16);
        for &(value, width) in self.fragments.iter().rev() {
            writer.put(value, width);
        }
        self.fragments.clear();
        self.state = SIGNATURE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_headers_pack_long_empty_spans() {
        for last in [224, 240, 255] {
            let mut counts = vec![0; last + 1];
            counts[0] = 97;
            counts[3] = 13;
            counts[last] = 5;
            let model = Model::new(&counts);
            let mut writer = BitWriter::default();
            model.header(&mut writer);
            assert!(writer.output.len() * 8 + usize::from(writer.bits) < 192);
            assert_eq!(model.frequencies.iter().sum::<u32>(), TOTAL as u32);
        }
    }

    #[test]
    fn normalized_frequencies_preserve_support_and_total() {
        for counts in [
            vec![1, 1],
            vec![0, 1_000_000, 0, 1],
            vec![1; 256],
            (0..241)
                .map(|i| if i % 7 == 0 { 0 } else { i * i + 1 })
                .collect(),
        ] {
            let total = counts.iter().map(|&n| u64::from(n)).sum();
            let normalized = normalize(&counts, total);
            assert_eq!(normalized.iter().sum::<u32>(), TOTAL as u32);
            for (&count, &frequency) in counts.iter().zip(&normalized) {
                assert_eq!(count == 0, frequency == 0);
            }
            // For a convex coding cost, no improving one-slot transfer proves
            // that this integer allocation is optimal.
            for (a, &fa) in normalized.iter().enumerate().filter(|&(_, &f)| f != 0) {
                for (b, &fb) in normalized.iter().enumerate().filter(|&(_, &f)| f > 1) {
                    if a == b {
                        continue;
                    }
                    let gain = f64::from(counts[a]) * (f64::from(fa + 1) / f64::from(fa)).ln();
                    let loss = f64::from(counts[b]) * (f64::from(fb) / f64::from(fb - 1)).ln();
                    assert!(gain <= loss + 1e-8, "{counts:?}: {a} <- {b}");
                }
            }
        }
        assert_eq!(normalize(&[1_000_000, 1], 1_000_001), [4095, 1]);
    }

    #[test]
    fn binary_normalization_matches_exhaustive_cost() {
        for counts in [[1, 1], [1, 31], [997, 23], [1_000_000, 1]] {
            let normalized = normalize(&counts, u64::from(counts[0] + counts[1]));
            let cost = |f: u32| {
                -f64::from(counts[0]) * f64::from(f).ln()
                    - f64::from(counts[1]) * f64::from(TOTAL as u32 - f).ln()
            };
            let actual = cost(normalized[0]);
            for f in 1..TOTAL as u32 {
                assert!(actual <= cost(f) + 1e-8);
            }
        }
    }

    #[test]
    fn header_bits_matches_bit_writer_length() {
        let cases: Vec<Vec<u32>> = vec![
            vec![1],
            vec![0, 0, 5],
            vec![10, 0, 0, 0, 0, 0, 20],
            vec![1, 2, 3],
            {
                let mut c = vec![0u32; 256];
                c[0] = 97;
                c[3] = 13;
                c[255] = 5;
                c
            },
            {
                let mut c = vec![0u32; 241];
                for i in 0..241 {
                    if i % 7 != 0 {
                        c[i] = (i * i + 1) as u32;
                    }
                }
                c
            },
        ];
        for counts in cases {
            let model = Model::new(&counts);
            let mut writer = BitWriter::default();
            model.header(&mut writer);
            let written = writer.output.len() * 8 + usize::from(writer.bits);
            assert_eq!(Model::header_bits(&model.frequencies, model.shift), written);
            let freqs = Model::normalize_counts(&counts);
            let mut w2 = BitWriter::default();
            Model::write_header(&freqs, FULL_SHIFT, &mut w2);
            let written2 = w2.output.len() * 8 + usize::from(w2.bits);
            assert_eq!(Model::header_bits(&freqs, FULL_SHIFT), written2);
        }
    }
}
