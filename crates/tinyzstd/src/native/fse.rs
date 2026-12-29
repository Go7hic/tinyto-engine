//! Finite-state tables and reverse bitstreams for Zstandard sequence symbols.

use std::sync::OnceLock;

use super::{Bits, Sequence};

// Predefined distributions from RFC 8878, section 3.1.1.3.2.2.
pub(super) const LITERAL_COUNTS: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
pub(super) const OFFSET_COUNTS: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
pub(super) const MATCH_COUNTS: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

pub(super) fn spread_symbols(log: u8, counts: &[i16]) -> Vec<usize> {
    let size = 1 << log;
    let step = (size >> 1) + (size >> 3) + 3;
    let mask = size - 1;
    let mut symbols = vec![0; size];
    let mut high = size;
    for (symbol, &weight) in counts.iter().enumerate() {
        if weight == -1 {
            high -= 1;
            symbols[high] = symbol;
        }
    }
    let mut position = 0;
    for (symbol, &weight) in counts.iter().enumerate() {
        for _ in 0..weight {
            symbols[position] = symbol;
            position = (position + step) & mask;
            while position >= high {
                position = (position + step) & mask;
            }
        }
    }
    debug_assert_eq!(position, 0);
    symbols
}

#[derive(Clone, Copy, Default)]
struct SymbolTT {
    delta_find_state: i16,
    threshold: u16,
    first_state: u16,
    max_bits: u8,
}

/// Compact 1D Zstandard FSE compression table (~950 bytes, fits in L1 cache).
struct Table {
    log: u8,
    alphabet: usize,
    state_table: [u16; 256],
    symbol_tt: [SymbolTT; 53],
}

impl Table {
    fn new(log: u8, counts: &[i16]) -> Self {
        debug_assert!(log <= 8 && counts.len() <= 53);
        let size = 1usize << log;
        let mut cumul = [0usize; 53];
        let mut pos = [0usize; 53];
        let mut symbol_tt = [SymbolTT::default(); 53];
        let mut acc = 0usize;
        for (sym, &weight) in counts.iter().enumerate() {
            cumul[sym] = acc;
            pos[sym] = acc;
            let c = usize::from(weight.unsigned_abs());
            if c != 0 {
                let max_bits = log - c.ilog2() as u8;
                let threshold = ((c << max_bits) - size) as u16;
                symbol_tt[sym] = SymbolTT {
                    delta_find_state: (acc as i32 - c as i32) as i16,
                    threshold,
                    first_state: 0,
                    max_bits,
                };
                acc += c;
            }
        }
        debug_assert_eq!(acc, size);

        // Spread symbols on stack without heap allocation.
        let mut symbols = [0u8; 256];
        let step = (size >> 1) + (size >> 3) + 3;
        let mask = size - 1;
        let mut high = size;
        for (symbol, &weight) in counts.iter().enumerate() {
            if weight == -1 {
                high -= 1;
                symbols[high] = symbol as u8;
            }
        }
        let mut position = 0;
        for (symbol, &weight) in counts.iter().enumerate() {
            for _ in 0..weight {
                symbols[position] = symbol as u8;
                position = (position + step) & mask;
                while position >= high {
                    position = (position + step) & mask;
                }
            }
        }
        debug_assert_eq!(position, 0);

        let mut state_table = [0u16; 256];
        for state in 0..size {
            let sym = usize::from(symbols[state]);
            let p = pos[sym];
            state_table[p] = state as u16;
            pos[sym] = p + 1;
        }
        for (sym, &weight) in counts.iter().enumerate() {
            if weight != 0 {
                symbol_tt[sym].first_state = state_table[cumul[sym]];
            }
        }

        Self {
            log,
            alphabet: counts.len(),
            state_table,
            symbol_tt,
        }
    }

    #[inline(always)]
    fn start(&self, symbol: u8) -> u16 {
        self.symbol_tt[usize::from(symbol)].first_state
    }

    #[inline(always)]
    fn preceding(&self, symbol: u8, state: u16) -> (u16, u8, u16) {
        let tt = self.symbol_tt[usize::from(symbol)];
        let nb = tt.max_bits - u8::from(state < tt.threshold);
        let val = state & ((1u16 << nb) - 1);
        let n = ((usize::from(state) + (1usize << self.log)) >> nb) as i32;
        let prev_state = self.state_table[(i32::from(tt.delta_find_state) + n) as usize];
        (prev_state, nb, val)
    }

    fn cost_axis(&self, sequences: &[Sequence], axis: usize) -> usize {
        let (last, leading) = sequences.split_last().unwrap();
        let mut state = self.start(last.0[axis].symbol);
        let mut bits = usize::from(self.log);
        for seq in leading.iter().rev() {
            let (prev_state, nb, _) = self.preceding(seq.0[axis].symbol, state);
            state = prev_state;
            bits += usize::from(nb);
        }
        bits
    }
}

fn estimate_cost(log: u8, weights: &[i16], freqs: &[u32]) -> usize {
    let size = 1usize << log;
    let mut scaled_bits = 0u64;
    for (&w, &f) in weights.iter().zip(freqs) {
        if f == 0 {
            continue;
        }
        let c = usize::from(w.unsigned_abs());
        let max_bits = usize::from(log - c.ilog2() as u8);
        let threshold = (c << max_bits) - size;
        let avg_scaled = (max_bits << log) - threshold;
        scaled_bits += u64::from(f) * avg_scaled as u64;
    }
    usize::from(log) + (scaled_bits >> log) as usize
}

fn normalized_from_counts(counts: &[u32], total: usize, log: u8) -> ([i16; 53], usize) {
    let alphabet = counts.len();
    let total = total as i32;
    let size = 1i32 << log;
    let mut weights = [0i16; 53];
    let mut assigned = 0i32;
    for (sym, &count) in counts.iter().enumerate() {
        if count != 0 {
            let w = (((count as i32) << log) / total).max(1) as i16;
            weights[sym] = w;
            assigned += i32::from(w);
        }
    }
    while assigned != size {
        let increment = assigned < size;
        let mut best_sym = 0usize;
        let mut best_delta = i32::MIN;
        let min_w = i16::from(!increment);
        for sym in 0..alphabet {
            if weights[sym] > min_w {
                let delta = ((counts[sym] as i32) << log) - i32::from(weights[sym]) * total;
                let score = if increment { delta } else { -delta };
                if score >= best_delta {
                    best_delta = score;
                    best_sym = sym;
                }
            }
        }
        if increment {
            weights[best_sym] += 1;
            assigned += 1;
        } else {
            weights[best_sym] -= 1;
            assigned -= 1;
        }
    }
    (weights, alphabet)
}

fn description(log: u8, weights: &[i16]) -> Vec<u8> {
    let mut output = Bits::with_capacity(32);
    output.put(u32::from(log - 5), 4);
    let mut remaining = 1u32 << log;
    let mut symbol = 0;
    while remaining != 0 {
        let weight = weights[symbol] as u32;
        let value = weight + 1;
        let bits = (remaining + 1).ilog2() as u8;
        let threshold = 1 << bits;
        let short = 2 * threshold - 2 - remaining;
        if value < short {
            output.put(value, bits);
        } else {
            let encoded = if value < threshold {
                value
            } else {
                value + short
            };
            output.put(encoded, bits + 1);
        }
        symbol += 1;
        remaining -= weight;
        if weight == 0 {
            let run = weights[symbol..]
                .iter()
                .take_while(|&&value| value == 0)
                .count();
            for _ in 0..run / 3 {
                output.put(3, 2);
            }
            output.put((run % 3) as u32, 2);
            symbol += run;
        }
    }
    output.finish(false)
}

enum Model<'a> {
    Predefined(&'a Table),
    Run(u8),
    Adaptive { table: Box<Table>, header: Vec<u8> },
}

impl<'a> Model<'a> {
    fn choose(
        sequences: &[Sequence],
        axis: usize,
        freqs: &[u32],
        predefined: &'a Table,
        predefined_weights: &[i16],
    ) -> Self {
        let len = sequences.len();
        let first_sym = sequences[0].0[axis].symbol;
        if freqs[usize::from(first_sym)] as usize == len {
            let baseline = predefined.cost_axis(sequences, axis);
            if baseline > 8 {
                return Self::Run(first_sym);
            }
            return Self::Predefined(predefined);
        }
        if len >= 24 {
            let log = if len >= 512 { 8 } else { 6 };
            let (weights_buf, alphabet) = normalized_from_counts(&freqs[..predefined.alphabet], len, log);
            let weights = &weights_buf[..alphabet];
            let header = description(log, weights);
            let header_bits = header.len() * 8;
            let pre_est = estimate_cost(predefined.log, predefined_weights, &freqs[..predefined.alphabet]);
            let adp_est = header_bits + estimate_cost(log, weights, weights_freqs_slice(freqs, alphabet));
            const TIEBAND: usize = 96;
            if adp_est >= pre_est + TIEBAND {
                return Self::Predefined(predefined);
            }
            let table = Box::new(Table::new(log, weights));
            if adp_est + TIEBAND < pre_est
                || header_bits + table.cost_axis(sequences, axis) < predefined.cost_axis(sequences, axis)
            {
                return Self::Adaptive { table, header };
            }
        }
        Self::Predefined(predefined)
    }

    fn mode(&self) -> u8 {
        match self {
            Self::Predefined(_) => 0,
            Self::Run(_) => 1,
            Self::Adaptive { .. } => 2,
        }
    }

    fn write_header(&self, output: &mut Vec<u8>) {
        match self {
            Self::Predefined(_) => {}
            Self::Run(symbol) => output.push(*symbol),
            Self::Adaptive { header, .. } => output.extend_from_slice(header),
        }
    }

    fn table(&self) -> Option<&Table> {
        match self {
            Self::Predefined(table) => Some(table),
            Self::Run(_) => None,
            Self::Adaptive { table, .. } => Some(table),
        }
    }
}

#[inline(always)]
fn weights_freqs_slice(freqs: &[u32], alphabet: usize) -> &[u32] {
    &freqs[..alphabet]
}

pub(super) fn write_sequences(output: &mut Vec<u8>, sequences: &[Sequence]) {
    let len = sequences.len();
    if len < 128 {
        output.push(len as u8);
    } else if len < 0x7f00 {
        output.extend_from_slice(&(len as u16 + 0x8000).to_be_bytes());
    } else {
        output.push(0xff);
        output.extend_from_slice(&((len - 0x7f00) as u16).to_le_bytes());
    }
    let Some((last, leading)) = sequences.split_last() else {
        return;
    };

    static PREDEFINED: OnceLock<[Table; 3]> = OnceLock::new();
    let predefined = PREDEFINED.get_or_init(|| {
        [
            Table::new(6, &LITERAL_COUNTS),
            Table::new(5, &OFFSET_COUNTS),
            Table::new(6, &MATCH_COUNTS),
        ]
    });
    const PREDEFINED_WEIGHTS: [&[i16]; 3] = [&LITERAL_COUNTS, &OFFSET_COUNTS, &MATCH_COUNTS];

    // Single pass to count all 3 sequence symbol histograms on the stack.
    let mut freqs = [[0u32; 53]; 3];
    for seq in sequences {
        freqs[0][usize::from(seq.0[0].symbol)] += 1;
        freqs[1][usize::from(seq.0[1].symbol)] += 1;
        freqs[2][usize::from(seq.0[2].symbol)] += 1;
    }

    let models: [Model; 3] = std::array::from_fn(|axis| {
        Model::choose(
            sequences,
            axis,
            &freqs[axis],
            &predefined[axis],
            PREDEFINED_WEIGHTS[axis],
        )
    });
    output.push(models[0].mode() << 6 | models[1].mode() << 4 | models[2].mode() << 2);
    for model in &models {
        model.write_header(output);
    }
    let tables = models.each_ref().map(Model::table);
    let mut states: [u16; 3] = std::array::from_fn(|axis| {
        tables[axis].map_or(0, |table| table.start(last.0[axis].symbol))
    });
    let mut bits = Bits::with_capacity(sequences.len() * 4 + 16);
    #[inline(always)]
    fn write_extra(bits: &mut Bits, sequence: &Sequence) {
        let c0 = sequence.0[0];
        let c2 = sequence.0[2];
        let c1 = sequence.0[1];
        bits.put(c0.extra, c0.bits);
        bits.put(c2.extra, c2.bits);
        bits.put(c1.extra, c1.bits);
    }
    write_extra(&mut bits, last);
    let [t0, t1, t2] = tables;
    for sequence in leading.iter().rev() {
        if let Some(table) = t1 {
            let (prev, nb, val) = table.preceding(sequence.0[1].symbol, states[1]);
            bits.put(u32::from(val), nb);
            states[1] = prev;
        }
        if let Some(table) = t2 {
            let (prev, nb, val) = table.preceding(sequence.0[2].symbol, states[2]);
            bits.put(u32::from(val), nb);
            states[2] = prev;
        }
        if let Some(table) = t0 {
            let (prev, nb, val) = table.preceding(sequence.0[0].symbol, states[0]);
            bits.put(u32::from(val), nb);
            states[0] = prev;
        }
        write_extra(&mut bits, sequence);
    }
    if let Some(table) = t2 {
        bits.put(u32::from(states[2]), table.log);
    }
    if let Some(table) = t1 {
        bits.put(u32::from(states[1]), table.log);
    }
    if let Some(table) = t0 {
        bits.put(u32::from(states[0]), table.log);
    }
    output.extend_from_slice(&bits.finish(true));
}

/// The two interleaved states encode even and odd Huffman weight positions.
pub(super) fn encode_weights(weights: &[u8]) -> Option<Vec<u8>> {
    if weights.len() < 2 || weights.iter().all(|&weight| weight == weights[0]) {
        return None;
    }
    let log = 6;
    let mut freqs = [0u32; 12];
    for &w in weights {
        freqs[usize::from(w)] += 1;
    }
    let (counts_buf, _) = normalized_from_counts(&freqs, weights.len(), log);
    let counts = &counts_buf[..12];
    let table = Table::new(log, counts);
    let mut output = description(log, counts);
    let mut states = [0u16; 2];
    let first = weights.len() - 2;
    for index in first..weights.len() {
        states[index & 1] = table.start(weights[index]);
    }
    let mut bits = Bits::with_capacity(weights.len());
    for index in (0..first).rev() {
        let lane = index & 1;
        let (prev, nb, val) = table.preceding(weights[index], states[lane]);
        states[lane] = prev;
        bits.put(u32::from(val), nb);
    }
    for state in states.into_iter().rev() {
        bits.put(u32::from(state), log);
    }
    output.extend_from_slice(&bits.finish(true));
    (output.len() < 128).then_some(output)
}
