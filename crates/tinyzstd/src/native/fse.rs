//! Finite-state tables and reverse bitstreams for Zstandard sequence symbols.

use std::sync::OnceLock;

use super::{Bits, Sequence};

pub(super) const PRICE_SHIFT: u32 = 8;
pub(super) const PRICE_SCALE: u32 = 1 << PRICE_SHIFT;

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

const MAX_LOGS: [u8; 3] = [9, 8, 9];
const PREDEFINED_LOGS: [u8; 3] = [6, 5, 6];
const PREDEFINED_WEIGHTS: [&[i16]; 3] = [&LITERAL_COUNTS, &OFFSET_COUNTS, &MATCH_COUNTS];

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

/// Compact 1D Zstandard FSE compression table (supports tableLog up to 9).
#[derive(Clone)]
pub(super) struct Table {
    log: u8,
    alphabet: usize,
    present: u64,
    state_table: [u16; 512],
    symbol_tt: [SymbolTT; 53],
}

impl Table {
    fn new(log: u8, counts: &[i16]) -> Self {
        debug_assert!(log <= 9 && counts.len() <= 53);
        let size = 1usize << log;
        let mut cumul = [0usize; 53];
        let mut pos = [0usize; 53];
        let mut symbol_tt = [SymbolTT::default(); 53];
        let mut present = 0u64;
        let mut acc = 0usize;
        for (sym, &weight) in counts.iter().enumerate() {
            cumul[sym] = acc;
            pos[sym] = acc;
            let c = usize::from(weight.unsigned_abs());
            if c != 0 {
                present |= 1u64 << sym;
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

        let mut symbols = [0u8; 512];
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

        let mut state_table = [0u16; 512];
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
            present,
            state_table,
            symbol_tt,
        }
    }

    #[inline(always)]
    fn covers(&self, mask: u64) -> bool {
        (mask & !self.present) == 0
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

/// Persisted FSE sequence tables across compressed blocks within a frame.
#[derive(Clone, Default)]
pub(super) struct PreviousFse {
    models: [Option<SavedModel>; 3],
}

#[derive(Clone)]
enum SavedModel {
    Predefined,
    Run(u8),
    Adaptive(Box<Table>),
}

/// Precomputed marginal Shannon bit gain `log2((w + 1) / w) * 2^28` for `w = 1..512`.
fn log2_gains() -> &'static [u64; 513] {
    static GAINS: OnceLock<[u64; 513]> = OnceLock::new();
    GAINS.get_or_init(|| {
        let mut g = [0u64; 513];
        for (w, slot) in g.iter_mut().enumerate().skip(1) {
            let gain = ((w + 1) as f64 / w as f64).log2();
            *slot = (gain * ((1u64 << 28) as f64)) as u64;
        }
        g
    })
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

/// Globally optimal convex integer normalization of FSE weights minimizing cross-entropy,
/// assigning `-1` ("less than 1") weights to ultra-rare symbols to shrink the FSE header.
fn normalized_from_counts(counts: &[u32], total: usize, log: u8) -> ([i16; 53], usize) {
    let alphabet = counts.len();
    let size = 1usize << log;
    let gains = log2_gains();
    let mut w = [0usize; 53];
    let mut assigned = 0usize;
    let mut active_list = [0usize; 53];
    let mut active_len = 0usize;

    for (sym, &count) in counts.iter().enumerate() {
        if count != 0 {
            active_list[active_len] = sym;
            active_len += 1;
            let init = (((count as u64) << log) / total as u64).max(1) as usize;
            let clamped = init.min(size);
            w[sym] = clamped;
            assigned += clamped;
        }
    }

    while assigned < size {
        let mut best_sym = active_list[0];
        let mut best_gain = 0u64;
        for &sym in &active_list[..active_len] {
            let cur = w[sym];
            if cur < size {
                let gain = u64::from(counts[sym]) * gains[cur];
                if gain > best_gain {
                    best_gain = gain;
                    best_sym = sym;
                }
            }
        }
        w[best_sym] += 1;
        assigned += 1;
    }

    while assigned > size {
        let mut best_sym = usize::MAX;
        let mut min_loss = u64::MAX;
        for &sym in &active_list[..active_len] {
            let cur = w[sym];
            if cur > 1 {
                let loss = u64::from(counts[sym]) * gains[cur - 1];
                if loss < min_loss {
                    min_loss = loss;
                    best_sym = sym;
                }
            }
        }
        debug_assert_ne!(best_sym, usize::MAX);
        w[best_sym] -= 1;
        assigned -= 1;
    }

    // Convex swap polish to guarantee exact global optimum.
    for _ in 0..size {
        let mut best_inc = usize::MAX;
        let mut max_gain = 0u64;
        let mut best_dec = usize::MAX;
        let mut min_loss = u64::MAX;
        for &sym in &active_list[..active_len] {
            let cur = w[sym];
            if cur < size {
                let g = u64::from(counts[sym]) * gains[cur];
                if g > max_gain {
                    max_gain = g;
                    best_inc = sym;
                }
            }
            if cur > 1 {
                let l = u64::from(counts[sym]) * gains[cur - 1];
                if l < min_loss {
                    min_loss = l;
                    best_dec = sym;
                }
            }
        }
        if best_inc != usize::MAX && best_dec != usize::MAX && best_inc != best_dec && max_gain > min_loss {
            w[best_inc] += 1;
            w[best_dec] -= 1;
        } else {
            break;
        }
    }

    let mut weights = [0i16; 53];
    let mut positive = 0usize;
    for &sym in &active_list[..active_len] {
        if w[sym] == 1 {
            weights[sym] = -1;
        } else {
            weights[sym] = w[sym] as i16;
            positive += 1;
        }
    }
    if positive == 0 && active_len > 0 {
        weights[active_list[0]] = 1;
    }
    (weights, alphabet)
}

fn description(log: u8, weights: &[i16]) -> Vec<u8> {
    let mut output = Bits::with_capacity(48);
    output.put(u32::from(log - 5), 4);
    let mut remaining = 1u32 << log;
    let mut symbol = 0;
    while remaining != 0 {
        let weight = weights[symbol];
        let value = (weight + 1) as u32;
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
        remaining -= u32::from(weight.unsigned_abs());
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
    RepeatRun,
    RepeatTable(&'a Table),
}

impl<'a> Model<'a> {
    fn choose(
        sequences: &[Sequence],
        axis: usize,
        freqs: &[u32],
        active_mask: u64,
        active_count: usize,
        predefined: &'a Table,
        previous: Option<&'a SavedModel>,
    ) -> Self {
        let len = sequences.len();
        let alphabet = predefined.alphabet;
        let max_log = MAX_LOGS[axis];

        // Start with Predefined (if it covers all symbols) or infinity.
        let mut best_bits = usize::MAX;
        let mut best_model: Option<Model<'a>> = None;

        if predefined.covers(active_mask) {
            best_bits = predefined.cost_axis(sequences, axis);
            best_model = Some(Self::Predefined(predefined));
        }

        // Single-symbol RLE or Repeat of previous RLE.
        if active_count == 1 {
            let first_sym = sequences[0].0[axis].symbol;
            if matches!(previous, Some(SavedModel::Run(s)) if *s == first_sym) {
                // Repeat RLE costs 0 header bits + 0 stream bits: unbeatable!
                return Self::RepeatRun;
            }
            if 8 < best_bits {
                best_model = Some(Self::Run(first_sym));
            }
            return best_model.unwrap();
        }

        // Check Repeat of previous Adaptive FSE table (0 header bytes).
        if let Some(SavedModel::Adaptive(prev_table)) = previous {
            if prev_table.covers(active_mask) {
                let repeat_bits = prev_table.cost_axis(sequences, axis);
                if repeat_bits < best_bits {
                    best_bits = repeat_bits;
                    best_model = Some(Self::RepeatTable(prev_table));
                }
            }
        }

        // Search Adaptive FSE across valid table logs.
        if len >= 16 && active_count >= 2 {
            let min_log = 5u8.max(active_count.next_power_of_two().ilog2() as u8);
            if min_log <= max_log {
                let mut candidates: [Option<(usize, u8, [i16; 53], Vec<u8>)>; 5] =
                    [None, None, None, None, None];
                let mut cand_len = 0usize;

                for log in min_log..=max_log {
                    if log > min_log && len < (1usize << (log - 2)) {
                        break;
                    }
                    let (weights, _) = normalized_from_counts(&freqs[..alphabet], len, log);
                    let header = description(log, &weights[..alphabet]);
                    let est = header.len() * 8 + estimate_cost(log, &weights[..alphabet], &freqs[..alphabet]);
                    candidates[cand_len] = Some((est, log, weights, header));
                    cand_len += 1;
                }

                // Sort candidates by estimated cost and evaluate exact stream bits for top 3.
                candidates[..cand_len].sort_by_key(|c| c.as_ref().unwrap().0);
                let eval_count = cand_len.min(3);
                for slot in &mut candidates[..eval_count] {
                    let (est, log, weights, header) = slot.take().unwrap();
                    if est > best_bits + 192 && best_model.is_some() {
                        continue;
                    }
                    let table = Box::new(Table::new(log, &weights[..alphabet]));
                    let exact = header.len() * 8 + table.cost_axis(sequences, axis);
                    if exact < best_bits {
                        best_bits = exact;
                        best_model = Some(Self::Adaptive { table, header });
                    }
                }
            }
        }

        best_model.unwrap_or_else(|| {
            let min_log = 5u8
                .max(active_count.next_power_of_two().ilog2() as u8)
                .min(max_log);
            let (weights, _) = normalized_from_counts(&freqs[..alphabet], len, min_log);
            let header = description(min_log, &weights[..alphabet]);
            let table = Box::new(Table::new(min_log, &weights[..alphabet]));
            Self::Adaptive { table, header }
        })
    }

    fn mode(&self) -> u8 {
        match self {
            Self::Predefined(_) => 0,
            Self::Run(_) => 1,
            Self::Adaptive { .. } => 2,
            Self::RepeatRun | Self::RepeatTable(_) => 3,
        }
    }

    fn write_header(&self, output: &mut Vec<u8>) {
        match self {
            Self::Predefined(_) | Self::RepeatRun | Self::RepeatTable(_) => {}
            Self::Run(symbol) => output.push(*symbol),
            Self::Adaptive { header, .. } => output.extend_from_slice(header),
        }
    }

    fn table(&self) -> Option<&Table> {
        match self {
            Self::Predefined(table) => Some(table),
            Self::Run(_) | Self::RepeatRun => None,
            Self::Adaptive { table, .. } => Some(table),
            Self::RepeatTable(table) => Some(table),
        }
    }
}

fn predefined_tables() -> &'static [Table; 3] {
    static PREDEFINED: OnceLock<[Table; 3]> = OnceLock::new();
    PREDEFINED.get_or_init(|| {
        [
            Table::new(6, &LITERAL_COUNTS),
            Table::new(5, &OFFSET_COUNTS),
            Table::new(6, &MATCH_COUNTS),
        ]
    })
}

pub(super) fn write_sequences(output: &mut Vec<u8>, sequences: &[Sequence]) {
    write_sequences_with_previous(output, sequences, None);
}

pub(super) fn write_sequences_with_previous(
    output: &mut Vec<u8>,
    sequences: &[Sequence],
    mut previous: Option<&mut PreviousFse>,
) {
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

    let predefined = predefined_tables();

    let mut freqs = [[0u32; 53]; 3];
    for seq in sequences {
        freqs[0][usize::from(seq.0[0].symbol)] += 1;
        freqs[1][usize::from(seq.0[1].symbol)] += 1;
        freqs[2][usize::from(seq.0[2].symbol)] += 1;
    }

    let mut active_masks = [0u64; 3];
    let mut active_counts = [0usize; 3];
    for axis in 0..3 {
        let alphabet = predefined[axis].alphabet;
        let mut mask = 0u64;
        let mut cnt = 0usize;
        for (sym, &f) in freqs[axis][..alphabet].iter().enumerate() {
            if f != 0 {
                mask |= 1u64 << sym;
                cnt += 1;
            }
        }
        active_masks[axis] = mask;
        active_counts[axis] = cnt;
    }

    let prev_refs: [Option<&SavedModel>; 3] = match previous.as_deref() {
        Some(prev) => [
            prev.models[0].as_ref(),
            prev.models[1].as_ref(),
            prev.models[2].as_ref(),
        ],
        None => [None, None, None],
    };

    let models: [Model; 3] = std::array::from_fn(|axis| {
        Model::choose(
            sequences,
            axis,
            &freqs[axis],
            active_masks[axis],
            active_counts[axis],
            &predefined[axis],
            prev_refs[axis],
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

    // Extract updated models only after finishing borrows of `prev_refs`.
    let updates: [Option<SavedModel>; 3] = models.map(|m| match m {
        Model::Predefined(_) => Some(SavedModel::Predefined),
        Model::Run(sym) => Some(SavedModel::Run(sym)),
        Model::Adaptive { table, .. } => Some(SavedModel::Adaptive(table)),
        Model::RepeatRun | Model::RepeatTable(_) => None,
    });
    if let Some(prev) = previous.as_deref_mut() {
        for (slot, upd) in prev.models.iter_mut().zip(updates) {
            if let Some(saved) = upd {
                *slot = Some(saved);
            }
        }
    }
}

/// Computes scaled bit prices (`PRICE_SCALE = 256` per bit) for one sequence axis.
pub(super) fn axis_symbol_prices(axis: usize, freqs: Option<&[u32]>, out: &mut [u32]) {
    let predefined = PREDEFINED_WEIGHTS[axis];
    let pre_log = f64::from(PREDEFINED_LOGS[axis]);
    let max_log = f64::from(MAX_LOGS[axis]);

    if let Some(freqs) = freqs {
        let total: u64 = freqs.iter().take(out.len()).map(|&c| u64::from(c)).sum();
        if total >= 16 {
            let total_f = total as f64;
            let unseen_bits = (total_f + 1.0).log2().min(max_log) + 1.0;
            let unseen_price = (unseen_bits * PRICE_SCALE as f64) as u32;
            for (sym, slot) in out.iter_mut().enumerate() {
                let f = freqs.get(sym).copied().unwrap_or(0);
                if f != 0 {
                    let bits = (total_f / f as f64).log2().clamp(0.25, max_log);
                    *slot = (bits * PRICE_SCALE as f64) as u32;
                } else {
                    *slot = unseen_price;
                }
            }
            return;
        }
    }

    for (sym, slot) in out.iter_mut().enumerate() {
        let w = predefined.get(sym).copied().unwrap_or(-1).unsigned_abs();
        let bits = if w == 0 {
            pre_log + 1.0
        } else {
            pre_log - (f64::from(w)).log2()
        };
        *slot = (bits * PRICE_SCALE as f64) as u32;
    }
}

fn encode_weights_with_log(weights: &[u8], freqs: &[u32; 12], log: u8) -> Option<Vec<u8>> {
    let (counts_buf, _) = normalized_from_counts(freqs, weights.len(), log);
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

/// The two interleaved states encode even and odd Huffman weight positions.
pub(super) fn encode_weights(weights: &[u8]) -> Option<Vec<u8>> {
    if weights.len() < 2 || weights.iter().all(|&weight| weight == weights[0]) {
        return None;
    }
    let mut freqs = [0u32; 12];
    let mut active = 0usize;
    for &w in weights {
        if freqs[usize::from(w)] == 0 {
            active += 1;
        }
        freqs[usize::from(w)] += 1;
    }
    let mut best = encode_weights_with_log(weights, &freqs, 6);
    if active <= 32 {
        if let Some(cand5) = encode_weights_with_log(weights, &freqs, 5) {
            if best.as_ref().is_none_or(|b| cand5.len() < b.len()) {
                best = Some(cand5);
            }
        }
    }
    best
}
