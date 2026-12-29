//! CABAC encoding for HEVC slice data.

use super::bits::Bits;

// ITU-T H.265 tables 9-52 and 9-53.
const LPS_RANGE: [[u16; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];
const NEXT_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];
const LPS_NORMALIZED: [[u16; 4]; 64] = {
    let mut entries = [[0; 4]; 64];
    let mut state = 0;
    while state < 64 {
        let mut class = 0;
        while class < 4 {
            let range = LPS_RANGE[state][class];
            let shift = range.leading_zeros() - 7;
            entries[state][class] = (range << shift) | (shift as u16) << 9;
            class += 1;
        }
        state += 1;
    }
    entries
};

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
static COUNTED_MPS: [[u16; 256]; 64] = {
    let mut table = [[0; 256]; 64];
    let mut state = 0;
    while state < 64 {
        let mut index = 0;
        while index < 256 {
            let range = index as u16 + 256;
            let class = (range >> 6 & 3) as usize;
            let mps = range - LPS_RANGE[state][class];
            let shift = (mps < 256) as u16;
            table[state][index] = (mps << shift) | (shift << 9);
            index += 1;
        }
        state += 1;
    }
    table
};

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
const COUNTED_CONTEXTS: [[u8; 128]; 2] = {
    let mut table = [[0; 128]; 2];
    let mut packed = 0;
    while packed < 128 {
        let state = packed & 63;
        let mps = packed as u8 & 64;
        table[0][packed] = mps | if state < 62 { state as u8 + 1 } else { 62 };
        table[1][packed] = (mps ^ if state == 0 { 64 } else { 0 }) | NEXT_LPS[state];
        packed += 1;
    }
    table
};

#[cfg(r274_group_zero_runs)]
const fn four_zero_bins(mut range: u16, mut context: u8) -> (u16, u8) {
    let mut shift_total = 0;
    let mut index = 0;
    while index < 4 {
        let state = (context & 63) as usize;
        let class = (range >> 6 & 3) as usize;
        if context & 64 == 0 {
            range -= LPS_RANGE[state][class];
            let shift = (range < 256) as u16;
            range <<= shift;
            shift_total += shift;
            context = if state < 62 { state as u8 + 1 } else { 62 };
        } else {
            let transition = LPS_NORMALIZED[state][class];
            range = transition & 511;
            shift_total += transition >> 9;
            context = NEXT_LPS[state] | if state == 0 { 0 } else { 64 };
        }
        index += 1;
    }
    (range | shift_total << 9, context)
}

#[cfg(r274_group_zero_runs)]
#[allow(long_running_const_eval)]
static ZERO4_MPS: [[u16; 256]; 64] = {
    let mut table = [[0; 256]; 64];
    let mut state = 0;
    while state < 64 {
        let mut i = 0;
        while i < 256 {
            table[state][i] = four_zero_bins(i as u16 + 256, state as u8).0;
            i += 1;
        }
        state += 1;
    }
    table
};

// When bit 6 is set (MPS == 1), the first zero bin is an LPS, which resets
// range to LPS_NORMALIZED[state][class] & 511 and discards range & 63.
#[cfg(r274_group_zero_runs)]
static ZERO4_LPS: [[u16; 4]; 64] = {
    let mut table = [[0; 4]; 64];
    let mut state = 0;
    while state < 64 {
        let mut class = 0;
        while class < 4 {
            table[state][class] = four_zero_bins(256 + (class as u16) * 64, (state | 64) as u8).0;
            class += 1;
        }
        state += 1;
    }
    table
};

#[cfg(r274_group_zero_runs)]
const ZERO4_NEXT: [u8; 128] = {
    let mut table = [0; 128];
    let mut i = 0;
    while i < table.len() {
        table[i] = four_zero_bins(256, i as u8).1;
        i += 1;
    }
    table
};

#[derive(Clone, Copy)]
pub(super) struct Context {
    probability: u8,
    #[cfg(not(r269_packed_cabac))]
    probable_one: bool,
}

impl Context {
    #[cfg(r358_rate_replay)]
    pub(super) fn portable_state(self) -> u8 {
        self.state() | (u8::from(self.most_probable()) << 6)
    }

    #[cfg(r358_rate_replay)]
    pub(super) fn from_portable_state(state: u8) -> Self {
        assert!(state < 128);
        Self::from_state(state & 63, state & 64 != 0)
    }
    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn raw(self) -> u8 {
        debug_assert!(self.probability < 128);
        self.probability & 127
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn set_raw(&mut self, probability: u8) {
        debug_assert!(probability < 128);
        self.probability = probability;
    }

    #[inline]
    fn from_state(state: u8, most_probable: bool) -> Self {
        Self {
            probability: if cfg!(r269_packed_cabac) {
                state | (u8::from(most_probable) << 6)
            } else {
                state
            },
            #[cfg(not(r269_packed_cabac))]
            probable_one: most_probable,
        }
    }

    #[inline]
    fn state(self) -> u8 {
        self.probability & if cfg!(r269_packed_cabac) { 63 } else { u8::MAX }
    }

    #[inline]
    fn most_probable(self) -> bool {
        #[cfg(r269_packed_cabac)]
        return self.probability & 64 != 0;
        #[cfg(not(r269_packed_cabac))]
        return self.probable_one;
    }

    #[inline]
    fn update_mps(&mut self, state: u8) {
        let next = (state + 1).min(62);
        self.probability = if cfg!(r269_packed_cabac) {
            (self.probability & 64) | next
        } else {
            next
        };
    }

    #[inline]
    fn update_lps(&mut self, state: u8) {
        #[cfg(r269_packed_cabac)]
        {
            const NEXT: [u8; 128] = {
                let mut table = [0; 128];
                let mut index = 0;
                while index < table.len() {
                    let old_state = index & 63;
                    let mps = (index as u8 & 64) ^ if old_state == 0 { 64 } else { 0 };
                    table[index] = mps | NEXT_LPS[old_state];
                    index += 1;
                }
                table
            };
            self.probability = NEXT[usize::from(self.probability & 127)];
        }
        #[cfg(not(r269_packed_cabac))]
        {
            self.probable_one ^= state == 0;
            self.probability = NEXT_LPS[usize::from(state)];
        }
    }

    pub fn new(init: u8, qp: u8) -> Self {
        let slope = i32::from(init >> 4) * 5 - 45;
        let offset = i32::from(init & 15) * 8 - 16;
        let value = ((slope * i32::from(qp) >> 4) + offset).clamp(1, 126);
        let most_probable = value >= 64;
        let state = if most_probable {
            value - 64
        } else {
            63 - value
        };
        Self::from_state(state as u8, most_probable)
    }

    pub fn blend_confidence(self, live: Self, percent: u8) -> Self {
        let confidence = |context: Self| {
            let signed = i32::from(context.state()) + 1;
            if context.most_probable() {
                signed
            } else {
                -signed
            }
        };
        let percent = i32::from(percent);
        let sum = (100 - percent) * confidence(self) + percent * confidence(live);
        Self::from_state(
            ((sum.unsigned_abs() + 50) / 100).saturating_sub(1) as u8,
            if sum == 0 {
                self.most_probable()
            } else {
                sum > 0
            },
        )
    }
}

pub(super) struct Cabac<'a, const COUNT: bool = false> {
    sink: Option<&'a mut Bits>,
    counted_bits: u32,
    low: u32,
    range: u16,
    bits_left: u32,
    pending: usize,
    buffered: u8,
    // Bits 0..5 store the probability state and bit 6 marks an LPS.
    // Bit 7 marks a bypass token, whose payload is in bit 0.
    decisions: Option<Vec<u8>>,
}

impl<'a> Cabac<'a, false> {
    pub fn new(sink: &'a mut Bits) -> Self {
        Self {
            sink: Some(sink),
            counted_bits: 0,
            low: 0,
            range: 510,
            bits_left: 23,
            pending: 0,
            buffered: 0xff,
            decisions: None,
        }
    }

    pub fn record_decisions(&mut self, mut decisions: Vec<u8>) {
        decisions.clear();
        self.decisions = Some(decisions);
    }

    pub fn resume_decisions(&mut self, decisions: Vec<u8>) {
        self.decisions = Some(decisions);
    }

    pub fn decision_count(&self) -> usize {
        self.decisions.as_ref().map_or(0, Vec::len)
    }

    pub fn take_decisions(&mut self) -> Vec<u8> {
        self.decisions.take().unwrap()
    }

    pub fn replay_decisions(&mut self, mut decisions: &[u8]) {
        while let Some((&code, rest)) = decisions.split_first() {
            decisions = rest;
            if code & 128 != 0 {
                if cfg!(r251_pack_cabac) {
                    let mut value = u32::from(code & 1);
                    let mut width = 1;
                    while width < 8 {
                        let Some((&next, remaining)) = decisions.split_first() else { break };
                        if next & 128 == 0 {
                            break;
                        }
                        value = (value << 1) | u32::from(next & 1);
                        width += 1;
                        decisions = remaining;
                    }
                    self.bypass_packet(value, width);
                } else {
                    self.bypass(code & 1 != 0);
                }
                continue;
            }
            let state = usize::from(code & 63);
            let class = usize::from((self.range >> 6) & 3);
            self.range -= LPS_RANGE[state][class];
            if code & 64 != 0 {
                self.low += u32::from(self.range);
                let normalized = LPS_NORMALIZED[state][class];
                self.range = normalized & 511;
                self.advance(u32::from(normalized >> 9));
            } else {
                let shift = u32::from(self.range < 256);
                self.range <<= shift;
                self.advance(shift);
            }
        }
    }
}

impl Cabac<'static, true> {
    pub fn counter(range: u16) -> Self {
        debug_assert!((256..512).contains(&range));
        Self {
            sink: None,
            counted_bits: 0,
            low: 0,
            range,
            bits_left: 0,
            pending: 0,
            buffered: 0,
            decisions: None,
        }
    }

    // The original and changed SAO paths see the same recorded context
    // bins. Once their ranges agree, the live writer can finish for both.
    pub(super) fn shares_replay_range(&mut self, mut other: u16, decisions: &[u8]) -> bool {
        if self.range == other { return true; }
        for &code in decisions {
            if code & 128 != 0 { continue; }
            self.range = next_replay_range(self.range, code);
            other = next_replay_range(other, code);
            if self.range == other { return true; }
        }
        false
    }

    pub(super) fn adopt_replayed_range(&mut self, range: u16) {
        debug_assert!((256..512).contains(&range));
        self.range = range;
    }

    pub fn rounded_bits(&self, initial_range: u16) -> i64 {
        let initial = u32::from(initial_range).pow(2);
        let remaining = u32::from(self.range).pow(2);
        i64::from(self.counted_bits) + i64::from(initial >= 2 * remaining)
            - i64::from(remaining >= 2 * initial)
    }

    pub fn bits_q8(&self, initial_range: u16) -> i64 {
        use std::sync::OnceLock;
        static LOGS: OnceLock<[i16; 256]> = OnceLock::new();
        let table = LOGS.get_or_init(|| {
            std::array::from_fn(|i| (((i + 256) as f64 / 256.0).log2() * 256.0).round() as i16)
        });
        let log = |range| i64::from(table[usize::from(range - 256)]);
        256 * i64::from(self.counted_bits) + log(initial_range) - log(self.range)
    }
}

fn next_replay_range(range: u16, code: u8) -> u16 {
    let state = usize::from(code & 63);
    let class = usize::from((range >> 6) & 3);
    if code & 64 != 0 {
        LPS_NORMALIZED[state][class] & 511
    } else {
        let rest = range - LPS_RANGE[state][class];
        rest << u16::from(rest < 256)
    }
}

impl<const COUNT: bool> Cabac<'_, COUNT> {
    pub fn count_checkpoint(&self) -> u32 {
        debug_assert!(COUNT);
        (self.counted_bits << 9) | u32::from(self.range)
    }

    pub fn resume_count(&mut self, checkpoint: u32) {
        debug_assert!(COUNT);
        self.range = (checkpoint & 511) as u16;
        self.counted_bits = checkpoint >> 9;
    }

    pub fn count_bypass(&mut self, bits: u32) {
        debug_assert!(COUNT);
        self.counted_bits += bits;
    }

    #[cfg(r274_group_zero_runs)]
    #[inline(always)]
    pub fn count_zero4(&mut self, context: &mut Context) {
        debug_assert!(COUNT);
        let index = if cfg!(r269_packed_cabac) {
            usize::from(context.probability & 127)
        } else {
            usize::from(context.state() & 63) + 64 * usize::from(context.most_probable())
        };
        debug_assert!((256..512).contains(&self.range));
        let r_idx = usize::from(self.range & 255);
        let entry = if index < 64 {
            ZERO4_MPS[index][r_idx]
        } else {
            ZERO4_LPS[index & 63][r_idx >> 6]
        };
        self.range = entry & 511;
        self.counted_bits += u32::from(entry >> 9);
        let next = if index < 64 {
            (index + 4).min(62) as u8
        } else {
            ZERO4_NEXT[index]
        };
        if cfg!(r269_packed_cabac) {
            context.probability = next;
        } else {
            *context = Context::from_state(next & 63, next & 64 != 0);
        }
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn begin_count(&self) -> CountState {
        debug_assert!(COUNT && (256..512).contains(&self.range));
        CountState {
            r_idx: usize::from(self.range & 255),
            bits: self.counted_bits,
        }
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn end_count(&mut self, state: CountState) {
        debug_assert!(COUNT && state.r_idx < 256);
        self.range = (state.r_idx as u16) | 256;
        self.counted_bits = state.bits;
    }

    pub fn range(&self) -> u16 {
        self.range
    }

    #[inline(always)]
    pub fn bin(&mut self, context: &mut Context, bit: bool) {
        #[cfg(all(r286_counted_bin, r269_packed_cabac))]
        if COUNT {
            let probability = usize::from(context.probability & 127);
            let state = probability & 63;
            let is_lps = ((probability >> 6) ^ usize::from(bit)) != 0;
            let r_idx = usize::from(self.range & 255);
            let mps_t = COUNTED_MPS[state][r_idx];
            let lps_t = LPS_NORMALIZED[state][r_idx >> 6];
            let transition = if is_lps { lps_t } else { mps_t };
            self.range = transition & 511;
            self.counted_bits += u32::from(transition >> 9);
            context.probability = COUNTED_CONTEXTS[usize::from(is_lps)][probability];
            return;
        }
        let state = context.state();
        let lps = bit != context.most_probable();
        if cfg!(r148_record_bins) && !COUNT {
            if let Some(log) = &mut self.decisions {
                log.push(state | (u8::from(lps) << 6));
            }
        }
        let class = usize::from((self.range >> 6) & 3);
        if COUNT {
            if !lps {
                let range = self.range - LPS_RANGE[usize::from(state)][class];
                let shift = u32::from(range < 256);
                self.range = range << shift;
                self.counted_bits += shift;
                context.update_mps(state);
            } else {
                let transition = LPS_NORMALIZED[usize::from(state)][class];
                self.range = transition & 511;
                self.counted_bits += u32::from(transition >> 9);
                context.update_lps(state);
            }
            return;
        }
        let lps_range = LPS_RANGE[usize::from(state)][class];
        self.range -= lps_range;
        if !lps {
            context.update_mps(state);
        } else {
            if !COUNT {
                self.low += u32::from(self.range);
            }
            self.range = lps_range;
            context.update_lps(state);
        }
        let shift = self.range.leading_zeros() - 7;
        self.range <<= shift;
        self.advance(shift);
    }

    pub fn bypass(&mut self, bit: bool) {
        if cfg!(r148_record_bins) && !COUNT {
            if let Some(log) = &mut self.decisions {
                log.push(128 | u8::from(bit));
            }
        }
        if !COUNT {
            self.low = (self.low << 1) + if bit { u32::from(self.range) } else { 0 };
        }
        self.consume(1);
    }

    pub fn bypass_value(&mut self, value: usize, mut width: u32) {
        debug_assert!(width <= usize::BITS);
        if COUNT {
            self.count_bypass(width);
            return;
        }
        while width != 0 {
            let count = width.min(8);
            width -= count;
            let packet = (value >> width) as u32 & ((1 << count) - 1);
            self.bypass_packet(packet, count);
        }
    }

    fn bypass_packet(&mut self, value: u32, count: u32) {
        debug_assert!(!COUNT && (1..=8).contains(&count) && value < 1 << count);
        if cfg!(r148_record_bins) {
            if let Some(log) = &mut self.decisions {
                for shift in (0..count).rev() {
                    log.push(128 | ((value >> shift) & 1) as u8);
                }
            }
        }
        self.low = (self.low << count) + u32::from(self.range) * value;
        self.consume(count);
    }

    pub fn terminate(&mut self, done: bool) {
        self.range -= 2;
        if done {
            self.low += u32::from(self.range);
            self.range = 256;
            self.advance(7);
        } else if self.range < 256 {
            self.range <<= 1;
            self.advance(1);
        }
    }

    pub fn finish(mut self) {
        let carry = self.low >> (32 - self.bits_left) != 0;
        if self.pending != 0 {
            self.emit(self.buffered.wrapping_add(u8::from(carry)));
            for _ in 1..self.pending {
                self.emit(if carry { 0 } else { 0xff });
            }
        }
        if carry {
            self.low -= 1 << (32 - self.bits_left);
        }
        self.sink
            .as_mut()
            .unwrap()
            .fixed(24 - self.bits_left, u64::from(self.low >> 8));
    }

    fn advance(&mut self, shift: u32) {
        if !COUNT {
            self.low <<= shift;
        }
        self.consume(shift);
    }

    fn consume(&mut self, count: u32) {
        if COUNT {
            self.counted_bits += count;
            return;
        }
        self.bits_left -= count;
        if self.bits_left >= 12 {
            return;
        }
        let next = self.low >> (24 - self.bits_left);
        self.bits_left += 8;
        self.low &= u32::MAX >> self.bits_left;
        if next == 0xff {
            self.pending += 1;
        } else {
            if self.pending != 0 {
                let carry = (next >> 8) as u8;
                self.emit(self.buffered.wrapping_add(carry));
                for _ in 1..self.pending {
                    self.emit(0xffu8.wrapping_add(carry));
                }
            }
            self.pending = 1;
            self.buffered = next as u8;
        }
    }

    fn emit(&mut self, byte: u8) {
        self.sink.as_mut().unwrap().fixed(8, u64::from(byte));
    }
}

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
#[derive(Clone, Copy)]
pub(super) struct CountState {
    r_idx: usize,
    bits: u32,
}

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
impl CountState {
    #[inline(always)]
    pub(super) fn bin_raw(&mut self, prob: &mut u8, bit: usize) {
        debug_assert!(bit <= 1);
        let p = usize::from(*prob & 127);
        let state = p & 63;
        let is_lps = ((p >> 6) ^ bit) != 0;
        let r = self.r_idx & 255;
        let mps_t = COUNTED_MPS[state][r];
        let lps_t = LPS_NORMALIZED[state][r >> 6];
        let t = if is_lps { lps_t } else { mps_t };
        self.r_idx = usize::from(t & 255);
        self.bits += u32::from(t >> 9);
        *prob = COUNTED_CONTEXTS[usize::from(is_lps)][p];
    }

    #[inline(always)]
    pub(super) fn bin(&mut self, context: &mut Context, bit: bool) {
        let mut p = context.raw();
        self.bin_raw(&mut p, usize::from(bit));
        context.set_raw(p);
    }

    #[inline(always)]
    pub(super) fn zero1_raw(&mut self, prob: &mut u8) {
        let p = usize::from(*prob & 127);
        let r = self.r_idx & 255;
        let t = if p < 64 {
            *prob = (p + 1).min(62) as u8;
            COUNTED_MPS[p][r]
        } else {
            *prob = COUNTED_CONTEXTS[1][p];
            LPS_NORMALIZED[p & 63][r >> 6]
        };
        self.r_idx = usize::from(t & 255);
        self.bits += u32::from(t >> 9);
    }

    #[inline(always)]
    pub(super) fn one1_raw(&mut self, prob: &mut u8) {
        let p = usize::from(*prob & 127);
        let r = self.r_idx & 255;
        let t = if p < 64 {
            *prob = COUNTED_CONTEXTS[1][p];
            LPS_NORMALIZED[p][r >> 6]
        } else {
            let state = p & 63;
            *prob = 64 | (state + 1).min(62) as u8;
            COUNTED_MPS[state][r]
        };
        self.r_idx = usize::from(t & 255);
        self.bits += u32::from(t >> 9);
    }

    #[inline(always)]
    pub(super) fn zero1(&mut self, context: &mut Context) {
        let mut p = context.raw();
        self.zero1_raw(&mut p);
        context.set_raw(p);
    }

    #[inline(always)]
    pub(super) fn one1(&mut self, context: &mut Context) {
        let mut p = context.raw();
        self.one1_raw(&mut p);
        context.set_raw(p);
    }

    #[cfg(r274_group_zero_runs)]
    #[inline(always)]
    pub(super) fn zero4_raw(&mut self, prob: &mut u8) {
        let p = usize::from(*prob & 127);
        let r = self.r_idx & 255;
        let entry = if p < 64 {
            *prob = (p + 4).min(62) as u8;
            ZERO4_MPS[p][r]
        } else {
            *prob = ZERO4_NEXT[p];
            ZERO4_LPS[p & 63][r >> 6]
        };
        self.r_idx = usize::from(entry & 255);
        self.bits += u32::from(entry >> 9);
    }

    #[inline(always)]
    pub(super) fn count_zeros_raw(&mut self, prob: &mut u8, mut len: usize) {
        if len == 0 {
            return;
        }
        let mut p = usize::from(*prob & 127);
        if p < 64 {
            let mut r = self.r_idx & 255;
            let mut bits = self.bits;
            #[cfg(r274_group_zero_runs)]
            while len >= 4 {
                let entry = ZERO4_MPS[p][r];
                r = usize::from(entry & 255);
                bits += u32::from(entry >> 9);
                p = (p + 4).min(62);
                len -= 4;
            }
            while len != 0 {
                let entry = COUNTED_MPS[p][r];
                r = usize::from(entry & 255);
                bits += u32::from(entry >> 9);
                p = (p + 1).min(62);
                len -= 1;
            }
            self.r_idx = r;
            self.bits = bits;
            *prob = p as u8;
        } else {
            #[cfg(r274_group_zero_runs)]
            while len >= 4 {
                self.zero4_raw(prob);
                len -= 4;
            }
            while len != 0 {
                self.zero1_raw(prob);
                len -= 1;
            }
        }
    }

    #[inline(always)]
    pub(super) fn add_bypass(&mut self, bits: u32) {
        self.bits += bits;
    }
}

#[cfg(test)]
mod tests {
    use super::{Cabac, Context, LPS_RANGE, NEXT_LPS};

    #[cfg(r148_record_bins)]
    #[test]
    fn packed_bypass_values_preserve_bytes_and_recorded_decisions() {
        use super::Bits;
        let (mut original, mut packed, mut replayed) = (Bits::default(), Bits::default(), Bits::default());
        let (mut scalar, mut trial) = (Cabac::new(&mut original), Cabac::new(&mut packed));
        scalar.record_decisions(Vec::new());
        trial.record_decisions(Vec::new());
        let (mut a, mut b) = (Context::new(185, 22), Context::new(185, 22));
        let mut state = 42u64;
        for i in 0..2_048 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let width = i % (usize::BITS + 1);
            let value = state as usize;
            let bit = state & 8 != 0;
            scalar.bin(&mut a, bit);
            trial.bin(&mut b, bit);
            for shift in (0..width).rev() {
                scalar.bypass(value >> shift & 1 != 0);
            }
            trial.bypass_value(value, width);
        }
        let bins = scalar.take_decisions();
        assert_eq!(trial.take_decisions(), bins);
        scalar.terminate(true);
        trial.terminate(true);
        scalar.finish();
        trial.finish();
        let mut replay = Cabac::new(&mut replayed);
        replay.replay_decisions(&bins);
        replay.terminate(true);
        replay.finish();
        assert_eq!(original.bytes, packed.bytes);
        assert_eq!(original.bytes, replayed.bytes);
    }

    #[cfg(r148_record_bins)]
    #[test]
    fn recording_preserves_context_bins_bypass_and_termination() {
        use super::Bits;
        let mut original = Bits::default();
        let mut writer = Cabac::new(&mut original);
        writer.record_decisions(Vec::new());
        let mut contexts = [Context::new(185, 22), Context::new(153, 22)];
        let marks: [usize; 9] = std::array::from_fn(|group| {
            for i in 0..36 {
                let bit = (i * group + i / 5) % 7 < 2;
                writer.bin(&mut contexts[i % 2], bit);
                if i % 3 == group % 3 {
                    writer.bypass(!bit);
                }
            }
            writer.terminate(group == 8);
            writer.decision_count()
        });
        let tokens = writer.take_decisions();
        writer.finish();
        let mut result = Bits::default();
        let mut replay = Cabac::new(&mut result);
        let mut range = Cabac::counter(510);
        let mut start = 0;
        for (group, end) in marks.into_iter().enumerate() {
            let shared = range.shares_replay_range(replay.range(), &tokens[start..end]);
            replay.replay_decisions(&tokens[start..end]);
            if shared { range.adopt_replayed_range(replay.range()); }
            assert_eq!(replay.range(), range.range());
            replay.terminate(group == 8);
            range.terminate(group == 8);
            assert_eq!(replay.range(), range.range());
            start = end;
        }
        replay.finish();
        assert_eq!(original.nal(0), result.nal(0));
    }

    #[test]
    fn sao_range_replay_joins_the_writer_after_the_ranges_agree() {
        use super::next_replay_range;
        let tokens = [0x99, 0x37, 0x73, 0x53, 0x88, 0x06, 0x43, 0x23, 0x03, 0x31, 0x17, 0x6a, 0x4b];
        for range in 256..512 {
            for other in [256, 309, 371, 431, 510] {
                for decisions in [&[][..], &tokens[..2], &tokens[..]] {
                    let complete = |initial| decisions.iter().filter(|&&code| code & 128 == 0)
                        .fold(initial, |range, &code| next_replay_range(range, code));
                    let mut counter = Cabac::counter(range);
                    let common = counter.shares_replay_range(other, decisions);
                    if common { counter.adopt_replayed_range(complete(other)); }
                    assert_eq!(counter.range(), complete(range));
                }
            }
        }
    }

    #[test]
    fn counter_transitions_match_range_renormalization() {
        for range in 256..512 {
            for (state, bins) in LPS_RANGE.iter().enumerate() {
                for most_probable in [false, true] {
                    for is_lps in [false, true] {
                        let mut counter = Cabac::counter(range);
                        let mut context = Context::from_state(state as u8, most_probable);
                        counter.bin(&mut context, most_probable ^ is_lps);
                        let lps = bins[usize::from((range >> 6) & 3)];
                        let next = if is_lps { lps } else { range - lps };
                        let shift = next.leading_zeros() - 7;
                        assert_eq!(counter.range, next << shift);
                        assert_eq!(counter.counted_bits, shift);
                        assert_eq!(
                            context.state(),
                            if is_lps { NEXT_LPS[state] } else { (state as u8 + 1).min(62) }
                        );
                        assert_eq!(context.most_probable(), most_probable ^ (is_lps && state == 0));
                    }
                }
            }
        }
    }

    #[cfg(r274_group_zero_runs)]
    #[test]
    fn four_zero_bins_match_unbatched_count_and_context() {
        for range in 256..512 {
            for state in 0..64 {
                for mps in [false, true] {
                    let mut serial = Cabac::counter(range);
                    let mut batched = Cabac::counter(range);
                    let mut first = Context::from_state(state, mps);
                    let mut second = first;
                    for _ in 0..4 {
                        serial.bin(&mut first, false);
                    }
                    batched.count_zero4(&mut second);
                    assert_eq!(serial.count_checkpoint(), batched.count_checkpoint());
                    assert_eq!(first.state(), second.state());
                    assert_eq!(first.most_probable(), second.most_probable());
                }
            }
        }
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[test]
    fn count_state_matches_cabac_bin_and_zero4() {
        for range in 256..512 {
            for state in 0..64 {
                for mps in [false, true] {
                    for bit in [false, true] {
                        let mut cabac = Cabac::counter(range);
                        let mut ctx_a = Context::from_state(state, mps);
                        cabac.bin(&mut ctx_a, bit);

                        let mut cached = Cabac::counter(range);
                        let mut ctx_b = Context::from_state(state, mps);
                        let mut ctr = cached.begin_count();
                        if !bit {
                            let mut p = ctx_b.raw();
                            ctr.zero1_raw(&mut p);
                            ctx_b.set_raw(p);
                        } else {
                            let mut p = ctx_b.raw();
                            ctr.one1_raw(&mut p);
                            ctx_b.set_raw(p);
                        }
                        cached.end_count(ctr);
                        assert_eq!(cabac.count_checkpoint(), cached.count_checkpoint());
                        assert_eq!(ctx_a.state(), ctx_b.state());
                        assert_eq!(ctx_a.most_probable(), ctx_b.most_probable());
                    }
                    #[cfg(r274_group_zero_runs)]
                    {
                        let mut cabac = Cabac::counter(range);
                        let mut ctx_a = Context::from_state(state, mps);
                        cabac.count_zero4(&mut ctx_a);

                        let mut cached = Cabac::counter(range);
                        let mut ctx_b = Context::from_state(state, mps);
                        let mut ctr = cached.begin_count();
                        let mut p = ctx_b.raw();
                        ctr.zero4_raw(&mut p);
                        ctx_b.set_raw(p);
                        cached.end_count(ctr);
                        assert_eq!(cabac.count_checkpoint(), cached.count_checkpoint());
                        assert_eq!(ctx_a.state(), ctx_b.state());
                        assert_eq!(ctx_a.most_probable(), ctx_b.most_probable());
                    }
                }
            }
        }
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[test]
    fn count_zeros_raw_matches_serial_bins_across_all_lengths_and_states() {
        for range in [256u16, 257, 319, 320, 383, 384, 447, 448, 511] {
            for state in 0..64 {
                for mps in [false, true] {
                    for len in 0..=16 {
                        let mut serial = Cabac::counter(range);
                        let mut ctx_a = Context::from_state(state, mps);
                        for _ in 0..len {
                            serial.bin(&mut ctx_a, false);
                        }

                        let mut batched = Cabac::counter(range);
                        let mut ctx_b = Context::from_state(state, mps);
                        let mut ctr = batched.begin_count();
                        let mut p = ctx_b.raw();
                        ctr.count_zeros_raw(&mut p, len);
                        ctx_b.set_raw(p);
                        batched.end_count(ctr);
                        assert_eq!(
                            serial.count_checkpoint(),
                            batched.count_checkpoint(),
                            "range={range} state={state} mps={mps} len={len}"
                        );
                        assert_eq!(ctx_a.state(), ctx_b.state());
                        assert_eq!(ctx_a.most_probable(), ctx_b.most_probable());
                    }
                }
            }
        }
    }

    #[test]
    fn rounded_counter_matches_the_fractional_formula() {
        for initial in 256..512 {
            let mut counter = Cabac::counter(initial);
            counter.counted_bits = 50;
            for remaining in 256..512 {
                counter.range = remaining;
                let original = 50.0 + (f64::from(initial) / f64::from(remaining)).log2();
                assert_eq!(counter.rounded_bits(initial), original.round() as i64);
            }
        }
    }
}
