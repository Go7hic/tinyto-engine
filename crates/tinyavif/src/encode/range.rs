//! The inverse of the AV1 symbol decoder in section 8.2.6.

const CDF_TOTAL: u16 = 1 << 15;
const MIN_SYMBOL_WIDTH: u32 = 4;

pub(super) struct RangeWriter {
    low: u64,
    range: u32,
    pending: i32,
    bytes: Vec<u8>,
}

impl RangeWriter {
    pub(super) fn new() -> Self {
        Self {
            low: 0,
            range: u32::from(CDF_TOTAL),
            pending: -9,
            bytes: Vec::with_capacity(1024),
        }
    }

    #[inline(always)]
    pub(super) fn symbol(&mut self, symbol: usize, cdf: &mut [u16]) {
        self.symbol_static(symbol, cdf);
        adapt(symbol, cdf);
    }

    #[inline(always)]
    pub(super) fn symbol_static(&mut self, symbol: usize, cdf: &[u16]) {
        let n = cdf.len() - 1;
        debug_assert!(n > 1 && symbol < n && cdf[n - 1] == CDF_TOTAL);
        // The decoder searches from high to low through the interval.
        // In a forward interval, the prefix before this symbol has width
        // range - upper, and this symbol's own width is upper - lower.
        let upper = if symbol == 0 {
            self.range
        } else {
            cutoff(self.range, cdf, symbol - 1)
        };
        let width = upper - cutoff(self.range, cdf, symbol);
        let shift = width.leading_zeros() - 16;
        self.low = (self.low + u64::from(self.range - upper)) << shift;
        self.range = width << shift;
        self.pending += shift as i32;

        // The lowest 16 bits contain the working interval. Each completed
        // byte above it may carry into earlier bytes.
        while self.pending >= 0 {
            let position = self.pending + 16;
            self.push_byte(self.low >> position);
            self.low &= (1 << position) - 1;
            self.pending -= 8;
        }
    }

    #[inline(always)]
    pub(super) fn bit(&mut self, value: bool) {
        let split = ((self.range >> 8) << 7) + MIN_SYMBOL_WIDTH;
        let width = if value {
            self.low += u64::from(self.range - split);
            split
        } else {
            self.range - split
        };
        let shift = width.leading_zeros() - 16;
        self.low <<= shift;
        self.range = width << shift;
        self.pending += shift as i32;
        while self.pending >= 0 {
            let position = self.pending + 16;
            self.push_byte(self.low >> position);
            self.low &= (1 << position) - 1;
            self.pending -= 8;
        }
    }

    #[inline(always)]
    pub(super) fn literal(&mut self, value: u32, bits: usize) {
        debug_assert!(bits <= u32::BITS as usize);
        for shift in (0..bits).rev() {
            self.bit((value >> shift) & 1 != 0);
        }
    }

    pub(super) fn uniform(&mut self, n: usize, value: usize) {
        debug_assert!(value < n);
        if n <= 1 {
            return;
        }
        let short_bits = (n - 1).ilog2();
        let half = 1usize << short_bits;
        let short_values = half - (n - half);
        let (code, bits) = if value < short_values {
            (value, short_bits)
        } else {
            (value + short_values, short_bits + 1)
        };
        self.literal(code as u32, bits as usize);
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        // The decoder expects a trailing one at the renormalization bit
        // position. Select the first point at or above low with that bit
        // set and all less significant bits zero. A normalized interval
        // has width at least 32768, so it always contains such a point.
        let end = ((self.low + ((1 << 14) - 1)) & !((1 << 15) - 1)) | (1 << 14);
        let position = self.pending + 16;
        self.push_byte(end >> position);
        if self.pending + 10 > 8 {
            self.push_byte((end >> (position - 8)) & 255);
        }
        self.bytes
    }

    #[inline(always)]
    fn push_byte(&mut self, value: u64) {
        debug_assert!(value < 512);
        let mut carry = value >> 8;
        if carry != 0 {
            for byte in self.bytes.iter_mut().rev() {
                let sum = u64::from(*byte) + carry;
                *byte = sum as u8;
                carry = sum >> 8;
                if carry == 0 {
                    break;
                }
            }
            debug_assert_eq!(carry, 0, "AV1 interval crossed the initial range");
        }
        self.bytes.push(value as u8);
    }
}

#[inline(always)]
fn cutoff(range: u32, cdf: &[u16], symbol: usize) -> u32 {
    let remaining = u32::from(CDF_TOTAL - cdf[symbol]);
    ((range >> 8) * (remaining >> 6) >> 1) + MIN_SYMBOL_WIDTH * (cdf.len() - symbol - 2) as u32
}

#[inline(always)]
fn adapt(symbol: usize, cdf: &mut [u16]) {
    let n = cdf.len() - 1;
    let m = n - 1;
    let count = cdf[n];
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + n.ilog2().min(2);
    #[cfg(target_arch = "aarch64")]
    if m >= 8 {
        // SAFETY: NEON is mandatory on aarch64 and m >= 8 guarantees cdf[..8] is in bounds.
        #[allow(unsafe_code)]
        unsafe {
            use std::arch::aarch64::*;
            const IDX: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            let ptr = cdf.as_mut_ptr();
            let v = vld1q_u16(ptr);
            let idx = vld1q_u16(IDX.as_ptr());
            let sym = vdupq_n_u16(symbol.min(u16::MAX as usize) as u16);
            let neg_rate = vdupq_n_s16(-(rate as i16));
            let total = vdupq_n_u16(CDF_TOTAL);
            let dec = vsubq_u16(v, vshlq_u16(v, neg_rate));
            let inc = vaddq_u16(v, vshlq_u16(vsubq_u16(total, v), neg_rate));
            let mask = vcltq_u16(idx, sym);
            vst1q_u16(ptr, vbslq_u16(mask, dec, inc));
        }
        let split = symbol.clamp(8, m);
        for boundary in &mut cdf[8..split] {
            *boundary -= *boundary >> rate;
        }
        for boundary in &mut cdf[split..m] {
            *boundary += (CDF_TOTAL - *boundary) >> rate;
        }
        cdf[n] = count + u16::from(count < 32);
        return;
    }
    let split = symbol.min(m);
    for boundary in &mut cdf[..split] {
        *boundary -= *boundary >> rate;
    }
    for boundary in &mut cdf[split..m] {
        *boundary += (CDF_TOTAL - *boundary) >> rate;
    }
    cdf[n] = count + u16::from(count < 32);
}

pub(super) struct RangeReader<'a> {
    input: &'a [u8],
    range: u32,
    code: u32,
    offset: usize,
}

impl<'a> RangeReader<'a> {
    pub(super) fn new(input: &'a [u8]) -> Self {
        let mut reader = Self {
            input,
            range: u32::from(CDF_TOTAL),
            code: 0,
            offset: 0,
        };
        reader.code = reader.take(15);
        reader
    }

    fn take(&mut self, bits: usize) -> u32 {
        let mut value = 0;
        for offset in self.offset..self.offset + bits {
            let byte = self.input.get(offset / 8).copied().unwrap_or(0);
            value = (value << 1) | u32::from((byte >> (7 - offset % 8)) & 1);
        }
        self.offset += bits;
        value
    }

    pub(super) fn symbol(&mut self, cdf: &mut [u16]) -> usize {
        let symbol = self.symbol_static(cdf);
        adapt(symbol, cdf);
        symbol
    }

    pub(super) fn symbol_static(&mut self, cdf: &[u16]) -> usize {
        let mut upper = self.range;
        for symbol in 0..cdf.len() - 1 {
            let lower = cutoff(self.range, cdf, symbol);
            if self.code < self.range - lower {
                let width = upper - lower;
                let shift = (width.leading_zeros() - 16) as usize;
                self.code = ((self.code - (self.range - upper)) << shift) | self.take(shift);
                self.range = width << shift;
                return symbol;
            }
            upper = lower;
        }
        unreachable!("the last symbol extends to the interval end")
    }

    pub(super) fn bit(&mut self) -> bool {
        self.symbol_static(&[1 << 14, CDF_TOTAL, 0]) != 0
    }

    pub(super) fn literal(&mut self, bits: usize) -> u32 {
        (0..bits).fold(0, |value, _| (value << 1) | u32::from(self.bit()))
    }

    pub(super) fn uniform(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let bits = (n - 1).ilog2() as usize;
        let short_values = (2 << bits) - n;
        let prefix = self.literal(bits) as usize;
        if prefix < short_values {
            prefix
        } else {
            2 * prefix - short_values + usize::from(self.bit())
        }
    }

    pub(super) fn has_data(&self) -> bool {
        self.offset - 15 < self.input.len().saturating_mul(8)
    }

    pub(super) fn trailing_bits(&self) -> bool {
        let consumed = self.offset - 15;
        self.input.len() == consumed / 8 + 1
            && self.input[consumed / 8] & (0xff >> (consumed % 8)) == 0x80 >> (consumed % 8)
    }
}
