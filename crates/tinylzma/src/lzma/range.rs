use std::io;
use std::sync::OnceLock;

const NORMALIZE: u32 = 1 << 24;
const TOTAL: u16 = 1 << 11;
pub(super) const HALF: u16 = TOTAL / 2;
pub(super) const BIT_PRICE: u32 = 64;

pub(super) fn price_table() -> &'static [u16; TOTAL as usize] {
    static PRICES: OnceLock<[u16; TOTAL as usize]> = OnceLock::new();
    PRICES.get_or_init(|| {
        std::array::from_fn(|probability| {
            (-((probability.max(1) as f64) / f64::from(TOTAL)).log2() * f64::from(BIT_PRICE))
                .round() as u16
        })
    })
}

pub(super) struct Price {
    pub(super) total: u32,
    costs: &'static [u16; TOTAL as usize],
}

impl Price {
    #[inline(always)]
    pub(super) fn new(costs: &'static [u16; TOTAL as usize]) -> Self {
        Self { total: 0, costs }
    }

    #[inline(always)]
    pub(super) fn bit(&mut self, probability: u16, expected: u32) {
        let p = if expected == 0 {
            probability
        } else {
            TOTAL - probability
        };
        self.total += u32::from(self.costs[usize::from(p)]);
    }

    #[inline(always)]
    pub(super) fn direct(&mut self, bits: u32) {
        self.total += bits * BIT_PRICE;
    }

    #[inline(always)]
    pub(super) fn tree_3(&mut self, model: &[u16; 8], expected: u32) {
        let b2 = (expected >> 2) & 1;
        self.bit(model[1], b2);
        let n = (2 + b2) as usize;
        let b1 = (expected >> 1) & 1;
        self.bit(model[n], b1);
        let n = (n << 1) + b1 as usize;
        self.bit(model[n], expected & 1);
    }

    #[inline(always)]
    pub(super) fn tree_6(&mut self, model: &[u16; 64], expected: u32) {
        let mut node = 1usize;
        let b = (expected >> 5) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 4) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        self.bit(model[node], expected & 1);
    }

    #[inline(always)]
    pub(super) fn tree_8(&mut self, model: &[u16], expected: u32) {
        let model = &model[..256];
        let mut node = 1usize;
        let b = (expected >> 7) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 6) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 5) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 4) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        self.bit(model[node], expected & 1);
    }

    #[inline(always)]
    pub(super) fn reverse_tree_4(&mut self, model: &[u16; 16], expected: u32) {
        let mut node = 1usize;
        let b = expected & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(model[node], b);
    }
}

pub(super) struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    truncated: bool,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> io::Result<Self> {
        let Some((&0, rest)) = bytes.split_first() else {
            return Err(super::invalid("invalid LZMA range header"));
        };
        let (head, bytes) = rest
            .split_at_checked(4)
            .ok_or_else(|| super::invalid("truncated LZMA range header"))?;
        let code = u32::from_be_bytes(head.try_into().unwrap());
        if code == u32::MAX {
            return Err(super::invalid("invalid LZMA range state"));
        }
        Ok(Self {
            bytes,
            pos: 0,
            range: u32::MAX,
            code,
            truncated: false,
        })
    }

    #[inline(always)]
    pub(super) fn is_truncated(&self) -> bool {
        self.truncated
    }

    #[inline(always)]
    fn normalize(&mut self) {
        if self.range < NORMALIZE {
            if self.pos < self.bytes.len() {
                self.range <<= 8;
                self.code = (self.code << 8) | u32::from(self.bytes[self.pos]);
                self.pos += 1;
            } else {
                self.truncated = true;
                self.range <<= 8;
                self.code <<= 8;
            }
        }
    }

    pub(super) fn finish(&self) -> io::Result<()> {
        if self.truncated {
            return Err(super::invalid("truncated LZMA range data"));
        }
        if self.code != 0 || self.pos != self.bytes.len() {
            return Err(super::invalid(
                "LZMA range data did not end at the chunk boundary",
            ));
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn bit(&mut self, probability: &mut u16) -> u32 {
        let prob = *probability;
        let bound = (self.range >> 11) * u32::from(prob);
        let value = if self.code < bound {
            self.range = bound;
            *probability = prob + ((TOTAL - prob) >> 5);
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *probability = prob - (prob >> 5);
            1
        };
        self.normalize();
        value
    }

    #[inline(always)]
    pub(super) fn direct(&mut self, bits: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..bits {
            self.range >>= 1;
            value <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                value |= 1;
            }
            self.normalize();
        }
        value
    }

    #[inline(always)]
    pub(super) fn tree_3(&mut self, model: &mut [u16; 8]) -> u32 {
        let mut node = 1usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        (node - 8) as u32
    }

    #[inline(always)]
    pub(super) fn tree_6(&mut self, model: &mut [u16; 64]) -> u32 {
        let mut node = 1usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        (node - 64) as u32
    }

    #[inline(always)]
    pub(super) fn tree_8(&mut self, model: &mut [u16]) -> u32 {
        let model = &mut model[..256];
        let mut node = 1usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        node = (node << 1) | self.bit(&mut model[node]) as usize;
        (node - 256) as u32
    }

    #[inline(always)]
    pub(super) fn reverse_tree_4(&mut self, model: &mut [u16; 16]) -> u32 {
        let mut node = 1usize;
        let b0 = self.bit(&mut model[node]);
        node = (node << 1) | b0 as usize;
        let b1 = self.bit(&mut model[node]);
        node = (node << 1) | b1 as usize;
        let b2 = self.bit(&mut model[node]);
        node = (node << 1) | b2 as usize;
        let b3 = self.bit(&mut model[node]);
        b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)
    }

    #[inline(always)]
    pub(super) fn reverse_tree(&mut self, model: &mut [u16; 32], bits: u32) -> u32 {
        let mut node = 1usize;
        let mut value = 0u32;
        for shift in 0..bits {
            let bit = self.bit(&mut model[node]);
            node = (node << 1) | bit as usize;
            value |= bit << shift;
        }
        value
    }
}

pub(super) struct Encoder {
    bytes: Vec<u8>,
    range: u32,
    low: u64,
    pending: usize,
    cache: u8,
}

impl Encoder {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            range: u32::MAX,
            low: 0,
            pending: 1,
            cache: 0,
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low = self.low as u32;
        let carry = (self.low >> 32) as u8;
        if low < 0xff00_0000 || carry != 0 {
            self.bytes.push(self.cache.wrapping_add(carry));
            if self.pending > 1 {
                self.bytes.resize(
                    self.bytes.len() + self.pending - 1,
                    0xffu8.wrapping_add(carry),
                );
            }
            self.cache = (low >> 24) as u8;
            self.pending = 0;
        }
        self.pending += 1;
        self.low = u64::from(low << 8);
    }

    #[inline(always)]
    fn normalize(&mut self) {
        if self.range < NORMALIZE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    pub(super) fn buffered_bytes(&self) -> usize {
        self.bytes.len() + self.pending
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.bytes
    }

    #[inline(always)]
    pub(super) fn bit(&mut self, probability: &mut u16, expected: u32) {
        let prob = *probability;
        let bound = (self.range >> 11) * u32::from(prob);
        if expected == 0 {
            self.range = bound;
            *probability = prob + ((TOTAL - prob) >> 5);
        } else {
            self.low += u64::from(bound);
            self.range -= bound;
            *probability = prob - (prob >> 5);
        }
        self.normalize();
    }

    #[inline(always)]
    pub(super) fn direct(&mut self, bits: u32, expected: u32) {
        for shift in (0..bits).rev() {
            self.range >>= 1;
            if (expected >> shift) & 1 != 0 {
                self.low += u64::from(self.range);
            }
            self.normalize();
        }
    }

    #[inline(always)]
    pub(super) fn tree_3(&mut self, model: &mut [u16; 8], expected: u32) {
        let b2 = (expected >> 2) & 1;
        self.bit(&mut model[1], b2);
        let n = (2 + b2) as usize;
        let b1 = (expected >> 1) & 1;
        self.bit(&mut model[n], b1);
        let n = (n << 1) + b1 as usize;
        self.bit(&mut model[n], expected & 1);
    }

    #[inline(always)]
    pub(super) fn tree_6(&mut self, model: &mut [u16; 64], expected: u32) {
        let mut node = 1usize;
        let b = (expected >> 5) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 4) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        self.bit(&mut model[node], expected & 1);
    }

    #[inline(always)]
    pub(super) fn tree_8(&mut self, model: &mut [u16], expected: u32) {
        let model = &mut model[..256];
        let mut node = 1usize;
        let b = (expected >> 7) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 6) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 5) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 4) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        self.bit(&mut model[node], expected & 1);
    }

    #[inline(always)]
    pub(super) fn reverse_tree_4(&mut self, model: &mut [u16; 16], expected: u32) {
        let mut node = 1usize;
        let b = expected & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 1) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 2) & 1;
        self.bit(&mut model[node], b);
        node = (node << 1) + b as usize;
        let b = (expected >> 3) & 1;
        self.bit(&mut model[node], b);
    }

    #[inline(always)]
    pub(super) fn reverse_tree(&mut self, model: &mut [u16; 32], bits: u32, expected: u32) {
        let mut node = 1usize;
        for shift in 0..bits {
            let bit = (expected >> shift) & 1;
            self.bit(&mut model[node], bit);
            node = (node << 1) + bit as usize;
        }
    }
}
