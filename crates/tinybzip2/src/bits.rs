use super::{invalid, io};

pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self::with_position(bytes, 0)
    }

    pub(super) fn with_position(bytes: &'a [u8], bit_pos: usize) -> Self {
        let byte_pos = bit_pos / 8;
        if byte_pos >= bytes.len() {
            return Self {
                bytes,
                byte_pos: bytes.len(),
                buf: 0,
                bits: 0,
            };
        }
        let bit_rem = (bit_pos & 7) as u8;
        let mut reader = Self {
            bytes,
            byte_pos,
            buf: 0,
            bits: 0,
        };
        reader.refill();
        if bit_rem != 0 {
            reader.buf <<= bit_rem;
            reader.bits -= bit_rem;
        }
        reader
    }

    #[inline(always)]
    pub(super) fn bit_pos(&self) -> usize {
        self.byte_pos * 8 - usize::from(self.bits)
    }

    #[inline(always)]
    pub(super) fn refill(&mut self) {
        if self.bits >= 56 {
            return;
        }
        if self.byte_pos + 8 <= self.bytes.len() {
            let add_bytes = usize::from((64 - self.bits) >> 3);
            let add_bits = (add_bytes as u8) << 3;
            let word = u64::from_be_bytes(
                self.bytes[self.byte_pos..self.byte_pos + 8]
                    .try_into()
                    .unwrap(),
            );
            self.buf |= (word >> (64 - add_bits)) << (64 - self.bits - add_bits);
            self.byte_pos += add_bytes;
            self.bits += add_bits;
        } else {
            while self.bits <= 56 && self.byte_pos < self.bytes.len() {
                self.buf |= u64::from(self.bytes[self.byte_pos]) << (56 - self.bits);
                self.byte_pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    pub(super) fn peek_20(&mut self) -> io::Result<u32> {
        if self.bits < 20 {
            self.refill();
            if self.bits < 20 {
                return Err(invalid("truncated bzip2 bitstream"));
            }
        }
        Ok((self.buf >> 44) as u32)
    }

    #[inline(always)]
    pub(super) fn consume(&mut self, width: u8) {
        self.buf <<= width;
        self.bits -= width;
    }

    #[inline(always)]
    pub(super) fn get(&mut self, width: u8) -> io::Result<u64> {
        if width == 0 {
            return Ok(0);
        }
        debug_assert!(width <= 56);
        if self.bits < width {
            self.refill();
            if self.bits < width {
                return Err(invalid("truncated bzip2 bitstream"));
            }
        }
        let value = self.buf >> (64 - width);
        self.buf <<= width;
        self.bits -= width;
        Ok(value)
    }
}

pub(super) struct Writer {
    pub(super) bytes: Vec<u8>,
    pending: u64,
    used: u8,
}

impl Writer {
    pub(super) fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            pending: 0,
            used: 0,
        }
    }

    #[inline(always)]
    pub(super) fn put(&mut self, value: u64, width: u8) {
        if width == 0 {
            return;
        }
        debug_assert!(width <= 56);
        let mask = (1u64 << width) - 1;
        self.put_masked(value & mask, width);
    }

    #[inline(always)]
    pub(super) fn put_masked(&mut self, value: u64, width: u8) {
        debug_assert!(width >= 1 && width <= 56);
        let free = 64 - self.used;
        if width < free {
            self.pending |= value << (free - width);
            self.used += width;
        } else {
            let overflow = width - free;
            let full = self.pending | (value >> overflow);
            self.bytes.extend_from_slice(&full.to_be_bytes());
            self.pending = if overflow == 0 {
                0
            } else {
                value << (64 - overflow)
            };
            self.used = overflow;
        }
    }

    pub(super) fn copy(&mut self, bytes: &[u8], mut start: usize, end: usize) -> io::Result<()> {
        if end < start || end > bytes.len() * 8 {
            return Err(invalid("truncated bzip2 bitstream"));
        }
        if start == end {
            return Ok(());
        }
        let start_bit = start & 7;
        if start_bit != 0 {
            let take = (8 - start_bit).min(end - start);
            let byte = bytes[start / 8];
            let bits = (byte << start_bit) >> (8 - take);
            self.put_masked(u64::from(bits), take as u8);
            start += take;
            if start == end {
                return Ok(());
            }
        }

        let byte_start = start / 8;
        let full_bytes = (end - start) / 8;
        let tail_bits = (end - start) & 7;
        let slice = &bytes[byte_start..byte_start + full_bytes];

        if full_bytes > 0 {
            let flush = usize::from(self.used >> 3);
            if flush > 0 {
                let buf = self.pending.to_be_bytes();
                self.bytes.extend_from_slice(&buf[..flush]);
                self.pending <<= flush * 8;
                self.used &= 7;
            }
            if self.used == 0 {
                self.bytes.extend_from_slice(slice);
            } else {
                let rshift = self.used;
                let lshift = 64 - rshift;
                self.bytes.reserve(full_bytes + 8);
                let mut acc = self.pending;
                let chunks = slice.chunks_exact(8);
                for chunk in chunks.clone() {
                    let word = u64::from_be_bytes(chunk.try_into().unwrap());
                    let out = acc | (word >> rshift);
                    self.bytes.extend_from_slice(&out.to_be_bytes());
                    acc = word << lshift;
                }
                self.pending = acc;
                for &b in chunks.remainder() {
                    self.put_masked(u64::from(b), 8);
                }
            }
        }

        if tail_bits > 0 {
            let tail = u64::from(bytes[byte_start + full_bytes] >> (8 - tail_bits));
            self.put_masked(tail, tail_bits as u8);
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> (Vec<u8>, usize) {
        let bits = 8 * self.bytes.len() + usize::from(self.used);
        let full_bytes = usize::from(self.used.div_ceil(8));
        if full_bytes > 0 {
            let buf = self.pending.to_be_bytes();
            self.bytes.extend_from_slice(&buf[..full_bytes]);
        }
        (self.bytes, bits)
    }
}
