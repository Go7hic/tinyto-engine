use super::invalid;
use std::io;

pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        let mut reader = Self {
            bytes,
            byte_pos: 0,
            buf: 0,
            bits: 0,
        };
        reader.refill();
        reader.refill();
        reader
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.byte_pos + 4 <= self.bytes.len() {
            let word = u32::from_le_bytes(
                self.bytes[self.byte_pos..self.byte_pos + 4]
                    .try_into()
                    .unwrap(),
            );
            self.buf |= u64::from(word) << self.bits;
            self.byte_pos += 4;
            self.bits += 32;
            return;
        }
        self.refill_tail();
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self) {
        while self.bits <= 56 && self.byte_pos < self.bytes.len() {
            self.buf |= u64::from(self.bytes[self.byte_pos]) << self.bits;
            self.byte_pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
    pub(super) fn position(&self) -> usize {
        self.byte_pos * 8 - usize::from(self.bits)
    }

    #[inline(always)]
    pub(super) fn peek_raw(&self) -> u64 {
        self.buf
    }

    #[inline(always)]
    pub(super) fn peek(&self, width: u8) -> u32 {
        (self.buf as u32) & ((1u32 << width) - 1)
    }

    #[inline(always)]
    pub(super) fn advance(&mut self, width: u8) -> io::Result<()> {
        if width > self.bits {
            return Err(invalid("truncated Brotli bitstream"));
        }
        self.buf >>= width;
        self.bits -= width;
        if self.bits < 24 {
            self.refill();
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn take(&mut self, width: u8) -> io::Result<u32> {
        let value = self.peek(width);
        self.advance(width)?;
        Ok(value)
    }

    pub(super) fn align_zero(&mut self) -> io::Result<()> {
        let width = self.bits & 7;
        if self.take(width)? != 0 {
            return Err(invalid("invalid Brotli alignment padding"));
        }
        Ok(())
    }

    pub(super) fn aligned_bytes(&mut self, length: usize) -> io::Result<&'a [u8]> {
        self.align_zero()?;
        let offset = self.byte_pos - usize::from(self.bits / 8);
        let end = offset
            .checked_add(length)
            .ok_or_else(|| invalid("truncated uncompressed Brotli meta-block"))?;
        let bytes = self
            .bytes
            .get(offset..end)
            .ok_or_else(|| invalid("truncated uncompressed Brotli meta-block"))?;
        self.byte_pos = end;
        self.buf = 0;
        self.bits = 0;
        self.refill();
        self.refill();
        Ok(bytes)
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        self.align_zero()?;
        let offset = self.byte_pos - usize::from(self.bits / 8);
        if offset != self.bytes.len() {
            return Err(invalid("Brotli stream has trailing bytes"));
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Writer {
    bytes: Vec<u8>,
    word: u64,
    buffered: u8,
}

impl Writer {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            word: 0,
            buffered: 0,
        }
    }

    #[inline(always)]
    pub(super) fn put(&mut self, value: u32, width: u8) {
        debug_assert_eq!(value >> width, 0);
        self.word |= u64::from(value) << self.buffered;
        self.buffered += width;
        if self.buffered >= 32 {
            self.bytes
                .extend_from_slice(&(self.word as u32).to_le_bytes());
            self.word >>= 32;
            self.buffered -= 32;
        }
    }

    #[inline(always)]
    pub(super) fn bits(&self) -> usize {
        self.bytes.len() * 8 + usize::from(self.buffered)
    }

    fn align(&mut self) {
        let bytes = self.buffered.div_ceil(8);
        self.bytes
            .extend_from_slice(&self.word.to_le_bytes()[..usize::from(bytes)]);
        self.word = 0;
        self.buffered = 0;
    }

    pub(super) fn append_raw(&mut self, data: &[u8]) {
        self.align();
        self.bytes.extend_from_slice(data);
    }

    pub(super) fn append(&mut self, mut other: Self) {
        let pending = other.buffered;
        let word = other.word as u32;
        if self.buffered == 0 {
            if self.bytes.is_empty() {
                self.bytes = other.bytes;
            } else {
                self.bytes.append(&mut other.bytes);
            }
            self.word = u64::from(word);
            self.buffered = pending;
        } else {
            let shift = self.buffered;
            let rshift = 64 - shift;
            let mut carry = self.word;
            self.bytes.reserve(other.bytes.len() + 4);
            let chunks = other.bytes.chunks_exact(8);
            let rem = chunks.remainder();
            for chunk in chunks {
                let w = u64::from_le_bytes(chunk.try_into().unwrap());
                let out = carry | (w << shift);
                self.bytes.extend_from_slice(&out.to_le_bytes());
                carry = w >> rshift;
            }
            self.word = carry;
            for &b in rem {
                self.put(u32::from(b), 8);
            }
            self.put(word, pending);
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}
