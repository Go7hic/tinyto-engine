use super::{invalid, io};

pub struct Reader<'a> {
    bytes: &'a [u8],
    // Unconsumed bits are at the most significant end of the window.
    window: u64,
    available: u32,
    next: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            window: 0,
            available: 0,
            next: 0,
        }
    }

    pub fn position(&self) -> usize {
        self.next * 8 - self.available as usize
    }

    #[inline]
    pub fn read(&mut self, width: u32) -> io::Result<u32> {
        if width == 0 {
            return Ok(0);
        }
        if self.available < width {
            self.fill(width)?;
        }
        let value = (self.window >> (64 - width)) as u32;
        self.advance(width);
        Ok(value)
    }

    #[inline]
    fn fill(&mut self, width: u32) -> io::Result<()> {
        if self.fill_word() {
            Ok(())
        } else {
            self.fill_tail(width)
        }
    }

    #[inline]
    fn fill_word(&mut self) -> bool {
        let Some(bytes) = self.bytes.get(self.next..self.next + 4) else {
            return false;
        };
        // The refill follows a request for at most 32 bits.
        let word = u32::from_be_bytes(bytes.try_into().unwrap());
        self.window |= u64::from(word) << (32 - self.available);
        self.available += 32;
        self.next += 4;
        true
    }

    #[inline]
    pub fn peek_word(&mut self, width: u32) -> Option<u32> {
        if self.available < width && !self.fill_word() {
            return None;
        }
        Some((self.window >> 32) as u32)
    }

    #[cold]
    fn fill_tail(&mut self, width: u32) -> io::Result<()> {
        while self.available < width {
            let byte = *self
                .bytes
                .get(self.next)
                .ok_or_else(|| invalid("truncated ALAC packet"))?;
            self.window |= u64::from(byte) << (56 - self.available);
            self.available += 8;
            self.next += 1;
        }
        Ok(())
    }

    #[inline]
    pub fn advance(&mut self, width: u32) {
        self.window <<= width;
        self.available -= width;
    }

    pub fn signed(&mut self, width: u32) -> io::Result<i32> {
        Ok(signed(self.read(width)? as i32, width))
    }

    pub fn prefix(&mut self) -> io::Result<u32> {
        if self.available < 9 {
            let limit =
                ((self.bytes.len() - self.next) * 8 + self.available as usize).min(9) as u32;
            if self.available < limit {
                self.fill(limit)?;
            }
        }
        let ones = self.window.leading_ones().min(9);
        let width = ones + u32::from(ones < 9);
        if width > self.available {
            return Err(invalid("unterminated ALAC scalar"));
        }
        self.advance(width);
        Ok(ones)
    }

    pub fn finish(mut self) -> io::Result<()> {
        let padding = self.bytes.len() * 8 - self.position();
        if padding > 7 || self.read(padding as u32)? != 0 {
            return Err(invalid("invalid ALAC packet padding"));
        }
        Ok(())
    }
}

pub fn signed(value: i32, width: u32) -> i32 {
    let shift = 32 - width;
    (value << shift) >> shift
}

pub trait Sink {
    fn put(&mut self, value: u32, width: u32);
}

#[derive(Default)]
pub struct Cost(pub usize);

impl Sink for Cost {
    #[inline]
    fn put(&mut self, _value: u32, width: u32) {
        self.0 += width as usize;
    }
}

pub struct Writer {
    bytes: Vec<u8>,
    pending: u64,
    used: u32,
}

impl Writer {
    pub fn new(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            pending: 0,
            used: 0,
        }
    }

    pub fn copy(&mut self, source: &[u8], start: usize, end: usize) -> io::Result<()> {
        let offset = start / 8;
        let mut reader = Reader::new(&source[offset..]);
        reader.read((start % 8) as u32)?;
        let end = end - offset * 8;
        while reader.position() < end {
            let width = (end - reader.position()).min(32) as u32;
            self.put(reader.read(width)?, width);
        }
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.used != 0 {
            let bytes = ((self.pending as u32) << (32 - self.used)).to_be_bytes();
            self.bytes
                .extend_from_slice(&bytes[..self.used.div_ceil(8) as usize]);
        }
        self.bytes
    }
}

impl Sink for Writer {
    #[inline]
    fn put(&mut self, value: u32, width: u32) {
        let mask = (1u64 << width) - 1;
        self.pending = (self.pending << width) | (u64::from(value) & mask);
        self.used += width;
        if self.used >= 32 {
            self.used -= 32;
            let word = (self.pending >> self.used) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_refills_and_tracks_unaligned_reads() {
        let data = [0xd2, 0x75, 0x19, 0xec, 0x33, 0xfe, 0xab, 0x45, 0x5a];
        for len in 1..=data.len() {
            let mut reader = Reader::new(&data[..len]);
            let mut at = 0;
            for width in [3, 0, 9, 17, 32, 11] {
                let end = at + width as usize;
                if end > len * 8 {
                    assert!(reader.read(width).is_err());
                    assert_eq!(reader.position(), at);
                    break;
                }
                let expected = (at..end).fold(0u32, |value, bit| {
                    (value << 1) | u32::from((data[bit / 8] >> (7 - bit % 8)) & 1)
                });
                assert_eq!(reader.read(width).unwrap(), expected);
                assert_eq!(reader.position(), end);
                at = end;
            }
        }
    }

    #[test]
    fn writer_flushes_words_and_pads_partial_bytes() {
        let fields = [(3, 0), (0xd, 3), (0x121, 9), (0xf0a3_bcde, 32), (0x98, 8)];
        for len in 0..=fields.len() {
            let mut writer = Writer::new(0);
            let mut expected_bits = Vec::new();
            for &(value, width) in &fields[..len] {
                writer.put(value, width);
                expected_bits.extend((0..width).rev().map(|bit| ((value >> bit) & 1) as u8));
            }
            let expected: Vec<_> = expected_bits
                .chunks(8)
                .map(|bits| {
                    bits.iter()
                        .enumerate()
                        .fold(0, |byte, (at, bit)| byte | (bit << (7 - at)))
                })
                .collect();
            assert_eq!(writer.finish(), expected);
        }
    }

    #[test]
    fn prefix_handles_escape_and_truncated_tail() {
        let mut reader = Reader::new(&[0xff, 0xd0, 0x00]);
        assert_eq!(reader.prefix().unwrap(), 9);
        assert_eq!(reader.prefix().unwrap(), 1);
        assert_eq!(reader.prefix().unwrap(), 1);
        assert_eq!(reader.position(), 13);
        let mut truncated = Reader::new(&[0xff]);
        assert!(truncated.prefix().is_err());
        assert_eq!(truncated.position(), 0);
    }
}
