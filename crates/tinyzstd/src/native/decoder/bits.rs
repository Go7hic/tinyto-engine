use super::invalid;
use std::io;

pub(super) struct ForwardBits<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> ForwardBits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    pub(super) fn consumed(&self) -> usize {
        self.position.div_ceil(8)
    }

    #[inline]
    pub(super) fn take(&mut self, width: u8) -> io::Result<usize> {
        if self.position + usize::from(width) > self.data.len() * 8 {
            return Err(invalid("truncated FSE distribution"));
        }
        let byte = self.position / 8;
        let shift = self.position % 8;
        let mut word = u16::from(self.data[byte]);
        if let Some(&next) = self.data.get(byte + 1) {
            word |= u16::from(next) << 8;
        }
        self.position += usize::from(width);
        Ok(usize::from((word >> shift) & ((1 << width) - 1)))
    }
}

pub(super) struct ReverseBits<'a> {
    pub(super) unread: &'a [u8],
    pub(super) word: u64,
    pub(super) buffered: u8,
}

impl<'a> ReverseBits<'a> {
    #[inline]
    pub(super) fn new(data: &'a [u8]) -> io::Result<Self> {
        let (&last, unread) = data
            .split_last()
            .filter(|(last, _)| **last != 0)
            .ok_or_else(|| invalid("missing reverse bitstream end marker"))?;
        Ok(Self {
            unread,
            word: u64::from(last),
            buffered: last.ilog2() as u8,
        })
    }

    #[inline(always)]
    pub(super) fn remaining(&self) -> usize {
        self.unread.len() * 8 + usize::from(self.buffered)
    }

    #[inline(always)]
    pub(super) fn refill_fast(&mut self) {
        if self.buffered < 32 {
            if let Some((unread, bytes)) = self.unread.split_last_chunk::<4>() {
                self.word = (self.word << 32) | u64::from(u32::from_le_bytes(*bytes));
                self.buffered += 32;
                self.unread = unread;
                return;
            }
            self.refill_tail();
        }
    }

    #[cold]
    fn refill_tail(&mut self) {
        while self.buffered <= 56 {
            let Some((&byte, unread)) = self.unread.split_last() else {
                break;
            };
            self.word = (self.word << 8) | u64::from(byte);
            self.buffered += 8;
            self.unread = unread;
        }
    }

    #[inline(always)]
    fn refill(&mut self, width: u8) {
        if self.buffered >= width {
            return;
        }
        if let Some((unread, bytes)) = self.unread.split_last_chunk::<4>() {
            self.word = (self.word << 32) | u64::from(u32::from_le_bytes(*bytes));
            self.buffered += 32;
            self.unread = unread;
            return;
        }
        while self.buffered < width {
            let Some((&byte, unread)) = self.unread.split_last() else {
                break;
            };
            self.word = (self.word << 8) | u64::from(byte);
            self.buffered += 8;
            self.unread = unread;
        }
    }

    #[inline(always)]
    pub(super) fn take(&mut self, width: u8) -> io::Result<usize> {
        if width == 0 {
            return Ok(0);
        }
        self.refill(width);
        self.buffered = self
            .buffered
            .checked_sub(width)
            .ok_or_else(|| invalid("truncated reverse bitstream"))?;
        Ok(((self.word >> self.buffered) & ((1u64 << width) - 1)) as usize)
    }

    #[inline(always)]
    pub(super) fn lookahead(&mut self, width: u8) -> usize {
        self.refill(width);
        let available = self.buffered.min(width);
        let value = (self.word >> (self.buffered - available)) & ((1u64 << available) - 1);
        (value << (width - available)) as usize
    }

    #[inline(always)]
    pub(super) fn skip_buffered(&mut self, width: u8) -> io::Result<()> {
        self.buffered = self
            .buffered
            .checked_sub(width)
            .ok_or_else(|| invalid("truncated Huffman code"))?;
        Ok(())
    }
}
