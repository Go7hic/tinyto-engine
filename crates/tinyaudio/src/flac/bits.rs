use super::{invalid, io};

pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    buf: u64,
    avail: u8,
}

impl<'a> Reader<'a> {
    #[inline]
    pub fn new(bytes: &'a [u8]) -> Self {
        let mut reader = Self {
            bytes,
            pos: 0,
            buf: 0,
            avail: 0,
        };
        reader.refill();
        reader
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.avail <= 56 {
            if self.pos + 8 <= self.bytes.len() {
                let word = u64::from_be_bytes(
                    self.bytes[self.pos..self.pos + 8].try_into().unwrap(),
                );
                // Top-align newly loaded bits right after the `avail` bits already in `buf`,
                // masking off any partial trailing byte that isn't consumed into `pos`.
                let spare = 64 - self.avail;
                self.buf |= (word >> self.avail) & (!0u64 << (spare & 7));
                let bytes_added = usize::from(spare >> 3);
                self.pos += bytes_added;
                self.avail += (bytes_added as u8) << 3;
            } else {
                self.refill_slow();
            }
        }
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.avail <= 56 && self.pos < self.bytes.len() {
            self.buf |= u64::from(self.bytes[self.pos]) << (56 - self.avail);
            self.pos += 1;
            self.avail += 8;
        }
    }

    #[inline(always)]
    pub fn get(&mut self, width: u8) -> io::Result<u64> {
        if width == 0 {
            return Ok(0);
        }
        if width > 56 {
            let hi = self.get(32)?;
            let lo = self.get(width - 32)?;
            return Ok((hi << (width - 32)) | lo);
        }
        if self.avail < width {
            self.refill();
            if self.avail < width {
                return Err(invalid("truncated FLAC subframe"));
            }
        }
        let value = self.buf >> (64 - width);
        self.buf <<= width;
        self.avail -= width;
        Ok(value)
    }

    #[inline(always)]
    pub fn signed(&mut self, width: u8) -> io::Result<i64> {
        if width == 0 {
            return Ok(0);
        }
        if width <= 56 {
            if self.avail < width {
                self.refill();
                if self.avail < width {
                    return Err(invalid("truncated FLAC subframe"));
                }
            }
            let value = (self.buf as i64) >> (64 - width);
            self.buf <<= width;
            self.avail -= width;
            Ok(value)
        } else {
            let value = self.get(width)?;
            Ok(((value << (64 - width)) as i64) >> (64 - width))
        }
    }

    #[inline]
    pub fn unary(&mut self, limit: u32) -> io::Result<u32> {
        let mut count = 0u32;
        loop {
            if self.avail == 0 {
                self.refill();
                if self.avail == 0 {
                    return Err(invalid("truncated FLAC unary code"));
                }
            }
            let zeros = self.buf.leading_zeros() as u8;
            if zeros < self.avail {
                count += u32::from(zeros);
                if count > limit {
                    return Err(invalid("FLAC unary value out of range"));
                }
                let consume = zeros + 1;
                if consume == 64 {
                    self.buf = 0;
                } else {
                    self.buf <<= consume;
                }
                self.avail -= consume;
                return Ok(count);
            }
            count += u32::from(self.avail);
            if count > limit {
                return Err(invalid("FLAC unary value out of range"));
            }
            self.buf = 0;
            self.avail = 0;
        }
    }

    #[inline(always)]
    pub fn rice(&mut self, parameter: u8) -> io::Result<u32> {
        if self.avail <= 56 {
            self.refill();
        }
        let zeros = self.buf.leading_zeros() as u8;
        let width = zeros.saturating_add(1).saturating_add(parameter);
        let folded = if width < 64 && width <= self.avail {
            let rem = if parameter == 0 {
                0
            } else {
                (self.buf << (zeros + 1)) >> (64 - parameter)
            };
            self.buf <<= width;
            self.avail -= width;
            (u64::from(zeros) << parameter) | rem
        } else {
            self.rice_tail(parameter)?
        };
        if folded >= u64::from(u32::MAX) {
            return Err(invalid("FLAC residual out of range"));
        }
        Ok(folded as u32)
    }

    #[cold]
    fn rice_tail(&mut self, parameter: u8) -> io::Result<u64> {
        let zeros = self.unary(u32::MAX >> parameter)?;
        Ok((u64::from(zeros) << parameter) | self.get(parameter)?)
    }

    pub fn finish(self) -> io::Result<usize> {
        let rem = self.avail & 7;
        if rem != 0 && (self.buf >> (64 - rem)) != 0 {
            return Err(invalid("nonzero FLAC frame padding"));
        }
        Ok(self.pos - usize::from(self.avail >> 3))
    }
}

pub struct Writer {
    pub bytes: Vec<u8>,
    word: u64,
    used: u8,
}

impl Writer {
    #[inline]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            word: 0,
            used: 0,
        }
    }

    #[inline(always)]
    pub fn put(&mut self, value: u64, width: u8) {
        if width == 0 {
            return;
        }
        let mask = (1u64 << width) - 1;
        let value = value & mask;
        // Pending bits occupy the low end of word, up to the next full 64-bit write.
        let total = self.used + width;
        if total < 64 {
            self.word = (self.word << width) | value;
            self.used = total;
        } else {
            let rest = total - 64;
            let complete = (self.word << (width - rest)) | (value >> rest);
            self.bytes.extend_from_slice(&complete.to_be_bytes());
            self.word = value;
            self.used = rest;
        }
    }

    #[inline]
    pub fn unary(&mut self, mut zeros: u32) {
        while zeros >= 32 {
            self.put(0, 32);
            zeros -= 32;
        }
        self.put(1, zeros as u8 + 1);
    }

    #[inline(always)]
    pub fn rice(&mut self, value: u32, parameter: u8) {
        let zeros = value >> parameter;
        // Short Rice codes fit in one call, including the unary prefix.
        if zeros < 57 - u32::from(parameter) {
            let marker = 1u64 << parameter;
            self.put(
                marker | (u64::from(value) & (marker - 1)),
                zeros as u8 + 1 + parameter,
            );
        } else {
            self.unary(zeros);
            self.put(u64::from(value), parameter);
        }
    }

    #[inline]
    pub fn write_rice_slice(&mut self, samples: &[u32], parameter: u8) {
        let mut word = self.word;
        let mut used = self.used;
        let marker = 1u64 << parameter;
        let rem_mask = marker - 1;
        let fast_limit = 57 - u32::from(parameter);
        for &value in samples {
            let zeros = value >> parameter;
            if zeros < fast_limit {
                let width = zeros as u8 + 1 + parameter;
                let bits = marker | (u64::from(value) & rem_mask);
                let total = used + width;
                if total < 64 {
                    word = (word << width) | bits;
                    used = total;
                } else {
                    let rest = total - 64;
                    let complete = (word << (width - rest)) | (bits >> rest);
                    self.bytes.extend_from_slice(&complete.to_be_bytes());
                    word = bits;
                    used = rest;
                }
            } else {
                self.word = word;
                self.used = used;
                self.unary(zeros);
                self.put(u64::from(value), parameter);
                word = self.word;
                used = self.used;
            }
        }
        self.word = word;
        self.used = used;
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.used != 0 {
            let bytes = (self.word << (64 - self.used)).to_be_bytes();
            self.bytes
                .extend_from_slice(&bytes[..usize::from(self.used.div_ceil(8))]);
        }
        self.bytes
    }
}

#[test]
fn writer_packs_across_full_words_and_preserves_the_prefix() {
    let prefix = [0xff, 0xf8, 0xc0, 0x1c, 0x42];
    let mut writer = Writer::new(prefix.to_vec());
    let mut expected = prefix.to_vec();
    let mut pending = 0;
    let mut used = 0;
    let mut value = 0x875d9ae2d81ec64fu64;
    for width in (0..=57).chain((0..=57).rev()) {
        value = value.rotate_left(29) ^ 0x92ebadf81e77a269;
        writer.put(value, width);
        for bit in (0..width).rev() {
            pending = (pending << 1) | ((value >> bit) as u8 & 1);
            used += 1;
            if used == 8 {
                expected.push(pending);
                used = 0;
            }
        }
    }
    if used != 0 {
        expected.push(pending << (8 - used));
    }
    assert_eq!(writer.finish(), expected);
}

#[test]
fn rice_matches_separate_values_across_bit_offsets() {
    for offset in 0..8 {
        for parameter in 0..=30 {
            let values: Vec<_> = [0, 1, 3, 17, 31, 56, 57, 64]
                .into_iter()
                .filter_map(|zeros| {
                    let folded = (zeros << parameter) | ((1u64 << parameter) - 1);
                    (folded < u64::from(u32::MAX)).then_some(folded as u32)
                })
                .collect();
            let mut fast = Writer::new(Vec::new());
            let mut separate = Writer::new(Vec::new());
            fast.put(0, offset);
            separate.put(0, offset);
            for &folded in &values {
                fast.rice(folded, parameter);
                separate.unary(folded >> parameter);
                separate.put(u64::from(folded), parameter);
            }
            let bytes = fast.finish();
            assert_eq!(bytes, separate.finish());
            let mut reader = Reader::new(&bytes);
            reader.get(offset).unwrap();
            for folded in values {
                assert_eq!(reader.rice(parameter).unwrap(), folded);
            }
            assert_eq!(reader.finish().unwrap(), bytes.len());
        }
    }
}

const fn crc8_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut index = 0;
    while index < 256 {
        let mut crc = index as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ if crc & 0x80 != 0 { 7 } else { 0 };
            bit += 1;
        }
        table[index] = crc;
        index += 1;
    }
    table
}

pub fn crc8(bytes: &[u8]) -> u8 {
    const TABLE: [u8; 256] = crc8_table();
    let mut crc = 0u8;
    for &byte in bytes {
        crc = TABLE[usize::from(crc ^ byte)];
    }
    crc
}

const fn crc16_byte_table() -> [u16; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut crc = (index as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ if crc & 0x8000 != 0 { 0x8005 } else { 0 };
            bit += 1;
        }
        table[index] = crc;
        index += 1;
    }
    table
}

const fn crc16_slices() -> [[u16; 256]; 8] {
    let mut slices = [crc16_byte_table(); 8];
    let mut offset = 1;
    while offset < slices.len() {
        let mut index = 0;
        while index < 256 {
            let value = slices[offset - 1][index];
            slices[offset][index] = (value << 8) ^ slices[0][(value >> 8) as usize];
            index += 1;
        }
        offset += 1;
    }
    slices
}

fn crc16_table(bytes: &[u8], mut crc: u16) -> u16 {
    const TABLE: [[u16; 256]; 8] = crc16_slices();
    let (blocks, tail) = bytes.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in blocks {
        let [hi, lo] = crc.to_be_bytes();
        crc = TABLE[7][usize::from(a ^ hi)]
            ^ TABLE[6][usize::from(b ^ lo)]
            ^ TABLE[5][usize::from(c)]
            ^ TABLE[4][usize::from(d)]
            ^ TABLE[3][usize::from(e)]
            ^ TABLE[2][usize::from(f)]
            ^ TABLE[1][usize::from(g)]
            ^ TABLE[0][usize::from(h)];
    }
    for &byte in tail {
        crc = (crc << 8) ^ TABLE[0][usize::from((crc >> 8) as u8 ^ byte)];
    }
    crc
}

pub fn crc16(bytes: &[u8]) -> u16 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if bytes.len() >= 256
        && std::arch::is_aarch64_feature_detected!("aes")
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        let (blocks, tail) = bytes.as_chunks::<16>();
        // SAFETY: the runtime checks establish AES (including PMULL) and NEON.
        let prefix = unsafe { crate::crc16::fold_prefix::<false>(blocks) };
        return crc16_table(tail, crc16_table(&prefix, 0));
    }
    crc16_table(bytes, 0)
}

#[test]
fn crc16_matches_the_bitwise_polynomial_across_block_boundaries() {
    let data: Vec<_> = (0..1031).map(|at| (at * 61 + (at >> 5)) as u8).collect();
    for start in 0..8 {
        let mut expected = 0u16;
        for (offset, &byte) in data[start..].iter().enumerate() {
            expected ^= u16::from(byte) << 8;
            for _ in 0..8 {
                expected = (expected << 1) ^ if expected & 0x8000 != 0 { 0x8005 } else { 0 };
            }
            assert_eq!(crc16(&data[start..=start + offset]), expected);
        }
    }
    assert_eq!(crc16(&[]), 0);
}
