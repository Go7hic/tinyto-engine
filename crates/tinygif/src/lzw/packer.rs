//! Writes variable-width codes into bytes, least significant bit first, as GIF wants them.

pub(crate) struct BitPacker {
    out: Vec<u8>,
    bits: u32,
    held: u32,
}

impl BitPacker {
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        BitPacker {
            out: Vec::with_capacity(bytes),
            bits: 0,
            held: 0,
        }
    }

    /// Appends the low `width` (at most 16) bits of `code`.
    pub(crate) fn push(&mut self, code: u16, width: u8) {
        debug_assert!(width <= 16 && u32::from(code) < 1 << width);
        self.held |= u32::from(code) << self.bits;
        self.bits += u32::from(width);
        while self.bits >= 8 {
            self.out.push(self.held as u8);
            self.held >>= 8;
            self.bits -= 8;
        }
    }

    /// The bytes written, the last one padded with zero bits.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push(self.held as u8);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_pack_low_bits_first() {
        let mut packer = BitPacker::with_capacity(4);
        packer.push(0b101, 3);
        packer.push(0b11, 2);
        packer.push(0b1_0000_0001, 9);
        // 101, 11, then 9 bits from bit 5: 14 bits, two bytes.
        assert_eq!(packer.finish(), vec![0b0011_1101, 0b0010_0000]);
    }

    #[test]
    fn exact_bytes_leave_no_padding_byte() {
        let mut packer = BitPacker::with_capacity(2);
        packer.push(0xff, 8);
        packer.push(0xabc, 12);
        packer.push(0x0, 4);
        assert_eq!(packer.finish(), vec![0xff, 0xbc, 0x0a]);
    }

    #[test]
    fn twelve_bit_codes_cross_byte_boundaries() {
        let mut packer = BitPacker::with_capacity(8);
        for code in [0xfff, 0x001, 0x800, 0x7ff] {
            packer.push(code, 12);
        }
        assert_eq!(packer.finish(), vec![0xff, 0x1f, 0x00, 0x00, 0xf8, 0x7f]);
    }
}
