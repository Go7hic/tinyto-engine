//! HEVC bitstream primitives for headers and byte-aligned slice payloads.

#[derive(Clone, Default)]
pub(super) struct Bits {
    pub bytes: Vec<u8>,
    used: u8,
}

impl Bits {
    pub fn bit(&mut self, value: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        *self.bytes.last_mut().unwrap() |= u8::from(value) << (7 - self.used);
        self.used = (self.used + 1) & 7;
    }

    pub fn fixed(&mut self, width: u32, value: u64) {
        debug_assert!(width == 64 || value < 1 << width);
        for shift in (0..width).rev() {
            self.bit(value >> shift & 1 != 0);
        }
    }

    pub fn unsigned(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let width = code.ilog2();
        self.fixed(width, 0);
        self.fixed(width + 1, code);
    }

    pub fn signed(&mut self, value: i32) {
        self.unsigned(if value <= 0 {
            2 * value.unsigned_abs()
        } else {
            2 * value as u32 - 1
        });
    }

    pub fn align(&mut self) {
        self.bit(true);
        self.used = 0;
    }

    pub fn append_aligned(&mut self, fragment: &Self) {
        debug_assert_eq!(self.used, 0);
        self.bytes.extend_from_slice(&fragment.bytes);
        self.used = fragment.used;
    }

    pub fn nal(mut self, kind: u8) -> Vec<u8> {
        self.align();
        let mut nal = Vec::with_capacity(self.bytes.len() + 2);
        nal.extend_from_slice(&[kind << 1, 1]);
        let mut zeros = 0;
        for byte in self.bytes {
            if zeros == 2 && byte <= 3 {
                nal.push(3);
                zeros = 0;
            }
            nal.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        nal
    }
}
