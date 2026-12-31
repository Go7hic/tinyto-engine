//! Header fields needed to wrap a single AV1 key frame in AVIF.

use super::{Color, WriteError};

pub(super) struct Settings {
    pub width: u32,
    pub height: u32,
    pub configuration: [u8; 4],
    pub color: Option<Color>,
    pub cdef: bool,
    pub restoration: bool,
    pub separate_uv: bool,
    pub monochrome: bool,
    pub full_range: bool,
}

pub(super) fn read(sequence: &[u8], frame: &[u8]) -> Result<Settings, WriteError> {
    use WriteError::{Configuration, UnsupportedSequence};

    let mut bits = Bits::new(sequence);
    let profile = bits.get(3)? as u8;
    if profile > 2 {
        return Err(Configuration);
    }
    let still = bits.flag()?;
    let reduced = bits.flag()?;
    if reduced && !still {
        return Err(Configuration);
    }
    if !reduced {
        // Timed sequences, initial display delays and operating-point
        // selection require additional interpretation in the AVIF container.
        if bits.flag()? || bits.flag()? || bits.get(5)? != 0 || bits.get(12)? != 0 {
            return Err(UnsupportedSequence);
        }
    }
    let level = bits.get(5)? as u8;
    let tier = !reduced && level > 7 && bits.flag()?;
    let width_bits = bits.get(4)? as usize + 1;
    let height_bits = bits.get(4)? as usize + 1;
    let max_width = bits.get(width_bits)? + 1;
    let max_height = bits.get(height_bits)? + 1;
    let frame_ids = !reduced && bits.flag()?;
    let frame_id_bits = if frame_ids {
        bits.get(4)? as usize + bits.get(3)? as usize + 3
    } else {
        0
    };
    bits.get(3)?; // Superblock size and intra prediction tools.
    let mut screen = 2;
    let mut integer_mv = 2;
    let mut order_hint_bits = 0;
    if !reduced {
        bits.get(4)?; // Inter-frame prediction tools.
        let order_hint = bits.flag()?;
        if order_hint {
            bits.get(2)?;
        }
        if !bits.flag()? {
            screen = bits.get(1)?;
        }
        if screen != 0 && !bits.flag()? {
            integer_mv = bits.get(1)?;
        }
        if order_hint {
            order_hint_bits = bits.get(3)? as usize + 1;
        }
    }
    let superres = bits.flag()?;
    let cdef = bits.flag()?;
    let restoration = bits.flag()?;

    let high_depth = bits.flag()?;
    let twelve = profile == 2 && high_depth && bits.flag()?;
    let monochrome = profile != 1 && bits.flag()?;
    let described = bits.flag()?;
    let (primaries, transfer, matrix) = if described {
        (
            bits.get(8)? as u16,
            bits.get(8)? as u16,
            bits.get(8)? as u16,
        )
    } else {
        (2, 2, 2)
    };
    let (full_range, sub_x, sub_y, chroma_position, separate_uv) = if monochrome {
        let full = bits.flag()?;
        (full, true, true, 0u8, false)
    } else {
        let (full_range, sub_x, sub_y) = if (primaries, transfer, matrix) == (1, 13, 0) {
            (true, false, false)
        } else {
            let full = bits.flag()?;
            match (profile, twelve) {
                (0, _) => (full, true, true),
                (1, _) => (full, false, false),
                (2, false) => (full, true, false),
                _ => {
                    let x = bits.flag()?;
                    (full, x, x && bits.flag()?)
                }
            }
        };
        let chroma_position = if sub_x && sub_y {
            bits.get(2)? as u8
        } else {
            0
        };
        if chroma_position == 3 {
            return Err(Configuration);
        }
        let separate_uv = bits.flag()?;
        (full_range, sub_x, sub_y, chroma_position, separate_uv)
    };
    bits.flag()?; // Film grain.
    bits.trailing()?;

    let mut frame = Bits::new(frame);
    if !reduced && frame.get(4)? != 0b0001 {
        return Err(UnsupportedSequence); // A displayed key frame, not a reference.
    }
    frame.flag()?; // Disable CDF updates.
    let screen_allowed = if screen == 2 {
        frame.flag()?
    } else {
        screen != 0
    };
    if screen_allowed && integer_mv == 2 {
        frame.flag()?;
    }
    frame.get(frame_id_bits)?;
    let override_size = !reduced && frame.flag()?;
    frame.get(order_hint_bits)?;
    let (width, height) = if override_size {
        (frame.get(width_bits)? + 1, frame.get(height_bits)? + 1)
    } else {
        (max_width, max_height)
    };
    if width > max_width || height > max_height {
        return Err(UnsupportedSequence);
    }
    // The AVIF ispe width describes the upscaled frame, so its value is the
    // width signalled before the optional AV1 super-resolution denominator.
    if superres && frame.flag()? {
        frame.get(3)?;
    }
    if frame.flag()? {
        frame.get(16)?;
        frame.get(16)?;
    }

    let flags = (u8::from(tier) << 7)
        | (u8::from(high_depth) << 6)
        | (u8::from(twelve) << 5)
        | (u8::from(monochrome) << 4)
        | (u8::from(sub_x) << 3)
        | (u8::from(sub_y) << 2)
        | chroma_position;
    Ok(Settings {
        width,
        height,
        configuration: [0x81, (profile << 5) | level, flags, 0],
        color: described.then_some(Color {
            primaries,
            transfer,
            matrix,
            full_range,
        }),
        cdef,
        restoration,
        separate_uv,
        monochrome,
        full_range,
    })
}

pub(crate) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn get(&mut self, count: usize) -> Result<u32, WriteError> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self.data.get(self.pos / 8).ok_or(WriteError::Sample)?;
            value = (value << 1) | u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Ok(value)
    }

    pub(crate) fn flag(&mut self) -> Result<bool, WriteError> {
        self.get(1).map(|n| n != 0)
    }

    pub(crate) fn signed(&mut self, count: usize) -> Result<i32, WriteError> {
        let value = self.get(count)?;
        let sign = 1u32 << (count - 1);
        Ok((value ^ sign) as i32 - sign as i32)
    }

    pub(crate) fn byte_aligned_body(mut self) -> Result<&'a [u8], WriteError> {
        if self.get((8 - self.pos % 8) % 8)? != 0 {
            return Err(WriteError::Sample);
        }
        Ok(&self.data[self.pos / 8..])
    }

    fn trailing(&mut self) -> Result<(), WriteError> {
        if !self.flag()? || self.get((8 - self.pos % 8) % 8)? != 0 {
            return Err(WriteError::Sample);
        }
        if self.data[self.pos / 8..].iter().any(|&byte| byte != 0) {
            return Err(WriteError::Sample);
        }
        Ok(())
    }
}
