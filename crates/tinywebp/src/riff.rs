//! Shared RIFF chunk parsing for WebP pictures and frames.

pub(super) const ANIMATION_FLAG: u8 = 0x02;
pub(super) const ALPHA_FLAG: u8 = 0x10;

pub(super) struct Extended<'a> {
    pub(super) canvas: (usize, usize),
    pub(super) flags: u8,
    pub(super) chunks: &'a [u8],
}

impl<'a> Extended<'a> {
    pub(super) fn read(source: &'a [u8]) -> Option<Self> {
        let mut chunks = body(source)?;
        let extended = Chunk::take(&mut chunks)?;
        let [flags, 0, 0, 0, width @ .., h0, h1, h2] = *extended.payload.first_chunk::<10>()?
        else {
            return None;
        };
        if extended.tag != *b"VP8X" || extended.payload.len() != 10 || flags & 0xc1 != 0 {
            return None;
        }
        let canvas = (read_u24(width) + 1, read_u24([h0, h1, h2]) + 1);
        if canvas.0.checked_mul(canvas.1)? > u32::MAX as usize {
            return None;
        }
        Some(Self {
            canvas,
            flags,
            chunks,
        })
    }
}

pub(super) fn body(source: &[u8]) -> Option<&[u8]> {
    let [b'R', b'I', b'F', b'F', size @ .., b'W', b'E', b'B', b'P'] =
        *source.first_chunk::<12>()?
    else {
        return None;
    };
    (u32::from_le_bytes(size) as usize == source.len() - 8).then_some(&source[12..])
}

pub(super) struct Chunk<'a> {
    pub(super) tag: [u8; 4],
    pub(super) payload: &'a [u8],
    pub(super) whole: &'a [u8],
}

impl<'a> Chunk<'a> {
    pub(super) fn take(trailing: &mut &'a [u8]) -> Option<Self> {
        let [a, b, c, d, size @ ..] = *trailing.first_chunk::<8>()?;
        let size = u32::from_le_bytes(size) as usize;
        let end = 8usize.checked_add(size)?;
        let (whole, rest) = trailing.split_at_checked(end.checked_add(size & 1)?)?;
        if size & 1 != 0 && whole[end] != 0 {
            return None;
        }
        *trailing = rest;
        Some(Self {
            tag: [a, b, c, d],
            payload: &whole[8..end],
            whole,
        })
    }

    pub(super) fn write_replacement(&self, output: &mut Vec<u8>, data: &[u8]) {
        write_header(output, &self.tag, data.len());
        output.extend_from_slice(data);
        output.resize(output.len() + (data.len() & 1), 0);
    }
}

pub(super) fn read_u24(bytes: [u8; 3]) -> usize {
    let [a, b, c] = bytes;
    u32::from_le_bytes([a, b, c, 0]) as usize
}

pub(super) fn write_header(output: &mut Vec<u8>, tag: &[u8; 4], size: usize) {
    output.extend_from_slice(tag);
    output.extend_from_slice(&(size as u32).to_le_bytes());
}

pub(super) fn set_riff_size(output: &mut [u8]) {
    let size = (output.len() - 8) as u32;
    output[4..8].copy_from_slice(&size.to_le_bytes());
}

pub(super) fn vp8_dimensions(payload: &[u8]) -> Option<(usize, usize)> {
    let header = payload.first_chunk::<10>()?;
    let width = usize::from(u16::from_le_bytes([header[6], header[7]]) & 0x3fff);
    let height = usize::from(u16::from_le_bytes([header[8], header[9]]) & 0x3fff);
    (header[0] & 1 == 0 && header[3..6] == [0x9d, 0x01, 0x2a] && width != 0 && height != 0)
        .then_some((width, height))
}
