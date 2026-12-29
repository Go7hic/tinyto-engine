//! The GIF writer. Our own, because the rules about what a frame must carry are the point:
//!
//! - always GIF89a, with the logical screen the size of the animation;
//! - the global colour table padded to a power of two (at least two entries), omitted when no
//!   frame uses it;
//! - the loop extension iff the animation repeats, then the caller's blocks verbatim in order;
//! - a graphic control extension on each frame that needs one;
//! - sub-blocks of at most 255 bytes, then the trailer.
//!
//! Which frames must carry a transparent index (every Background-disposed frame, a cropped
//! first frame) is the planner's decision; the writer writes what it is given.

use crate::animation::{Block, PlayedDelay, Repeat};
use crate::source::{Disposal, Rect};

/// Keep original compressed image packets while rebuilding requested metadata.
/// Unknown extensions and bytes after the trailer are deliberately not copied.
pub(crate) fn source_packets(bytes: &[u8], repeat: Repeat, blocks: &[Block]) -> Option<Vec<u8>> {
    fn sub_blocks(bytes: &[u8], mut at: usize) -> Option<usize> {
        loop {
            let size = usize::from(*bytes.get(at)?);
            at = at.checked_add(1 + size)?;
            bytes.get(..at)?;
            if size == 0 {
                return Some(at);
            }
        }
    }
    let mut at = 13usize;
    if *bytes.get(10)? & 0x80 != 0 {
        at = at.checked_add(3usize << ((*bytes.get(10)? & 7) + 1))?;
    }
    let mut output = bytes.get(..at)?.to_vec();
    output[..6].copy_from_slice(b"GIF89a");
    if !matches!(repeat, Repeat::Once | Repeat::Times(0)) {
        output.extend_from_slice(&[0x21, 0xff, 11]);
        output.extend_from_slice(b"NETSCAPE2.0");
        output.extend_from_slice(&[3, 1]);
        push_u16(
            &mut output,
            match repeat {
                Repeat::Times(n) => n,
                _ => 0,
            },
        );
        output.push(0);
    }
    for block in blocks {
        output.extend_from_slice(&block.bytes);
    }
    loop {
        let start = at;
        match bytes.get(at)? {
            0x21 => {
                let label = *bytes.get(at + 1)?;
                at = sub_blocks(bytes, at + 2)?;
                if label == 0xf9 {
                    if at - start != 8 || bytes.get(start + 2) != Some(&4) {
                        return None;
                    }
                    output.extend_from_slice(&bytes[start..at]);
                }
            }
            0x2c => {
                let packed = *bytes.get(at + 9)?;
                at += 10;
                if packed & 0x80 != 0 {
                    at += 3usize << ((packed & 7) + 1);
                }
                at = sub_blocks(bytes, at.checked_add(1)?)?;
                output.extend_from_slice(bytes.get(start..at)?);
            }
            0x3b => {
                output.push(0x3b);
                return Some(output);
            }
            _ => return None,
        }
    }
}

/// A frame as it goes on the wire.
pub(crate) struct OutFrame {
    pub rect: Rect,
    pub delay: PlayedDelay,
    pub disposal: Disposal,
    pub transparent: Option<u8>,
    /// None: the global table.
    pub local: Option<Vec<[u8; 3]>>,
    pub min_code_size: u8,
    /// Packed LZW codes, not yet split into sub-blocks.
    pub data: Vec<u8>,
}

impl OutFrame {
    /// Descriptor, table, code size and framed LZW bytes, including a GCE.
    /// The writer can save eight bytes on a default single-frame file.
    pub(crate) fn wire_len(&self) -> usize {
        8 + 10
            + self
                .local
                .as_ref()
                .map_or(0, |table| table_bytes(table.len()))
            + 1
            + self.data.len()
            + self.data.len().div_ceil(255)
            + 1
    }
}

/// How many bits index a table of `entries` colours; a table holds at least two.
pub(crate) fn table_bits(entries: usize) -> u8 {
    let bits = usize::BITS - entries.saturating_sub(1).leading_zeros();
    (bits as u8).max(1)
}

/// Bytes of the colour table block of `entries` colours.
pub(crate) fn table_bytes(entries: usize) -> usize {
    3 << table_bits(entries)
}

pub(crate) struct Layout<'a> {
    pub canvas: (u16, u16),
    pub repeat: Repeat,
    pub blocks: &'a [Block],
    pub global: Option<&'a [[u8; 3]]>,
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Appends a colour table of 2^bits entries, padded with black.
fn push_table(out: &mut Vec<u8>, colours: &[[u8; 3]]) {
    for colour in colours {
        out.extend_from_slice(colour);
    }
    let padded = 1usize << table_bits(colours.len());
    out.resize(out.len() + 3 * (padded - colours.len()), 0);
}

pub(crate) fn write(layout: &Layout<'_>, frames: &[OutFrame]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GIF89a");
    push_u16(&mut out, layout.canvas.0);
    push_u16(&mut out, layout.canvas.1);
    // Colour resolution 8 bits; the table flag and size only when there is a table.
    let packed = 0x70
        | layout
            .global
            .map_or(0, |table| 0x80 | (table_bits(table.len()) - 1));
    out.push(packed);
    out.push(0);
    out.push(0);
    if let Some(table) = layout.global {
        push_table(&mut out, table);
    }

    match layout.repeat {
        Repeat::Once | Repeat::Times(0) => {}
        Repeat::Infinite | Repeat::Times(_) => {
            let count = match layout.repeat {
                Repeat::Times(count) => count,
                _ => 0,
            };
            out.extend_from_slice(&[0x21, 0xff, 11]);
            out.extend_from_slice(b"NETSCAPE2.0");
            out.extend_from_slice(&[3, 1]);
            push_u16(&mut out, count);
            out.push(0);
        }
    }
    for block in layout.blocks {
        out.extend_from_slice(&block.bytes);
    }

    // A missing GCE decodes to the default played delay and Keep disposal.
    let plain_still = matches!(frames, [frame]
        if layout.repeat.normalized() == Repeat::Once
            && frame.rect == Rect::full(layout.canvas.0, layout.canvas.1)
            && frame.delay == PlayedDelay::from_centiseconds(0)
            && frame.disposal == Disposal::Keep
            && frame.transparent.is_none());
    for frame in frames {
        if !plain_still {
            out.extend_from_slice(&[0x21, 0xf9, 4]);
            out.push(frame.disposal.code() << 2 | u8::from(frame.transparent.is_some()));
            push_u16(&mut out, frame.delay.centiseconds());
            out.push(frame.transparent.unwrap_or(0));
            out.push(0);
        }

        out.push(0x2c);
        push_u16(&mut out, frame.rect.x);
        push_u16(&mut out, frame.rect.y);
        push_u16(&mut out, frame.rect.w);
        push_u16(&mut out, frame.rect.h);
        match &frame.local {
            Some(table) => {
                out.push(0x80 | (table_bits(table.len()) - 1));
                push_table(&mut out, table);
            }
            None => out.push(0),
        }
        out.push(frame.min_code_size);
        for block in frame.data.chunks(255) {
            out.push(block.len() as u8);
            out.extend_from_slice(block);
        }
        out.push(0);
    }
    out.push(0x3b);
    out
}

/// Whether `bytes` is one extension block as a file holds it: introducer, label, sub-blocks, a
/// zero terminator, nothing after.
pub(crate) fn is_extension_block(bytes: &[u8]) -> bool {
    if bytes.len() < 3 || bytes[0] != 0x21 {
        return false;
    }
    let mut at = 2;
    loop {
        let Some(&len) = bytes.get(at) else {
            return false;
        };
        at += 1;
        if len == 0 {
            return at == bytes.len();
        }
        at += usize::from(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::BlockKind;

    #[test]
    fn table_sizes() {
        assert_eq!(table_bits(0), 1);
        assert_eq!(table_bits(2), 1);
        assert_eq!(table_bits(3), 2);
        assert_eq!(table_bits(256), 8);
        assert_eq!(table_bytes(5), 24);
    }

    #[test]
    fn extension_blocks_are_checked() {
        assert!(is_extension_block(&[0x21, 0xfe, 2, b'h', b'i', 0]));
        assert!(is_extension_block(&[0x21, 0xfe, 0]));
        assert!(!is_extension_block(&[0x21, 0xfe]));
        assert!(!is_extension_block(&[0x21, 0xfe, 2, b'h', 0]));
        assert!(!is_extension_block(&[0x21, 0xfe, 1, b'h', 0, 0]));
        assert!(!is_extension_block(&[0x2c, 0xfe, 0, 0]));
    }

    #[test]
    fn header_and_trailer() {
        let blocks = [Block {
            kind: BlockKind::Comment,
            bytes: vec![0x21, 0xfe, 1, b'x', 0],
        }];
        let global = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
        let layout = Layout {
            canvas: (300, 2),
            repeat: Repeat::Times(3),
            blocks: &blocks,
            global: Some(&global),
        };
        let bytes = write(&layout, &[]);
        assert_eq!(&bytes[..6], b"GIF89a");
        assert_eq!(&bytes[6..10], &[44, 1, 2, 0]);
        // Global table flag, 8 bit colour resolution, 4 entries.
        assert_eq!(bytes[10], 0x80 | 0x70 | 1);
        assert_eq!(&bytes[13..25], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0]);
        assert_eq!(&bytes[25..28], &[0x21, 0xff, 11]);
        assert_eq!(&bytes[39..46], &[3, 1, 3, 0, 0, 0x21, 0xfe]);
        assert_eq!(*bytes.last().unwrap(), 0x3b);
    }
}

#[cfg(test)]
mod wire_tests {
    use super::*;

    #[test]
    fn carried_metadata_does_not_require_an_otherwise_default_control() {
        use crate::animation::BlockKind;
        let blocks = [Block {
            kind: BlockKind::Comment,
            bytes: vec![0x21, 0xfe, 1, b'x', 0],
        }];
        let colours = [[255, 0, 0], [0, 0, 255]];
        let layout = Layout {
            canvas: (2, 1),
            repeat: Repeat::Once,
            blocks: &blocks,
            global: Some(&colours),
        };
        let frame = OutFrame {
            rect: Rect::full(2, 1),
            delay: PlayedDelay::from_centiseconds(10),
            disposal: Disposal::Keep,
            transparent: None,
            local: None,
            min_code_size: 2,
            data: crate::lzw::pack(&[4, 0, 1, 5], 2),
        };
        let bytes = write(&layout, &[frame]);
        assert!(!bytes.windows(3).any(|w| w == [0x21, 0xf9, 4]));
        let mut source = crate::Animation::builder(2, 1);
        source
            .push_pixels(
                vec![crate::Px::opaque(255, 0, 0), crate::Px::opaque(0, 0, 255)],
                PlayedDelay::from_centiseconds(10),
            )
            .unwrap();
        crate::verify::check(&bytes, &source.finish().unwrap(), &blocks).unwrap();
    }

    #[test]
    fn an_opaque_still_uses_the_default_control_values() {
        let global = [[255, 0, 0], [0, 0, 255]];
        for (repeat, delay, transparent, written_delay) in [
            (Repeat::Once, 10, None, 0),
            (Repeat::Once, 7, None, 7),
            (Repeat::Once, 10, Some(1), 10),
            (Repeat::Infinite, 10, None, 10),
        ] {
            let layout = Layout {
                canvas: (2, 1),
                repeat,
                blocks: &[],
                global: Some(&global),
            };
            let frame = OutFrame {
                rect: Rect::full(2, 1),
                delay: PlayedDelay::from_centiseconds(delay),
                disposal: Disposal::Keep,
                transparent,
                local: None,
                min_code_size: 2,
                data: crate::lzw::pack(&[4, 0, 1, 5], 2),
            };
            let bytes = write(&layout, &[frame]);
            let mut options = gif::DecodeOptions::new();
            options.set_color_output(gif::ColorOutput::Indexed);
            let mut decoder = options.read_info(&bytes[..]).unwrap();
            let decoded = decoder.read_next_frame().unwrap().unwrap();
            assert_eq!(decoded.delay, written_delay);
            assert_eq!(
                PlayedDelay::from_centiseconds(decoded.delay).centiseconds(),
                delay
            );
            assert_eq!(decoded.transparent, transparent);
            assert_eq!(&*decoded.buffer, &[0, 1]);
        }
    }

    #[test]
    fn measured_frame_bytes_match_actual_subblocks_and_local_table_padding() {
        for bytes in [0, 1, 254, 255, 256, 509, 510, 511, 1024] {
            for colours in [0, 1, 3, 4, 127, 255, 256] {
                let frame = OutFrame {
                    rect: Rect::full(3, 2),
                    delay: PlayedDelay::from_centiseconds(10),
                    disposal: Disposal::Keep,
                    transparent: Some(0),
                    local: (colours > 0).then(|| vec![[0, 0, 0]; colours]),
                    min_code_size: 2,
                    data: vec![0; bytes],
                };
                let global = [[0, 0, 0]; 2];
                let layout = Layout {
                    canvas: (3, 2),
                    repeat: Repeat::Once,
                    blocks: &[],
                    global: Some(&global),
                };
                let expected = frame.wire_len();
                let empty = write(&layout, &[]).len();
                assert_eq!(write(&layout, &[frame]).len() - empty, expected);
            }
        }
    }
}
