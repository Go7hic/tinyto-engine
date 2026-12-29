//! Reading a GIF: `gif` 0.14 decodes the container and the LZW streams (it is fuzzed upstream),
//! a small scanner of our own copies the extension blocks as they appear in the file, and
//! `Screen` composes what a viewer would see.
//!
//! Frames are kept twice, on purpose: composed (what the encoder plans against) and as stored
//! (`SourceStructure`, what Exact replays when its own plan cannot be stored).
//!
//! Strictness: a file that `gif` cannot read to the end is an error, truncated or not. A frame
//! whose rectangle lies wholly outside the canvas, or has no area, is malformed; one that
//! reaches past the canvas is clipped, as every viewer does.

use std::io::ErrorKind;
use std::num::NonZeroU64;

use crate::animation::{
    Animation, Block, BlockKind, DecodeLimits, PlayedDelay, Px, Repeat, ICC_ID, XMP_ID,
};
use crate::screen::Screen;
use crate::source::{Disposal, Rect, SourceFrame, SourceStructure, Table};
use crate::{DecodeError, Error};

/// What the scanner finds between a file's header and its trailer.
pub(crate) struct Scan {
    pub blocks: Vec<Block>,
    pub repeat: Option<Repeat>,
    loop_after_image: bool,
}

/// Index after the sub-blocks that start at `at`, or None when the data ends first.
fn skip_sub_blocks(bytes: &[u8], mut at: usize) -> Option<usize> {
    loop {
        let len = usize::from(*bytes.get(at)?);
        at += 1 + len;
        if len == 0 {
            return (at <= bytes.len()).then_some(at);
        }
    }
}

/// Walks the block structure and copies every extension that is not a graphic control. It stops
/// quietly where the structure stops making sense: `gif` is the one that judges the file.
pub(crate) fn scan(bytes: &[u8]) -> Scan {
    let mut scan = Scan {
        blocks: Vec::new(),
        repeat: None,
        loop_after_image: false,
    };
    if bytes.len() < 13 {
        return scan;
    }
    let mut at = 13;
    if bytes[10] & 0x80 != 0 {
        at += 3 << ((bytes[10] & 7) + 1);
    }
    let mut image_seen = false;
    while let Some(&introducer) = bytes.get(at) {
        match introducer {
            0x21 => {
                if bytes.get(at + 1).is_none() {
                    break;
                }
                let Some(end) = skip_sub_blocks(bytes, at + 2) else {
                    break;
                };
                classify(&bytes[at..end], &mut scan, image_seen);
                at = end;
            }
            0x2c => {
                image_seen = true;
                let Some(&packed) = bytes.get(at + 9) else {
                    break;
                };
                at += 10;
                if packed & 0x80 != 0 {
                    at += 3 << ((packed & 7) + 1);
                }
                // Minimum code size, then the data.
                match skip_sub_blocks(bytes, at + 1) {
                    Some(end) => at = end,
                    None => break,
                }
            }
            _ => break,
        }
    }
    scan
}

/// What an extension block is to us.
pub(crate) enum Classified {
    /// A block to carry along.
    Kept(BlockKind),
    /// The loop extension: the animation's repeat.
    Loop(Repeat),
    /// A graphic control, or a label with no kind to carry.
    Other,
}

/// Classifies one whole extension block (introducer to terminator).
pub(crate) fn classify_extension(extension: &[u8]) -> Classified {
    match extension.get(1) {
        Some(0x01) => Classified::Kept(BlockKind::PlainText),
        Some(0xfe) => Classified::Kept(BlockKind::Comment),
        Some(0xff) if extension.get(2) == Some(&11) && extension.len() >= 14 => {
            let mut id = [0u8; 11];
            id.copy_from_slice(&extension[3..14]);
            if &id == b"NETSCAPE2.0"
                && extension.len() >= 19
                && extension[14] == 3
                && extension[15] == 1
            {
                let count = u16::from_le_bytes([extension[16], extension[17]]);
                return Classified::Loop(if count == 0 {
                    Repeat::Infinite
                } else {
                    Repeat::Times(count)
                });
            }
            Classified::Kept(if &id == ICC_ID {
                BlockKind::Icc
            } else if &id == XMP_ID {
                BlockKind::Xmp
            } else {
                BlockKind::App { id }
            })
        }
        _ => Classified::Other,
    }
}

fn classify(extension: &[u8], scan: &mut Scan, image_seen: bool) {
    match classify_extension(extension) {
        Classified::Kept(kind) => scan.blocks.push(Block {
            kind,
            bytes: extension.to_vec(),
        }),
        Classified::Loop(repeat) => {
            if image_seen {
                // gif reads loop settings only before the first image; ImageIO
                // also reads later settings. Moving one to the header can change
                // playback. Keep the caller's original file in that case.
                scan.loop_after_image = true;
            } else {
                // Multiple header settings use the last value, as in gif and
                // ImageIO. Canonical output needs only that effective setting.
                scan.repeat = Some(repeat);
            }
        }
        Classified::Other => {}
    }
}

fn map_error(error: gif::DecodingError) -> Error {
    use gif::DecodingError as E;
    Error::Decode(match error {
        E::UnexpectedEof => DecodeError::Truncated,
        E::Io(io) if io.kind() == ErrorKind::UnexpectedEof => DecodeError::Truncated,
        E::MemoryLimit | E::OutOfMemory => DecodeError::LimitExceeded { what: "memory" },
        E::Format(format) if format.to_string().contains("truncated") => DecodeError::Truncated,
        E::LzwError(_) => DecodeError::Malformed("invalid LZW data"),
        _ => DecodeError::Malformed("invalid GIF data"),
    })
}

fn to_table(bytes: &[u8]) -> Vec<[u8; 3]> {
    bytes.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// Makes a frame's table and indices canonical (see `SourceFrame`). Returns the transparent
/// index to use; the table grows if the transparent index lay past it.
fn canonicalize(
    indices: &mut [u8],
    table: &mut Vec<[u8; 3]>,
    transparent: Option<u8>,
) -> Option<u8> {
    let len = table.len();
    let outside = |index: u8| usize::from(index) >= len && Some(index) != transparent;
    let has_outside = indices.iter().any(|&index| outside(index));
    let transparent = transparent.or(has_outside.then_some(len as u8));
    if let Some(t) = transparent {
        if usize::from(t) >= table.len() {
            table.resize(usize::from(t) + 1, [0, 0, 0]);
        }
        if has_outside {
            for index in indices.iter_mut() {
                if outside(*index) {
                    *index = t;
                }
            }
        }
    }
    transparent
}

pub(crate) fn disposal_of(method: gif::DisposalMethod) -> Disposal {
    match method {
        gif::DisposalMethod::Background => Disposal::Background,
        gif::DisposalMethod::Previous => Disposal::Previous,
        gif::DisposalMethod::Any | gif::DisposalMethod::Keep => Disposal::Keep,
    }
}

pub(crate) fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Animation, Error> {
    if bytes.len() < 6 || !(bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        return Err(Error::Decode(DecodeError::Malformed("not a GIF")));
    }
    if bytes.len() as u64 > limits.bytes() {
        return Err(Error::Decode(DecodeError::LimitExceeded {
            what: "source bytes",
        }));
    }
    let scan = scan(bytes);
    if scan.loop_after_image {
        return Err(Error::Unsupported(
            crate::Unsupported::LoopExtensionAfterImage,
        ));
    }
    let mut used = scan
        .blocks
        .iter()
        .map(|b| b.bytes.len() as u64)
        .sum::<u64>();
    if used > limits.bytes() {
        return Err(Error::Decode(DecodeError::LimitExceeded { what: "blocks" }));
    }
    used = used.saturating_add(bytes.len() as u64);
    if used > limits.bytes() {
        return Err(Error::Decode(DecodeError::LimitExceeded {
            what: "source bytes",
        }));
    }

    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    // The most one frame's buffers may hold: its index plane is one byte per pixel.
    options.set_memory_limit(gif::MemoryLimit::Bytes(
        NonZeroU64::new(limits.bytes().max(1)).expect("max(1) is not zero"),
    ));
    let mut decoder = options.read_info(bytes).map_err(map_error)?;
    let (width, height) = (decoder.width(), decoder.height());
    if width == 0 || height == 0 {
        return Err(Error::Decode(DecodeError::Malformed(
            "canvas has no pixels",
        )));
    }
    let canvas_pixels = usize::from(width) * usize::from(height);
    // A repeated animation may retain one bit per pixel for cyclic exposure.
    used += (canvas_pixels as u64).div_ceil(64) * 8;
    let frame_bytes = canvas_pixels as u64 * std::mem::size_of::<Px>() as u64;
    if frame_bytes > limits.bytes() {
        return Err(Error::Decode(DecodeError::LimitExceeded { what: "canvas" }));
    }
    let global: Option<Table> = decoder.global_palette().map(|p| to_table(p).into());

    let mut screen = Screen::new(width, height);
    let mut frames = Vec::new();
    let mut source_frames = Vec::new();
    let mut raw_indices = Vec::new();
    while let Some(frame) = decoder.next_frame_info().map_err(map_error)?.cloned() {
        if frames.len() as u64 >= u64::from(limits.frames()) {
            return Err(Error::Decode(DecodeError::LimitExceeded { what: "frames" }));
        }
        let pixels = usize::from(frame.width) * usize::from(frame.height);
        used += frame_bytes + pixels as u64;
        if used > limits.bytes() {
            return Err(Error::Decode(DecodeError::LimitExceeded { what: "bytes" }));
        }
        let drawn = Rect {
            x: frame.left,
            y: frame.top,
            w: frame.width,
            h: frame.height,
        };
        if drawn.area() == 0 {
            return Err(Error::Decode(DecodeError::Malformed("frame has no pixels")));
        }
        if pixels > raw_indices.len() {
            raw_indices
                .try_reserve_exact(pixels - raw_indices.len())
                .map_err(|_| Error::Decode(DecodeError::LimitExceeded { what: "indices" }))?;
        }
        raw_indices.resize(pixels, 0);
        // A row-sized output can make weezl return NoProgress after emitting pixels.
        // gif's streaming sub-block reader then skips compressed input. Read the
        // complete index plane so this short-row boundary cannot discard input.
        if !decoder.fill_buffer(&mut raw_indices).map_err(map_error)? {
            return Err(Error::Decode(DecodeError::Truncated));
        }
        let rect = drawn
            .clipped(width, height)
            .ok_or(Error::Decode(DecodeError::Malformed(
                "frame is outside the canvas",
            )))?;
        let stride = usize::from(drawn.w);
        let mut indices = Vec::with_capacity(rect.area());
        if frame.interlaced {
            indices.resize(rect.area(), 0);
            let height = usize::from(drawn.h);
            let rows = [(0, 8), (4, 8), (2, 4), (1, 2)]
                .into_iter()
                .flat_map(|(start, step)| (start..height).step_by(step));
            for (stored, line) in rows.enumerate() {
                if line < usize::from(rect.h) {
                    let from = stored * stride;
                    let to = line * usize::from(rect.w);
                    indices[to..to + usize::from(rect.w)]
                        .copy_from_slice(&raw_indices[from..from + usize::from(rect.w)]);
                }
            }
        } else {
            for line in 0..usize::from(rect.h) {
                indices.extend_from_slice(
                    &raw_indices[line * stride..line * stride + usize::from(rect.w)],
                );
            }
        }

        let local = frame.palette.as_deref().map(to_table);
        let mut table = match (&local, &global) {
            (Some(local), _) => local.clone(),
            (None, Some(global)) => global.to_vec(),
            (None, None) => {
                return Err(Error::Decode(DecodeError::Malformed(
                    "frame has no colour table",
                )))
            }
        };
        let had_len = table.len();
        let transparent = canonicalize(&mut indices, &mut table, frame.transparent);
        let table_changed = table.len() != had_len;
        let disposal = disposal_of(frame.dispose);

        screen.draw(rect, &indices, &table, transparent, disposal);
        frames.push((
            screen.canvas().to_vec().into_boxed_slice(),
            PlayedDelay::from_centiseconds(frame.delay),
        ));
        screen.dispose(rect, disposal);

        source_frames.push(SourceFrame {
            rect,
            indices: indices.into_boxed_slice(),
            table: (local.is_some() || table_changed).then(|| table.into_boxed_slice()),
            transparent,
            disposal,
        });
    }
    if frames.is_empty() {
        return Err(Error::Decode(DecodeError::Malformed("no frames")));
    }
    let mut original = Vec::new();
    original.try_reserve_exact(bytes.len()).map_err(|_| {
        Error::Decode(DecodeError::LimitExceeded {
            what: "source bytes",
        })
    })?;
    original.extend_from_slice(bytes);
    let structure = SourceStructure {
        global,
        frames: source_frames,
        original: Some(original.into_boxed_slice()),
    };
    Ok(Animation::from_parts(
        (width, height),
        scan.repeat.unwrap_or(Repeat::Once),
        scan.blocks,
        frames,
        Some(structure),
        None,
    ))
}
