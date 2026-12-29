//! The check every encode ends with: decode the bytes we are about to return with `gif` 0.14
//! (the LZW streams are read by its decoder, not by our parse), compose them with `Screen`, and
//! compare with the source at every moment of the timeline.
//!
//! A mismatch is a bug in the encoder, reported as `Error::Internal` instead of bytes that play
//! differently. `Screen` is shared with the planner, so this check cannot find a wrong idea of
//! disposal; the tests compare with decoders that share no code with it.

use std::num::NonZeroU64;

use crate::animation::{Animation, Block, PlayedDelay};
use crate::decode::scan;
use crate::plan::{hash_pixels, rect_pixels, Moment};
use crate::screen::Screen;
use crate::source::Rect;

pub(crate) fn check(
    bytes: &[u8],
    source: &Animation,
    blocks: &[Block],
) -> Result<(), &'static str> {
    let (width, height) = source.canvas();
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    options.set_memory_limit(gif::MemoryLimit::Bytes(
        NonZeroU64::new(u64::from(width) * u64::from(height) + 4096).expect("not zero"),
    ));
    let mut decoder = options
        .read_info(bytes)
        .map_err(|_| "output does not decode")?;
    if (decoder.width(), decoder.height()) != (width, height) {
        return Err("output canvas differs");
    }
    let global: Option<Vec<[u8; 3]>> = decoder
        .global_palette()
        .map(|table| table.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());

    let mut screen = Screen::new(width, height);
    let mut next_source = 0usize;
    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|_| "output does not decode")?
    {
        let rect = Rect {
            x: frame.left,
            y: frame.top,
            w: frame.width,
            h: frame.height,
        };
        if rect.area() == 0 || rect.clipped(width, height) != Some(rect) {
            return Err("output frame leaves the canvas");
        }
        let local: Option<Vec<[u8; 3]>> = frame
            .palette
            .as_ref()
            .map(|table| table.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
        let table = local
            .as_deref()
            .or(global.as_deref())
            .ok_or("output frame has no table")?;
        let disposal = crate::decode::disposal_of(frame.dispose);
        screen.draw(rect, &frame.buffer, table, frame.transparent, disposal);

        // The source frames this output frame stands for: same picture, delays adding up.
        let mut remaining = u32::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
        loop {
            let (pixels, delay) = source.frame(next_source).ok_or("output plays longer")?;
            if screen.canvas() != pixels {
                return Err("a displayed frame differs from the source");
            }
            next_source += 1;
            let delay = u32::from(delay.centiseconds());
            if delay > remaining {
                return Err("a played delay differs from the source");
            }
            remaining -= delay;
            if remaining == 0 {
                break;
            }
        }
        screen.dispose(rect, disposal);
    }
    if next_source != source.frame_count() {
        return Err("output plays shorter");
    }

    if !crate::cycle::valid_output(bytes, source)? {
        return Err("output changes cyclic playback");
    }
    check_container(bytes, source, blocks)
}

/// The loop count and the extension blocks of the output: what the source repeats and what the
/// caller asked to carry.
fn check_container(bytes: &[u8], source: &Animation, blocks: &[Block]) -> Result<(), &'static str> {
    let found = scan(bytes);
    if found.repeat.unwrap_or(crate::Repeat::Once) != source.repeat() {
        return Err("output repeats differently");
    }
    if found.blocks.len() != blocks.len()
        || found
            .blocks
            .iter()
            .zip(blocks)
            .any(|(a, b)| a.bytes != b.bytes)
    {
        return Err("output blocks differ from the requested ones");
    }
    Ok(())
}

/// The check for a lossy output: the pictures may differ from the source's, nothing else may.
/// Each output frame must
///
/// - stand for consecutive source frames whose played delays add up to its own;
/// - show a transparency mask equal to every one of those source frames' masks;
/// - show exactly the picture the coder believed it was drawing (`moments`, by a hash of the
///   canvas words), which is the check on the LZW layer: the stream `gif` 0.14 decodes is the
///   one the parse planned.
pub(crate) fn check_lossy(
    bytes: &[u8],
    source: &Animation,
    blocks: &[Block],
    moments: &[Moment],
) -> Result<(), &'static str> {
    let (width, height) = source.canvas();
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    options.set_memory_limit(gif::MemoryLimit::Bytes(
        NonZeroU64::new(u64::from(width) * u64::from(height) + 4096).expect("not zero"),
    ));
    let mut decoder = options
        .read_info(bytes)
        .map_err(|_| "output does not decode")?;
    if (decoder.width(), decoder.height()) != (width, height) {
        return Err("output canvas differs");
    }
    let global: Option<Vec<[u8; 3]>> = decoder
        .global_palette()
        .map(|table| table.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());

    let mut screen = Screen::new(width, height);
    let mut next_source = 0usize;
    let mut index = 0usize;
    let mut previous_keeps = false;
    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|_| "output does not decode")?
    {
        let moment = moments
            .get(index)
            .ok_or("output has more frames than planned")?;
        index += 1;
        let rect = Rect {
            x: frame.left,
            y: frame.top,
            w: frame.width,
            h: frame.height,
        };
        if rect.area() == 0 || rect.clipped(width, height) != Some(rect) {
            return Err("output frame leaves the canvas");
        }
        let local: Option<Vec<[u8; 3]>> = frame
            .palette
            .as_ref()
            .map(|table| table.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
        let table = local
            .as_deref()
            .or(global.as_deref())
            .ok_or("output frame has no table")?;
        let disposal = crate::decode::disposal_of(frame.dispose);
        screen.draw(rect, &frame.buffer, table, frame.transparent, disposal);
        let hash = match moment.hash_region {
            Some(region) if previous_keeps && region == rect => hash_pixels(
                rect_pixels(screen.canvas(), usize::from(width), region).map(|p| p.bits()),
            ),
            Some(_) => {
                return Err("a partial picture check has a different drawing or prior disposal")
            }
            None => hash_pixels(screen.canvas().iter().map(|p| p.bits())),
        };
        if hash != moment.hash {
            return Err("a displayed frame is not the picture that was planned");
        }

        if moment.first != next_source {
            return Err("output frames skip a source frame");
        }
        let mut remaining = u32::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
        for k in moment.first..=moment.last {
            let (pixels, delay) = source.frame(k).ok_or("output plays longer")?;
            // Matching masks are the common case. A branch-free scan can
            // compare several pixels together without changing the check.
            let mut differs = false;
            for (a, b) in screen.canvas().iter().zip(pixels) {
                differs |= a.is_transparent() != b.is_transparent();
            }
            if differs {
                return Err("a displayed frame's transparency differs from the source");
            }
            let delay = u32::from(delay.centiseconds());
            if delay > remaining {
                return Err("a played delay differs from the source");
            }
            remaining -= delay;
        }
        if remaining != 0 {
            return Err("a played delay differs from the source");
        }
        next_source = moment.last + 1;
        previous_keeps = disposal == crate::source::Disposal::Keep;
        screen.dispose(rect, disposal);
    }
    if index != moments.len() || next_source != source.frame_count() {
        return Err("output plays shorter");
    }
    check_container(bytes, source, blocks)
}

#[cfg(test)]
mod contract_tests {
    use super::*;
    use crate::{Fidelity, Options, Repeat};

    #[test]
    fn a_single_frame_still_preserves_delay_and_repeat_metadata() {
        for repeat in [Repeat::Once, Repeat::Infinite, Repeat::Times(2)] {
            let mut builder = Animation::builder(2, 1).repeat(repeat);
            builder
                .push_pixels(
                    vec![crate::Px::opaque(255, 0, 0), crate::Px::opaque(0, 0, 255)],
                    PlayedDelay::from_centiseconds(7),
                )
                .unwrap();
            let source = builder.finish().unwrap();
            let output = crate::encode(&source, &Options::new(Fidelity::Exact))
                .unwrap()
                .bytes;
            let mut missing_control = output.clone();
            let at = missing_control
                .windows(3)
                .position(|b| b == [0x21, 0xf9, 4])
                .unwrap();
            missing_control.drain(at..at + 8);
            assert!(check(&missing_control, &source, &[]).is_err());
            if repeat != Repeat::Once {
                let mut missing_repeat = output;
                let at = missing_repeat
                    .windows(3)
                    .position(|b| b == [0x21, 0xff, 11])
                    .unwrap();
                missing_repeat.drain(at..at + 19);
                assert!(check(&missing_repeat, &source, &[]).is_err());
            }
        }
    }
}
