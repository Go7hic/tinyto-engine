//! An independent GIF89a compositor used as a test oracle.
//!
//! It shares nothing with the crate under test. It decodes with the `gif` crate in
//! indexed mode (so LZW, block framing and de-interlacing are the decoder's job) and then
//! does the compositing itself, following the GIF89a spec and what browsers do.
//!
//! Conventions chosen where the spec is silent or browsers differ:
//!
//! * The canvas starts fully transparent. The logical screen's background colour index is
//!   ignored (Chrome, Firefox and Safari all do this for animated GIFs).
//! * A pixel equal to the frame's transparent index leaves the canvas untouched (spec,
//!   "Transparency Index": the decoder keeps what is already there).
//! * A pixel whose index lies past the end of the colour table also leaves the canvas
//!   untouched. The spec does not define this. Browsers disagree among themselves and with
//!   decoders such as zengif (which writes a transparent pixel). We pick "skip" because it
//!   is the only choice that cannot invent a colour or erase earlier content, and no
//!   encoder we care about produces it; the case is covered by an explicit test.
//! * Disposal is applied after the frame has been shown. Unspecified (0), Keep (1) and the
//!   reserved values 4..=7 leave the canvas alone; Background (2) clears the frame's rect to
//!   transparent (browsers do not paint the background colour); Previous (3) restores the
//!   canvas as it was before this frame was drawn.
//! * Frame rectangles are clipped to the logical screen (the spec calls frames outside the
//!   screen an error; browsers clip). Disposal rects are clipped the same way.
//! * Played delay: stored 0 or 1 centisecond plays as 10 (Chrome and Firefox both do this),
//!   anything else plays as stored.
//! * Output pixels are canonical: transparent is always `[0, 0, 0, 0]`, opaque is `[r, g, b, 255]`.

use std::io::Cursor;

/// The pixel every transparent canvas position is reported as.
pub const TRANSPARENT: [u8; 4] = [0, 0, 0, 0];

/// What a viewer shows for one frame of the animation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shown {
    /// The full canvas (`width * height`, row-major) while this frame is displayed.
    pub rgba: Vec<[u8; 4]>,
    /// How long it stays on screen, in centiseconds, after browser delay clamping.
    pub played_cs: u32,
}

/// A fully composed animation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Playback {
    pub width: u16,
    pub height: u16,
    /// The NETSCAPE2.0 loop count as stored (`Some(0)` = forever); `None` = no loop extension.
    pub repeat: Option<u16>,
    pub frames: Vec<Shown>,
}

/// The delay a browser plays for a stored GIF delay (centiseconds).
pub fn played_delay(stored_cs: u16) -> u32 {
    // Browsers treat 0 and 1 cs as "unspecified, use the default of 10 cs".
    if stored_cs <= 1 {
        10
    } else {
        u32::from(stored_cs)
    }
}

/// Decode `bytes` and compose every frame the way a browser would show it.
pub fn compose(bytes: &[u8]) -> Result<Playback, String> {
    let mut options = gif::DecodeOptions::new();
    // Indexed: palette lookup and compositing are ours. In this mode the gif crate still
    // de-interlaces (`read_next_frame` -> `read_into_buffer` reorders rows), so each frame
    // buffer is in top-to-bottom order.
    options.set_color_output(gif::ColorOutput::Indexed);
    // Frames outside the screen are clipped, not rejected (the crate default is no check).
    options.check_frame_consistency(false);
    options.set_memory_limit(gif::MemoryLimit::Unlimited);
    let mut decoder = options
        .read_info(Cursor::new(bytes))
        .map_err(|e| format!("header: {e}"))?;

    let width = decoder.width();
    let height = decoder.height();
    let (w, h) = (usize::from(width), usize::from(height));
    let global: Option<Vec<u8>> = decoder.global_palette().map(<[u8]>::to_vec);

    // GIF89a: the canvas begins with nothing on it.
    let mut canvas = vec![TRANSPARENT; w * h];
    let mut frames = Vec::new();

    loop {
        let frame = match decoder.read_next_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            // A missing trailer after at least one frame is how truncated-but-playable files
            // look; browsers show what they have.
            Err(gif::DecodingError::UnexpectedEof) if !frames.is_empty() => break,
            Err(e) => return Err(format!("frame {}: {e}", frames.len())),
        };

        // A local colour table replaces the global one for this frame only.
        let palette: &[u8] = frame
            .palette
            .as_deref()
            .or(global.as_deref())
            .ok_or_else(|| format!("frame {}: no colour table", frames.len()))?;

        // Previous: remember the canvas as it was *before* this frame is drawn.
        let before = (frame.dispose == gif::DisposalMethod::Previous).then(|| canvas.clone());

        // Draw. Frame pixels are row-major, `frame.width` per row, already de-interlaced.
        let (fw, fh) = (usize::from(frame.width), usize::from(frame.height));
        let (left, top) = (usize::from(frame.left), usize::from(frame.top));
        if frame.buffer.len() < fw * fh {
            return Err(format!("frame {}: short pixel buffer", frames.len()));
        }
        for fy in 0..fh {
            let y = top + fy;
            if y >= h {
                break; // below the logical screen: clipped
            }
            for fx in 0..fw {
                let x = left + fx;
                if x >= w {
                    break; // right of the logical screen: clipped
                }
                let index = frame.buffer[fy * fw + fx];
                if frame.transparent == Some(index) {
                    continue; // transparent index: keep what is on the canvas
                }
                let entry = usize::from(index) * 3;
                let Some(rgb) = palette.get(entry..entry + 3) else {
                    continue; // index past the table: keep the canvas (see module docs)
                };
                canvas[y * w + x] = [rgb[0], rgb[1], rgb[2], 255];
            }
        }

        // The frame is on screen now; what the viewer sees is the canvas at this point.
        frames.push(Shown {
            rgba: canvas.clone(),
            played_cs: played_delay(frame.delay),
        });

        // Disposal happens after display, before the next frame is drawn.
        match frame.dispose {
            // 0 (unspecified), 1 (do not dispose) and reserved 4..=7: leave the canvas.
            gif::DisposalMethod::Any | gif::DisposalMethod::Keep => {}
            // 2: restore the frame's area to the background, which browsers render as transparent.
            gif::DisposalMethod::Background => {
                for y in top.min(h)..(top + fh).min(h) {
                    let row = y * w;
                    canvas[row + left.min(w)..row + (left + fw).min(w)].fill(TRANSPARENT);
                }
            }
            // 3: restore to what was there before this frame.
            gif::DisposalMethod::Previous => {
                canvas = before.expect("saved before drawing");
            }
        }
    }

    // `repeat()` defaults to Finite(0) when no NETSCAPE2.0 block was seen; an explicit
    // count of 0 (= forever) is reported as Infinite, an explicit n > 0 as Finite(n).
    let repeat = match decoder.repeat() {
        gif::Repeat::Finite(0) => None,
        gif::Repeat::Finite(n) => Some(n),
        gif::Repeat::Infinite => Some(0),
    };

    Ok(Playback {
        width,
        height,
        repeat,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_clamp() {
        assert_eq!(played_delay(0), 10);
        assert_eq!(played_delay(1), 10);
        assert_eq!(played_delay(2), 2);
        assert_eq!(played_delay(10), 10);
        assert_eq!(played_delay(500), 500);
    }
}
