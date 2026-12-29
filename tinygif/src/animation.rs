//! The animation the engine reads: a canvas, a loop count, extension blocks and composed frames
//! with the delay a browser plays for each.
//!
//! Frames are stored composed (what a viewer sees at that moment), not as the container's
//! rectangles, because every decision the encoder makes is about what is on screen. A GIF has one
//! bit of alpha, so a pixel is either one colour or transparent, and every transparent pixel is
//! the same value; "same pixel" is `==` everywhere else in the crate.

use crate::source::SourceStructure;
use crate::{Error, Unsupported};

/// A pixel with binary alpha. Transparent pixels are all `(0, 0, 0, 0)`; an opaque pixel keeps
/// `0xff` in its alpha byte, so no opaque pixel equals the transparent one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Px(u32);

impl Px {
    pub const TRANSPARENT: Px = Px(0);

    pub const fn opaque(r: u8, g: u8, b: u8) -> Px {
        Px(u32::from_le_bytes([r, g, b, 0xff]))
    }

    pub const fn rgb(rgb: [u8; 3]) -> Px {
        Px::opaque(rgb[0], rgb[1], rgb[2])
    }

    pub const fn is_transparent(self) -> bool {
        self.0 == 0
    }

    /// The colour of an opaque pixel; black for a transparent one.
    pub const fn to_rgb(self) -> [u8; 3] {
        let [r, g, b, _] = self.0.to_le_bytes();
        [r, g, b]
    }

    pub const fn to_rgba(self) -> [u8; 4] {
        if self.0 == 0 {
            [0; 4]
        } else {
            self.0.to_le_bytes()
        }
    }

    /// The pixel's word, for keys and tallies: 0 for transparent.
    pub(crate) const fn bits(self) -> u32 {
        self.0
    }
}

/// The delay a browser plays, in centiseconds. Browsers play a delay of 0 or 1 cs as 10 cs, so
/// both become 10 at construction and every delay the crate handles is at least 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlayedDelay(u16);

impl PlayedDelay {
    pub const fn from_centiseconds(cs: u16) -> Self {
        PlayedDelay(if cs < 2 { 10 } else { cs })
    }

    /// The nearest centisecond; delays beyond what a GIF stores are cut to 655.35 s.
    pub const fn from_millis(ms: u32) -> Self {
        let cs = (ms as u64 + 5) / 10;
        PlayedDelay::from_centiseconds(if cs > 65535 { 65535 } else { cs as u16 })
    }

    pub const fn centiseconds(self) -> u16 {
        self.0
    }

    pub const fn millis(self) -> u32 {
        self.0 as u32 * 10
    }

    /// The delay of two frames played as one, or None when it does not fit a GIF's delay.
    /// Both are at least 2 cs, so the sum plays exactly as long as the two did.
    pub(crate) fn merged(self, other: PlayedDelay) -> Option<PlayedDelay> {
        self.0.checked_add(other.0).map(PlayedDelay)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repeat {
    /// No loop extension: the animation plays once.
    Once,
    Infinite,
    /// The count of the loop extension (plays again this many times).
    Times(u16),
}

impl Repeat {
    /// `Times(0)` has no loop extension to say it, so it is `Once`.
    pub(crate) fn normalized(self) -> Repeat {
        match self {
            Repeat::Times(0) => Repeat::Once,
            other => other,
        }
    }
}

/// An extension block, classified. `bytes` is the whole block as it appears in a file, from the
/// introducer `0x21` to the terminating `0x00`, so the writer can copy it as it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: BlockKind,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Icc,
    Xmp,
    Comment,
    /// Any other application extension, with its eight-byte identifier and three-byte
    /// authentication code.
    App {
        id: [u8; 11],
    },
    PlainText,
}

/// The application identifier of an ICC profile block and of an XMP block.
pub(crate) const ICC_ID: &[u8; 11] = b"ICCRGBG1012";
pub(crate) const XMP_ID: &[u8; 11] = b"XMP DataXMP";

/// Bounds on what `Animation::decode` may allocate, so a file cannot ask for more than the job
/// has.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    max_bytes: u64,
    max_frames: u32,
}

impl DecodeLimits {
    /// Most bytes the decoded animation (composed frames, source packets/structure, blocks)
    /// may hold.
    pub fn max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = bytes;
        self
    }

    pub fn max_frames(mut self, frames: u32) -> Self {
        self.max_frames = frames;
        self
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.max_bytes
    }

    pub(crate) fn frames(&self) -> u32 {
        self.max_frames
    }
}

impl Default for DecodeLimits {
    fn default() -> Self {
        DecodeLimits {
            max_bytes: 1 << 30,
            max_frames: 100_000,
        }
    }
}

pub struct Animation {
    canvas: (u16, u16),
    repeat: Repeat,
    blocks: Vec<Block>,
    frames: Vec<(Box<[Px]>, PlayedDelay)>,
    /// Present iff built by `decode`. Lets Exact re-encode any source frame as it was.
    structure: Option<SourceStructure>,
    cycle: Option<crate::cycle::Info>,
}

impl Animation {
    pub fn decode(bytes: &[u8], limits: DecodeLimits) -> Result<Self, Error> {
        crate::decode::decode(bytes, limits)
    }

    pub fn builder(width: u16, height: u16) -> AnimationBuilder {
        AnimationBuilder {
            width,
            height,
            repeat: Repeat::Once,
            cutoff: None,
            blocks: Vec::new(),
            frames: Vec::new(),
        }
    }

    pub(crate) fn from_parts(
        canvas: (u16, u16),
        repeat: Repeat,
        blocks: Vec<Block>,
        frames: Vec<(Box<[Px]>, PlayedDelay)>,
        structure: Option<SourceStructure>,
        cycle_source: Option<&Self>,
    ) -> Self {
        let repeat = repeat.normalized();
        let cycle = match cycle_source {
            Some(source) => {
                debug_assert_eq!(source.canvas, canvas);
                debug_assert_eq!(source.repeat, repeat);
                debug_assert_eq!(source.frame_count(), frames.len());
                source.cycle.clone()
            }
            None => crate::cycle::Info::new(canvas.0, repeat, &frames, structure.as_ref()),
        };
        Animation {
            canvas,
            repeat,
            blocks,
            frames,
            structure,
            cycle,
        }
    }

    /// The extension blocks of the source, in file order, without the loop extension.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Width and height of the canvas.
    pub fn canvas(&self) -> (u16, u16) {
        self.canvas
    }

    pub fn repeat(&self) -> Repeat {
        self.repeat
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// What a viewer sees at frame `index` and for how long.
    pub fn frame(&self, index: usize) -> Option<(&[Px], PlayedDelay)> {
        self.frames
            .get(index)
            .map(|(pixels, delay)| (&pixels[..], *delay))
    }

    pub(crate) fn structure(&self) -> Option<&SourceStructure> {
        self.structure.as_ref()
    }

    pub(crate) fn cycle(&self) -> Option<&crate::cycle::Info> {
        self.cycle.as_ref()
    }
}

pub struct AnimationBuilder {
    width: u16,
    height: u16,
    repeat: Repeat,
    cutoff: Option<u8>,
    blocks: Vec<Block>,
    frames: Vec<(Box<[Px]>, PlayedDelay)>,
}

impl AnimationBuilder {
    pub fn repeat(mut self, repeat: Repeat) -> Self {
        self.repeat = repeat;
        self
    }

    /// Pixels with at least this alpha are opaque, the rest transparent. Without a cutoff a
    /// pixel that is neither fully opaque nor fully transparent is refused.
    pub fn alpha_cutoff(mut self, cutoff: u8) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// Blocks `Animation::blocks` reports, for callers that carry metadata along.
    pub fn blocks(mut self, blocks: Vec<Block>) -> Self {
        self.blocks = blocks;
        self
    }

    /// Adds a frame from straight (non-premultiplied) RGBA8, row by row.
    pub fn push_rgba(&mut self, rgba: &[u8], delay: PlayedDelay) -> Result<(), Error> {
        let count = usize::from(self.width) * usize::from(self.height);
        if rgba.len() != count * 4 {
            return Err(Error::Input("frame is not width x height x 4 bytes"));
        }
        let mut pixels = Vec::with_capacity(count);
        for chunk in rgba.chunks_exact(4) {
            let (r, g, b, a) = (chunk[0], chunk[1], chunk[2], chunk[3]);
            let opaque = match (a, self.cutoff) {
                (0, _) => false,
                (255, _) => true,
                (a, Some(cutoff)) => a >= cutoff,
                (_, None) => {
                    return Err(Error::Unsupported(Unsupported::PartialAlphaWithoutCutoff))
                }
            };
            pixels.push(if opaque {
                Px::opaque(r, g, b)
            } else {
                Px::TRANSPARENT
            });
        }
        self.frames.push((pixels.into_boxed_slice(), delay));
        Ok(())
    }

    /// Adds a frame of pixels that are already binary alpha.
    pub fn push_pixels(&mut self, pixels: Vec<Px>, delay: PlayedDelay) -> Result<(), Error> {
        if pixels.len() != usize::from(self.width) * usize::from(self.height) {
            return Err(Error::Input("frame is not width x height pixels"));
        }
        self.frames.push((pixels.into_boxed_slice(), delay));
        Ok(())
    }

    pub fn finish(self) -> Result<Animation, Error> {
        self.finish_with_cycle(None)
    }

    /// A mapped timeline retains the source's frame indices, repeat and masks.
    /// Its loop carry comes from the original animation, and the encoded packet
    /// graph still passes the cyclic judge.
    pub(crate) fn finish_with_cycle(self, source: Option<&Animation>) -> Result<Animation, Error> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::Input("canvas has no pixels"));
        }
        if self.frames.is_empty() {
            return Err(Error::Input("animation has no frames"));
        }
        Ok(Animation::from_parts(
            (self.width, self.height),
            self.repeat,
            self.blocks,
            self.frames,
            None,
            source,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_play_as_browsers_play_them() {
        assert_eq!(PlayedDelay::from_centiseconds(0).centiseconds(), 10);
        assert_eq!(PlayedDelay::from_centiseconds(1).centiseconds(), 10);
        assert_eq!(PlayedDelay::from_centiseconds(2).centiseconds(), 2);
        assert_eq!(PlayedDelay::from_millis(4).centiseconds(), 10);
        assert_eq!(PlayedDelay::from_millis(25).centiseconds(), 3);
        assert_eq!(PlayedDelay::from_millis(u32::MAX).centiseconds(), 65535);
        let long = PlayedDelay::from_centiseconds(40000);
        assert_eq!(long.merged(long), None);
        let two = PlayedDelay::from_centiseconds(2);
        assert_eq!(two.merged(two).unwrap().centiseconds(), 4);
    }

    #[test]
    fn transparent_pixels_are_one_value() {
        let mut builder = Animation::builder(2, 1).alpha_cutoff(128);
        builder
            .push_rgba(&[9, 9, 9, 0, 1, 2, 3, 200], PlayedDelay::from_millis(40))
            .unwrap();
        builder
            .push_rgba(&[0, 0, 0, 0, 1, 2, 3, 128], PlayedDelay::from_millis(40))
            .unwrap();
        let animation = builder.finish().unwrap();
        assert_eq!(animation.frame(0).unwrap().0, animation.frame(1).unwrap().0);
        assert!(animation.frame(0).unwrap().0[0].is_transparent());
        assert_eq!(animation.frame(0).unwrap().0[1].to_rgb(), [1, 2, 3]);
    }

    #[test]
    fn partial_alpha_needs_a_cutoff() {
        let mut builder = Animation::builder(1, 1);
        let result = builder.push_rgba(&[1, 2, 3, 77], PlayedDelay::from_millis(40));
        assert!(matches!(
            result,
            Err(Error::Unsupported(Unsupported::PartialAlphaWithoutCutoff))
        ));
        assert!(matches!(
            builder.push_rgba(&[1, 2, 3], PlayedDelay::from_millis(40)),
            Err(Error::Input(_))
        ));
        assert!(matches!(builder.finish(), Err(Error::Input(_))));
    }
}
