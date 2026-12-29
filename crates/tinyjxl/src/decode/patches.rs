//! Reference rectangles for JPEG XL stills with an encoded-color patch frame.

use super::entropy::{self, Coding, Symbols};
use super::{Bits, DecodeError, Layout, Result};

pub(super) type References = [Option<Reference>; 4];

pub(super) struct Reference {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<[f32; 3]>,
}

pub(super) struct Patch {
    reference: usize,
    source: (usize, usize),
    destination: (usize, usize),
    size: (usize, usize),
    add: bool,
}

impl Patch {
    pub(super) fn read(
        bits: &mut Bits<'_>,
        layout: Layout,
        references: &References,
    ) -> Result<Vec<Self>> {
        const REFERENCE_COUNT: usize = 0;
        const FRAME_ID: usize = 1;
        const EXTENT: usize = 2;
        const SOURCE: usize = 3;
        const TARGET: usize = 4;
        const BLEND: usize = 5;
        const DELTA: usize = 6;
        const REPEAT: usize = 7;

        let padded = (
            layout.width.next_multiple_of(8),
            layout.height.next_multiple_of(8),
        );
        let pixels = padded.0 * padded.1;
        let max_rectangles = 1024 + pixels / 4;
        let max_placements = (4 * max_rectangles).min(1 << 20);
        let coding = Coding::read(bits, 10)?;
        let mut symbols = Symbols::new(
            *bits,
            &coding,
            0,
            1 + 6 * max_rectangles + 4 * max_placements,
        )?;
        let rectangles = symbols.next(REFERENCE_COUNT)? as usize;
        if rectangles > max_rectangles {
            return Err(DecodeError::Invalid);
        }
        let mut patches = Vec::new();
        let mut placements = 0;
        let mut covered = 0;
        for _ in 0..rectangles {
            let id = symbols.next(FRAME_ID)? as usize;
            let reference = references
                .get(id)
                .and_then(Option::as_ref)
                .ok_or(DecodeError::Invalid)?;
            let source = (
                symbols.next(SOURCE)? as usize,
                symbols.next(SOURCE)? as usize,
            );
            let size = (
                symbols.next(EXTENT)? as usize + 1,
                symbols.next(EXTENT)? as usize + 1,
            );
            if source.0 + size.0 > reference.width || source.1 + size.1 > reference.height {
                return Err(DecodeError::Invalid);
            }
            let repeats = symbols.next(REPEAT)? as usize + 1;
            placements += repeats;
            if placements > max_placements {
                return Err(DecodeError::Unsupported);
            }
            patches
                .try_reserve(repeats)
                .map_err(|_| DecodeError::Allocation)?;
            let mut destination = (
                symbols.next(TARGET)? as usize,
                symbols.next(TARGET)? as usize,
            );
            for repeat in 0..repeats {
                if repeat != 0 {
                    destination.0 = offset(destination.0, symbols.next(DELTA)?)?;
                    destination.1 = offset(destination.1, symbols.next(DELTA)?)?;
                }
                if destination.0 + size.0 > padded.0 || destination.1 + size.1 > padded.1 {
                    return Err(DecodeError::Invalid);
                }
                let mode = symbols.next(BLEND)?;
                if mode > 2 || (layout.channels == 4 && symbols.next(BLEND)? != 0) {
                    return Err(DecodeError::Unsupported);
                }
                if mode != 0 {
                    covered += size.0 * size.1;
                    if covered > 8 * pixels {
                        return Err(DecodeError::Unsupported);
                    }
                    patches.push(Self {
                        reference: id,
                        source,
                        destination,
                        size,
                        add: mode == 2,
                    });
                }
            }
        }
        *bits = symbols.complete()?;
        Ok(patches)
    }

    pub(super) fn apply(&self, layout: Layout, references: &References, output: &mut [[f32; 3]]) {
        let reference = references[self.reference].as_ref().unwrap();
        let (x, y) = self.destination;
        let width = self.size.0.min(layout.width.saturating_sub(x));
        let height = self.size.1.min(layout.height.saturating_sub(y));
        if width == 0 {
            return;
        }
        for row in 0..height {
            let from = (self.source.1 + row) * reference.width + self.source.0;
            let to = (y + row) * layout.width + x;
            let reference_pixels = &reference.pixels[from..from + width];
            let destination = &mut output[to..to + width];
            if self.add {
                for (pixel, reference) in destination.iter_mut().zip(reference_pixels) {
                    for channel in 0..3 {
                        pixel[channel] += reference[channel];
                    }
                }
            } else {
                destination.copy_from_slice(reference_pixels);
            }
        }
    }
}

fn offset(base: usize, packed: u32) -> Result<usize> {
    base.checked_add_signed(entropy::signed(packed) as isize)
        .ok_or(DecodeError::Invalid)
}
