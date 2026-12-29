//! Recompress WebP animation frame data without rebuilding the timeline.

use super::{
    alpha, decode,
    riff::{
        read_u24, set_riff_size, vp8_dimensions, write_header, Chunk, Extended, ANIMATION_FLAG,
    },
    still::repack_bitstream,
    vp8,
};
use std::collections::HashMap;

// Each distinct frame can run the still codec's full search. Bound that work
// independently of the canvas dimensions and number of frames.
const REENCODE_PIXEL_BUDGET: usize = 12_000_000;

/// Losslessly recompress existing VP8L animation frames. Returns a smaller WebP
/// when at least one frame improves. Other bitstreams and all animation settings
/// and metadata are copied verbatim.
pub fn recompress_animation(source: &[u8]) -> Option<Vec<u8>> {
    repack(source, Extended::read(source)?, Plane::Lossless)
}

/// Repack the existing VP8 frames without changing their reconstructed samples
/// or any animation control or metadata chunks.
pub fn recompress_vp8_animation(source: &[u8]) -> Option<Vec<u8>> {
    repack(source, Extended::read(source)?, Plane::LossyEntropy)
}

pub(super) fn repack_alpha(source: &[u8], picture: Extended<'_>) -> Option<Vec<u8>> {
    repack(source, picture, Plane::Alpha)
}

#[derive(Clone, Copy)]
enum Plane {
    Lossless,
    Alpha,
    LossyEntropy,
}

enum ParsedChunk<'a> {
    Raw {
        whole: &'a [u8],
    },
    Frame {
        start: usize,
        chunk: Chunk<'a>,
        selected: LocatedChunk<'a>,
        job: usize,
    },
}

fn repack(source: &[u8], picture: Extended<'_>, plane: Plane) -> Option<Vec<u8>> {
    if picture.flags & ANIMATION_FLAG == 0 {
        return None;
    }

    let mut trailing = picture.chunks;
    let mut has_header = false;
    let mut remaining_pixels = REENCODE_PIXEL_BUDGET;
    let mut seen: HashMap<(&[u8], (usize, usize)), Option<usize>> = HashMap::new();
    let mut jobs: Vec<(&[u8], (usize, usize))> = Vec::new();
    let mut parsed: Vec<ParsedChunk<'_>> = Vec::new();

    while !trailing.is_empty() {
        let start = source.len() - trailing.len();
        let chunk = Chunk::take(&mut trailing)?;
        match &chunk.tag {
            b"ANIM" if !has_header && chunk.payload.len() == 6 => {
                has_header = true;
                parsed.push(ParsedChunk::Raw { whole: chunk.whole });
            }
            b"ANMF" if has_header => {
                let frame = Frame::read(chunk.payload, picture.canvas)?;
                let dimensions = frame.dimensions;
                if let Some(selected) = frame.into_selected(plane) {
                    let key = (selected.chunk.payload, dimensions);
                    let job = *seen.entry(key).or_insert_with(|| {
                        let area = dimensions.0 * dimensions.1;
                        remaining_pixels = remaining_pixels.checked_sub(area)?;
                        let idx = jobs.len();
                        jobs.push(key);
                        Some(idx)
                    });
                    if let Some(job) = job {
                        parsed.push(ParsedChunk::Frame {
                            start,
                            chunk,
                            selected,
                            job,
                        });
                        continue;
                    }
                }
                parsed.push(ParsedChunk::Raw { whole: chunk.whole });
            }
            b"ANIM" | b"ANMF" | b"VP8X" | b"VP8 " | b"VP8L" | b"ALPH" => return None,
            _ => parsed.push(ParsedChunk::Raw { whole: chunk.whole }),
        }
    }

    if jobs.is_empty() {
        return None;
    }

    let replacements: Vec<Option<Vec<u8>>> = super::par_map(jobs, |(bitstream, dimensions)| {
        match plane {
            Plane::Alpha => alpha::recompress_plane(bitstream, dimensions),
            Plane::Lossless => repack_bitstream(bitstream, dimensions, false),
            Plane::LossyEntropy => vp8::recompress_entropy(bitstream),
        }
    });

    let mut output = Vec::new();
    for item in parsed {
        match item {
            ParsedChunk::Frame {
                start,
                chunk,
                selected,
                job,
            } => {
                if let Some(replacement) = &replacements[job] {
                    if output.is_empty() {
                        output.reserve(source.len());
                        output.extend_from_slice(&source[..start]);
                    }
                    selected.write_frame(&mut output, chunk.payload, replacement);
                    continue;
                }
                if !output.is_empty() {
                    output.extend_from_slice(chunk.whole);
                }
            }
            ParsedChunk::Raw { whole } => {
                if !output.is_empty() {
                    output.extend_from_slice(whole);
                }
            }
        }
    }

    if output.is_empty() || output.len() >= source.len() {
        return None;
    }
    set_riff_size(&mut output);
    Some(output)
}

struct Frame<'a> {
    dimensions: (usize, usize),
    coding: LocatedChunk<'a>,
    alpha: Option<LocatedChunk<'a>>,
}

struct LocatedChunk<'a> {
    offset: usize,
    chunk: Chunk<'a>,
}

impl<'a> Frame<'a> {
    fn read(payload: &'a [u8], canvas: (usize, usize)) -> Option<Self> {
        let fields = payload.first_chunk::<16>()?;
        let x = read_u24(fields[0..3].try_into().ok()?) * 2;
        let y = read_u24(fields[3..6].try_into().ok()?) * 2;
        let width = read_u24(fields[6..9].try_into().ok()?) + 1;
        let height = read_u24(fields[9..12].try_into().ok()?) + 1;
        if x + width > canvas.0 || y + height > canvas.1 || fields[15] & !3 != 0 {
            return None;
        }
        let mut trailing = &payload[16..];
        let mut alpha = None;
        let mut coding = None;
        while !trailing.is_empty() {
            let offset = payload.len() - trailing.len();
            let chunk = Chunk::take(&mut trailing)?;
            match &chunk.tag {
                b"ALPH" if alpha.is_none() && coding.is_none() && !chunk.payload.is_empty() => {
                    alpha = Some(LocatedChunk { offset, chunk });
                }
                b"VP8L" | b"VP8 " if coding.is_none() => {
                    coding = Some(LocatedChunk { offset, chunk });
                }
                b"ALPH" | b"VP8L" | b"VP8 " => return None,
                _ => {}
            }
        }
        let coding = coding?;
        let dimensions = (width, height);
        let matches_coding = if coding.chunk.tag == *b"VP8 " {
            vp8_dimensions(coding.chunk.payload)? == dimensions
        } else {
            alpha.is_none() && decode::dimensions(coding.chunk.payload)? == dimensions
        };
        if !matches_coding {
            return None;
        }
        Some(Self {
            dimensions,
            coding,
            alpha,
        })
    }

    fn into_selected(self, plane: Plane) -> Option<LocatedChunk<'a>> {
        match plane {
            Plane::Lossless => (self.coding.chunk.tag == *b"VP8L").then_some(self.coding),
            Plane::Alpha => self.alpha,
            Plane::LossyEntropy => (self.coding.chunk.tag == *b"VP8 ").then_some(self.coding),
        }
    }
}

impl LocatedChunk<'_> {
    fn write_frame(&self, output: &mut Vec<u8>, frame: &[u8], replacement: &[u8]) {
        let padded_size = replacement.len().next_multiple_of(2);
        let size = frame.len() - self.chunk.whole.len() + 8 + padded_size;
        write_header(output, b"ANMF", size);
        output.extend_from_slice(&frame[..self.offset]);
        self.chunk.write_replacement(output, replacement);
        output.extend_from_slice(&frame[self.offset + self.chunk.whole.len()..]);
    }
}
