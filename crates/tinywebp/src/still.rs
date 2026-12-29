use super::{
    alpha, decode, encode_bitstream,
    riff::{self, Chunk, Extended, ALPHA_FLAG, ANIMATION_FLAG},
    vp8,
};

#[derive(Debug, PartialEq, Eq)]
pub struct LosslessRaster {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LossyRaster {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageKind {
    Lossless,
    Lossy,
}

struct Still<'a> {
    image: Chunk<'a>,
    alpha: Option<Chunk<'a>>,
    offset: usize,
    dimensions: (usize, usize),
}

/// Read the stored 8-bit RGBA samples of one VP8L still, including hidden RGB.
pub fn decode_lossless(source: &[u8]) -> Option<LosslessRaster> {
    let Still {
        image,
        dimensions: (width, height),
        ..
    } = read_still(source, ImageKind::Lossless)?;
    Some(LosslessRaster {
        width: width as u32,
        height: height as u32,
        samples: decode::decode_rgba(image.payload)?,
    })
}

/// Reads a VP8L still whose display requires no embedded profile or orientation.
pub fn decode_lossless_srgb(source: &[u8]) -> Option<LosslessRaster> {
    let mut chunks = riff::body(source)?;
    while !chunks.is_empty() {
        if matches!(&Chunk::take(&mut chunks)?.tag, b"ICCP" | b"EXIF" | b"XMP ") {
            return None;
        }
    }
    decode_lossless(source)
}

/// Read a VP8 still into packed 8-bit RGBA using BT.601 color and straight alpha.
/// Embedded ICC, EXIF and XMP metadata remain available to the caller in `source`.
pub fn decode_lossy(source: &[u8]) -> Option<LossyRaster> {
    let Still {
        image,
        alpha,
        dimensions,
        ..
    } = read_still(source, ImageKind::Lossy)?;
    let frame = vp8::read(image.payload)?;
    let alpha = match alpha {
        Some(chunk) => Some(alpha::decode_plane(chunk.payload, dimensions)?),
        None => None,
    };
    Some(LossyRaster {
        width: frame.width as u32,
        height: frame.height as u32,
        samples: frame.rgba(alpha.as_deref())?,
    })
}

/// Return a smaller VP8L still after exact readback. Other chunks retain their bytes and order.
pub fn recompress_lossless(source: &[u8]) -> Option<Vec<u8>> {
    let still = read_still(source, ImageKind::Lossless)?;
    let replacement = repack_bitstream(still.image.payload, still.dimensions, true)?;
    Some(replace_image(source, still, &replacement))
}

/// Repack the VP8 coefficient stream of a still without changing quantized
/// coefficients, reconstructed pixels or the other WebP chunks.
pub fn recompress_vp8_still(source: &[u8]) -> Option<Vec<u8>> {
    let still = read_still(source, ImageKind::Lossy)?;
    let replacement = vp8::recompress_entropy(still.image.payload)?;
    Some(replace_image(source, still, &replacement))
}

fn replace_image(source: &[u8], still: Still<'_>, replacement: &[u8]) -> Vec<u8> {
    let Still { image, offset, .. } = still;
    let mut output = Vec::with_capacity(source.len() - image.payload.len() + replacement.len());
    output.extend_from_slice(&source[..offset]);
    image.write_replacement(&mut output, replacement);
    output.extend_from_slice(&source[offset + image.whole.len()..]);
    riff::set_riff_size(&mut output);
    output
}

fn read_still(source: &[u8], kind: ImageKind) -> Option<Still<'_>> {
    let mut chunks = riff::body(source)?;
    let mut canvas = None;
    let mut alpha_flag = false;
    if chunks.starts_with(b"VP8X") {
        let extended = Extended::read(source)?;
        if extended.flags & ANIMATION_FLAG != 0 {
            return None;
        }
        canvas = Some(extended.canvas);
        alpha_flag = extended.flags & ALPHA_FLAG != 0;
        chunks = extended.chunks;
    }
    let mut image = None;
    let mut alpha = None;
    while !chunks.is_empty() {
        let offset = source.len() - chunks.len();
        let chunk = Chunk::take(&mut chunks)?;
        match &chunk.tag {
            b"VP8L" if image.is_none() && kind == ImageKind::Lossless => {
                image = Some((chunk, offset));
            }
            b"VP8 " if image.is_none() && kind == ImageKind::Lossy => {
                image = Some((chunk, offset));
            }
            b"ALPH"
                if alpha_flag && alpha.is_none() && image.is_none() && kind == ImageKind::Lossy =>
            {
                alpha = Some(chunk);
            }
            b"VP8L" | b"VP8 " | b"VP8X" | b"ANIM" | b"ANMF" | b"ALPH" => return None,
            _ => {}
        }
    }
    let (image, offset) = image?;
    let dimensions = match kind {
        ImageKind::Lossless => decode::dimensions(image.payload)?,
        ImageKind::Lossy => {
            if alpha.is_some() != alpha_flag {
                return None;
            }
            riff::vp8_dimensions(image.payload)?
        }
    };
    if canvas.is_some_and(|value| value != dimensions) {
        return None;
    }
    Some(Still {
        image,
        alpha,
        offset,
        dimensions,
    })
}

pub(super) fn repack_bitstream(
    previous: &[u8],
    dimensions: (usize, usize),
    refine_prediction: bool,
) -> Option<Vec<u8>> {
    let (width, height) = dimensions;
    let original = decode::decode_rgba(previous)?;
    let mut replacement =
        encode_bitstream(&original, width as u32, height as u32, refine_prediction).ok()?;
    if replacement.len().div_ceil(2) >= previous.len().div_ceil(2) {
        return None;
    }
    // The VP8L header's alpha hint survives along with the actual samples.
    replacement[4] = (replacement[4] & !0x10) | (previous[4] & 0x10);
    if decode::dimensions(&replacement)? != dimensions
        || decode::decode_rgba(&replacement)? != original
    {
        return None;
    }
    Some(replacement)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode_lossless;

    #[test]
    fn decodes_an_odd_vp8_still_with_compressed_alpha() {
        let source = include_bytes!("../tests/fixtures/webp/odd-vp8-alpha.webp");
        let samples = include_bytes!("../tests/fixtures/webp/odd-vp8-alpha.rgba");
        let raster = decode_lossy(source).unwrap();
        assert_eq!((raster.width, raster.height), (5, 7));
        assert_eq!(raster.samples, samples);
        assert!(decode_lossless(source).is_none());
        assert!(decode_lossy(&source[..source.len() - 1]).is_none());

        let mut wrong_canvas = *source;
        wrong_canvas[24] += 1;
        assert!(decode_lossy(&wrong_canvas).is_none());
    }

    #[test]
    fn vp8_keyframe_uses_default_absolute_segment_values() {
        let source = include_bytes!("../tests/fixtures/webp/vp8-default-segment.webp");
        let raster = decode_lossy(source).unwrap();
        assert_eq!((raster.width, raster.height), (16, 16));
        assert_eq!(raster.samples, [130, 130, 130, 255].repeat(256));
    }

    #[test]
    fn reads_simple_and_extended_stills_with_hidden_samples() {
        let pixels = [178, 10, 50, 0, 20, 170, 45, 255].repeat(3);
        let simple = encode_lossless(&pixels, 3, 2).unwrap();
        let mut extended = simple[..12].to_vec();
        riff::write_header(&mut extended, b"VP8X", 10);
        extended.extend_from_slice(&[riff::ALPHA_FLAG, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
        extended.extend_from_slice(&simple[12..]);
        riff::write_header(&mut extended, b"JUNK", 2);
        extended.extend_from_slice(&[8, 4]);
        riff::set_riff_size(&mut extended);
        for input in [&simple, &extended] {
            let raster = decode_lossless(input).unwrap();
            assert_eq!((raster.width, raster.height), (3, 2));
            assert_eq!(raster.samples, pixels);
            assert!(decode_lossless(&input[..input.len() - 1]).is_none());
        }
        extended[24] = 9;
        assert!(decode_lossless(&extended).is_none());
    }
}
