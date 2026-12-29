//! AVIF container writing for a single opaque AV1 image.

#![deny(unsafe_code)]

mod heif;

use std::{borrow::Cow, error::Error, fmt};

mod encode;
mod readback;
mod sequence;

pub use encode::{
    encode_still_lossless, encode_still_lossy, encode_still_lossy_photo,
    encode_still_lossy_photo_with_angle_search, encode_still_lossy_photo_with_block_search,
    encode_still_lossy_photo_with_chroma_search, encode_still_lossy_photo_with_coding,
    encode_still_lossy_photo_with_directional_search, encode_still_lossy_photo_with_options,
    encode_still_lossy_photo_with_plane_quantizers,
    encode_still_lossy_photo_with_prediction_search, encode_still_lossy_photo_with_refinement,
    encode_still_lossy_photo_with_residual_search, encode_still_lossy_photo_with_search,
    encode_still_lossy_photo_with_smooth_partitions, encode_still_palette_lossy,
    encode_still_palette_planes, encode_still_rgba_lossless,
    encode_still_rgba_lossless_with_metadata, encode_still_rgba_lossy_photo,
    encode_still_rgba_lossy_photo_with_metadata, encode_still_rgba_lossy_photo_with_prepared,
    ColorPrimaries, EncodeError, PhotoAngleSearchOptions, PhotoBlockOptions,
    PhotoChromaSearchOptions, PhotoCoding, PhotoColor, PhotoMatrixLevel, PhotoOptions,
    PhotoPlaneQuantizerOptions, PhotoPredictionOptions, PhotoRefinement, PhotoResidualOptions,
    PhotoSearchOptions, PreparedRgbaPhoto, SegmentActivity,
};

pub use crate::heif::{Color, StillMetadata};
pub use readback::{decode_lossless, decode_rgba, decode_yuv, DecodeError, RgbRaster, RgbaRaster, YuvRaster};

/// An already encoded, synchronized AV1 image sample in low-overhead OBU format.
///
/// The caller supplies the decoded dimensions and color description. The
/// configuration record must describe the sequence header in the sample.
pub struct Still<'a> {
    pub width: u32,
    pub height: u32,
    pub color: Option<Color>,
    pub configuration: [u8; 4],
    pub sample: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteError {
    Dimensions,
    Configuration,
    Sample,
    UnsupportedSequence,
    FileTooLarge,
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "AV1 still dimensions must be in 1..=65536",
            Self::Configuration => "unsupported AV1 configuration for an AVIF still",
            Self::Sample => "AV1 sample must contain a sequence header and coded frame",
            Self::UnsupportedSequence => "AV1 sample uses unsupported sequence or frame features",
            Self::FileTooLarge => "AVIF file exceeds 32-bit container offsets",
        })
    }
}

impl Error for WriteError {}

/// Wrap one opaque AV1 sample in an AVIF file, preserving its coded bytes.
pub fn write_still(still: Still<'_>) -> Result<Vec<u8>, WriteError> {
    let units = scan_sample(still.sample, false)?;
    if units.sequence[0] >> 5 != still.configuration[1] >> 5 {
        return Err(WriteError::Configuration);
    }
    write_container(still, None, StillMetadata::default())
}

/// Wrap a single opaque AV1 key frame. Derives dimensions, codec configuration
/// and colour information from the sample, and omits delimiter and padding OBUs.
///
/// Accepts one operating point without timing information or spatial layers.
/// This function reads headers. The coded tiles are copied as supplied.
pub fn write_av1_still(sample: &[u8]) -> Result<Vec<u8>, WriteError> {
    write_av1_still_with_metadata(sample, StillMetadata::default())
}

/// Wrap a single opaque AV1 key frame together with optional EXIF/XMP metadata items.
pub fn write_av1_still_with_metadata(
    sample: &[u8],
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, WriteError> {
    let units = scan_sample(sample, true)?;
    if units.layered {
        return Err(WriteError::UnsupportedSequence);
    }
    let settings = sequence::read(units.sequence, units.frame)?;
    if settings.monochrome {
        return Err(WriteError::Configuration);
    }
    write_container(
        Still {
            width: settings.width,
            height: settings.height,
            color: settings.color,
            configuration: settings.configuration,
            sample: &units.compact,
        },
        None,
        metadata,
    )
}

/// Wrap a color AV1 key frame together with a monochrome AV1 alpha key frame in an AVIF file.
pub fn write_av1_still_with_alpha(
    color_sample: &[u8],
    alpha_sample: &[u8],
) -> Result<Vec<u8>, WriteError> {
    write_av1_still_with_alpha_and_metadata(color_sample, alpha_sample, StillMetadata::default())
}

/// Wrap a color AV1 key frame, monochrome alpha key frame, and optional EXIF/XMP metadata.
pub fn write_av1_still_with_alpha_and_metadata(
    color_sample: &[u8],
    alpha_sample: &[u8],
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, WriteError> {
    let color_units = scan_sample(color_sample, true)?;
    let alpha_units = scan_sample(alpha_sample, true)?;
    if color_units.layered || alpha_units.layered {
        return Err(WriteError::UnsupportedSequence);
    }
    let color_settings = sequence::read(color_units.sequence, color_units.frame)?;
    let alpha_settings = sequence::read(alpha_units.sequence, alpha_units.frame)?;
    if color_settings.monochrome || !alpha_settings.monochrome || !alpha_settings.full_range {
        return Err(WriteError::Configuration);
    }
    if (color_settings.width, color_settings.height)
        != (alpha_settings.width, alpha_settings.height)
    {
        return Err(WriteError::Dimensions);
    }
    let color_depth = match (
        color_settings.configuration[2] & 0x40 != 0,
        color_settings.configuration[2] & 0x20 != 0,
    ) {
        (false, false) => 8,
        (true, false) => 10,
        (true, true) => 12,
        _ => return Err(WriteError::Configuration),
    };
    let alpha_depth = match (
        alpha_settings.configuration[2] & 0x40 != 0,
        alpha_settings.configuration[2] & 0x20 != 0,
    ) {
        (false, false) => 8,
        (true, false) => 10,
        _ => return Err(WriteError::Configuration),
    };
    // AVIF §4 requires the auxiliary alpha item to share the primary item's bit depth.
    if alpha_depth != color_depth {
        return Err(WriteError::Configuration);
    }
    write_container(
        Still {
            width: color_settings.width,
            height: color_settings.height,
            color: color_settings.color,
            configuration: color_settings.configuration,
            sample: &color_units.compact,
        },
        Some(crate::heif::AlphaItem {
            item: b"av01",
            config_box: b"av1C",
            configuration: &alpha_settings.configuration,
            depth: alpha_depth,
            sample: &alpha_units.compact,
        }),
        metadata,
    )
}

fn write_container(
    still: Still<'_>,
    alpha: Option<crate::heif::AlphaItem<'_>>,
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, WriteError> {
    let Still {
        width,
        height,
        color,
        configuration,
        sample,
    } = still;
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(WriteError::Dimensions);
    }
    let [marker, profile_and_level, flags, delay] = configuration;
    let profile = profile_and_level >> 5;
    let depth = match (flags & 0x40 != 0, flags & 0x20 != 0) {
        (false, false) => 8,
        (true, false) => 10,
        (true, true) if profile == 2 => 12,
        _ => return Err(WriteError::Configuration),
    };
    if marker != 0x81 || profile > 2 || flags & 0x10 != 0 || delay != 0 {
        return Err(WriteError::Configuration);
    }
    crate::heif::write_with_alpha_and_metadata(
        crate::heif::ImageItem {
            brand: b"avif",
            item: b"av01",
            config_box: b"av1C",
            configuration: &configuration,
            width,
            height,
            depth,
            color,
            sample,
        },
        alpha,
        metadata,
    )
    .ok_or(WriteError::FileTooLarge)
}

struct Sample<'a> {
    sequence: &'a [u8],
    frame: &'a [u8],
    compact: Cow<'a, [u8]>,
    layered: bool,
}

fn scan_sample(sample: &[u8], strip_padding: bool) -> Result<Sample<'_>, WriteError> {
    let mut bytes = sample;
    let mut sequence = None;
    let mut frame = None;
    let mut tiles = false;
    let mut needs_tiles = false;
    let mut layered = false;
    let mut compact = Cow::Borrowed(sample);
    let mut copy_start = 0;
    while let Some((&header, rest)) = bytes.split_first() {
        if header & 0x81 != 0 {
            return Err(WriteError::Sample);
        }
        let start = sample.len() - bytes.len();
        bytes = rest;
        if header & 4 != 0 {
            let (&extension, rest) = bytes.split_first().ok_or(WriteError::Sample)?;
            if extension & 7 != 0 {
                return Err(WriteError::Sample);
            }
            layered |= extension != 0;
            bytes = rest;
        }
        let len = if header & 2 != 0 {
            read_obu_len(&mut bytes)?
        } else {
            bytes.len()
        };
        let (payload, rest) = bytes.split_at_checked(len).ok_or(WriteError::Sample)?;
        bytes = rest;
        match (header >> 3) & 15 {
            1 if sequence.is_none() && !payload.is_empty() => sequence = Some(payload),
            kind @ (3 | 6) if sequence.is_some() && frame.is_none() && !payload.is_empty() => {
                frame = Some(payload);
                needs_tiles = kind == 3;
            }
            4 if needs_tiles && !payload.is_empty() => tiles = true,
            2 if frame.is_none() && payload.is_empty() => {
                if strip_padding {
                    skip_unit(sample, &mut compact, &mut copy_start, start, bytes);
                }
            }
            15 if strip_padding => {
                skip_unit(sample, &mut compact, &mut copy_start, start, bytes);
            }
            1..=4 | 6 | 8 => return Err(WriteError::Sample),
            _ => {}
        }
    }
    if needs_tiles && !tiles {
        return Err(WriteError::Sample);
    }
    if let Cow::Owned(compact) = &mut compact {
        compact.extend_from_slice(&sample[copy_start..]);
    }
    Ok(Sample {
        sequence: sequence.ok_or(WriteError::Sample)?,
        frame: frame.ok_or(WriteError::Sample)?,
        compact,
        layered,
    })
}

fn skip_unit<'a>(
    sample: &'a [u8],
    compact: &mut Cow<'a, [u8]>,
    copy_start: &mut usize,
    start: usize,
    rest: &[u8],
) {
    let next = sample.len() - rest.len();
    if matches!(compact, Cow::Borrowed(_)) {
        if *copy_start == start {
            *compact = Cow::Borrowed(&sample[next..]);
            *copy_start = next;
            return;
        }
        *compact = Cow::Owned(Vec::with_capacity(sample.len()));
    }
    compact
        .to_mut()
        .extend_from_slice(&sample[*copy_start..start]);
    *copy_start = next;
}

fn read_obu_len(bytes: &mut &[u8]) -> Result<usize, WriteError> {
    let mut len = 0u64;
    for shift in (0..56).step_by(7) {
        let (&byte, rest) = bytes.split_first().ok_or(WriteError::Sample)?;
        *bytes = rest;
        len |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            if len <= u64::from(u32::MAX) {
                return usize::try_from(len).map_err(|_| WriteError::Sample);
            }
            break;
        }
    }
    Err(WriteError::Sample)
}

#[cfg(test)]
mod metadata_tests {
    use super::*;

    #[test]
    fn transparent_avif_preserves_exif_and_xmp_items() {
        let (w, h) = (16u32, 16u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 256) as u8;
            px[1] = 120;
            px[2] = 200;
            px[3] = if i % 2 == 0 { 128 } else { 255 };
        }
        let fake_tiff = b"II*\0\x08\0\0\0\0\0\0\0";
        let fake_xmp = b"<x:xmpmeta>tinyto</x:xmpmeta>";
        let meta = StillMetadata {
            exif: Some(fake_tiff),
            xmp: Some(fake_xmp),
        };
        let avif = encode_still_rgba_lossless_with_metadata(
            &rgba,
            w,
            h,
            ColorPrimaries::Bt709,
            meta,
        )
        .unwrap();
        assert!(avif.windows(4).any(|b| b == b"auxl"), "missing alpha auxl");
        assert!(avif.windows(4).any(|b| b == b"Exif"), "missing Exif infe");
        assert!(avif.windows(4).any(|b| b == b"cdsc"), "missing cdsc iref");
        assert!(avif.windows(fake_tiff.len()).any(|b| b == fake_tiff));
        assert!(avif.windows(fake_xmp.len()).any(|b| b == fake_xmp));
        let dec = decode_rgba(&avif).unwrap();
        assert_eq!(dec.samples, rgba);
    }

    #[test]
    fn prepared_rgba_photo_matches_direct_encode() {
        let (w, h) = (96u32, 80u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = ((x * 3 + y) % 256) as u8;
                rgba[i + 1] = ((x + y * 5) % 256) as u8;
                rgba[i + 2] = ((x * 2 + y * 2) % 256) as u8;
                rgba[i + 3] = if x < 12 && y < 12 { 0 } else if x < 24 { 180 } else { 255 };
            }
        }
        let prepared = PreparedRgbaPhoto::new(&rgba, [w, h], true).unwrap();
        assert!(prepared.has_transparency());
        for q in [40u8, 80, 140] {
            let nz = std::num::NonZeroU8::new(q).unwrap();
            let direct = encode_still_rgba_lossy_photo_with_metadata(
                &rgba,
                [w, h],
                nz,
                None,
                ColorPrimaries::Bt709,
                PhotoSearchOptions::default(),
                PhotoBlockOptions::default(),
                PhotoResidualOptions::default(),
                PhotoPlaneQuantizerOptions::default(),
                StillMetadata::default(),
            )
            .unwrap();
            let cached = encode_still_rgba_lossy_photo_with_prepared(
                &prepared,
                nz,
                None,
                ColorPrimaries::Bt709,
                PhotoSearchOptions::default(),
                PhotoBlockOptions::default(),
                PhotoResidualOptions::default(),
                PhotoPlaneQuantizerOptions::default(),
                StillMetadata::default(),
            )
            .unwrap();
            assert_eq!(cached, direct);
        }
    }
}
