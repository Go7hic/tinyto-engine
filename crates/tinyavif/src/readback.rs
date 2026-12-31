//! Readback for Tinyimg's opaque and transparent AV1 stills (single and multi-tile).

use super::{
    encode::{read_lossless, read_lossy, ColorPrimaries},
    scan_sample, sequence, Color, Sample,
};
use std::{error::Error, fmt};

#[derive(Debug, PartialEq, Eq)]
pub struct RgbRaster {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<u8>,
}

/// An 8-bit RGBA still decoded from Tinyimg's opaque or transparent AVIF container.
#[derive(Debug, PartialEq, Eq)]
pub struct RgbaRaster {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<u8>,
    pub color: Color,
    pub has_alpha: bool,
}

/// A full-range 4:4:4 still with one [Y, Cb, Cr] triple per pixel.
#[derive(Debug, PartialEq, Eq)]
pub struct YuvRaster {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<[u16; 3]>,
    pub(super) depth: u8,
    pub(super) color: Color,
}

impl YuvRaster {
    pub fn bit_depth(&self) -> u8 {
        self.depth
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// Convert the supported full-range CICP matrices to packed sRGB samples.
    pub fn to_rgb8(&self) -> Result<RgbRaster, DecodeError> {
        let (kr, kb): (i64, i64) = if self.color.matrix == 6 {
            (2990, 1140)
        } else {
            (2126, 722)
        };
        const SCALE: i64 = 10_000;
        let kg = SCALE - kr - kb;
        let center = 1 << (self.depth - 1);
        let max = 2 * center - 1;
        let denominator = SCALE * kg * i64::from(max);
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(self.samples.len() * 3)
            .map_err(|_| DecodeError::Allocation)?;
        for &[y, cb, cr] in &self.samples {
            let [y, cb, cr] = [
                i64::from(y),
                i64::from(cb) - i64::from(center),
                i64::from(cr) - i64::from(center),
            ];
            let red = 2 * (SCALE - kr) * cr;
            let blue = 2 * (SCALE - kb) * cb;
            let y = y * SCALE * kg;
            let rgb = [y + kg * red, y - kr * red - kb * blue, y + kg * blue];
            samples.extend(rgb.map(|sample| {
                ((255 * sample + denominator / 2) / denominator).clamp(0, 255) as u8
            }));
        }
        Ok(RgbRaster {
            width: self.width,
            height: self.height,
            samples,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Container,
    Unsupported,
    Bitstream,
    Allocation,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Container => "invalid or unsupported primary AVIF item",
            Self::Unsupported => "unsupported AV1 still parameters",
            Self::Bitstream => "invalid AV1 tile",
            Self::Allocation => "could not allocate the AV1 raster",
        })
    }
}

impl Error for DecodeError {}

/// Decode the 8-bit lossless RGB still layout written by Tinyimg.
/// Returns tightly packed RGB, without color conversion or an alpha plane.
pub fn decode_lossless(input: &[u8]) -> Result<RgbRaster, DecodeError> {
    let (item, _) = parse_avif(input).ok_or(DecodeError::Container)?;
    if item.depth != 8 || item.color.matrix != 0 {
        return Err(DecodeError::Container);
    }
    let primaries = ColorPrimaries::from_code(item.color.primaries).ok_or(DecodeError::Unsupported)?;
    let (settings, units) = item.read()?;
    read_lossless::decode(&settings, units.sequence, units.frame, primaries)
}

/// Decode Tinyimg's 8-bit and 10-bit intra AVIF stills into full-range YCbCr.
/// Returns the coded precision after the frame's in-loop filters.
pub fn decode_yuv(input: &[u8]) -> Result<YuvRaster, DecodeError> {
    let (item, _) = parse_avif(input).ok_or(DecodeError::Container)?;
    if !matches!((item.depth, item.color.matrix), (8, 1) | (10, 1 | 6)) {
        return Err(DecodeError::Unsupported);
    }
    let primaries = ColorPrimaries::from_code(item.color.primaries).ok_or(DecodeError::Unsupported)?;
    let (settings, units) = item.read()?;
    let samples = read_lossy::decode(
        &settings,
        units.sequence,
        units.frame,
        item.depth,
        primaries,
        item.color.matrix,
    )?;
    Ok(YuvRaster {
        width: settings.width,
        height: settings.height,
        samples,
        depth: item.depth,
        color: item.color,
    })
}

/// Decode any Tinyimg AVIF still (lossless or lossy, opaque or with auxiliary alpha,
/// single-tile or multi-tile, sRGB or Display P3) into tightly packed 8-bit RGBA.
pub fn decode_rgba(input: &[u8]) -> Result<RgbaRaster, DecodeError> {
    const MAX_PIXELS: usize = 25_000_000;
    let (item, alpha_item) = parse_avif(input).ok_or(DecodeError::Container)?;
    let primaries = ColorPrimaries::from_code(item.color.primaries).ok_or(DecodeError::Unsupported)?;
    let rgb = if item.depth == 8 && item.color.matrix == 0 {
        let (settings, units) = item.read()?;
        let pixels = (settings.width as usize)
            .checked_mul(settings.height as usize)
            .ok_or(DecodeError::Allocation)?;
        if pixels == 0 || pixels > MAX_PIXELS {
            return Err(DecodeError::Allocation);
        }
        read_lossless::decode(&settings, units.sequence, units.frame, primaries)?
    } else if matches!((item.depth, item.color.matrix), (8, 1) | (10, 1 | 6)) {
        let (settings, units) = item.read()?;
        let pixels = (settings.width as usize)
            .checked_mul(settings.height as usize)
            .ok_or(DecodeError::Allocation)?;
        if pixels == 0 || pixels > MAX_PIXELS {
            return Err(DecodeError::Allocation);
        }
        let yuv = YuvRaster {
            width: settings.width,
            height: settings.height,
            samples: read_lossy::decode(
                &settings,
                units.sequence,
                units.frame,
                item.depth,
                primaries,
                item.color.matrix,
            )?,
            depth: item.depth,
            color: item.color,
        };
        yuv.to_rgb8()?
    } else {
        return Err(DecodeError::Unsupported);
    };

    let (alpha_plane, has_alpha) = if let Some(alpha) = alpha_item {
        let (alpha_settings, alpha_units) = alpha.read()?;
        let plane = if !alpha_settings.cdef {
            match read_lossless::decode_mono(&alpha_settings, alpha_units.sequence, alpha_units.frame)
            {
                Ok(plane) => plane,
                Err(DecodeError::Unsupported) => {
                    read_lossy::decode_mono(&alpha_settings, alpha_units.sequence, alpha_units.frame)?
                }
                Err(err) => return Err(err),
            }
        } else {
            read_lossy::decode_mono(&alpha_settings, alpha_units.sequence, alpha_units.frame)?
        };
        (Some(plane), true)
    } else {
        (None, false)
    };

    let pixel_count = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .ok_or(DecodeError::Allocation)?;
    let rgba_bytes = pixel_count.checked_mul(4).ok_or(DecodeError::Allocation)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(rgba_bytes)
        .map_err(|_| DecodeError::Allocation)?;
    match alpha_plane {
        Some(alpha) => {
            if alpha.len() != pixel_count {
                return Err(DecodeError::Bitstream);
            }
            for (px, a) in rgb.samples.chunks_exact(3).zip(alpha) {
                samples.extend_from_slice(&[px[0], px[1], px[2], a]);
            }
        }
        None => {
            for px in rgb.samples.chunks_exact(3) {
                samples.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    Ok(RgbaRaster {
        width: rgb.width,
        height: rgb.height,
        samples,
        color: item.color,
        has_alpha,
    })
}

struct Primary<'a> {
    sample: &'a [u8],
    width: u32,
    height: u32,
    config: [u8; 4],
    depth: u8,
    color: Color,
}

impl<'a> Primary<'a> {
    fn read(&self) -> Result<(sequence::Settings, Sample<'a>), DecodeError> {
        let units = scan_sample(self.sample, false).map_err(|_| DecodeError::Bitstream)?;
        let settings =
            sequence::read(units.sequence, units.frame).map_err(|_| DecodeError::Unsupported)?;
        if units.layered
            || settings.monochrome
            || settings.configuration != self.config
            || (settings.width, settings.height) != (self.width, self.height)
            || settings.color != Some(self.color)
        {
            return Err(DecodeError::Unsupported);
        }
        Ok((settings, units))
    }
}

struct Alpha<'a> {
    sample: &'a [u8],
    width: u32,
    height: u32,
    config: [u8; 4],
}

impl<'a> Alpha<'a> {
    fn read(&self) -> Result<(sequence::Settings, Sample<'a>), DecodeError> {
        let units = scan_sample(self.sample, false).map_err(|_| DecodeError::Bitstream)?;
        let settings =
            sequence::read(units.sequence, units.frame).map_err(|_| DecodeError::Unsupported)?;
        if units.layered
            || !settings.monochrome
            || settings.configuration != self.config
            || (settings.width, settings.height) != (self.width, self.height)
        {
            return Err(DecodeError::Unsupported);
        }
        Ok((settings, units))
    }
}

fn parse_avif(input: &[u8]) -> Option<(Primary<'_>, Option<Alpha<'_>>)> {
    let (_, brand) = single_box(input, b"ftyp")?;
    if !brand.starts_with(b"avif") {
        return None;
    }
    let (_, metadata) = single_box(input, b"meta")?;
    let metadata = metadata.strip_prefix(&[0; 4])?;
    let (_, item) = single_box(metadata, b"pitm")?;
    if item != [0, 0, 0, 0, 0, 1] {
        return None;
    }
    let (_, info) = single_box(metadata, b"iinf")?;
    let info = info.strip_prefix(&[0, 0, 0, 0])?;
    let (count_bytes, info_rest) = info.split_first_chunk::<2>()?;
    let item_count = u16::from_be_bytes(*count_bytes);
    if !(1..=4).contains(&item_count) {
        return None;
    }
    let infes = collect_boxes(info_rest)?;
    if infes.len() != item_count as usize {
        return None;
    }
    if infes[0] != (b"infe", b"\x02\0\0\0\0\x01\0\0av01\0".as_slice()) {
        return None;
    }
    let has_alpha = infes
        .get(1)
        .is_some_and(|e| *e == (b"infe", b"\x02\0\0\x01\0\x02\0\0av01\0".as_slice()));
    let meta_start = if has_alpha { 2 } else { 1 };
    for &(kind, body) in &infes[meta_start..] {
        if kind != b"infe" || body.len() < 12 {
            return None;
        }
        let item_type = &body[8..12];
        if item_type != b"Exif" && item_type != b"mime" {
            return None;
        }
    }

    if has_alpha {
        let (_, iref) = single_box(metadata, b"iref")?;
        let iref = iref.strip_prefix(&[0; 4])?;
        let refs = collect_boxes(iref)?;
        if !refs
            .iter()
            .any(|&(k, body)| k == b"auxl" && body == [0, 2, 0, 1, 0, 1])
        {
            return None;
        }
    }

    let (_, location) = single_box(metadata, b"iloc")?;
    let loc = location.strip_prefix(&[0, 0, 0, 0, 0x44, 0])?;
    let (loc_count_bytes, mut loc) = loc.split_first_chunk::<2>()?;
    if u16::from_be_bytes(*loc_count_bytes) != item_count {
        return None;
    }
    let (mdat_offset, mdat) = single_box(input, b"mdat")?;
    let mut primary_sample = None;
    let mut alpha_sample = None;
    for expected_id in 1..=item_count {
        let (hdr, rest) = loc.split_first_chunk::<6>()?;
        let item_id = u16::from_be_bytes([hdr[0], hdr[1]]);
        if item_id != expected_id || hdr[2..] != [0, 0, 0, 1] {
            return None;
        }
        let (ext, rest) = rest.split_first_chunk::<8>()?;
        loc = rest;
        let offset = u32::from_be_bytes(ext[..4].try_into().ok()?) as usize;
        let length = u32::from_be_bytes(ext[4..].try_into().ok()?) as usize;
        let rel = offset.checked_sub(mdat_offset)?;
        let end = rel.checked_add(length)?;
        let slice = mdat.get(rel..end)?;
        if item_id == 1 {
            primary_sample = Some(slice);
        } else if has_alpha && item_id == 2 {
            alpha_sample = Some(slice);
        }
    }
    if !loc.is_empty() {
        return None;
    }
    let primary_sample = primary_sample?;

    let (_, properties) = single_box(metadata, b"iprp")?;
    let (_, associations) = single_box(properties, b"ipma")?;
    let (_, property_list) = single_box(properties, b"ipco")?;
    let props = collect_boxes(property_list)?;

    // Parse primary properties (1: ispe, 2: pixi, 3: av1C, 4: colr).
    if props.len() < 4 {
        return None;
    }
    let (k1, geometry) = props[0];
    let (k2, plane_depth) = props[1];
    let (k3, configuration) = props[2];
    let (k4, color) = props[3];
    if (k1, k2, k3, k4) != (b"ispe", b"pixi", b"av1C", b"colr") {
        return None;
    }
    let geometry: &[u8; 8] = geometry.strip_prefix(&[0; 4])?.try_into().ok()?;
    let [depth, cb, cr] =
        *<&[u8; 3]>::try_from(plane_depth.strip_prefix(&[0, 0, 0, 0, 3])?).ok()?;
    let &[prim_hi, prim_lo, tr_hi, tr_lo, mat_hi, mat_lo, range] =
        <&[u8; 7]>::try_from(color.strip_prefix(b"nclx")?).ok()?;
    let config: [u8; 4] = configuration.try_into().ok()?;
    if depth != cb
        || depth != cr
        || depth != if config[2] & 0x40 == 0 { 8 } else { 10 }
        || range != 0x80
    {
        return None;
    }
    let width = u32::from_be_bytes(geometry[..4].try_into().ok()?);
    let height = u32::from_be_bytes(geometry[4..].try_into().ok()?);

    let alpha = if !has_alpha {
        if props.len() != 4 || associations != [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 4, 1, 2, 0x83, 4] {
            return None;
        }
        None
    } else {
        if props.len() != 8
            || associations
                != [
                    0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 4, 1, 2, 0x83, 4, 0, 2, 5, 1, 5, 0x86, 0x87, 8,
                ]
        {
            return None;
        }
        let (k5, a_pixi) = props[4];
        let (k6, a_av1c) = props[5];
        let (k7, a_auxc) = props[6];
        let (k8, a_colr) = props[7];
        if (k5, k6, k7, k8) != (b"pixi", b"av1C", b"auxC", b"colr") {
            return None;
        }
        if a_pixi != [0, 0, 0, 0, 1, 8] {
            return None;
        }
        let a_config: [u8; 4] = a_av1c.try_into().ok()?;
        if a_config[2] & 0x10 == 0 || a_config[2] & 0x40 != 0 {
            return None;
        }
        if a_auxc != b"\0\0\0\0urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0" {
            return None;
        }
        if a_colr != b"nclx\0\x02\0\x02\0\x02\x80" {
            return None;
        }
        Some(Alpha {
            sample: alpha_sample?,
            width,
            height,
            config: a_config,
        })
    };

    Some((
        Primary {
            sample: primary_sample,
            width,
            height,
            config,
            depth,
            color: Color {
                primaries: u16::from_be_bytes([prim_hi, prim_lo]),
                transfer: u16::from_be_bytes([tr_hi, tr_lo]),
                matrix: u16::from_be_bytes([mat_hi, mat_lo]),
                full_range: true,
            },
        },
        alpha,
    ))
}

fn collect_boxes(input: &[u8]) -> Option<Vec<(&[u8; 4], &[u8])>> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < input.len() {
        let (header, _) = input[at..].split_first_chunk::<8>()?;
        let length = u32::from_be_bytes(header[..4].try_into().ok()?) as usize;
        if length < 8 || length > input.len() - at {
            return None;
        }
        let kind: &[u8; 4] = header[4..].try_into().ok()?;
        out.push((kind, &input[at + 8..at + length]));
        at += length;
    }
    Some(out)
}

fn single_box<'a>(input: &'a [u8], kind: &[u8; 4]) -> Option<(usize, &'a [u8])> {
    let mut at = 0;
    let mut body = None;
    while at < input.len() {
        let (header, _) = input[at..].split_first_chunk::<8>()?;
        let length = u32::from_be_bytes(header[..4].try_into().ok()?) as usize;
        if length < 8 || length > input.len() - at {
            return None;
        }
        if &header[4..] == kind
            && body
                .replace((at + 8, &input[at + 8..at + length]))
                .is_some()
        {
            return None;
        }
        at += length;
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        encode_still_lossless, encode_still_lossy_photo_with_coding, PhotoCoding, PhotoColor,
        PhotoOptions,
    };
    use std::num::NonZeroU8;

    #[test]
    fn reproduces_rgb_from_palettes_and_residuals_on_odd_edges() {
        let (width, height) = (81, 65);
        let mut rgba = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let pixel = if x < 48 {
                    let shade = [15, 40, 231][(x / 9 + y / 7) as usize % 3];
                    [shade, 20, 60, 255]
                } else {
                    [
                        (x * 17 + y * 31) as u8,
                        (x * 23 - y * 13) as u8,
                        y as u8,
                        255,
                    ]
                };
                rgba.extend_from_slice(&pixel);
            }
        }
        let encoded = encode_still_lossless(&rgba, width as u32, height as u32).unwrap();
        let decoded = decode_lossless(&encoded).unwrap();
        assert_eq!(
            (decoded.width, decoded.height),
            (width as u32, height as u32)
        );
        assert!(decoded
            .samples
            .chunks_exact(3)
            .zip(rgba.chunks_exact(4))
            .all(|(a, b)| a == &b[..3]));
        assert_eq!(
            decode_lossless(&encoded[..encoded.len() - 1]),
            Err(DecodeError::Container)
        );
    }

    #[test]
    fn reproduces_filtered_ten_bit_planes_on_odd_edges() {
        let (width, height) = (33, 27);
        let mut rgba = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgba.extend([
                    (x * 29 + y * 11 + x / 8 * 67) as u8,
                    (x * 7 + y * 31 + y / 8 * 59) as u8,
                    (x * 3 + y * 13 + (x + y) / 8 * 71) as u8,
                    255,
                ]);
            }
        }
        let file = encode_still_lossy_photo_with_coding(
            &rgba,
            width,
            height,
            NonZeroU8::new(91).unwrap(),
            PhotoCoding {
                quantization: PhotoOptions {
                    adaptive_quantization: 12,
                    coefficient_pruning: 35,
                    fine_partitions: true,
                },
                color: PhotoColor::Bt709Ten,
                partition_search: true,
            },
        )
        .unwrap();
        let decoded = decode_yuv(&file).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.bit_depth()),
            (width, height, 10)
        );
        // The expected checksum was measured on libdav1d's post-CDEF samples.
        let checksum = decoded
            .samples
            .iter()
            .flatten()
            .fold(0xcbf29ce484222325u64, |value, &sample| {
                (value ^ u64::from(sample)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(checksum, 0xddb5_02c3_3689_d08e);
        assert_eq!(
            decode_yuv(&file[..file.len() - 1]),
            Err(DecodeError::Container)
        );
    }

    #[test]
    fn roundtrips_lossless_rgba_with_alpha_and_display_p3() {
        use crate::{encode_still_rgba_lossless, ColorPrimaries};
        let (width, height) = (73u32, 51u32);
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let alpha = if x < 20 {
                    0
                } else if x < 44 {
                    ((x * 7 + y * 5) % 256) as u8
                } else {
                    255
                };
                rgba.extend_from_slice(&[
                    (x * 13 + y * 7) as u8,
                    (x * 5 + y * 19) as u8,
                    (x * 11 + y * 3) as u8,
                    alpha,
                ]);
            }
        }
        for primaries in [ColorPrimaries::Bt709, ColorPrimaries::DisplayP3] {
            let encoded = encode_still_rgba_lossless(&rgba, width, height, primaries).unwrap();
            let decoded = decode_rgba(&encoded).unwrap();
            assert_eq!((decoded.width, decoded.height), (width, height));
            assert!(decoded.has_alpha);
            assert_eq!(
                decoded.color.primaries,
                if primaries == ColorPrimaries::DisplayP3 {
                    12
                } else {
                    1
                }
            );
            assert_eq!(decoded.samples, rgba);
        }
    }

    #[test]
    fn roundtrips_lossy_rgba_with_lossless_and_lossy_alpha_and_display_p3() {
        use crate::{
            encode_still_rgba_lossy_photo, ColorPrimaries, PhotoBlockOptions,
            PhotoPlaneQuantizerOptions, PhotoResidualOptions, PhotoSearchOptions,
        };
        let (width, height) = (67u32, 49u32);
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let alpha = if x < 16 {
                    0
                } else if x < 48 {
                    ((x - 16) * 8).min(255) as u8
                } else {
                    255
                };
                rgba.extend_from_slice(&[
                    (x * 4 + 30) as u8,
                    (y * 5 + 20) as u8,
                    ((x + y) * 2 + 40) as u8,
                    alpha,
                ]);
            }
        }
        let search = PhotoSearchOptions {
            coding: PhotoCoding {
                quantization: PhotoOptions {
                    adaptive_quantization: 8,
                    coefficient_pruning: 25,
                    fine_partitions: true,
                },
                color: PhotoColor::Bt709Ten,
                partition_search: true,
            },
            ..PhotoSearchOptions::default()
        };

        // 1) Lossless alpha + Display P3
        let lossless_alpha = encode_still_rgba_lossy_photo(
            &rgba,
            [width, height],
            NonZeroU8::new(64).unwrap(),
            None,
            ColorPrimaries::DisplayP3,
            search,
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        let dec1 = decode_rgba(&lossless_alpha).unwrap();
        assert!(dec1.has_alpha);
        assert_eq!(dec1.color.primaries, 12);
        // Alpha channel MUST be bit-exact when alpha_quantizer is None.
        for (got, want) in dec1.samples.chunks_exact(4).zip(rgba.chunks_exact(4)) {
            assert_eq!(got[3], want[3]);
        }

        // 2) Lossy alpha + Bt709
        let lossy_alpha = encode_still_rgba_lossy_photo(
            &rgba,
            [width, height],
            NonZeroU8::new(64).unwrap(),
            NonZeroU8::new(40),
            ColorPrimaries::Bt709,
            search,
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        let dec2 = decode_rgba(&lossy_alpha).unwrap();
        assert!(dec2.has_alpha);
        assert_eq!(dec2.color.primaries, 1);
        assert_eq!(dec2.samples.len(), rgba.len());
        let max_alpha_err = dec2
            .samples
            .chunks_exact(4)
            .zip(rgba.chunks_exact(4))
            .map(|(g, w)| g[3].abs_diff(w[3]))
            .max()
            .unwrap();
        assert!(
            max_alpha_err <= 20,
            "unexpected lossy alpha error: {max_alpha_err}"
        );
    }

    #[test]
    fn roundtrips_multi_tile_lossless_and_lossy_with_alpha() {
        use crate::{
            encode::TileGrid, encode_still_rgba_lossless, encode_still_rgba_lossy_photo,
            ColorPrimaries, PhotoBlockOptions, PhotoPlaneQuantizerOptions, PhotoResidualOptions,
            PhotoSearchOptions,
        };
        // Check rounding edge case: 65x70 SBs = 4160x4480 -> tileWidth=33, 33*70=2310 > 2304 -> needs 2x2 tiles.
        let edge_grid = TileGrid::for_frame(4160, 4480);
        assert!(edge_grid.tile_width_sb <= 64);
        assert!(edge_grid.tile_width_sb * edge_grid.tile_height_sb <= 64 * 36);
        assert!(edge_grid.num_tiles() >= 4);

        // Actual multi-tile encode+decode: 4160 x 37 (width > 4096 -> 2x1 tiles, odd height).
        let (width, height) = (4160u32, 37u32);
        let grid = TileGrid::for_frame(width as usize, height as usize);
        assert_eq!((grid.tile_cols, grid.tile_rows), (2, 1));
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let alpha = if x % 512 < 32 {
                    0
                } else if x % 512 < 96 {
                    128
                } else {
                    255
                };
                rgba.extend_from_slice(&[
                    ((x / 8) * 3 + y * 5) as u8,
                    ((x / 16) * 7 + y * 3) as u8,
                    (x + y * 11) as u8,
                    alpha,
                ]);
            }
        }
        let lossless =
            encode_still_rgba_lossless(&rgba, width, height, ColorPrimaries::DisplayP3).unwrap();
        let dec_ll = decode_rgba(&lossless).unwrap();
        assert_eq!((dec_ll.width, dec_ll.height), (width, height));
        assert!(dec_ll.has_alpha);
        assert_eq!(dec_ll.color.primaries, 12);
        assert_eq!(dec_ll.samples, rgba);

        let lossy = encode_still_rgba_lossy_photo(
            &rgba,
            [width, height],
            NonZeroU8::new(80).unwrap(),
            NonZeroU8::new(48),
            ColorPrimaries::DisplayP3,
            PhotoSearchOptions {
                coding: PhotoCoding {
                    quantization: PhotoOptions {
                        adaptive_quantization: 10,
                        coefficient_pruning: 20,
                        fine_partitions: false,
                    },
                    color: PhotoColor::Bt709Ten,
                    partition_search: false,
                },
                ..PhotoSearchOptions::default()
            },
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        let dec_ly = decode_rgba(&lossy).unwrap();
        assert_eq!((dec_ly.width, dec_ly.height), (width, height));
        assert!(dec_ly.has_alpha);
        assert_eq!(dec_ly.color.primaries, 12);
        assert_eq!(dec_ly.samples.len(), rgba.len());
    }

    #[test]
    #[ignore = "requires ffmpeg in PATH for independent libdav1d AVIF container verification"]
    fn matches_ffmpeg_libdav1d_on_alpha_p3_and_multitile() {
        use crate::{
            encode_still_rgba_lossless, encode_still_rgba_lossy_photo, ColorPrimaries,
            PhotoBlockOptions, PhotoPlaneQuantizerOptions, PhotoResidualOptions,
            PhotoSearchOptions,
        };
        use std::process::Command;

        let dir = std::env::temp_dir().join("tinyimg_avif_verify");
        let _ = std::fs::create_dir_all(&dir);

        let verify_case = |name: &str,
                           avif_bytes: &[u8],
                           width: u32,
                           height: u32,
                           expected_exact_rgba: Option<&[u8]>,
                           expected_exact_alpha: Option<&[u8]>,
                           expected_p3: bool| {
            let path = dir.join(format!("{name}.avif"));
            std::fs::write(&path, avif_bytes).unwrap();

            // 1. Check ffprobe reports expected dimensions & primaries (and alpha stream if present).
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_streams",
                    "-of",
                    "default=noprint_wrappers=1",
                ])
                .arg(&path)
                .output()
                .expect("ffprobe must be available");
            assert!(
                probe.status.success(),
                "{name}: ffprobe failed: {}",
                String::from_utf8_lossy(&probe.stderr)
            );
            let probe_out = String::from_utf8_lossy(&probe.stdout);
            assert!(
                probe_out.contains(&format!("width={width}")),
                "{name}: wrong width in ffprobe:\n{probe_out}"
            );
            assert!(
                probe_out.contains(&format!("height={height}")),
                "{name}: wrong height in ffprobe:\n{probe_out}"
            );
            if expected_p3 {
                assert!(
                    probe_out.contains("color_primaries=smpte432"),
                    "{name}: expected smpte432 (Display P3) in ffprobe:\n{probe_out}"
                );
            }

            // 2. Decode both color stream (0:v:0) and alpha stream (0:v:1) with ffmpeg (libdav1d).
            let color_raw = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&path)
                .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .output()
                .expect("ffmpeg color decode failed");
            assert!(
                color_raw.status.success(),
                "{name}: ffmpeg color decode failed: {}",
                String::from_utf8_lossy(&color_raw.stderr)
            );
            assert_eq!(color_raw.stdout.len(), (width * height * 3) as usize);

            let alpha_raw = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&path)
                .args(["-map", "0:v:1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                .output()
                .expect("ffmpeg alpha decode failed");
            assert!(
                alpha_raw.status.success(),
                "{name}: ffmpeg alpha decode failed: {}",
                String::from_utf8_lossy(&alpha_raw.stderr)
            );
            assert_eq!(alpha_raw.stdout.len(), (width * height) as usize);

            let native = decode_rgba(avif_bytes).unwrap();
            assert_eq!((native.width, native.height), (width, height));
            assert!(native.has_alpha);

            // Alpha plane MUST match ffmpeg/libdav1d 100% bit-for-bit on EVERY pixel!
            let native_alpha: Vec<u8> = native.samples.chunks_exact(4).map(|p| p[3]).collect();
            assert_eq!(
                native_alpha, alpha_raw.stdout,
                "{name}: native alpha disagrees with ffmpeg/libdav1d!"
            );
            if let Some(exact_alpha) = expected_exact_alpha {
                assert_eq!(
                    alpha_raw.stdout, exact_alpha,
                    "{name}: ffmpeg/libdav1d alpha disagrees with lossless source!"
                );
            }
            if let Some(exact_rgba) = expected_exact_rgba {
                let exact_rgb: Vec<u8> = exact_rgba
                    .chunks_exact(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                assert_eq!(
                    color_raw.stdout, exact_rgb,
                    "{name}: ffmpeg/libdav1d RGB disagrees with lossless source!"
                );
            } else {
                // For lossy YUV, verify native RGB matches ffmpeg RGB within +-1 rounding
                // (libdav1d YUV->RGB swscale vs integer exact matrix).
                let native_rgb: Vec<u8> = native
                    .samples
                    .chunks_exact(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                let max_diff = native_rgb
                    .iter()
                    .zip(color_raw.stdout.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_diff <= 2,
                    "{name}: native vs ffmpeg RGB max diff {max_diff} > 2"
                );
            }
            eprintln!(
                "VERIFIED {name}: {}x{}, {} bytes, ffmpeg/libdav1d parity OK (P3={expected_p3})",
                width,
                height,
                avif_bytes.len()
            );
        };

        // Case 1 & 2: Single-tile odd-sized RGBA lossless + lossy (both lossless & lossy alpha) + P3
        let (w1, h1) = (73u32, 51u32);
        let mut rgba1 = Vec::with_capacity((w1 * h1 * 4) as usize);
        for y in 0..h1 {
            for x in 0..w1 {
                let a = if x < 20 {
                    0
                } else if x < 44 {
                    ((x * 7 + y * 5) % 256) as u8
                } else {
                    255
                };
                rgba1.extend_from_slice(&[
                    (x * 13 + y * 7) as u8,
                    (x * 5 + y * 19) as u8,
                    (x * 11 + y * 3) as u8,
                    a,
                ]);
            }
        }
        let alpha1: Vec<u8> = rgba1.chunks_exact(4).map(|p| p[3]).collect();
        let ll_p3 = encode_still_rgba_lossless(&rgba1, w1, h1, ColorPrimaries::DisplayP3).unwrap();
        verify_case(
            "lossless_rgba_p3",
            &ll_p3,
            w1,
            h1,
            Some(&rgba1),
            Some(&alpha1),
            true,
        );

        let search = PhotoSearchOptions {
            coding: PhotoCoding {
                quantization: PhotoOptions {
                    adaptive_quantization: 8,
                    coefficient_pruning: 25,
                    fine_partitions: true,
                },
                color: PhotoColor::Bt709Ten,
                partition_search: true,
            },
            ..PhotoSearchOptions::default()
        };
        let ly_lla_p3 = encode_still_rgba_lossy_photo(
            &rgba1,
            [w1, h1],
            NonZeroU8::new(64).unwrap(),
            None,
            ColorPrimaries::DisplayP3,
            search,
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        verify_case(
            "lossy_rgba_lossless_alpha_p3",
            &ly_lla_p3,
            w1,
            h1,
            None,
            Some(&alpha1),
            true,
        );

        let ly_lya = encode_still_rgba_lossy_photo(
            &rgba1,
            [w1, h1],
            NonZeroU8::new(64).unwrap(),
            NonZeroU8::new(40),
            ColorPrimaries::Bt709,
            PhotoSearchOptions {
                matrices: [
                    crate::PhotoMatrixLevel::Level4,
                    crate::PhotoMatrixLevel::Flat,
                ],
                ..search
            },
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        verify_case("lossy_rgba_lossy_alpha_qm", &ly_lya, w1, h1, None, None, false);

        // Case 3 & 4: Multi-tile (4160x37 -> 2x1 tiles) lossless RGBA + lossy RGBA P3
        let (w2, h2) = (4160u32, 37u32);
        let mut rgba2 = Vec::with_capacity((w2 * h2 * 4) as usize);
        for y in 0..h2 {
            for x in 0..w2 {
                let a = if x % 512 < 32 {
                    0
                } else if x % 512 < 96 {
                    128
                } else {
                    255
                };
                rgba2.extend_from_slice(&[
                    ((x / 8) * 3 + y * 5) as u8,
                    ((x / 16) * 7 + y * 3) as u8,
                    (x + y * 11) as u8,
                    a,
                ]);
            }
        }
        let alpha2: Vec<u8> = rgba2.chunks_exact(4).map(|p| p[3]).collect();
        let mt_ll = encode_still_rgba_lossless(&rgba2, w2, h2, ColorPrimaries::DisplayP3).unwrap();
        verify_case(
            "multitile_lossless_rgba_p3",
            &mt_ll,
            w2,
            h2,
            Some(&rgba2),
            Some(&alpha2),
            true,
        );

        let mt_ly = encode_still_rgba_lossy_photo(
            &rgba2,
            [w2, h2],
            NonZeroU8::new(80).unwrap(),
            NonZeroU8::new(48),
            ColorPrimaries::DisplayP3,
            PhotoSearchOptions {
                coding: PhotoCoding {
                    quantization: PhotoOptions {
                        adaptive_quantization: 10,
                        coefficient_pruning: 20,
                        fine_partitions: false,
                    },
                    color: PhotoColor::Bt709Ten,
                    partition_search: false,
                },
                ..PhotoSearchOptions::default()
            },
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        verify_case(
            "multitile_lossy_rgba_p3",
            &mt_ly,
            w2,
            h2,
            None,
            None,
            true,
        );

        // Case 5 & 6: Bit-exact 10-bit YUV parity vs libdav1d on odd-edge (33x27)
        // and multi-stripe Wiener loop-restored (160x140) photo frames.
        let verify_yuv10_exact = |name: &str, avif: &[u8], w: u32, h: u32, expect_lr: bool| {
            let path = dir.join(format!("{name}.avif"));
            std::fs::write(&path, avif).unwrap();
            let decoded = decode_yuv(avif).unwrap();
            assert_eq!((decoded.width, decoded.height, decoded.bit_depth()), (w, h, 10));
            if expect_lr {
                let (primary, _) = parse_avif(avif).unwrap();
                let (settings, _) = primary.read().unwrap();
                assert!(settings.restoration, "{name}: expected Wiener restoration enabled");
            }
            let out = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    path.to_str().unwrap(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv444p10le",
                    "-",
                ])
                .output()
                .expect("ffmpeg failed to run");
            assert!(
                out.status.success(),
                "{name}: ffmpeg yuv444p10le decode failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let n = (w * h) as usize;
            assert_eq!(out.stdout.len(), n * 3 * 2, "{name}: raw yuv10 byte count");
            let mut max_diff = 0i32;
            for p in 0..3 {
                for i in 0..n {
                    let off = (p * n + i) * 2;
                    let ff = u16::from_le_bytes([out.stdout[off], out.stdout[off + 1]]);
                    let nat = decoded.samples[i][p];
                    max_diff = max_diff.max((i32::from(ff) - i32::from(nat)).abs());
                }
            }
            assert_eq!(max_diff, 0, "{name}: native vs libdav1d yuv10 max diff {max_diff} != 0");
            eprintln!("VERIFIED {name}: {w}x{h}, {} bytes, bit-exact yuv444p10le parity OK", avif.len());
        };

        let mut odd_rgba = Vec::new();
        for y in 0..27u32 {
            for x in 0..33u32 {
                odd_rgba.extend([
                    (x * 29 + y * 11 + x / 8 * 67) as u8,
                    (x * 7 + y * 31 + y / 8 * 59) as u8,
                    (x * 3 + y * 13 + (x + y) / 8 * 71) as u8,
                    255,
                ]);
            }
        }
        let odd_avif = encode_still_lossy_photo_with_coding(
            &odd_rgba,
            33,
            27,
            NonZeroU8::new(91).unwrap(),
            PhotoCoding {
                quantization: PhotoOptions {
                    adaptive_quantization: 12,
                    coefficient_pruning: 35,
                    fine_partitions: true,
                },
                color: PhotoColor::Bt709Ten,
                partition_search: true,
            },
        )
        .unwrap();
        verify_yuv10_exact("odd_33x27_ten_bit", &odd_avif, 33, 27, false);

        let (w3, h3) = (160u32, 140u32);
        let mut wiener_rgba = vec![255u8; (w3 * h3 * 4) as usize];
        for y in 0..h3 {
            for x in 0..w3 {
                let i = ((y * w3 + x) * 4) as usize;
                let fx = x as f32;
                let fy = y as f32;
                wiener_rgba[i] = (128.0
                    + 90.0 * (fx * 0.27 + fy * 0.19).sin()
                    + 30.0 * (fx * 0.71 - fy * 0.53).cos())
                .clamp(0.0, 255.0) as u8;
                wiener_rgba[i + 1] = (128.0
                    + 80.0 * (fx * 0.13 - fy * 0.31).sin()
                    + 40.0 * (fx * 0.43 + fy * 0.61).cos())
                .clamp(0.0, 255.0) as u8;
                wiener_rgba[i + 2] = (128.0
                    + 85.0 * (fx * 0.37 + fy * 0.11).cos()
                    + 35.0 * (fx * 0.59 - fy * 0.23).sin())
                .clamp(0.0, 255.0) as u8;
            }
        }
        let wiener_avif = encode_still_rgba_lossy_photo(
            &wiener_rgba,
            [w3, h3],
            NonZeroU8::new(130).unwrap(),
            None,
            ColorPrimaries::Bt709,
            PhotoSearchOptions::default(),
            PhotoBlockOptions::default(),
            PhotoResidualOptions::default(),
            PhotoPlaneQuantizerOptions::default(),
        )
        .unwrap();
        verify_yuv10_exact("wiener_160x140_ten_bit", &wiener_avif, w3, h3, true);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
