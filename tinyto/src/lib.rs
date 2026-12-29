//! Modular Rust compression SDK for Tinyto.
//!
//! Third-party consumers can either depend on any individual format crate directly
//! (`tinygif`, `tinypng`, `tinyjpeg`, `tinywebp`, `tinyavif`, `tinyjxl`, `tinytiff`,
//! `tinybmp`, `tinyheic`, `tinyhevc`, `tinybrotli`, `tinybzip2`, `tinyzstd`, `tinylzma`),
//! or import `tinyto` with `default-features = false` and enable only the formats they need:
//!
//! ```toml
//! [dependencies]
//! tinyto = { version = "0.1", default-features = false, features = ["png", "webp", "zstd"] }
//! ```

#![forbid(unsafe_code)]

use std::fmt;

#[cfg(feature = "avif")]
pub use tinyavif as avif;
#[cfg(feature = "bmp")]
pub use tinybmp as bmp;
#[cfg(feature = "brotli")]
pub use tinybrotli as brotli;
#[cfg(feature = "bzip2")]
pub use tinybzip2 as bzip2;
#[cfg(feature = "gif")]
pub use tinygif as gif;
#[cfg(feature = "heic")]
pub use tinyheic as heic;
#[cfg(feature = "hevc")]
pub use tinyhevc as hevc;
#[cfg(feature = "jpeg")]
pub use tinyjpeg as jpeg;
#[cfg(feature = "jxl")]
pub use tinyjxl as jxl;
#[cfg(feature = "lzma")]
pub use tinylzma as lzma;
#[cfg(feature = "png")]
pub use tinypng as png;
#[cfg(feature = "tiff")]
pub use tinytiff as tiff;
#[cfg(feature = "webp")]
pub use tinywebp as webp;
#[cfg(feature = "zstd")]
pub use tinyzstd as zstd;

#[cfg(feature = "audio")]
pub use tinyaudio as audio;
#[cfg(feature = "dng")]
pub use tinydng as dng;
#[cfg(feature = "jbig2")]
pub use tinyjbig2 as jbig2;

/// Formats supported by Tinyto's modular format crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Gif,
    Png,
    Jpeg,
    Webp,
    Avif,
    Jxl,
    Tiff,
    Bmp,
    Heic,
    Hevc,
    Brotli,
    Bzip2,
    Zstd,
    Xz,
    SevenZip,
}

impl Format {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gif => "gif",
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Webp => "webp",
            Self::Avif => "avif",
            Self::Jxl => "jxl",
            Self::Tiff => "tiff",
            Self::Bmp => "bmp",
            Self::Heic => "heic",
            Self::Hevc => "hevc",
            Self::Brotli => "brotli",
            Self::Bzip2 => "bzip2",
            Self::Zstd => "zstd",
            Self::Xz => "xz",
            Self::SevenZip => "7z",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "gif" => Some(Self::Gif),
            "png" | "apng" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpeg),
            "webp" => Some(Self::Webp),
            "avif" => Some(Self::Avif),
            "jxl" => Some(Self::Jxl),
            "tif" | "tiff" => Some(Self::Tiff),
            "bmp" => Some(Self::Bmp),
            "heic" | "heif" => Some(Self::Heic),
            "hevc" | "h265" | "mp4" => Some(Self::Hevc),
            "br" | "brotli" => Some(Self::Brotli),
            "bz2" | "bzip2" => Some(Self::Bzip2),
            "zst" | "zstd" => Some(Self::Zstd),
            "xz" => Some(Self::Xz),
            "7z" | "sevenzip" => Some(Self::SevenZip),
            _ => None,
        }
    }
}

/// Effort level for format-level lossless optimization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    Fast,
    #[default]
    Smart,
    Archive,
}

#[derive(Debug)]
pub enum OptimizeError {
    UnsupportedFormat,
    FeatureDisabled(Format),
    Codec(String),
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFormat => write!(f, "unrecognized or unsupported input format"),
            Self::FeatureDisabled(fmt) => {
                write!(f, "format '{}' is not enabled in this tinyto build", fmt.as_str())
            }
            Self::Codec(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for OptimizeError {}

/// Returns the list of format names compiled into this `tinyto` build.
pub fn enabled_formats() -> Vec<&'static str> {
    let mut out = Vec::new();
    #[cfg(feature = "gif")]
    out.push("gif");
    #[cfg(feature = "png")]
    out.push("png");
    #[cfg(feature = "apng")]
    out.push("apng");
    #[cfg(feature = "jpeg")]
    out.push("jpeg");
    #[cfg(feature = "webp")]
    out.push("webp");
    #[cfg(feature = "avif")]
    out.push("avif");
    #[cfg(feature = "jxl")]
    out.push("jxl");
    #[cfg(feature = "tiff")]
    out.push("tiff");
    #[cfg(feature = "bmp")]
    out.push("bmp");
    #[cfg(feature = "heic")]
    out.push("heic");
    #[cfg(feature = "hevc")]
    out.push("hevc");
    #[cfg(feature = "brotli")]
    out.push("brotli");
    #[cfg(feature = "bzip2")]
    out.push("bzip2");
    #[cfg(feature = "zstd")]
    out.push("zstd");
    #[cfg(feature = "xz")]
    out.push("xz");
    #[cfg(feature = "sevenzip")]
    out.push("7z");
    out
}

/// Sniffs common container/image/archive magic headers from raw bytes.
pub fn detect_format(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some(Format::Gif);
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(Format::Png);
    }
    if bytes.len() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff {
        return Some(Format::Jpeg);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(Format::Webp);
    }
    if bytes.starts_with(&[0xff, 0x0a])
        || bytes.starts_with(&[0, 0, 0, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a])
    {
        return Some(Format::Jxl);
    }
    if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        return Some(Format::Tiff);
    }
    if bytes.starts_with(b"BM") {
        return Some(Format::Bmp);
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let box_len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let ftyp_end = if box_len >= 12 {
            box_len.min(bytes.len()).min(256)
        } else {
            12
        };
        let major = &bytes[8..12];
        let mut has_avif = major == b"avif" || major == b"avis";
        let mut has_heic = matches!(major, b"heic" | b"heix" | b"mif1" | b"msf1");
        if ftyp_end >= 16 {
            for compat in bytes[16..ftyp_end].chunks_exact(4) {
                if compat == b"avif" || compat == b"avis" {
                    has_avif = true;
                } else if matches!(compat, b"heic" | b"heix") {
                    has_heic = true;
                }
            }
        }
        if has_avif {
            return Some(Format::Avif);
        }
        if has_heic {
            return Some(Format::Heic);
        }
    }
    if bytes.starts_with(b"BZh") {
        return Some(Format::Bzip2);
    }
    if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return Some(Format::Zstd);
    }
    if bytes.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0x00]) {
        return Some(Format::Xz);
    }
    if bytes.starts_with(&[0x37, 0x7a, 0xbc, 0xaf, 0x27, 0x1c]) {
        return Some(Format::SevenZip);
    }
    None
}

/// Losslessly optimizes raw bytes for `format` (or auto-detected format when `None`)
/// using whichever individual format crates are compiled in.
///
/// Returns `Ok(Some(bytes))` when a strictly smaller verified output was produced,
/// or `Ok(None)` when the input is already optimal for the selected effort.
pub fn optimize_lossless(
    input: &[u8],
    format: Option<Format>,
    effort: Effort,
) -> Result<Option<Vec<u8>>, OptimizeError> {
    let _ = effort;
    let fmt = format.or_else(|| detect_format(input)).ok_or(OptimizeError::UnsupportedFormat)?;
    match fmt {
        Format::Gif => {
            #[cfg(feature = "gif")]
            {
                let anim = tinygif::Animation::decode(input, tinygif::DecodeLimits::default())
                    .map_err(|e| OptimizeError::Codec(e.to_string()))?;
                let opts = tinygif::Options::new(tinygif::Fidelity::Exact)
                    .max_bytes(input.len().saturating_sub(1));
                match tinygif::encode(&anim, &opts) {
                    Ok(out) if out.bytes.len() < input.len() => Ok(Some(out.bytes)),
                    Ok(_) | Err(tinygif::Error::NotReached { .. }) => Ok(None),
                    Err(e) => Err(OptimizeError::Codec(e.to_string())),
                }
            }
            #[cfg(not(feature = "gif"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Gif))
            }
        }
        Format::Png => {
            #[cfg(feature = "png")]
            {
                let limits = tinypng::ReadLimits::default();
                #[cfg(feature = "apng")]
                match tinypng::recompress_apng_outcome(input, limits) {
                    Ok(tinypng::ApngOutcome::Optimized(out)) if out.len() < input.len() => {
                        return Ok(Some(out));
                    }
                    Ok(tinypng::ApngOutcome::Optimized(_))
                    | Ok(tinypng::ApngOutcome::Unchanged) => {
                        return Ok(None);
                    }
                    Ok(tinypng::ApngOutcome::NotAnimated) => {}
                    Err(e) => return Err(OptimizeError::Codec(format!("{e:?}"))),
                }
                let parsed = tinypng::Png::read(input, limits)
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))?;
                match parsed.recompress() {
                    Some(out) if out.len() < input.len() => Ok(Some(out)),
                    _ => Ok(None),
                }
            }
            #[cfg(not(feature = "png"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Png))
            }
        }
        Format::Bmp => {
            #[cfg(feature = "bmp")]
            {
                let bmp = tinybmp::Bitmap::read(input)
                    .ok_or_else(|| OptimizeError::Codec("invalid or unsupported BMP".into()))?;
                Ok([bmp.native_png(), bmp.staging_png()]
                    .into_iter()
                    .flatten()
                    .filter(|png| png.len() < input.len() && bmp.matches_png(png))
                    .min_by_key(Vec::len))
            }
            #[cfg(not(feature = "bmp"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Bmp))
            }
        }
        Format::Jpeg => {
            #[cfg(feature = "jpeg")]
            {
                let limits = tinyjpeg::ReadLimits::default();
                let parsed = tinyjpeg::Jpeg::read(input, limits)
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))?;
                match parsed.recompress() {
                    Some(out) if out.len() < input.len() => {
                        parsed
                            .verify_recompression(&out, limits)
                            .map_err(|e| OptimizeError::Codec(format!("{e:?}")))?;
                        Ok(Some(out))
                    }
                    _ => Ok(None),
                }
            }
            #[cfg(not(feature = "jpeg"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Jpeg))
            }
        }
        Format::Webp => {
            #[cfg(feature = "webp")]
            {
                let _ = effort;
                if let Some(out) = tinywebp::recompress_lossless(input) {
                    if out.len() < input.len() {
                        return Ok(Some(out));
                    }
                }
                if let Some(out) = tinywebp::recompress_vp8_still(input) {
                    if out.len() < input.len() {
                        return Ok(Some(out));
                    }
                }
                if let Some(out) = tinywebp::recompress_animation(input) {
                    if out.len() < input.len() {
                        return Ok(Some(out));
                    }
                }
                Ok(None)
            }
            #[cfg(not(feature = "webp"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Webp))
            }
        }
        Format::Tiff => {
            #[cfg(feature = "tiff")]
            {
                let _ = effort;
                let out = tinytiff::recompress(input)
                    .map_err(|e| OptimizeError::Codec(e.to_string()))?;
                Ok(out.filter(|b| b.len() < input.len()))
            }
            #[cfg(not(feature = "tiff"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Tiff))
            }
        }
        Format::Brotli => {
            #[cfg(feature = "brotli")]
            {
                let e = match effort {
                    Effort::Fast => tinybrotli::Effort::Fast,
                    Effort::Smart => tinybrotli::Effort::Smart,
                    Effort::Archive => tinybrotli::Effort::Archive,
                };
                tinybrotli::recompress(input, e).map_err(|e| OptimizeError::Codec(e.to_string()))
            }
            #[cfg(not(feature = "brotli"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Brotli))
            }
        }
        Format::Bzip2 => {
            #[cfg(feature = "bzip2")]
            {
                let e = match effort {
                    Effort::Fast => tinybzip2::Effort::Fast,
                    Effort::Smart => tinybzip2::Effort::Smart,
                    Effort::Archive => tinybzip2::Effort::Archive,
                };
                tinybzip2::recompress(input, e)
                    .map(|opt| opt.map(|r| r.bytes))
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
            }
            #[cfg(not(feature = "bzip2"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Bzip2))
            }
        }
        Format::Zstd => {
            #[cfg(feature = "zstd")]
            {
                let e = match effort {
                    Effort::Fast => tinyzstd::Effort::Fast,
                    Effort::Smart => tinyzstd::Effort::Smart,
                    Effort::Archive => tinyzstd::Effort::Archive,
                };
                tinyzstd::recompress(input, e)
                    .map(|opt| opt.map(|r| r.bytes))
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
            }
            #[cfg(not(feature = "zstd"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Zstd))
            }
        }
        Format::Xz => {
            #[cfg(feature = "xz")]
            {
                let e = match effort {
                    Effort::Fast => tinylzma::Effort::Fast,
                    Effort::Smart => tinylzma::Effort::Smart,
                    Effort::Archive => tinylzma::Effort::Archive,
                };
                tinylzma::xz::recompress(input, e)
                    .map(|opt| opt.map(|r| r.bytes))
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
            }
            #[cfg(not(feature = "xz"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Xz))
            }
        }
        Format::SevenZip => {
            #[cfg(feature = "sevenzip")]
            {
                let e = match effort {
                    Effort::Fast => tinylzma::Effort::Fast,
                    Effort::Smart => tinylzma::Effort::Smart,
                    Effort::Archive => tinylzma::Effort::Archive,
                };
                tinylzma::sevenzip::recompress(input, e)
                    .map(|opt| opt.map(|r| r.bytes))
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
            }
            #[cfg(not(feature = "sevenzip"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::SevenZip))
            }
        }
        Format::Avif | Format::Jxl | Format::Heic | Format::Hevc => {
            Err(OptimizeError::UnsupportedFormat)
        }
    }
}

/// Converts a supported still to an exact 8-bit encoding from its stored samples.
/// Files that rely on a color profile, orientation, or a wider sample depth are declined.
pub fn convert_lossless(input: &[u8], target: Format) -> Result<Vec<u8>, OptimizeError> {
    if !matches!(target, Format::Png | Format::Webp | Format::Avif | Format::Jxl) {
        return Err(OptimizeError::UnsupportedFormat);
    }
    let raster: Option<(u32, u32, Vec<u8>)> = match detect_format(input) {
        #[cfg(feature = "bmp")]
        Some(Format::Bmp) => {
            let bmp = tinybmp::Bitmap::read(input).ok_or(OptimizeError::UnsupportedFormat)?;
            let (width, height) = bmp.dimensions();
            if target == Format::Png {
                return bmp
                    .native_png()
                    .or_else(|| bmp.staging_png())
                    .filter(|png| bmp.matches_png(png))
                    .ok_or_else(|| OptimizeError::Codec("BMP to PNG conversion failed".into()));
            }
            Some((width, height, bmp.rgba().flatten().collect()))
        }
        #[cfg(feature = "png")]
        Some(Format::Png) => {
            let limits = tinypng::ReadLimits {
                max_decoded_bytes: 64 << 20,
                max_pixels: 16 << 20,
            };
            let png = tinypng::Png::read(input, limits)
                .map_err(|error| OptimizeError::Codec(error.to_string()))?;
            if !png.can_convert_to_srgb8() {
                return Err(OptimizeError::UnsupportedFormat);
            }
            let (width, height) = png.dimensions();
            Some((width, height, png.rgba8().into_flattened()))
        }
        #[cfg(feature = "webp")]
        Some(Format::Webp) => {
            let pixels = tinywebp::decode_lossless_srgb(input)
                .ok_or(OptimizeError::UnsupportedFormat)?;
            Some((pixels.width, pixels.height, pixels.samples))
        }
        _ => None,
    };
    let (width, height, rgba) = raster.ok_or(OptimizeError::UnsupportedFormat)?;
    encode_rgba(&rgba, width, height, target, 100)
}

/// Encodes raw 8-bit straight-alpha RGBA pixels (`width * height * 4` bytes) into `target`
/// at `quality` (`0..=100`, where `100` selects lossless coding for PNG/WebP/AVIF/JXL).
pub fn encode_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    target: Format,
    quality: u8,
) -> Result<Vec<u8>, OptimizeError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| OptimizeError::Codec("image dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgba.len() != expected {
        return Err(OptimizeError::Codec(format!(
            "expected {} RGBA bytes for {}x{}, got {}",
            expected,
            width,
            height,
            rgba.len()
        )));
    }
    let quality = quality.min(100);
    match target {
        Format::Png => {
            #[cfg(feature = "png")]
            {
                if quality == 100 {
                    tinypng::encode_png(tinypng::Raster {
                        width,
                        height,
                        pixels: tinypng::Pixels::Rgba8(rgba),
                    })
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
                } else {
                    let q = tinypng::quantize::quantize_rgba(
                        rgba,
                        width,
                        height,
                        tinypng::quantize::QuantizeOptions {
                            quality: f32::from(quality),
                            ..Default::default()
                        },
                    )
                    .ok_or_else(|| OptimizeError::Codec("PNG palette quantization failed".into()))?;
                    tinypng::encode_png(tinypng::Raster {
                        width,
                        height,
                        pixels: tinypng::Pixels::Indexed {
                            indices: &q.indices,
                            palette: &q.palette,
                        },
                    })
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
                }
            }
            #[cfg(not(feature = "png"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Png))
            }
        }
        Format::Jpeg => {
            #[cfg(feature = "jpeg")]
            {
                let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
                for px in rgba.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                let opts = tinyjpeg::Options {
                    quality: quality.max(1),
                    ..Default::default()
                };
                tinyjpeg::encode(
                    tinyjpeg::Raster {
                        width,
                        height,
                        pixels: tinyjpeg::Pixels::Rgb8(&rgb),
                    },
                    &opts,
                )
                .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
            }
            #[cfg(not(feature = "jpeg"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Jpeg))
            }
        }
        Format::Webp => {
            #[cfg(feature = "webp")]
            {
                if quality == 100 {
                    tinywebp::encode_lossless(rgba, width, height)
                        .map_err(|e| OptimizeError::Codec(e.to_string()))
                } else {
                    // Map quality 0..99 -> VP8 quantizer 115..8 (lower quantizer = higher quality).
                    let quantizer = (115u16.saturating_sub((u16::from(quality) * 107) / 99)).clamp(4, 120) as u8;
                    tinywebp::encode_lossy(
                        rgba,
                        width,
                        height,
                        tinywebp::LossyOptions {
                            quantizer,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
                }
            }
            #[cfg(not(feature = "webp"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Webp))
            }
        }
        Format::Avif => {
            #[cfg(feature = "avif")]
            {
                if quality == 100 {
                    tinyavif::encode_still_rgba_lossless(
                        rgba,
                        width,
                        height,
                        tinyavif::ColorPrimaries::Bt709,
                    )
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
                } else {
                    // Map quality 0..99 -> AV1 quantizer 235..24.
                    let q_val = (235u16.saturating_sub((u16::from(quality) * 211) / 99)).clamp(8, 240) as u8;
                    let q = std::num::NonZeroU8::new(q_val).unwrap();
                    tinyavif::encode_still_rgba_lossy_photo(
                        rgba,
                        [width, height],
                        q,
                        None,
                        tinyavif::ColorPrimaries::Bt709,
                        tinyavif::PhotoSearchOptions::default(),
                        tinyavif::PhotoBlockOptions::default(),
                        tinyavif::PhotoResidualOptions::default(),
                        tinyavif::PhotoPlaneQuantizerOptions::default(),
                    )
                    .map_err(|e| OptimizeError::Codec(e.to_string()))
                }
            }
            #[cfg(not(feature = "avif"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Avif))
            }
        }
        Format::Jxl => {
            #[cfg(feature = "jxl")]
            {
                if quality == 100 {
                    tinyjxl::encode_lossless(tinyjxl::Pixels::Rgba(rgba), width, height)
                        .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
                } else {
                    // Map quality 0..99 -> VarDCT precision 4..128.
                    let precision = (4 + (u16::from(quality) * 124) / 99).clamp(1, 256);
                    tinyjxl::encode_vardct(
                        tinyjxl::Pixels::Rgba(rgba),
                        width,
                        height,
                        tinyjxl::VarDctOptions {
                            precision,
                            ..Default::default()
                        },
                    )
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
                }
            }
            #[cfg(not(feature = "jxl"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Jxl))
            }
        }
        Format::Heic => {
            #[cfg(feature = "heic")]
            {
                // Map quality 0..100 -> HEVC QP 46..14.
                let qp = (46u16.saturating_sub((u16::from(quality) * 32) / 100)).clamp(12, 48) as u8;
                tinyheic::encode_still_rgba_heic(rgba, width, height, qp, None)
                    .map_err(|e| OptimizeError::Codec(format!("{e:?}")))
            }
            #[cfg(not(feature = "heic"))]
            {
                Err(OptimizeError::FeatureDisabled(Format::Heic))
            }
        }
        _ => Err(OptimizeError::UnsupportedFormat),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8, 255]);
            }
        }
        rgba
    }

    #[test]
    fn encodes_rgba_across_enabled_image_formats() {
        let rgba = sample_rgba(32, 32);
        #[cfg(feature = "png")]
        {
            let lossless = encode_rgba(&rgba, 32, 32, Format::Png, 100).unwrap();
            assert_eq!(detect_format(&lossless), Some(Format::Png));
            let quant = encode_rgba(&rgba, 32, 32, Format::Png, 75).unwrap();
            assert_eq!(detect_format(&quant), Some(Format::Png));
        }
        #[cfg(feature = "jpeg")]
        {
            let jpg = encode_rgba(&rgba, 32, 32, Format::Jpeg, 80).unwrap();
            assert_eq!(detect_format(&jpg), Some(Format::Jpeg));
        }
        #[cfg(feature = "webp")]
        {
            let w_lossless = encode_rgba(&rgba, 32, 32, Format::Webp, 100).unwrap();
            let w_lossy = encode_rgba(&rgba, 32, 32, Format::Webp, 80).unwrap();
            assert_eq!(detect_format(&w_lossless), Some(Format::Webp));
            assert_eq!(detect_format(&w_lossy), Some(Format::Webp));
        }
        #[cfg(feature = "avif")]
        {
            let avif = encode_rgba(&rgba, 32, 32, Format::Avif, 80).unwrap();
            assert_eq!(detect_format(&avif), Some(Format::Avif));
        }
        #[cfg(feature = "jxl")]
        {
            let jxl = encode_rgba(&rgba, 32, 32, Format::Jxl, 85).unwrap();
            assert_eq!(detect_format(&jxl), Some(Format::Jxl));
        }
        #[cfg(feature = "heic")]
        {
            let heic = encode_rgba(&rgba, 32, 32, Format::Heic, 80).unwrap();
            assert_eq!(detect_format(&heic), Some(Format::Heic));
        }
    }

    #[test]
    fn detects_magic_headers() {
        assert_eq!(detect_format(b"GIF89a......"), Some(Format::Gif));
        assert_eq!(detect_format(b"\x89PNG\r\n\x1a\n...."), Some(Format::Png));
        assert_eq!(detect_format(&[0xff, 0xd8, 0xff, 0xe0]), Some(Format::Jpeg));
        assert_eq!(detect_format(b"RIFF\x00\x00\x00\x00WEBP"), Some(Format::Webp));
        assert_eq!(detect_format(b"BZh91AY&SY"), Some(Format::Bzip2));
        assert_eq!(detect_format(&[0x28, 0xb5, 0x2f, 0xfd]), Some(Format::Zstd));
        assert_eq!(detect_format(&[0xfd, b'7', b'z', b'X', b'Z', 0x00]), Some(Format::Xz));
        assert_eq!(detect_format(&[0x37, 0x7a, 0xbc, 0xaf, 0x27, 0x1c]), Some(Format::SevenZip));
    }

    #[test]
    fn lists_compiled_formats() {
        let formats = enabled_formats();
        assert!(!formats.is_empty());
        #[cfg(feature = "brotli")]
        assert!(formats.contains(&"brotli"));
        #[cfg(feature = "png")]
        assert!(formats.contains(&"png"));
    }

    #[cfg(all(feature = "png", feature = "apng"))]
    #[test]
    fn optimize_lossless_apng_is_idempotent() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/apng-packed-palette.png");
        if !fixture.exists() {
            return;
        }
        let raw = std::fs::read(&fixture).unwrap();
        let first = optimize_lossless(&raw, None, Effort::Smart)
            .expect("first APNG optimization must succeed");
        let optimized = first.unwrap_or(raw);
        let second = optimize_lossless(&optimized, None, Effort::Smart)
            .expect("re-optimizing an already-optimal APNG must return Ok(None), not error");
        assert!(second.is_none());
    }
}
