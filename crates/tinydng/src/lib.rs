//! Pure-Rust lossless DNG / Apple ProRAW recompressor (`.dng` -> `.dng`).
//!
//! # Design
//! Parses the full TIFF/EP IFD + SubIFD + ExifIFD + GPSIFD graph, preserves all DNG
//! color/profile/calibration/Apple ProRAW tags verbatim, losslessly recompresses RAW sensor IFDs
//! using self-developed optimal Lossless JPEG (SOF3, `Compression = 7`), TIFF Deflate + Predictor
//! 2/3/34894/34895 (`Compression = 8`), or DNG 1.7 JPEG XL Modular (`Compression = 52546`), and
//! stream-verifies every sample and metadata tag via full round-trip decoding before emitting output.

#![forbid(unsafe_code)]

use std::fmt;

#[cfg(feature = "jxl")]
pub mod jxl_dng;
pub mod ljpeg;
pub mod packed;
pub mod tiff;

#[cfg(test)]
mod tests;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(detail) => write!(f, "invalid DNG/RAW: {detail}"),
            Self::Unsupported(detail) => write!(f, "unsupported DNG/RAW: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

/// Target compatibility mode for DNG lossless compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngCompressionMode {
    /// Universal DNG 1.4 compatibility: Lossless JPEG (SOF3, `Compression = 7`) for integer RAW
    /// and Deflate + Predictor 3 (`Compression = 8`) for floating-point HDR DNGs.
    /// Compatible with every version of Adobe Lightroom, Photoshop, ACR, Apple Photos, and Capture One.
    Compatible,
    /// Modern DNG 1.7 mode: additionally races pure-Rust JPEG XL Modular lossless
    /// (`Compression = 52546`) against SOF3 and Deflate, picking the smallest verified lossless codec.
    /// Compatible with Lightroom / Photoshop (2023+) and Apple Photos (macOS 14+ / iOS 17+).
    ModernJxl,
}

/// Options controlling lossless DNG recompression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DngOptions {
    pub mode: DngCompressionMode,
    /// When `true`, allows switching strip/tile geometry (e.g., to 256×256 DNG tiles) when smaller.
    pub allow_retile: bool,
}

impl Default for DngOptions {
    fn default() -> Self {
        Self {
            mode: DngCompressionMode::Compatible,
            allow_retile: true,
        }
    }
}

/// Codec chosen for the primary RAW IFD of a recompressed DNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngCodec {
    LosslessJpeg,
    Deflate,
    JpegXl,
}

impl DngCodec {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LosslessJpeg => "ljpeg-sof3",
            Self::Deflate => "deflate",
            Self::JpegXl => "jxl-lossless",
        }
    }
}

/// Result of lossless DNG recompression.
#[derive(Debug, Clone)]
pub struct DngOutput {
    pub bytes: Vec<u8>,
    pub codec: DngCodec,
    pub ifds_recompressed: usize,
}

/// Summary metadata extracted from a DNG file without decoding pixel data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DngInfo {
    pub dng_version: [u8; 4],
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub samples_per_pixel: u16,
    pub photometric: u32,
    pub compression: u32,
    pub is_float: bool,
    pub is_apple_proraw: bool,
    pub make: Option<String>,
    pub model: Option<String>,
    pub sub_ifd_count: usize,
}

/// Returns `true` if `input` is a Classic TIFF carrying the `DNGVersion` tag (`50706`).
pub fn is_dng(input: &[u8]) -> bool {
    tiff::DngFile::parse(input).is_ok_and(|doc| doc.is_dng())
}

/// Inspect a DNG file's dimensions, bit depth, photometric type, and Apple ProRAW markers.
pub fn inspect_dng(input: &[u8]) -> Result<DngInfo, Error> {
    tiff::inspect(input)
}

/// Losslessly recompress a DNG / Apple ProRAW file.
///
/// Returns `Ok(Some(DngOutput))` only when the output is strictly smaller than `input` and
/// passes full sample-for-sample and metadata round-trip verification.
pub fn recompress_dng(input: &[u8], options: DngOptions) -> Result<Option<DngOutput>, Error> {
    tiff::recompress(input, options)
}

/// Verify that two DNG files have identical metadata trees and identical decoded RAW samples
/// across every IFD and SubIFD.
pub fn verify_dng_samples(before: &[u8], after: &[u8]) -> Result<bool, Error> {
    tiff::verify_same_samples_and_metadata(before, after)
}
