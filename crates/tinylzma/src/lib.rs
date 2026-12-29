//! Pure-Rust LZMA/LZMA2 codec with lossless XZ and 7z archive recompressors.

#![forbid(unsafe_code)]

pub mod crc;
pub mod lzma;
#[cfg(feature = "sevenzip")]
pub mod sevenzip;
#[cfg(feature = "xz")]
pub mod xz;

pub use lzma::Effort;

pub(crate) fn invalid(message: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}
