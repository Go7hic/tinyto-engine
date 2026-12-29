//! Tinyimg facade re-exporting Tinyto's independent per-format native image crates.
//!
//! Third-party callers can either depend on any individual format crate directly
//! (`tinypng`, `tinyjpeg`, `tinywebp`, `tinyavif`, `tinyjxl`, `tinytiff`, `tinybmp`),
//! or depend on `tinyimg` with `default-features = false` and only the desired format features.

#![forbid(unsafe_code)]

pub use tinyimg_entropy::{byte_code_lengths, prefix_code_lengths};

#[cfg(feature = "png")]
pub use tinypng::deflate::archive::{
    compress as deflate_archive, compress_entry as deflate_archive_entry, Effort as DeflateEffort,
};
#[cfg(feature = "png")]
pub use tinypng::deflate::compress_raw as deflate_raw;
#[cfg(feature = "png")]
pub use tinypng::inflate::{
    decompress_bounded as inflate_zlib, decompress_raw as inflate_raw, InflateError,
};

#[cfg(feature = "avif-native")]
pub use tinyavif as avif;
#[cfg(feature = "bmp")]
pub use tinybmp as bmp;
#[cfg(feature = "dng")]
pub use tinydng as dng;
#[cfg(feature = "jpeg")]
pub use tinyjpeg as jpeg;
#[cfg(feature = "jxl-native")]
pub use tinyjxl as jxl;
#[cfg(feature = "png")]
pub use tinypng as png;
#[cfg(feature = "tiff")]
pub use tinytiff as tiff;
#[cfg(feature = "webp-native")]
pub use tinywebp as webp;
