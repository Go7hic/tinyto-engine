#![forbid(unsafe_code)]
//! Pure-Rust lossless JBIG2 (ITU-T T.88) encoder and independent standard-based decoder
//! for embedded 1-bit PDF image streams.
//!
//! Dual-licensed under AGPL-3.0-only or a commercial license.

pub mod decode;
pub mod encode;

pub use decode::{decode_pdf_image, MqDecoder, Statistics};
pub use encode::{encode_pdf_image, encode_pdf_image_with, MqEncoder};
