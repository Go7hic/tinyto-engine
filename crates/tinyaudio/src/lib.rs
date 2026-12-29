//! Zero-dependency Rust lossless audio codec engines: native FLAC frame encoder/decoder
//! (with optional aarch64 NEON LPC/CRC acceleration) and native ALAC packet optimizer.
//!
//! Dual-licensed under AGPL-3.0-only or a commercial license.

pub mod alac;
#[cfg(target_arch = "aarch64")]
pub mod crc16;
pub mod flac;
