//! Native lossless ALAC packet decoder and predictor/Rice recompression optimizer.

pub mod bits;
pub mod packet;
pub mod predict;
pub mod rice;

pub use packet::recompress;

pub(crate) use std::io;

/// Parsed 28-byte ALAC magic cookie (`alac` box codec configuration).
#[derive(Debug, PartialEq, Eq)]
pub struct Config {
    pub frame_len: usize,
    pub depth: u32,
    pub history_multiplier: u32,
    pub initial_history: u32,
    pub rice_limit: u32,
    pub channels: usize,
    pub sample_rate: u32,
}

impl Config {
    pub fn read(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != 28 || bytes[..4] != [0; 4] || bytes[8] != 0 {
            return Err(invalid("unsupported ALAC codec configuration"));
        }
        let config = Self {
            frame_len: u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize,
            depth: u32::from(bytes[9]),
            history_multiplier: u32::from(bytes[10]),
            initial_history: u32::from(bytes[11]),
            rice_limit: u32::from(bytes[12]),
            channels: usize::from(bytes[13]),
            sample_rate: u32::from_be_bytes(bytes[24..28].try_into().unwrap()),
        };
        if !(1..=4096).contains(&config.frame_len)
            || !matches!(config.depth, 16 | 20 | 24 | 32)
            || config.history_multiplier != 40
            || !(8..=14).contains(&config.rice_limit)
            || !(1..=8).contains(&config.channels)
            || config.sample_rate == 0
        {
            return Err(invalid("unsupported ALAC codec configuration values"));
        }
        Ok(config)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Balanced,
    Maximum,
}

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
