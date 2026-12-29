//! Native FLAC frame reader, decoder, and LPC/Rice frame encoder.

pub mod bits;
pub mod encode;
pub mod frame;

pub use encode::{frame as encode_frame, from_pcm, from_silence, Search};
pub use frame::{u24, Frame, StreamInfo};

pub(crate) use std::io;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
