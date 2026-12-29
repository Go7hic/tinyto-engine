# Native Audio Engines (`tinyaudio`)

`crates/tinyaudio` provides zero-dependency, pure-Rust lossless audio codecs (with optional `aarch64` NEON CRC-16 acceleration):

## 1. Native FLAC (`tinyaudio::flac`)

- Full FLAC frame parser, verifier, and encoder supporting 8/16/24-bit PCM across mono and multi-channel streams.
- Exhaustive fixed-predictor (`0..=4`) and LPC order search with Levinson-Durbin recursion, Golomb-Rice partition optimization, and exact CRC-8 / CRC-16 framing.
- Independent decode verification guarantees sample-for-sample PCM identity across every emitted frame.

## 2. Native ALAC (`tinyaudio::alac`)

- Lossless Apple Lossless Audio Codec (ALAC) packet decoder, re-encoder, and adaptive predictor optimizer.
- Supports mono (`SCE`) and stereo (`CPE`) with adaptive interleaving (`interlacing_shift`, `interlacing_leftweight`), Rice parameter search, and checked `i32` widening to prevent `i16` overflow on extreme waveforms.
- Designed to plug into ISO-BMFF/M4A containers without external FFmpeg or CoreAudio dependencies.
