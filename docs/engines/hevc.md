# Native HEVC & HEIC Engine Architecture (`tinymedia-hevc`)

`crates/tinymedia-hevc` implements a standalone Rust HEVC (H.265) video and HEIC still image encoder, exposed through two focused facade crates:

- `crates/tinyhevc`: video encoding, closed-loop rate control, and ISO-BMFF audio/metadata remuxing.
- `crates/tinyheic`: still HEIC encoding with auxiliary alpha, Display P3 CICP/ICC, multi-tile grids, and EXIF/XMP metadata.

## Core Pipeline

1. **GOP & Hierarchical B-Frame Planning**
   - Supports IDR + P + hierarchical B-frame reference groups constrained to **HEVC Level 4.1** DPB limits (`max_dec_pic_buffering` verified against FFmpeg and OxideAV).
   - Automatic initial QP, IDR QP offset, and chroma QP offset estimation with single-pass convergence.

2. **Wavefront Parallel Processing (WPP) & SIMD**
   - CTU-row WPP scheduling with panic/error-safe worker cancellation and deterministic CABAC output.
   - Optional `aarch64` NEON kernels for transforms, quantization row classification, coefficient group bitmaps, and fractional interpolation.

3. **Closed-Loop Perceptual Rate Control & 1-10 Speed Ladder**
   - Embedded 6-scale SSIMULACRA2 scorer (`score.rs`) with optional asynchronous Apple Silicon Metal GPU acceleration (`R495_METAL=auto`, 4.0x-6.2x faster per frame, -13.5% to -19.7% peak RSS).
   - Continuous `speed` (`1..=10`) ladder trading compression density (`High=3`, <= 7.40 MB) against throughput (`Balanced=6`, `Fast=9` at 24.3 s on 805 HD frames).

4. **Container & Remuxing Hardening**
   - Bounded ISO-BMFF parser enforcing explicit caps on `moov` allocation (128 MiB), uniform `stsz` sample tables (16M entries), and `stsd` slice bounds.
   - Lossless AAC/audio packet passthrough, silent AAC compaction, display rotation preservation (`tkhd`), and `StripLocation` metadata redaction.
