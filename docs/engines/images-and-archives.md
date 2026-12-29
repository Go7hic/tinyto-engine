# Native Image, Document & Archive Engines

## Images (`crates/tiny*`)

All image format crates share pure-Rust entropy coding primitives (`crates/tinyimg-entropy`) and avoid GPL/LGPL/C++ codec dependencies:

- **`tinypng`**: Native PNG & APNG decoder/recompressor with a GPL-free perceptual palette quantizer (`quantize.rs`), adaptive scanline filtering, bounded scanline/inflate memory guards, and optimal DEFLATE coding.
- **`tinyjpeg`**: Lossless JPEG Huffman optimization, progressive scan repacking, and pixel-verified transcoding.
- **`tinywebp`**: Native lossless VP8L + lossy VP8 still encoder, compressed alpha channel coding, and parallel animated WebP recompression.
- **`tinyavif`**: Pure-Rust AV1/AVIF still encoder supporting RGBA alpha, Display P3, multi-tile grids, and bounded pixel/range-coder readback verification.
- **`tinyjxl`**: Pure-Rust JPEG XL Modular and VarDCT encoder/decoder with bounded Huffman trees (`MAX_TREE_NODES = 4095`), bounded alphabet size (`4096`), and checked reservations.
- **`tinytiff` / `tinybmp` / `tinydng`**: Lossless TIFF (strip/tile LZW/DEFLATE), BMP, and RAW DNG (Lossless JPEG / JXL-in-DNG) codecs.
- **`tinygif`**: Lossless and SSIMULACRA2-guided perceptual GIF optimizer with LZW distance search, frame disposal optimization, and dedicated WebAssembly worker build.

## Document Binary Image (`crates/tinyjbig2`)

- Zero-dependency, `#![forbid(unsafe_code)]` ITU-T T.88 lossless JBIG2 encoder and independent decoder (generic region arithmetic/MMR coding with bounded 256 MiB padded-canvas guard).

## Lossless Streams & Archives (`#![forbid(unsafe_code)]`)

- **`tinybrotli`**: Native Brotli decoder and optimal-parse recompressor with embedded RFC 7932 static dictionary.
- **`tinybzip2`**: Native Bzip2 block-sorting (BWT + MTF + multi-table Huffman) recompressor.
- **`tinyzstd`**: Native Zstandard frame/block parser and recompressor with bounded upfront allocations and shared multi-frame size budgets.
- **`tinylzma`**: Native LZMA / LZMA2, XZ, and 7z lossless recompressor with bounded dictionary/output preallocation caps.
