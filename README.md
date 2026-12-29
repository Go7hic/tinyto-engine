# tinyto-engine

Modular, pure-Rust compression engines for images, animation, video, audio, documents, and archives.

Dual-licensed under **AGPL-3.0-only** and a **Commercial License** (see [LICENSE](./LICENSE) and [LICENSE-DUAL.md](./LICENSE-DUAL.md)).

## Repository Layout

```text
tinyto-engine/
├── crates/                 # All Rust engine crates (single-format codecs + unified SDK)
│   ├── tinyto/             # Unified Rust SDK entry point (Cargo feature per format)
│   ├── tinypng/            # PNG / APNG
│   ├── tinyjpeg/           # JPEG
│   ├── tinywebp/           # WebP
│   ├── tinyavif/           # AVIF
│   ├── tinyjxl/            # JPEG XL
│   ├── tinytiff/           # TIFF
│   ├── tinybmp/            # BMP
│   ├── tinydng/            # DNG (RAW)
│   ├── tinygif/            # GIF (plus standalone wasm/ and fuzz/)
│   ├── tinymedia-hevc/     # Core native HEVC (H.265) encoder
│   ├── tinyhevc/           # Video HEVC facade over tinymedia-hevc
│   ├── tinyheic/           # Still HEIC facade over tinymedia-hevc
│   ├── tinyaudio/          # Native FLAC + ALAC optimizer
│   ├── tinyjbig2/          # ITU-T T.88 lossless JBIG2 encoder + decoder
│   ├── tinybrotli/         # Brotli stream recompression
│   ├── tinybzip2/          # Bzip2 stream recompression
│   ├── tinyzstd/           # Zstd frame recompression
│   ├── tinylzma/           # LZMA / XZ / 7z recompression
│   ├── tinyimg-entropy/    # Shared image entropy coding primitives
│   └── tinyimg/            # Image-only facade crate
├── bindings/               # Cross-language bindings
│   ├── ffi/                # C-ABI shared/static library (`tinyto-ffi` + `include/tinyto.h`)
│   ├── wasm/               # Modular browser / WASI WebAssembly SDK (`tinyto-wasm`)
│   ├── python/             # Zero-dependency Python `ctypes` wrapper over `libtinyto_ffi`
│   └── go/                 # Go `cgo` wrapper over `libtinyto_ffi`
├── docs/                   # Latest engine architecture notes & benchmark reports
│   ├── benchmarks/         # Verified HEVC speed ladder, Metal GPU, VideoToolbox, and multi-format reports
│   └── engines/            # Pure-Rust engine architecture docs (HEVC, audio, images, archives)
└── scripts/                # License audit and maintenance scripts
```

## Engine Crates

| Category | Crates | Highlights |
|---|---|---|
| Images | `tinypng`, `tinyjpeg`, `tinywebp`, `tinyavif`, `tinyjxl`, `tinytiff`, `tinybmp`, `tinydng`, `tinyimg-entropy`, `tinyimg` | Pure Rust (optional aarch64 NEON), zero external C/C++ codec dependencies |
| Animation | `tinygif` | Lossless and perceptual GIF optimization, LZW distance search, disposal optimization |
| Video & HEIC | `tinymedia-hevc`, `tinyhevc`, `tinyheic` | Native HEVC (H.265) encoder with closed-loop SSIMULACRA2 rate control, WPP, 1-10 speed ladder, optional macOS Metal GPU SSIMULACRA2 |
| Audio | `tinyaudio` | Zero-dependency native FLAC frame encoder/decoder and ALAC packet optimizer |
| Document | `tinyjbig2` | Zero-dependency ITU-T T.88 lossless JBIG2 encoder and independent decoder |
| Archives & Entropy | `tinybrotli`, `tinybzip2`, `tinyzstd`, `tinylzma` | Pure-Rust (`#![forbid(unsafe_code)]`) lossless stream and archive recompression |
| Unified SDK & Bindings | `tinyto`, `tinyto-ffi`, `tinyto-wasm` | Feature-gated Rust SDK, C FFI (`cdylib`/`staticlib`), and WebAssembly bindings |

## Quick Start

Import the unified `tinyto` SDK with only the formats you need, or depend on any format crate directly:

```toml
[dependencies]
tinyto = { git = "https://github.com/Go7hic/tinyto-engine", default-features = false, features = ["png", "webp", "zstd"] }
```

Or pick a single codec crate directly:

```toml
[dependencies]
tinypng = { git = "https://github.com/Go7hic/tinyto-engine" }
```

## Build & Test

Always prefer `--release` for codec tests so SSIMULACRA2 and HEVC tests complete quickly:

```bash
cargo test --release --workspace
cargo test --release -p tinyto --all-features
python3 scripts/check-licenses.py
```

## Licensing

- **Open Source**: GNU Affero General Public License v3.0 only (`AGPL-3.0-only`). See [LICENSE](./LICENSE).
- **Commercial License**: Available for proprietary applications, closed-source SDKs, and commercial cloud/SaaS deployments without AGPL obligations. See [LICENSE-DUAL.md](./LICENSE-DUAL.md).
- **Third-Party Dependency Guarantee**: Every third-party production dependency is audited under permissive licenses (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `Zlib`, `0BSD`, `Unlicense`, `MPL-2.0`) with zero third-party GPL/LGPL/AGPL dependencies.
- **Contributions & Security**: See [CONTRIBUTING.md](./CONTRIBUTING.md), [CLA.md](./CLA.md), and [SECURITY.md](./SECURITY.md).
