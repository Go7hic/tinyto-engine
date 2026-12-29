# tinyto-engine Benchmarks

Benchmark reports for the pure-Rust codecs in `tinyto-engine` (tested on Apple M1 Pro, macOS, Rust 1.97.1).

Reports are split into two categories:
1. **Fair Pure-Codec Benchmarks** — apples-to-apples comparisons against mainstream C/C++/hardware reference encoders (`libx265`, `hevc_videotoolbox`, `cwebp`, `cjxl`, `Apple ImageIO`, `brotli`, `zstd`, `bzip2`, `xz`) on unseen public hold-out corpora using equal-quality **PCHIP BD-Rate** and reproducible scripts ([scripts/bench_fair.py](../../scripts/bench_fair.py)).
2. **Internal Regression & Feature Studies** — engineering progression logs on internal corpora (including the 3-clip camera regression set and Tinyto product-level before/after comparisons).

## 1. Fair Pure-Codec Benchmarks (Recommended)

| Report | Scope & Reference Encoders | Key Findings |
|---|---|---|
| [HEVC Hold-Out BD-Rate](./hevc-holdout-bdrate/README.md) | `tinymedia-hevc` Speed 3/6/9 vs `libx265` (`fast`/`medium`) & `hevc_videotoolbox` on 3 unseen public 720p clips (identical Y4M input, zero `swscale` asserted, 72 encodes) | Peak RSS **126–130 MiB** (**2.3x lower** than `x265`'s `276–298 MiB`); Speed 3 **-0.55%** mean BD-Rate vs VT (`-46.5%` on `big_buck_bunny`); vs `x265 medium`: `+38.9%` (S3) / `+49.7%` (S6) BD-Rate (VMAF); single-pass Y4M wall: VT `0.56 s`, `x265` `0.85 s`, `tinymedia` S9 `1.09 s` / S6 `1.56 s` |
| [Kodak Image Suite](./images-kodak/README.md) | `tinywebp`, `tinyjxl`, `tinyheic`, `tinypng` vs `cwebp`, `cjxl v0.12.0`, `Apple ImageIO` on 6 lossless + 4 lossy RD Kodak PNGs | Lossless WebP beats `cwebp -z 6` (`-0.71%`, `1.26x` faster) and is `+0.60%` vs `cwebp -z 9` at **35x speed**; Lossless JXL is `+4.98%` vs `cjxl -e 7` at **4.7x speed**; Lossy BD-Rate: `tinywebp` vs `cwebp` `-7.88%` PSNR / `+10.48%` SSIM, `tinyheic` vs ImageIO `+8.61%` PSNR / `+4.21%` SSIM |
| [Lossless Streams](./lossless-streams/README.md) | `tinybrotli`, `tinyzstd`, `tinybzip2`, `tinylzma` vs official `brotli`, `zstd`, `bzip2`, `xz` (both default & max levels, 3-trial median, independent decoder SHA-256 verified) | `tinybzip2` **beats `bzip2 -9`** (`-0.11%`, `1.19x` faster); `tinyzstd` cuts `zstd -3` by `-11.47%` (`5.3x` faster than `zstd -19`, `+9.19%` vs `-19`); `tinybrotli` cuts `brotli -q 6` by `-3.40%` (`9.7x` faster than `-q 11`, `+13.09%` vs `-q 11`) |

## 2. Internal Regression & Feature Studies

| Report | Scope | Caveats / Context |
|---|---|---|
| [HEVC 1-10 Speed Ladder](./hevc-speed-ladder/README.md) | `tinymedia-hevc` Speed 5/6/7/9/10 calibration on the 3-clip internal camera set (`forest`, `kitchen`, `street`, 805 frames) | Tuned regression set (not hold-out); native timings use pre-decoded Y4M while VT reference is end-to-end multi-pass CLI |
| [HEVC Metal GPU Hybrid](./hevc-metal-gpu/README.md) | Apple Silicon Metal GPU SSIMULACRA2 + ME microbenchmarks & end-to-end study | 6-scale SSIMULACRA2 `4.0x–6.2x` faster on Metal GPU (`0.002–0.010` delta), RSS `-13.5%` to `-19.7%`; synchronous `R495_METAL=full` increases wall time (`178.6 s` vs `138.7 s`) and remains opt-in |
| [HEVC Internal Camera Progression](./hevc-vs-videotoolbox/README.md) | 3 internal camera clips (805 frames, 2026-12-25) | Internal progression log (`7.383 MB`, 4-round median wall `86.64 s` / fastest `64.66 s` under load `16.5–815.3`); superseded as external codec comparison by [HEVC Hold-Out BD-Rate](./hevc-holdout-bdrate/README.md) |
| [Product Legacy Migration Overview](./multi-format-overview.md) | 289 combinations comparing Tinyto's native Rust switch vs its pre-switch OSS/system baseline | Product migration report, not a pure-codec BD-Rate comparison (lossy rows compare quality gates, archive legacy baseline was mostly passthrough, and unchanged-engine rows are explicitly marked) |
