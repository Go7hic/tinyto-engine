# Product Migration Overview (Tinyto Native Switch vs Pre-Switch Legacy Baseline)

Historical product-level comparison of 289 paired combinations (286 cross-format cases from 2026-12-22 + 3 internal camera clips from 2026-12-25) comparing Tinyto's native Rust default path against its pre-switch legacy baseline (`baseline-oss-2026-12`) on Apple M1 Pro (macOS, Rust 1.97.1).

> **Important Methodology Caveats (Why This Is a Product Migration Log, Not a Pure-Codec Benchmark)**:
> 1. **Lossy rows compare quality gates, not equal-quality BD-Rate**: `PNG Smart` (`S2 84.81 → 82.95`), `AVIF preferred` (`S2 81.03 → 76.52`, also changed PNG/AVIF format mix), `HEIC Smart` (`S2 91.27 → 77.47`; removing one outlier `text-dark.heic` leaves the other 11 images `+1.44%` larger), and `MP4 Smart short` (`VMAF 81.33 → 78.29`) all traded lower quality scores for smaller bytes. For equal-quality **PCHIP BD-Rate** against official encoders, see [Kodak Image Suite](./images-kodak/README.md) and [HEVC Hold-Out BD-Rate](./hevc-holdout-bdrate/README.md).
> 2. **Archive legacy baseline was mostly passthrough (no-op)**: In the pre-switch product baseline, standalone `Brotli`, `Gzip`, and `Zstd` returned original files unchanged (122/150 archive cases unchanged). Those rows show the effect of *adding* recompression, not beating official C encoders. For fair direct comparisons against `brotli -q 6/-q 11`, `zstd -3/-19`, `bzip2 -6/-9`, and `xz -6/-9`, see [Lossless Streams](./lossless-streams/README.md).
> 3. **Unchanged-engine rows (`0.00%`)**: `JPEG XL` (bundled `cjxl` on both sides, not `tinyjxl`), `Still WebP Smart` (`libwebp` on both sides), `GIF Smart` (`tinygif` on both sides), and `FLAC/WAV` (`tinyaudio` on both sides) ran identical engines in both builds.
> 4. **Asymmetric Real Video timing & superseded default**: Real Video's `64.66 s` is fastest-of-4 Y4M-input timing (4-round median `86.64 s`) on the classic Speed 5 preset, whereas the legacy `33.49 s` is end-to-end `compression-cli` timing; the default HEVC speed has since moved to Speed 6 (`8.045 MB` on these 3 clips). They are kept separate from pure-codec totals below.

## Cross-Format Product Migration Table

| Category | Group | Valid / Total | Engine Change? | Legacy Baseline (B) | Native Rust (B) | Size Delta | Legacy Wall (s) | Native Wall (s) | Quality / Verification |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Images & Animation | PNG Smart (keep format) | 12/12 | `libimagequant` -> `tinypng` | 342,537 | 294,567 | -14.00% | 7.587 | 5.457 | S2 84.81 -> 82.95 *(lower S2)* |
| Images & Animation | AVIF preferred | 12/12 | 4->8 AVIF (`tinyavif` + `ravif`) | 102,136 | 78,191 | -23.44% | 7.872 | 11.280 | S2 81.03 -> 76.52 *(format mix + lower S2)* |
| Images & Animation | JPEG XL | 12/12 | Same (`cjxl` on both) | 74,676 | 74,676 | 0.00% | 4.662 | 4.955 | S2 83.80 -> 83.80 *(unchanged engine)* |
| Images & Animation | HEIC Smart | 12/12 | `ImageIO` -> `tinyheic` | 508,375 | 461,092 | -9.30% | 4.414 | 4.682 | S2 91.27 -> 77.47 *(see Kodak BD-Rate)* |
| Images & Animation | Still WebP Archive | 3/12 | Strict lossless fix | 9,102 | 8,984 | -1.30% | 4.958 | 0.788 | Exact RGBA (native 12/12 vs legacy 3/12; all-12 bytes 239 KB lossy -> 880 KB lossless) |
| Images & Animation | Still WebP Smart | 12/12 | Same (`libwebp` on both) | 131,650 | 131,650 | 0.00% | 18.320 | 17.684 | S2 75.86 -> 75.86 *(unchanged engine)* |
| Images & Animation | APNG Archive | 7/7 | `oxipng` -> `tinypng` | 218,719 | 213,663 | -2.31% | 1.916 | 2.353 | Exact frames & timing (7/7 smaller) |
| Images & Animation | Animated WebP Archive | 12/12 | Passthrough -> `tinywebp` | 519,158 | 405,102 | -21.97% | 0.607 | 1.203 | Exact frames & timing (11/12 smaller) |
| Images & Animation | GIF Smart | 5/6 | Same (`tinygif` on both) | 128,455 | 128,455 | 0.00% | 2.638 | 2.445 | Exact geometry, loop, timing |
| Images & Animation | GIF Archive | 1/6 | Strict lossless fix | 482 | 482 | 0.00% | 0.055 | 0.079 | Exact frames (native 6/6 vs legacy 1/6; all-6 bytes 162 KB lossy -> 250 KB lossless) |
| Clips & Audio | MP4 Smart short | 3/3 | `VT` -> `tinyhevc` | 97,845 | 81,845 | -16.35% | 12.827 | 12.518 | VMAF 81.33 -> 78.29 *(lower VMAF)* |
| Clips & Audio | MP4 Archive | 3/3 | Native ISOBMFF | 289,322 | 288,886 | -0.15% | 0.101 | 0.148 | Exact packets & timestamps |
| Clips & Audio | FLAC Archive | 10/10 | Same (`tinyaudio` on both) | 8,410,782 | 8,410,782 | 0.00% | 0.871 | 0.468 | Exact PCM & seek |
| Clips & Audio | WAV -> FLAC | 12/12 | Same (`tinyaudio` on both) | 8,989,398 | 8,989,398 | 0.00% | 0.363 | 0.382 | Exact PCM & seek |
| Documents | PDF Smart & Archive | 12/12 | Native PDF | 7,214,902 | 7,214,833 | -0.001% | 4.395 | 3.606 | Exact boxes & text |
| Documents | Office Smart & Archive | 8/8 | Native ZIP/media | 2,191,135 | 2,190,358 | -0.035% | 3.324 | 2.621 | Exact paths & XML roots |
| Archives | ZIP Smart | 17/17 | Native ZIP | 9,016,628 | 9,006,422 | -0.11% | 4.299 | 5.771 | Exact unpack |
| Archives | ZIP Archive | 17/17 | Native ZIP | 9,005,689 | 9,000,192 | -0.06% | 30.306 | 8.804 | Exact unpack |
| Archives | Brotli Smart | 18/18 | Passthrough -> `tinybrotli` | 7,044,438 | 6,076,519 | -13.74% | 0.442 | 2.335 | Exact decode *(legacy was no-op)* |
| Archives | Brotli Archive | 18/18 | Passthrough -> `tinybrotli` | 7,044,438 | 6,031,705 | -14.38% | 0.489 | 3.133 | Exact decode *(legacy was no-op)* |
| Archives | Gzip Smart | 16/16 | Passthrough -> native gzip | 14,154,034 | 13,177,784 | -6.90% | 0.615 | 3.364 | Exact decode *(legacy was no-op)* |
| Archives | Zstd Smart | 18/18 | Passthrough -> `tinyzstd` | 12,613,717 | 11,264,344 | -10.70% | 0.588 | 3.014 | Exact decode *(legacy was no-op)* |
| Archives | Bzip2 Smart | 12/12 | Passthrough -> `tinybzip2` | 6,203,824 | 6,018,212 | -2.99% | 0.431 | 0.837 | Exact decode *(see Lossless Streams)* |
| Archives | XZ Smart | 10/10 | Passthrough -> `tinylzma` | 2,045,724 | 2,045,724 | 0.00% | 0.257 | 0.286 | Exact decode |
| Archives | 7z Smart | 10/10 | Passthrough -> `tinylzma` | 4,287,233 | 3,968,108 | -7.44% | 0.282 | 0.384 | Exact entries |
| Archives | TAR Archive | 14/14 | Native TAR | 37,140,992 | 37,060,608 | -0.22% | 0.479 | 1.025 | Exact entries |

For fair codec-vs-codec benchmarks without migration artifacts, see:
- [HEVC Hold-Out BD-Rate](./hevc-holdout-bdrate/README.md) (`tinymedia-hevc` vs `libx265` & `hevc_videotoolbox`)
- [Kodak Image Suite](./images-kodak/README.md) (`tinywebp`, `tinyjxl`, `tinyheic`, `tinypng` vs `cwebp`, `cjxl`, `Apple ImageIO`)
- [Lossless Streams](./lossless-streams/README.md) (`tinybrotli`, `tinyzstd`, `tinybzip2`, `tinylzma` vs official C encoders)
