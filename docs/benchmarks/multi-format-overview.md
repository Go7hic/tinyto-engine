# Multi-Format Native Engine Benchmark Overview

Summary of 289 comparable combinations (286 cross-format cases + 3 real HEVC camera clips) comparing `tinyto-engine`'s native Rust codecs against the previous open-source + system-codec baseline on Apple M1 Pro (macOS, Rust 1.97.1).

## Full Cross-Format Summary

| Category | Group | Valid / Total | Legacy Baseline (B) | Native Rust (B) | Size Delta | Legacy Wall (s) | Native Wall (s) | Wall Delta | Quality / Verification |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Real Video | forest 1280x720 (193f) | 1/1 | 1,064,435 | 958,479 | -9.95% | 6.960 | 15.520 | +122.99% | VMAF 92.38 -> 91.59, video -10.55%, bit-exact PCM |
| Real Video | kitchen 720x1280 (362f) | 1/1 | 2,781,730 | 2,614,141 | -6.02% | 16.640 | 16.730 | +0.54% | VMAF 94.96 -> 95.21, video -5.98%, bit-exact PCM |
| Real Video | street 1920x1080 (250f) | 1/1 | 4,054,626 | 3,810,857 | -6.01% | 9.890 | 32.410 | +227.70% | VMAF 94.15 -> 94.09, video -6.02%, HEVC Level 4.1 |
| **Real Video Subtotal** | **3 real clips (Balanced)** | **3/3** | **7,900,791** | **7,383,477** | **-6.55%** | **33.49** | **64.66** | **+93.07%** | **Weighted VMAF 94.093 -> 93.994, peak RSS 378.5 MiB** |
| Images & Animation | PNG Smart (keep format) | 12/12 | 342,537 | 294,567 | -14.00% | 7.587 | 5.457 | -28.07% | S2 84.81 -> 82.95 |
| Images & Animation | AVIF preferred | 12/12 | 102,136 | 78,191 | -23.44% | 7.872 | 11.280 | +43.29% | S2 81.03 -> 76.52 |
| Images & Animation | JPEG XL | 12/12 | 74,676 | 74,676 | 0.00% | 4.662 | 4.955 | +6.28% | S2 83.80 -> 83.80 |
| Images & Animation | HEIC Smart | 12/12 | 508,375 | 461,092 | -9.30% | 4.414 | 4.682 | +6.08% | S2 91.27 -> 77.47 |
| Images & Animation | Still WebP Archive | 3/12 | 9,102 | 8,984 | -1.30% | 4.958 | 0.788 | -84.11% | Exact RGBA (native passed 12/12 vs legacy 3/12) |
| Images & Animation | Still WebP Smart | 12/12 | 131,650 | 131,650 | 0.00% | 18.320 | 17.684 | -3.47% | S2 75.86 -> 75.86 |
| Images & Animation | APNG Archive | 7/7 | 218,719 | 213,663 | -2.31% | 1.916 | 2.353 | +22.85% | Exact frames & timing |
| Images & Animation | Animated WebP Archive | 12/12 | 519,158 | 405,102 | -21.97% | 0.607 | 1.203 | +98.18% | Exact frames & timing |
| Images & Animation | GIF Smart | 5/6 | 128,455 | 128,455 | 0.00% | 2.638 | 2.445 | -7.32% | Exact geometry, loop, timing |
| Images & Animation | GIF Archive | 1/6 | 482 | 482 | 0.00% | 0.055 | 0.079 | +42.33% | Exact frames (native passed 6/6 vs legacy 1/6) |
| **Images Subtotal** | **10 groups** | **88** | **2,035,290** | **1,796,862** | **-11.71%** | **53.03** | **50.93** | **-3.97%** | Full lossless gate pass rate |
| Clips & Audio | MP4 Smart short | 3/3 | 97,845 | 81,845 | -16.35% | 12.827 | 12.518 | -2.41% | VMAF 81.33 -> 78.29 |
| Clips & Audio | MP4 Archive | 3/3 | 289,322 | 288,886 | -0.15% | 0.101 | 0.148 | +46.17% | Exact packets & timestamps |
| Clips & Audio | FLAC Archive | 10/10 | 8,410,782 | 8,410,782 | 0.00% | 0.871 | 0.468 | -46.27% | Exact PCM & seek |
| Clips & Audio | WAV -> FLAC | 12/12 | 8,989,398 | 8,989,398 | 0.00% | 0.363 | 0.382 | +5.41% | Exact PCM & seek |
| **Clips & Audio Subtotal** | **4 groups** | **28** | **17,787,347** | **17,770,911** | **-0.09%** | **14.16** | **13.52** | **-4.56%** | 22/22 audio bit-exact |
| Documents | PDF Smart & Archive | 12/12 | 7,214,902 | 7,214,833 | -0.001% | 4.395 | 3.606 | -17.95% | Exact boxes & text |
| Documents | Office Smart & Archive | 8/8 | 2,191,135 | 2,190,358 | -0.035% | 3.324 | 2.621 | -21.15% | Exact paths & XML roots |
| Archives | ZIP Smart | 17/17 | 9,016,628 | 9,006,422 | -0.11% | 4.299 | 5.771 | +34.23% | Exact unpack |
| Archives | ZIP Archive | 17/17 | 9,005,689 | 9,000,192 | -0.06% | 30.306 | 8.804 | -70.95% | Exact unpack |
| Archives | Brotli Smart | 18/18 | 7,044,438 | 6,076,519 | -13.74% | 0.442 | 2.335 | +428.57% | Exact decode |
| Archives | Brotli Archive | 18/18 | 7,044,438 | 6,031,705 | -14.38% | 0.489 | 3.133 | +541.00% | Exact decode |
| Archives | Gzip Smart | 16/16 | 14,154,034 | 13,177,784 | -6.90% | 0.615 | 3.364 | +446.64% | Exact decode |
| Archives | Zstd Smart | 18/18 | 12,613,717 | 11,264,344 | -10.70% | 0.588 | 3.014 | +412.80% | Exact decode |
| Archives | Bzip2 Smart | 12/12 | 6,203,824 | 6,018,212 | -2.99% | 0.431 | 0.837 | +94.08% | Exact decode |
| Archives | XZ Smart | 10/10 | 2,045,724 | 2,045,724 | 0.00% | 0.257 | 0.286 | +11.01% | Exact decode |
| Archives | 7z Smart | 10/10 | 4,287,233 | 3,968,108 | -7.44% | 0.282 | 0.384 | +36.26% | Exact entries |
| Archives | TAR Archive | 14/14 | 37,140,992 | 37,060,608 | -0.22% | 0.479 | 1.025 | +114.09% | Exact entries |
| **Archives Subtotal** | **10 groups** | **150** | **108,556,717** | **103,649,618** | **-4.52%** | **38.19** | **28.95** | **-24.18%** | 150/150 verified, -4.91 MB |
| **Grand Total** | **286 cross-format + 3 real HEVC** | **289** | **145,686,182** | **140,006,059** | **-3.90%** | **146.59** | **164.28** | **+12.07%** | **-5.68 MB total** |

See [HEVC 1-10 Speed Ladder](./hevc-speed-ladder/README.md) for the subsequent speed calibration adding Speed 6 (`8.045 MB`, `-26%` CPU instructions), Speed 7 (`36.99 s` wall), and Speed 9 (`24.27 s`, faster than VideoToolbox).
