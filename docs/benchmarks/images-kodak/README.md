# Fair Image Codec Benchmark on Kodak Corpus (`tinywebp`, `tinyjxl`, `tinyheic`, `tinypng`)

Apples-to-apples comparison on public **Kodak Lossless True Color** images (`kodim01`, `kodim04`, `kodim05`, `kodim08`, `kodim15`, `kodim23`; `768x512` / `512x768`, total `4,118,191 B` source PNG) against official C/system reference encoders (`cwebp`, `cjxl v0.12.0`, Apple ImageIO `sips`). Raw data: [lossless.csv](./lossless.csv) · [lossy_rd.csv](./lossy_rd.csv) · [bd_rate.csv](./bd_rate.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## 1. Lossless Image Encoding (6 Kodak PNGs, 100% Exact RGBA SHA-256 Verified)

Every lossless output is decoded independently (`dwebp`, `djxl`, `ffmpeg`) to raw RGBA and verified bit-for-bit against the decoded source PNG.

| Format | Encoder | Total Bytes (6 images) | vs Source PNG | vs Reference | Total Wall (6 images) | Speed vs Reference | Exact RGBA |
|---|---|---:|---:|---:|---:|---:|---|
| WebP Lossless | `cwebp -lossless -z 6` (default) | 2,945,506 | -28.48% | baseline (z6) | 1.870 s | 1.00x | 6/6 |
| WebP Lossless | `cwebp -lossless -z 9` (max) | 2,906,972 | -29.41% | baseline (z9) | 52.173 s | 1.00x | 6/6 |
| **WebP Lossless** | **`tinywebp` (pure Rust)** | **2,924,538** | **-28.98%** | **-0.71% vs z6 / +0.60% vs z9** | **1.490 s** | **1.26x faster than z6 / 35.0x faster than z9** | **6/6** |
| JXL Lossless | `cjxl -d 0 -e 7` (C++ libjxl) | 2,637,890 | -35.95% | baseline | 3.503 s | 1.00x | 6/6 |
| **JXL Lossless** | **`tinyjxl` (pure Rust)** | **2,769,129** | **-32.76%** | **+4.98% vs cjxl -e 7** | **0.747 s** | **4.69x faster than cjxl -e 7** | **6/6** |
| PNG Lossless | `tinypng` (recompress Kodak PNG) | 4,094,316 | -0.58% | — | 0.778 s | — | 6/6 |

## 2. Lossy Image BD-Rate (4 Kodak PNGs: `kodim01`, `04`, `05`, `08`)

4 quality points per encoder, evaluated via PCHIP BD-Rate over the overlapping PSNR and SSIM intervals (negative = fewer bytes at equal quality).

| Format | Test Encoder | Reference Encoder | Mean BD-Rate (PSNR) | Mean BD-Rate (SSIM) | Notes |
|---|---|---|---:|---:|---|
| WebP Lossy | `tinywebp` | `cwebp` (`-q 40,60,75,88`) | **-7.88%** | +10.48% | `tinywebp` optimizes closer to MSE/PSNR; `cwebp` applies perceptual/SSIM tuning |
| HEIC Lossy | `tinyheic` | `Apple ImageIO` (`sips q 45..88`) | +8.61% | +4.21% | Pure Rust vs Apple hardware/system encoder at matched quality |
| JXL Lossy | `tinyjxl` (`VarDCT`) | `cjxl -e 7` (`-d 1.0..5.0`) | *non-overlapping* | *non-overlapping* | `tinyto::encode_rgba` quality `20..85` mapped to ultra-high `42–48 dB` PSNR vs `cjxl`'s `28–39 dB`; raw curves in [lossy_rd.csv](./lossy_rd.csv) |

### Per-Image Lossy BD-Rate Detail

| Image | `tinywebp` vs `cwebp` (PSNR / SSIM) | `tinyheic` vs `Apple ImageIO` (PSNR / SSIM) |
|---|---:|---:|
| `kodim01.png` | -8.61% / +11.63% | +12.50% / +4.29% |
| `kodim04.png` | -5.85% / +8.86% | +3.72% / +2.85% |
| `kodim05.png` | -9.71% / +10.02% | +9.62% / +5.54% |
| `kodim08.png` | -7.36% / +11.42% | +8.60% / +4.16% |

## Key Takeaways

- **Lossless WebP & JXL are standout pure-Rust results**: `tinywebp` beats `cwebp -lossless -z 6` in both size (`-0.71%`) and speed (`1.26x`) while matching `cwebp -z 9` within `+0.60%` at **35x the speed**; `tinyjxl` lossless lands within `+4.98%` of `cjxl -d 0 -e 7` while running **4.7x faster**.
- **Lossy transparency**: Measuring equal-quality BD-Rate corrects misleading single-point comparisons (for example, `tinyheic` is `+4.2%` SSIM / `+8.6%` PSNR BD-Rate vs Apple ImageIO, rather than smaller at equal quality) and reveals a concrete quality-scale calibration issue in `tinyto`'s `tinyjxl` VarDCT mapping (`quality 20` already targets ~43 dB).

## Reproduce

```bash
cargo build --release -p tinyto --all-features --example bench_codec
python3 scripts/bench_fair.py images --kodak-dir /path/to/kodak
```
