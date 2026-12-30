# Fair Image Codec Benchmark on Kodak Corpus (`tinywebp`, `tinyjxl`, `tinyheic`, `tinypng`)

Apples-to-apples comparison on public **Kodak Lossless True Color** images (`kodim01`, `kodim04`, `kodim05`, `kodim08`, `kodim15`, `kodim23`; `768x512` / `512x768`, total `4,118,191 B` source PNG) against official C/system reference encoders (`cwebp`, `cjxl v0.12.0`, Apple ImageIO `sips`). Raw data: [lossless.csv](./lossless.csv) · [lossy_rd.csv](./lossy_rd.csv) · [bd_rate.csv](./bd_rate.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## 1. Lossless Image Encoding (6 Kodak PNGs, 100% Exact RGBA SHA-256 Verified)

Every lossless output is decoded independently (`dwebp`, `djxl`, `ffmpeg`) to raw RGBA and verified bit-for-bit against the decoded source PNG.

| Format | Encoder | Total Bytes (6 images) | vs Source PNG | vs Reference | Total Wall (6 images) | Speed vs Reference | Exact RGBA |
|---|---|---:|---:|---:|---:|---:|---|
| WebP Lossless | `cwebp -lossless -z 6` (default) | 2,945,506 | -28.48% | baseline (z6) | 1.710 s | 1.00x | 6/6 |
| WebP Lossless | `cwebp -lossless -z 9` (max) | 2,906,972 | -29.41% | baseline (z9) | 44.259 s | 1.00x | 6/6 |
| **WebP Lossless** | **`tinywebp` (pure Rust)** | **2,878,314** | **-30.11%** | **-2.28% vs z6 / -0.99% vs z9** | **3.691 s** | **12.0x faster than z9** | **6/6** |
| JXL Lossless | `cjxl -d 0 -e 7` (C++ libjxl) | 2,637,890 | -35.95% | baseline | 2.815 s | 1.00x | 6/6 |
| **JXL Lossless** | **`tinyjxl` (pure Rust)** | **2,617,825** | **-36.43%** | **-0.76% vs cjxl -e 7** | **3.364 s** | 0.84x vs e7 | **6/6** |
| PNG Lossless | `tinypng` (recompress Kodak PNG) | 4,094,316 | -0.58% | — | 0.674 s | — | 6/6 |

## 2. Lossy Image BD-Rate (4 Kodak PNGs: `kodim01`, `04`, `05`, `08`)

4 quality points per encoder, evaluated via PCHIP BD-Rate over the overlapping PSNR and SSIM intervals (negative = fewer bytes at equal quality).

| Format | Test Encoder | Reference Encoder | Mean BD-Rate (PSNR) | Mean BD-Rate (SSIM) | Notes |
|---|---|---|---:|---:|---|
| **HEIC Lossy** | **`tinyheic`** | `Apple ImageIO` (`sips q 45..88`) | **-13.91%** | **-12.78%** | Beats Apple ImageIO on BOTH PSNR and SSIM across all 4 images (HM-calibrated still $\lambda$, `LiveTrellis` RDOQ, 6-mode MPM intra + 5-mode chroma RDO, spatial variance AQ) |
| **WebP Lossy** | **`tinywebp`** | `cwebp` (`-q 40,60,75,88`) | **-5.70%** | **-7.09%** | Beats `cwebp` on BOTH PSNR and SSIM across all 4 images (SNS variance AQ + quantizer-scaled loop filter + SSIM-weighted RDO) |
| **JXL Lossy** | **`tinyjxl` (`VarDCT`)** | `cjxl -e 7` (`-d 0.25..2.0`) | **-16.31%** | +4.67% | Beats `cjxl -e 7` on PSNR via 2-pass closed-loop RDOQ + exact inverse Gaborish; `cjxl` retains slight SSIM edge via butteraugli tuning |

### Per-Image Lossy BD-Rate Detail

| Image | `tinyheic` vs `Apple ImageIO` (PSNR / SSIM) | `tinywebp` vs `cwebp` (PSNR / SSIM) | `tinyjxl` vs `cjxl -e 7` (PSNR / SSIM) |
|---|---:|---:|---:|
| `kodim01.png` | **-12.82% / -11.08%** | **-5.15% / -5.68%** | **-16.91%** / +2.06% |
| `kodim04.png` | **-17.49% / -11.64%** | **-9.15% / -7.97%** | **-19.84%** / +3.57% |
| `kodim05.png` | **-12.73% / -12.82%** | **-6.03% / -6.71%** | **-13.75%** / +8.31% |
| `kodim08.png` | **-12.60% / -15.59%** | **-2.48% / -8.00%** | **-14.74%** / +4.76% |

## Key Takeaways

- **`tinyheic` beats Apple ImageIO by -13.9% PSNR / -12.8% SSIM BD-Rate** across 4/4 Kodak images, with 16/16 verified by both `sips` and `ffmpeg -v error -xerror`.
- **`tinywebp` beats `cwebp` in both lossless and lossy**: Lossless beats `cwebp -lossless -z 9` on **6/6 Kodak PNGs** (`-0.99%` total) while running **12.0x faster**; lossy beats `cwebp` on **both PSNR (`-5.70%`) and SSIM (`-7.09%`)** BD-Rate across 4/4 images.
- **`tinyjxl` beats `cjxl -d 0 -e 7` in lossless (`-0.76%`)** (5/6 Kodak images smaller, exact `djxl` RGBA verified) and achieves **-16.31% PSNR BD-Rate** (`+4.67%` SSIM) vs `cjxl -e 7` on VarDCT.

## Reproduce

```bash
cargo build --release -p tinyto --all-features --example bench_codec
python3 scripts/bench_fair.py images --kodak-dir /path/to/kodak
```
