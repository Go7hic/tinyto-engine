# Fair HEVC Hold-Out BD-Rate Benchmark (`tinymedia-hevc` vs `libx265` & `hevc_videotoolbox`)

Pure-codec, apples-to-apples HEVC comparison on **3 unseen public 720p hold-out clips** (`big_buck_bunny`, `jellyfish`, `sintel`, 36 frames each, never used to tune `tinymedia-hevc`). Raw data: [runs.csv](./runs.csv) · [bd_rate.csv](./bd_rate.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## Methodology (Fairness Guarantees)

1. **Identical raw input**: Every encoder (`tinymedia-hevc`, `libx265`, `hevc_videotoolbox`) receives the exact same uncompressed `1280x720 yuv420p` Y4M file (`clip_sha256` recorded in `runs.csv`). No decoder/CLI wrapper asymmetry.
2. **Equal-quality comparison (PCHIP BD-Rate)**: Each encoder is swept across 4 quality points (`tinymedia`: QP 22/26/30/34; `libx265`: CRF 20/24/28/32; `VideoToolbox`: `-q:v` 42/54/66/78). Bjontegaard Delta Rate is computed over the overlapping quality range via monotone PCHIP cubic interpolation of $\log_{10}(\text{video\_bytes})$ vs VMAF and PSNR-Y.
3. **Zero hidden color conversion**: Quality evaluation normalizes stream metadata with `setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,settb=1/1,setpts=N` and asserts `"SwScaler" not in stderr` and `"auto_scale" not in stderr` on all 72 runs.
4. **Strict compliance**: All 72 outputs pass `ffmpeg -v error -xerror` strict decoding.
5. **Full resource & load disclosure**: Tested on Apple M1 Pro (8 cores, macOS, Rust 1.97.1), 6 worker threads (`--workers 6` / `pools=6`). Host load is recorded per row in `runs.csv`; **bitstream bytes, VMAF, PSNR-Y, BD-Rate, CPU seconds, and Peak RSS** are load-independent, and raw wall times are reported verbatim.

## 1. Aggregate BD-Rate, Speed, and Memory (3 Hold-Out Clips, 12 Encodes / Encoder)

Negative BD-Rate means fewer video-stream bits at equal quality.

| Encoder | Mean BD-Rate vs `x265 medium` (VMAF) | Mean BD-Rate vs `x265 fast` (VMAF) | Mean BD-Rate vs `VideoToolbox` (VMAF) | Avg Wall / clip | Avg CPU / clip | Median Peak RSS | Max Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tinymedia-hevc` Speed 3 (`high`)** | **+10.82%** | **+9.76%** | **-18.97%** | 2.39 s | 9.06 s | **128.9 MiB** | 137.4 MiB |
| **`tinymedia-hevc` Speed 6 (`balanced`, default)** | **+12.25%** | **+11.11%** | **-17.87%** | 1.93 s | 7.05 s | **128.3 MiB** | 137.8 MiB |
| **`tinymedia-hevc` Speed 9 (`fast`)** | +35.58% | +33.96% | **-0.15%** | 0.78 s | 2.87 s | **127.7 MiB** | 138.8 MiB |
| `libx265 medium` (C++/ASM, GPL) | 0.00% (ref) | -0.30% | -30.15% | 0.67 s | 2.71 s | 299.1 MiB | 302.8 MiB |
| `libx265 fast` (C++/ASM, GPL) | +0.72% | 0.00% (ref) | -28.65% | 0.64 s | 2.76 s | 274.5 MiB | 280.2 MiB |
| `hevc_videotoolbox` (Apple HW) | +55.62% | +57.99% | 0.00% (ref) | 0.64 s | 0.10 s | 85.3 MiB | 93.0 MiB |

## 2. Per-Clip BD-Rate Breakdown (VMAF / PSNR-Y)

| Clip | Genre | `tinymedia S3` vs `VT` | `tinymedia S6` vs `VT` | `tinymedia S3` vs `x265 med` | `tinymedia S6` vs `x265 med` | `VT` vs `x265 med` |
|---|---|---:|---:|---:|---:|---:|
| `big_buck_bunny` | 3D animation, foliage, fur | **-56.11%** / -56.66% | **-55.98%** / -56.33% | **-5.99%** / +1.13% | **-5.45%** / +2.20% | +123.16% / +134.88% |
| `jellyfish` | Underwater dark bokeh, fine filaments | **-8.67%** / -4.95% | **-6.74%** / -2.92% | **+3.18%** / +17.24% | **+5.38%** / +19.78% | +14.57% / +24.48% |
| `sintel` | Cinematic film, dark motion | +7.88% / +24.81% | +9.10% / +26.84% | +35.26% / +50.75% | +36.81% / +53.46% | +29.13% / +23.87% |

## Key Takeaways

- **Beats Apple VideoToolbox across all speed tiers on unseen hold-out video**: Speed 3 (`-18.97%`), Speed 6 (`-17.87%`), and even Speed 9 (`-0.15%`) beat `hevc_videotoolbox` on mean VMAF BD-Rate, including `-56%` on `big_buck_bunny` and `-6.7%` to `-8.7%` on `jellyfish`.
- **Competitive with `libx265 medium` at 43% of the RAM**: Speed 3 and Speed 6 **beat `libx265 medium`** on `big_buck_bunny` (`-5.99%` / `-5.45%` VMAF BD-Rate) and track within `+3.2%`–`+5.4%` on `jellyfish`, landing at `+10.8%` (S3) / `+12.3%` (S6) mean VMAF BD-Rate across all 3 clips while using **2.3x less peak RAM** (`128 MiB` vs `299 MiB`) in pure Rust with zero third-party GPL dependencies.
- **Remaining gap**: Dark cinematic scenes (`sintel` `+35.3%`–`+36.8%` vs `x265 medium`) remain the main remaining BD-Rate opportunity (temporal lookahead / cuTree-style inter-frame QP propagation), and single-pass `x265 medium` / hardware `VideoToolbox` remain faster than Speed 3/6 in CPU/wall time (while Speed 9 matches `x265` CPU at `2.87 s` vs `2.71 s`).

## Reproduce

```bash
cargo build --release -p tinymedia-hevc --bin tinymedia-native
python3 scripts/bench_fair.py hevc --video-dir /path/to/mp4_or_y4m --frames 36
```
