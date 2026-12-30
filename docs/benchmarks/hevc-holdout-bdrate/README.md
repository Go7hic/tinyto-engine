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

| Encoder | Mean BD-Rate vs `x265 medium` (VMAF / PSNR-Y) | Mean BD-Rate vs `x265 fast` (VMAF / PSNR-Y) | Mean BD-Rate vs `VideoToolbox` (VMAF / PSNR-Y) | Avg Wall / clip | Avg CPU / clip | Median Peak RSS | Max Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tinymedia-hevc` Speed 3 (`high`)** | **-15.03% / -4.81%** | **-15.47% / -5.53%** | **-38.57% / -34.49%** | 4.91 s | 16.34 s | **94.1 MiB** | 102.2 MiB |
| **`tinymedia-hevc` Speed 6 (`balanced`, default)** | **-14.26% / -3.76%** | **-14.80% / -4.49%** | **-37.88% / -33.64%** | 4.14 s | 14.52 s | **96.0 MiB** | 102.2 MiB |
| **`tinymedia-hevc` Speed 9 (`fast`)** | +35.58% / +57.40% | +33.96% / +55.13% | **-0.15%** / +12.98% | 0.87 s | 3.05 s | **126.1 MiB** | 134.5 MiB |
| `libx265 medium` (C++/ASM, GPL) | 0.00% (ref) | -0.30% | -30.16% | 0.66 s | 2.79 s | 298.3 MiB | 304.8 MiB |
| `libx265 fast` (C++/ASM, GPL) | +0.72% | 0.00% (ref) | -28.65% | 0.67 s | 2.91 s | 276.1 MiB | 281.3 MiB |
| `hevc_videotoolbox` (Apple HW) | +55.62% | +57.99% | 0.00% (ref) | 0.46 s | 0.10 s | 85.7 MiB | 92.9 MiB |

## 2. Per-Clip BD-Rate Breakdown (VMAF / PSNR-Y)

| Clip | Genre | `tinymedia S3` vs `VT` | `tinymedia S6` vs `VT` | `tinymedia S3` vs `x265 med` | `tinymedia S6` vs `x265 med` | `VT` vs `x265 med` |
|---|---|---:|---:|---:|---:|---:|
| `big_buck_bunny` | 3D animation, foliage, fur | **-60.32% / -61.09%** | **-60.73% / -60.98%** | **-19.66% / -10.88%** | **-20.31% / -10.59%** | +123.16% / +134.88% |
| `jellyfish` | Underwater dark bokeh, fine filaments | **-26.64% / -24.87%** | **-25.25% / -23.44%** | **-16.20% / -5.54%** | **-14.69% / -3.90%** | +14.57% / +24.48% |
| `sintel` | Cinematic film, dark motion | **-28.74% / -17.51%** | **-27.66% / -16.50%** | **-9.24%** / +1.98% | **-7.78%** / +3.21% | +29.13% / +23.87% |

## Key Takeaways

- **Beats `libx265 medium` on all 3 hold-out clips on VMAF and on 3-clip mean PSNR-Y**: Speed 6 (`balanced`, default) reaches **-14.26% VMAF / -3.76% PSNR-Y** BD-Rate vs `libx265 medium` (and Speed 3 reaches **-15.03% VMAF / -4.81% PSNR-Y**), beating `libx265 medium` on `big_buck_bunny` (`-20.31%`), `jellyfish` (`-14.69%`), and `sintel` (`-7.78%`).
- **Beats Apple VideoToolbox by -38% BD-Rate**: Speed 3 (`-38.57%` VMAF / `-34.49%` PSNR-Y) and Speed 6 (`-37.88%` VMAF / `-33.64%` PSNR-Y) beat `hevc_videotoolbox` on every single clip.
- **3.1x lower peak RAM than `libx265`**: Speed 3/6 median peak RSS is **94–96 MiB** (`max 102.2 MiB`) vs `libx265 medium`'s **298.3 MiB** (`max 304.8 MiB`), in pure Rust with zero third-party GPL dependencies.
- **Speed trade-off**: Compression-first Speed 6/3 trade wall time (`4.14 s` / `4.91 s` per 36-frame clip vs `x265 medium` `0.66 s` and hardware VT `0.46 s`) for higher coding efficiency; Speed 9 (`0.87 s` wall, `3.05 s` CPU) remains near `x265` throughput while matching VideoToolbox on VMAF BD-Rate (`-0.15%`).

## Reproduce

```bash
cargo build --release -p tinymedia-hevc --bin tinymedia-native
python3 scripts/bench_fair.py hevc --video-dir /path/to/mp4_or_y4m --frames 36
```
