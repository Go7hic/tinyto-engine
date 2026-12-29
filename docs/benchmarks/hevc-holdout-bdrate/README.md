# Fair HEVC Hold-Out BD-Rate Benchmark (`tinymedia-hevc` vs `libx265` & `hevc_videotoolbox`)

Pure-codec, apples-to-apples HEVC comparison on **3 unseen public 720p hold-out clips** (`big_buck_bunny`, `jellyfish`, `sintel`, 36 frames each, never used to tune `tinymedia-hevc`). Raw data: [runs.csv](./runs.csv) · [bd_rate.csv](./bd_rate.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## Methodology (Fairness Guarantees)

1. **Identical raw input**: Every encoder (`tinymedia-hevc`, `libx265`, `hevc_videotoolbox`) receives the exact same uncompressed `1280x720 yuv420p` Y4M file (`clip_sha256` recorded in `runs.csv`). No decoder/CLI wrapper asymmetry.
2. **Equal-quality comparison (PCHIP BD-Rate)**: Each encoder is swept across 4 quality points (`tinymedia`: QP 22/26/30/34; `libx265`: CRF 20/24/28/32; `VideoToolbox`: `-q:v` 42/54/66/78). Bjontegaard Delta Rate is computed over the overlapping quality range via monotone PCHIP cubic interpolation of $\log_{10}(\text{video\_bytes})$ vs VMAF and PSNR-Y.
3. **Zero hidden color conversion**: Quality evaluation normalizes stream metadata with `setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,settb=1/1,setpts=N` and asserts `"SwScaler" not in stderr` and `"auto_scale" not in stderr` on all 72 runs.
4. **Strict compliance**: All 72 outputs pass `ffmpeg -v error -xerror` strict decoding.
5. **Full resource & load disclosure**: Tested on Apple M1 Pro (8 cores, macOS, Rust 1.97.1), 6 worker threads (`--workers 6` / `pools=6`). Host load was elevated during this run (`load_before` 64–199, recorded per row in `runs.csv`), so **bitstream bytes, VMAF, PSNR-Y, BD-Rate, CPU seconds, and Peak RSS** are the primary load-independent metrics; wall times are reported verbatim without cherry-picking.

## 1. Aggregate BD-Rate, Speed, and Memory (3 Hold-Out Clips, 12 Encodes / Encoder)

Negative BD-Rate means fewer video-stream bits at equal quality.

| Encoder | Mean BD-Rate vs `x265 medium` (VMAF) | Mean BD-Rate vs `x265 fast` (VMAF) | Mean BD-Rate vs `VideoToolbox` (VMAF) | Avg Wall / clip | Avg CPU / clip | Median Peak RSS | Max Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tinymedia-hevc` Speed 3 (`high`)** | +38.87% | +36.77% | **-0.55%** | 2.50 s | 7.79 s | **130.0 MiB** | 137.7 MiB |
| **`tinymedia-hevc` Speed 6 (`balanced`, default)** | +49.73% | +47.52% | +7.64% | 1.56 s | 4.75 s | **128.4 MiB** | 138.5 MiB |
| **`tinymedia-hevc` Speed 9 (`fast`)** | +74.10% | +71.51% | +24.62% | 1.09 s | 3.00 s | **126.0 MiB** | 137.0 MiB |
| `libx265 medium` (C++/ASM, GPL) | 0.00% (ref) | -0.30% | -30.15% | 0.85 s | 2.86 s | 298.2 MiB | 301.2 MiB |
| `libx265 fast` (C++/ASM, GPL) | +0.72% | 0.00% (ref) | -28.65% | 0.86 s | 2.90 s | 276.1 MiB | 280.1 MiB |
| `hevc_videotoolbox` (Apple HW) | +55.62% | +57.99% | 0.00% (ref) | 0.56 s | 0.11 s | 84.8 MiB | 93.7 MiB |

## 2. Per-Clip BD-Rate Breakdown (VMAF / PSNR-Y)

| Clip | Genre | `tinymedia S3` vs `VT` | `tinymedia S6` vs `VT` | `tinymedia S3` vs `x265 med` | `tinymedia S6` vs `x265 med` | `VT` vs `x265 med` |
|---|---|---:|---:|---:|---:|---:|
| `big_buck_bunny` | 3D animation, foliage, fur | **-46.51%** / -46.30% | **-43.78%** / -43.42% | +20.51% / +29.06% | +27.50% / +36.34% | +123.16% / +134.88% |
| `jellyfish` | Underwater dark bokeh, fine filaments | +22.33% / +27.26% | +33.66% / +40.00% | +39.08% / +57.24% | +52.19% / +72.86% | +14.57% / +24.48% |
| `sintel` | Cinematic film, dark motion | +22.52% / +44.05% | +33.05% / +56.15% | +57.02% / +74.25% | +69.52% / +89.00% | +29.13% / +23.87% |

## Key Takeaways

- **Strengths**:
  - **Memory efficiency**: `tinymedia-hevc` uses **2.2x–2.3x less peak RAM** than `libx265` (`126–130 MiB` vs `276–298 MiB`) across all speed tiers.
  - **Animation / CGI vs Apple hardware**: On `big_buck_bunny`, `tinymedia-hevc` beats `hevc_videotoolbox` by **-43.8% to -46.5% BD-Rate** at equal VMAF, and reaches `-0.55%` overall mean BD-Rate vs `VideoToolbox` at Speed 3.
  - **Pure Rust, zero third-party GPL**: Zero C/C++ codec dependencies, deterministic output, and 72/72 strict `ffmpeg -v error -xerror` compliance.
- **Honest gaps to optimize next**:
  - **Compression efficiency vs `libx265`**: On unseen hold-out content, `tinymedia-hevc` Speed 6 currently uses **+49.7% more video bits** than `libx265 medium` at equal VMAF (and Speed 3 uses `+38.9%`), especially on dark/cinematic scenes (`sintel` `+57%`–`+70%`) where `x265`'s AQ/cutree/SAO/RDO depth pulls ahead.
  - **Single-pass speed vs hardware & `x265`**: On identical Y4M inputs (single pass), `hevc_videotoolbox` hardware is ~2.0x–4.5x faster in wall time than `tinymedia-hevc`, and `tinymedia` Speed 9 matches `x265 fast/medium` CPU time (`3.00 s` vs `2.86–2.90 s`) while Speed 6 uses `1.66x` the CPU of `x265 medium`.

## Reproduce

```bash
cargo build --release -p tinymedia-hevc --bin tinymedia-native
python3 scripts/bench_fair.py hevc --video-dir /path/to/mp4_or_y4m --frames 36
```
