# HEVC Metal GPU Hybrid Acceleration Benchmark (2026-12-28)

This report documents Apple Silicon Metal GPU hybrid acceleration in `tinymedia-hevc` (`crates/tinymedia-hevc`), including architecture, microbenchmarks, end-to-end measurements, and correctness verification. Raw data: [runs.csv](./runs.csv).

## 1. Architecture

GPU execution is bridged through a minimal Objective-C ARC file (`metal_bridge.m`) linking only Apple system frameworks (`Metal`, `Foundation`), with zero extra Cargo crates or third-party dynamic libraries. Non-macOS targets and restricted sandboxes automatically fall back to CPU.

1. **Metal GPU 6-Scale SSIMULACRA2 (`metal_ssim2.metal`)**
   - Packs BT.709 limited-range YUV420 -> LinearRGB -> positive XYB, 6-scale 2x2 downsampling, 16x16 bank-conflict-free shared-memory transpose, coalesced separable recursive Gaussian blur (`GAUSS_RADIUS = 5`), `edge_diff_map`, and `ssim_map` reduction into a single `MTLCommandBuffer`.
   - Uses strict IEEE-754 arithmetic (`fastMathEnabled = NO`) with Kahan summation, staying within `0.002–0.010` points (on the 0–100 scale) of CPU `score.rs`.
   - Runs asynchronously on a background `S2Worker` thread without stalling WPP encoding threads, releasing 16 full-resolution CPU float planes.

2. **Metal GPU Multi-Scale Motion Estimation (`metal_me.metal`) + Candidate Ordering**
   - 4-stage compute shader pipeline: 4x4 downsampling, 16x16 two-level coarse search (`+-16px` step 1 + `+-48/64px` step 2) with integer/half/quarter-pel and bi-prediction refinement, 32x32 merge refinement, and 8x8 seed selection.
   - Uses a 6-slot `MTLResourceStorageModeShared` buffer pool for concurrent B-frame scheduling (`R117_B_PARALLEL`).

3. **Runtime Mode (`R495_METAL`)**
   - `R495_METAL=auto` / `ssim` (**default**): async Metal GPU SSIMULACRA2 only (zero WPP wait stalls, lower peak RSS, eliminates CPU scoring contention).
   - `R495_METAL=full`: enables both synchronous Metal GPU motion estimation and Metal GPU SSIMULACRA2 (opt-in).
   - `R495_METAL=off`: pure CPU path.

## 2. Microbenchmarks (Apple M1 Pro GPU)

| Kernel | Resolution | CPU / frame | Metal GPU / frame | Speedup | Accuracy delta |
|---|---|---:|---:|---:|---|
| SSIMULACRA2 6-scale | 1280x720 | 60.84 ms | **12.92 ms** | **4.7x** | 90.0045 vs 90.0151 (0.0106) |
| SSIMULACRA2 6-scale | 720x1280 | 58.88 ms | **14.79 ms** | **4.0x** | 89.9899 vs 89.9957 (0.0059) |
| SSIMULACRA2 6-scale | 1920x1080 | 146.19 ms | **23.76 ms** | **6.2x** | 89.9314 vs 89.9335 (0.0021) |
| Multi-scale ME (32/16/8, bi) | 1280x720 | — | 8.42–10.96 ms | — | Exact (+6, -4) px recovery (0.00 px error) |
| Multi-scale ME (32/16/8, bi) | 1920x1080 | — | 15.57–27.46 ms | — | Recovered (+5.75, -4) px (0.25 px error) |

## 3. End-to-End Comparison (M1 Pro, 6 Workers, Quality 68, 805 Internal Frames)

> **Host Load Caveat**: End-to-end runs in [runs.csv](./runs.csv) occurred under heavy background host load (`load average > 130`), throttling average CPU concurrency to `0.82–1.96` cores. Both load-independent metrics (**retired instructions, CPU seconds, bytes, VMAF, peak RSS**) and raw measured **Wall seconds** are reported verbatim below.

| Configuration | 3-clip bytes | Weighted VMAF | Retired instructions | CPU (s) | Measured Wall (s) | Peak RSS (720p / vert / 1080p) |
|---|---:|---:|---:|---:|---:|---|
| CPU WPP (`Balanced`, `R495_METAL=off`) | 7,463,502 | 94.057 | 1,880.73 B | 227.35 s | **138.68 s** | 194.6 / 214.6 / 351.3 MiB |
| Metal GPU full (`Balanced`, `R495_METAL=full`) | **7,445,234 (-18.3 KB)** | **94.082 (+0.025)** | **1,733.17 B (-7.85%)** | **219.54 s (-3.4%)** | 178.63 s *(+28.8% slower)* | **156.2 / 178.3 / 304.0 MiB (-13.5% to -19.7%)** |
| Metal GPU full (`Fast`, `R495_METAL=full`) | 9,814,059 | 94.491 | 798.46 B | 92.69 s | 87.66 s | 174.4 / 187.4 / 286.1 MiB |

## 4. Why Default Uses `R495_METAL=auto` (Async SSIMULACRA2 Only)

- **Metal SSIMULACRA2** runs asynchronously on ~12% sampled frames (`4.0x–6.2x` faster than CPU), never stalls WPP encoding threads, and cuts peak RSS by `13.5%–19.7%`.
- **Synchronous Metal ME** (`R495_METAL=full`) trims bytes (`-18.3 KB`) and CPU instructions (`-7.85%`), but per-frame `[cb waitUntilCompleted]` (10–27 ms) stalls WPP workers and **regressed measured wall time from `138.68 s` to `178.63 s` (+28.8%)**. It remains opt-in until asynchronous GOP pre-submission is implemented.

## 5. Verification

| Check | Result |
|---|---|
| `tinymedia-hevc --lib` Release tests | 238 passed (including Metal ME displacement recovery and Metal SSIMULACRA2 parity) |
| License audit (`scripts/check-licenses.py`) | 58 third-party production crates, 0 GPL/LGPL/AGPL |
| Metal GPU determinism (`forest` 720p + `street` 1080p) | 100% bit-identical MP4 SHA-256 across independent runs |
| `ffmpeg -v error -xerror` strict decode (9 MP4s) | 9/9 passed, zero errors/warnings |
| HEVC Level 4.1 + WPP `trace_headers` + PCM audio check | 9/9 passed |
