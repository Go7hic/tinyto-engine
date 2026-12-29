# Native HEVC (`tinymedia-hevc`) vs Apple VideoToolbox (2026-12-25)

Apple M1 Pro, Balanced 68, 6 workers, 3 real camera clips (805 frames, 28.12 s total). Raw data: [streams.csv](./streams.csv) · [quality.csv](./quality.csv) · [vmaf.csv](./vmaf.csv) · [runs.csv](./runs.csv).

**Summary**: Total 3-clip size reached **7,383,477 B (-6.55% vs Apple VideoToolbox; -6.61% video bitstream only)** at weighted VMAF **93.994**, fastest quiet-host wall time **64.66 s**, and peak RSS **378.5 MiB**.

## 1. Per-Clip Progression vs VideoToolbox

| Version | Clip | Total size (B) | vs VT | Video stream (B) | Audio stream (B) | Mean VMAF | P05 / Min VMAF | SSIMULACRA2 | Y / Cb / Cr PSNR (dB) | Wall (s) | CPU (s) | Peak RSS (MiB) | Level |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---|
| Apple VideoToolbox | forest 720p (193f) | 1,064,435 | baseline | 1,056,502 | 2,172 | 92.380 | - | - | - | 6.96 | - | - | - |
| | kitchen 720x1280 (362f) | 2,781,730 | baseline | 2,769,590 | 3,396 | 94.960 | - | - | - | 16.64 | - | - | - |
| | street 1080p (250f) | 4,054,626 | baseline | 4,050,293 | 0 | 94.150 | - | - | - | 9.89 | - | - | - |
| | **VT Total** | **7,900,791** | **baseline** | **7,876,385** | **5,568** | **94.093** | - | - | - | **33.49** | - | - | - |
| Initial Native HEVC | forest 720p (193f) | 1,304,093 | +22.52% | 1,053,991 | 244,591 | 90.370 | - | - | - | 47.55 | - | - | - |
| | kitchen 720x1280 (362f) | 3,315,841 | +19.20% | 2,925,051 | 382,427 | 95.030 | - | - | - | 77.91 | - | - | - |
| | street 1080p (250f) | 4,358,142 | +7.49% | 4,353,775 | 0 | 94.210 | - | - | - | 145.22 | - | - | - |
| | **Initial Total** | **8,978,076** | **+13.64%** | **8,332,817** | **627,018** | **93.680** | - | - | - | **270.68** | - | - | - |
| Memory & RDOQ Pass (12-22) | forest 720p (193f) | 1,068,628 | +0.39% | - | - | 90.452 | 88.009 / 87.291 | 68.01 | 39.59 / 46.92 / 48.09 | 27.41 | 82.13 | 373.7 | L4.1 |
| | kitchen 720x1280 (362f) | 2,806,754 | +0.90% | - | - | 95.006 | 92.665 / 91.048 | 69.07 | 44.59 / 48.94 / 48.30 | 35.62 | 115.94 | 367.6 | L4.1 |
| | street 1080p (250f) | 4,198,858 | +3.56% | - | - | 94.261 | 91.495 / 90.880 | 69.17 | 38.98 / 47.39 / 47.04 | 61.00 | 200.06 | 670.9 | L4.1 |
| | **12-22 Total / Peak** | **8,074,240** | **+2.20%** | **8,043,491** | - | **93.683** | - | - | - | **124.03** | **398.13** | **688.3** | L4.1 |
| **Final Balanced (12-25)** | forest 720p (193f) | **958,479** | **-9.95%** | **945,050** | 7,963 | 91.593 | 88.943 / 88.221 | 69.17 | 40.06 / 45.48 / 46.72 | 15.52 | 51.78 | 241.6 | L4.1 |
| | kitchen 720x1280 (362f) | **2,614,141** | **-6.02%** | **2,603,947** | 4,528 | **95.211** | 92.832 / 91.368 | 67.36 | 44.64 / 48.15 / 47.47 | 16.73 | 63.51 | 250.1 | L4.1 |
| | street 1080p (250f) | **3,810,857** | **-6.01%** | **3,806,623** | 0 | 94.085 | 91.251 / 90.619 | 66.94 | 38.79 / 46.52 / 46.06 | 32.41 | 116.30 | 378.5 | L4.1 |
| | **12-25 Total / Peak** | **7,383,477** | **-6.55%** | **7,355,620** | **12,491** | **93.994** | - | - | - | **64.66** | **231.59** | **378.5** | L4.1 |

Measurement notes:
- 12-22 and 12-25 native timings feed pre-decoded Y4M into `tinymedia-native` (including closed-loop rate control, SSIMULACRA2 scoring, silent AAC compaction, and MP4 muxing). VideoToolbox and initial native timings are end-to-end including MP4 decode.
- Silent AAC tracks on `forest` and `kitchen` shrank from `627,018 B` to `12,491 B` (`-98.01%`) while remaining sample-for-sample identical to decoded source PCM with zero truncation.

## 2. Decode, Compliance, and Determinism

- Strict decode: all 3 MP4s pass `ffmpeg -v error -xerror` with zero warnings and conform to HEVC Level 4.1 (`level = 123`).
- Determinism: all 4 full rounds (12 encodes) produced bit-identical MP4 SHA-256 digests:
  - `forest`: `bb94fd646c8434dd` (`958,479 B`, `qp=25, c=0, idr=-2`)
  - `kitchen`: `7f65446b780d5052` (`2,614,141 B`, `qp=25, c=0, idr=-3`)
  - `street`: `7afabfe1b58cc10f` (`3,810,857 B`, `qp=26, c=0, idr=-8`)

## 3. Key Optimizations in This Milestone

- **Rate-distortion**: HD temporal motion vector prediction (`R270_TMVP`), 2-band leaf B-frame slice splitting on 720p, silent AAC compaction, single-pass initial QP prediction.
- **Memory & allocations**: Stack-resident `VariantSlot<N>`, thread-local `CoeffBuf<N>` freelist, picture-level generation-stamped caches eliminating ~14.7 KiB of per-PU stack zeroing, multi-scale SSIMULACRA2 plane reuse.
- **NEON & parallelism**: NEON `8x8` coefficient group bitmaps, `16x16`/`32x32` zero-row short-circuiting, early-exit `4x4`/`8x8` interpolation, parallel GOP proxy planning, single-atomic `HotTuning`.
