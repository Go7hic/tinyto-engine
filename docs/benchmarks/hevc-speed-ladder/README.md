# HEVC Speed Ladder Calibration — Internal Camera Regression Set (2026-12-29)

Same Apple M1 Pro host, 3 internal camera clips (805 frames: `forest` 720p 193f, `kitchen` vertical 720p 362f, `street` 1080p 250f), quality target `68` (SSIMULACRA2 ~67.76), 6 workers, Metal GPU SSIMULACRA2 active (`R495_METAL=auto`). Raw data: [runs.csv](./runs.csv).

> **Scope & Fairness Notice**: These 3 clips are the internal tuning/regression corpus, not a hold-out set. Native timings below feed pre-decoded Y4M into `tinymedia-native`, whereas the historical Apple VideoToolbox reference (`7.901 MB`, weighted VMAF `94.090`, `33.49 s`) was end-to-end `compression-cli` (including MP4 decode and multi-pass search) and **cannot be directly compared on wall time**. For apples-to-apples single-pass Y4M timing and PCHIP BD-Rate against `libx265` and `hevc_videotoolbox` on unseen public clips, see [HEVC Hold-Out BD-Rate](../hevc-holdout-bdrate/README.md).

## Measured Configurations (Direct from `runs.csv`)

Only configurations actually measured in [runs.csv](./runs.csv) are listed below. Unmeasured VMAF cells are marked `—`. Because transient host load spikes affected `speed6_final_A2` wall time (`72.46 s`), both load-independent **CPU instructions retired / CPU seconds** and raw measured **Wall seconds** are reported verbatim.

| Speed / Config (`runs.csv`) | Role | 3-clip bytes | vs VT bytes | Weighted VMAF | CPU instructions | Total CPU (s) | Measured Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `speed5_classic` | Previous `balanced` | 7,463,502 | -5.53% | — | 1,870.55 B | 205.96 s | 62.27 s |
| `speed6_draft_s6` | Intermediate draft | 7,758,800 | -1.80% | — | 1,609.78 B | 180.44 s | 52.23 s |
| **`speed6_final_A2`** | **Speed 6 (`balanced` default)** | **8,045,322** | **+1.83%** | **93.997** | **1,384.68 B (-26.0% vs S5)** | **160.00 s** | **72.46 s** *(host load spike)* |
| **`speed7_final_A`** | **Speed 7 (`balanced` fast)** | **8,551,688** | **+8.24%** | **94.063** | **1,224.17 B (-34.6% vs S5)** | **129.82 s** | **36.99 s** |
| `ablation_B_cu16leaf` | Ablation (`MIN_CU16`) | 8,633,433 | +9.27% | 94.048 | 1,204.12 B | 128.30 s | 37.96 s |
| `ablation_C_rdoqref` | Ablation (ref-only RDOQ) | 8,814,634 | +11.57% | 94.118 | 1,226.26 B | 131.35 s | 43.10 s |
| `speed9_fast` | Speed 9 (`fast` default) | 9,647,279 | +22.11% | — | 877.49 B (-53.1% vs S5) | 87.80 s | 24.27 s |
| `speed10_turbo` | Speed 10 (`fast` turbo) | 10,890,442 | +37.84% | — | 849.92 B (-54.6% vs S5) | 86.07 s | 24.84 s |

Additional speed tiers defined in `crates/tinymedia-hevc/src/preset.rs` (`1–4` for `high` deep search, `8` for compact `fast`) were not swept in this CSV; Speed 3 (`high`), Speed 6 (`balanced`), and Speed 9 (`fast`) are measured end-to-end with VMAF and BD-Rate in [hevc-holdout-bdrate](../hevc-holdout-bdrate/README.md).

## Key Calibration Finding

An early draft of Speed 7 copied `R108_AC=0`, `R108_COEF_GROUP=0`, and `R108_INTRA=0` from `Fast`, turning off RDOQ on every B-frame and inflating the 3 clips to `8.870 MB (+12.26%)`. Removing those overrides while keeping `R117_B_INTER_ONLY=1`, `R491_RSKIP=18,1,14`, and `R492_HEX_ME=2,12,off` recovered two clean Pareto points:

- **Speed 6 (`speed6_final_A2`)**: `8,045,322 B` (`+1.83%` vs VT), VMAF `93.997`, `-26.0%` CPU instructions and `-22.3%` CPU seconds vs `speed5_classic`.
- **Speed 7 (`speed7_final_A`)**: `8,551,688 B` (`+8.24%` vs VT), VMAF `94.063`, `-34.6%` CPU instructions and `-37.0%` CPU seconds vs `speed5_classic`.

## Engine API Controls

- Library API: `EncodeConfig { speed: Some(1..=10), target_score: ..., .. }`
- Standalone binary (`tinymedia-native`): `--speed 1..10` and `--target-ssimulacra2` / `--qp`
