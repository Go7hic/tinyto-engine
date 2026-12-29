# HEVC 1-10 Speed Ladder and Dynamic Quality Calibration (2026-12-29)

Same Apple M1 Pro host, 3 real clips (805 frames: `forest` 720p 193f, `kitchen` vertical 720p 362f, `street` 1080p 250f), quality target `68` (SSIMULACRA2 ~67.76), 6 workers, Metal GPU SSIMULACRA2 active (`R495_METAL=auto`). Raw data: [runs.csv](./runs.csv).

Baseline Apple VideoToolbox on the same 3 clips: `7.901 MB`, weighted VMAF `94.093`, ~32-33 s wall time.

## Calibrated Pareto Frontier

CPU instructions (`instructions retired`) are load-independent. Because transient host load spikes occurred during some wall runs, both CPU instructions and quiet-host wall measurements are reported.

| Speed | Tier alias | Configuration | 3-clip size | vs VideoToolbox | Weighted VMAF | CPU instructions | Quiet wall / notes |
|---|---|---|---:|---:|---:|---:|---|
| 1-3 | `high` (default 3) | Deep search, full refinement, `BSEARCH` 48-64 | <= 7.40 MB | <= -6.3% | >= 94.0 | ~2400 B+ | Smallest files |
| 4 | `high` / deep | Balanced + partial refinement (`RSKIP=10`, `HEX=2,16,20`) | ~7.44 MB | ~-5.8% | ~94.0 | ~2000 B | Compact deep balanced |
| 5 | `balanced` (classic) | Previous Balanced default (`RSKIP=14`, `HEX=2,12,16`, 2 B-refs) | 7.464 MB | -5.54% | ~94.0 | 1870.55 B | ~45 s quiet |
| **6** | **`balanced` (default)** | **`A2` sweet spot: `B_INTER_ONLY=1`, `BSEARCH=24`, `RSKIP=18`, `HEX=2,12,off`, full RDOQ + full B-CU-rate + 8x8** | **8.045 MB** | **+1.83%** | **93.997** | **1384.68 B (-26.0% vs S5)** | **Default sweet spot** |
| **7** | `balanced` (fast) | `Combo A`: adds `B_CU_RATE=3,3`, keeps full RDOQ + 8x8 | **8.552 MB** | **+8.24%** | **94.063** | **1224.17 B (-34.6% vs S5)** | **36.99 s (near VT wall parity)** |
| 8 | `fast` (compact) | Adds `MIN_CU16_ROLES=8`, `RDOQ_ROLES=7`, `BSEARCH=16`, keeps ref RDOQ | ~9.0 MB | ~+14% | ~94.0 | ~1000 B | Faster than VT |
| 9 | `fast` (default) | Disables B-frame RDOQ (`R108_AC=0`), `RESIDUAL_RATE=0,0` | 9.647 MB | +22.10% | ~94.0 | 877.49 B (-53.1% vs S5) | 24.27 s (faster than VT) |
| 10 | `fast` (turbo) | Adds `BSPLIT=0`, `MIN_CU16_ROLES=12`, `RDOQ_ROLES=3`, `RSKIP=24` | 10.890 MB | +37.84% | ~94.0 | 849.92 B | Maximum throughput |

## Key Calibration Finding

An early draft of Speed 7 copied `R108_AC=0`, `R108_COEF_GROUP=0`, and `R108_INTRA=0` from `Fast`, turning off RDOQ on every B-frame and inflating the 3 clips to `8.870 MB (+12.26%)`. Removing those overrides while keeping `R117_B_INTER_ONLY=1`, `R491_RSKIP=18,1,14`, and `R492_HEX_ME=2,12,off` recovered two clean Pareto points:

- Speed 6 (`A2_keep_curate`): `8.045 MB` (`+1.83%` vs VideoToolbox, +144 KB total), VMAF `93.997`, `-26.0%` CPU instructions vs Speed 5.
- Speed 7 (`A_rdoq_all_cu8`): `8.552 MB` (`+8.24%` vs VideoToolbox), VMAF `94.063`, `36.99 s` quiet wall, `-34.6%` CPU instructions vs Speed 5.

## Engine API Controls

`tinymedia-hevc` exposes both dynamic speed and quality controls directly:

- Library API: `EncodeConfig { speed: Some(1..=10), target_score: ..., .. }`
- Standalone binary (`tinymedia-native`): `--speed 1..10` and `--target-score`
