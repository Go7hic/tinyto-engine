# tinygif compared with other GIF encoders

Latest measurement: **2026-11-08**. The standalone encoder revision was `3756f49`,
including review fixes and global-table cost optimization. That commit's message
was later rewritten as `b9b6b29` with an identical tree; raw protocols retain the
revision actually measured. A subsequent validation-example rejection-exit fix
did not change encoding algorithms. The legacy pool and application adapter were
frozen at Tinyto `f30db31`; only the tinygif path dependency changed.

These measurements cover compression search inside the application adapter,
not desktop end-to-end latency or the standalone `lossy_report` encoding interval.

## Current revision versus the legacy multi-engine pool

45 original inputs × five targets (68/72/75/82/88) × three alternating paired
rounds, eight workers, native ARM64 / Rust 1.97.1 release: **675 pairs, 225 cells**.

The baseline pool comprises ZengifDifferenced, Gifski 1.34.0 / imagequant 4.4.1,
and ZenGif 0.7.3 / Quantette 0.5.1, excluding tinygif Exact. Both sides retain the
same original-file/metadata fallback and use the same targets, floors and
continuous-loop quality policy. This compares a combined pool, not individual
encoder speeds; imagequant is not itself a GIF encoder.

| Metric | Current tinygif / legacy pool |
|---|---:|
| Smaller / equal / larger files | **215 / 10 / 0** |
| T75 geometric mean byte ratio over inputs | **0.770102**, about 23.0% smaller |
| Ratio of sums of per-cell median wall time | **1.218252**, about 21.8% higher |
| Ratio of sums of per-cell median CPU time | **0.784563**, about 21.5% lower |
| Cells faster / equal / slower in wall time | 93 / 2 / 130 |

All three rounds selected stable output bytes, without encoding or quality
failures. All 450 first-round outputs passed independent zengif expanded-cycle
playback verification; later rounds matched the first. A frozen current
`judge-all` complete-frame check additionally passed **all 225 tinygif outputs**.
Thus the Gifsicle table contains no original-file fallback caused by tinygif
failing the complete-frame gate.

The current revision retains a byte advantage but has higher aggregate wall
time than the legacy pool. The historical claim of lower aggregate latency does
not describe this revision; lower CPU does not imply shorter waiting time.
These are the five largest wall-time gaps, all still producing smaller files:

| Input / target | Pool → tinygif bytes | Pool → tinygif wall |
|---|---:|---:|
| commons-earth.gif / T88 | 1,001,718 → 894,788 | 1340 → 3815 ms |
| commons-earth.gif / T82 | 961,213 → 755,457 | 1458 → 3469 ms |
| commons-earth.gif / T75 | 877,202 → 661,264 | 1819 → 3340 ms |
| commons-earth.gif / T72 | 846,125 → 642,105 | 1717 → 3133 ms |
| anim-golden-gate.gif / T82 | 1,504,480 → 987,452 | 1442 → 2565 ms |

## Current revision versus a fixed Gifsicle grid

Gifsicle 1.98, `-O3`, colours `keep/64/96/128/256` × lossiness `0/80/200`.
Across 45 inputs: **675 encodes, 225 quality cells**. For each target, keep the
smallest file passing the same `judge-all` complete-frame gate, allowing original
fallback. Only size-improving candidates are scored; identical bytes can reuse
validation for the same target. All parameter combinations retain sizes, SHA-256
and actual scoring decisions.

| Metric | tinygif versus Gifsicle grid |
|---|---:|
| Smaller / equal / larger files | **200 / 25 / 0** |

All 225 selected Gifsicle outputs additionally passed independent expanded-cycle
verification. This is a fixed-grid byte comparison, not a single-encode Gifsicle
speed benchmark or proof of an optimum across all possible parameters.

## Relationship to historical results

All 225 baseline-pool output hashes match the 2026-11-07 record. Relative to that
historical tinygif revision, the current revision has **35 smaller, 190 equal,
zero larger** cells. Bytes can be compared directly. Host load differed between
dates, so timing differences across days cannot be attributed solely to one
optimization. Current speed conclusions use current alternating pairs.

The old runtime was Tinyto `d97648c`, measured at `f30db31`: 215 smaller, ten equal,
zero larger across 225 cells; T75 byte ratio 0.770551, wall ratio 0.897251, CPU
ratio 0.661913. The old Gifsicle record covered only 210 cells: 185 smaller,
25 equal, zero larger. Historical results remain historical, not current measurements.

## Data and reproduction limits

- Current pool: [protocol](measurements/2026-11-08/pool-protocol.json), [summary](measurements/2026-11-08/pool-summary.json), [cells](measurements/2026-11-08/pool-cells.json), [paired runs](measurements/2026-11-08/pool-paired.tsv).
- Gifsicle: [protocol](measurements/2026-11-08/gifsicle-protocol.json), [summary](measurements/2026-11-08/gifsicle-summary.json), [cells](measurements/2026-11-08/gifsicle-cells.json), [variants](measurements/2026-11-08/gifsicle-variants.json).
- Quality: [pool independent checks](measurements/2026-11-08/pool-independent.tsv), [tinygif complete-frame checks](measurements/2026-11-08/tinygif-complete-quality.json), [Gifsicle independent checks](measurements/2026-11-08/gifsicle-independent.tsv).
- [Dependency versions](measurements/2026-11-08/versions.json), [historical byte delta](measurements/2026-11-08/historical-delta.json), [execution guide](benchmarking.md).
- Historical: [protocol](measurements/protocol.json), [summary](measurements/summary.json), [cells](measurements/cells.json), [paired runs](measurements/paired.tsv).

The full application harness, external assets and raw outputs are not distributed
with this repository. New drivers and hash manifests are provided, but reproducing
the application-adapter comparison also requires the matching Tinyto harness and
assets one has permission to use. Raw logs/outputs remain in
`.validation/competitor-20261108/`. Results establish behavior for these inputs and
settings, not universal superiority on arbitrary GIFs.

This delivery also fixed `lossy_report judge-all` rejection exits: ordinary
quality rejection returns status 2 instead of asserting that full feedback must
exist. New regressions cover small-image disagreement and ordinary canvas-size
mismatch; tool smoke, example builds and strict Clippy passed. The initial
Gifsicle smoke run hit that assertion and is not valid measurement evidence.
After fixing the validator, all tinygif outputs were rechecked before running
the full Gifsicle grid.
