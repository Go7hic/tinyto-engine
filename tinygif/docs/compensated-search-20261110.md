# Independent lambda fitting for error compensation

Date: 2026-11-10. Baseline: `cd0352f083afd9f16158f9a4a236daf65c66b7ca`.

Decision: **retain the bounded alternative after expanded validation**.

## Change and work budget

The [direct selected-error replacement](actual-error-compensation-20261110.md)
saved bytes but regressed other files. The [fixed-lambda follow-up](error-candidate-20261110.md)
preserved the original winner but captured no reductions. This experiment gives
compensation its own quality-versus-lambda curve.

The original search completes unchanged. If it reaches the final candidate stage
with a passing RD point, Normal/Max effort can run a separate compensated search.
The opening uses the original passing lambda, half that value and twice that
value (indices minus/plus 16), clipped to the existing grid. A single refinement
batch uses the existing fitter with only compensated points. At most six probes
are encoded. Fast and existing earlier return paths skip this candidate.

The alternative's byte cap is strictly below the retained winner. Passing points
over that cap still inform its own fit. Only a smaller passing file can replace
the original winner. Compensated points never enter the original curve; equal
byte streams can reuse the same judge verdict. Encodes and assessments include
the additional work. Stop requests preserve the ordinary stopped-result policy.

The internal diffusion option propagates the actual opaque symbol's clamped
residual in expansion, phrase evaluation and committed diffusion. It preserves
the original arithmetic for the ordinary mode. Its zero-diffusion proof checks
all eligible symbols. Existing speculative horizontal/committed vertical error
handling remains bounded; this is not a full two-dimensional branch simulation.
Standalone local-table trial parsing retains its original diffusion mode.

## Frozen paired screen

Native ARM64 macOS, Rust 1.97.1 release, `judge,parallel`, eight workers, Normal
effort. Eight historical inputs at T75/T88, three alternating paired rounds:
16 cells, 48 pairs, 96 encodes. Frozen binaries and input hashes are recorded
with the validator and harness hashes in the [data](measurements/compensated-search-20261110.json).
Builds and independent verification were kept outside this timed screen.

Before editing, the screen required complete-frame quality, unchanged regression
bounds, no growth, at least one 1% reduction, geometric byte ratio below one,
engine wall ratio at most 1.75 and engine CPU ratio at most 1.75. This explicitly
permits additional work for smaller output. No input-name gates, preset-specific
offsets or retuning on the screen were introduced.

| Changed cell | Baseline bytes | Compensated search |
|---|---:|---:|
| scene-timeline/T88 | 5,557 | 5,456 |
| scene-rainbow/T88 | 4,019 | 3,795 |
| commons-earth/T75 | 661,264 | 654,260 |
| commons-earth/T88 | 894,788 | 887,596 |

**Four cells shrank, 12 tied and none grew.** The geometric byte ratio was
**0.994117**, about 0.59% smaller on this screen. All three rounds selected the
same bytes per cell. The previously growing timeline/T75 and noisy-screen/T75
cases retained their original outputs.

| Sum of per-cell three-round medians | Candidate / baseline |
|---|---:|
| Engine wall | 1.190623 |
| Engine CPU | 1.610251 |
| Whole-command wall | 1.121221 |
| Whole-command CPU | 1.453507 |

Engine wall increased about **19.1%**, while engine CPU increased about **61.0%**.
Parallel probes reduce latency relative to their total computation. The example's
engine timing excludes its separately measured Exact baseline and file I/O;
whole-command timing includes them. These ratios describe this screen, not a
browser benchmark or the entire corpus. Peak memory was not measured.

## Expanded admission and validation

Expanded coverage checks all 45 historical inputs at T68/72/75/82/88 and the eight
screen inputs at non-preset targets T73/T86. These one-round runs check bytes and
full-frame quality only; builds and other validation ran concurrently, so their
timing is deliberately excluded from performance conclusions. The inputs are
historical coverage, not newly collected independent holdouts.

The full preset grid recorded **37 smaller, 188 equal and zero larger**
cells, with a geometric byte ratio of **0.993318**. All 450 encodes
passed complete-frame quality. The non-preset grid recorded **2 smaller,
14 equal and zero larger** cells; all 32 encodes passed. These expanded
results meet the byte/quality admission gate. Changed cells are in the structured measurements. The source
snapshot used for these comparisons is retained as a
[baseline-relative patch](experiments/compensated-search-20261110.patch).

Native release checks cover all features, no default features and `judge` without
`parallel`, along with Clippy, rustdoc with warnings denied, all examples and
tool smoke checks. The SDK's separate workspace tests, formatting, Clippy and
WASM build are checked separately. Existing byte bounds are unchanged; a
selected-symbol test checks expansion/evaluation carry, transparent reset,
illegal choices and the stricter zero path.

The 32 first-round native outputs pass independent composition and continuous-loop
verification: four Exact and 28 lossy. All 39 changed expanded/non-preset
outputs also pass the independent verifier, with one existing Exact control. Real Chrome 156.0.8078.81 Worker tests
produce 33 outputs and exercise nine expected negative checks. All saved browser
outputs pass independent native verification: 15 Exact/original and 18 lossy.
The SDK remains single-threaded; the native parallel speed ratios do not predict
browser compression time. WASM was built with wasm-pack 0.11.1 and Rust 1.97.1.

No competitor benchmark, new fuzz campaign, remote CI, Safari/iOS test, Tinyto
dependency update, commit or push is part of this delivery. The published
[competitor comparison](performance.md) retains its historical revision/context.
Raw outputs, verdicts, logs and binaries remain in
`.validation/compensated-search-20261110/`.
