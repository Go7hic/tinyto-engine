# Bounded perceptual palette weighting experiment

Date: 2026-11-10. Baseline: `cd0352f083afd9f16158f9a4a236daf65c66b7ca`.
Decision: **reject the candidate and restore the existing encoder**.

## Hypothesis and implementation

The earlier direct replacement of pixel counts with masking weights was already
rejected: three of eight cells grew, by up to about 9.9%, as recorded in the
[review fixes](review-fixes.md). The initial
[optimization audit](optimization-audit-20261110.md) overlooked this negative
result; it has been corrected.

This experiment instead used `255 * pixel_count + sum(masking_weight)` for
global palette trees with more than 255 opaque source colours. It retained a
pixel-frequency floor and bounded the relative per-pixel importance below two.
Indexed books, local palette fitting, source counts, the judge and search
thresholds were unchanged. Both tree splits and Lloyd refinement used the blended
weights. No second full search or new production option was introduced.

An initial unit test found that even uniformly scaling weights could alter
integer split-cost rounding. The candidate was corrected before benchmarking:
if all colour weights were exactly proportional to counts, it kept the original
counts. Tests covered that invariance, transparency exclusion, visible-colour
preference, unchanged source counts, determinism and indexed reduced palettes.

## Frozen screen and result

Native ARM64, Rust 1.97.1 release, `judge,parallel`, eight workers, Normal effort.
Eight inputs at T75 and T88, three alternating paired rounds: **16 cells,
48 pairs, 96 encodes**. The same rebuilt example adapter was used on both sides;
the baseline binary also served as the frozen complete-frame validator.

Inputs: photo-6, photo-12, photo-24, screen-noisy-6, scene-block,
scene-full-palette, commons-earth and anim-golden-gate. All were taken from the
hashed historical corpus. These are screening inputs, not independent holdouts.

Before the candidate was edited, admission required no cell to grow, all outputs
to pass full-frame quality checks, at least one cell to shrink by 1% or more,
an aggregate geometric byte ratio below one, and an engine wall ratio at most
1.15. A failed screen would not be retuned on the same inputs.

| Measurement | Candidate / baseline |
|---|---:|
| Smaller / equal / larger cells | 1 / 15 / 0 |
| Geometric mean byte ratio | 0.999995916 |
| Sum of per-cell median engine wall times | 1.058857 |
| Sum of per-cell median engine CPU times | 1.014882 |
| Sum of per-cell median process wall times | 1.023505 |
| Sum of per-cell median process CPU times | 1.009774 |

The only byte improvement was **photo-24/T88: 153,042 → 153,032 bytes**,
10 bytes or about 0.0065%. It was identical across all three rounds. Fourteen
cells were byte-identical to baseline; one additional cell changed bytes but
kept the same file size. The improvement missed the declared
minimum benefit by a large margin, while aggregate engine wall time was about
5.9% higher in this screen. CPU and wall measurements are separate and do not
establish universal performance on other hosts or inputs.

The general benchmark harness reported success because it checks quality,
non-growth and the configured wall limit. **Experiment admission still failed**:
the additional minimum-benefit gate was evaluated from its retained cell data.
That distinction is explicit in the structured result.

## Validation and disposition

- All 96 encodes passed the frozen complete-frame validation policy: 18 actual
  validation invocations and 78 reuses after exact output-byte comparison.
- Candidate release tests with all features: 287 passed, zero failed, two
  explicitly ignored. The focused palette run passed all 11 tests.
- Three-round output hashes were stable. Both executable hashes and all input
  hashes were checked by the paired harness.
- All 32 first-round native outputs additionally passed the independent
  compositor/continuous-loop checks: eight Exact and 24 lossy. The existing
  `wasm_outputs` test was reused with a native-output manifest; despite its test
  name and log label, this was not a browser execution. Later-round outputs were
  byte-identical to the first round.
- The rejected candidate was not advanced to the full 45-input grid, non-preset
  holdouts, browser Worker validation, minimal-feature checks or remote CI.

The [research patch](experiments/weighted-palette-20261110.patch) includes the
implementation and its tests, based on `cd0352f`. It is not part of the default
encoder. The existing algorithm and downstream Tinyto dependency pin remain
unchanged. This result rejects this bounded global-histogram replacement; it
does not prove all perceptual weighting or local-palette approaches ineffective.

[Protocol, hashes, cell data and metrics](measurements/weighted-palette-20261110.json)
are retained alongside this record. Raw logs, binaries, output GIFs, the original
failed unit-test log and complete-frame verdicts remain in
`.validation/weighted-palette-20261110/`.
