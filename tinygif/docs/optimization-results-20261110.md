# Five optimization experiments: 2026-11-10

Baseline: `cd0352f083afd9f16158f9a4a236daf65c66b7ca`.
The five directions in the [audit](optimization-audit-20261110.md) were tested
in order, as independent changes against that baseline. These are bounded
experiments, not an exhaustive search of each design space.

**None of these replacements met all admission gates.** Selected-symbol error
compensation and serial adaptive search showed useful gains, but both also
produced larger files. The experimental source changes were reverted; research
patches, failed checks and measurements are retained. The default encoder,
Tinyto dependency pin and deployed website are unchanged.

## Decisions across all five directions

Smaller/equal/larger counts refer to distinct input/target cells, not repeated
runs. Timing ratios use the sum of per-cell three-round medians, candidate over
baseline. Each screen uses its own inputs; do not pool these ratios into a
single product improvement.

| Direction | Screen bytes: smaller / equal / larger | Engine wall ratio | Engine CPU ratio | Decision |
|---|---:|---:|---:|---|
| Bounded perceptual palette weighting | 1 / 15 / 0 | 1.058857 | 1.014882 | Reject: only ten bytes saved in one cell |
| Selected-symbol error compensation | 9 / 5 / 2 | 0.959297 | 1.078740 | Reject direct replacement: growth and an existing byte-test failure |
| Temporal background anchoring | 1 / 14 / 1 | 0.998050 | 1.003606 | Reject: mixed, small byte changes |
| Price every legal Exact ending in bounded animations | 0 / 8 / 0 | 1.094463* | Unavailable | Reject: identical output with additional work |
| Serial refinement with early feedback, v2 | 0 / 16 / 0 | 0.936645 | 0.937994 | Passed screen; rejected after expanded byte coverage |

\* Exact's example reports integer milliseconds, including zeros for small
files. Its whole-command wall and CPU ratios are more informative here:
**1.076963** and **1.082319**, respectively. These are process measurements,
not engine CPU measurements.

The [palette record](weighted-palette-20261110.md) and
[error-compensation record](actual-error-compensation-20261110.md) contain the
first two experiments' complete methods and failures. Error compensation's
geometric byte ratio was 0.965189, about 3.48% smaller on that screen. This
benefit does not override the two growing cells or the unchanged 727-byte test
bound that it exceeded.

## Shared method for experiments 3–5

Native ARM64 macOS, Rust `1.97.1-aarch64-apple-darwin`, release builds. Freeze
baseline, candidate, validator, harness and input hashes before measurement.
Use three alternating paired rounds. Temporal and serial screens each cover
eight inputs at T75/T88: 16 cells, 48 pairs, 96 encodes. Exact covers eight
inputs: eight cells, 24 pairs, 48 encodes. The inputs come from the historical
[45-input corpus](benchmark-corpus.json), not a newly collected holdout.

Temporal and Exact use `judge,parallel`; temporal uses eight workers. Both
serial binaries use `judge` without `parallel`, with one worker. A parallel
baseline is used only as the frozen complete-frame validator, never as the
serial timing baseline.

All candidates must preserve playback, pass complete-frame quality and existing
regression bounds, and avoid any growing cell. Temporal and Exact additionally
need at least one 1% byte reduction; temporal needs a geometric byte ratio below
one and engine wall ratio at most 1.15, while Exact permits whole-command wall
ratio at most 1.30. Serial needs at least 5% lower engine wall and engine CPU
ratio at most 1.05. These gates were recorded before editing. No input-name
exceptions or screen-fitted threshold changes were introduced.

## 3. Temporal background anchoring

The [patch](experiments/temporal-anchor-20261110.patch) permits reuse of a
previously quantized background pixel in busy animations when the source colour
is unchanged across the previous, current and next frames. It excludes motion
halos, transparency, endpoints and pixels that would violate the existing RGB
floor. The existing quiet-animation rule is preserved. The experiment adds no
second encode or full-frame allocation.

The only changed cells were scene-rainbow/T88, **4,019 → 3,996 bytes**, and
scene-timeline/T88, **5,557 → 5,615 bytes**. The other 14 were byte-identical.
The geometric byte ratio was 1.000290. Whole-command wall and CPU ratios were
1.000261 and 1.004165. There was no meaningful byte or timing improvement.

Native all-feature release tests: **285 passed, zero failed, two ignored**.
All 96 output rows passed the frozen complete-frame policy. The 32 first-round
outputs also passed independent composition and continuous-loop verification:
four Exact and 28 lossy. Later-round hashes matched. Tests cover temporal
eligibility, flashes, motion, alpha and endpoints. No dedicated subjective
flicker study was performed, so no temporal perceptual improvement is claimed.

## 4. Fully price legal Exact endings

The [patch](experiments/exact-all-endings-20261110.patch) prices all legal
disposal alternatives for animations with at most 32 steps and 65,536 canvas
pixels, rather than only the estimated challenger. It caches measured prices
and preserves the rival lineage. Larger inputs retain the existing policy.

This broadens the existing **two-frame** cost comparison; it is not a global
multi-frame disposal oracle. Trace evidence confirms a three-option step
actually priced two challengers. Merely executing the new branch did not
produce a smaller final file: all eight cells remained byte-identical.

Native all-feature release tests: **284 passed, zero failed, two ignored**.
All 48 encodes passed the frozen complete-frame check. Independent playback
verification covered 16 first-round Exact outputs. The shared verifier requires
both modes, so its manifest also included one already-validated temporal lossy
control; the resulting log's 17 outputs must not be described as 17 Exact cases.

The dedicated [Exact comparison script](experiments/compare-exact-20261110.py)
retains process CPU and wall time separately. Engine CPU was not measured.

## 5. Serial adaptive refinement

Version 1 changed the shared three-probe round. It broke two required-sampling
unit tests and the tiny-output byte test (animated-gif-4/T82: 730 bytes against
727). Its screen was stopped after 51 recorded rows. That incomplete run is
retained as a failure and is not timing evidence. The
[rejected v1 patch](experiments/serial-round-rejected-20261110.patch) is separate
from v2.

Version 2 restricts feedback to refinement in `more_rounds_from`. Initial
sampling, palette fitting and explicit repair scouts keep their original
mandatory rounds. In a serial three-probe refinement it processes the median
and lower lambda first, then skips the third only if the existing strict
early-round policy says `Done`. Lambda-independent work and parallel builds
keep the original batch path.

The [v2 patch](experiments/serial-refinement-20261110.patch) passed **275 native
tests, zero failed, two ignored** with `judge` and no `parallel`. All 16 screen
cells were byte-identical across three rounds. Engine wall decreased about
6.3%, and engine CPU about 6.2%; whole-command wall and CPU ratios were
0.951405 and 0.954159. All 96 output rows passed full-frame quality. Independent
playback checks passed for 32 first-round outputs: two Exact and 30 lossy.

Expanded coverage uses all 45 historical inputs at T68/72/75/82/88, one paired
round, to check deterministic byte and quality behavior. **That single round
is not timing evidence.** All **225 cells / 450 encodes** completed: **223
byte-identical cells, two larger, none smaller**, with zero quality/encoding
errors. The frozen validator ran 227 checks and reused 223 exact-byte results.

| Expanded regression | Before | Candidate |
|---|---:|---:|
| animated-gif-3/T75 | 1,969 | 1,970 |
| commons-quicksort/T88 | 55,908 | 56,192 |

Both changed pairs also passed independent composition/continuous-loop and
full-frame quality checks (four lossy outputs plus one existing Exact control).
The harness exited with a failed non-growth verdict. The small screen alone
would have admitted these regressions.

The final expanded counts and all changed cells are retained in the
[structured measurements](measurements/five-stage-20261110.json). Non-preset
targets, new holdouts and browser Workers were planned only after expanded
admission and were not run for the rejected candidate. Native single-thread
timings do not establish WASM/browser speed.

## What the results justify next

1. **Selected-error compensation is the strongest byte opportunity.** A bounded
   competing candidate could preserve the existing winner while exploiting the
   observed reductions. It still needs a justified work/memory budget; running
   two complete searches is not an admitted solution.
2. **Serial feedback is a measurable speed opportunity with a byte tradeoff.**
   A stopping policy must account for missed candidates and small-output
   plateaus. The tested stopping rule does not provide a non-growth guarantee.
3. **Do not widen Exact or enable these palette/temporal replacements by default.**
   First find an independently verified missed choice or a larger, reproducible
   benefit. These trials do not prove that all approaches in those categories
   are ineffective.

## Evidence and scope

- [Protocols, hashes, cell metrics and admission decisions](measurements/five-stage-20261110.json)
- [Research patch index](experiments/README.md)
- Raw artifacts: `.validation/five-stage-20261110/`, plus the separate palette
  and error-compensation directories linked in their records.

The independent output checks reuse `tests/wasm_outputs.rs` with native manifests.
Its test name and log label mention browsers, but these runs did not execute a
browser. Rejected prototypes did not advance to WASM admission, new fuzzing,
Clippy, full feature-matrix release checks or remote CI. No competitor benchmark
was rerun; the [published comparison](performance.md) retains its original
revision and context. No commit, merge, push or deployment is part of this
experiment delivery.

A subsequent [independent compensated-search experiment](compensated-search-20261110.md)
builds on direction 2 with its own budget and admission. The five decisions
above describe the original experiments, not that later implementation.
