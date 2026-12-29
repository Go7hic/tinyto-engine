# Fixed-lambda selected-error candidate

Date: 2026-11-10. Baseline: `cd0352f083afd9f16158f9a4a236daf65c66b7ca`.
Decision: **reject and revert; no byte benefit on the screen**.

## Implementation

The earlier [selected-error replacement](actual-error-compensation-20261110.md)
saved bytes but regressed other cells. This follow-up preserves the original
diffusion mode and original search. After ordinary search, Normal and Max effort
try one alternative at the lowest passing RD lambda. Fast and earlier return
paths retain their previous behavior. Only a smaller, fully judged alternative
may replace the retained winner; the alternative does not add points to the
original search curve.

An internal option selects actual-symbol residuals consistently in dictionary
expansion, phrase evaluation and committed row diffusion. The original mode
keeps its arithmetic order. Zero diffusion in the new mode requires every
eligible symbol to be exact. One alternative is processed sequentially; this
does not run two complete lambda searches.

## Comparison and decision

Frozen native ARM64 Rust 1.97.1 release binaries, `judge,parallel`, eight workers,
Normal effort. Eight historical inputs at T75/T88, three alternating paired
rounds: **16 cells, 48 pairs, 96 encodes**. Inputs match the previous compensation
screen, including its growing cases; they are not independent holdouts.

Admission required no growth, full-frame quality and playback checks, unchanged
regression bounds, at least one 1% byte reduction, geometric byte ratio below
one, engine wall ratio at most 1.15 and engine CPU ratio at most 1.20.

**Every cell remained byte-identical to baseline across all rounds.** Every
cell performed one additional encode. Preserving the original winner avoided
the prior replacement regressions, but a single probe at the original search's
passing lambda captured none of that replacement's byte gains. The declared
minimum-benefit gate failed, so the candidate was reverted.

Raw engine and process CPU/wall observations are retained separately in the
[structured data](measurements/error-candidate-20261110.json). They are **not
formal timing evidence**: an independent verification run overlapped the late
part of measurement for 7.50 seconds. No speed conclusion is drawn from this
run, and no timing repeat was needed after the byte-benefit gate failed.

## Validation and limits

- Native all-feature release suites: **285 passed, zero failed, two ignored**.
- All 96 encodes passed the frozen complete-frame validation policy.
- All 32 first-round outputs passed independent composition and continuous-loop
  checks: four Exact and 28 lossy. The shared `wasm_outputs` verifier consumed
  native manifests; no browser execution is claimed.
- A new test checks selected-symbol carry consistency between expansion and
  phrase evaluation, clamping, transparent reset, illegal symbols and the
  stricter zero-diffusion condition. Existing byte bounds were not changed.
- An initial test-fixture compile error is retained in the raw logs; it was
  corrected before the successful tests and measurement.

This rejects the one-probe fixed-lambda policy. It does not establish whether a
larger compensation search would be worthwhile. Such a search would need its
own work budget and expanded admission; its benefit is not implemented here.
The rejected prototype did not advance to expanded/non-preset inputs, browser
Workers, remaining feature/lint checks or remote CI.

The [research patch](experiments/error-candidate-20261110.patch) applies to the
baseline independently. Runtime source was verified restored after reversal.
Raw logs and frozen binaries remain in `.validation/error-candidate-20261110/`.
No commit, merge or push was performed.
