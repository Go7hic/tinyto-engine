# Selected-symbol error compensation experiment

Date: 2026-11-10. Baseline: `cd0352f083afd9f16158f9a4a236daf65c66b7ca`.
Decision: **reject direct replacement; retain the research patch and measurements**.

## Change

The current RD parser diffuses the error of the nearest shortlisted colour,
even when it selects another symbol to improve dictionary matching. This trial
instead propagated the residual of the actual selected opaque palette symbol.
It used the existing per-channel clamp of 15 Oklab units and existing gain,
without changing palettes, lambda search, quality thresholds or diffusion taps.

The same clamping/gain operation was used in DFS expansion, whole-phrase
evaluation (including free matches and KwKwK), and final pixel commitment.
Horizontal multiplication order was made consistent. The zero-diffusion proof
was tightened: every eligible colour must be exact, not just the first entry.
Transparent symbols still reset horizontal carry and leave the screen untouched;
their existing screen-error cost and transparency semantics were preserved.

This does not implement a full two-dimensional speculative error plane per
search branch. As before, branch evaluation carries horizontal error and reads
the existing vertical plane; vertical contributions are committed after selection.
Cross-row/lookahead costs therefore retain the existing approximation. The trial
tests the selected-residual model within that bounded parser architecture.

## Frozen comparison

Native ARM64, Rust 1.97.1 release, `judge,parallel`, eight workers, Normal effort.
Eight historical inputs at T75/T88, three alternating paired rounds: **16 cells,
48 pairs, 96 encodes**. The baseline was rebuilt before editing and frozen as
both the comparison executable and complete-frame validator. Binaries, harness
and input hashes were checked before and after measurement.

Before editing, the screen required every output to pass full-frame quality,
no cell to grow, at least one 1% byte improvement, a geometric byte ratio below
one, and an engine wall ratio no greater than 1.15. Existing regression bounds
were not loosened. No parameter tuning was performed on the screen results.

| Input | Target | Before | Candidate |
|---|---:|---:|---:|
| scene-timeline | 75 | 4,611 | **4,689 (larger)** |
| scene-timeline | 88 | 5,557 | 5,427 |
| scene-rainbow | 75 | 2,970 | 2,728 |
| scene-rainbow | 88 | 4,019 | 3,784 |
| scene-full-palette | 75 | 908 | 836 |
| scene-full-palette | 88 | 1,420 | 1,418 |
| scene-block | 75 | 1,511 | 1,511 |
| scene-block | 88 | 2,608 | 2,601 |
| photo-6 | 75 | 38,774 | 38,774 |
| photo-6 | 88 | 38,405 | 38,405 |
| photo-24 | 75 | 155,083 | 155,083 |
| photo-24 | 88 | 153,042 | 153,042 |
| screen-noisy-6 | 75 | 1,984 | **1,996 (larger)** |
| screen-noisy-6 | 88 | 2,662 | 1,962 |
| commons-earth | 75 | 661,264 | 647,592 |
| commons-earth | 88 | 894,788 | 887,596 |

There were **9 smaller, 5 equal and 2 larger** cells. Equal-size cells were also
byte-identical. Outputs were stable across all three rounds. The geometric mean
byte ratio was **0.965189**, about 3.48% smaller on this screen. The largest
improvement was screen-noisy-6/T88, about 26.30%; the largest regression was
scene-timeline/T75, about 1.69%. These are current-versus-candidate results,
not new competitor rankings or claims about arbitrary GIFs.

| Sum of per-cell medians | Candidate / baseline |
|---|---:|
| Engine wall time | 0.959297 |
| Engine CPU time | 1.078740 |
| Whole-command wall time | 0.988145 |
| Whole-command CPU time | 1.057276 |

Engine wall was about 4.1% lower while engine CPU was about 7.9% higher.
The adapter's engine timing excludes its separate Exact baseline and file I/O;
whole-command measurements include them. Do not equate lower wall time with
less computation or generalize this small screening set to browser performance.

## Validation and retained failure

All 96 encodes passed the frozen complete-frame policy: 27 actual validation
invocations and 69 exact-byte reuses. The 32 first-round outputs also passed
independent compositor and continuous-loop verification: four Exact and 28 lossy.
The existing `wasm_outputs` test consumed a native-output manifest; despite its
name and log label, this was not browser execution.

The native all-feature release suites, including separately completing the
targets after the initial test command stopped, recorded **285 passed, one failed
and two ignored**. The failure was an existing byte bound:
`tiny_byte_plateaus_are_scouted_with_the_built_in_prior_too` produced 731 bytes
for animated-gif-4/T68, exceeding the unchanged 727-byte maximum. Passing the
quality gate does not excuse this regression.

New tests checked selected-symbol carry in DFS versus phrase evaluation,
clamping, transparent reset, illegal-symbol rejection, and the committed error
plane independently reconstructed from decoded selected indices across rows.
The zero-path test now requires all eligible symbols to be exact. Decoder,
determinism, scalar/packed-distance and serial/parallel checks passed.

Initial failures are retained: the old deterministic stream fingerprints changed
as expected and were refreshed only in the experiment; an initial randomized
test did not exercise substitutions and was replaced by an explicit fixture.
The actual byte-regression assertion was neither removed nor updated.

Because the non-growth and regression gates failed, this candidate did not
advance to the full 45-input corpus, held-out/non-preset tests, minimal-feature
suite, browser Workers, Clippy, fuzz or remote CI. No production admission is
claimed.

## Disposition

Only this trial's source changes were reversed. The current engine, its tests,
Tinyto's dependency pin and the deployed site are unchanged. The earlier weighted
palette experiment and unrelated work remain intact.

The result supports studying selected-error compensation as a competing candidate
with the original path retained, rather than replacing the original globally.
Such a design still needs its own time/memory budget and frozen validation; it
has not been implemented here. This screen does not justify input-name gates,
target-specific exceptions, or silently spending twice the search budget.

- [Research patch against cd0352f](experiments/actual-error-20261110.patch)
- [Protocol, hashes, complete cell metrics and failures](measurements/actual-error-20261110.json)
- Raw artifacts: `.validation/actual-error-20261110/`

Subsequent follow-up: the [independent compensated lambda search](compensated-search-20261110.md)
evaluates compensation as a bounded alternative while retaining the original
winner. Its measurements and admission decision are separate from this rejected
direct-replacement experiment.
