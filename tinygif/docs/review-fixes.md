# Review fixes delivery

Date: 2026-11-08. Final runtime revision: `0ba9a7c`.

This delivery fixes Exact expansion and unused transparency slots, adds bounded
lazy LZW candidates, and supplies reproducible paired benchmarks and fuzzing.
The historical 225-cell comparison against three external encoders was not rerun;
experiment gains are not presented as corpus-wide results.

## 1. Exact: compare planning, replay and original packets

`scene-timeline-coalesced-low.gif` is 3,878 bytes. The old planner produced 4,363
bytes and source-structure Transcode produced 4,366. Plan-versus-Transcode alone
therefore cannot fix this regression.

Both reencoded results now compete. Default compatibility also tries retaining
original compressed image packets while rebuilding the header, loop extension
and explicitly requested metadata. Unrequested extensions and post-trailer
payload are removed. This candidate must pass complete playback, loop and
container checks. Conservative mode still reencodes rather than preserving source
Previous disposal or dictionary-clear policies directly.

The case now returns **3,878 bytes**. Of ten repository fixtures, one improved
and nine tied against the old version. New regressions use an independent
compositor for three continuous cycles and verify that old comments/trailing
payload disappear while requested new comments survive. Strict byte limits and
random playback regressions remain.

A competing byte ceiling no longer blocks necessary source replay. A replay
prefix can shrink when the final shared palette is chosen, so intermediate
length is not an admissible pruning bound. Memory estimates include retained
source packets and simultaneous outputs. This fix can cost more Exact time and
memory; it is not a speedup.

Data: [Exact before/after bytes](measurements/review-exact.json).

## 2. Unused transparency slots: remap codes, not only widths

After disposal pricing, remove transparency only for full-canvas Keep frames
whose actual LZW stream never uses the final transparent literal. Preserve phrase
boundaries, shift Clear/End/dictionary codes and repack with the new width schedule.
Local tables retain all opaque colours. Global-table shrinking additionally
requires every referencing frame to prove the slot unused and a real reduction
in padded table bytes.

Background disposal, cropped frames and actually transparent frames keep their
controls. Running this after disposal pricing preserves Max's Background
competition. Trial packing is included in memory estimates.

Regressions cover 2/4/8/16/32/64/128-colour boundaries, every dictionary width,
saturation, multiple Clear policies, next-entry codes, repeated Clears and
truncation. Ordinary encoding also checks global shrinking at 4/16/64/128 colours.

Ten inputs × five quality targets tied in all 50 cells. All 100 saved before/after
outputs passed per-source-frame quality, masks and floors. This fixes a boundary
case without additional byte gains on these fixtures. The one-round record does
not establish a speedup.

Data: [bytes](measurements/review-transparency.json),
[complete-frame checks](measurements/review-complete-quality.json).

## 3. Bounded lazy matching with greedy fallback

After dictionary saturation on a fixed index plane, try two-code lookahead:
up to 32 pixels of the current phrase prefix and 256 pixels for the next match.
The dictionary paths are then fixed; a shorter current match keeps the same first
symbol. Clear obeys existing compatibility policy and shared width rules. The
complete candidate is adopted only when smaller than the existing greedy encoding.

This is not a globally optimal parse and does not change wildcard beams or lossy
diffusion symbol selection. Exact fixed planes and post-lossy fixed-plane reparsing
can try it. Memory estimates include an extra code vector per concurrent reparser.
Independent LZW decoding compares indices across 2/4/8-bit initial alphabets,
all Clear policies, truly saturated dictionaries and illegal pixels.

Two sets covered four and five inputs respectively, each at two targets over
three alternating rounds, totaling 54 pairs. The second set used inputs excluded
from the first and targets 73/86. Across 18 cells, six photographic cells saved
10–91 bytes and the others tied; all passed complete-frame checks. Aggregate
bytes fell about 0.0445%/0.0278%, while sums of median engine times increased
about 6.5%/2.4%. Gains were below the review's 1–3% estimate and must not be generalized.

A final one-round ten-fixture × five-target grid completed 50 cells without
errors or byte changes; all 100 outputs passed complete-frame checks. This grid
checks bytes and functionality only.

Data: [three-round trials and rejected approaches](measurements/review-experiments.json),
[final 50-cell grid](measurements/review-final-grid.json).

## 4. Benchmark tools and fuzzing

[scripts/benchmark.py](../scripts/benchmark.py) freezes input/executable SHA-256,
alternates execution order and reverses rounds, retains failures/outputs/raw TSV,
and records byte and optional time gates before running. Arbitrary targets support
holdout testing. The [45-input manifest](benchmark-corpus.json) contains filenames
and hashes, without external images. The [guide](benchmarking.md) distinguishes
engine from whole-command timing and notes that engine CPU timing is unavailable
outside macOS.

The example adds `judge-all`: sampled scores, each source frame's target-minus-ten
minimum, masks and floors. Canvases below 8×8 use Exact and full first-cycle timeline
checks. This shares metrics/composition and cannot replace independent playback
regressions; search admission conditions are unchanged. Real-command smoke tests
also confirm intentional small-image corruption is rejected. Fixed-lambda curve
sweeps remain available.

`fuzz/decode` bounds decode bytes and frame count. `fuzz/roundtrip` additionally
bounds canvas size, performs Exact roundtrips in both compatibility modes and
treats Internal errors as crashes. The decoder checks input length before copying
extensions. GitHub Actions uses nightly, sanitizers and small seeds for about
30 seconds per target. This is bounded smoke coverage, not prolonged fuzzing or
an exhaustive check of malicious inputs.

## 5. Rejected approaches and remaining scope

- **256-colour direct addressing:** the first 18 pairs were byte-identical and
  about 5.5% faster. Ten additional cells over three rounds instead increased
  engine time about 1.5% and whole-command time about 3.4%. Reverted for failing
  the predefined benefit gate.
- **Masking-weighted palettes:** 24 pairs passed quality, but three outputs grew,
  by up to about 9.9%. Reverted for violating per-cell non-growth.
- **Verify only the winner:** not directly implemented. Three rounds over four
  input classes placed the union of `verify::check`/`check_lossy` call intervals
  at about 0.5–4.4% of encoding wall time. This is not CPU sampling and omits
  some judge/loop-repair work; it is neither total verification cost nor a strict
  speedup bound. Current checks also verify planned-image digests. Deferred
  verification would first require winners to carry complete evidence and cover
  loop repair.

Cost-aware Clear, stronger parsing during dictionary growth, non-growing masking
palette models and further search-gate parameterization remain future work.
Exact/lossy thresholds were not arbitrarily unified, and search heuristics were
not claimed eliminated. Streaming APIs and WASM validation were outside this delivery.

## Validation and revisions

Local native ARM64 / Rust 1.97.1 release: 269 all-feature tests and strict
all-target Clippy passed, including independent composition, zengif and new
index-level decoding regressions. Final Linux/macOS/Windows runs passed 269
all-feature and 235 minimal-feature tests, with one opt-in test ignored per
configuration. Formatting, Clippy for both configurations, docs, tool smoke and
packaging passed. Sanitizer fuzzing executed 123,496 decodes and 27,035 roundtrips,
about 31 seconds each, without crashes. See the
[validation record](measurements/review-validation.json). Later documentation and
measurement commits did not change runtime code and reuse those checks rather
than repeating builds.

Runtime revisions:

- `572b495`: Exact source-structure competition and validated original packets.
- `a78bbc5`: unused transparent slots, alphabet shrinking and regressions.
- `dcbc421`: paired benchmarks, complete-frame checks and bounded fuzzing.
- `0ba9a7c`: bounded lazy fixed-plane candidates and memory estimates.

See the [audit follow-up](audit-followup.md) for subsequent work.
