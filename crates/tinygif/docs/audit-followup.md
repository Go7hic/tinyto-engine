# Audit optimization follow-up

Date: 2026-11-08. Runtime revision: `10c6160`. Baseline: `803a3dc`.

## Adopted changes

Removed the rule that skipped local-table probes once the global stream reached
8 KiB, retaining equivalent-parse skips. The regression now uses 256×256 frames
and explicitly exceeds the old threshold. On the generated large-frame,
four-colour regression, Exact fell from **198,915 to 198,662 bytes**: 253 bytes,
about 0.13%. The last frame switched from global-table minimum code size 8 to
local four-colour code size 2. Payload fell by 264 bytes, the local table added
12 bytes, and one sub-block length byte disappeared. Sizes matched across three
rounds; complete-frame and independent playback checks passed. This is a
specific synthetic regression, not a corpus-wide improvement.

The ordinary five-input, two-target, three-round comparison tied on bytes.
The final ten-input, five-target grid also tied in all 50 cells without errors.
That final grid was a one-round byte/functionality check, not speed evidence.
The original synthetic negative control, changing only one prefix pixel, also
tied and remains recorded.

Added `Ssimulacra2Judge::with_floor_cache(true)` to opt into at most 8 MiB of
floor memoization. Keys include source-frame and canvas information; a fixed
pixel sample filters candidates, but hits require full displayed-pixel equality.
Different source references during steady replay do not share entries. A busy
lock bypasses the cache rather than waiting for other probes. Disabling the
cache releases entries and removes its reported memory budget. Sampling,
floors, timing, loop behavior and feedback conditions are unchanged.

**The cache is off by default.** Four default-on prototypes did not establish a
reliable ordinary-search wall-time gain; three exceeded the predefined 3% time
limit. Ordinary perceptual search therefore keeps the uncached path without
allocating this cache. Callers with repeated assessments may opt in after their
own measurements. Tests cover real filter collisions, one-pixel alpha/colour
changes, budget/eviction, steady-state isolation, concurrent cold/warm hits,
busy-lock bypass, and identical verdicts/feedback with and without caching.

A single full-canvas still with default delay, Keep disposal and no transparency
flag can omit its GCE even with metadata, saving eight bytes, because defaults
reconstruct it exactly. **Non-10cs delays and single-frame loop extensions remain.**
Decoded delay/repeat are part of the API contract. The proposal to relax both
verification and the independent oracle to remove them was not adopted. New
negative cases confirm that deleting a 7cs control block or a single-frame loop
extension fails strict verification.

The README now explains that Exact output is source-dependent rather than
canonical: equivalent displayed content from different encodings can produce
different bytes. Original LZW packets are retained only after validation and
only when smaller; this does not prove global optimality. Plan and Transcode
still compete; a Plan result smaller than the input does not skip replay.

## Clear-cost model

Implemented and tested bounded lookahead on a fixed index plane, comparing real
Clear and dictionary-rebuild bit costs rather than changing the 1.25/1.10 ratios.
A synthetic abrupt-change regression improved. Ordinary five-input, two-target,
three-round coverage (30 pairs) and four additional inputs at T73/T86 over three
rounds (24 pairs) all tied on bytes. Sums of median engine wall times increased
about 3.6% and 5.8%. The runtime candidate was reverted; the snapshot remains in
[experiments](experiments/README.md). A cost-aware Clear model remains research;
code without measured benefit was not enabled by default.

## Measurement and validation

The paired harness now reuses complete-frame checks only for the same source,
target and validator with exactly equal output bytes. SHA is a filter followed
by full byte comparison. Logs identify the original validation; summaries count
actual checks and reuses separately. Encoding timing excludes validation; timing
scope and quality conditions are unchanged. The script hash is frozen alongside
inputs and executables.

The final 50 cells retained 100 before/after outputs: 50 actual complete-frame
checks and 50 exact-byte reuses. Real-command smoke tests, intentional malformed
small-image rejection, and byte-for-byte reproduction of both generator variants
passed.

Linux, macOS and Windows passed **280 all-feature** and **238 minimal-feature**
tests, with one opt-in test ignored per configuration. Strict Clippy, formatting,
docs, packaging and tool smoke checks passed. Nightly sanitizer fuzzing executed
162,985 decodes and 35,515 Exact roundtrips, about 31 seconds each, without crashes.
This is bounded smoke coverage, not exhaustive verification.

[CI run](https://github.com/Go7hic/tinygif/actions/runs/42476248155),
[fuzz run](https://github.com/Go7hic/tinygif/actions/runs/42476248112),
[structured record](measurements/audit-followup-20261108.json),
[per-cell table](measurements/audit-followup-20261108.tsv).

The historical 45-input × five-target multi-encoder comparison was not rerun.
Full search-gate parameterization, a Clear model that wins on real inputs, and
higher-reuse judge policies remain future work. These standalone tinygif changes
did not modify the Tinyto application.
