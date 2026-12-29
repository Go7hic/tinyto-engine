# Optimization opportunities: 2026-11-10

Source baseline: `cd0352f`. This is a source and existing-evidence audit, not a
new benchmark or an encoder change. The latest competitor measurements remain
the [2026-11-08 comparison](performance.md), with its original revision,
adapter, corpus and timing scope. No new compression improvement is claimed.

Follow-up: the five bounded experiments have been evaluated in sequence. See
the [results and admission decisions](optimization-results-20261110.md).
Selected-error compensation and serial refinement showed gains with regressions;
none of these replacements was admitted to the default encoder.

## Recommended experiments

### 1. Fit palettes using perceptual importance

`PaletteTree::new` in [palette.rs](../src/palette.rs) takes raw pixel counts.
[analysis.rs](../src/analysis.rs) already computes spatial masking weights,
but those weights do not enter this global palette histogram. A common colour
in textured regions can therefore compete with a less common colour in a flat
region without accounting for their different error visibility.

Correction after inspecting the retained trial: directly replacing counts with
summed masking weights was already rejected in the [review fixes](review-fixes.md).
It grew three of eight cells, with a largest increase of about 9.9%. This audit's
initial suggestion overlooked that negative result.

The next experiment instead blends a pixel-count floor with masking importance
for books above 255 opaque colours, where palette approximation is unavoidable.
Keep raw counts available for existing structural decisions. Do not combine this
experiment with duration weighting, a new diffusion kernel or changed judge
thresholds. The [bounded-weight experiment](weighted-palette-20261110.md) was
subsequently rejected: one cell saved 10 bytes, 15 tied, and the declared
minimum-benefit gate failed. The default encoder retains count-based fitting.

Compare palette error, final full-frame quality, bytes and fitting/search time.
Use gradients, text over textured backgrounds and photographic animations,
including held-out inputs. Better palette error alone is not sufficient: the
resulting LZW stream may be larger. Evaluate a replacement in isolation first;
do not automatically double production search by retaining two full searches.

### 2. Make diffusion aware of actual RD substitutions

[rd_parse.rs](../src/lzw/rd_parse.rs) deliberately propagates the error of the
nearest palette entry, even when rate-distortion parsing chooses another symbol
for a cheaper dictionary phrase. This is a real design tradeoff, not evidence
that changing one assignment will improve the encoder.

Investigate bounded compensation for the chosen symbol. Candidate evaluation,
phrase commitment and future row state must agree; changing only the commit
path would invalidate candidate costs. Bound feedback around edges, transparent
pixels and phrase/band boundaries. Check texture, banding and temporal flicker
as well as the existing quality floors.

The previously rejected two-point kernel experiments did not implement this
feedback model. Their failure does not settle this question, but it does rule
out repeating the same kernel substitution as a new optimization.

Follow-up: the [selected-symbol compensation trial](actual-error-compensation-20261110.md)
found nine smaller, five equal and two larger cells, plus an existing byte-test
failure. Direct replacement was rejected and reverted. A competing candidate
that preserves the old winner remains a separate, unimplemented experiment.

### 3. Couple temporal stability to palette and dither decisions

[temporal.rs](../src/temporal.rs) already has stable-run representatives and
bounded spatial smoothing. Further work should target how quantization and
dithering change otherwise stable regions between frames, rather than merely
adding another denoised animation candidate.

Start with static backgrounds plus small moving objects, low-amplitude noise,
short flashes, variable holds and scene cuts. Measure changed encoded pixels
and frame bytes alongside full-frame quality and visual flicker. Preserve true
motion, transparency, played delays and the loop boundary. Motion-aware palette
weights and stable dither decisions are hypotheses requiring separate trials.

Follow-up: a three-frame static-background anchor produced one smaller, one
larger and 14 unchanged cells. It was rejected; this does not settle other
temporal palette or dither models.

### 4. Broaden Exact planning only where a missed choice is demonstrated

[exact/plan.rs](../src/exact/plan.rs) estimates legal endings, fully prices the
incumbent and one challenger, and includes the following frame in the price.
The lineage fallback protects against some delayed costs, but this is not an
exhaustive multi-frame search over disposal, rectangles and palettes.

Use an offline, bounded oracle on short animations to find cases where a third
ending or a longer Previous chain beats the current result. Only then test a
bounded `Effort::Max` extension. Cache equivalent canvas states and frame costs;
retain the current winner. Sprite/background and mixed-disposal fixtures are
more informative here than indiscriminately widening every frame's search.

Follow-up: pricing every legal ending on bounded animations kept all eight
screen outputs byte-identical while increasing work. The trial still used a
two-frame cost, not a global oracle, and was rejected.

### 5. Improve search efficiency and generalization

[search.rs](../src/search.rs) still contains preset-specific reduced-palette
openings for exactly 68/72/75/82/88. It also schedules batches designed for
parallel execution; without `parallel`, `run_both` executes both closures
sequentially. The WASM SDK therefore pays serially for speculative work.

Extend existing trace/sweep tooling to attribute time to analysis, palette
preparation, Exact, RD probes, verification and judging. Use separate trace and
timing runs. Evaluate adjacent/non-preset targets, such as 73 and 86, and a
held-out corpus before changing search gates.

A serial adaptive schedule could use one probe's result before choosing the
next. This is a search-policy change, not a free threading optimization: it
must disclose any change in selected output and deterministic behaviour. Check
native single-thread, native parallel and actual browser Worker runs separately.

Follow-up: refinement-only serial feedback reduced native engine wall and CPU
by about 6% on a 16-cell screen with identical bytes. Expanded historical-corpus
coverage then found byte growth, so it was rejected before browser admission.

## Where to profile first

Reaggregating [the existing cell data](measurements/2026-11-08/pool-cells.json)
gives the following sums of positive tinygif-minus-pool wall-time differences
over the five targets. Each cell uses its original three-round median.

| Input | Positive wall gap |
|---|---:|
| commons-earth.gif | 8,368 ms |
| newton-reverse-variable.gif | 3,311 ms |
| anim-golden-gate.gif | 2,860 ms |

Together these account for 58.19% of all positive gaps. This is an attribution
of historical adapter timings, not a new profile, an individual-encoder
comparison, or a claim that a particular code path caused the gaps.

At T75, photo-6/12/24 are only about 2.2–2.3% smaller than the old pool. They are
useful diagnostic inputs for palette work, but selecting them must not replace
the full corpus or independent holdouts in admission testing.

## Avoid repeating resolved or rejected work

- Plan, Transcode and preserved source streams already compete in Exact.
- Unused transparency-slot removal and large Exact local-table probes are done.
- Bounded lazy parsing, small-alphabet dense tries and opt-in floor caching exist.
- A wide-alphabet dense trie remains a profiling hypothesis, with additional
  memory and cache costs; it is not automatically faster.
- Cost-aware Clear lookahead had no real-corpus byte gain in the recorded trial.
- General extra palette/lambda probes and the additional diffusion-kernel probe
  added time without sufficient benefit.
- Moving verification to only the winner did not establish a compelling gain.
- Dropping non-default static delays or loop metadata would change API semantics.

See the [review fixes](review-fixes.md), [audit follow-up](audit-followup.md),
[palette record](palette-optimization.md) and
[rejected search/temporal experiments](search-temporal-optimization.md).

## Acceptance and scope

The original experiment sequence started with weighted palette fitting. Freeze baseline binaries,
inputs, settings and gates before editing algorithm code. Use the existing
[paired harness](benchmarking.md), retain all failures and regressions, and
verify every accepted output with the frozen full-frame validator and independent
playback checks. Keep quality, bytes, CPU, wall time and peak memory separate.

Do not invent an expected percentage improvement before measurement. A larger
time budget for a smaller result is acceptable only when its tradeoff is explicit;
extra probes without a meaningful gain do not belong in the default path.
Shared-core changes require native and real browser Worker validation. This audit
does not update Tinyto's SDK pin, site or production encoder.
