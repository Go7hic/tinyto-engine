# Joint search, temporal processing and parse-combination experiments

Date: 2026-11-08. Baseline: `3f2c415`; runtime revision: `598a3dd`.

Four optimization directions were implemented in order, including follow-up
variants for two directions: six paired experiments. None added a default-path
optimization. Approaches without gains or with unsuitable costs were reverted;
the earlier complete-frame colour-set global-table optimization remains.
These results compare tinygif versions, not new rankings against external encoders.

## Results

A cell is one input/target combination, or one input for Exact. Lossy experiments
used native ARM64 release with eight workers, alternating before/after versions,
recording engine and whole-command timing. Byte/quality gates were unchanged.
Three-round results use per-cell medians before summing times. Single-round
screens can reject candidates cheaply but do not establish stable speed changes.

| Approach | Cells / rounds | Byte results | Decision |
|---|---:|---|---|
| Colour count × lambda for 257–4096-colour inputs | 10 / 3 | 0 smaller, 10 equal, 0 larger | Revert |
| Played-duration-weighted stable-run representatives | 10 / 3 | 0 smaller, 10 equal, 0 larger | Revert |
| Replace diffusion with a two-point kernel | 10 / 1 | 2 smaller, 6 equal, 2 larger | Revert |
| Keep original kernel; add one two-point probe | 10 / 3 | 1 smaller, 9 equal, 0 larger | Revert |
| Exact wildcard × Clear, Eager gap limited to 1% | 8 / 1 | 0 smaller, 8 equal, 0 larger | Revert |
| Same Exact combination without the 1% limit | 8 / 1 | 0 smaller, 8 equal, 0 larger | Revert |

A total of **116 encoding pairs**, retaining 232 outputs. All passed existing
complete-frame quality, transparency and playback-structure checks. Lossy runs
used 45 actual validations and 155 exact-byte reuses; Exact used 32 additional
validations. There were no encoding/verification errors. Complete verification
here means existing scores/floors, not human viewing of every animation.

## Joint colour-count and lambda search

After ordinary search, try 127- and 63-colour palettes for animations with a
257–4096-colour book, at least two frames and at most two million source pixels.
Each palette gets its own curve and at most two probes. The ordinary winner is
retained; different palette counts never share the original quality curve.

Five inputs used non-preset targets **73 and 86**. Aggregate engine wall ratio
was **1.085**. The photo-6/photo-12 cells that actually triggered four extra probes
cost **1.81–2.39×** and never produced smaller output. Larger non-triggering inputs
diluted the aggregate; this does not establish that the additional search is cheap.
More candidates were not automatically treated as a default improvement.

## Played-duration-weighted representatives

Preserve all stable-run/spatial boundary rules and add a representative chosen
from existing colours using PlayedDelay-weighted RGB means. Equal delays or an
unchanged weighted image do not add encoding. The original animation remains the
quality reference and the old winner remains eligible.

Four temporal-module tests passed, covering long/maximal holds, equal-duration
degeneracy, split holds, transparency and loop controls. A reproducible variable-
duration noisy input really triggered extra probes at T75/T88 but still returned
**1123 / 3821 bytes**, identical to baseline. The other four real inputs also tied;
aggregate engine wall ratio was **1.015**. This rejects this additional representative
candidate, not duration weighting in general.

## Two-point error diffusion

Keep horizontal 7/16 and total gain 0.6, combining downward 3/16, 5/16 and 1/16
into 9/16 directly below. The propagated residual still comes from the nearest
palette colour, not the selected RD symbol.

Direct replacement reduced timeline/T75 **4611 → 4453 bytes** and timeline/T88
**5557 → 5461 bytes**, but grew rainbow/T88 **4019 → 4506 bytes** and
full-palette/T88 **1420 → 1433 bytes**. It cannot replace the default kernel.

The follow-up added at most one probe for non-Fast animations with at least two
frames, at most 500,000 source pixels, a 33–4096-colour book and an existing pass.
It encoded at the ordinary lowest passing lambda, retaining the original kernel's
winner. Local-table trials, final encoding and small-animation global trimming
received the same kernel choice. This removed screen regressions but only saved
11 bytes on timeline/T88 (**5557 → 5546**); nine cells tied. Three-round aggregate
engine wall ratio was **1.308** and whole-command wall ratio **1.281**. This cost
was not justified for the default path, so the candidate was also reverted.

Full adaptive diffusion and actual selected-symbol error compensation were not
implemented in this experiment; each needs separate validation.

## Exact wildcard/Clear combinations

The existing path chooses a symbol mode under Eager, then tries other Clear
policies for that winner. The experiment cross-combines a losing Both mode with
the winning Clear policy, only after dictionary saturation, with equal minimum
code size and at most 65,536 pixels. Each table variant gets at most one extra
parse. Conservative still excludes Never; actual frame bytes include sub-block costs.

Version 1 required at most a 1% Eager cost gap. Version 2 removed that limit and
stored both wildcard-mode summaries in fixed arrays. Both tied on final bytes
for eight real transparency/differencing inputs, so neither advanced to three-round
timing or full-corpus admission. Single-round CPU ratios were about **1.011 / 1.000**,
whole-command wall ratios **1.421 / 1.199**. Variation does not establish stable
performance changes. Multi-step disposal planning was not added.

## Reproduction and limits

All six research patches apply independently to `3f2c415`; do not stack them.
They were not enabled and did not receive complete production-admission testing.
The duration patch includes focused tests; other rejected candidates received
only the screening validation described above.

- [Joint search](experiments/joint-search-20261108.patch)
- [Duration weighting](experiments/duration-representative-20261108.patch)
- [Replacement diffusion kernel](experiments/two-point-diffusion-20261108.patch)
- [Additional diffusion candidate](experiments/diffusion-candidate-20261108.patch)
- [Exact narrow gate](experiments/exact-cross-narrow-20261108.patch)
- [Exact wider gate](experiments/exact-cross-wide-20261108.patch)
- [Variable-hold generator](experiments/generate-variable-hold.py)
- [Protocols, hashes and summaries](measurements/search-temporal-20261108.json)
- [Per-cell measurements](measurements/search-temporal-20261108.tsv)

Lossy runs use `scripts/benchmark.py` with frozen before/after `lossy_report`
binaries and baseline validator. Exact uses frozen `exact_report` binaries, then
`lossy_report judge-all 100 SOURCE OUTPUT` on every output. Historical inputs are
identified by corpus filenames and protocol SHA-256. Raw stdout/stderr, outputs
and verdicts remain in `.validation/search-temporal/`; source assets are not distributed.

Before delivery, `src/` matched baseline. Quality gates, delay/loop semantics and
defaults were not changed to retain experiments. External competitors, cross-platform
CI and fuzzing were not rerun; previous suite counts are not claimed as validation
of these new experiments.
