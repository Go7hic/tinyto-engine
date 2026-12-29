# Experiment reproduction scope

`clear-cost-20261108.patch` is a research snapshot against `803a3dc`, including
that revision's large-frame local-table changes and a fixed-plane Clear candidate.
A 4096-pixel window bounds work. It compares real bits for the old dictionary
and rebuilding, prices Clear at the old dictionary's 12-bit width, and excludes
the window's end code. The original policy still competes on final bytes.

All 54 pairs across two sets tied on bytes and took more time, so this candidate
was not enabled. This is a research patch, not a deployable implementation;
additional trial dictionaries still need memory accounting. The old Exact/RD
thresholds were not arbitrarily unified.

`generate-local-table.py` produces three 256×256 frames: the first two repaint
252 colours; the final large frame uses four new colours, triggering competition
between a wide global table and narrow local table. Input LZW deliberately uses
simple literal/Clear sequences without external images or encoders.

`--reuse-prefix` produces a negative control changing one prefix pixel. The
planner counts colours actually drawn, giving the last four colours low indices
so local-table optimization provides no gain. Both variants remain measured.
The generator refuses to overwrite existing files.

Ordinary grids, negative/positive controls and cache variants are recorded in the
[structured data](../measurements/audit-followup-20261108.json) and
[per-cell table](../measurements/audit-followup-20261108.tsv).

## Global and large-frame local tables (2026-11-08)

`generate-palette-groups.py OUTPUT.gif` creates four interleaved local palettes
to verify complete-colour-group sharing. It uses no external images.

`large-local-20261108.patch`, against `598a3dd`, records a rejected additional
large-frame lossy local-table probe. `generate-large-local.py OUTPUT.gif` creates
its 400×400 four-frame input. The actual probes did not beat the original output;
eight paired cells increased engine wall time about 37.7%. Do not apply it to
the default path. See the [delivery record](../palette-optimization.md).

## Bounded palette importance (2026-11-10)

`weighted-palette-20261110.patch` is a rejected research candidate based on
`cd0352f`. It blends counts with masking weights only above 255 opaque colours,
and includes regression tests. The 16-cell, three-round screen saved ten bytes
in one cell and tied in the other 15, missing the declared minimum benefit.
It is not enabled in the encoder. See the
[experiment record](../weighted-palette-20261110.md) for measurements and limits.

## Selected-symbol diffusion (2026-11-10)

`actual-error-20261110.patch` is a rejected direct-replacement experiment based
on `cd0352f`. It propagates the selected opaque symbol's residual in candidate
evaluation and commitment and tightens the zero-diffusion proof. The screen
found nine smaller, five equal and two larger cells; an existing byte regression
also failed. The default encoder is unchanged. See the
[experiment record](../actual-error-compensation-20261110.md).

## Temporal, Exact and serial search screens (2026-11-10)

All patches below apply independently to `cd0352f`; none is enabled in the
default encoder. Do not stack them or interpret a passed screen as admission.

- [Temporal anchoring](temporal-anchor-20261110.patch) reuses quantized static
  backgrounds in busy animations. One cell shrank, one grew and 14 tied.
- [Exact legal-ending pricing](exact-all-endings-20261110.patch) prices all
  legal endings on bounded animations. All eight outputs were byte-identical
  and process CPU increased. The [Exact paired harness](compare-exact-20261110.py)
  accepts frozen executables, a hashed input manifest and an output directory.
- [Serial round v1](serial-round-rejected-20261110.patch) broke required-probe
  tests and a byte bound. Its partial benchmark is not timing evidence.
- [Serial refinement v2](serial-refinement-20261110.patch) preserves mandatory
  sampling and adapts refinement only. The 16-cell screen saved about 6.3%
  engine wall time with identical bytes; expanded coverage found growing files.

See the [five-experiment decisions](../optimization-results-20261110.md) and
[structured evidence](../measurements/five-stage-20261110.json), including failed
checks, input/binary hashes, feature settings and timing scope.

## Fixed-lambda compensation candidate (2026-11-10)

[error-candidate-20261110.patch](error-candidate-20261110.patch) preserves the
original search and tries one selected-error alternative at its lowest passing
lambda. All 16 screen cells remained byte-identical with one extra encode each;
the candidate was rejected and reverted. See the
[follow-up record](../error-candidate-20261110.md) for validation and the timing
limitation, and [cell data](../measurements/error-candidate-20261110.json).

## Independent compensated lambda fit (2026-11-10)

[compensated-search-20261110.patch](compensated-search-20261110.patch) snapshots
the six-probe compensated search against `cd0352f`. It preserves the ordinary
winner and fits the compensated quality curve separately. It is already present
in the current implementation; this snapshot is for baseline reconstruction,
not for applying on top of that implementation. See the
[delivery record](../compensated-search-20261110.md) and
[measurements](../measurements/compensated-search-20261110.json).
