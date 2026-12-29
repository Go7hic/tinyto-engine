# Global palette cost optimization delivery

Date: 2026-11-08. Baseline: `b364d3d`. Runtime revision: `598a3dd`.

This delivery adds global-table competition for Exact source-structure replay,
and records a rejected large-frame lossy local-table probe. Results compare
old and new tinygif; external competitor rankings were not remeasured.

## Adopted approach

The old shared table ranked colours mainly by frame frequency and pixel count.
Adding colours individually could leave many frames missing a few colours while
allowing none of them to omit its local table entirely.

The new candidate treats each frame's required colours as a set, selecting
complete sets by local-table bytes saved per additional colour. Identical sets
combine their benefits; stable ordering resolves ties. The transparent slot is
separate from opaque black. The old frequency table, new candidate and unshared
local tables compete on actual LZW bytes, palette padding, sub-blocks and global
header costs. The candidate is used only for a net byte improvement and still
competes with Plan and original image packets.

Probing examines at most 256 replay steps and 255 opaque colours per group; the
colour book retains its 65,536-colour limit. This extra candidate applies only
above 255 total colours. Longer animations keep the original path. The memory
estimate adds 1 MiB for sets, maps, rankings and parse caches retained during
competition. The winner reuses priced caches instead of reparsing cached small
frames.

This targets decoded GIFs with source structure. RGBA-builder animations, Plan's
own global-table ordering and lossy palette fitting do not use this set-cost model.

## Byte results

Three alternating paired rounds over 45 historical inputs: four improved,
41 tied, none grew.

| Input | Before | After | Reduction |
|---|---:|---:|---:|
| lorem-animated-10frames.gif | 36,843 B | 36,268 B | 575 B |
| photo-6.gif | 38,966 B | 38,774 B | 192 B |
| photo-12.gif | 75,983 B | 75,699 B | 284 B |
| photo-24.gif | 156,070 B | 155,083 B | 987 B |

A separate synthetic regression has four interleaved 100-colour local tables
with equal colour frequencies. Looping output fell from **6,117 B to 4,620 B
(24.47%)**; non-looping output fell from 6,098 B to 4,601 B. This constructed
case does not establish an ordinary-input average. Reproduce its input with
`docs/experiments/generate-palette-groups.py OUTPUT.gif`.

The lossy entry point also covered five inputs × two targets × three rounds,
30 pairs: three cells improved, seven tied, none grew. Improvements came from
selecting a smaller Exact candidate; lossy quantization and quality gates did
not change. The final ten-fixture × five-target grid tied in all 50 cells without
errors. Its 100 saved outputs used 50 complete-frame checks and 50 exact-byte reuses.

Two Exact paired runs had whole-command wall ratios about 1.001/0.896 and CPU
ratios about 1.007/0.984. Two lossy runs had engine wall ratios about 1.031/0.976.
Variation does not establish a speedup; all rounds remain recorded. In the final
Exact run, photo-24 median engine time rose 73 → 84 ms and photo-12 rose
35 → 49 ms: these are real costs of smaller output.

The structured data below includes complete timing and lossy regressions.
Exact's engine timer has millisecond resolution; whole-command wall and CPU
are also recorded. Aggregates sum per-input three-round medians rather than
averaging input percentages. Some improving inputs took longer, so aggregate
results must not be read as every input becoming faster.

## Rejected large-frame probe

The experiment retried local-table encoding above 150,000 pixels for animations
with at most 128 colours per frame and four million total source pixels. It kept
quality gates, frame controls and the original winner. Each frame tried at most
one coarse palette and its exact-colour-count endpoint, rather than expanding
local-table search in every ordinary lambda probe.

Version 1 only probed searches with an existing passing candidate. Four inputs,
two targets and three rounds produced eight tied cells. The constructed large
input had no passing ordinary candidate, so it did not trigger the probe.
Version 2 covered that case and executed extra probes, but the same eight cells
still tied. Sum of median encoding wall time increased **37.7%**, exceeding the
predeclared 30% limit; whole-command wall increased about 27.9%. Runtime changes
were reverted.

[large-local-20261108.patch](experiments/large-local-20261108.patch) records the
experiment against `598a3dd`, including its regression; it is not an adopted
optimization. The [generator](experiments/generate-large-local.py) reproduces
the input. Future work should first identify real cases where local tables are
smaller, then redesign triggers and budgets using that evidence.

## Validation and evidence

Local native ARM64 / Rust 1.97.1 release: 283 all-feature and 241 minimal-feature
tests passed, with one opt-in test ignored in each configuration. Strict Clippy
for both configurations and tool smoke checks passed. New independent-compositor
regressions cover all three disposals, transparency, once/finite/infinite loops
and variable delays. Another 45 historical GIFs passed independent playback checks.

Remote CI and sanitizer fuzzing were not rerun; no other-platform validation is
claimed for this delivery. Earlier records do not replace current cross-platform checks.

The first Exact comparison was stopped because a shared build directory caused
both sides to use the same executable. That run is retained locally and explicitly
invalid. Only this run's tinygif cache artifacts were cleaned; baseline and
candidate were rebuilt separately, hashes and known regression outputs checked,
and measurements restarted. Published results exclude the invalid run. Final
runtime code underwent complete validation and paired remeasurement.

- [Protocol, summaries and validation](measurements/palette-optimization-20261108.json)
- [Per-input/target cells](measurements/palette-optimization-20261108.tsv)

General colour-count × lambda search, temporal quantization and adaptive dithering
remain future work. Ordinary large-frame local-table gates remain; the failed
probe was not hidden in the default path.

Subsequent joint search, duration weighting, diffusion-kernel and Exact-combination
experiments are in the [follow-up record](search-temporal-optimization.md). Those
unsuccessful or overly costly approaches were not enabled; this verified global
palette optimization remains.
