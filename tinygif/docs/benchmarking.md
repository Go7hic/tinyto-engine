# Repeatable performance and quality checks

Build the same example adapter at each revision and copy the executables to
separate paths before rebuilding. The harness never builds during measurement.

```sh
cargo build --locked --release --example lossy_report --features judge,parallel
cp target/release/examples/lossy_report /tmp/tinygif-before
# Apply the candidate, build again, and copy it to /tmp/tinygif-after.
python3 scripts/benchmark.py \
  --before /tmp/tinygif-before --after /tmp/tinygif-after \
  --validator /tmp/tinygif-after \
  --inputs tests/fixtures/scene-block.gif tests/fixtures/scene-timeline.gif \
  --targets 68,72,75,82,88 --rounds 3 --workers 8 \
  --output target/benchmarks/candidate-1
```

On Windows use the `.exe` example filenames. The directory must not already
exist. Each side's output and stdout/stderr, failed cases and paired rows are
retained. Input and executable hashes are checked before and after rounds.
Side order alternates per cell and reverses each round. Different filenames in
the same corpus must have distinct manifest IDs. Set effort with `--effort`.

`lossy_report` prepares the source and a separate Exact baseline before timing
its candidate encode. The harness reports that engine timing and, separately,
whole-command wall/CPU timing. Engine CPU is currently macOS-only; unsupported
platforms record null rather than treating zero as free computation. Process CPU
is available through Python's `resource` on Unix. No process-CPU claim is made on
Windows. Build both adapters with the same output precision and protocol; current
`run` output retains six decimal places in seconds. Keep compilers and other heavy
work out of timed runs. At least three paired rounds are recommended for claims;
a single-round run is only a size/functional smoke check.

The optional `--validator` runs `judge-all` outside the measured encode and checks
sampled scores, every source frame's target-minus-ten minimum, masks and floors.
Canvases smaller than 8x8 use Exact and an exact first-cycle timeline/repeat check,
because SSIMULACRA2 cannot score them. This tool shares the library's metric and
compositor; it is not a replacement for the independent playback integration
tests. It does not tighten the encoding search's existing quality thresholds.

Byte growth rejects a candidate by default. `--max-byte-ratio` and optional
`--max-wall-ratio` declare gates in the protocol before execution. Failures are
recorded rather than removed from the table. Missing inputs or hash mismatches
fail before timing. Do not use a favorable subset or preliminary timing screen
to replace a failed complete run.

## Historical 45-input grid

`benchmark-corpus.json` lists the names and SHA-256 digests of the original 45
inputs. Supply a local directory containing the files you are authorized to use:

```sh
python3 scripts/benchmark.py \
  --before /tmp/tinygif-before --after /tmp/tinygif-after \
  --validator /tmp/tinygif-after \
  --manifest docs/benchmark-corpus.json --corpus-root /path/to/corpus \
  --targets 68,72,75,82,88 --rounds 3 \
  --output target/benchmarks/full-grid
```

That gives 225 cells and 675 pairs. The corpus's external images are not
redistributed here. This adapter compares standalone tinygif revisions; it is
not the original Tinyto multi-encoder pool, static-PNG route or application
memory/deadline policy. The historical pool numbers remain historical.

For parameter/curve exploration, `lossy_report sweep` already accepts arbitrary
lambda grids and emits bytes, scores and encode/judge times. Use targets outside
the historical five values and held-out inputs when evaluating search gates.

Run the real command smoke check with:

```sh
python3 scripts/smoke-tools.py --binary target/release/examples/lossy_report
```

Successful complete-frame results are reused only for the same source, target,
validator and exactly equal candidate bytes. SHA-256 filters candidates before
an exact byte comparison; `quality.txt` names the original validation and the
summary counts subprocess calls and reuses. Validation remains outside engine
and process encoding timings. The harness hash is frozen with the executables.

A synthetic large-frame/local-palette regression can be generated without
external images:

```sh
python3 docs/experiments/generate-local-table.py /tmp/large-local-table.gif
```

Use target 100 to compare its Exact winners, or the `exact_report` example.
