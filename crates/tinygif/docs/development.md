# Development and delivery

Run these commands from the repository root. Select validation for the affected
scope before committing or delivering a change.

## Identify the owner

| Location | Responsibility | Current documentation |
|---|---|---|
| `src/`, `tests/`, `examples/` | Rust engine and native validation | [Project README](../README.md) |
| `wasm/` | JS bindings, resource limits, and single-threaded Worker tests | [WASM SDK](../wasm/README.md) |
| `scripts/`, `.github/workflows/` | Builds, performance comparisons, and CI | [Benchmark protocol](benchmarking.md) |
| Tinyto repository | Web UI, application adapters, and Git revision pin | Change and validate in the downstream project |

`wasm/` has its own `Cargo.toml` and `Cargo.lock`. Root commands such as
`cargo fmt --all` and `cargo test --all-features` do not check the SDK crate.
Updating this repository also does not update Tinyto's pinned dependency revision.

## Make a change

1. Read the request, relevant source, tests, and existing docs. Define observable
   acceptance criteria, the behavior to change, and how to verify it.
2. Run `git status --short --branch`, `git worktree list`, and `df -h .`.
   Isolate concurrent work in separate branches or worktrees. Preserve existing
   uncommitted changes.
3. Reproduce a bug before fixing it. For an optimization, freeze the baseline,
   inputs, settings, and acceptance gates before editing. Do not change source or
   executables while they are being measured.
4. Implement small, verifiable units. Independent files can be edited in parallel;
   serialize writes to shared state or the same file. Verify each unit before
   continuing with work that depends on it.
5. Review the final diff, behavior, boundaries, and test evidence against the
   original request. Cross-review delegated work. The lead owns the final judgment
   and validation result.
6. Run the checks for the affected scope below. On failure, return to the
   implementation or report the specific blocker. Retain failed results and mark
   checks that the environment could not run as unverified.
7. Update the affected documentation and delivery record, then commit, merge, or
   push within the existing authorization.

With ystack, map these steps to `explore → implement → review → verify`.
Start with `living-spec inspect` to identify which existing docs need updates.
After verification, use `living-spec converge` to describe the final behavior.
Naming changes and local cleanup do not need an architecture decision record
(ADR). Record a separate decision only when meaningful alternatives and enduring
architectural consequences justify it. ystack is not a build dependency;
contributors without it follow the same workflow.

## Select validation

| Change | Required checks |
|---|---|
| Documentation or links | Documentation checks; verify changed commands against their scripts, options, or CI |
| Rust core behavior | Native checks and the affected playback, quality, and boundary tests |
| Decoder, LZW, writer, or disposal | Native checks, independent playback verification, and risk-appropriate [fuzzing](../fuzz/README.md) |
| Compression ratio, search, or performance | Native checks, [paired benchmarks](benchmarking.md), and complete-frame quality verification |
| WASM bindings, resource limits, timing, or build | SDK checks, WASM build, real browser Workers, and native output verification |
| Core logic shared by native and browser builds | Both native and WASM validation |
| Package metadata, dependencies, or distribution files | Affected builds, license checks, and `cargo package --locked` |

Documentation-only changes do not require a full compression benchmark.
Compilation alone does not verify a new failure path or cross-platform behavior.

### Documentation checks

```sh
python3 scripts/check-docs.py
git diff --check
```

The checker covers common inline and reference-style file links in tracked and
unignored new Markdown files. It skips code examples, network links, and
same-page anchors. It does not fetch external pages or execute examples.

### Native checks

```sh
cargo fmt --all -- --check
cargo test --locked --all-features
cargo test --locked --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo clippy --locked --all-targets --no-default-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
cargo build --locked --release --examples --all-features
python3 scripts/smoke-tools.py --binary target/release/examples/lossy_report
```

On Windows, executables have an `.exe` suffix. Set environment variables using
your shell's syntax. When using a custom `CARGO_TARGET_DIR`, adjust the example
executable path too.

Quality CI pins Rust 1.97.1; the test matrix uses stable Rust. Use the pinned
version to reproduce formatting and lint results. On Apple Silicon, select a
native ARM64 toolchain. Do not mix Rosetta and native builds in one performance
comparison. Use a separate target directory for release benchmarks, build before
measuring, and keep compilation and other heavy workloads out of timed runs.

### WASM checks

Install Rust's `wasm32-unknown-unknown` target, `wasm-pack`, and Node.js first.
Current CI uses Rust 1.97.1, wasm-pack 0.13.1, and Node.js 24. See the
[SDK build instructions](../wasm/README.md) for prerequisites and platform details.

```sh
cargo fmt --manifest-path wasm/Cargo.toml -- --check
cargo test --manifest-path wasm/Cargo.toml --locked
cargo clippy --manifest-path wasm/Cargo.toml --locked --all-targets -- -D warnings
./scripts/build-wasm.sh
npm ci --prefix wasm
npx --prefix wasm playwright install chromium
node wasm/tests/browser.mjs
TINYGIF_WASM_RESULTS="$PWD/.validation/wasm-browser/manifest.tsv" \
  cargo test --locked --features judge --test wasm_outputs -- --ignored --nocapture
```

The default browser is Playwright Chromium. To check another browser, install its
runtime, set `TINYGIF_BROWSER=firefox` or `webkit`, and use a separate
`TINYGIF_WASM_OUTPUT` directory. Point `TINYGIF_WASM_RESULTS` at that directory's
`manifest.tsv` when verifying outputs. Do not reuse another browser's manifest.
To use an installed Chrome, set `TINYGIF_BROWSER_CHANNEL=chrome`.

Run the SDK's synchronous API inside the application's module Worker. Each
instance is single-threaded, and the current build does not enable `parallel`.
Multiple Workers can process separate files. Multithreaded WASM compression of a
single file still requires separate implementation and validation. Cancel with
`worker.terminate()` and create a new Worker for the next task. The Tinyto
repository owns the web UI and user interactions.

## Record compression and performance results

Follow the [paired benchmark protocol](benchmarking.md). Do not replace a formal
comparison with one run. Report quality, bytes, CPU time, and wall time separately.
Record inputs, settings, worker count, toolchain, and both revisions. When CPU
timing is unavailable on a platform, record it as missing rather than zero.
Retain failures, fallbacks, and regressions in the summary.

Check canvas size, repeat count, browser-played delays, transparency masks, and
continuous-loop boundaries. Compare displayed pixels for Exact outputs. For
lossy outputs, check scores, complete-frame minima, and the applicable floors.
The SDK returns the original file when it finds no smaller result. This SDK
fallback does not mean the core `encode` API guarantees smaller output on every
recompression.

Browser functionality tests are not competitor performance benchmarks. Playwright
WebKit is not a Safari or iOS device test. Distinguish local passes, actual CI
passes, configured CI checks, and checks that have not run.

## Update documentation and deliver

| Content | Update location |
|---|---|
| Current Rust API, features, and limits | Both READMEs and the relevant Rust API docs |
| Current WASM API, resource limits, and integration | `wasm/README.md` |
| Development, validation, and collaboration | This guide; keep `AGENTS.md` and `CONTRIBUTING.md` as short entry points |
| Reproducible comparison methods | `docs/benchmarking.md` |
| Measured comparison results | `docs/performance.md` and its measurement files |
| Results from one validation or experiment | Dated delivery records; raw artifacts stay in `.validation/` |

Keep the original date, revision, and evidence in historical records. Do not turn
old test counts into current guarantees. Existing records include the
[native validation snapshot](validation.md) and [WASM delivery record](wasm-delivery.md).
When behavior changes, rewrite the current description instead of appending a
contradictory rule.

Write project documentation and commit subjects in English. Maintain existing
translated READMEs and match the user's language in chat. Keep historical records
in their original language unless a task explicitly requests translation.
Describe verified results and actual limitations. Do not present planned features
as implemented. Preserve the project license and third-party notices. Check the
origin, license, and redistribution rights of added external code or assets.

Before merging, check branches, worktrees, the remote, and the current task's
authorization. If another worktree uses main, coordinate or operate in that
worktree instead of changing its ref behind its working tree. Use
`git merge --ff-only` when possible. If branches diverge, inspect the differences;
do not overwrite them with a force-push. Published history rewrites and releases
require separate explicit authorization.

After pushing a merge, confirm that local and remote commits match. Use actual CI
runs as evidence of their results. Only claim Tinyto uses the new version after
updating its dependency pin and completing downstream verification.
