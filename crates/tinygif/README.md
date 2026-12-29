# tinygif

[中文说明](README.zh-CN.md)

A Rust GIF compression engine with exact playback preservation and perceptual
quality targets. It includes its own palette planner, LZW encoder, disposal
planning and GIF writer.

## Use from Git

The crate is not published on crates.io yet. Add this Git dependency:

```toml
[dependencies]
tinygif = { git = "https://github.com/Go7hic/tinygif.git", features = ["judge", "parallel"] }
```

Preserve displayed pixels and timing:

```rust,no_run
use tinygif::{Animation, DecodeLimits, Fidelity, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::fs::read("input.gif")?;
    let source = Animation::decode(&input, DecodeLimits::default())?;
    let output = tinygif::encode(&source, &Options::new(Fidelity::Exact))?;
    std::fs::write("output.gif", output.bytes)?;
    Ok(())
}
```

For perceptual compression, replace `Fidelity::Exact` with
`Fidelity::perceptual(75.0)`. This requires the `judge` feature. The search also
considers an exact encode and returns the smallest passing output it finds.
It does not guarantee a globally optimal GIF or that every output is smaller
than the original. Keep the original when recompression provides no benefit.

For large opaque animations with sparse edits, perceptual search shares a
16×16 change map across probes. Each probe also checks pending repairs from
its own reconstructed canvas. Fast reuses the animation-wide row spans without
building a map when those spans cover at most one quarter of the canvas.
For decoded GIFs on this path, each probe also limits the scan to the current
drawing, previous disposal, neighbouring weights and any pending repairs.
This skips redundant pixel classification while preserving the palette search,
frame timing and quality checks.

Normal and Max effort may additionally fit a selected-error diffusion candidate
on its own lambda curve, using at most six extra probes after ordinary search.
The existing winner is retained unless this candidate is smaller and passes the
same judge. This trades additional CPU time for compression ratio; Fast effort
does not run this candidate. See the [measured tradeoff](docs/compensated-search-20261110.md).

`Fidelity::Judged` accepts a caller-provided byte judge. `Outcome::verdict`
reports the selected candidate's verdict; an unreachable quality or byte cap
returns `Error::NotReached`.

## Features and controls

For browser use, the [WASM SDK](wasm/README.md) exposes `compressExact`,
`compressLossy` and `getLimits` as ES module functions with TypeScript declarations.
Build it with `./scripts/build-wasm.sh` and call it in a single module Web Worker.
It needs no shared memory or cross-origin isolation headers. This repository
provides the library and browser tests; the consuming application owns its UI.

No features are enabled by default.

| Feature | Behavior |
|---|---|
| `judge` | Built-in SSIMULACRA2 judge for perceptual targets; includes Rayon |
| `parallel` | Schedule independent analysis and search work with Rayon |

`Animation::builder` accepts displayed RGBA frames. `Options` controls effort,
compatibility, output-byte and memory limits, carried extension blocks and
cancellation. `memory_estimate` estimates peak engine allocations for a source
shape. Custom judges can report retained memory with `Judge::extra_memory_bytes`.
The built-in judge caches at most eight references within a 64 MiB bound included
in the estimate. For repeated evaluations, `Ssimulacra2Judge::with_floor_cache(true)`
opts into another 8 MiB of floor results with exact pixel checks. This cache is off
by default because ordinary searches did not show a reliable wall-time improvement.
Use the configured judge through `Fidelity::Judged`; its reported memory includes
both budgets. An estimate is not a measured process-RSS guarantee.

The encoder checks canvas size, repeat count, played timing, transparency and
continuous-loop playback. Decoded inputs retain their original compressed packets as an Exact fallback;
these bytes count towards decode limits and the memory estimate. The fallback
rebuilds requested metadata rather than retaining unrequested input extensions.
Exact output is not canonical: visually identical inputs with different source
encodings can produce different bytes. Verified original LZW packets are retained
when rebuilding requested metadata makes them the smallest candidate found.

Exact encoding can reject raw frames whose colors
cannot be represented in GIF. Loop extensions after image data return
`Error::Unsupported(Unsupported::LoopExtensionAfterImage)` because readers
disagree on their effect; keep the original input on that error.

`gif` decodes the container and input LZW. Rayon and SSIMULACRA2 are optional.
The independent zengif compositor is a development dependency used by tests.

## Build and test

See the [development workflow](docs/development.md) for scope-based checks,
the separate WASM workspace, documentation updates, and delivery steps.

```sh
cargo test --all-features
cargo test --no-default-features
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --all -- --check
cargo run --release --example exact_report
cargo run --release --features judge,parallel --example lossy_report -- run 75 tests/fixtures/scene-block.gif
```

Tests bundle synthetic GIFs, an independent compositor and byte-level writer,
random animation checks and a separate zengif decoder. `TINYGIF_EXTRA_GIFS`
adds fixture directories to the Exact oracle tests using the platform path-list
separator. No Tinyto checkout is required. CI exercises Linux, macOS and Windows;
see the actual workflow results for platform verification.

See [fixture provenance](tests/fixtures/README.md),
[benchmark results](docs/performance.md), [contributing](CONTRIBUTING.md),
[paired benchmarks](docs/benchmarking.md), [fuzzing](fuzz/README.md),
the [audit follow-up](docs/audit-followup.md),
[palette optimization measurements](docs/palette-optimization.md), and
[search, temporal and parsing experiments](docs/search-temporal-optimization.md).

## License

Copyright (c) 2026 Go7hic and tinygif contributors.

tinygif is dual-licensed under **AGPL-3.0-only** and a **Commercial License**.
See the repository root [LICENSE](../../LICENSE) and [LICENSE-DUAL.md](../../LICENSE-DUAL.md).
See [LICENSE](LICENSE) for the full terms.
Third-party metric components retain the notices in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
