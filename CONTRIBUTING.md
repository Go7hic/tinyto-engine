# Contributing to tinyto-engine

Thank you for contributing to `tinyto-engine`.

## Contributor License Agreement

Because `tinyto-engine` is dual-licensed under **AGPL-3.0-only** and a **Commercial License**, all external contributions require agreement to [CLA.md](./CLA.md).

## Development Checks

Before opening a pull request, run:

```bash
cargo test --release --workspace
cargo test --release -p tinyto --all-features
python3 scripts/check-licenses.py
```

## Dependency Policy

- Do not add third-party GPL, LGPL, AGPL, SSPL, or unlicensed dependencies.
- Keep format crates minimal and prefer pure Rust (`#![forbid(unsafe_code)]` where applicable; isolate any SIMD kernels cleanly).
- Every untrusted input parser must bound dimensions, pixel counts, Huffman/LZ trees, and upfront allocations before allocating buffers.
