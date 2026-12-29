# Standalone validation, 2026-11-08

This is a dated validation snapshot, not the current development checklist.
For current commands, see [the development workflow](development.md).
The later [WASM delivery record](wasm-delivery.md) covers browser validation.

This repository was validated in a fresh native ARM64 release target directory,
without a Tinyto checkout or external GIF inputs in its test paths. Toolchain:
Rust 1.97.1, aarch64-apple-darwin; eight Rayon workers.

| Check | Result |
|---|---|
| All features | 262 passed, one opt-in test ignored |
| No default features | 228 passed, one opt-in test ignored |
| Strict Clippy, both configurations and all targets | Passed |
| Formatting | Passed |
| API documentation, all features, warnings denied | Passed |
| Exact example with bundled fixtures | Passed |
| Perceptual example at target 75 on scene-block | Passed |
| Cargo package extraction and all-feature build | Passed |
| All eleven bundled fixture checksums | Passed |
| Local Markdown links | Passed |

The package's Rust source, tests, examples and license were compared with this
checkout after extraction. CI separately runs both feature configurations on
Linux, macOS and Windows; its actual results are recorded by GitHub Actions.
No cross-platform success is inferred solely from this local macOS run.

The quality job pins Rust 1.97.1 to reproduce the locally checked lint and
format policy. The test matrix tracks current stable Rust. The first stable
quality run used Rust 1.99 and rejected existing fixed-size `chunks_exact` calls
under its new style lint; no encoder changes or lint allowances were introduced
to resolve that toolchain-policy mismatch.

Reproduce the core checks with:

```sh
cargo test --locked --all-features --release
cargo test --locked --no-default-features --release
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo fmt --all -- --check
cargo doc --locked --all-features --no-deps
cargo package --locked
```

The historical application benchmark is documented separately in
[performance.md](performance.md). No new full legacy-encoder timing sweep is
claimed as part of this repository extraction.
