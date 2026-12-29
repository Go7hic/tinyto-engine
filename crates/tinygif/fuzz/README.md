# Fuzzing

Install cargo-fuzz and a nightly Rust toolchain, then run from the repository root:

```sh
cargo install cargo-fuzz --locked
cargo +nightly fuzz run decode -- -max_total_time=30 -max_len=4096
cargo +nightly fuzz run roundtrip -- -max_total_time=30 -max_len=4096
```

`decode` exercises container scanning, interlacing, clipping, source-packet
retention and decoded-memory limits. `roundtrip` also exercises Exact encoding,
metadata reconstruction and both compatibility tiers on bounded small canvases.
The encoder's own output validation remains enabled. This is not an independent
playback oracle; the ordinary integration tests provide that separate check.

Limits bound source memory, frame count and roundtrip canvas area. Short CI runs
are smoke checks, not evidence of exhaustive fuzz coverage. Crash inputs belong
in `fuzz/artifacts`; reduce and review them before adding a synthetic regression
fixture to the main tests. Generated corpora and build products are not committed.
