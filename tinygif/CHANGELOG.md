# Changelog

## Unreleased

- Add a single-threaded browser WASM SDK for Exact and perceptual compression,
  browser-safe timing, typed JS results/errors, bounded resources and real Worker
  tests with native playback and quality verification. No webpage UI is included.

- Dual-licensed under AGPL-3.0-only and Commercial License (see root LICENSE-DUAL.md).

- Probe large frames for narrower local palettes instead of excluding streams
  above 8 KiB; retain source timing and repeat metadata in all compatibility tiers.
- Add an opt-in, bounded judge floor cache with exact pixel keys and nonblocking
  contention handling; ordinary searches keep the existing uncached default.
- Omit a default still-frame control even when carrying metadata, and reuse
  complete-frame benchmark validation only after exact output-byte equality.
- Document source-dependent Exact outputs; archive a bounded Clear-cost trial
  that did not reduce bytes on the measured corpora.

- Try bounded two-code lookahead on fixed index planes after dictionary saturation,
  retaining the greedy candidate and compatibility-specific reset policies.

- Add frozen paired benchmarks, complete-frame validation commands, a historical
  corpus manifest and bounded decode/roundtrip fuzz targets with CI smoke runs.

- Remove unused final transparent slots after disposal pricing, preserving LZW
  phrase boundaries while narrowing code widths and eligible color tables.

- Compare Exact planning and source replay, with a verified original-packet
  fallback that preserves requested metadata and includes its retained memory.

## 0.1.0 — initial standalone engine

- Extract the GIF engine into an independent Rust crate.
- Exact playback preservation and perceptual rate-distortion search.
- Optional built-in SSIMULACRA2 judge and Rayon scheduling.
- Bundled synthetic tests and independent playback checks.
