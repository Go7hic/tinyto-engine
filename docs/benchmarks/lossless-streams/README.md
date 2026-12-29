# Fair Lossless Stream Compression Benchmark (`tinybrotli`, `tinyzstd`, `tinybzip2`, `tinylzma`)

Direct comparison of `tinyto-engine`'s pure-Rust (`#![forbid(unsafe_code)]`) lossless stream recompressors against official C reference encoders (**both standard default AND maximum compression levels**), replacing earlier misleading comparisons against no-op passthrough. Raw data: [runs.csv](./runs.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## Methodology

- **Corpus (4,250,946 B raw, 3 real deterministic files from `tinyto-engine`)**:
  1. `rust_sources_2mb` (`2,000,000 B`): concatenated Rust source files from `crates/`
  2. `docs_manifests_1mb` (`250,946 B`): concatenated Markdown, CSV, TOML, and `Cargo.lock`
  3. `macho_binary_2mb` (`2,000,000 B`): compiled `arm64` Mach-O release binary
- **Fair two-anchor baseline**: Every file is compressed with the official CLI encoder at both its **standard default level** (`brotli -q 6`, `zstd -3`, `bzip2 -6`, `xz -6`) and its **maximum compression level** (`brotli -q 11`, `zstd -19`, `bzip2 -9`, `xz -9`).
- **What `tinyto-engine` runs**: `tinyto::optimize_lossless` recompresses the standard-default stream at `smart` and `archive` efforts.
- **Timing & verification**: 3 trials per entry (median wall time reported, Apple M1 Pro). Every output is decompressed by the **independent official decoder** (`brotli -d`, `zstd -d`, `bzip2 -d`, `xz -d`) and verified SHA-256 identical to the original raw bytes (24/24 passed).

## Aggregate Results (3 Files, 4.25 MB Raw)

| Format | Official Default | Official Max | `tinyto` Effort | `tinyto` Bytes | vs Official Default | vs Official Max | Default Wall | Max Wall | `tinyto` Wall | Verified |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Brotli** | 1,280,839 (`-q 6`) | 1,094,127 (`-q 11`) | `smart` | 1,246,183 | **-2.71%** | +13.90% | 0.201 s | 7.847 s | 0.496 s | 3/3 |
| **Brotli** | 1,280,839 (`-q 6`) | 1,094,127 (`-q 11`) | `archive` | 1,237,342 | **-3.40%** | +13.09% | 0.201 s | 7.847 s | 0.809 s | 3/3 |
| **Zstd** | 1,453,380 (`-3`) | 1,178,354 (`-19`) | `smart` | 1,297,258 | **-10.74%** | +10.09% | 0.069 s | 1.277 s | 0.230 s | 3/3 |
| **Zstd** | 1,453,380 (`-3`) | 1,178,354 (`-19`) | `archive` | 1,286,655 | **-11.47%** | +9.19% | 0.069 s | 1.277 s | 0.242 s | 3/3 |
| **Bzip2** | 1,319,506 (`-6`) | 1,293,347 (`-9`) | `smart` | **1,291,990** | **-2.09%** | **-0.10%** | 0.297 s | 0.300 s | **0.250 s** | 3/3 |
| **Bzip2** | 1,319,506 (`-6`) | 1,293,347 (`-9`) | `archive` | **1,291,931** | **-2.09%** | **-0.11%** | 0.297 s | 0.300 s | **0.253 s** | 3/3 |
| **XZ** | 1,055,732 (`-6`) | 1,055,732 (`-9`) | `smart` | 1,055,732 | 0.00% | 0.00% | 1.079 s | 1.213 s | 0.028 s | 3/3 |
| **XZ** | 1,055,732 (`-6`) | 1,055,732 (`-9`) | `archive` | 1,055,732 | 0.00% | 0.00% | 1.079 s | 1.213 s | 0.033 s | 3/3 |

## Key Takeaways

- **`tinybzip2` beats `bzip2 -9` in both size and speed**: `-0.11%` smaller than official `bzip2 -9` across all 3 files while running **1.19x faster** (`0.253 s` vs `0.300 s`), in 100% safe Rust.
- **`tinyzstd` delivers strong recompression speed/ratio balance**: cuts standard `zstd -3` streams by **-10.7% to -11.5%** in `0.24 s` (**5.3x faster** than `zstd -19`), staying within `+9.2%` of `zstd -19`.
- **`tinybrotli` trades max ratio for speed**: trims `-2.7%` to `-3.4%` off `brotli -q 6` at **9.7x–15.8x the speed** of `brotli -q 11`, while trailing `brotli -q 11` by `+13.1%` in size.
- **`tinylzma` (XZ) fast-paths already-optimal streams**: on `xz -6` inputs (which already match `xz -9` on ≤ 2 MB files), it detects no win and exits in `28–33 ms` without wasting CPU.

## Reproduce

```bash
cargo build --release -p tinyto --all-features --example bench_codec
python3 scripts/bench_fair.py streams --trials 3
```
