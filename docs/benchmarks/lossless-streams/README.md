# Fair Lossless Stream Compression Benchmark (`tinybrotli`, `tinyzstd`, `tinybzip2`, `tinylzma`)

Direct comparison of `tinyto-engine`'s pure-Rust (`#![forbid(unsafe_code)]`) lossless stream recompressors against official C reference encoders (**both standard default AND maximum compression levels**), replacing earlier misleading comparisons against no-op passthrough. Raw data: [runs.csv](./runs.csv) · Script: [scripts/bench_fair.py](../../../scripts/bench_fair.py).

## Methodology

- **Corpus (4,293,834 B raw, 3 real deterministic files from `tinyto-engine`)**:
  1. `rust_sources_2mb` (`2,000,000 B`): concatenated Rust source files from `crates/`
  2. `docs_manifests_1mb` (`293,834 B`): concatenated Markdown, CSV, TOML, and `Cargo.lock`
  3. `macho_binary_2mb` (`2,000,000 B`): compiled `arm64` Mach-O release binary
- **Fair two-anchor baseline**: Every file is compressed with the official CLI encoder at both its **standard default level** (`brotli -q 6`, `zstd -3`, `bzip2 -6`, `xz -6`) and its **maximum compression level** (`brotli -q 11`, `zstd -19`, `bzip2 -9`, `xz -9`).
- **What `tinyto-engine` runs**: `tinyto::optimize_lossless` recompresses the standard-default stream at `smart` and `archive` efforts.
- **Timing & verification**: 3 trials per entry (median wall time reported, Apple M1 Pro). Every output is decompressed by the **independent official decoder** (`brotli -d`, `zstd -d`, `bzip2 -d`, `xz -d`) and verified SHA-256 identical to the original raw bytes (24/24 passed).

## Aggregate Results (3 Files, 4.29 MB Raw)

| Format | Official Default | Official Max | `tinyto` Effort | `tinyto` Bytes | vs Official Default | vs Official Max | Default Wall | Max Wall | `tinyto` Wall | Verified |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Brotli** | 1,282,277 (`-q 6`) | 1,097,503 (`-q 11`) | `smart` | **1,090,427** | **-14.96%** | **-0.64%** | 0.195 s | 7.307 s | **5.184 s** | 3/3 |
| **Brotli** | 1,282,277 (`-q 6`) | 1,097,503 (`-q 11`) | `archive` | **1,082,610** | **-15.57%** | **-1.36%** | 0.195 s | 7.307 s | 9.397 s | 3/3 |
| **Zstd** | 1,454,406 (`-3`) | 1,180,287 (`-19`) | `smart` | **1,175,243** | **-19.19%** | **-0.43%** | 0.056 s | 1.025 s | 1.077 s | 3/3 |
| **Zstd** | 1,454,406 (`-3`) | 1,180,287 (`-19`) | `archive` | **1,173,295** | **-19.33%** | **-0.59%** | 0.056 s | 1.025 s | 1.329 s | 3/3 |
| **Bzip2** | 1,320,356 (`-6`) | 1,297,227 (`-9`) | `smart` | **1,296,055** | **-1.84%** | **-0.09%** | 0.297 s | 0.278 s | **0.234 s** | 3/3 |
| **Bzip2** | 1,320,356 (`-6`) | 1,297,227 (`-9`) | `archive` | **1,296,013** | **-1.84%** | **-0.09%** | 0.297 s | 0.278 s | **0.257 s** | 3/3 |
| **XZ** | 1,059,036 (`-6`) | 1,059,036 (`-9`) | `smart` | 1,059,036 | 0.00% | 0.00% | 1.054 s | 1.085 s | 0.042 s | 3/3 |
| **XZ** | 1,059,036 (`-6`) | 1,059,036 (`-9`) | `archive` | 1,059,036 | 0.00% | 0.00% | 1.054 s | 1.085 s | 0.046 s | 3/3 |

## Key Takeaways

- **`tinybrotli` beats official `brotli -q 11` on every file at both `Smart` and `Archive`**: `Archive` is **-1.36% smaller** than `brotli -q 11` (`-15.57%` vs `-q 6`), and `Smart` is **-0.64% smaller** while running **1.41x faster** than `brotli -q 11` (`5.18 s` vs `7.31 s`), in 100% safe Rust.
- **`tinyzstd` beats official `zstd -19` on every file at both `Smart` and `Archive`**: `Archive` is **-0.59% smaller** (`-19.33%` vs `zstd -3`), and `Smart` is **-0.43% smaller** at near-identical wall time (`1.08 s` vs `1.03 s`), in 100% safe Rust.
- **`tinybzip2` beats official `bzip2 -9` in both size and speed**: `-0.09%` smaller across all 3 files while running **1.19x faster** (`0.234 s` vs `0.278 s`).
- **`tinylzma` (XZ) fast-paths already-optimal streams**: on `xz -6` inputs (which already match `xz -9` on ≤ 2 MB files), it detects no win and exits in `42–46 ms`.

## Reproduce

```bash
cargo build --release -p tinyto --all-features --example bench_codec
python3 scripts/bench_fair.py streams --trials 3
```
