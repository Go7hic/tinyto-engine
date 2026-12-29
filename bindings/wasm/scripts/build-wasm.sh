#!/usr/bin/env bash
# Build the modular browser WebAssembly SDK for Tinyto (PNG, JPEG, WebP, AVIF, JXL, BMP, Brotli, Zstd).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
mkdir -p "$CARGO_TARGET_DIR"
CARGO_TARGET_DIR="$(cd -- "$CARGO_TARGET_DIR" && pwd)"
export CARGO_TARGET_DIR
cd "$ROOT"
wasm-pack build . --target web --release --out-dir pkg --out-name tinyto_wasm \
  -- --no-default-features --features apng,jpeg,webp,avif,jxl,bmp,brotli,zstd
