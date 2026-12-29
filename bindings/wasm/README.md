# tinyto-wasm

Modular browser / WASI WebAssembly SDK for Tinyto. Select only the formats you need at build time so your `.wasm` bundle stays minimal:

```bash
# Single format (e.g. WebP only)
wasm-pack build bindings/wasm --release --target web -- --no-default-features --features webp

# Multi-format bundle (JPEG + WebP + Zstd)
wasm-pack build bindings/wasm --release --target web -- --no-default-features --features jpeg,webp,zstd
```

For GIF perceptual SSIMULACRA2 search in a Web Worker, see the dedicated [tinygif WASM SDK](../../crates/tinygif/wasm/README.md).
