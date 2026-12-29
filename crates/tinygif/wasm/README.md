# tinygif WASM SDK

A single-threaded browser WebAssembly library without a web UI. Exact and lossy
compression use the tinygif core synchronously inside a Web Worker. No
SharedArrayBuffer, COOP/COEP headers, or thread-pool initialization is required.
Keep long-running compression off the page's main thread.

The core's Normal/Max lossy search may spend up to six extra probes on a
selected-error diffusion candidate with an independent lambda fit, retaining
the original winner unless the candidate is smaller and passes quality checks.
These probes run serially in this SDK. Native parallel timing does not predict
browser latency; see the [experiment record](../docs/compensated-search-20261110.md).

## License

The SDK is dual-licensed under **AGPL-3.0-only** and a **Commercial License** (see `../../../LICENSE-DUAL.md`). The built package
includes `LICENSE` and `THIRD_PARTY_NOTICES.md`.

## Build

Install Rust's `wasm32-unknown-unknown` target and `wasm-pack`. From the repository
root, run:

```sh
rustup target add wasm32-unknown-unknown
./scripts/build-wasm.sh
```

Local Apple Silicon validation used `RUSTUP_TOOLCHAIN=1.97.1-aarch64-apple-darwin`.
The `wasm/pkg/` directory contains the ES module, WASM binary, TypeScript
declarations, and license notices. Copy the directory into the Tinyto web project
and serve it over HTTP(S), preserving relative file locations. Its
`private: true` package flag prevents accidental npm publication.

## API

```ts
import init, { compressExact, compressLossy, getLimits } from './pkg/tinygif_wasm.js';
await init();
const limits = getLimits();
// Check input.byteLength <= limits.maxInputBytes before copying input into WASM.
const result = compressExact(input);       // input: Uint8Array
const lossy = compressLossy(input, 75);    // Target 0..100, not a quality percentage.
```

Results are plain JS objects. Their `bytes` field is an independent `Uint8Array`;
there is no WASM class to free manually. The `mode` field identifies the selected
output: `exact`, `lossy`, or `original`. An Exact result can win a lossy request.
Outputs never exceed the input size. If no smaller passing result is found, the
SDK returns the original bytes. Original-file fallback also retains its metadata;
re-encoding omits optional metadata such as comments by default.

Other fields are `inputBytes`, `outputBytes`, `width`, `height`, `frames` (source
frame count), `target`, `meanScore`, and `worstScore`. Scores are `null` for Exact
and original-file results. If either canvas dimension is below 8 pixels, a lossy
request uses the Exact path because the canvas is too small for the judge.

Recoverable input, budget, and encoding errors throw a `TinygifError` with `code`
and `message`. Codes are `INPUT_TOO_LARGE`, `INVALID_TARGET`, `DECODE_FAILED`,
`MEMORY_LIMIT`, and `ENCODE_FAILED`. A future core output mode that the bindings
do not recognize throws `UNSUPPORTED_MODE`.

Current limits are 20 MiB of input, a 64 MiB decode budget, 500 frames, and a
384 MiB estimated compression budget. The build script caps WASM linear memory
at 512 MiB. Estimates are not measured peak-memory guarantees. The browser also
holds input, output, and runtime state. Terminate and recreate the Worker after
resource exhaustion.

## Worker integration

```js
// worker.js belongs to the web application and runs off the page's main thread.
import init, { compressExact, compressLossy, getLimits } from './pkg/tinygif_wasm.js';
const ready = init();
self.onmessage = async ({ data }) => {
  try {
    await ready;
    if (!(data.bytes instanceof Uint8Array)) throw new Error('Expected Uint8Array');
    if (data.bytes.byteLength > getLimits().maxInputBytes) throw new Error('Input too large');
    const result = data.mode === 'exact'
      ? compressExact(data.bytes)
      : compressLossy(data.bytes, data.target ?? 75);
    self.postMessage({ id: data.id, result }, [result.bytes.buffer]);
  } catch (error) {
    self.postMessage({ id: data.id, error: { code: error.code, message: error.message } });
  }
};
```

Create it on the main thread with
`new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`.
You can transfer the input ArrayBuffer. The API is synchronous, so a busy Worker
cannot process a cancellation message. Cancel with `worker.terminate()` and
create a new Worker for the next task. Call `init()` once per Worker and reuse
the instance for subsequent tasks.

## Verification

See the [development guide](../docs/development.md) for checks spanning the core
and SDK. Root Rust checks do not automatically cover the separate `wasm/`
workspace.

The browser tests start a temporary local HTTP server without a product UI.
A real module Worker processes the 11 bundled GIFs in Exact mode and at T75 and
T88. Tests also check error codes, output size, main-thread responsiveness,
cancellation and restart, and independent output buffers.

```sh
npm ci --prefix wasm
npx --prefix wasm playwright install chromium
node wasm/tests/browser.mjs
TINYGIF_WASM_RESULTS="$PWD/.validation/wasm-browser/manifest.tsv" \
  cargo test --features judge --test wasm_outputs -- --ignored --nocapture
cargo test --manifest-path wasm/Cargo.toml --locked
```

Native output verification uses an independent compositor to check timing and
transparency masks over three continuous cycles. Exact outputs are compared
pixel by pixel. Lossy outputs also pass the native judge's sampled scores and
complete-frame minimum. Original-file outputs are checked for byte equality,
including the known interlaced row-boundary issue in the independent decoder.

Set `TINYGIF_BROWSER=firefox` or `webkit` to test another installed Playwright
browser. Set `TINYGIF_BROWSER_CHANNEL=chrome` to use an installed Chrome. CI is
configured for Chromium, Firefox, and WebKit. See the
[delivery record](../docs/wasm-delivery.md) for actual local results.
