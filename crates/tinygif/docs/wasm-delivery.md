# WASM library delivery

Date: 2026-11-09.

## Scope

This delivery provides the WASM library and tests, without a webpage UI or changes
to Tinyto. Applications import `wasm/pkg/tinygif_wasm.js` and execute synchronous
compression in their own module Worker. See the [SDK guide](../wasm/README.md)
for integration and build instructions.

- `compressExact(Uint8Array)`: lossless compression.
- `compressLossy(Uint8Array, target)`: perceptual compression; Exact can also win.
- `getLimits()`: input, decode, frame-count and compression budgets.
- Results are plain objects with independent output buffers; no smaller result
  returns the original file.
- Limits: 20 MiB input, 500 frames, 64 MiB decode budget and 384 MiB estimated
  compression budget. The build caps non-shared WASM linear memory at 512 MiB.
- Cancel by terminating the Worker; create another Worker for subsequent work.

The core adds platform timing adaptation only: native uses `std::time::Instant`,
browsers use `web-time::Instant`. The SDK enables `judge` without `parallel`;
there is no thread-pool initialization or COOP/COEP requirement.

## Local validation

Native ARM64 Rust 1.97.1 produced a release `.wasm` of 882,619 bytes, about
862 KiB, before HTTP compression.

Real Chrome 156.0.8078.81 module Workers completed 11 inputs × three settings
(Exact, T75, T88): 33 compressions, selecting nine Exact, 18 lossy and six original
outputs. Every result was no larger than its input.

Playwright WebKit 26.5 completed the same 33 compressions and native rechecks.
Corresponding outputs were byte-identical across browsers. All 66 compressions
and 18 expected error-check groups passed. This tests Playwright WebKit, not the
Safari application or an iOS device.

Native checks of the browser artifacts included:

- Independent composition of three continuous cycles, comparing every displayed
  pixel for reencoded Exact output.
- Canvas, repeat, played delays and transparency masks for lossy output; native
  judging of mean/worst sampled scores and all-frame target-minus-ten minima.
- Exact byte equality for original fallbacks, including the known interlaced-row
  boundary issue in `gif::read_next_frame`.

Additional checks covered nine error-input groups, 1×1 lossy fallback, Worker
reuse, independent result buffers, main-thread responsiveness during compression,
and Worker termination/recreation. The test server omitted cross-origin isolation
headers; WASM memory was unshared and the binary memory cap was parsed and checked.

Native all-feature tests: 284 passed, two ignored. No-default-feature tests:
241 passed, one ignored. SDK tests: two passed. Ignored tests include opt-in browser
artifact verification, which was separately executed and passed. All-feature,
minimal and SDK Clippy passed; both crates passed rustfmt. Core compilation for
WASM without features also passed.

Raw artifacts and logs remain in `.validation/browser-20261109/`, outside Git.
This was not a competitor performance benchmark and did not update existing rankings.

## Compatibility boundaries

The local Playwright Firefox 151 browser stalled at startup before loading the
test page. Its logs included `sandbox_extension_issue_file_to_process` and
`RenderCompositorSWGL failed mapping default framebuffer`. The process was
terminated and is not counted as a pass.

CI was configured for Chromium, Firefox and WebKit Workers plus native output
verification. Configuration does not establish a successful GitHub Actions run.
