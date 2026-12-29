# Security Policy

## Reporting a Vulnerability

Compression codecs parse untrusted binary inputs (images, video, audio, archives, and streams). If you discover a crash, panic, infinite loop, out-of-memory bomb, memory safety issue, or data corruption bug:

1. **Do not** open a public GitHub issue with a working exploit or crashing fuzz corpus.
2. Report privately via GitHub Security Advisories or `<security-contact-to-be-configured>`.
3. Include the affected crate name, minimal reproducer input (or hex dump), and target platform/Rust version.

## Scope & Hardening Invariants

- Format crates (`tinyimg-entropy`, `tinypng`, `tinyjpeg`, `tinywebp`, `tinyavif`, `tinyjxl`, `tinytiff`, `tinybmp`, `tinydng`, `tinyjbig2`, `tinybrotli`, `tinybzip2`, `tinyzstd`, `tinylzma`, `tinyimg`) forbid or strictly isolate `unsafe` code (SIMD kernels only).
- Untrusted decoders enforce explicit dimension, pixel, tree-depth, and upfront allocation caps.
