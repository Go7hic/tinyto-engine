# tinyto-engine Benchmarks

Latest verified benchmark reports for the native Rust engines in `tinyto-engine` (tested on Apple M1 Pro, macOS, Rust 1.97.1).

## Latest Reports

| Report | Scope | Highlights |
|---|---|---|
| [HEVC 1-10 Speed Ladder](./hevc-speed-ladder/README.md) | `tinymedia-hevc` speed 1..10 & Pareto frontier (2026-12-29) | Speed 6 default: `8.045 MB` (`+1.83%` vs VideoToolbox), VMAF `93.997`, `-26.0%` CPU instructions vs Speed 5; Speed 7: `36.99 s` quiet wall; Speed 9: `24.27 s` (faster than VideoToolbox) |
| [HEVC Metal GPU Hybrid Acceleration](./hevc-metal-gpu/README.md) | Apple Silicon Metal GPU SSIMULACRA2 + ME (2026-12-28) | 6-scale SSIMULACRA2 `4.0x-6.2x` faster on Metal GPU (delta `0.002-0.010`), peak RSS `-13.5%` to `-19.7%`, deterministic byte-identical MP4 output |
| [HEVC vs VideoToolbox Deep Dive](./hevc-vs-videotoolbox/README.md) | 3 real clips (805 frames, 720p + vertical 720p + 1080p, 2026-12-25) | `7.383 MB` (`-6.55%` vs VideoToolbox), VMAF `93.994`, HEVC Level 4.1, bit-exact audio PCM, 4-round deterministic SHA-256 |
| [Multi-Format Overview](./multi-format-overview.md) | 289 comparable combinations across images, animation, video, audio, documents, and archives | Total `-3.90%` (`-5.68 MB`) vs legacy open-source/system baseline; archives `-4.52%`, images/animation `-11.71%`, lossless pass rate 100% |
