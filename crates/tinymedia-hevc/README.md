# TinyMedia native HEVC

`tinymedia-hevc` provides the Rust encoder used by `tinymedia-native`. The CLI and benchmark builds use the same library. The input is progressive, limited-range SDR 8-bit 4:2:0 Y4M. The output is video-only HEVC in MP4.

```sh
cargo build --locked --release -p tinymedia-hevc
target/release/tinymedia-native input.y4m output.mp4 --qp 28
```

`encoder-cfg.txt` records the build configuration. Cargo applies those flags to this package. Profile-guided optimization data belongs to the specific executable that produced it. Record compiler and optimization flags with benchmark results.

`--reference-budget` enables per-encode quantization budgets for reference pictures in the hierarchical B-frame path (`R108_HIERARCHY=1`). `R433_DISTANT_B=1` enables long-range motion candidates for reference pictures. Library callers can use `encode_reordered_with_options` to set the anchor interval, reference-frame budget, scaled luma preview and terminal disposable B quantization per encode. The CLI accepts the existing profile settings for these options.

`ReorderedOptions::anchor_groups` accepts a sequence of frame counts and anchor QP offsets for each keyframe interval. A nonempty plan enables hierarchical B frames. It overrides the replay settings for group spans and anchor QP offsets. With `R108_GROUP=16`, the CLI argument `--anchor-groups 8,8:1,7` adds one QP step to the second anchor. After the plan ends, the encoder uses the configured anchor interval and normal QP.

The current research policies use process-wide environment settings, some initialized on first use. Benchmark runs use a separate process per configuration. A profile that refers to an external frame or block map is suitable for replay of its original input. Generalized policies must compute their decisions from the input and encoder state.

Quantization group experiments can use `R136_QGROUPS=8,1,160,0,8` for 8×8 groups on disposable B pictures. The optional final value selects 8×8 or 16×16 groups. Existing profiles with four values or fewer use 16×16 groups.

`ReorderedOptions::reference_chroma_budget` samples Cb and Cr independently for short, nonterminal anchors that use two different past references. Anchors with extra luma precision apply only the better single-plane offer when both qualify. The CLI enables the budget with `R453_REFERENCE_CHROMA=1`. Explicit chroma offsets in a replay profile take precedence.

