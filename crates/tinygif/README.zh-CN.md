# tinygif

[English](README.md)

tinygif 是一个 Rust GIF 压缩引擎，包含自主实现的调色板规划、LZW 编码、帧处置规划与 GIF 写入器，支持无损播放保真和感知质量目标两种压缩方式。

## 使用

目前尚未发布到 crates.io，可以通过 Git 引用：

```toml
[dependencies]
tinygif = { git = "https://github.com/Go7hic/tinygif.git", features = ["judge", "parallel"] }
```

```rust,no_run
use tinygif::{Animation, DecodeLimits, Fidelity, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::fs::read("input.gif")?;
    let source = Animation::decode(&input, DecodeLimits::default())?;
    let options = Options::new(Fidelity::perceptual(75.0));
    let output = tinygif::encode(&source, &options)?;
    std::fs::write("output.gif", output.bytes)?;
    Ok(())
}
```

改用 `Fidelity::Exact` 可保持显示像素及播放时间一致。感知压缩需要启用 `judge`；默认不启用任何功能，`parallel` 用于并行分析和搜索。搜索会选择找到的合格结果中体积最小的一个，不保证数学意义上的最优解，也不保证每次重压缩都会变小，无收益时应保留原文件。

引擎不依赖 Tinyto 应用。`gif` 用于解码，Rayon 和 SSIMULACRA2 为可选依赖，zengif 仅作为开发测试中的独立对照解码器。

对于只有局部变化的大型不透明动画，感知压缩会在多次试编码之间共享 16×16 的逐帧变化区域图。每次试编码还会检查各自重建画布中待修复的区域，减少重复的像素分类计算。当整段动画中各行的变化范围合计不超过画布的四分之一时，Fast 档会直接复用这些范围，省去逐帧建图的开销。对于解码得到的 GIF，Fast 还会结合当前帧的绘制区域、上一帧的处置范围、相邻像素权重和待修复区域进一步缩小扫描范围。调色板搜索、播放时序与画质检查保持不变。

Normal 和 Max 努力档位还可能在原搜索结束后，使用最多六个额外探针，为实际
编码误差补偿独立拟合 λ。原赢家保留，只有更小且通过同一质量评判的候选
才能替换它。这会增加 CPU 工作量；Fast 不运行此候选。详见
[实测收益与代价](docs/compensated-search-20261110.md)。

Exact 输出并非 canonical。视觉内容相同而源编码方式不同的输入，可能产生
不同字节；原始 LZW 图像包经验证且比重编码候选更小时，会在重建指定元数据
后保留。这不表示引擎已经证明输入在全局上最优。

重复评判时，可通过 `Ssimulacra2Judge::new(&source, target)?.with_floor_cache(true)`
启用最多 8 MiB 的 floor 缓存，并以 `Fidelity::Judged(&judge)` 使用。
命中会核对完整显示像素，锁忙时直接正常计算。该缓存默认关闭，普通搜索的
配对测量尚未显示可靠的墙钟时间收益；启用后的预算由 judge 的内存报告计入。

最新优化、保留与撤回的实测结果见[全局表优化交付记录](docs/palette-optimization.md)，前一轮结果见[审核接续记录](docs/audit-followup.md)。

## 验证与性能

开发、按改动范围选择验证、文档同步和交付步骤见
[开发指南](docs/development.md)。

浏览器调用见 [WASM SDK](wasm/README.md)。在根目录执行
`./scripts/build-wasm.sh`，生成带 TypeScript 声明的 ES 模块和 WASM。
提供 `compressExact`、`compressLossy`、`getLimits`，在单个 module Worker
中调用，无需共享内存或 COOP/COEP。这里仅提供库与浏览器测试，网页 UI
由使用方工程实现。

```sh
cargo test --all-features
cargo test --no-default-features
cargo run --release --example exact_report
```

测试素材均随项目提供，无需其他仓库。性能背景见[当前版对比数据](docs/performance.md)：2026-11-08 的 225 个单元中，文件体积 215 胜、10 平、0 负；本轮总墙钟比原候选池多约 21.8%，CPU 时间少约 21.5%。

## 许可证

Copyright (c) 2026 Go7hic and tinygif contributors.

项目采用 **AGPL-3.0-only + 商业双授权**。完整条款见根目录 [LICENSE](../../LICENSE) 与 [LICENSE-DUAL.md](../../LICENSE-DUAL.md)。第三方评测组件保留各自原始声明，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
