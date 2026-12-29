//! Rust HEVC (H.265) video encoder with content-adaptive closed-loop SSIMULACRA2
//! rate control (with optional Apple Metal GPU acceleration on macOS), display rotation,
//! CICP colour metadata, and ISO-BMFF audio passthrough.

pub use tinymedia_hevc::{
    analyze_frames, auto_chroma_qp_offset, auto_idr_qp_offset, choose_initial_params,
    encode_auto, encode_auto_path, encode_auto_stream, encode_reordered,
    encode_reordered_with_budget, encode_reordered_with_options, extract_source_media,
    inspect_source_timing, preset, rate_control, AnchorGroup, AudioTrack, ColorRange, ColorSpace,
    ContainerMetadata, ContentClass, ContentProfile, ContentStats, EditListEntry, EncodeConfig,
    EncodeError, EncodeReport, Encoder, GroupQuantization, Preset, QualityStats,
    ReferenceBudgetModel, ReorderedOptions, Rotation, SourceTiming, Transfer, VideoInfo,
    VideoSettings, WriteError,
};
