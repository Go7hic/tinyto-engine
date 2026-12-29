//! Content-adaptive parameter selection and closed-loop quality / bitrate control.

use std::{
    io::{BufRead, BufReader, Cursor, Seek, Write},
    time::Instant,
};

use crate::{
    ContainerMetadata, EncodeConfig, EncodeError, Preset, QualityStats, ReorderedOptions,
    Rotation, VideoInfo, VideoSettings,
    media::{
        extract_source_media,
        y4m::{
            PassAbortPolicy, PassOutcome, PrefixedY4mRead, TempMediaSpool,
            parse_y4m_header_and_prefix, write_y4m_buffer,
        },
    },
    preset::{auto_chroma_qp_offset, auto_idr_qp_offset},
};

mod pass_buffer;
use pass_buffer::PassBuffer;

/// Bounded number of leading frames buffered for content classification.
/// Covers short clips (<= 24 frames) identically while capping RAM on long clips.
const ANALYZE_WINDOW_FRAMES: usize = 24;

/// Coarse content classification derived from source raster statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentClass {
    /// Static/scrolling desktop or UI capture with heavy exact block reuse.
    ScreenRecording,
    /// Continuous natural / camera footage.
    CameraVideo,
}

impl ContentClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ScreenRecording => "screen-recording",
            Self::CameraVideo => "camera-video",
        }
    }
}

/// Physical scene profile derived strictly from raster statistics (no clip names or frame counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentProfile {
    /// Mostly repeated blocks with flat fills or crisp, isolated edges.
    ScreenRecording,
    /// Smooth bokeh / shallow depth-of-field low-motion footage (`smooth64_ratio >= 0.65 && temporal_sad < 2.2`).
    SmoothBokeh,
    /// Dense high-frequency natural texture (`spatial_gradient >= 7.0`).
    HighTexture,
    /// General natural / indoor camera footage.
    StandardCamera,
}

impl ContentProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ScreenRecording => "screen-recording",
            Self::SmoothBokeh => "smooth-bokeh",
            Self::HighTexture => "high-texture",
            Self::StandardCamera => "standard-camera",
        }
    }
}

/// Fast raster statistics sampled across a video clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContentStats {
    pub content_class: ContentClass,
    pub content_profile: ContentProfile,
    /// Fraction of sampled 16x16 luma blocks whose sampled rows match exactly.
    pub repeat_ratio: f64,
    /// Mean spatial luma gradient magnitude (|dx| + |dy|) per sampled pixel.
    pub spatial_gradient: f64,
    /// Fraction of 64x64 luma blocks with low mean spatial gradient (< 6.0), indicating smooth bokeh/flat backgrounds.
    pub smooth64_ratio: f64,
    /// Mean temporal luma absolute difference per sampled pixel.
    pub temporal_sad: f64,
}

/// Complete telemetry report returned by [`encode_auto`].
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeReport {
    pub info: VideoInfo,
    pub preset: Preset,
    pub content_class: ContentClass,
    pub content_stats: ContentStats,
    pub chosen_qp: u8,
    pub chosen_chroma_offset: i8,
    pub chosen_idr_offset: i8,
    /// Completed passes eligible for selection.
    pub passes: u8,
    /// Partial attempts and their encoded frames, excluded from `passes`.
    pub aborted_passes: u8,
    pub aborted_frames: u64,
    pub output_bytes: u64,
    pub bitrate_kbps: f64,
    pub wall_ms: u64,
    pub rotation: Rotation,
    pub audio_tracks: usize,
    pub smaller_than_source: Option<bool>,
}

/// Inspect sampled YUV420 frames to classify screen recordings vs camera footage
/// and measure spatial/temporal complexity in ~5-15 ms.
pub fn analyze_frames(settings: VideoSettings, frames: &[Vec<u8>]) -> ContentStats {
    let w = settings.width as usize;
    let h = settings.height as usize;
    let Some(luma) = w.checked_mul(h) else {
        return ContentStats {
            content_class: ContentClass::CameraVideo,
            content_profile: ContentProfile::StandardCamera,
            repeat_ratio: 0.0,
            spatial_gradient: 12.0,
            smooth64_ratio: 0.0,
            temporal_sad: 4.0,
        };
    };
    let count = frames.len();
    if count == 0 || w < 16 || h < 16 || frames.iter().any(|f| f.len() < luma) {
        return ContentStats {
            content_class: ContentClass::CameraVideo,
            content_profile: ContentProfile::StandardCamera,
            repeat_ratio: 0.0,
            spatial_gradient: 12.0,
            smooth64_ratio: 0.0,
            temporal_sad: 4.0,
        };
    }

    // Sample up to 6 frames evenly for spatial gradient & 64x64 smoothness ratio.
    let spatial_step = (count / 6).max(1);
    let mut grad_sum = 0u64;
    let mut grad_samples = 0u64;
    let mut flat_samples = 0u64;
    let mut strong_edges = 0u64;
    let mut edges = 0u64;
    let mut smooth64_blocks = 0u64;
    let mut total64_blocks = 0u64;
    let px_step = if luma >= 1_500_000 { 4 } else { 2 };
    for idx in (0..count).step_by(spatial_step) {
        let y_plane = &frames[idx][..luma];
        let mut y = 1usize;
        while y + 1 < h {
            let row = y * w;
            let next_row = (y + 1) * w;
            let mut x = 1usize;
            while x + 1 < w {
                let c = i32::from(y_plane[row + x]);
                let dx = (c - i32::from(y_plane[row + x + 1])).abs();
                let dy = (c - i32::from(y_plane[next_row + x])).abs();
                grad_sum += (dx + dy) as u64;
                let peak = dx.max(dy);
                flat_samples += u64::from(peak <= 1);
                edges += u64::from(peak >= 16);
                strong_edges += u64::from(peak >= 64);
                grad_samples += 1;
                x += px_step;
            }
            y += px_step;
        }
        // Measure fraction of 64x64 blocks with mean |dx|+|dy| < 6.0 (bokeh / smooth backgrounds).
        let mut by = 0usize;
        while by + 64 <= h {
            let mut bx = 0usize;
            while bx + 64 <= w {
                let mut b_grad = 0u64;
                let mut b_cnt = 0u64;
                let mut yy = by;
                while yy + 1 < by + 64 {
                    let row = yy * w;
                    let next_row = (yy + 1) * w;
                    let mut xx = bx;
                    while xx + 1 < bx + 64 {
                        let c = i32::from(y_plane[row + xx]);
                        let dx = (c - i32::from(y_plane[row + xx + 1])).abs();
                        let dy = (c - i32::from(y_plane[next_row + xx])).abs();
                        b_grad += (dx + dy) as u64;
                        b_cnt += 1;
                        xx += 4;
                    }
                    yy += 4;
                }
                if b_cnt > 0 && b_grad < b_cnt * 6 {
                    smooth64_blocks += 1;
                }
                total64_blocks += 1;
                bx += 64;
            }
            by += 64;
        }
    }
    let spatial_gradient = grad_sum as f64 / grad_samples.max(1) as f64;
    let smooth64_ratio = if total64_blocks == 0 {
        0.0
    } else {
        smooth64_blocks as f64 / total64_blocks as f64
    };

    // Sample up to 8 adjacent pairs for temporal SAD and exact 16x16 block repeat ratio.
    let mut sad_sum = 0u64;
    let mut sad_samples = 0u64;
    let mut repeated_blocks = 0u64;
    let mut near_blocks = 0u64;
    let mut total_blocks = 0u64;
    if count >= 2 {
        let pair_step = ((count - 1) / 8).max(1);
        let blk_step = if luma >= 1_500_000 { 32 } else { 16 };
        for idx in (0..count - 1).step_by(pair_step) {
            let prev = &frames[idx][..luma];
            let curr = &frames[idx + 1][..luma];
            let mut by = 0usize;
            while by + 16 <= h {
                let mut bx = 0usize;
                while bx + 16 <= w {
                    let mut peak = 0u8;
                    for dy in (0..16).step_by(2) {
                        let a = &prev[(by + dy) * w + bx..(by + dy) * w + bx + 16];
                        let b = &curr[(by + dy) * w + bx..(by + dy) * w + bx + 16];
                        if a != b {
                            for (&pa, &pb) in a.iter().zip(b) {
                                let delta = pa.abs_diff(pb);
                                peak = peak.max(delta);
                                sad_sum += u64::from(delta);
                            }
                        }
                        sad_samples += 16;
                    }
                    if peak == 0 {
                        repeated_blocks += 1;
                    }
                    near_blocks += u64::from(peak <= 3);
                    total_blocks += 1;
                    bx += blk_step;
                }
                by += blk_step;
            }
        }
    }
    let repeat_ratio = if total_blocks == 0 {
        0.0
    } else {
        repeated_blocks as f64 / total_blocks as f64
    };
    let temporal_sad = sad_sum as f64 / sad_samples.max(1) as f64;
    // A fixed camera with many skipped blocks can look static while retaining
    // photographic texture. Require spatial evidence before applying the UI QP
    // boost. A sharp edge relative to the other edges distinguishes glyphs from
    // gradients. Only relax exact repetition for UI with both fills and edges.
    // These are classification hints only, never permission to copy samples.
    let flat = flat_samples * 5 >= grad_samples * 3;
    let sharp = strong_edges * 200 >= grad_samples && strong_edges * 4 >= edges;
    let repeated_screen = repeat_ratio >= 0.55 && (flat || sharp);
    let noisy_screen = flat && sharp && repeat_ratio >= 0.25 && near_blocks * 10 >= total_blocks * 9;
    let content_class = if repeated_screen || noisy_screen {
        ContentClass::ScreenRecording
    } else {
        ContentClass::CameraVideo
    };
    let content_profile = if content_class == ContentClass::ScreenRecording {
        ContentProfile::ScreenRecording
    } else if smooth64_ratio >= 0.65 && temporal_sad < 2.2 {
        ContentProfile::SmoothBokeh
    } else if spatial_gradient >= 7.0 {
        ContentProfile::HighTexture
    } else {
        ContentProfile::StandardCamera
    };

    ContentStats {
        content_class,
        content_profile,
        repeat_ratio,
        spatial_gradient,
        smooth64_ratio,
        temporal_sad,
    }
}

// Between the camera and UI priors, use half a quantizer doubling for
// heavily repeated detail. Keep the usual camera search when no quality
// feedback is available or the HD preset already compensates for low motion.
const REPEATED_DETAIL_QP_STEP: i32 = 3;

/// Choose an initial `(qp, chroma_qp_offset, idr_qp_offset)` from user config & content stats.
pub fn choose_initial_params(
    config: &EncodeConfig,
    settings: VideoSettings,
    stats: ContentStats,
) -> (u8, i8, i8) {
    let pixels = u64::from(settings.width) * u64::from(settings.height);
    let high_res = pixels >= 1_500_000;
    let qp = if let Some(explicit) = config.qp {
        explicit.min(51)
    } else {
        // Quality 80 -> base 22; +/-1 QP per ~4 quality points.
        let q = i32::from(config.quality.clamp(1, 100));
        let mut base = 22 + (80 - q) / 4;
        match stats.content_profile {
            ContentProfile::ScreenRecording => {
                // Static/scroll UI capture stays visually crisp (SSIM > 0.999, VMAF > 95)
                // at higher QP while benefiting from long GOP + hierarchical B-frames.
                base += 10;
            }
            ContentProfile::HighTexture
                if !high_res && config.auto_quality && stats.repeat_ratio >= 0.55 =>
            {
                base += REPEATED_DETAIL_QP_STEP;
            }
            ContentProfile::SmoothBokeh if !high_res && config.preset != Preset::Fast => {
                base -= 1; // Smooth bokeh low-motion 64x64 CTU mode preserves subtle gradients.
            }
            ContentProfile::StandardCamera if !high_res => {
                if !config.auto_quality {
                    base -= 1; // Paired with cuTree + GPB compound refit for crisp 14/14 camera fidelity.
                }
            }
            _ => {
                if high_res {
                    if config.auto_quality {
                        // Under Level 4.1 1080p B-groups are capped at 4 frames; keep the initial
                        // QP conservative (+1) so closed-loop quality search converges in 1 pass.
                        base += 1;
                    } else if stats.content_profile == ContentProfile::HighTexture && stats.temporal_sad < 2.5 {
                        // Low-motion 1080p high-texture inherits crisp IDR quality across inter frames.
                        base += 4;
                    } else if stats.content_profile == ContentProfile::HighTexture && stats.temporal_sad < 4.0 {
                        base += 3;
                    } else {
                        base += 2;
                    }
                }
            }
        }
        // Fast disables leaf-B RDOQ and AC trial pruning, which retains more high-frequency
        // coefficients at equal nominal QP on dense-texture sub-1080p footage (+1..+2 S2);
        // start +1 QP higher there so closed-loop quality search lands in one pass without over-coding.
        if config.preset == Preset::Fast
            && config.auto_quality
            && !high_res
            && stats.content_profile == ContentProfile::HighTexture
        {
            base += 1;
        }
        base.clamp(12, 42) as u8
    };
    let (chroma, idr) = offsets_for_qp(config, stats, high_res, qp);
    (qp, chroma, idr)
}

// Keep manual controls and hard-cap searches on their original RD curves.
fn adaptive_rate(config: &EncodeConfig) -> bool {
    matches!(config.preset, Preset::Balanced | Preset::Fast)
        && config.auto_quality
        && config.qp.is_none()
        && config.max_bitrate_kbps.is_none()
        && config.max_output_bytes.is_none()
}

/// SSIMULACRA2 points the quality floor gives back when chroma is coded at the
/// luma QP. Measured at equal luma QP on 720p and 1080p camera clips, moving
/// from the usual -4/-5 chroma offset to 0 lowers SSIMULACRA2 by 0.9 to 1.1
/// while VMAF stays level; without the allowance the search would buy the
/// chroma back with a lower luma QP.
const LUMA_QP_CHROMA_S2_ALLOWANCE: f64 = 1.0;

// Camera chroma at the luma QP saves 5-10% at equal VMAF on Balanced/Fast auto
// encodes. Manual offsets and rate-capped searches keep their own curves.
fn chroma_at_luma_qp(config: &EncodeConfig, stats: ContentStats, high_res: bool) -> bool {
    adaptive_rate(config)
        && config.chroma_qp_offset.is_none()
        && match stats.content_profile {
            ContentProfile::HighTexture => true,
            ContentProfile::StandardCamera => !high_res,
            ContentProfile::SmoothBokeh => config.preset == Preset::Fast && !high_res,
            _ => false,
        }
}

fn offsets_for_qp(config: &EncodeConfig, stats: ContentStats, high_res: bool, qp: u8) -> (i8, i8) {
    let chroma = config.chroma_qp_offset.unwrap_or_else(|| {
        if chroma_at_luma_qp(config, stats, high_res) {
            0
        } else if stats.content_profile == ContentProfile::SmoothBokeh
            && !high_res
            && config.preset != Preset::Fast
        {
            -3
        } else if high_res
            && stats.content_profile == ContentProfile::HighTexture
            && (24..=26).contains(&qp)
        {
            -5
        } else {
            auto_chroma_qp_offset(qp)
        }
    });
    let idr = config.idr_qp_offset.unwrap_or_else(|| {
        if adaptive_rate(config) && !high_res && stats.content_profile == ContentProfile::HighTexture {
            // Dense texture in the opening picture is mostly re-coded by
            // later anchors; a larger IDR boost costs more than it returns.
            // At 1080p the smaller boost also costs SSIMULACRA2 beyond the
            // chroma allowance, so the search would fall back a whole QP.
            -2
        } else {
            profile_idr_offset(stats, qp, high_res)
        }
    });
    (chroma, idr)
}

fn profile_idr_offset(stats: ContentStats, qp: u8, high_res: bool) -> i8 {
    if stats.content_profile == ContentProfile::ScreenRecording && stats.repeat_ratio < 0.55 && !high_res {
        // Near matches can include codec noise. Avoid spending the full
        // screen IDR boost reproducing that noise in the first picture.
        -2
    } else if stats.content_profile == ContentProfile::SmoothBokeh && !high_res {
        0
    } else if stats.content_profile == ContentProfile::HighTexture && !high_res {
        -5
    } else if stats.content_profile == ContentProfile::StandardCamera && !high_res {
        -3
    } else {
        auto_idr_qp_offset(qp, high_res)
    }
}

fn duration_seconds(settings: VideoSettings, frames: u32) -> f64 {
    let num = f64::from(settings.frame_rate_num.max(1));
    let den = f64::from(settings.frame_rate_den.max(1));
    (f64::from(frames.max(1)) * den / num).max(0.001)
}

/// High-level entry point: analyzes Y4M content, applies built-in preset defaults,
/// optionally remuxes audio/rotation/`udta` from `config.audio_source`, and runs
/// closed-loop quality or bitrate adaptation when requested.
pub fn encode_auto(
    input: impl BufRead,
    output: impl Write + Seek,
    config: &EncodeConfig,
) -> Result<EncodeReport, EncodeError> {
    encode_auto_inner(input, ReplaySource::None, output, config)
}

/// Like [`encode_auto`], but re-reads `input_path` directly on multi-pass encodes
/// instead of duplicating the Y4M stream into a temporary spool file.
pub fn encode_auto_path(
    input_path: &std::path::Path,
    output: impl Write + Seek,
    config: &EncodeConfig,
) -> Result<EncodeReport, EncodeError> {
    let reader = BufReader::new(std::fs::File::open(input_path)?);
    encode_auto_inner(reader, ReplaySource::File(input_path.to_path_buf()), output, config)
}

/// Like [`encode_auto`], but calls `open_stream` to obtain each pass's Y4M stream
/// (e.g. restarting a fast hardware decoder on pass 2+) instead of spooling gigabytes
/// of raw uncompressed Y4M frames to disk on pass 1.
pub fn encode_auto_stream<R: BufRead + 'static>(
    mut open_stream: impl FnMut() -> std::io::Result<R>,
    output: impl Write + Seek,
    config: &EncodeConfig,
) -> Result<EncodeReport, EncodeError> {
    let first = open_stream()?;
    let mut factory = move || -> std::io::Result<Box<dyn BufRead>> {
        Ok(Box::new(open_stream()?))
    };
    encode_auto_inner(first, ReplaySource::Factory(&mut factory), output, config)
}

enum ReplaySource<'a> {
    None,
    File(std::path::PathBuf),
    Factory(&'a mut dyn FnMut() -> std::io::Result<Box<dyn BufRead>>),
}

fn encode_auto_inner(
    mut input: impl BufRead,
    replay: ReplaySource<'_>,
    mut output: impl Write + Seek,
    config: &EncodeConfig,
) -> Result<EncodeReport, EncodeError> {
    let started = Instant::now();
    let (header, settings, prefix, hit_eof) =
        parse_y4m_header_and_prefix(&mut input, ANALYZE_WINDOW_FRAMES)?;
    let stats = analyze_frames(settings, &prefix);

    // Build a fresh per-encode immutable tuning table scoped to this encode (and propagated to
    // its worker threads) so sequential and concurrent encodes never contaminate one another.
    let tuning_table = if config.apply_process_env {
        config.preset.video_tuning_with_speed(
            config.speed,
            config.workers,
            settings.width,
            settings.height,
            stats,
            adaptive_rate(config),
        )
    } else {
        crate::preset::TuningTable::empty()
    };
    // A slow opening with long anchors can score well above the rest of
    // the clip. Keep the low-score abort, but require a complete score
    // before increasing QP for this hierarchy.
    let require_full_score_for_increase = tuning_table.uses_anchor_only_history();
    crate::preset::set_last_tuning(Some(tuning_table.clone()));
    let _tuning_scope = crate::preset::enter_tuning_scope(Some(tuning_table));

    let mut container = if let Some(ref audio_src) = config.audio_source {
        let mut meta = extract_source_media(audio_src)?;
        meta.strip_aac_fill_padding();
        meta
    } else {
        ContainerMetadata::default()
    };
    if let Some(ref override_src) = config.audio_tracks_source {
        let mut override_meta = extract_source_media(override_src)?;
        override_meta.strip_aac_fill_padding();
        if !override_meta.audio_tracks.is_empty() {
            // Preserve per-track metadata (language, volume, layer, flags) from original tracks.
            for (dst, src) in override_meta
                .audio_tracks
                .iter_mut()
                .zip(container.audio_tracks.iter())
            {
                dst.language = src.language;
                if dst.elng_box.is_none() {
                    dst.elng_box = src.elng_box.clone();
                }
                dst.volume = src.volume;
                dst.layer = src.layer;
                dst.alternate_group = src.alternate_group;
                dst.tkhd_flags = src.tkhd_flags;
            }
            container.audio_tracks = override_meta.audio_tracks;
        }
    }
    if !config.include_udta {
        container.udta_boxes.clear();
        container.clear_timestamps();
    }
    if config.rotation != Rotation::Deg0 {
        container.rotation = config.rotation;
    }
    let has_extras = container.rotation != Rotation::Deg0
        || container.has_timestamps()
        || !container.audio_tracks.is_empty()
        || !container.udta_boxes.is_empty();
    let extras_ref = has_extras.then_some(&container);

    let (mut qp, mut chroma, mut idr) = choose_initial_params(config, settings, stats);
    let pixels = u64::from(settings.width) * u64::from(settings.height);
    let high_res = pixels >= 1_500_000;
    let smooth_bokeh = stats.content_profile == ContentProfile::SmoothBokeh
        && !high_res
        && config.preset != Preset::Fast;

    let has_rate_cap = config.max_bitrate_kbps.is_some() || config.max_output_bytes.is_some();
    let need_loop = config.auto_quality
        || has_rate_cap
        || config.target_psnr_y.is_some()
        || config.target_ssimulacra2.is_some();
    let max_passes = if need_loop {
        let default_passes = if has_rate_cap { config.max_passes.max(4) } else { config.max_passes };
        default_passes.clamp(1, 5)
    } else {
        1
    };

    let inter_qp_offsets = if smooth_bokeh {
        [-1, 1]
    } else if stats.content_profile == ContentProfile::HighTexture && !high_res {
        [-1, 1]
    } else {
        [0, 0]
    };
    let track_ssimulacra2 = config.auto_quality || config.target_ssimulacra2.is_some();
    let terminal_disposable_qp =
        if smooth_bokeh || (stats.content_profile == ContentProfile::StandardCamera && !high_res) {
            0
        } else {
            1
        };

    // Fast streaming constant-low-memory path for single-pass encodes:
    // replays the bounded prefix (dropping each frame as consumed) and streams
    // remaining Y4M frames directly into the encoder and output writer.
    if max_passes == 1 {
        let start_pos = output.stream_position()?;
        let opts = ReorderedOptions {
            qp,
            chroma_qp_offset: chroma,
            idr_qp_offset: Some(idr),
            anchor_interval: 16,
            inter_qp_offsets,
            reference_budget: !smooth_bokeh,
            reference_budget_model: config.preset.reference_budget_model(),
            reference_chroma_budget: !smooth_bokeh,
            estimate_at_anchor_qp: !smooth_bokeh,
            scaled_leaf_preview: !smooth_bokeh,
            terminal_disposable_qp,
            rotation: container.rotation,
            color_space: config.color_space,
            color_range: config.color_range,
            container_metadata: extras_ref,
            track_quality: true,
            track_ssimulacra2,
            ..ReorderedOptions::default()
        };
        let stream = BufReader::with_capacity(64 * 1024, PrefixedY4mRead::new(header, prefix, input));
        let info = crate::encode_reordered_with_options(stream, &mut output, opts)?;
        output.flush()?;
        let end_pos = output.stream_position()?;
        let output_bytes = end_pos.saturating_sub(start_pos);
        let bitrate_kbps =
            output_bytes as f64 * 8.0 / 1000.0 / duration_seconds(info.settings, info.frames);
        return Ok(EncodeReport {
            info,
            preset: config.preset,
            content_class: stats.content_class,
            content_stats: stats,
            chosen_qp: qp,
            chosen_chroma_offset: chroma,
            chosen_idr_offset: idr,
            passes: 1,
            aborted_passes: 0,
            aborted_frames: 0,
            output_bytes,
            bitrate_kbps,
            wall_ms: started.elapsed().as_millis() as u64,
            rotation: container.rotation,
            audio_tracks: container.audio_tracks.len(),
            smaller_than_source: config.source_bytes.map(|src| output_bytes < src),
        });
    }

    // Multi-pass rate/quality loop: keep short clips (<= 24 frames) in RAM,
    // and replay longer inputs by reopening the decoder, file or Y4M spool.
    // Each encoded candidate has a separate, bounded in-memory prefix.
    enum PassSource<'a, R> {
        Memory(Vec<u8>),
        File(std::path::PathBuf, Option<PrefixedY4mRead<R>>),
        Factory(
            &'a mut dyn FnMut() -> std::io::Result<Box<dyn BufRead>>,
            Option<PrefixedY4mRead<R>>,
        ),
        Spool(TempMediaSpool, Option<(std::fs::File, PrefixedY4mRead<R>)>),
    }
    let mut pass_source = if hit_eof {
        let y4m_bytes = write_y4m_buffer(&header, &prefix);
        drop(prefix);
        PassSource::Memory(y4m_bytes)
    } else {
        match replay {
            ReplaySource::File(path) => {
                let stream = PrefixedY4mRead::new(header, prefix, input);
                PassSource::File(path, Some(stream))
            }
            ReplaySource::Factory(open) => {
                let stream = PrefixedY4mRead::new(header, prefix, input);
                PassSource::Factory(open, Some(stream))
            }
            ReplaySource::None => {
                let (spool, file) = TempMediaSpool::create()?;
                let stream = PrefixedY4mRead::new(header, prefix, input);
                PassSource::Spool(spool, Some((file, stream)))
            }
        }
    };

    let target_psnr_y = config.target_psnr_y.unwrap_or_else(|| {
        // Balanced quality=80 floor (~39.5 dB mean Y, ~0.968 min SSIM).
        39.5 + (f64::from(config.quality.clamp(1, 100)) - 80.0) * 0.15
    });
    let target_s2 = config.target_ssimulacra2.or_else(|| {
        config
            .auto_quality
            .then(|| (73.0 + (f64::from(config.quality.clamp(1, 100)) - 80.0) * 0.45).clamp(40.0, 92.0))
    }).map(|target| if chroma_at_luma_qp(config, stats, high_res) {
        target - LUMA_QP_CHROMA_S2_ALLOWANCE
    } else {
        target
    });
    let target_min_ssim = 0.968 + (f64::from(config.quality.clamp(1, 100)) - 80.0) * 0.0008;

    let mut best: Option<(PassBuffer, VideoInfo, u8, i8, i8)> = None;
    // Only completed passes enter rd_history. A prefix score is a search hint,
    // never a reason to reject the same QP on a later full pass.
    let mut aborted_qps = Vec::new();
    let mut aborted_frames = 0u64;
    let mut rd_history: Vec<(u8, u64)> = Vec::new();
    let mut s2_history: Vec<(u8, f64)> = Vec::new();
    let mut saw_over_cap = false;
    let cache = (track_ssimulacra2 && stats.content_class == ContentClass::ScreenRecording)
        .then(|| std::sync::Arc::new(crate::heic::ScoreCache::default()));
    let mut passes = 0u8;
    const MAX_EARLY_ABORTS: usize = 2;

    loop {
        if passes >= max_passes {
            break;
        }
        let can_abort = !hit_eof
            && !has_rate_cap
            && aborted_qps.len() < MAX_EARLY_ABORTS
            && !aborted_qps.contains(&qp)
            && passes + 1 < max_passes;
        let abort_policy = target_s2.filter(|_| can_abort).map(|target_s2| PassAbortPolicy {
            target_s2,
            // A complete low score already established that we need more quality.
            allow_over_abort: config.qp.is_none() && !require_full_score_for_increase
                && !s2_history.iter().any(|&(_, s)| s < target_s2),
        });
        let mut buf = PassBuffer::new();
        let opts = ReorderedOptions {
            qp,
            chroma_qp_offset: chroma,
            idr_qp_offset: Some(idr),
            anchor_interval: 16,
            inter_qp_offsets,
            reference_budget: !smooth_bokeh,
            reference_budget_model: config.preset.reference_budget_model(),
            reference_chroma_budget: !smooth_bokeh,
            estimate_at_anchor_qp: !smooth_bokeh,
            scaled_leaf_preview: !smooth_bokeh,
            terminal_disposable_qp,
            rotation: container.rotation,
            color_space: config.color_space,
            color_range: config.color_range,
            container_metadata: extras_ref,
            track_quality: true,
            track_ssimulacra2,
            ..ReorderedOptions::default()
        };
        let outcome = match &mut pass_source {
            PassSource::Memory(bytes) => {
                crate::media::y4m::encode_pass_with_abort(
                    Cursor::new(bytes),
                    &mut buf,
                    opts,
                    cache.clone(),
                    abort_policy,
                )?
            }
            PassSource::File(path, first) => {
                if let Some(stream) = first.take() {
                    crate::media::y4m::encode_pass_with_abort(
                        BufReader::with_capacity(64 * 1024, stream),
                        &mut buf,
                        opts,
                        cache.clone(),
                        abort_policy,
                    )?
                } else {
                    crate::media::y4m::encode_pass_with_abort(
                        BufReader::with_capacity(64 * 1024, std::fs::File::open(path.as_path())?),
                        &mut buf,
                        opts,
                        cache.clone(),
                        abort_policy,
                    )?
                }
            }
            PassSource::Factory(open, first) => {
                if let Some(stream) = first.take() {
                    crate::media::y4m::encode_pass_with_abort(
                        BufReader::with_capacity(64 * 1024, stream),
                        &mut buf,
                        opts,
                        cache.clone(),
                        abort_policy,
                    )?
                } else {
                    crate::media::y4m::encode_pass_with_abort(
                        open()?,
                        &mut buf,
                        opts,
                        cache.clone(),
                        abort_policy,
                    )?
                }
            }
            PassSource::Spool(spool, first) => {
                if let Some((file, input)) = first.take() {
                    spool.first_pass_with_abort(file, input, &mut buf, opts, cache.clone(), abort_policy)?
                } else {
                    crate::media::y4m::encode_pass_with_abort(
                        spool.open_reader()?,
                        &mut buf,
                        opts,
                        cache.clone(),
                        abort_policy,
                    )?
                }
            }
        };
        let info = match outcome {
            PassOutcome::Completed(info) => {
                passes += 1;
                info
            }
            PassOutcome::Aborted { s2_mean, frames_encoded, .. } => {
                aborted_qps.push(qp);
                aborted_frames += u64::from(frames_encoded);
                let tgt = target_s2.unwrap();
                let next_qp = if s2_mean < tgt {
                    let delta = ((tgt + 0.5 - s2_mean) / 2.2).ceil().clamp(1.0, 6.0) as u8;
                    qp.saturating_sub(delta).max(12)
                } else {
                    let delta = ((s2_mean - tgt - 1.0) / 2.6).floor().clamp(1.0, 6.0) as u8;
                    qp.saturating_add(delta).min(42)
                };
                if next_qp == qp || rd_history.iter().any(|&(q, _)| q == next_qp) {
                    // Finish this attempt on retry; aborted_qps disables further cuts.
                    continue;
                }
                qp = next_qp;
                (chroma, idr) = offsets_for_qp(config, stats, high_res, qp);
                continue;
            }
        };
        let bytes = buf;
        let dur = duration_seconds(info.settings, info.frames);
        let kbps = bytes.len() as f64 * 8.0 / 1000.0 / dur;
        let qstats: QualityStats = info.quality.unwrap_or_default();
        rd_history.push((qp, bytes.len()));
        if let Some(s2) = qstats.ssimulacra2 {
            s2_history.push((qp, s2));
        }

        // Combine bitrate cap and hard byte cap into a single effective byte ceiling.
        let cap_from_bitrate = config
            .max_bitrate_kbps
            .map(|cap| f64::from(cap) * 1000.0 / 8.0 * dur);
        let effective_byte_cap = match (config.max_output_bytes.map(|b| b as f64), cap_from_bitrate) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };

        // Decide whether this pass satisfies constraints or needs a QP adjustment.
        let over_cap = effective_byte_cap.is_some_and(|cap| (bytes.len() as f64) > cap);
        saw_over_cap |= over_cap;
        let under_cap_headroom = effective_byte_cap
            .is_some_and(|cap| saw_over_cap && !over_cap && (bytes.len() as f64) < cap * 0.84);
        let s2_under = target_s2
            .zip(qstats.ssimulacra2)
            .is_some_and(|(tgt, got)| got < tgt);
        let s2_over = target_s2
            .zip(qstats.ssimulacra2)
            .is_some_and(|(tgt, got)| got > tgt + 3.5);
        let under_quality = (config.target_psnr_y.is_some() && qstats.psnr_y < target_psnr_y)
            || s2_under
            || (config.auto_quality && qstats.ssimulacra2.is_none() && qstats.min_ssim_y < target_min_ssim);
        let over_quality = !over_cap
            && !has_rate_cap
            && config.qp.is_none()
            && (s2_over
                || (config.auto_quality
                    && qstats.ssimulacra2.is_none()
                    && qstats.psnr_y > target_psnr_y + 3.0
                    && qstats.min_ssim_y > target_min_ssim + 0.012
                    && kbps > 1800.0));

        let qualifies = !over_cap && !under_quality;
        let replace = match &best {
            None => true,
            Some((prev_bytes, prev_info, _, _, _)) => {
                let prev_q = prev_info.quality.unwrap_or_default();
                let prev_s2_under = target_s2
                    .zip(prev_q.ssimulacra2)
                    .is_some_and(|(tgt, got)| got < tgt);
                let prev_over_cap = effective_byte_cap.is_some_and(|cap| (prev_bytes.len() as f64) > cap);
                let prev_ok = !prev_over_cap
                    && !(config.target_psnr_y.is_some() && prev_q.psnr_y < target_psnr_y)
                    && !prev_s2_under
                    && !(config.auto_quality && prev_q.ssimulacra2.is_none() && prev_q.min_ssim_y < target_min_ssim);
                if qualifies && !prev_ok {
                    true
                } else if qualifies && prev_ok {
                    if has_rate_cap && !config.auto_quality {
                        // Under a hard byte/bitrate cap, prefer higher quality (larger valid file closer to cap).
                        bytes.len() > prev_bytes.len()
                    } else {
                        bytes.len() < prev_bytes.len()
                    }
                } else if !prev_ok && over_cap {
                    prev_over_cap && bytes.len() < prev_bytes.len()
                } else if !prev_ok && under_quality {
                    if prev_over_cap {
                        true
                    } else {
                        match (qstats.ssimulacra2, prev_q.ssimulacra2) {
                            (Some(a), Some(b)) if target_s2.is_some() => a > b,
                            _ => qstats.psnr_y > prev_q.psnr_y,
                        }
                    }
                } else {
                    false
                }
            }
        };
        if replace {
            best = Some((bytes, info, qp, chroma, idr));
        }
        if passes >= max_passes {
            break;
        }
        // Empirical log-bytes/QP secant predictor when >= 2 distinct QP points exist.
        let secant_qp = |cap: f64, safety: f64| -> Option<f64> {
            if rd_history.len() < 2 {
                return None;
            }
            let (q1, b1) = rd_history[rd_history.len() - 1];
            let (q0, b0) = rd_history
                .iter()
                .rev()
                .skip(1)
                .copied()
                .find(|&(q, b)| q != q1 && b > 0)?;
            if b1 == 0 {
                return None;
            }
            let slope = ((b1 as f64).ln() - (b0 as f64).ln()) / (f64::from(q1) - f64::from(q0));
            let eff_slope = slope.clamp(-0.30, -0.05);
            let target = (cap * safety).max(1.0);
            let est = f64::from(q1) + (target.ln() - (b1 as f64).ln()) / eff_slope;
            est.is_finite().then_some(est)
        };
        // Empirical SSIMULACRA2/QP secant predictor when >= 2 distinct QP points exist.
        let s2_secant_qp = |aim: f64| -> Option<f64> {
            if s2_history.len() < 2 {
                return None;
            }
            let (q1, s1) = s2_history[s2_history.len() - 1];
            let (q0, s0) = s2_history
                .iter()
                .rev()
                .skip(1)
                .copied()
                .find(|&(q, _)| q != q1)?;
            let slope = ((s1 - s0) / (f64::from(q1) - f64::from(q0))).clamp(-4.5, -0.8);
            let est = f64::from(q1) + (aim - s1) / slope;
            est.is_finite().then_some(est)
        };
        let next_qp = if over_cap {
            if qp >= 50 {
                break;
            }
            let cap = effective_byte_cap.unwrap().max(1.0);
            let cur_b = rd_history.last().unwrap().1 as f64;
            if let Some(est) = secant_qp(cap, 0.96) {
                (est.ceil() as i32).clamp(i32::from(qp) + 1, 50) as u8
            } else {
                let delta = (5.5 * (cur_b / cap).log2()).ceil().clamp(1.0, 10.0) as u8;
                qp.saturating_add(delta).min(50)
            }
        } else if under_cap_headroom {
            if qp <= 12 {
                break;
            }
            let cap = effective_byte_cap.unwrap().max(1.0);
            if let Some(est) = secant_qp(cap, 0.94) {
                (est.ceil() as i32).clamp(12, i32::from(qp) - 1) as u8
            } else {
                qp.saturating_sub(1).max(12)
            }
        } else if under_quality {
            if qp <= 12 {
                break;
            }
            if let (Some(tgt), Some(got)) = (target_s2, qstats.ssimulacra2) {
                if let Some(est) = s2_secant_qp(tgt + 0.3) {
                    (est.floor() as i32).clamp(12, i32::from(qp) - 1) as u8
                } else {
                    let delta = ((tgt - got) / 2.6).ceil().clamp(1.0, 6.0) as u8;
                    qp.saturating_sub(delta).max(12)
                }
            } else {
                let gap = (target_psnr_y - qstats.psnr_y).max(0.0);
                let delta = if gap > 1.2 { 2 } else { 1 };
                qp.saturating_sub(delta).max(12)
            }
        } else if over_quality {
            if qp >= 42 {
                break;
            }
            if let (Some(tgt), Some(got)) = (target_s2, qstats.ssimulacra2) {
                if let Some(est) = s2_secant_qp(tgt + 1.0) {
                    (est.floor() as i32).clamp(i32::from(qp) + 1, 42) as u8
                } else {
                    let delta = ((got - tgt - 1.0) / 2.8).floor().clamp(1.0, 6.0) as u8;
                    qp.saturating_add(delta).min(42)
                }
            } else {
                qp.saturating_add(1).min(42)
            }
        } else {
            break;
        };
        if rd_history.iter().any(|&(q, _)| q == next_qp)
            || (qualifies && aborted_qps.contains(&next_qp))
        {
            break;
        }
        qp = next_qp;
        (chroma, idr) = offsets_for_qp(config, stats, high_res, qp);
    }

    let (bytes, info, chosen_qp, chosen_chroma_offset, chosen_idr_offset) = best.unwrap();
    let output_bytes = bytes.len();
    bytes.write_faststart(&mut output)?;
    output.flush()?;
    let bitrate_kbps = output_bytes as f64 * 8.0 / 1000.0 / duration_seconds(info.settings, info.frames);
    Ok(EncodeReport {
        info,
        preset: config.preset,
        content_class: stats.content_class,
        content_stats: stats,
        chosen_qp,
        chosen_chroma_offset,
        chosen_idr_offset,
        passes,
        aborted_passes: aborted_qps.len() as u8,
        aborted_frames,
        output_bytes,
        bitrate_kbps,
        wall_ms: started.elapsed().as_millis() as u64,
        rotation: container.rotation,
        audio_tracks: container.audio_tracks.len(),
        smaller_than_source: config.source_bytes.map(|src| output_bytes < src),
    })
}

#[cfg(test)]
mod classification_tests {
    use super::*;
    use crate::media::y4m::parse_y4m_header_and_frames;

    #[test]
    fn adaptive_chroma_preserves_manual_offsets_caps_and_unrelated_profiles() {
        let mut cfg = EncodeConfig { auto_quality: true, ..EncodeConfig::default() };
        let mut stats = ContentStats {
            content_class: ContentClass::CameraVideo,
            content_profile: ContentProfile::StandardCamera,
            repeat_ratio: 0.0, spatial_gradient: 3.0, smooth64_ratio: 0.8, temporal_sad: 3.0,
        };
        assert_eq!(offsets_for_qp(&cfg, stats, false, 25), (0, -3));
        assert!(chroma_at_luma_qp(&cfg, stats, false));
        assert_eq!(offsets_for_qp(&cfg, stats, true, 25).0, -5);
        assert!(!chroma_at_luma_qp(&cfg, stats, true));
        stats.content_profile = ContentProfile::HighTexture;
        stats.temporal_sad = 2.0;
        assert_eq!(offsets_for_qp(&cfg, stats, true, 26), (0, -8));
        assert_eq!(offsets_for_qp(&cfg, stats, false, 25), (0, -2));
        stats.content_profile = ContentProfile::SmoothBokeh;
        assert_eq!(offsets_for_qp(&cfg, stats, false, 25), (-3, 0));
        assert!(!chroma_at_luma_qp(&cfg, stats, false));
        stats.content_profile = ContentProfile::HighTexture;
        cfg.max_output_bytes = Some(50_000);
        assert_eq!(offsets_for_qp(&cfg, stats, true, 26), (-5, -8));
        assert!(!chroma_at_luma_qp(&cfg, stats, true));
        cfg.max_output_bytes = None;
        cfg.qp = Some(26);
        assert_eq!(offsets_for_qp(&cfg, stats, true, 26).0, -5);
        cfg.qp = None;
        cfg.chroma_qp_offset = Some(-2);
        assert_eq!(offsets_for_qp(&cfg, stats, true, 26), (-2, -8));
        assert!(!chroma_at_luma_qp(&cfg, stats, true));
    }

    fn classify(pixel: impl Fn(usize, usize, usize) -> u8) -> ContentStats {
        let mut input = b"YUV4MPEG2 W96 H64 F30:1 Ip A1:1 C420mpeg2\n".to_vec();
        for t in 0..4 {
            input.extend_from_slice(b"FRAME\n");
            for y in 0..64 {
                for x in 0..96 {
                    input.push(pixel(x, y, t));
                }
            }
            input.extend_from_slice(&[128; 96 * 32]);
        }
        let (_, settings, frames) = parse_y4m_header_and_frames(Cursor::new(input)).unwrap();
        analyze_frames(settings, &frames)
    }

    #[test]
    fn repeated_texture_does_not_trigger_screen_quantization() {
        let stats = classify(|x, y, t| {
            (40 + (x * 7 + y * 5) % 45 + usize::from(x < 16) * t) as u8
        });
        assert!(stats.repeat_ratio > 0.8);
        assert_eq!(stats.content_class, ContentClass::CameraVideo);
        assert_eq!(stats.content_profile, ContentProfile::HighTexture);
        let settings = VideoSettings {
            width: 96, height: 64, frame_rate_num: 30, frame_rate_den: 1,
            transfer: crate::Transfer::Bt709, qp: 28, rotation: Rotation::Deg0,
            color_space: None, color_range: crate::ColorRange::Limited,
        };
        let mut config = EncodeConfig { auto_quality: true, quality: 68, ..Default::default() };
        assert_eq!(choose_initial_params(&config, settings, stats).0, 28);
        config.qp = Some(23);
        assert_eq!(choose_initial_params(&config, settings, stats).0, 23);
    }

    #[test]
    fn nearly_repeated_blocks_require_crisp_edges_and_flat_fills() {
        let ui = |x: usize| if x % 16 < 8 { 30 } else { 200 };
        let noise = |x: usize, t: usize| if x < 64 { (t % 2) as u8 } else { 0 };
        let stats = classify(|x, _, t| ui(x) + noise(x, t));
        assert!((0.25..0.55).contains(&stats.repeat_ratio));
        assert_eq!(stats.content_class, ContentClass::ScreenRecording);
        assert_eq!(profile_idr_offset(stats, 36, false), -2);
        let ramp = classify(|x, _, t| 30 + x as u8 + noise(x, t));
        assert_eq!(ramp.content_class, ContentClass::CameraVideo);
        let motion = classify(|x, _, t| ui(x) + 20 * noise(x, t));
        assert_eq!(motion.content_class, ContentClass::CameraVideo);
    }

    #[test]
    fn mid_pass_early_abort_converges_on_long_clip_with_bad_initial_qp() {
        // The encoder can batch 64 frames after the IDR. Leave enough input
        // for the progress check to run before EOF, then require an actual cut.
        let (w, h, n) = (64usize, 64usize, 97usize);
        let mut y4m = format!("YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED XTRANSFER=BT709\n")
            .into_bytes();
        let c_len = (w / 2) * (h / 2);
        for t in 0..n {
            y4m.extend_from_slice(b"FRAME\n");
            for y in 0..h {
                for x in 0..w {
                    let v = (((x * 7 + y * 11 + t * 17) ^ (x * 5 + y * 3)) % 200 + 24) as u8;
                    y4m.push(v);
                }
            }
            y4m.extend(std::iter::repeat_n(128u8, c_len * 2));
        }
        let cfg = EncodeConfig {
            preset: Preset::Fast,
            quality: 68,
            qp: Some(42),
            target_ssimulacra2: Some(72.0),
            auto_quality: true,
            max_passes: 4,
            workers: 2,
            ..EncodeConfig::default()
        };
        let mut out = Cursor::new(Vec::new());
        let report = encode_auto(Cursor::new(&y4m), &mut out, &cfg).unwrap();
        assert_eq!(report.info.frames, n as u32);
        assert!((1..=2).contains(&report.aborted_passes));
        assert!(report.aborted_frames > 0);
        assert!(report.passes <= cfg.max_passes);
        assert!(report.chosen_qp < 42, "expected QP to drop from 42, got {}", report.chosen_qp);
        let s2 = report.info.quality.unwrap().ssimulacra2.unwrap();
        assert!(s2 >= 72.0, "expected converged S2 >= 72.0, got {s2:.2}");
    }
}
