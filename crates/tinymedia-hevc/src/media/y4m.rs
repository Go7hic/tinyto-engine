use std::{
    collections::VecDeque,
    fs::{self, File},
    io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{Preview, mp4::ContainerMetadata};
use crate::{
    ColorRange, ColorSpace, EncodeError, Encoder, GroupQuantization, QualityStats, Rotation,
    Transfer, VideoSettings,
};

#[path = "y4m/group_trials.rs"]
mod group_trials;

#[cfg(r305_anchor_path)]
pub fn inspect_anchor_paths(
    mut input: impl BufRead,
    output: &mut impl Write,
) -> Result<(), EncodeError> {
    let mut line = String::new();
    if !read_line(&mut input, &mut line)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let settings = parse_header(&line, 28)?;
    let luma = settings.luma_length()?;
    let mut frame = vec![0; luma + luma / 2];
    let size = [settings.width as usize, settings.height as usize];
    let mut preview = crate::heic::AnchorPathPreview::new(size);
    while read_frame(&mut input, &mut line, &mut frame)? {
        if preview.len() == 120 {
            return Err(EncodeError::Y4m("anchor path preview accepts up to 120 frames"));
        }
        preview.push(&frame[..luma]);
    }
    if preview.len() < 2 {
        return Err(EncodeError::Y4m("anchor path preview requires two frames"));
    }
    preview.write_costs(output)?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub settings: VideoSettings,
    pub frames: u32,
    pub quality: Option<QualityStats>,
}

/// Encode a YUV4MPEG2 stream with progressive, square-pixel `C420mpeg2`
/// frames in limited range. The default transfer function is BT.709.
/// A header tag `XTRANSFER=SRGB` identifies sRGB transfer.
pub fn encode_y4m(
    input: impl BufRead,
    output: impl Write + Seek,
    qp: u8,
) -> Result<VideoInfo, EncodeError> {
    encode_y4m_with_chroma_qp_offset(input, output, qp, 0)
}

/// Encode Y4M with a separate QP offset for both chroma planes.
pub fn encode_y4m_with_chroma_qp_offset(
    mut input: impl BufRead,
    output: impl Write + Seek,
    qp: u8,
    chroma_qp_offset: i8,
) -> Result<VideoInfo, EncodeError> {
    let mut line = String::new();
    if !read_line(&mut input, &mut line)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let settings = parse_header(&line, qp)?;
    let luma = settings.luma_length()?;
    let mut frame = vec![0; luma + luma / 2];
    let mut next = Vec::new();
    let mut writer = Encoder::new_with_chroma_qp_offset(output, settings, chroma_qp_offset)?;
    let mut frames = 0u32;
    let mut have_frame = read_frame(&mut input, &mut line, &mut frame)?;
    while have_frame {
        let mut repeats = 0;
        let mut buffered = false;
        let mut eof = false;
        writer.push_with_preview(planes(&frame, luma), false, |limit| {
            next.resize(frame.len(), 0);
            for _ in 0..limit {
                if !read_frame(&mut input, &mut line, &mut next)? {
                    eof = true;
                    break;
                }
                if frame != next {
                    buffered = true;
                    return Ok(if nearly_held(&frame, &next, luma) {
                        Preview::Held
                    } else {
                        Preview::Changed(planes(&next, luma))
                    });
                }
                repeats += 1;
            }
            Ok(if repeats > 0 {
                Preview::Held
            } else {
                Preview::Unavailable
            })
        })?;
        frames += 1;
        // Preview already compared the three planes of these frames.
        for _ in 0..repeats {
            writer.push_with_preview(planes(&frame, luma), true, |_| Ok(Preview::Unavailable))?;
            frames += 1;
        }
        have_frame = if buffered {
            std::mem::swap(&mut frame, &mut next);
            true
        } else {
            !eof && read_frame(&mut input, &mut line, &mut frame)?
        };
    }
    writer.finish()?;
    Ok(VideoInfo { settings, frames, quality: None })
}

fn nearly_held(frame: &[u8], next: &[u8], luma: usize) -> bool {
    // Recompressed screen captures can differ in a few luma samples even
    // when the display is held. Use the finer keyframe search, and still
    // encode the changed raster as its own frame.
    let mut remaining = luma.div_ceil(4_096);
    for (before, after) in frame[..luma].chunks(32).zip(next[..luma].chunks(32)) {
        if before == after {
            continue;
        }
        for (&a, &b) in before.iter().zip(after) {
            match a.abs_diff(b) {
                0 => {}
                1..=3 if remaining != 0 => remaining -= 1,
                _ => return false,
            }
        }
    }
    frame[luma..] == next[luma..] && frame[luma..].iter().all(|&sample| sample == 128)
}

fn planes(frame: &[u8], luma: usize) -> [&[u8]; 3] {
    let (y, chroma) = frame.split_at(luma);
    let (cb, cr) = chroma.split_at(luma / 4);
    [y, cb, cr]
}

fn fill_reorder_buffer(
    input: &mut impl BufRead, line: &mut String, buffers: &mut Vec<Vec<u8>>,
    length: usize, target: usize, pending: &mut usize, eof: &mut bool,
) -> Result<(), EncodeError> {
    while *pending < target && !*eof {
        if *pending == buffers.len() {
            buffers.push(vec![0; length]);
        }
        if read_frame(input, line, &mut buffers[*pending])? {
            *pending += 1;
        } else {
            *eof = true;
        }
    }
    Ok(())
}

fn read_frame(
    input: &mut impl BufRead,
    line: &mut String,
    frame: &mut [u8],
) -> Result<bool, EncodeError> {
    if !read_line(input, line)? {
        return Ok(false);
    }
    if line.trim_ascii_end() != "FRAME" {
        return Err(EncodeError::Y4m("expected a FRAME marker without options"));
    }
    input.read_exact(frame)?;
    Ok(true)
}

fn read_line(input: &mut impl BufRead, line: &mut String) -> Result<bool, EncodeError> {
    line.clear();
    let read = input.take(1025).read_line(line)?;
    if read == 0 {
        return Ok(false);
    }
    if read > 1024 || !line.ends_with('\n') {
        return Err(EncodeError::Y4m("overlong or truncated header line"));
    }
    Ok(true)
}

fn parse_header(line: &str, qp: u8) -> Result<VideoSettings, EncodeError> {
    let mut fields = line.split_ascii_whitespace();
    if fields.next() != Some("YUV4MPEG2") {
        return Err(EncodeError::Y4m("missing YUV4MPEG2 signature"));
    }
    let (mut width, mut height, mut rate) = (None, None, None);
    let (mut chroma, mut scan, mut aspect) = (None, None, None);
    let (mut range, mut transfer) = (None, None);
    for field in fields {
        if let Some(value) = field.strip_prefix("XCOLORRANGE=") {
            set_once(&mut range, value)?;
        } else if let Some(value) = field.strip_prefix("XTRANSFER=") {
            set_once(&mut transfer, value)?;
        } else {
            let (tag, value) = field
                .split_at_checked(1)
                .ok_or(EncodeError::Y4m("invalid tag"))?;
            match tag {
                "W" => set_once(&mut width, value)?,
                "H" => set_once(&mut height, value)?,
                "F" => set_once(&mut rate, value)?,
                "C" => set_once(&mut chroma, value)?,
                "I" => set_once(&mut scan, value)?,
                "A" => set_once(&mut aspect, value)?,
                "X" => {} // Optional application metadata.
                _ => return Err(EncodeError::Y4m("invalid stream tag")),
            }
        }
    }
    if !matches!(chroma, Some("420mpeg2" | "420" | "420jpeg"))
        || scan != Some("p")
        || !matches!(aspect, None | Some("1:1" | "0:0"))
        || !matches!(range, None | Some("LIMITED" | "FULL"))
    {
        return Err(EncodeError::Y4m(
            "expected progressive 4:2:0 frames with square pixels",
        ));
    }
    let color_range = match range {
        Some("FULL") => ColorRange::Full,
        _ => ColorRange::Limited,
    };
    let transfer = match transfer {
        None | Some("BT709") => Transfer::Bt709,
        Some("SRGB") => Transfer::Srgb,
        _ => return Err(EncodeError::Y4m("expected BT.709 or sRGB transfer")),
    };
    let (num, den) = rate
        .and_then(|field| field.split_once(':'))
        .ok_or(EncodeError::FrameRate)?;
    let integer = |value: Option<&str>| {
        value
            .and_then(|value| value.parse::<u32>().ok())
            .ok_or(EncodeError::Y4m("missing or invalid frame dimensions"))
    };
    Ok(VideoSettings {
        width: integer(width)?,
        height: integer(height)?,
        frame_rate_num: num.parse().map_err(|_| EncodeError::FrameRate)?,
        frame_rate_den: den.parse().map_err(|_| EncodeError::FrameRate)?,
        transfer,
        qp,
        rotation: Rotation::Deg0,
        color_space: None,
        color_range,
    })
}

fn set_once<'a>(field: &mut Option<&'a str>, value: &'a str) -> Result<(), EncodeError> {
    if field.replace(value).is_some() {
        return Err(EncodeError::Y4m("duplicate stream tag"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{AnchorGroup, ReorderedOptions, encode_reordered_with_options, nearly_held};
    use std::io::Cursor;

    #[test]
    fn spool_replays_partial_chunks_and_enforces_exact_limit() {
        use super::{GrowingSpool, TempMediaSpool, publish_chunks};
        use std::io::Read;
        let bytes = (0..(1 << 20) + 77).map(|i| i as u8).collect::<Vec<_>>();
        let (spool, file) = TempMediaSpool::create().unwrap();
        let path = spool.path.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut first = GrowingSpool {
            reader: std::fs::File::open(&path).unwrap(), available: 0, updates: rx,
        };
        publish_chunks(&bytes[..], file, tx, bytes.len() as u64).unwrap();
        let mut data = Vec::new();
        first.read_to_end(&mut data).unwrap();
        assert_eq!(data, bytes);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(first);
        drop(spool);
        assert!(!path.exists());

        let (_spool, file) = TempMediaSpool::create().unwrap();
        let (tx, _rx) = std::sync::mpsc::channel();
        assert!(matches!(publish_chunks(&bytes[..], file, tx, bytes.len() as u64 - 1),
                         Err(crate::EncodeError::Y4m(_))));
    }

    #[test]
    fn spool_signals_eof_on_producer_failure() {
        use super::{TempMediaSpool, publish_chunks};
        use std::io::{self, Read};
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        let (_spool, file) = TempMediaSpool::create().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(matches!(publish_chunks(Broken, file, tx, 128),
                         Err(crate::EncodeError::Io(e)) if e.kind() == io::ErrorKind::BrokenPipe));
        assert!(rx.recv().is_err());
    }

    #[test]
    fn held_preview_accepts_sparse_luma_noise_but_rejects_edits() {
        let luma = 4096;
        let frame = vec![128; luma + luma / 2];
        let mut next = frame.clone();
        next[3] = 131;
        assert!(nearly_held(&frame, &next, luma));
        next[100] = 127;
        assert!(!nearly_held(&frame, &next, luma));
        next[100] = 128;
        next[3] = 132;
        assert!(!nearly_held(&frame, &next, luma));
        next[3] = 128;
        next[luma] = 127;
        assert!(!nearly_held(&frame, &next, luma));
    }

    #[test]
    fn capped_anchor_groups_match_serial_at_eof_and_key_boundaries() {
        use crate::preset::{TuningTable, enter_tuning_scope};

        let encode = |frames, budget| {
            let tuning = TuningTable::from_map([
                ("R108_HIERARCHY", "1"), ("R117_REFERENCES", "1"),
                ("R117_B_PARALLEL", "1"), ("R147_WORKERS", "4"),
                ("R139_HORIZON", "2"), ("R159_ANCHOR_SPLIT", "8,4,100,100,3,0,full"),
                ("R213_B_SHARED", "1"), ("R224_ANCHOR_ONLY", "1"),
                ("R224_PAIR_MIB", budget),
            ].into_iter().map(|(k, v)| (k.to_owned(), v.to_owned())).collect());
            let _scope = enter_tuning_scope(Some(tuning));
            let policy = crate::heic::AnchorIntervals::read().unwrap();
            assert!(!policy.can_split_group(4));
            assert!(policy.can_split_group(5));
            let mut input = b"YUV4MPEG2 W32 H32 F8:1 Ip A1:1 C420mpeg2\n".to_vec();
            for frame in 0..frames {
                input.extend_from_slice(b"FRAME\n");
                input.extend((0..1024).map(|p| (16 + (5 * p + 13 * frame) % 220) as u8));
                input.extend_from_slice(&[128; 512]);
            }
            let mut output = Cursor::new(Vec::new());
            encode_reordered_with_options(&input[..], &mut output, ReorderedOptions {
                anchor_interval: 4, track_quality: true, terminal_disposable_qp: 1,
                ..ReorderedOptions::default()
            }).unwrap();
            output.into_inner()
        };
        for frames in [9, 12, 13, 16, 26] {
            assert_eq!(encode(frames, "0"), encode(frames, "64"), "{frames} frames");
        }
    }

    #[test]
    fn planned_qp_applies_only_to_a_complete_group() {
        let encode = |frame_count, offset| {
            let mut input = b"YUV4MPEG2 W16 H16 F24:1 Ip A1:1 C420mpeg2\n".to_vec();
            for frame in 0..frame_count {
                input.extend_from_slice(b"FRAME\n");
                input.extend((0..256).map(|p| (16 + (4 * p + 7 * frame) % 220) as u8));
                input.extend_from_slice(&[128; 128]);
            }
            let mut output = Cursor::new(Vec::new());
            encode_reordered_with_options(
                &input[..], &mut output,
                ReorderedOptions {
                    anchor_groups: &[AnchorGroup { frames: 2, qp_offset: offset }],
                    ..ReorderedOptions::default()
                },
            ).unwrap();
            output.into_inner()
        };
        assert_ne!(encode(3, 0), encode(3, 2));
        assert_eq!(encode(2, 0), encode(2, 2));
    }
}

pub fn encode_reordered(
    input: impl BufRead,
    output: impl Write + Seek,
    qp: u8,
    chroma_qp_offset: i8,
    group: u8,
    deltas: [i8; 2],
) -> Result<VideoInfo, EncodeError> {
    encode_reordered_with_budget(input, output, qp, chroma_qp_offset, group, deltas, false)
}

pub fn encode_reordered_with_budget(
    input: impl BufRead,
    output: impl Write + Seek,
    qp: u8,
    chroma_qp_offset: i8,
    group: u8,
    deltas: [i8; 2],
    reference_budget: bool,
) -> Result<VideoInfo, EncodeError> {
    encode_reordered_with_options(input, output, ReorderedOptions {
        qp,
        chroma_qp_offset,
        anchor_interval: group,
        inter_qp_offsets: deltas,
        reference_budget,
        ..ReorderedOptions::default()
    })
}

/// A planned reference interval and the QP change for its final picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorGroup {
    pub frames: u8,
    pub qp_offset: i8,
}

/// Per-encode settings for a reordered video track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReorderedOptions<'a> {
    pub qp: u8,
    pub chroma_qp_offset: i8,
    /// Optional explicit IDR keyframe QP offset (overrides `R112_I` when `Some`).
    pub idr_qp_offset: Option<i8>,
    pub anchor_interval: u8,
    /// Optional group decisions following each keyframe. The default interval
    /// applies after the plan ends. A truncated group uses its normal QP.
    pub anchor_groups: &'a [AnchorGroup],
    /// Optional per-role quantization changes aligned to the explicit group plan.
    pub group_quantization: &'a [GroupQuantization],
    /// Offsets for group anchors and B pictures, in that order.
    pub inter_qp_offsets: [i8; 2],
    pub reference_budget: bool,
    pub reference_budget_model: crate::heic::ReferenceBudgetModel,
    /// Estimate a separate Cb and Cr QP for short compound reference pictures.
    pub reference_chroma_budget: bool,
    /// Estimate the regional budget at the anchor's planned slice QP.
    pub estimate_at_anchor_qp: bool,
    /// Measure the disposable B preview at a 960-pixel longest edge.
    pub scaled_leaf_preview: bool,
    /// QP step for disposable pictures in the terminal hierarchical B group.
    pub terminal_disposable_qp: i8,
    /// Optional display rotation written into the MP4 `tkhd` matrix.
    pub rotation: Rotation,
    /// Optional explicit CICP colour space override.
    pub color_space: Option<ColorSpace>,
    /// Optional explicit colour range override.
    pub color_range: Option<ColorRange>,
    /// Optional passthrough audio tracks, rotation, and `udta` boxes to mux.
    pub container_metadata: Option<&'a ContainerMetadata>,
    /// Record exact in-encoder reconstructed PSNR and SSIM in `VideoInfo::quality`.
    pub track_quality: bool,
    /// When true (with `track_quality`), also compute sampled non-IDR SSIMULACRA2 scores.
    pub track_ssimulacra2: bool,
}

impl Default for ReorderedOptions<'_> {
    fn default() -> Self {
        Self {
            qp: 28,
            chroma_qp_offset: 0,
            idr_qp_offset: None,
            anchor_interval: 2,
            anchor_groups: &[],
            group_quantization: &[],
            inter_qp_offsets: [-1; 2],
            reference_budget: false,
            reference_budget_model: crate::heic::ReferenceBudgetModel::default(),
            reference_chroma_budget: false,
            estimate_at_anchor_qp: false,
            scaled_leaf_preview: false,
            terminal_disposable_qp: 0,
            rotation: Rotation::Deg0,
            color_space: None,
            color_range: None,
            container_metadata: None,
            track_quality: false,
            track_ssimulacra2: false,
        }
    }
}

/// Early-abort criteria for multi-pass perceptual quality search.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassAbortPolicy {
    pub target_s2: f64,
    pub allow_over_abort: bool,
}

/// Outcome of a single rate-control pass.
pub(crate) enum PassOutcome {
    Completed(VideoInfo),
    Aborted {
        frames_encoded: u32,
        s2_count: u32,
        s2_mean: f64,
    },
}

pub fn encode_reordered_with_options(
    input: impl BufRead,
    output: impl Write + Seek,
    reorder: ReorderedOptions<'_>,
) -> Result<VideoInfo, EncodeError> {
    encode_pass(input, output, reorder, None)
}

pub(crate) fn encode_pass(
    input: impl BufRead,
    output: impl Write + Seek,
    reorder: ReorderedOptions<'_>,
    cache: Option<std::sync::Arc<crate::heic::ScoreCache>>,
) -> Result<VideoInfo, EncodeError> {
    match encode_pass_with_abort(input, output, reorder, cache, None)? {
        PassOutcome::Completed(info) => Ok(info),
        PassOutcome::Aborted { .. } => unreachable!("early abort disabled"),
    }
}

pub(crate) fn encode_pass_with_abort(
    mut input: impl BufRead,
    mut output: impl Write + Seek,
    reorder: ReorderedOptions<'_>,
    cache: Option<std::sync::Arc<crate::heic::ScoreCache>>,
    abort_policy: Option<PassAbortPolicy>,
) -> Result<PassOutcome, EncodeError> {
    use super::mp4;
    use crate::heic::{AdaptiveOptions, AnchorIntervals, ReorderedGroup, VideoPictures};
    let ReorderedOptions {
        qp, chroma_qp_offset, idr_qp_offset, anchor_interval: group, anchor_groups, group_quantization,
        inter_qp_offsets: deltas,
        reference_budget, reference_budget_model, reference_chroma_budget, estimate_at_anchor_qp,
        scaled_leaf_preview, terminal_disposable_qp,
        rotation, color_space, color_range, container_metadata, track_quality, track_ssimulacra2,
    } = reorder;
    if !(1..=64).contains(&group) {
        return Err(EncodeError::Y4m("unsupported anchor interval"));
    }
    if anchor_groups.iter().any(|entry| {
        !(1..=group).contains(&entry.frames) || !(-4..=4).contains(&entry.qp_offset)
    }) {
        return Err(EncodeError::Y4m("invalid anchor group interval or QP offset"));
    }
    if !group_quantization.is_empty() && (group_quantization.len() != anchor_groups.len()
        || group_quantization.iter().any(|&entry| !entry.valid()))
    {
        return Err(EncodeError::Y4m("quantization must align with the explicit anchor groups"));
    }
    let mut trials = group_trials::Trials::read()?;
    if trials.is_some() && (anchor_groups.is_empty() || !group_quantization.is_empty()) {
        return Err(EncodeError::Y4m("group trials require an unmodified explicit group plan"));
    }
    let nominal_span = crate::preset::tuning_var("R322_NOMINAL_SPAN").ok()
        .and_then(|value| value.parse::<u8>().ok())
        .filter(|span| (1..=group).contains(span)).unwrap_or(group);
    let mut line = String::new();
    if !read_line(&mut input, &mut line)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let mut settings = parse_header(&line, qp)?;
    if rotation != Rotation::Deg0 {
        settings.rotation = rotation;
    }
    if color_space.is_some() {
        settings.color_space = color_space;
    }
    if let Some(range) = color_range {
        settings.color_range = range;
    }
    let luma = settings.luma_length()?;
    // HEVC level 4.1 bounds the decoded pictures a decoder holds by picture size; a B hierarchy
    // deeper than it allows is coded in shorter anchor intervals.
    let group = group.min(crate::heic::longest_reordered_interval(
        settings.width.next_multiple_of(8) as usize * settings.height.next_multiple_of(8) as usize,
    ));
    let group = if anchor_groups.is_empty() {
        let max_gop_span = crate::preset::tuning_var("R499_MAX_GOP_SPAN")
            .ok()
            .and_then(|value| value.parse::<u8>().ok())
            .filter(|&span| (4..=32).contains(&span))
            .unwrap_or(group);
        group.min(max_gop_span)
    } else {
        group
    };
    let nominal_span = nominal_span.min(group);
    if anchor_groups.iter().any(|entry| entry.frames > group) {
        return Err(EncodeError::Y4m("anchor interval exceeds the HEVC level's picture buffer"));
    }
    let length = luma + luma / 2;
    let mut options = AdaptiveOptions::default();
    options.picture.chroma_qp_offsets = [chroma_qp_offset; 2];
    options.scaled_leaf_preview = scaled_leaf_preview;
    options.reference_chroma_budget = reference_chroma_budget;
    if crate::heic::matched_video_qp().is_some() {
        options.adaptive_qp = false;
    }
    let mut pictures = VideoPictures::new(settings.width, settings.height, settings.color(), qp, options)?;
    if reference_budget {
        pictures.enable_reference_budget(reference_budget_model);
    }
    if idr_qp_offset.is_some() {
        pictures.set_idr_qp_offset(idr_qp_offset);
    }
    if track_quality {
        pictures.enable_quality_tracking(track_ssimulacra2, cache);
    }
    let configured_interval = crate::preset::tuning_var("R126_KEYINT_SECS").ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&seconds| (2..=10).contains(&seconds));
    let seconds = configured_interval.unwrap_or(2);
    let capacity = configured_interval.map_or(120, |_| u64::from(u8::MAX));
    let key_interval = (seconds * u64::from(settings.frame_rate_num))
        .div_ceil(u64::from(settings.frame_rate_den)).min(capacity) as u8;
    if output.seek(SeekFrom::End(0))? != 0 {
        return Err(EncodeError::NonemptyOutput);
    }
    output.write_all(mp4::FILE_TYPE)?;
    output.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
    let explicit_plan = !anchor_groups.is_empty();
    let hierarchy = explicit_plan || crate::preset::tuning_var_os("R108_HIERARCHY").is_some();
    let replay_groups: Vec<AnchorGroup> = if hierarchy && !explicit_plan {
        crate::preset::tuning_var("R153_SPANS").ok().and_then(|value| {
            value.split(',').map(|part| {
                let frames = part.parse::<u8>().ok().filter(|n| (1..=group).contains(n))?;
                Some(AnchorGroup { frames, qp_offset: 0 })
            }).collect()
        }).unwrap_or_default()
    } else {
        Vec::new()
    };
    let planned_groups = if explicit_plan { anchor_groups } else { &replay_groups };
    let planned_qp = |plan: Option<AnchorGroup>, count| {
        explicit_plan.then(|| plan.filter(|entry| usize::from(entry.frames) == count)
            .map_or(0, |entry| entry.qp_offset))
    };
    let group_quality = |index: usize, plan: Option<AnchorGroup>, count: usize| {
        plan.filter(|entry| usize::from(entry.frames) == count)
            .and_then(|_| group_quantization.get(index)).copied().unwrap_or_default()
    };
    let mut planned_index = 0;
    let short_tail = crate::preset::tuning_var("R149_TAIL_PARTITION").ok().and_then(|value| {
        let (span, maximum) = value.split_once(',')?;
        let span = span.parse::<usize>().ok()?;
        let maximum = maximum.parse::<usize>().ok()?;
        (span >= 2 && maximum > span && maximum < usize::from(group)).then_some((span, maximum))
    });
    let balanced_tail = crate::preset::tuning_var("R181_BALANCED_TAIL").ok().and_then(|value| {
        let mut parts = value.split(',');
        let min = parts.next()?.parse::<usize>().ok()?;
        let max = parts.next()?.parse::<usize>().ok()?;
        let plan_end = match parts.next()? {
            "planned" => true,
            "short" => false,
            _ => return None,
        };
        (hierarchy && short_tail.is_none() && 4 <= min && min <= max && max < usize::from(group))
            .then_some((min..=max, plan_end))
    });
    let ahead = if hierarchy && group > 1 {
        crate::preset::tuning_var("R139_HORIZON").ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0)
            .min(usize::from(group))
            .min((24 * 1024 * 1024) / length)
    } else {
        0
    };
    let anchor_intervals = if hierarchy && planned_groups.is_empty() && short_tail.is_none() {
        AnchorIntervals::read()
    } else {
        None
    };
    let read_ahead = if let Some(policy) = anchor_intervals {
        ahead.max(usize::from(group).min(policy.read_ahead_bytes / length))
    } else {
        ahead
    };
    let pair_mib_frames = if hierarchy && short_tail.is_none() && VideoPictures::can_pair_groups() {
        crate::preset::tuning_var("R224_PAIR_MIB").ok().and_then(|value| value.parse::<usize>().ok())
            .map_or(0, |mib| mib.min(64) * 1024 * 1024 / length)
    } else {
        0
    };
    // At level 4.1 with dual references a 1080p group can be capped at
    // four frames. If no adaptive split is legal, the next anchor can
    // overlap the current B pictures. Keep the original EOF probe.
    let pair_capacity = match anchor_intervals {
        Some(policy) if read_ahead == 0 || policy.can_split_group(usize::from(group)) => 0,
        _ => pair_mib_frames,
    };
    // Donors are drawn from this key interval and remain in the reorder
    // queue so the ordinary encoding path consumes each source only once.
    let filter_key = key_interval > 2 && length <= 8 * 1024 * 1024
        && VideoPictures::uses_idr_source_filter();
    let first_span = usize::from(planned_groups.first().map_or(group, |entry| entry.frames));
    let key_reference_span = (hierarchy && !filter_key && VideoPictures::uses_key_reference_budget()
        && (2..usize::from(key_interval)).contains(&first_span)
        && first_span < (24 * 1024 * 1024) / length).then_some(first_span);
    let mut follow_up: Option<(usize, u8)> = None;
    let mut terminal_follow_up = None;
    let mut buffers = Vec::with_capacity(usize::from(group) + read_ahead);
    let mut sync = Vec::new();
    let mut sizes = Vec::new();
    let mut offsets = Vec::new();
    let mut poc = key_interval - 1;
    let mut pending = 0;
    let mut eof = false;
    let mut previous_luma = (crate::preset::tuning_var("R173_LEAF_FILTER").as_deref() == Ok("1"))
        .then(|| vec![0_u8; luma]);
    let step = i32::try_from(settings.frame_rate_den).map_err(|_| EncodeError::ContainerSize)?;
    let mut append = |sample: Vec<u8>, offset: i32, key: bool| -> Result<(), EncodeError> {
        let size = u32::try_from(sample.len()).map_err(|_| EncodeError::ContainerSize)?;
        output.write_all(&sample)?;
        sizes.push(size);
        offsets.push(offset.checked_mul(step).ok_or(EncodeError::ContainerSize)?);
        if key {
            sync.push(sizes.len() as u32);
        }
        Ok(())
    };
    loop {
        let key = poc + 1 == key_interval;
        let before_key = usize::from(key_interval - poc - 1);
        let planned_group = planned_groups.get(planned_index).copied();
        let planned = planned_group.map(|entry| usize::from(entry.frames));
        let follow = follow_up.take();
        let terminal_follow = terminal_follow_up.take();
        let slots = if key {
            1
        } else {
            follow.map(|(span, _)| span).or(planned).unwrap_or(usize::from(group)).min(before_key)
        };
        let target = if key {
            slots + key_reference_span.unwrap_or(2 * usize::from(filter_key))
        } else {
            (slots + read_ahead).min(before_key)
        };
        fill_reorder_buffer(&mut input, &mut line, &mut buffers, length, target, &mut pending, &mut eof)?;
        if pending == 0 {
            break;
        }
        let count = pending.min(slots);
        let ordinary_count = short_tail
            .filter(|&(span, maximum)| hierarchy && !key && eof && pending <= slots
                && (!explicit_plan || planned.is_none())
                && (span + 1..=maximum).contains(&count))
            .map_or(count, |(span, _)| span);
        let terminal_split = balanced_tail.as_ref().filter(|(range, _)| {
            !key && eof && pending == count && planned.is_none()
                && follow.is_none() && terminal_follow.is_none() && range.contains(&count)
        }).map(|(_, planned)| (count.div_ceil(2), *planned));
        let horizon = pending.min(2 * slots);
        // Keep the configured read-ahead window even if this policy only
        // observes choices and no trace was requested.
        let revised = anchor_intervals
            .filter(|policy| !key && follow.is_none() && policy.prices_intervals())
            .and_then(|policy| {
                let end = if horizon > slots && (eof && horizon == pending || horizon == before_key) {
                    horizon
                } else if policy.split_full && pending >= slots && slots == usize::from(group) {
                    slots
                } else {
                    return None;
                };
                let frames = buffers[..end].iter().map(Vec::as_slice).collect::<Vec<_>>();
                let left = pictures.choose_anchor_interval(&frames, slots, policy)?;
                let right_quantizer_span = if end == slots { slots } else { end - slots };
                Some((left, end - left, right_quantizer_span as u8))
            });
        let count = terminal_split.map_or_else(|| revised.map_or(ordinary_count, |plan| plan.0), |(count, _)| count);
        terminal_follow_up = terminal_split.map(|(_, plan_end)| plan_end);
        if let Some((left, _)) = terminal_split {
            if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                eprintln!("R181_TAIL_SPLIT {poc} {left} {}", pending - left);
            }
        }
        if let Some((_, right, quantizer_span)) = revised {
            follow_up = Some((right, quantizer_span));
        }
        let mut consumed = count;
        if key {
            let sample = if filter_key && pending >= 3 {
                let source = std::array::from_fn(|i| planes(&buffers[i], luma));
                pictures.encode_idr_with_source_filter(source)?
            } else if let Some(span) = key_reference_span.filter(|&span| span < pending) {
                let donors = [&buffers[span.div_ceil(2)][..luma], &buffers[span][..luma]];
                pictures.encode_idr_with_reference_budget(planes(&buffers[0], luma), donors, span)?
            } else {
                pictures.encode_idr(planes(&buffers[0], luma))?
            };
            if let Some(trials) = &mut trials {
                trials.start(&pictures, &sample, &buffers[0])?;
            }
            append(sample, 0, true)?;
            poc = 0;
            planned_index = 0;
        } else {
            let visible_end = if terminal_split.is_some() {
                pending.min(count + read_ahead)
            } else if anchor_intervals.is_some() {
                let visible_span = if revised.is_some() || follow.is_some() { count } else { slots };
                pending.min(visible_span + ahead)
            } else {
                pending
            };
            // Preserve each group's lookahead window and EOF state
            // before reading any pixels for subsequent pipelined groups.
            struct ChainedSpec {
                start: usize,
                end: usize,
                visible_end: usize,
                planned_span: bool,
                quantizer_span: Option<u8>,
                anchor_qp_offset: Option<i8>,
                group_quantization: GroupQuantization,
                p_delta: i8,
                ends: bool,
                extra: Option<usize>,
            }
            let filter_index = |end, span| (end < before_key
                && VideoPictures::temporal_filter_needs_next(span)).then_some(end);
            let first_ends = eof && pending == count;
            let first_quality = group_quality(planned_index, planned_group, count);
            let [mut p_delta, b_delta] = deltas;
            if revised.is_some() {
                p_delta = p_delta.saturating_add(anchor_intervals.unwrap().first_delta);
            }
            let mut chain = vec![ChainedSpec {
                start: 0,
                end: count,
                visible_end,
                planned_span: planned == Some(count) || terminal_split.is_some() || terminal_follow == Some(true),
                quantizer_span: revised.map(|_| slots as u8).or_else(|| follow.map(|(_, span)| span)),
                anchor_qp_offset: planned_qp(planned_group, count),
                group_quantization: first_quality,
                p_delta,
                ends: first_ends,
                extra: filter_index(count, count),
            }];
            let mut next_plan_idx = planned_index + usize::from(planned.is_some());
            if let Some((_, right, right_qspan)) = revised {
                if pair_mib_frames > count && before_key > count && !first_ends && count + right <= before_key {
                    let next_before_key = before_key - count;
                    let target = count + (right + read_ahead).min(next_before_key);
                    let fits = if eof { pending <= pair_mib_frames } else { target <= pair_mib_frames };
                    if fits {
                        fill_reorder_buffer(&mut input, &mut line, &mut buffers, length, target, &mut pending, &mut eof)?;
                        if pending >= count + right {
                            let end = count + right;
                            let next_visible = pending.min(end + ahead);
                            let next_ends = eof && pending == end;
                            chain.push(ChainedSpec {
                                start: count,
                                end,
                                visible_end: next_visible,
                                planned_span: false,
                                quantizer_span: Some(right_qspan),
                                anchor_qp_offset: None,
                                group_quantization: GroupQuantization::default(),
                                p_delta: deltas[0],
                                ends: next_ends,
                                extra: filter_index(end, right),
                            });
                            consumed = end;
                            follow_up = None;
                        }
                    }
                }
            } else {
                const MAX_CHAIN_GROUPS: usize = 4;
                while chain.len() < MAX_CHAIN_GROUPS
                    && pair_capacity > consumed
                    && before_key > consumed
                    && !chain.last().unwrap().ends
                {
                    let next_before_key = before_key - consumed;
                    let next_plan = planned_groups.get(next_plan_idx).copied();
                    let next_planned = next_plan.map(|entry| usize::from(entry.frames));
                    let next_slots = next_planned.unwrap_or(usize::from(group)).min(next_before_key);
                    let target = consumed + (next_slots + read_ahead).min(next_before_key);
                    let fits = if eof { pending <= pair_capacity } else { target <= pair_capacity };
                    if !fits {
                        break;
                    }
                    fill_reorder_buffer(&mut input, &mut line, &mut buffers, length, target, &mut pending, &mut eof)?;
                    let available = pending - consumed;
                    if available == 0 {
                        break;
                    }
                    let ordinary = available.min(next_slots);
                    let split = balanced_tail.as_ref().filter(|(range, _)| {
                        eof && available == ordinary && next_planned.is_none()
                            && terminal_follow_up.is_none() && range.contains(&ordinary)
                    }).map(|(_, as_planned)| (ordinary.div_ceil(2), *as_planned));
                    let next_count = split.map_or(ordinary, |(left, _)| left);
                    let start = consumed;
                    let end = start + next_count;
                    let next_visible = if split.is_some() {
                        pending.min(end + read_ahead)
                    } else if anchor_intervals.is_some() {
                        // Adaptive lookahead may read more than the encoder
                        // is allowed to see for this individual group.
                        pending.min(start + next_slots + ahead)
                    } else {
                        pending
                    };
                    let planned_span = next_planned == Some(next_count) || split.is_some()
                        || terminal_follow_up == Some(true);
                    let next_quality = group_quality(next_plan_idx, next_plan, next_count);
                    let next_ends = eof && pending == end;
                    chain.push(ChainedSpec {
                        start,
                        end,
                        visible_end: next_visible,
                        planned_span,
                        quantizer_span: None,
                        anchor_qp_offset: planned_qp(next_plan, next_count),
                        group_quantization: next_quality,
                        p_delta: deltas[0],
                        ends: next_ends,
                        extra: filter_index(end, next_count),
                    });
                    terminal_follow_up = split.map(|(_, plan_end)| plan_end);
                    consumed = end;
                    next_plan_idx += usize::from(next_planned.is_some());
                }
            }
            // Keep the rate-control window and the group plan fixed. The filter
            // can see one more source picture than those decisions can use.
            if let Some(index) = chain.iter().filter_map(|spec| spec.extra).max() {
                fill_reorder_buffer(&mut input, &mut line, &mut buffers, length, index + 1, &mut pending, &mut eof)?;
            }
            let filter_frame = |index: Option<usize>| {
                index.filter(|&index| index < pending).map(|index| buffers[index].as_slice())
            };
            let reorder_depth = (group - 1).checked_ilog2().map_or(0, |depth| depth as u8 + 1);
            let frame_slices: Vec<Vec<&[u8]>> = chain
                .iter()
                .map(|spec| buffers[spec.start..spec.end].iter().map(Vec::as_slice).collect())
                .collect();
            let following_slices: Vec<Vec<&[u8]>> = chain
                .iter()
                .map(|spec| buffers[spec.end..spec.visible_end].iter().map(Vec::as_slice).collect())
                .collect();
            let mut reordered_groups = Vec::with_capacity(chain.len());
            for (idx, spec) in chain.iter().enumerate() {
                let prev_luma = if idx == 0 {
                    previous_luma.as_deref()
                } else {
                    previous_luma.as_ref().map(|_| &buffers[spec.start - 1][..luma])
                };
                let grp = ReorderedGroup {
                    frames: &frame_slices[idx],
                    following: &following_slices[idx],
                    filter_following: filter_frame(spec.extra),
                    previous_poc: poc + spec.start as u8,
                    depth: reorder_depth,
                    sizes: [spec.p_delta, b_delta],
                    hierarchy,
                    planned_span: spec.planned_span,
                    quantizer_span: spec.quantizer_span,
                    anchor_qp_offset: spec.anchor_qp_offset,
                    group_quantization: spec.group_quantization,
                    nominal_span,
                    estimate_at_anchor_qp,
                    terminal_disposable_qp,
                    previous_luma: prev_luma,
                    end_of_input: spec.ends,
                };
                if let Some(trials) = &mut trials {
                    trials.capture(grp)?;
                }
                reordered_groups.push(grp);
            }
            if reordered_groups.len() >= 2 {
                for samples in pictures.encode_reordered_chain(reordered_groups)? {
                    for (i, (display, sample)) in samples.into_iter().enumerate() {
                        append(sample, display as i32 - i as i32, false)?;
                    }
                }
            } else {
                for (i, (display, sample)) in pictures.encode_reordered_group(reordered_groups.pop().unwrap())?.into_iter().enumerate() {
                    append(sample, display as i32 - i as i32, false)?;
                }
            }
            poc += consumed as u8;
            planned_index = next_plan_idx;
        }
        if let Some(previous) = &mut previous_luma {
            previous.copy_from_slice(&buffers[consumed - 1][..luma]);
        }
        if pending > consumed {
            buffers[..pending].rotate_left(consumed);
        }
        pending -= consumed;
        if let Some(policy) = abort_policy
            && (!eof || pending > 0)
        {
            let (s2_count, s2_mean) = pictures.s2_progress();
            let clearly_under = (s2_count >= 4 && s2_mean < policy.target_s2 - 2.0)
                || (s2_count >= 8 && s2_mean < policy.target_s2 - 1.2);
            let clearly_over = policy.allow_over_abort
                && s2_count >= 5
                && s2_mean > policy.target_s2 + 4.0;
            if clearly_under || clearly_over {
                return Ok(PassOutcome::Aborted {
                    frames_encoded: sizes.len() as u32,
                    s2_count,
                    s2_mean,
                });
            }
        }
    }
    if sizes.is_empty() { return Err(EncodeError::EmptyVideo); }
    let quality = pictures.quality_stats();
    if let Some(trials) = trials {
        let parameters = pictures.configuration().to_vec();
        drop(pictures);
        drop(buffers);
        trials.run(settings, &parameters, step)?;
        return finalize_reordered(output, settings, &parameters, &sizes, &sync, &offsets, container_metadata, quality)
            .map(PassOutcome::Completed);
    }
    finalize_reordered(output, settings, pictures.configuration(), &sizes, &sync, &offsets, container_metadata, quality)
        .map(PassOutcome::Completed)
}

#[allow(clippy::too_many_arguments)]
fn finalize_reordered(
    mut output: impl Write + Seek,
    settings: VideoSettings,
    parameters: &[u8],
    sizes: &[u32],
    sync: &[u32],
    offsets: &[i32],
    extras: Option<&ContainerMetadata>,
    quality: Option<QualityStats>,
) -> Result<VideoInfo, EncodeError> {
    use super::mp4;
    let start = mp4::FILE_TYPE.len() as u64;
    let index = if let Some(extras) = extras {
        let mut audio_offsets = Vec::with_capacity(extras.audio_tracks.len());
        for audio in &extras.audio_tracks {
            audio_offsets.push(output.stream_position()?);
            output.write_all(&audio.samples_data)?;
        }
        mp4::movie_with_extras(
            settings,
            parameters,
            sizes,
            sync,
            offsets,
            start + 16,
            &audio_offsets,
            extras,
        )?
    } else {
        mp4::movie(settings, parameters, sizes, sync, offsets)?
    };
    let end = output.stream_position()?;
    output.seek(SeekFrom::Start(start + 8))?;
    output.write_all(&(end - start).to_be_bytes())?;
    output.seek(SeekFrom::Start(end))?;
    output.write_all(&index)?;
    output.flush()?;
    Ok(VideoInfo { settings, frames: sizes.len() as u32, quality })
}

pub(crate) fn parse_y4m_header_and_prefix(
    input: &mut impl BufRead,
    max_frames: usize,
) -> Result<(String, VideoSettings, Vec<Vec<u8>>, bool), EncodeError> {
    let mut header = String::new();
    if !read_line(input, &mut header)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let settings = parse_header(&header, 22)?;
    let luma = settings.luma_length()?;
    let frame_len = luma + luma / 2;
    let limit = max_frames.max(1);
    let mut frames = Vec::with_capacity(limit.min(32));
    let mut line = String::new();
    let mut hit_eof = false;
    while frames.len() < limit {
        let mut buf = vec![0u8; frame_len];
        if !read_frame(input, &mut line, &mut buf)? {
            hit_eof = true;
            break;
        }
        frames.push(buf);
    }
    if frames.is_empty() {
        return Err(EncodeError::EmptyVideo);
    }
    if !hit_eof && input.fill_buf()?.is_empty() {
        hit_eof = true;
    }
    Ok((header, settings, frames, hit_eof))
}

/// Streaming reader that replays a Y4M header and a bounded analyzed frame prefix
/// (freeing each prefix frame as soon as it is consumed) and then reads the
/// remaining Y4M frames directly from the underlying stream without buffering.
pub(crate) struct PrefixedY4mRead<R> {
    header: Cursor<Vec<u8>>,
    prefix: VecDeque<Vec<u8>>,
    current_marker: Cursor<&'static [u8]>,
    current_frame: Option<Cursor<Vec<u8>>>,
    rest: R,
}

impl<R: Read> PrefixedY4mRead<R> {
    pub(crate) fn new(header: String, prefix: Vec<Vec<u8>>, rest: R) -> Self {
        let mut clean = header.trim_end_matches(&['\r', '\n'][..]).as_bytes().to_vec();
        clean.push(b'\n');
        Self {
            header: Cursor::new(clean),
            prefix: VecDeque::from(prefix),
            current_marker: Cursor::new(b""),
            current_frame: None,
            rest,
        }
    }
}

impl<R: Read> Read for PrefixedY4mRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if (self.header.position() as usize) < self.header.get_ref().len() {
            let n = self.header.read(buf)?;
            if n > 0 {
                return Ok(n);
            }
        }
        loop {
            if (self.current_marker.position() as usize) < self.current_marker.get_ref().len() {
                let n = self.current_marker.read(buf)?;
                if n > 0 {
                    return Ok(n);
                }
            }
            if let Some(frame) = self.current_frame.as_mut() {
                let n = frame.read(buf)?;
                if n > 0 {
                    return Ok(n);
                }
                // Free the buffered frame immediately once consumed.
                self.current_frame = None;
            }
            if let Some(next_frame) = self.prefix.pop_front() {
                self.current_marker = Cursor::new(b"FRAME\n");
                self.current_frame = Some(Cursor::new(next_frame));
                continue;
            }
            return self.rest.read(buf);
        }
    }
}

static SPOOL_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_SPOOL_BYTES: u64 = 2 << 30; // 2 GiB hard cap on temporary raw Y4M spool.

/// Owns the temporary path for either replayable Y4M or an encoded MP4 trial.
/// Dropping an aborted or losing pass also removes its spool.
pub(crate) struct TempMediaSpool {
    path: PathBuf,
}

impl TempMediaSpool {
    pub(crate) fn create() -> Result<(Self, File), EncodeError> {
        Self::create_with_extension("y4m")
    }

    pub(crate) fn create_mp4() -> Result<(Self, File), EncodeError> {
        Self::create_with_extension("mp4")
    }

    fn create_with_extension(extension: &str) -> Result<(Self, File), EncodeError> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mut opened = None;
        for _ in 0..16 {
            let seq = SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tinymedia-hevc-spool-{}-{nanos:x}-{seq}.{extension}",
                std::process::id()
            ));
            let mut options = fs::OpenOptions::new();
            options.read(true).write(true).create_new(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
            match options.open(&path) {
                Ok(file) => {
                    opened = Some((Self { path }, file));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        }
        opened.ok_or_else(|| {
            EncodeError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to create unique temporary media spool",
            ))
        })
    }

    /// Keep the (possibly non-Send) decoder on the caller thread. Only byte counts
    /// cross the channel, so a fast decoder never queues raw frames in RAM.
    pub(crate) fn first_pass_with_abort(
        &self,
        mut file: File,
        mut input: impl Read,
        output: &mut (impl Write + Seek + Send),
        options: ReorderedOptions<'_>,
        cache: Option<std::sync::Arc<crate::heic::ScoreCache>>,
        abort_policy: Option<PassAbortPolicy>,
    ) -> Result<PassOutcome, EncodeError> {
        // Avoid a new worker and a second file handle during the copy for
        // small inputs just over the frame-count threshold.
        const LEAD: u64 = 4 << 20;
        let ready = std::io::copy(&mut input.by_ref().take(LEAD), &mut file)?;
        if ready < LEAD {
            file.flush()?;
            return encode_pass_with_abort(self.open_reader()?, output, options, cache, abort_policy);
        }
        let reader = File::open(&self.path)?;
        let (tx, rx) = std::sync::mpsc::channel();
        let tuning = crate::preset::current_tuning();
        std::thread::scope(|scope| {
            let worker = std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(scope, move || {
                let _scope = crate::preset::enter_tuning_scope(tuning);
                let stream = GrowingSpool { reader, available: ready as usize, updates: rx };
                encode_pass_with_abort(
                    BufReader::with_capacity(64 * 1024, stream),
                    output,
                    options,
                    cache,
                    abort_policy,
                )
            })?;
            // Closing the sender on every exit (including I/O errors) wakes
            // a waiting reader. Even if the encoder aborts Pass 1 early, keep
            // draining the stream to disk so subsequent passes read the full clip.
            let copied = publish_chunks(input, file, tx, MAX_SPOOL_BYTES - ready);
            let result = worker.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            copied?;
            result
        })
    }

    pub(crate) fn open_reader(&self) -> std::io::Result<BufReader<File>> {
        Ok(BufReader::with_capacity(64 * 1024, File::open(&self.path)?))
    }
}

// A plain file reader can mistake a temporary end of file for the
// end of a GOP. Publish complete chunks only after write_all succeeds.
struct GrowingSpool {
    reader: File,
    available: usize,
    updates: std::sync::mpsc::Receiver<usize>,
}

impl Read for GrowingSpool {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.available == 0 {
            let Ok(n) = self.updates.recv() else { return Ok(0) };
            self.available = n;
        }
        let len = self.available.min(buf.len());
        let n = self.reader.read(&mut buf[..len])?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        self.available -= n;
        Ok(n)
    }
}

fn publish_chunks(
    mut input: impl Read,
    mut file: File,
    tx: std::sync::mpsc::Sender<usize>,
    mut remaining: u64,
) -> Result<(), EncodeError> {
    // At most 2048 notifications for the 2 GiB spool, even for tiny pipe reads.
    let mut buffer = vec![0; 1 << 20];
    loop {
        let mut len = 0;
        let limit = (remaining + 1).min(buffer.len() as u64) as usize;
        while len < limit {
            match input.read(&mut buffer[len..limit]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        if len as u64 > remaining {
            return Err(EncodeError::Y4m("Y4M multi-pass spool exceeds 2 GiB safety limit"));
        }
        if len == 0 {
            break;
        }
        file.write_all(&buffer[..len])?;
        remaining -= len as u64;
        // Keep draining the spool to EOF even if the Pass 1 encoder aborted early
        // so Pass 2 can read the full video from disk.
        let _ = tx.send(len);
        if len < limit {
            break;
        }
    }
    file.flush()?;
    Ok(())
}

impl Drop for TempMediaSpool {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(crate) fn parse_y4m_header_and_frames(
    mut input: impl BufRead,
) -> Result<(String, VideoSettings, Vec<Vec<u8>>), EncodeError> {
    let mut header = String::new();
    if !read_line(&mut input, &mut header)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let settings = parse_header(&header, 22)?;
    let luma = settings.luma_length()?;
    let frame_len = luma + luma / 2;
    let mut frames = Vec::new();
    let mut line = String::new();
    loop {
        let mut buf = vec![0u8; frame_len];
        if !read_frame(&mut input, &mut line, &mut buf)? {
            break;
        }
        frames.push(buf);
    }
    if frames.is_empty() {
        return Err(EncodeError::EmptyVideo);
    }
    Ok((header, settings, frames))
}

pub(crate) fn write_y4m_buffer(header: &str, frames: &[Vec<u8>]) -> Vec<u8> {
    let clean = header.trim_end_matches(&['\r', '\n'][..]);
    let total = clean.len() + 1 + frames.iter().map(|f| 6 + f.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(clean.as_bytes());
    out.push(b'\n');
    for frame in frames {
        out.extend_from_slice(b"FRAME\n");
        out.extend_from_slice(frame);
    }
    out
}

pub(crate) fn encode_screen_y4m_with_extras(
    mut input: impl BufRead,
    output: impl Write + Seek,
    qp: u8,
    chroma_qp_offset: i8,
    rotation: Rotation,
    color_space: Option<ColorSpace>,
    color_range: Option<ColorRange>,
    extras: Option<&ContainerMetadata>,
) -> Result<VideoInfo, EncodeError> {
    let mut line = String::new();
    if !read_line(&mut input, &mut line)? {
        return Err(EncodeError::Y4m("missing stream header"));
    }
    let mut settings = parse_header(&line, qp)?;
    if rotation != Rotation::Deg0 {
        settings.rotation = rotation;
    }
    if color_space.is_some() {
        settings.color_space = color_space;
    }
    if let Some(range) = color_range {
        settings.color_range = range;
    }
    let luma = settings.luma_length()?;
    let mut frame = vec![0; luma + luma / 2];
    let mut next = Vec::new();
    let mut writer = Encoder::new_with_chroma_qp_offset(output, settings, chroma_qp_offset)?;
    let mut frames = 0u32;
    let mut have_frame = read_frame(&mut input, &mut line, &mut frame)?;
    while have_frame {
        let mut repeats = 0;
        let mut buffered = false;
        let mut eof = false;
        writer.push_with_preview(planes(&frame, luma), false, |limit| {
            next.resize(frame.len(), 0);
            for _ in 0..limit {
                if !read_frame(&mut input, &mut line, &mut next)? {
                    eof = true;
                    break;
                }
                if frame != next {
                    buffered = true;
                    return Ok(if nearly_held(&frame, &next, luma) {
                        Preview::Held
                    } else {
                        Preview::Changed(planes(&next, luma))
                    });
                }
                repeats += 1;
            }
            Ok(if repeats > 0 {
                Preview::Held
            } else {
                Preview::Unavailable
            })
        })?;
        frames += 1;
        for _ in 0..repeats {
            writer.push_with_preview(planes(&frame, luma), true, |_| Ok(Preview::Unavailable))?;
            frames += 1;
        }
        have_frame = if buffered {
            std::mem::swap(&mut frame, &mut next);
            true
        } else {
            !eof && read_frame(&mut input, &mut line, &mut frame)?
        };
    }
    if let Some(meta) = extras {
        writer.finish_with_extras(meta)?;
    } else {
        writer.finish()?;
    }
    Ok(VideoInfo { settings, frames, quality: None })
}
