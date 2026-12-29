#![allow(unexpected_cfgs)]

use std::{
    env,
    error::Error,
    fs::{self, File, OpenOptions},
    io::BufReader,
    path::{Path, PathBuf},
    process::ExitCode,
    time::{SystemTime, UNIX_EPOCH},
};

const USAGE: &str = "\
Usage: tinymedia INPUT.y4m OUTPUT.mp4 [OPTIONS]
Options:
  --preset fast|balanced|high          Built-in preset (zero Rxxx_ env vars needed)
  --speed 1..10                        Fine-grained speed tier (1=smallest, 7=sweet spot, 10=fastest)
  --quality 1..100                     Target quality scale (default 80 for Balanced)
  --qp 0..51                           Explicit base luma QP
  --chroma-qp-offset -12..12           Explicit Cb/Cr QP offset
  --idr-qp-offset -20..0               Explicit IDR keyframe QP offset
  --max-bitrate-kbps KBPS              Average bitrate ceiling (secant QP search)
  --max-output-bytes BYTES             Hard output file size ceiling in bytes (secant QP search)
  --target-psnr DB                     Target mean luma PSNR floor (closed-loop QP search)
  --target-ssimulacra2 SCORE           Target SSIMULACRA2 perceptual score (e.g. 70.0)
  --auto-quality                       Enable closed-loop quality verification & refinement
  --workers 1..8                       Worker thread cap (default 6)
  --rotation 0|90|180|270              Display rotation stored in MP4 tkhd matrix
  --audio-from SOURCE.mp4              Remux audio track(s), rotation, and udta bit-exact
  --json-report                        Print machine-readable JSON telemetry report
  --reference-budget | --reference-aware-budget
  --anchor-groups SPAN[:QP_OFFSET],...
  --group-quantization ANCHOR/REFERENCE_B/DISPOSABLE_B;...";

struct UnpublishedOutput(PathBuf);

impl UnpublishedOutput {
    fn create(destination: &Path) -> Result<(Self, File), Box<dyn Error>> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path =
            destination.with_file_name(format!(".tinymedia-{}-{nonce}.mp4", std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok((Self(path), file))
    }
}

impl Drop for UnpublishedOutput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let input = PathBuf::from(args.next().ok_or(USAGE)?);

    #[cfg(r305_anchor_path)]
    if input == Path::new("--anchor-path-costs") {
        let source = BufReader::new(File::open(args.next().ok_or(USAGE)?)?);
        if args.next().is_some() {
            return Err(USAGE.into());
        }
        tinymedia_hevc::inspect_anchor_paths(source, &mut std::io::stdout().lock())?;
        return Ok(());
    }
    if input == Path::new("--help") || input == Path::new("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let output = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut qp = None;
    let mut chroma_qp_offset = None;
    let mut idr_qp_offset = None;
    let mut reference_budget = None;
    let mut anchor_groups = None;
    let mut group_quantization = None;
    let mut preset: Option<tinymedia_hevc::Preset> = None;
    let mut speed: Option<u8> = None;
    let mut quality: Option<u8> = None;
    let mut max_bitrate_kbps: Option<u32> = None;
    let mut max_output_bytes: Option<u64> = None;
    let mut target_psnr_y: Option<f64> = None;
    let mut target_ssimulacra2: Option<f64> = None;
    let mut auto_quality = false;
    let mut workers: Option<u8> = None;
    let mut rotation = tinymedia_hevc::Rotation::Deg0;
    let mut audio_from: Option<PathBuf> = None;
    let mut json_report = false;

    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--reference-budget") if reference_budget.is_none() => {
                reference_budget = Some(tinymedia_hevc::ReferenceBudgetModel::Local);
                continue;
            }
            Some("--reference-aware-budget") if reference_budget.is_none() => {
                reference_budget = Some(tinymedia_hevc::ReferenceBudgetModel::Propagated);
                continue;
            }
            Some("--auto-quality") => {
                auto_quality = true;
                continue;
            }
            Some("--json-report") => {
                json_report = true;
                continue;
            }
            _ => {}
        }
        let value = args.next().ok_or(USAGE)?;
        let value_str = value.to_str().ok_or(USAGE)?;
        match flag.to_str() {
            Some("--preset") if preset.is_none() => {
                preset = Some(value_str.parse::<tinymedia_hevc::Preset>().map_err(|_| USAGE)?);
            }
            Some("--speed") if speed.is_none() => {
                speed = Some(
                    value_str
                        .parse::<u8>()
                        .ok()
                        .filter(|&s| (1..=10).contains(&s))
                        .ok_or(USAGE)?,
                );
            }
            Some("--quality") if quality.is_none() => {
                quality = Some(
                    value_str
                        .parse::<u8>()
                        .ok()
                        .filter(|&q| (1..=100).contains(&q))
                        .ok_or(USAGE)?,
                );
            }
            Some("--qp") if qp.is_none() => {
                qp = Some(
                    value_str
                        .parse::<u8>()
                        .ok()
                        .filter(|&qp| qp <= 51)
                        .ok_or(USAGE)?,
                );
            }
            Some("--chroma-qp-offset") if chroma_qp_offset.is_none() => {
                chroma_qp_offset = Some(
                    value_str
                        .parse::<i8>()
                        .ok()
                        .filter(|offset| (-12..=12).contains(offset))
                        .ok_or(USAGE)?,
                );
            }
            Some("--idr-qp-offset") if idr_qp_offset.is_none() => {
                idr_qp_offset = Some(
                    value_str
                        .parse::<i8>()
                        .ok()
                        .filter(|offset| (-20..=0).contains(offset))
                        .ok_or(USAGE)?,
                );
            }
            Some("--max-bitrate-kbps") if max_bitrate_kbps.is_none() => {
                max_bitrate_kbps = Some(
                    value_str
                        .parse::<u32>()
                        .ok()
                        .filter(|&k| k > 0)
                        .ok_or(USAGE)?,
                );
            }
            Some("--max-output-bytes") if max_output_bytes.is_none() => {
                max_output_bytes = Some(
                    value_str
                        .parse::<u64>()
                        .ok()
                        .filter(|&b| b >= 1024)
                        .ok_or(USAGE)?,
                );
            }
            Some("--target-psnr") if target_psnr_y.is_none() => {
                target_psnr_y = Some(
                    value_str
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 10.0 && *v <= 60.0)
                        .ok_or(USAGE)?,
                );
            }
            Some("--target-ssimulacra2") if target_ssimulacra2.is_none() => {
                target_ssimulacra2 = Some(
                    value_str
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 99.0)
                        .ok_or(USAGE)?,
                );
            }
            Some("--workers") if workers.is_none() => {
                workers = Some(
                    value_str
                        .parse::<u8>()
                        .ok()
                        .filter(|&w| (1..=8).contains(&w))
                        .ok_or(USAGE)?,
                );
            }
            Some("--rotation") => {
                let deg = value_str.parse::<u16>().ok().ok_or(USAGE)?;
                rotation = tinymedia_hevc::Rotation::from_degrees(deg).ok_or(USAGE)?;
            }
            Some("--audio-from") if audio_from.is_none() => {
                audio_from = Some(PathBuf::from(value));
            }
            Some("--anchor-groups") if anchor_groups.is_none() => {
                let groups = value_str.split(',').map(|entry| {
                    let (span, offset) = entry.split_once(':').unwrap_or((entry, "0"));
                    Ok(tinymedia_hevc::AnchorGroup { frames: span.parse()?, qp_offset: offset.parse()? })
                }).collect::<Result<Vec<_>, std::num::ParseIntError>>()?;
                anchor_groups = Some(groups);
            }
            Some("--group-quantization") if group_quantization.is_none() => {
                group_quantization = Some(value_str.split(';').map(str::parse).collect::<Result<Vec<_>, _>>()?);
            }
            _ => return Err(USAGE.into()),
        }
    }

    if output.try_exists()? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "output already exists",
        )
        .into());
    }
    let (pending, file) = UnpublishedOutput::create(&output)?;

    // High-level preset / auto-rate-control mode (no external Rxxx_ env vars needed).
    let use_high_level = preset.is_some()
        || speed.is_some()
        || quality.is_some()
        || max_bitrate_kbps.is_some()
        || max_output_bytes.is_some()
        || target_psnr_y.is_some()
        || target_ssimulacra2.is_some()
        || auto_quality
        || audio_from.is_some()
        || rotation != tinymedia_hevc::Rotation::Deg0;

    if use_high_level && anchor_groups.is_none() && group_quantization.is_none() {
        let source_bytes = audio_from
            .as_ref()
            .and_then(|p| fs::metadata(p).ok().map(|m| m.len()));
        let config = tinymedia_hevc::EncodeConfig {
            preset: preset.unwrap_or_else(|| {
                speed.map_or(tinymedia_hevc::Preset::Balanced, tinymedia_hevc::Preset::from_speed)
            }),
            speed,
            quality: quality.unwrap_or(80),
            qp,
            chroma_qp_offset,
            idr_qp_offset,
            max_bitrate_kbps,
            max_output_bytes,
            target_psnr_y,
            target_ssimulacra2,
            auto_quality,
            workers: workers.unwrap_or(6),
            rotation,
            audio_source: audio_from,
            source_bytes,
            ..tinymedia_hevc::EncodeConfig::default()
        };
        let report = tinymedia_hevc::encode_auto_path(&input, file, &config)?;
        fs::hard_link(&pending.0, output)?;
        tinymedia_hevc::print_rate_stats();
        if json_report {
            let q = report.info.quality.unwrap_or_default();
            let s2_json = q
                .ssimulacra2
                .map_or_else(|| "null".to_string(), |v| format!("{v:.3}"));
            let min_s2_json = q
                .min_ssimulacra2
                .map_or_else(|| "null".to_string(), |v| format!("{v:.3}"));
            println!(
                "{{\"frames\":{},\"width\":{},\"height\":{},\"fps\":\"{}/{}\",\"preset\":\"{}\",\"content_class\":\"{}\",\"content_profile\":\"{}\",\"smooth64_ratio\":{:.4},\"spatial_gradient\":{:.3},\"temporal_sad\":{:.3},\"qp\":{},\"chroma_offset\":{},\"idr_offset\":{},\"passes\":{},\"aborted_passes\":{},\"aborted_frames\":{},\"bytes\":{},\"bitrate_kbps\":{:.2},\"wall_ms\":{},\"rotation\":{},\"audio_tracks\":{},\"psnr_y\":{:.4},\"psnr_cb\":{:.4},\"psnr_cr\":{:.4},\"min_psnr_y\":{:.4},\"ssim_y\":{:.6},\"min_ssim_y\":{:.6},\"ssimulacra2\":{},\"min_ssimulacra2\":{}}}",
                report.info.frames,
                report.info.settings.width,
                report.info.settings.height,
                report.info.settings.frame_rate_num,
                report.info.settings.frame_rate_den,
                report.preset,
                report.content_class.as_str(),
                report.content_stats.content_profile.as_str(),
                report.content_stats.smooth64_ratio,
                report.content_stats.spatial_gradient,
                report.content_stats.temporal_sad,
                report.chosen_qp,
                report.chosen_chroma_offset,
                report.chosen_idr_offset,
                report.passes,
                report.aborted_passes,
                report.aborted_frames,
                report.output_bytes,
                report.bitrate_kbps,
                report.wall_ms,
                report.rotation.degrees(),
                report.audio_tracks,
                q.psnr_y,
                q.psnr_cb,
                q.psnr_cr,
                q.min_psnr_y,
                q.ssim_y,
                q.min_ssim_y,
                s2_json,
                min_s2_json,
            );
        } else {
            println!(
                "{} frames, {}x{}, {}/{} fps, preset={}, qp={} (c={}, idr={}), {} bytes ({:.1} kb/s), passes={}, aborted_passes={}, aborted_frames={}, audio={}",
                report.info.frames,
                report.info.settings.width,
                report.info.settings.height,
                report.info.settings.frame_rate_num,
                report.info.settings.frame_rate_den,
                report.preset,
                report.chosen_qp,
                report.chosen_chroma_offset,
                report.chosen_idr_offset,
                report.output_bytes,
                report.bitrate_kbps,
                report.passes,
                report.aborted_passes,
                report.aborted_frames,
                report.audio_tracks,
            );
        }
        return Ok(());
    }

    // Legacy low-level CLI mode (100% bit-exact compatible with R400-R481 benchmark profiles).
    let source = BufReader::new(File::open(&input)?);
    let options = tinymedia_hevc::ReorderedOptions {
        qp: qp.unwrap_or(28),
        chroma_qp_offset: chroma_qp_offset.unwrap_or(0),
        idr_qp_offset,
        anchor_interval: tinymedia_hevc::preset::tuning_var("R108_GROUP").ok().and_then(|s| s.parse().ok()).unwrap_or(2),
        anchor_groups: anchor_groups.as_deref().unwrap_or(&[]),
        group_quantization: group_quantization.as_deref().unwrap_or(&[]),
        inter_qp_offsets: ["R108_P", "R108_B"]
            .map(|name| tinymedia_hevc::preset::tuning_var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(-1)),
        reference_budget: reference_budget.is_some(),
        reference_budget_model: reference_budget.unwrap_or_default(),
        reference_chroma_budget: tinymedia_hevc::preset::tuning_var("R453_REFERENCE_CHROMA").as_deref() == Ok("1"),
        estimate_at_anchor_qp: tinymedia_hevc::preset::tuning_var("R441_ACTUAL_ANCHOR_QP").as_deref() == Ok("1"),
        scaled_leaf_preview: tinymedia_hevc::preset::tuning_var("R442_AREA_PREVIEW").as_deref() == Ok("apply"),
        terminal_disposable_qp: tinymedia_hevc::preset::tuning_var("R446_TERMINAL_DISPOSABLE_QP").ok()
            .and_then(|s| s.parse::<i8>().ok()).unwrap_or(0).clamp(-2, 2),
        rotation,
        ..tinymedia_hevc::ReorderedOptions::default()
    };
    let video = tinymedia_hevc::encode_reordered_with_options(source, file, options)?;
    fs::hard_link(&pending.0, output)?;
    tinymedia_hevc::print_rate_stats();
    println!(
        "{} frames, {}x{}, {}/{} fps",
        video.frames,
        video.settings.width,
        video.settings.height,
        video.settings.frame_rate_num,
        video.settings.frame_rate_den
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tinymedia: {error}");
            ExitCode::FAILURE
        }
    }
}
