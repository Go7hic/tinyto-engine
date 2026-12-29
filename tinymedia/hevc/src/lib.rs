//! Native HEVC encoding for progressive 8-bit 4:2:0 video with built-in
//! presets (`Fast`, `Balanced`, `High`), content-adaptive rate/quality control,
//! display rotation, CICP colour metadata, and ISO-BMFF audio passthrough.

// The encoder includes compile-time feature gates selected by `build.rs`.
#![allow(dead_code, unexpected_cfgs, unused_imports)]

mod heic;
mod heif;
mod media;
pub mod preset;
pub mod rate_control;

pub use heic::{
    AdaptiveOptions, Color, EncodeOptions, GroupQuantization, IntraPicture, QualityStats,
    ReferenceBudgetModel, Still, StillMetadata, StillSource, WriteError, Yuv420, Yuv42010,
    encode_adaptive, encode_adaptive_10, encode_adaptive_picture,
    encode_still_prepared_heic_with_recon, encode_still_rgba_heic,
    encode_still_rgba_heic_with_alpha_qp, encode_still_rgba_heic_with_metadata, encode_yuv420,
    encode_yuv420_with_options, write_still,
};
pub use media::{
    AnchorGroup, AudioTrack, ColorRange, ColorSpace, ContainerMetadata, EditListEntry, EncodeError,
    Encoder, ReorderedOptions, Rotation, SourceTiming, Transfer, VideoInfo, VideoSettings,
    encode_reordered, encode_reordered_with_budget, encode_reordered_with_options,
    extract_source_media, inspect_source_timing,
};
pub use preset::{EncodeConfig, Preset, auto_chroma_qp_offset, auto_idr_qp_offset};
pub use rate_control::{
    ContentClass, ContentProfile, ContentStats, EncodeReport, analyze_frames, choose_initial_params,
    encode_auto, encode_auto_path, encode_auto_stream,
};

#[doc(hidden)]
#[cfg(r305_anchor_path)]
pub use media::inspect_anchor_paths;

#[doc(hidden)]
pub fn print_rate_stats() {
    heic::print_rate_stats();
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::{io::Cursor, path::Path};

    fn make_synthetic_y4m(w: usize, h: usize, n: usize, static_screen: bool) -> Vec<u8> {
        let mut out = format!("YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED XTRANSFER=BT709\n")
            .into_bytes();
        let c_len = (w / 2) * (h / 2);
        for t in 0..n {
            out.extend_from_slice(b"FRAME\n");
            let shift = if static_screen { usize::from(t == n - 1) } else { t * 5 };
            for y in 0..h {
                for x in 0..w {
                    let v = if static_screen {
                        if y < h / 2 { 220u8 } else { ((x + y + shift * 7) % 180 + 30) as u8 }
                    } else {
                        (((x * 7 + y * 11 + shift * 13) ^ (x * 3)) % 210 + 20) as u8
                    };
                    out.push(v);
                }
            }
            for i in 0..c_len {
                out.push((112 + ((i + shift) % 32)) as u8);
            }
            for i in 0..c_len {
                out.push((124 + ((i * 2 + shift) % 32)) as u8);
            }
        }
        out
    }

    #[test]
    fn rotation_matrix_round_trips_all_orientations() {
        for deg in [0u16, 90, 180, 270] {
            let rot = Rotation::from_degrees(deg).unwrap();
            assert_eq!(rot.degrees(), deg);
            assert_eq!(Rotation::from_tkhd_matrix(rot.tkhd_matrix()), rot);
        }
        assert!(Rotation::from_degrees(45).is_none());
    }

    #[test]
    fn content_analyzer_distinguishes_screen_and_camera() {
        let screen_y4m = make_synthetic_y4m(64, 64, 6, true);
        let (_, settings, frames) = media::y4m::parse_y4m_header_and_frames(Cursor::new(&screen_y4m)).unwrap();
        let screen_stats = analyze_frames(settings, &frames);
        assert_eq!(screen_stats.content_class, ContentClass::ScreenRecording);
        assert!(screen_stats.repeat_ratio >= 0.55);
        assert_eq!(choose_initial_params(&EncodeConfig::default(), settings, screen_stats).0, 32);

        let cam_y4m = make_synthetic_y4m(64, 64, 6, false);
        let (_, settings, frames) = media::y4m::parse_y4m_header_and_frames(Cursor::new(&cam_y4m)).unwrap();
        let cam_stats = analyze_frames(settings, &frames);
        assert_eq!(cam_stats.content_class, ContentClass::CameraVideo);
        assert_eq!(cam_stats.content_profile, ContentProfile::HighTexture);
        assert!(cam_stats.repeat_ratio < 0.25);

        // Smooth low-motion bokeh frame (gentle ramp, tiny temporal shift -> SmoothBokeh)
        let mut bokeh_frames = Vec::new();
        for t in 0..4usize {
            let mut buf = vec![128u8; 128 * 128 * 3 / 2];
            for y in 0..128 {
                for x in 0..128 {
                    buf[y * 128 + x] = (90 + (x / 4) + (y / 4) + (t % 2)) as u8;
                }
            }
            bokeh_frames.push(buf);
        }
        let bokeh_settings = VideoSettings {
            width: 128,
            height: 128,
            ..settings
        };
        let bokeh_stats = analyze_frames(bokeh_settings, &bokeh_frames);
        assert_eq!(bokeh_stats.content_class, ContentClass::CameraVideo);
        assert_eq!(bokeh_stats.content_profile, ContentProfile::SmoothBokeh);
        assert!(bokeh_stats.smooth64_ratio >= 0.65);
        assert!(bokeh_stats.temporal_sad < 2.2);
        let cfg = EncodeConfig::default();
        assert_eq!(choose_initial_params(&cfg, bokeh_settings, bokeh_stats), (21, -3, 0));

        // 1080p HighTexture moving vs low-motion selects cuTree-safe chroma offset (-5)
        // and motion-adaptive base QP (24 moving, 25 medium, 26 low-motion).
        let hd_settings = VideoSettings {
            width: 1920,
            height: 1080,
            ..settings
        };
        let moving_1080 = ContentStats {
            content_class: ContentClass::CameraVideo,
            content_profile: ContentProfile::HighTexture,
            repeat_ratio: 0.0,
            spatial_gradient: 14.0,
            smooth64_ratio: 0.1,
            temporal_sad: 4.5,
        };
        assert_eq!(choose_initial_params(&cfg, hd_settings, moving_1080), (24, -5, -8));
        let static_1080 = ContentStats {
            temporal_sad: 1.4,
            ..moving_1080
        };
        assert_eq!(choose_initial_params(&cfg, hd_settings, static_1080), (26, -5, -8));

        let std_cam_720 = ContentStats {
            content_class: ContentClass::CameraVideo,
            content_profile: ContentProfile::StandardCamera,
            repeat_ratio: 0.0,
            spatial_gradient: 3.0,
            smooth64_ratio: 0.3,
            temporal_sad: 3.5,
        };
        let p720_settings = VideoSettings {
            width: 720,
            height: 1280,
            ..settings
        };
        assert_eq!(choose_initial_params(&cfg, p720_settings, std_cam_720), (21, -3, -3));
    }

    #[test]
    fn encode_auto_records_quality_and_respects_rotation_and_bitrate_cap() {
        let y4m = make_synthetic_y4m(64, 64, 6, false);
        let mut out = Cursor::new(Vec::new());
        let cfg = EncodeConfig {
            preset: Preset::Balanced,
            quality: 80,
            qp: Some(26),
            rotation: Rotation::Deg90,
            max_bitrate_kbps: Some(400),
            auto_quality: true,
            max_passes: 3,
            ..EncodeConfig::default()
        };
        let report = encode_auto(Cursor::new(&y4m), &mut out, &cfg).unwrap();
        assert_eq!(report.info.frames, 6);
        assert_eq!(report.rotation, Rotation::Deg90);
        let q = report.info.quality.expect("quality stats recorded");
        assert_eq!(q.frames, 6);
        assert!(q.psnr_y > 25.0 && q.ssim_y > 0.8);
        assert!(q.ssimulacra2.is_some_and(|s| s.is_finite() && s > 20.0 && s <= 100.0));
        assert!(report.output_bytes > 200);

        // Verify hard `--max-output-bytes` secant closed-loop rate cap converges under ceiling.
        let mut capped_out = Cursor::new(Vec::new());
        let cap_bytes = (report.output_bytes * 7 / 10).max(1500);
        let capped_cfg = EncodeConfig {
            preset: Preset::Balanced,
            qp: Some(20),
            max_output_bytes: Some(cap_bytes),
            max_passes: 4,
            ..EncodeConfig::default()
        };
        let capped_rep = encode_auto(Cursor::new(&y4m), &mut capped_out, &capped_cfg).unwrap();
        assert!(
            capped_rep.output_bytes <= cap_bytes,
            "secant rate control should satisfy max_output_bytes ({} <= {})",
            capped_rep.output_bytes,
            cap_bytes
        );
        assert!(capped_rep.chosen_qp > 20);
        // Verify written MP4 contains the 90-degree rotation matrix in tkhd.
        let bytes = out.into_inner();
        let tmp = std::env::temp_dir().join(format!("tinymedia-rot-test-{}.mp4", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let parsed = extract_source_media(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(parsed.rotation, Rotation::Deg90);
    }

    #[test]
    fn remux_extracts_rotation_and_audio_from_real_fixtures() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/media");
        let rotated = fixtures.join("rotated-90.mp4");
        if rotated.exists() {
            let meta = extract_source_media(&rotated).unwrap();
            assert_eq!(meta.rotation, Rotation::Deg90);
        }
        let with_audio = fixtures.join("location-kept.mov");
        if with_audio.exists() {
            let meta = extract_source_media(&with_audio).unwrap();
            assert!(!meta.audio_tracks.is_empty(), "location-kept.mov should have AAC audio");
            let y4m = make_synthetic_y4m(64, 64, 4, false);
            let mut out = Cursor::new(Vec::new());
            let cfg = EncodeConfig {
                preset: Preset::Balanced,
                qp: Some(28),
                audio_source: Some(with_audio),
                ..EncodeConfig::default()
            };
            let report = encode_auto(Cursor::new(&y4m), &mut out, &cfg).unwrap();
            assert_eq!(report.audio_tracks, meta.audio_tracks.len());
            let tmp = std::env::temp_dir().join(format!("tinymedia-remux-test-{}.mp4", std::process::id()));
            std::fs::write(&tmp, out.into_inner()).unwrap();
            let roundtrip = extract_source_media(&tmp).unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert_eq!(roundtrip.audio_tracks.len(), meta.audio_tracks.len());
            assert_eq!(roundtrip.udta_boxes.len(), meta.udta_boxes.len());
            for (orig, muxed) in meta.audio_tracks.iter().zip(roundtrip.audio_tracks.iter()) {
                assert_eq!(orig.samples_data, muxed.samples_data);
                assert_eq!(orig.sample_sizes, muxed.sample_sizes);
            }
        }
    }

    #[test]
    fn streaming_encode_auto_handles_clips_longer_than_analyze_window() {
        // 32 frames > ANALYZE_WINDOW_FRAMES (24): exercises streaming 1-pass and temp-spool multi-pass!
        let y4m = make_synthetic_y4m(64, 64, 32, false);
        let mut out_1p = Cursor::new(Vec::new());
        let cfg_1p = EncodeConfig {
            preset: Preset::Balanced,
            qp: Some(26),
            ..EncodeConfig::default()
        };
        let rep_1p = encode_auto(Cursor::new(&y4m), &mut out_1p, &cfg_1p).unwrap();
        assert_eq!(rep_1p.passes, 1);
        assert_eq!(rep_1p.info.frames, 32);
        assert_eq!(rep_1p.output_bytes, out_1p.get_ref().len() as u64);
        assert!(rep_1p.output_bytes > 500);

        // Multi-pass on 32 frames uses TempY4mSpool and converges under cap.
        let mut out_mp = Cursor::new(Vec::new());
        let cap = (rep_1p.output_bytes * 7 / 10).max(2000);
        let cfg_mp = EncodeConfig {
            preset: Preset::Balanced,
            qp: Some(20),
            max_output_bytes: Some(cap),
            max_passes: 4,
            ..EncodeConfig::default()
        };
        let rep_mp = encode_auto(Cursor::new(&y4m), &mut out_mp, &cfg_mp).unwrap();
        assert_eq!(rep_mp.info.frames, 32);
        assert!(rep_mp.passes >= 2);
        assert!(rep_mp.output_bytes <= cap);
        assert_eq!(rep_mp.output_bytes, out_mp.get_ref().len() as u64);
    }

    #[test]
    fn encode_still_rgba_heic_writes_valid_heic_for_srgb_and_display_p3() {
        let (w, h) = (96u32, 64u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[
                    (x * 2 + 20) as u8,
                    (y * 3 + 30) as u8,
                    ((x + y) + 40) as u8,
                    255,
                ]);
            }
        }
        let srgb_heic = encode_still_rgba_heic(&rgba, w, h, 24, None).unwrap();
        assert!(srgb_heic.starts_with(&[0, 0, 0, 24, b'f', b't', b'y', b'p', b'h', b'e', b'i', b'c']));
        let p3_color = Color {
            primaries: 12,
            transfer: 13,
            matrix: 1,
            full_range: true,
        };
        let p3_heic = encode_still_rgba_heic(&rgba, w, h, 24, Some(p3_color)).unwrap();
        assert!(p3_heic.len() > 200);

        // If ffmpeg is installed, verify real independent HEVC/HEIC decode & dimensions!
        if let Ok(status) = std::process::Command::new("ffmpeg").arg("-version").output() {
            if status.status.success() {
                let path = std::env::temp_dir().join(format!(
                    "tinymedia-heic-still-test-{}.heic",
                    std::process::id()
                ));
                std::fs::write(&path, &p3_heic).unwrap();
                let dec = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&path)
                    .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&path);
                assert!(
                    dec.status.success(),
                    "ffmpeg failed to decode pure-Rust HEIC: {}",
                    String::from_utf8_lossy(&dec.stderr)
                );
                assert_eq!(dec.stdout.len(), (w * h * 3) as usize);
                let mut mad = 0u64;
                for (got, want) in dec.stdout.chunks_exact(3).zip(rgba.chunks_exact(4)) {
                    mad += u64::from(got[0].abs_diff(want[0]))
                        + u64::from(got[1].abs_diff(want[1]))
                        + u64::from(got[2].abs_diff(want[2]));
                }
                let mean_err = mad as f64 / (w * h * 3) as f64;
                assert!(mean_err < 5.0, "unexpected HEIC decode MAE: {mean_err:.2}");
            }
        }
    }

    #[test]
    fn encode_still_rgba_heic_supports_alpha_odd_sizes_and_multitile_grid() {
        let make_rgba = |w: u32, h: u32| -> Vec<u8> {
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    let r = ((x * 255) / w.max(1)) as u8;
                    let g = ((y * 255) / h.max(1)) as u8;
                    let b = (((x + y) * 127) / (w + h).max(1)) as u8;
                    let a = if x < w / 3 {
                        0
                    } else if x < (w * 2) / 3 {
                        128
                    } else {
                        255
                    };
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
            }
            rgba
        };

        let cases: &[(&str, u32, u32)] = &[
            ("single_alpha", 96, 64),
            ("odd_grid_alpha", 73, 51),
            ("multitile_grid_alpha", 2100, 1100),
        ];

        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success());

        for &(label, w, h) in cases {
            let rgba = make_rgba(w, h);
            let heic = encode_still_rgba_heic(&rgba, w, h, 24, None).unwrap();
            assert!(
                heic.starts_with(&[0, 0, 0, 24, b'f', b't', b'y', b'p', b'h', b'e', b'i', b'c']),
                "{label}: invalid HEIC header"
            );
            assert!(
                heic.windows(4).any(|b| b == b"auxl"),
                "{label}: missing auxl reference"
            );
            if label != "single_alpha" {
                assert!(
                    heic.windows(4).any(|b| b == b"grid") && heic.windows(4).any(|b| b == b"dimg"),
                    "{label}: expected grid + dimg container"
                );
            }

            if has_ffmpeg {
                let path = std::env::temp_dir().join(format!(
                    "tinymedia-heic-{label}-{}.heic",
                    std::process::id()
                ));
                std::fs::write(&path, &heic).unwrap();

                // Verify independent ffmpeg decode of primary RGB AND auxiliary alpha.
                // Single-item HEIC exposes streams 0:v:0 (color) and 0:v:1 (alpha);
                // HEIF grid HEIC exposes stream groups 0:g:0 (color tiles) and 0:g:1 (alpha tiles),
                // which ffmpeg decodes as one frame per tile.
                let is_grid = label != "single_alpha";
                let (rgb_map, alpha_map) = if is_grid {
                    ("0:g:0", "0:g:1")
                } else {
                    ("0:v:0", "0:v:1")
                };
                let dec_rgb = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&path)
                    .args(["-map", rgb_map, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                    .output()
                    .unwrap();
                assert!(
                    dec_rgb.status.success(),
                    "{label}: ffmpeg RGB decode failed: {}",
                    String::from_utf8_lossy(&dec_rgb.stderr)
                );
                let dec_alpha = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&path)
                    .args(["-map", alpha_map, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                    .output()
                    .unwrap();
                assert!(
                    dec_alpha.status.success(),
                    "{label}: ffmpeg alpha stream decode failed: {}",
                    String::from_utf8_lossy(&dec_alpha.stderr)
                );
                let mut alpha_mae = 0.0f64;
                if !is_grid {
                    assert_eq!(
                        dec_rgb.stdout.len(),
                        (w * h * 3) as usize,
                        "{label}: ffmpeg decoded wrong RGB dimensions"
                    );
                    assert_eq!(
                        dec_alpha.stdout.len(),
                        (w * h) as usize,
                        "{label}: ffmpeg decoded wrong alpha dimensions"
                    );
                    let mut alpha_mad = 0u64;
                    for (&got_a, want) in dec_alpha.stdout.iter().zip(rgba.chunks_exact(4)) {
                        alpha_mad += u64::from(got_a.abs_diff(want[3]));
                    }
                    alpha_mae = alpha_mad as f64 / (w * h) as f64;
                    assert!(
                        alpha_mae < 4.0,
                        "{label}: ffmpeg alpha MAE too high: {alpha_mae:.2}"
                    );
                } else {
                    assert!(
                        dec_rgb.stdout.len() >= (w * h * 3) as usize
                            && dec_alpha.stdout.len() >= (w * h) as usize,
                        "{label}: ffmpeg grid tile decode too short (rgb={}, alpha={})",
                        dec_rgb.stdout.len(),
                        dec_alpha.stdout.len()
                    );
                }

                // On macOS, also verify Apple ImageIO (sips) reads exact dimensions + hasAlpha=yes
                // AND composites the alpha channel when exporting to PNG.
                #[cfg(target_os = "macos")]
                {
                    let info = std::process::Command::new("sips")
                        .args(["-g", "pixelWidth", "-g", "pixelHeight", "-g", "hasAlpha"])
                        .arg(&path)
                        .output()
                        .unwrap();
                    assert!(
                        info.status.success(),
                        "{label}: sips info failed: {}",
                        String::from_utf8_lossy(&info.stderr)
                    );
                    let stdout = String::from_utf8_lossy(&info.stdout);
                    assert!(
                        stdout.contains(&format!("pixelWidth: {w}"))
                            && stdout.contains(&format!("pixelHeight: {h}"))
                            && stdout.contains("hasAlpha: yes"),
                        "{label}: macOS ImageIO metadata mismatch:\n{stdout}"
                    );
                    let png_path = path.with_extension("png");
                    let conv = std::process::Command::new("sips")
                        .args(["-s", "format", "png"])
                        .arg(&path)
                        .arg("--out")
                        .arg(&png_path)
                        .output()
                        .unwrap();
                    assert!(
                        conv.status.success(),
                        "{label}: sips HEIC->PNG decode failed: {}",
                        String::from_utf8_lossy(&conv.stderr)
                    );
                    let sips_rgba = std::process::Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(&png_path)
                        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
                        .output()
                        .unwrap();
                    let _ = std::fs::remove_file(&png_path);
                    assert!(sips_rgba.status.success());
                    assert_eq!(sips_rgba.stdout.len(), (w * h * 4) as usize);
                    let mut imgio_alpha_mad = 0u64;
                    for (got, want) in sips_rgba.stdout.chunks_exact(4).zip(rgba.chunks_exact(4)) {
                        imgio_alpha_mad += u64::from(got[3].abs_diff(want[3]));
                    }
                    let imgio_alpha_mae = imgio_alpha_mad as f64 / (w * h) as f64;
                    assert!(
                        imgio_alpha_mae < 4.0,
                        "{label}: macOS ImageIO composited alpha MAE too high: {imgio_alpha_mae:.2}"
                    );
                    eprintln!(
                        "VERIFIED HEIC {label} ({w}x{h}): {} bytes, ffmpeg alpha MAE={alpha_mae:.2}, ImageIO alpha MAE={imgio_alpha_mae:.2}",
                        heic.len()
                    );
                }

                let _ = std::fs::remove_file(&path);
            }
        }
    }

    #[test]
    fn rate_control_impossible_byte_cap_never_panics() {
        let y4m = make_synthetic_y4m(64, 64, 8, false);
        for cap in [1u64, 64, 256] {
            let cfg = EncodeConfig {
                preset: Preset::Fast,
                workers: 1,
                max_output_bytes: Some(cap),
                max_passes: 5,
                ..EncodeConfig::default()
            };
            let mut out = Cursor::new(Vec::new());
            let rep = encode_auto(Cursor::new(&y4m), &mut out, &cfg).expect("cap search must not panic");
            assert!(rep.output_bytes > 0);
            assert!(rep.chosen_qp <= 50);
        }
    }

    #[test]
    fn sequential_and_concurrent_presets_are_isolated() {
        let y4m = make_synthetic_y4m(64, 64, 8, false);
        let encode = |preset: Preset, workers: u8| -> Vec<u8> {
            let cfg = EncodeConfig {
                preset,
                workers,
                qp: Some(27),
                ..EncodeConfig::default()
            };
            let mut out = Cursor::new(Vec::new());
            encode_auto(Cursor::new(&y4m), &mut out, &cfg).unwrap();
            out.into_inner()
        };

        // Sequential Fast -> Balanced vs Balanced -> Fast
        let fast_a = encode(Preset::Fast, 1);
        let bal_a = encode(Preset::Balanced, 4);
        let bal_b = encode(Preset::Balanced, 4);
        let fast_b = encode(Preset::Fast, 1);
        assert_eq!(fast_a, fast_b, "Fast output must not depend on prior Balanced encode");
        assert_eq!(bal_a, bal_b, "Balanced output must not depend on prior Fast encode");

        // Concurrent Fast + Balanced in parallel threads
        let (conc_fast, conc_bal) = std::thread::scope(|scope| {
            let t1 = scope.spawn(|| encode(Preset::Fast, 1));
            let t2 = scope.spawn(|| encode(Preset::Balanced, 4));
            (t1.join().unwrap(), t2.join().unwrap())
        });
        assert_eq!(conc_fast, fast_a);
        assert_eq!(conc_bal, bal_a);
    }

    #[test]
    fn still_source_multislice_heic_decodes_cleanly_and_recon_matches() {
        // 1280x720 (>256 CTUs, <=2.2MP) exercises multi-slice parallel HEIC bands + StillSource.
        let (w, h) = (1280u32, 720u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (((x * 255) / w) ^ ((y >> 2) & 0x1f)) as u8;
                let g = (((y * 255) / h) ^ ((x >> 3) & 0x1f)) as u8;
                let b = (((x + y) * 127) / (w + h)) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let prepared = StillSource::from_rgba(&rgba, w, h, None).unwrap();
        let (heic, recon_rgba) =
            encode_still_prepared_heic_with_recon(&prepared, 24, None, StillMetadata::default())
                .unwrap();
        assert_eq!(recon_rgba.len(), (w * h * 4) as usize);
        assert!(heic.starts_with(&[0, 0, 0, 24, b'f', b't', b'y', b'p', b'h', b'e', b'i', b'c']));
        // Single-item multi-slice HEIC (NOT grid-tiled).
        assert!(!heic.windows(4).any(|b| b == b"grid"));

        let heic_direct = encode_still_rgba_heic(&rgba, w, h, 24, None).unwrap();
        assert_eq!(heic, heic_direct, "StillSource must match encode_still_rgba_heic bit-exact");

        let path = std::env::temp_dir().join(format!(
            "tinymedia-heic-multislice-{}.heic",
            std::process::id()
        ));
        std::fs::write(&path, &heic).unwrap();

        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let dec = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&path)
                .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .output()
                .unwrap();
            assert!(
                dec.status.success(),
                "ffmpeg failed to decode multi-slice HEIC: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            assert_eq!(dec.stdout.len(), (w * h * 3) as usize);
            let mut mad_src = 0u64;
            let mut mad_recon = 0u64;
            for ((dec_px, src_px), rec_px) in dec
                .stdout
                .chunks_exact(3)
                .zip(rgba.chunks_exact(4))
                .zip(recon_rgba.chunks_exact(4))
            {
                mad_src += u64::from(dec_px[0].abs_diff(src_px[0]))
                    + u64::from(dec_px[1].abs_diff(src_px[1]))
                    + u64::from(dec_px[2].abs_diff(src_px[2]));
                mad_recon += u64::from(dec_px[0].abs_diff(rec_px[0]))
                    + u64::from(dec_px[1].abs_diff(rec_px[1]))
                    + u64::from(dec_px[2].abs_diff(rec_px[2]));
            }
            let mae_src = mad_src as f64 / (w * h * 3) as f64;
            let mae_recon = mad_recon as f64 / (w * h * 3) as f64;
            assert!(mae_src < 4.0, "multi-slice HEIC decode MAE vs source too high: {mae_src:.2}");
            assert!(mae_recon < 2.0, "StillSource recon_rgba MAE vs ffmpeg too high: {mae_recon:.2}");
        }

        #[cfg(target_os = "macos")]
        {
            let png_path = std::env::temp_dir().join(format!(
                "tinymedia-heic-multislice-{}.png",
                std::process::id()
            ));
            let sips = std::process::Command::new("sips")
                .args(["-s", "format", "png"])
                .arg(&path)
                .arg("--out")
                .arg(&png_path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&png_path);
            assert!(
                sips.status.success(),
                "macOS ImageIO/sips failed to decode multi-slice HEIC: {}",
                String::from_utf8_lossy(&sips.stderr)
            );
        }

        let _ = std::fs::remove_file(&path);
    }
}
