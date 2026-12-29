//! Continuous replay checks the stored last disposal instead of resetting between cycles.
mod support;

use std::{borrow::Cow, io::Cursor};
use tinygif::{tooling::Session, Animation, DecodeLimits, Fidelity, Options};

fn twice(bytes: &[u8]) -> Vec<u8> {
    let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
    let palette = reader.global_palette().unwrap_or_default().to_vec();
    let mut frames = Vec::new();
    while let Some(frame) = reader.read_next_frame().unwrap() {
        let mut frame = frame.clone();
        frame.interlaced = false;
        frames.push(frame);
    }
    let mut result = Vec::new();
    {
        let mut writer =
            gif::Encoder::new(&mut result, reader.width(), reader.height(), &palette).unwrap();
        for _ in 0..2 {
            for frame in &frames {
                writer.write_frame(frame).unwrap();
            }
        }
    }
    result
}

fn playback(bytes: &[u8]) -> Vec<(Vec<[u8; 4]>, u16)> {
    let mut decoder = zengif::Decoder::new(
        Cursor::new(bytes),
        zengif::Limits::none(),
        &zengif::Unstoppable,
    )
    .unwrap();
    decoder
        .decode_all()
        .unwrap()
        .into_iter()
        .map(|frame| {
            (
                frame
                    .pixels
                    .iter()
                    .map(|p| {
                        if p.a == 0 {
                            [0; 4]
                        } else {
                            [p.r, p.g, p.b, p.a]
                        }
                    })
                    .collect(),
                frame.delay,
            )
        })
        .collect()
}

fn source(ending: gif::DisposalMethod) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut writer =
            gif::Encoder::new(&mut bytes, 16, 12, &[0, 0, 0, 220, 20, 30, 20, 40, 220]).unwrap();
        writer.set_repeat(gif::Repeat::Infinite).unwrap();
        let mut first = vec![0; 16 * 12];
        for y in 3..9 {
            for x in 4..12 {
                first[y * 16 + x] = 1;
            }
        }
        writer
            .write_frame(&gif::Frame {
                width: 16,
                height: 12,
                delay: 10,
                dispose: gif::DisposalMethod::Keep,
                transparent: Some(0),
                buffer: Cow::Owned(first),
                ..Default::default()
            })
            .unwrap();
        writer
            .write_frame(&gif::Frame {
                width: 16,
                height: 12,
                delay: 20,
                dispose: ending,
                transparent: Some(0),
                buffer: Cow::Owned(vec![2; 16 * 12]),
                ..Default::default()
            })
            .unwrap();
    }
    bytes
}

#[test]
fn encodes_preserve_original_continuous_cycle_boundary() {
    let mut failures = Vec::new();
    for ending in [
        gif::DisposalMethod::Keep,
        gif::DisposalMethod::Background,
        gif::DisposalMethod::Previous,
    ] {
        let input = source(ending);
        let animation = Animation::decode(&input, DecodeLimits::default()).unwrap();
        let mut variants = Vec::new();
        for compat in [tinygif::Compat::Default, tinygif::Compat::Conservative] {
            let options = Options::new(Fidelity::Exact).compat(compat);
            variants.push((
                format!("exact-{compat:?}"),
                tinygif::encode(&animation, &options).unwrap().bytes,
            ));
            variants.push((
                format!("rd-{compat:?}"),
                Session::new(&animation, &options)
                    .unwrap()
                    .encode_at(112)
                    .unwrap(),
            ));
        }
        let original = playback(&twice(&input));
        for (mode, bytes) in variants {
            let actual = playback(&twice(&bytes));
            assert_eq!(original.len(), actual.len());
            let first_differences = original
                .iter()
                .zip(&actual)
                .take(2)
                .flat_map(|((a, _), (b, _))| a.iter().zip(b))
                .filter(|(a, b)| a[3] != b[3])
                .count();
            let second_differences = original
                .iter()
                .zip(&actual)
                .skip(2)
                .flat_map(|((a, _), (b, _))| a.iter().zip(b))
                .filter(|(a, b)| a[3] != b[3])
                .count();
            assert_eq!(first_differences, 0);
            if second_differences != 0 {
                failures.push(format!(
                    "{ending:?}/{mode}: {second_differences} second-cycle alpha differences"
                ));
            }
            let path = std::env::var_os("TINYGIF_CYCLE_SAVE").map(std::path::PathBuf::from);
            if let Some(path) = path {
                std::fs::write(path.join(format!("{ending:?}-source.gif")), &input).unwrap();
                std::fs::write(path.join(format!("{ending:?}-{mode}.gif")), bytes).unwrap();
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

fn prefix_effect() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut writer = gif::Encoder::new(&mut bytes, 16, 12, &[0, 0, 0, 220, 20, 30]).unwrap();
        writer.set_repeat(gif::Repeat::Infinite).unwrap();
        for (colour, disposal, delay) in [
            (0, gif::DisposalMethod::Background, 5),
            (0, gif::DisposalMethod::Keep, 7),
            (1, gif::DisposalMethod::Keep, 11),
        ] {
            writer
                .write_frame(&gif::Frame {
                    width: 16,
                    height: 12,
                    delay,
                    dispose: disposal,
                    transparent: Some(0),
                    buffer: Cow::Owned(vec![colour; 16 * 12]),
                    ..Default::default()
                })
                .unwrap();
        }
    }
    bytes
}

struct Passing;
impl tinygif::Judge for Passing {
    fn assess(&self, _: &[u8]) -> Result<tinygif::Verdict, tinygif::JudgeError> {
        Ok(tinygif::Verdict::Scored {
            mean: 100.0,
            worst: 100.0,
            target: 75.0,
            worst_allowance: 10.0,
        })
    }
}

#[test]
fn invisible_first_cycle_clear_is_not_merged_out_of_an_accumulating_loop() {
    let input = prefix_effect();
    let animation = Animation::decode(&input, DecodeLimits::default()).unwrap();
    let expected = support::continuous_timeline(&input, 2);
    for fidelity in [Fidelity::Exact, Fidelity::Judged(&Passing)] {
        let bytes = tinygif::encode(&animation, &Options::new(fidelity))
            .unwrap()
            .bytes;
        assert_eq!(expected, support::continuous_timeline(&bytes, 2));
    }
    let rd = Session::new(&animation, &Options::new(Fidelity::Exact))
        .unwrap()
        .encode_at(112)
        .unwrap();
    assert_eq!(expected, support::continuous_timeline(&rd, 2));
}

#[test]
fn raw_builder_images_reset_transparent_openings_instead_of_accumulating() {
    let input = source(gif::DisposalMethod::Background);
    let original = Animation::decode(&input, DecodeLimits::default()).unwrap();
    let mut builder = Animation::builder(16, 12).repeat(tinygif::Repeat::Infinite);
    for t in 0..original.frame_count() {
        let (pixels, delay) = original.frame(t).unwrap();
        builder.push_pixels(pixels.to_vec(), delay).unwrap();
    }
    let animation = builder.finish().unwrap();
    let expected = support::continuous_timeline(&input, 2);
    let exact = tinygif::encode(&animation, &Options::new(Fidelity::Exact)).unwrap();
    assert_eq!(expected, support::continuous_timeline(&exact.bytes, 2));
    let rd = Session::new(&animation, &Options::new(Fidelity::Exact))
        .unwrap()
        .encode_at(112)
        .unwrap();
    let expected_masks: Vec<_> = playback(&twice(&input))
        .into_iter()
        .map(|(p, d)| (p.into_iter().map(|p| p[3]).collect::<Vec<_>>(), d))
        .collect();
    let actual_masks: Vec<_> = playback(&twice(&rd))
        .into_iter()
        .map(|(p, d)| (p.into_iter().map(|p| p[3]).collect::<Vec<_>>(), d))
        .collect();
    assert_eq!(expected_masks, actual_masks);
}

#[test]
fn previous_can_reveal_carry_after_an_opaque_opening() {
    for repeat in [
        None,
        Some(gif::Repeat::Infinite),
        Some(gif::Repeat::Finite(3)),
    ] {
        let mut input = Vec::new();
        {
            let mut writer =
                gif::Encoder::new(&mut input, 8, 4, &[0, 0, 0, 220, 20, 30, 20, 40, 220]).unwrap();
            if let Some(repeat) = repeat {
                writer.set_repeat(repeat).unwrap();
            }
            for (colour, disposal) in [
                (1, gif::DisposalMethod::Previous),
                (0, gif::DisposalMethod::Keep),
                (2, gif::DisposalMethod::Keep),
            ] {
                writer
                    .write_frame(&gif::Frame {
                        width: 8,
                        height: 4,
                        delay: 7,
                        dispose: disposal,
                        transparent: Some(0),
                        buffer: Cow::Owned(vec![colour; 32]),
                        ..Default::default()
                    })
                    .unwrap();
            }
        }
        let animation = Animation::decode(&input, DecodeLimits::default()).unwrap();
        let cycles = if repeat.is_none() { 1 } else { 3 };
        let expected = support::continuous_timeline(&input, cycles);
        for effort in [
            tinygif::Effort::Fast,
            tinygif::Effort::Normal,
            tinygif::Effort::Max,
        ] {
            let options = Options::new(Fidelity::Exact).effort(effort);
            let exact = tinygif::encode(&animation, &options).unwrap();
            assert_eq!(expected, support::continuous_timeline(&exact.bytes, cycles));
            let session = Session::new(&animation, &options).unwrap();
            for lambda in [0, 64, 112, 160] {
                let bytes = session.encode_at(lambda).unwrap();
                assert_eq!(
                    expected,
                    support::continuous_timeline(&bytes, cycles),
                    "{repeat:?} {effort:?} {lambda}"
                );
            }
        }
    }
}

#[test]
fn terminal_previous_preserves_the_carried_colour_not_only_alpha() {
    let mut input = Vec::new();
    {
        let mut writer =
            gif::Encoder::new(&mut input, 8, 4, &[0, 0, 0, 220, 20, 30, 20, 40, 220]).unwrap();
        writer.set_repeat(gif::Repeat::Infinite).unwrap();
        for (colour, disposal) in [
            (0, gif::DisposalMethod::Keep),
            (1, gif::DisposalMethod::Keep),
            (2, gif::DisposalMethod::Previous),
        ] {
            writer
                .write_frame(&gif::Frame {
                    width: 8,
                    height: 4,
                    delay: 7,
                    dispose: disposal,
                    transparent: Some(0),
                    buffer: Cow::Owned(vec![colour; 32]),
                    ..Default::default()
                })
                .unwrap();
        }
    }
    let animation = Animation::decode(&input, DecodeLimits::default()).unwrap();
    let expected = support::continuous_timeline(&input, 3);
    let options = Options::new(Fidelity::Exact);
    let exact = tinygif::encode(&animation, &options).unwrap();
    assert_eq!(expected, support::continuous_timeline(&exact.bytes, 3));
    let session = Session::new(&animation, &options).unwrap();
    for lambda in [0, 64, 112, 160] {
        let output = session.encode_at(lambda).unwrap();
        assert_eq!(expected, support::continuous_timeline(&output, 3));
    }
}

#[test]
fn source_replay_shares_colours_without_losing_black_or_prefix_effects() {
    use support::{RawFrame, RawGif};
    let transparent = [23, 1, 9];
    let mut gif = RawGif::new(32, 32, Some(vec![transparent, [0, 0, 0]]));
    gif.loop_count = Some(0);
    for disposal in [2, 1] {
        gif = gif.frame(
            RawFrame::new(0, 0, 32, 32, vec![0; 1024])
                .transparent(0)
                .dispose(disposal)
                .delay(10),
        );
    }
    for (colour, disposal, x, y) in [
        ([0, 0, 0], 1, 5, 10),
        ([255, 24, 80], 3, 15, 10),
        ([24, 255, 80], 2, 5, 16),
        ([24, 80, 255], 1, 15, 15),
        ([230, 230, 24], 1, 10, 10),
    ] {
        gif = gif.frame(
            RawFrame::new(x, y, 16, 16, vec![1; 256])
                .local(vec![transparent, colour])
                .transparent(0)
                .dispose(disposal)
                .delay(10),
        );
    }
    let input = gif.to_bytes();
    let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
    let output = tinygif::encode(&source, &Options::new(Fidelity::Exact))
        .unwrap()
        .bytes;
    let mut reader = gif::DecodeOptions::new()
        .read_info(output.as_slice())
        .unwrap();
    assert!(
        reader.global_palette().is_some(),
        "replay duplicated every local palette"
    );
    let mut locals = 0;
    let mut count = 0;
    while let Some(frame) = reader.read_next_frame().unwrap() {
        locals += usize::from(frame.palette.is_some());
        count += 1;
    }
    assert_eq!(count, 7);
    assert!(
        locals > 0 && locals < count,
        "the measured prefix should share a subset"
    );
    assert_eq!(
        support::continuous_timeline(&input, 3),
        support::continuous_timeline(&output, 3)
    );
}

#[test]
fn long_keep_holds_fold_without_merging_transparent_background_controls() {
    use support::{RawFrame, RawGif};
    let mut gif = RawGif::new(1, 1, Some(vec![[23, 1, 9], [0, 0, 0]]));
    gif.loop_count = Some(0);
    for _ in 0..2 {
        gif = gif.frame(
            RawFrame::new(0, 0, 1, 1, vec![0])
                .transparent(0)
                .dispose(2)
                .delay(2),
        );
    }
    for index in 0..40_000 {
        gif = gif.frame(
            RawFrame::new(0, 0, 1, 1, vec![u8::from(index % 2 == 0)])
                .transparent(0)
                .dispose(1)
                .delay(2),
        );
    }
    let input = gif.to_bytes();
    let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
    let output = tinygif::encode(&source, &Options::new(Fidelity::Exact))
        .unwrap()
        .bytes;
    let mut reader = gif::DecodeOptions::new()
        .read_info(output.as_slice())
        .unwrap();
    let mut controls = Vec::new();
    while let Some(frame) = reader.read_next_frame().unwrap() {
        controls.push((frame.dispose, frame.delay));
    }
    assert_eq!(
        controls,
        vec![
            (gif::DisposalMethod::Background, 2),
            (gif::DisposalMethod::Background, 2),
            (gif::DisposalMethod::Keep, 65_534),
            (gif::DisposalMethod::Keep, 14_466),
        ]
    );
    assert!(output.len() < 200);
    assert_eq!(
        support::continuous_timeline(&input, 3),
        support::continuous_timeline(&output, 3)
    );
}

#[cfg(feature = "judge")]
#[test]
fn palette_search_keeps_the_original_accumulating_cycle() {
    let input = include_bytes!("fixtures/scene-full-palette.gif");
    let source = Animation::decode(input, DecodeLimits::default()).unwrap();
    for target in [68.0, 72.0, 75.0] {
        let output = tinygif::encode(&source, &Options::new(Fidelity::perceptual(target))).unwrap();
        assert!(
            output.bytes.len() <= 908,
            "T={target}: {} bytes",
            output.bytes.len()
        );
        assert!(output.verdict.as_ref().unwrap().passes());
        let masks = |bytes: &[u8]| {
            let mut result: Vec<(Vec<u8>, u64)> = Vec::new();
            for (pixels, delay) in support::continuous_timeline(bytes, 3) {
                let mask: Vec<_> = pixels.iter().map(|p| p[3]).collect();
                if let Some((_, duration)) = result.last_mut().filter(|(p, _)| p == &mask) {
                    *duration += delay;
                } else {
                    result.push((mask, delay));
                }
            }
            result
        };
        assert_eq!(masks(input), masks(&output.bytes), "T={target}");
    }
}
