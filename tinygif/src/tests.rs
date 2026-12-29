//! Tests of the whole path: decode, Exact encode, the bytes that come out. Smaller pieces have
//! their tests in their own modules.

use crate::animation::{Animation, DecodeLimits, PlayedDelay, Px, Repeat};
use crate::exact;
use crate::source::Disposal;
use crate::testutil::{
    assert_same_playback, decode, random_animation, random_gif, repository_gifs, timeline, Rng,
};
use crate::{
    encode, memory_estimate, Block, BlockKind, Compat, DecodeError, Error, Fidelity, Options,
    Shape, Stop, Unsupported,
};

fn exact_bytes(source: &Animation) -> Vec<u8> {
    encode(source, &Options::new(Fidelity::Exact))
        .expect("exact encode")
        .bytes
}

fn gif_with_repeat_blocks(header: &[u16], late: Option<(usize, u16)>) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut writer = gif::Encoder::new(&mut bytes, 16, 16, &[0, 0, 0, 240, 240, 240]).unwrap();
        let repeat = |n| {
            if n == 0 {
                gif::Repeat::Infinite
            } else {
                gif::Repeat::Finite(n)
            }
        };
        for &count in header {
            writer.set_repeat(repeat(count)).unwrap();
        }
        for index in 0..2 {
            writer
                .write_frame(&gif::Frame {
                    width: 16,
                    height: 16,
                    delay: 10,
                    buffer: std::borrow::Cow::Owned(
                        (0..256).map(|p| ((p + index) % 2) as u8).collect(),
                    ),
                    ..Default::default()
                })
                .unwrap();
            if let Some((after, count)) = late.filter(|(after, _)| *after == index) {
                assert_eq!(after, index);
                writer.set_repeat(repeat(count)).unwrap();
            }
        }
    }
    bytes
}

#[test]
fn the_last_header_loop_setting_matches_independent_playback() {
    for counts in [&[][..], &[0, 3], &[3, 0], &[7, 1], &[0, 0], &[4, 4]] {
        let input = gif_with_repeat_blocks(counts, None);
        let source = decode(&input);
        let expected = match counts.last() {
            None => Repeat::Once,
            Some(0) => Repeat::Infinite,
            Some(&n) => Repeat::Times(n),
        };
        assert_eq!(source.repeat(), expected, "{counts:?}");
        let output = exact_bytes(&source);
        assert_same_playback(&source, &decode(&output));
        let expected = match expected {
            Repeat::Once => zengif::Repeat::Once,
            Repeat::Infinite => zengif::Repeat::Infinite,
            Repeat::Times(n) => zengif::Repeat::Count(n),
        };
        for bytes in [&input, &output] {
            let (metadata, frames, _) =
                zengif::decode_gif(bytes, zengif::Limits::none(), &zengif::Unstoppable).unwrap();
            assert_eq!(metadata.repeat, expected);
            assert_eq!(frames.len(), 2);
        }
        #[cfg(feature = "judge")]
        {
            let judge = crate::Ssimulacra2Judge::new(&source, 88.0).unwrap();
            for bytes in [&input, &output] {
                assert!(crate::Judge::assess(&judge, bytes).unwrap().passes());
            }
        }
    }
}

#[test]
fn loop_settings_after_an_image_are_not_moved_to_the_header() {
    for header in [&[][..], &[0], &[3]] {
        for after in [0, 1] {
            for count in [0, 3] {
                let input = gif_with_repeat_blocks(header, Some((after, count)));
                assert!(matches!(
                    Animation::decode(&input, DecodeLimits::default()),
                    Err(Error::Unsupported(Unsupported::LoopExtensionAfterImage))
                ));
            }
        }
    }
}

#[test]
fn complete_index_planes_preserve_short_interlaced_rows_and_clipping() {
    use std::borrow::Cow;
    for width in 1..=9u16 {
        for height in 1..=18u16 {
            let mut stored = Vec::new();
            for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
                for y in (start..height).step_by(step) {
                    stored.extend((0..width).map(|x| (y * width + x) as u8));
                }
            }
            for clipped in [false, true] {
                let (cw, ch) = if clipped {
                    (width.div_ceil(2), height.div_ceil(2))
                } else {
                    (width, height)
                };
                let mut bytes = Vec::new();
                {
                    let table: Vec<_> = (0..=255u8).flat_map(|v| [v; 3]).collect();
                    let mut encoder = gif::Encoder::new(&mut bytes, cw, ch, &table).unwrap();
                    encoder
                        .write_frame(&gif::Frame {
                            width,
                            height,
                            interlaced: true,
                            delay: 5,
                            buffer: Cow::Borrowed(&stored),
                            ..Default::default()
                        })
                        .unwrap();
                }
                let decoded = decode(&bytes);
                let (pixels, _) = decoded.frame(0).unwrap();
                for (n, &pixel) in pixels.iter().enumerate() {
                    let value =
                        ((n / usize::from(cw)) * usize::from(width) + n % usize::from(cw)) as u8;
                    assert_eq!(
                        pixel,
                        Px::opaque(value, value, value),
                        "{width}x{height}, clip={clipped}, pixel {n}"
                    );
                }
                assert_same_playback(&decoded, &decode(&exact_bytes(&decoded)));
            }
        }
    }
}

#[test]
fn short_row_lzw_boundary_decodes_and_reencodes_with_independent_playback() {
    let bytes = include_bytes!("../tests/fixtures/reader-boundaries/interlaced-row-boundary.gif");
    // This input belongs to the reader-boundary corpus rather than the legacy
    // decoder's differential corpus: its row reader is precisely what fails.
    let old =
        zengif::decode_gif(bytes, zengif::Limits::default(), &zengif::Unstoppable).unwrap_err();
    assert!(old.to_string().contains("image truncated"));
    let source = decode(bytes);
    assert_eq!(source.canvas(), (30, 12));
    assert_eq!(source.frame_count(), 4);
    let exact = exact_bytes(&source);
    assert_same_playback(&source, &decode(&exact));
    let (_, shown, _) =
        zengif::decode_gif(&exact, zengif::Limits::default(), &zengif::Unstoppable).unwrap();
    for (index, frame) in shown.iter().enumerate() {
        let (pixels, _) = source.frame(index).unwrap();
        for (ours, theirs) in pixels.iter().zip(&frame.pixels) {
            assert_eq!(ours.to_rgba(), [theirs.r, theirs.g, theirs.b, theirs.a]);
        }
    }
    for limit in [1, 100, 1000] {
        assert!(Animation::decode(bytes, DecodeLimits::default().max_bytes(limit)).is_err());
    }
    assert!(Animation::decode(bytes, DecodeLimits::default().max_frames(3)).is_err());
    assert!(Animation::decode(&bytes[..bytes.len() - 3], DecodeLimits::default()).is_err());
}

/// The disposal codes of the frames in a file, read by `gif`.
fn disposals(bytes: &[u8]) -> Vec<gif::DisposalMethod> {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options.read_info(bytes).unwrap();
    let mut found = Vec::new();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        found.push(frame.dispose);
    }
    found
}

#[test]
fn the_repository_gifs_decode_like_zengif() {
    for path in repository_gifs() {
        let bytes = std::fs::read(&path).unwrap();
        let ours = decode(&bytes);
        let (metadata, frames, _) =
            zengif::decode_gif(&bytes, zengif::Limits::default(), &zengif::Unstoppable).unwrap();
        assert_eq!(ours.canvas(), (metadata.width, metadata.height), "{path:?}");
        assert_eq!(ours.frame_count(), frames.len(), "{path:?}");
        for (index, theirs) in frames.iter().enumerate() {
            let (pixels, delay) = ours.frame(index).unwrap();
            assert_eq!(
                delay,
                PlayedDelay::from_centiseconds(theirs.delay),
                "{path:?} frame {index}"
            );
            let same = pixels.iter().zip(&theirs.pixels).all(|(ours, theirs)| {
                if theirs.a == 0 {
                    ours.is_transparent()
                } else {
                    ours.to_rgba() == [theirs.r, theirs.g, theirs.b, 255]
                }
            });
            assert!(same, "{path:?} frame {index} differs");
        }
    }
}

/// Whether a zengif pixel is our pixel: transparent where it is, the same colour where not.
fn same_pixel(ours: Px, theirs: &zengif::Rgba) -> bool {
    if theirs.a == 0 {
        ours.is_transparent()
    } else {
        ours.to_rgba() == [theirs.r, theirs.g, theirs.b, 255]
    }
}

/// Decodes `out` with zengif, which shares no code with `Screen`, and checks that every frame
/// it composes is the source's picture for as long as it plays.
fn assert_zengif_plays(source: &Animation, out: &[u8], what: &str) {
    let (_, frames, _) =
        zengif::decode_gif(out, zengif::Limits::default(), &zengif::Unstoppable).unwrap();
    let mut next = 0;
    for theirs in &frames {
        let mut remaining = PlayedDelay::from_centiseconds(theirs.delay).centiseconds();
        while remaining > 0 {
            let (pixels, delay) = source
                .frame(next)
                .unwrap_or_else(|| panic!("{what}: plays longer"));
            assert!(
                pixels
                    .iter()
                    .zip(&theirs.pixels)
                    .all(|(ours, theirs)| same_pixel(*ours, theirs)),
                "{what}: source frame {next} differs in zengif"
            );
            assert!(
                delay.centiseconds() <= remaining,
                "{what}: delays differ at frame {next}"
            );
            remaining -= delay.centiseconds();
            next += 1;
        }
    }
    assert_eq!(next, source.frame_count(), "{what}: plays shorter");
}

#[test]
fn exact_output_of_the_repository_gifs_plays_identically_in_both_decoders() {
    for path in repository_gifs() {
        let bytes = std::fs::read(&path).unwrap();
        let source = decode(&bytes);
        let out = exact_bytes(&source);
        assert_same_playback(&source, &decode(&out));
        assert_zengif_plays(&source, &out, &format!("{path:?}"));
    }
}

#[test]
fn random_outputs_play_identically_in_zengif() {
    // Builder animations have no out-of-table indices or clipped rectangles, the places where
    // decoders legitimately differ, so zengif is a fair judge of disposal and transparency.
    let mut rng = Rng(0x2E9);
    for round in 0..200 {
        let source = random_animation(&mut rng);
        let out = exact_bytes(&source);
        assert_zengif_plays(&source, &out, &format!("round {round}"));
    }
}

#[test]
fn random_gifs_survive_exact_encoding() {
    let mut rng = Rng(0x5EED);
    for round in 0..300 {
        let bytes = random_gif(&mut rng);
        let source = decode(&bytes);
        // The blocks the caller's policy keeps are written, in order, and nothing else.
        let kept = source.blocks().to_vec();
        let out = encode(&source, &Options::new(Fidelity::Exact).blocks(kept.clone()))
            .unwrap()
            .bytes;
        let again = decode(&out);
        assert_same_playback(&source, &again);
        assert_eq!(again.blocks(), &kept[..], "round {round}");
        assert!(decode(&exact_bytes(&source)).blocks().is_empty());
        // And the conservative tier, which must not use Previous.
        let conservative = encode(
            &source,
            &Options::new(Fidelity::Exact).compat(Compat::Conservative),
        );
        match conservative {
            Ok(outcome) => {
                assert_same_playback(&source, &decode(&outcome.bytes));
                let had_previous = disposals(&bytes).contains(&gif::DisposalMethod::Previous);
                if !had_previous {
                    assert!(
                        !disposals(&outcome.bytes).contains(&gif::DisposalMethod::Previous),
                        "round {round}"
                    );
                }
            }
            Err(Error::Unrepresentable { .. }) => {
                assert!(
                    disposals(&bytes).contains(&gif::DisposalMethod::Previous),
                    "round {round}"
                );
            }
            Err(other) => panic!("round {round}: {other}"),
        }
    }
}

#[test]
fn random_builder_animations_survive_exact_encoding() {
    let mut rng = Rng(0xA11CE);
    for round in 0..300 {
        let source = random_animation(&mut rng);
        let out = exact_bytes(&source);
        let again = decode(&out);
        assert_same_playback(&source, &again);
        let conservative = encode(
            &source,
            &Options::new(Fidelity::Exact).compat(Compat::Conservative),
        )
        .unwrap();
        assert!(
            !disposals(&conservative.bytes).contains(&gif::DisposalMethod::Previous),
            "round {round}"
        );
    }
}

#[test]
fn every_disposal_is_used_and_survives() {
    // The random animations cover Keep, Background and Previous; check each appears.
    let mut rng = Rng(0xD15);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..300 {
        let source = random_animation(&mut rng);
        for method in disposals(&exact_bytes(&source)) {
            seen.insert(method as u8);
        }
    }
    assert!(seen.contains(&(gif::DisposalMethod::Keep as u8)));
    assert!(seen.contains(&(gif::DisposalMethod::Background as u8)));
    assert!(seen.contains(&(gif::DisposalMethod::Previous as u8)));
}

#[test]
fn replaying_every_source_frame_is_total_and_exact() {
    let mut rng = Rng(0x7A15C);
    for round in 0..200 {
        let bytes = random_gif(&mut rng);
        let source = decode(&bytes);
        let mut settings = exact::Settings::new(Compat::Default, None);
        settings.force_transcode = true;
        let out = match exact::encode(&source, &[], &settings) {
            Ok(out) => out,
            Err(failure) => panic!("round {round}: {failure:?}"),
        };
        settings.no_grouped_replay = true;
        let popular = exact::encode(&source, &[], &settings).unwrap();
        assert!(
            out.len() <= popular.len(),
            "grouped replay grew in round {round}"
        );
        settings.no_shared_replay = true;
        let local = exact::encode(&source, &[], &settings).unwrap();
        assert!(
            out.len() <= local.len(),
            "round {round}: {} > {}",
            out.len(),
            local.len()
        );
        crate::verify::check(&out, &source, &[]).unwrap_or_else(|e| panic!("round {round}: {e}"));
        assert_same_playback(&source, &decode(&out));
    }
}

#[test]
fn a_frame_the_plan_cannot_store_is_replayed_from_the_source() {
    let mut rng = Rng(0xFA11);
    let mut replays = 0;
    for round in 0..200 {
        let bytes = random_gif(&mut rng);
        let source = decode(&bytes);
        let steps = source.frame_count();
        for fail in 0..steps {
            let mut settings = exact::Settings::new(Compat::Default, None);
            settings.fail_plan_at = Some(fail);
            match exact::encode(&source, &[], &settings) {
                Ok(out) => {
                    crate::verify::check(&out, &source, &[])
                        .unwrap_or_else(|e| panic!("round {round} fail {fail}: {e}"));
                    assert_eq!(
                        exact::encode_competing(
                            &source,
                            &[],
                            &settings,
                            &std::sync::atomic::AtomicUsize::new(1),
                        )
                        .unwrap(),
                        Some(out),
                        "a later replay must not be excluded by an earlier plan prefix"
                    );
                    replays += 1;
                }
                Err(other) => panic!("round {round} fail {fail}: {other:?}"),
            }
        }
    }
    assert!(replays > 300);
}

#[test]
fn more_than_256_colours_is_unrepresentable_for_builder_input() {
    let mut builder = Animation::builder(32, 32);
    let pixels: Vec<Px> = (0..32 * 32)
        .map(|i| Px::opaque((i % 256) as u8, (i / 256) as u8, 7))
        .collect();
    builder
        .push_pixels(pixels, PlayedDelay::from_millis(40))
        .unwrap();
    let source = builder.finish().unwrap();
    match encode(&source, &Options::new(Fidelity::Exact)) {
        Err(Error::Unrepresentable { frame: 0, colours }) => assert!(colours > 256, "{colours}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_decoded_frame_that_needs_every_slot_is_replayed() {
    // Frame 0 is a cropped 16 x 16 patch of 256 different colours with no transparent index:
    // stored from scratch it needs 256 colours and an index for the blank canvas around it.
    // The source file had neither; the replay keeps its form.
    let mut rng = Rng(1);
    let table: Vec<[u8; 3]> = (0..256)
        .map(|i| [i as u8, 255 - i as u8, rng.below(256) as u8])
        .collect();
    let indices: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let cells: Vec<u16> = indices
        .iter()
        .map(|&i| crate::lzw::HAS_COLOUR | u16::from(i))
        .collect();
    let spec = crate::lzw::ParseSpec {
        min_code_size: 8,
        t_symbol: 0,
        alt: crate::lzw::Alt::ColourOnly,
        clear: crate::lzw::ClearPolicy::Eager,
    };
    let parsed = crate::lzw::parse(&cells, &spec, &mut crate::lzw::Trie::new()).unwrap();
    let frame = crate::write::OutFrame {
        rect: crate::source::Rect {
            x: 2,
            y: 2,
            w: 16,
            h: 16,
        },
        delay: PlayedDelay::from_centiseconds(5),
        disposal: Disposal::Keep,
        transparent: None,
        local: Some(table),
        min_code_size: 8,
        data: crate::lzw::pack(&parsed.codes, 8),
    };
    let layout = crate::write::Layout {
        canvas: (20, 20),
        repeat: Repeat::Once,
        blocks: &[],
        global: None,
    };
    let bytes = crate::write::write(&layout, &[frame]);
    let source = decode(&bytes);
    let out = exact_bytes(&source);
    assert_same_playback(&source, &decode(&out));
    assert_eq!(
        exact::encode_competing(
            &source,
            &[],
            &exact::Settings::new(Compat::Default, None),
            &std::sync::atomic::AtomicUsize::new(1),
        )
        .unwrap(),
        Some(out),
        "a 256-colour source keeps its replay path"
    );
}

#[test]
fn delays_of_zero_one_and_two_play_as_a_browser_plays_them() {
    // Frames of 0, 1 and 2 cs are 10, 10 and 2 cs. Identical neighbours merge only into a delay
    // that plays as long as they did.
    let a = Px::opaque(1, 2, 3);
    let mut builder = Animation::builder(2, 1);
    for cs in [0u16, 1, 2, 2, 1] {
        builder
            .push_pixels(vec![a, a], PlayedDelay::from_centiseconds(cs))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let out = exact_bytes(&source);
    let again = decode(&out);
    assert_eq!(again.frame_count(), 1);
    assert_eq!(
        again.frame(0).unwrap().1.centiseconds(),
        10 + 10 + 2 + 2 + 10
    );
    assert_same_playback(&source, &again);

    // Two frames that would overflow a delay stay two.
    let mut builder = Animation::builder(1, 1);
    for _ in 0..2 {
        builder
            .push_pixels(vec![a], PlayedDelay::from_centiseconds(40000))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let again = decode(&exact_bytes(&source));
    assert_eq!(again.frame_count(), 2);
    assert_same_playback(&source, &again);
}

#[test]
fn blocks_are_written_as_given_after_the_loop_extension() {
    let source = decode(&random_gif(&mut Rng(77)));
    let comment = Block {
        kind: BlockKind::Comment,
        bytes: vec![0x21, 0xfe, 3, b'a', b'b', b'c', 0],
    };
    let mut app = vec![0x21, 0xff, 11];
    app.extend_from_slice(b"MYAPP\0\0\0abc");
    app.extend_from_slice(&[2, 1, 2, 0]);
    let app = Block {
        kind: BlockKind::App {
            id: *b"MYAPP\0\0\0abc",
        },
        bytes: app,
    };
    let out = encode(
        &source,
        &Options::new(Fidelity::Exact).blocks(vec![app.clone(), comment.clone()]),
    )
    .unwrap();
    let again = decode(&out.bytes);
    assert_eq!(again.blocks(), &[app.clone(), comment.clone()][..]);
    // Not carried unless asked for.
    let plain = decode(&exact_bytes(&source));
    assert!(plain.blocks().is_empty());
    // Plain text, loop extensions and malformed blocks are refused.
    for (block, expect_unsupported) in [
        (
            Block {
                kind: BlockKind::PlainText,
                bytes: vec![0x21, 0x01, 0],
            },
            true,
        ),
        (
            Block {
                kind: BlockKind::Comment,
                bytes: vec![0x21, 0xfe, 5, 1, 0],
            },
            false,
        ),
        (
            Block {
                kind: BlockKind::App {
                    id: *b"NETSCAPE2.0",
                },
                bytes: [&[0x21u8, 0xff, 11][..], b"NETSCAPE2.0", &[3, 1, 0, 0, 0]].concat(),
            },
            false,
        ),
    ] {
        match encode(&source, &Options::new(Fidelity::Exact).blocks(vec![block])) {
            Err(Error::Unsupported(Unsupported::PlainTextBlock)) => assert!(expect_unsupported),
            Err(Error::Input(_)) => assert!(!expect_unsupported),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn icc_and_xmp_blocks_are_classified_and_kept_verbatim() {
    let mut icc = vec![0x21, 0xff, 11];
    icc.extend_from_slice(b"ICCRGBG1012");
    icc.extend_from_slice(&[4, 1, 2, 3, 4, 0]);
    let mut xmp = vec![0x21, 0xff, 11];
    xmp.extend_from_slice(b"XMP DataXMP");
    xmp.extend_from_slice(&[3, b'<', b'x', b'>', 0]);
    let blocks = vec![
        Block {
            kind: BlockKind::Icc,
            bytes: icc,
        },
        Block {
            kind: BlockKind::Xmp,
            bytes: xmp,
        },
        Block {
            kind: BlockKind::Comment,
            bytes: vec![0x21, 0xfe, 2, b'h', b'i', 0],
        },
    ];
    let mut builder = Animation::builder(1, 1).blocks(blocks.clone());
    builder
        .push_pixels(vec![Px::opaque(1, 1, 1)], PlayedDelay::from_millis(40))
        .unwrap();
    let source = builder.finish().unwrap();
    let out = encode(
        &source,
        &Options::new(Fidelity::Exact).blocks(source.blocks().to_vec()),
    )
    .unwrap();
    assert_eq!(decode(&out.bytes).blocks(), &blocks[..]);
}

#[test]
fn the_repeat_is_kept() {
    let mut rng = Rng(5);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..60 {
        let source = decode(&random_gif(&mut rng));
        let again = decode(&exact_bytes(&source));
        assert_eq!(again.repeat(), source.repeat());
        seen.insert(
            format!("{:?}", source.repeat())
                .chars()
                .take(4)
                .collect::<String>(),
        );
    }
    assert!(seen.len() >= 3, "{seen:?}");
}

struct Always;
impl Stop for Always {
    fn should_stop(&self) -> bool {
        true
    }
}

struct After(std::sync::atomic::AtomicU32, u32);
impl Stop for After {
    fn should_stop(&self) -> bool {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= self.1
    }
}

#[test]
fn stop_is_polled_per_frame() {
    let mut rng = Rng(9);
    let source = random_animation(&mut rng);
    assert!(matches!(
        encode(&source, &Options::new(Fidelity::Exact).stop(&Always)),
        Err(Error::Stopped)
    ));
    // Stopping later, in the middle of the frames, also gives Stopped, never partial bytes.
    let mut builder = Animation::builder(4, 1);
    for i in 0..6u8 {
        builder
            .push_pixels(
                vec![Px::opaque(i, 0, 0); 4],
                PlayedDelay::from_centiseconds(5),
            )
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let late = After(std::sync::atomic::AtomicU32::new(0), 3);
    assert!(matches!(
        encode(&source, &Options::new(Fidelity::Exact).stop(&late)),
        Err(Error::Stopped)
    ));
}

#[test]
fn max_bytes_is_a_cap() {
    let source = decode(&std::fs::read(&repository_gifs()[0]).unwrap());
    let full = exact_bytes(&source);
    assert!(encode(
        &source,
        &Options::new(Fidelity::Exact).max_bytes(full.len())
    )
    .is_ok());
    match encode(
        &source,
        &Options::new(Fidelity::Exact).max_bytes(full.len() - 1),
    ) {
        Err(Error::NotReached {
            best: None,
            smallest_passing_over_cap: Some(size),
        }) => assert_eq!(size, full.len()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn decode_limits_and_damaged_files() {
    let paths = repository_gifs();
    let bytes = std::fs::read(&paths[0]).unwrap();
    let source = decode(&bytes);
    assert!(source.frame_count() > 1);
    let few = Animation::decode(&bytes, DecodeLimits::default().max_frames(1));
    assert!(
        matches!(
            few,
            Err(Error::Decode(DecodeError::LimitExceeded { what: "frames" }))
        ),
        "{:?}",
        few.err()
    );
    let small = Animation::decode(&bytes, DecodeLimits::default().max_bytes(1000));
    assert!(
        matches!(small, Err(Error::Decode(DecodeError::LimitExceeded { .. }))),
        "{:?}",
        small.err()
    );

    for cut in [3usize, 20, bytes.len() / 2, bytes.len() - 5] {
        let result = Animation::decode(&bytes[..cut], DecodeLimits::default());
        assert!(
            matches!(result, Err(Error::Decode(_))),
            "cut at {cut}: {:?}",
            result.err()
        );
    }
    assert!(matches!(
        Animation::decode(b"not a gif at all", DecodeLimits::default()),
        Err(Error::Decode(DecodeError::Malformed("not a GIF")))
    ));
    // Garbage after the last frame, or a missing trailer, still has all its frames.
    let mut no_trailer = bytes.clone();
    assert_eq!(no_trailer.pop(), Some(0x3b));
    match Animation::decode(&no_trailer, DecodeLimits::default()) {
        Ok(again) => assert_eq!(again.frame_count(), source.frame_count()),
        Err(Error::Decode(DecodeError::Truncated)) => {}
        Err(other) => panic!("{other}"),
    }
}

#[test]
fn memory_estimate_grows_with_the_shape() {
    let options = Options::new(Fidelity::Exact);
    let small = memory_estimate(
        &Shape {
            width: 100,
            height: 100,
            frames: 10,
            input_bytes: 1000,
        },
        &options,
    );
    let long = memory_estimate(
        &Shape {
            width: 100,
            height: 100,
            frames: 100,
            input_bytes: 1000,
        },
        &options,
    );
    let wide = memory_estimate(
        &Shape {
            width: 400,
            height: 100,
            frames: 10,
            input_bytes: 1000,
        },
        &options,
    );
    assert!(long > small && wide > small);
    // The decoded animation alone is 5 bytes per pixel per frame.
    assert!(small >= 5 * 100 * 100 * 10);
}

#[test]
fn memory_estimate_includes_the_judges_declared_retained_state() {
    struct Extra(u64);
    impl crate::Judge for Extra {
        fn assess(&self, _: &[u8]) -> Result<crate::Verdict, crate::JudgeError> {
            unreachable!("estimating memory must not assess output")
        }
        fn extra_memory_bytes(&self) -> u64 {
            self.0
        }
    }
    let shape = Shape {
        width: 17,
        height: 11,
        frames: 4,
        input_bytes: 1000,
    };
    let base = Extra(0);
    let extra = Extra(64 << 20);
    let before = memory_estimate(&shape, &Options::new(Fidelity::Judged(&base)));
    let after = memory_estimate(&shape, &Options::new(Fidelity::Judged(&extra)));
    assert_eq!(after - before, extra.0);
    #[cfg(feature = "judge")]
    assert_eq!(
        after,
        memory_estimate(&shape, &Options::new(Fidelity::perceptual(75.0)))
    );
}

#[test]
fn identical_runs_give_identical_bytes() {
    let mut rng = Rng(31);
    for _ in 0..20 {
        let source = decode(&random_gif(&mut rng));
        assert_eq!(exact_bytes(&source), exact_bytes(&source));
    }
    let path = &repository_gifs()[2];
    let source = decode(&std::fs::read(path).unwrap());
    assert_eq!(exact_bytes(&source), exact_bytes(&source));
    let _ = timeline(&source);
}

/// Prints Exact against input bytes for the corpus of the repository and the scratch corpus of
/// the run that built this crate; run with `--ignored --nocapture`.
#[test]
#[ignore = "prints a table"]
fn bytes_table() {
    let mut paths = repository_gifs();
    if let Some(dir) = std::env::var_os("TINYGIF_CORPUS") {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("anim-") && name.ends_with(".gif") {
                paths.push(entry.path());
            }
        }
    }
    println!("{:<28} {:>10} {:>10}", "file", "input", "exact");
    for path in paths {
        let bytes = std::fs::read(&path).unwrap();
        let source = decode(&bytes);
        let out = exact_bytes(&source);
        println!(
            "{:<28} {:>10} {:>10}",
            path.file_name().unwrap().to_string_lossy(),
            bytes.len(),
            out.len()
        );
    }
}

/// A busy picture with a few things that appear on it and go away again: the shape of an
/// animation whose frames end best with a disposal the rule of thumb under-rates.
fn popup_animation(rng: &mut Rng) -> Animation {
    let width = 24 + rng.below(72) as usize;
    let height = 16 + rng.below(48) as usize;
    let colours: Vec<Px> = (0..3 + rng.below(30))
        .map(|_| {
            Px::opaque(
                rng.below(256) as u8,
                rng.below(256) as u8,
                rng.below(256) as u8,
            )
        })
        .collect();
    let see_through = rng.chance(40);
    let mut background = vec![Px::TRANSPARENT; width * height];
    let mut colour = colours[0];
    for pixel in background.iter_mut() {
        if rng.chance(8) {
            colour = colours[rng.below(colours.len() as u64) as usize];
        }
        *pixel = if see_through && rng.chance(6) {
            Px::TRANSPARENT
        } else {
            colour
        };
    }
    let mut builder = Animation::builder(width as u16, height as u16).repeat(Repeat::Infinite);
    let delay = PlayedDelay::from_centiseconds(10);
    builder.push_pixels(background.clone(), delay).unwrap();
    for _ in 0..4 + rng.below(10) {
        let mut canvas = background.clone();
        for _ in 0..1 + rng.below(3) {
            let (pw, ph) = (
                2 + rng.below(width as u64 / 2) as usize,
                2 + rng.below(height as u64 / 2) as usize,
            );
            let (px, py) = (
                rng.below((width - pw) as u64) as usize,
                rng.below((height - ph) as u64) as usize,
            );
            let mut ink = colours[rng.below(colours.len() as u64) as usize];
            for y in py..py + ph {
                for x in px..px + pw {
                    if rng.chance(10) {
                        ink = colours[rng.below(colours.len() as u64) as usize];
                    }
                    canvas[y * width + x] = if see_through && rng.chance(5) {
                        Px::TRANSPARENT
                    } else {
                        ink
                    };
                }
            }
        }
        builder.push_pixels(canvas, delay).unwrap();
        if rng.chance(30) {
            builder.push_pixels(background.clone(), delay).unwrap();
        }
    }
    builder.finish().unwrap()
}

/// How an Exact encode ends its frames.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ending {
    /// As `gif_lossless.rs` did: by a number that stands for the next frame's work.
    RuleOfThumb,
    /// By the bytes, without following the rule of thumb beside it.
    PricedAlone,
    /// By the bytes, never larger than the rule of thumb's.
    Priced,
}

fn exact_len(source: &Animation, ending: Ending, compat: Compat) -> usize {
    let mut settings = exact::Settings::new(compat, None);
    settings.plan_only = true;
    settings.rule_of_thumb_only = ending == Ending::RuleOfThumb;
    settings.no_rival = ending == Ending::PricedAlone;
    let bytes = exact::encode(source, &[], &settings).expect("exact encode");
    crate::verify::check(&bytes, source, &[]).expect("plays like the source");
    bytes.len()
}

#[test]
fn pricing_the_endings_by_bytes_beats_the_rule_of_thumb_and_never_loses_to_it() {
    let mut rng = Rng(0x90B);
    let (mut old, mut new, mut better) = (0usize, 0usize, 0);
    for round in 0..40 {
        let source = popup_animation(&mut rng);
        let rule = exact_len(&source, Ending::RuleOfThumb, Compat::Default);
        let priced = exact_len(&source, Ending::Priced, Compat::Default);
        assert!(priced <= rule, "round {round}: {rule} became {priced}");
        old += rule;
        new += priced;
        better += usize::from(priced < rule);
    }
    assert!(better >= 5, "only {better} of 40 animations got smaller");
    assert!(new < old, "{old} became {new}");
}

#[test]
fn carried_real_frame_prices_match_fresh_encodes() {
    let mut rng = Rng(0x90B);
    let mut reuses = 0;
    for round in 0..40 {
        let source = popup_animation(&mut rng);
        let reused = exact::Settings::new(Compat::Default, None);
        let mut fresh = exact::Settings::new(Compat::Default, None);
        fresh.no_real_reuse = true;
        let bytes = exact::encode(&source, &[], &reused).unwrap();
        reuses += reused
            .real_reuses
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            exact::encode(&source, &[], &fresh).unwrap(),
            bytes,
            "round {round}"
        );
        assert_eq!(
            exact::encode_smaller_than(&source, &[], &reused, bytes.len() + 1).unwrap(),
            Some(bytes.clone()),
            "bounded round {round}"
        );
        assert_eq!(
            exact::encode_smaller_than(&source, &[], &fresh, bytes.len() + 1).unwrap(),
            Some(bytes),
            "fresh bounded round {round}"
        );
    }
    assert!(reuses > 0, "popup fixtures never reused a priced frame");
}

#[test]
fn bounded_exact_outputs_preserve_bytes_and_playback_at_strict_caps() {
    for compat in [Compat::Default, Compat::Conservative] {
        let mut rng = Rng(0x90B);
        for round in 0..40 {
            let source = popup_animation(&mut rng);
            let settings = exact::Settings::new(compat, None);
            let full = exact::encode(&source, &[], &settings).unwrap();
            crate::verify::check(&full, &source, &[]).unwrap();
            for ceiling in [
                1,
                full.len() / 4,
                full.len() / 2,
                full.len() - 1,
                full.len(),
            ] {
                assert!(
                    exact::encode_smaller_than(&source, &[], &settings, ceiling)
                        .unwrap()
                        .is_none(),
                    "{compat:?}, round {round}, ceiling {ceiling}"
                );
            }
            assert_eq!(
                exact::encode_smaller_than(&source, &[], &settings, full.len() + 1).unwrap(),
                Some(full),
                "{compat:?}, round {round}"
            );
        }
    }
}

#[test]
fn a_fully_opaque_256_colour_book_can_be_bounded_without_replay() {
    use std::sync::atomic::AtomicUsize;
    let mut builder = Animation::builder(16, 16);
    for frame in 0..8usize {
        let pixels = (0..256)
            .map(|p| {
                let id = (p + frame * 13) as u8;
                Px::opaque(id, id.rotate_left(1), id.wrapping_mul(37))
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    for compat in [Compat::Default, Compat::Conservative] {
        let settings = exact::Settings::new(compat, None);
        let full = exact::encode(&source, &[], &settings).unwrap();
        crate::verify::check(&full, &source, &[]).unwrap();
        assert!(
            exact::encode_competing(&source, &[], &settings, &AtomicUsize::new(1))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            exact::encode_competing(&source, &[], &settings, &AtomicUsize::new(full.len() + 1))
                .unwrap(),
            Some(full)
        );
    }
}

#[test]
fn a_competing_exact_bound_can_use_both_pending_lineages_without_losing_a_fit() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut pending_stops = 0;
    for compat in [Compat::Default, Compat::Conservative] {
        let mut rng = Rng(0x90B);
        for round in 0..40 {
            let source = popup_animation(&mut rng);
            let settings = exact::Settings::new(compat, None);
            let full = exact::encode(&source, &[], &settings).unwrap();
            crate::verify::check(&full, &source, &[]).unwrap();
            for limit in [
                1,
                full.len() / 4,
                full.len() / 2,
                full.len(),
                full.len() + 1,
            ] {
                let ceiling = AtomicUsize::new(limit);
                if let Some(bytes) =
                    exact::encode_competing(&source, &[], &settings, &ceiling).unwrap()
                {
                    assert_eq!(bytes, full, "{compat:?}, round {round}, cap {limit}");
                } else {
                    assert!(full.len() >= limit, "a fitting exact plan was discarded");
                }
            }
            assert_eq!(
                exact::encode_competing(&source, &[], &settings, &AtomicUsize::new(full.len() + 1))
                    .unwrap(),
                Some(full)
            );
            pending_stops += settings.pending_stops.load(Ordering::Relaxed);
        }
    }
    assert!(pending_stops > 0, "the bound never used a pending lineage");
}

#[test]
fn the_rule_of_thumb_is_beaten_by_hundreds_of_bytes_on_a_known_animation() {
    // Found by searching 3000 popup animations for the largest saving.
    let source = popup_animation(&mut Rng(13683451582947879726));
    let rule = exact_len(&source, Ending::RuleOfThumb, Compat::Default);
    let priced = exact_len(&source, Ending::Priced, Compat::Default);
    assert!(priced + 500 < rule, "{rule} became {priced}");
    assert_same_playback(&source, &decode(&exact_bytes(&source)));
}

#[test]
fn priced_endings_respect_the_conservative_tier() {
    let mut rng = Rng(0xC0DE);
    for round in 0..40 {
        let source = popup_animation(&mut rng);
        let rule = exact_len(&source, Ending::RuleOfThumb, Compat::Conservative);
        let priced = exact_len(&source, Ending::Priced, Compat::Conservative);
        assert!(priced <= rule, "round {round}: {rule} became {priced}");
        let out = encode(
            &source,
            &Options::new(Fidelity::Exact).compat(Compat::Conservative),
        )
        .unwrap();
        assert!(
            !disposals(&out.bytes).contains(&gif::DisposalMethod::Previous),
            "round {round}"
        );
        assert_same_playback(&source, &decode(&out.bytes));
    }
}

#[test]
fn priced_outputs_play_identically_in_zengif() {
    let mut rng = Rng(0x2D);
    for round in 0..40 {
        let source = popup_animation(&mut rng);
        assert_zengif_plays(&source, &exact_bytes(&source), &format!("round {round}"));
    }
}

#[test]
fn a_priced_pick_that_hurts_later_frames_is_followed_by_the_rule_of_thumb() {
    // Previous restores what the frame before left, so a pick that is cheaper for the next frame
    // can cost the ones after it. In this animation the priced choice alone is larger than the
    // rule of thumb's; the two followed side by side are not.
    let mut rng = Rng(0x90B);
    for _ in 0..2667 {
        popup_animation(&mut rng);
    }
    let source = popup_animation(&mut rng);
    let rule = exact_len(&source, Ending::RuleOfThumb, Compat::Default);
    let alone = exact_len(&source, Ending::PricedAlone, Compat::Default);
    let both = exact_len(&source, Ending::Priced, Compat::Default);
    assert!(
        alone > rule,
        "the case no longer shows the hazard: {rule} and {alone}"
    );
    assert!(both <= rule, "{rule} became {both}");
}
