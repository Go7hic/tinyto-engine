use super::*;

#[test]
fn opaque_full_canvas_encode_drops_the_unused_global_slot() {
    for colours in [4usize, 16, 64, 128] {
        let mut builder = Animation::builder(32, 16);
        let pixels: Vec<_> = (0..512)
            .map(|p| {
                let i = p % colours;
                Px::opaque(
                    ((i & 7) * 36) as u8,
                    (((i >> 3) & 7) * 36) as u8,
                    ((i >> 6) * 255) as u8,
                )
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Normal,
            stop: None,
        };
        let encoded = encode(&job, LambdaIndex(160)).unwrap();
        crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();
        let mut reader = gif::DecodeOptions::new()
            .read_info(encoded.bytes.as_slice())
            .unwrap();
        assert_eq!(reader.global_palette().unwrap().len(), colours * 3);
        assert_eq!(reader.read_next_frame().unwrap().unwrap().transparent, None);
    }
}

#[test]
fn unused_transparency_remaps_lzw_at_palette_boundaries_without_changing_indices() {
    for colours in [2usize, 4, 8, 16, 32, 64, 128] {
        let (w, h) = (250u16, 200u16);
        let mut random = 7u32;
        let indices: Vec<u8> = (0..usize::from(w) * usize::from(h))
            .map(|_| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                (random as usize % colours) as u8
            })
            .collect();
        let mut table: Vec<_> = (0..colours)
            .map(|i| [i as u8, (i * 3) as u8, (i * 7) as u8])
            .collect();
        table.push([0, 0, 0]);
        let old_m = lzw::min_code_size(colours + 1);
        for clear in [
            lzw::ClearPolicy::Eager,
            lzw::ClearPolicy::Never,
            lzw::ClearPolicy::Retroactive,
        ] {
            let data = lzw::FixedReparse::new().pack(&indices, colours as u8, old_m, clear);
            let mut frame = OutFrame {
                rect: Rect::full(w, h),
                delay: PlayedDelay::from_centiseconds(5),
                disposal: Disposal::Keep,
                transparent: Some(colours as u8),
                local: Some(table.clone()),
                min_code_size: old_m,
                data,
            };
            let old_wire = frame.wire_len();
            assert!(remove_unused_transparency(&mut frame, &[], (w, h)));
            assert_eq!(frame.transparent, None);
            assert_eq!(frame.min_code_size, lzw::min_code_size(colours));
            assert!(frame.wire_len() <= old_wire);
            let bytes = write::write(
                &Layout {
                    canvas: (w, h),
                    repeat: crate::Repeat::Once,
                    blocks: &[],
                    global: None,
                },
                &[frame],
            );
            let mut reader = gif::DecodeOptions::new()
                .read_info(bytes.as_slice())
                .unwrap();
            assert_eq!(
                reader.read_next_frame().unwrap().unwrap().buffer.as_ref(),
                indices.as_slice()
            );
        }
    }
}

#[test]
fn transparency_survives_used_literals_background_and_cropped_frames() {
    for (colours, used, disposal, canvas, transparent) in [
        (2usize, true, Disposal::Keep, (16u16, 16u16), 2u8),
        (4, true, Disposal::Keep, (16, 16), 4),
        (4, false, Disposal::Background, (16, 16), 4),
        (4, false, Disposal::Keep, (32, 32), 4),
        (4, false, Disposal::Keep, (16, 16), 0),
    ] {
        let mut indices: Vec<_> = (0..256).map(|i| (i % colours) as u8).collect();
        if used {
            indices[100] = colours as u8;
        }
        let m = lzw::min_code_size(colours + 1);
        let data =
            lzw::FixedReparse::new().pack(&indices, colours as u8, m, lzw::ClearPolicy::Eager);
        let mut frame = OutFrame {
            rect: Rect::full(16, 16),
            delay: PlayedDelay::from_centiseconds(5),
            disposal,
            transparent: Some(transparent),
            local: Some(vec![[0, 0, 0]; colours + 1]),
            min_code_size: m,
            data: data.clone(),
        };
        assert!(!remove_unused_transparency(&mut frame, &[], canvas));
        assert_eq!(frame.data, data);
        assert_eq!(frame.transparent, Some(transparent));
    }
}

#[test]
fn picture_checksum_includes_the_last_unpaired_pixel() {
    let [even, odd] = hash_pixels([0, 1, 2, 3].into_iter());
    let [extra_even, same_odd] = hash_pixels([0, 1, 2, 3, 0].into_iter());
    assert_ne!(even, extra_even);
    assert_eq!(odd, same_odd);
    assert_ne!(
        hash_pixels([0, 1, 2, 3, 0].into_iter()),
        hash_pixels([0, 1, 2, 3, 4].into_iter())
    );
}

#[test]
fn a_partial_picture_checksum_requires_its_exact_draw_rectangle() {
    let (width, height) = (128u16, 128u16);
    let original = vec![Px::opaque(15, 30, 45); usize::from(width) * usize::from(height)];
    let mut changed = original.clone();
    changed[0..8].fill(Px::opaque(230, 200, 30));
    let mut builder = Animation::builder(width, height);
    for frame in [original, changed] {
        builder
            .push_pixels(frame, PlayedDelay::from_centiseconds(5))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let analysis = Analysis::new(&source);
    let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
    let prepared = Prepared::new(&analysis, &tree, search_for(Effort::Fast).k).unwrap();
    let job = Job {
        selected_error: false,
        source: &source,
        analysis: &analysis,
        tree: Some(&tree),
        prepared: &prepared,
        blocks: &[],
        compat: Compat::Default,
        effort: Effort::Fast,
        stop: None,
    };
    let (mut encoded, _) = encode_once(&job, &prepared, LambdaIndex(96), false).unwrap();
    assert!(encoded.moments[0].hash_region.is_none());
    assert!(encoded.moments[1].hash_region.is_some());
    crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();

    encoded.moments[1].hash_region.as_mut().unwrap().y += 1;
    assert_eq!(
        crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments),
        Err("a partial picture check has a different drawing or prior disposal")
    );
}

#[test]
fn hold_disposals_compare_actual_cleared_pixels_exhaustively() {
    let rects: Vec<_> = (0..2u16)
        .flat_map(|y| {
            (y + 1..=2).flat_map(move |bottom| {
                (0..4u16).flat_map(move |x| {
                    (x + 1..=4).map(move |right| Rect {
                        x,
                        y,
                        w: right - x,
                        h: bottom - y,
                    })
                })
            })
        })
        .collect();
    for mask in 0..256 {
        let screen: [u32; 8] = std::array::from_fn(|p| {
            if mask & (1 << p) == 0 {
                0
            } else {
                p as u32 + 1
            }
        });
        for &a in &rects {
            for &b in &rects {
                let clear = |rect: Rect| {
                    let mut after = screen;
                    for y in rect.rows() {
                        after[y * 4 + rect.left()..y * 4 + rect.right()].fill(0);
                    }
                    after
                };
                assert_eq!(
                    same_cleared_pixels(a, b, &screen, 4),
                    clear(a) == clear(b),
                    "mask={mask}, a={a:?}, b={b:?}"
                );
            }
        }
    }
}

#[test]
fn hold_merge_rejects_overflow_and_changed_endings_without_partial_mutation() {
    let full = Rect::full(3, 2);
    let one = Rect {
        x: 1,
        y: 0,
        w: 1,
        h: 1,
    };
    let frame = |rect, delay, disposal, transparent| OutFrame {
        rect,
        delay: PlayedDelay::from_centiseconds(delay),
        disposal,
        transparent,
        local: None,
        min_code_size: 2,
        data: vec![],
    };
    for (before, after, delay, transparent) in [
        (Disposal::Keep, Disposal::Background, 10, Some(1)),
        (Disposal::Background, Disposal::Keep, 10, Some(1)),
        (Disposal::Previous, Disposal::Keep, 10, Some(1)),
        (Disposal::Keep, Disposal::Previous, 10, Some(1)),
        (Disposal::Keep, Disposal::Keep, u16::MAX, Some(1)),
        (Disposal::Keep, Disposal::Background, 10, None),
    ] {
        let mut previous = frame(full, delay, before, transparent);
        let current = frame(one, 10, after, Some(1));
        let mut moment = Moment {
            first: 0,
            last: 2,
            hash: [17, 0],
            hash_region: None,
        };
        assert!(!merge_display_hold(
            &mut previous,
            &mut moment,
            &current,
            3,
            &[1; 6],
            3
        ));
        assert_eq!(previous.delay.centiseconds(), delay);
        assert_eq!(previous.disposal, before);
        assert_eq!((moment.first, moment.last, moment.hash), (0, 2, [17, 0]));
    }
    // Different bounds are safe when every extra pixel is already transparent.
    let mut previous = frame(full, 1, Disposal::Keep, Some(1));
    let current = frame(one, 0, Disposal::Background, Some(1));
    let mut moment = Moment {
        first: 0,
        last: 2,
        hash: [17, 0],
        hash_region: None,
    };
    assert!(merge_display_hold(
        &mut previous,
        &mut moment,
        &current,
        3,
        &[0, 7, 0, 0, 0, 0],
        3
    ));
    assert_eq!(previous.delay.centiseconds(), 20);
    assert_eq!(previous.disposal, Disposal::Background);
    assert_eq!((moment.first, moment.last, moment.hash), (0, 3, [17, 0]));
}

#[test]
fn a_hold_cannot_shift_a_later_identical_run_across_delay_overflow() {
    let mut pixels: Vec<_> = (0..16 * 16)
        .map(|p| {
            if p % 2 == 0 {
                Px::opaque(0, 0, 0)
            } else {
                Px::opaque(255, 255, 255)
            }
        })
        .collect();
    let mut builder = Animation::builder(16, 16);
    builder
        .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(10))
        .unwrap();
    pixels[8 * 16 + 8] = Px::opaque(255, 0, 0);
    builder
        .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(65_520))
        .unwrap();
    builder
        .push_pixels(pixels, PlayedDelay::from_centiseconds(10))
        .unwrap();
    let source = builder.finish().unwrap();
    let analysis = Analysis::new(&source);
    let tree = PaletteTree::new(&analysis, 1);
    let prepared = Prepared::with_cut(&analysis, &tree, 1, 1).unwrap();
    assert!(!analysis.identical[1] && analysis.identical[2]);
    for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
        for compat in [Compat::Default, Compat::Conservative] {
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat,
                effort,
                stop: None,
            };
            let (reference, reference_cost) =
                encode_once_inner::<true, false>(&job, &prepared, LambdaIndex(64), true, false)
                    .unwrap()
                    .unwrap();
            let (actual, actual_cost) =
                encode_once_inner::<true, true>(&job, &prepared, LambdaIndex(64), true, false)
                    .unwrap()
                    .unwrap();
            // Joining the first two delays alone fits. Joining the identical tail would
            // overflow and unnecessarily reparse/reprice what the reference skips.
            assert_eq!(actual.bytes, reference.bytes);
            assert_eq!(actual_cost.to_bits(), reference_cost.to_bits());
            assert_eq!(actual.moments.len(), 2);
            assert_eq!((actual.moments[1].first, actual.moments[1].last), (1, 2));
            crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments).unwrap();
        }
    }
}

#[test]
fn displayed_holds_preserve_unmerged_rgba_time_clears_and_delay_overflow() {
    let mut builder = Animation::builder(19, 13).repeat(crate::Repeat::Infinite);
    let delays = [
        10,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        u16::MAX,
        2,
        10,
    ];
    for (t, delay) in delays.into_iter().enumerate() {
        builder
            .push_pixels(
                (0..19 * 13)
                    .map(|p| {
                        let x = p % 19;
                        let y = p / 19;
                        if (6..10).contains(&t)
                            && (!(3..16).contains(&x) || !(2..11).contains(&y))
                            || (10..14).contains(&t)
                        {
                            return Px::TRANSPARENT;
                        }
                        let r = if p % 5 < 2 { 90 } else { 30 };
                        Px::opaque(r + (t % 2) as u8, 120, 150)
                    })
                    .collect(),
                PlayedDelay::from_centiseconds(delay),
            )
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let analysis = Analysis::new(&source);
    assert!(!analysis.identical[1] && !analysis.identical[2]);
    let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
    let canonical = |bytes: &[u8]| {
        let mut decoder = zengif::Decoder::new(
            std::io::Cursor::new(bytes),
            zengif::Limits::none(),
            &zengif::Unstoppable,
        )
        .unwrap();
        let mut spans: Vec<(Vec<[u8; 4]>, u64)> = Vec::new();
        for frame in decoder.decode_all().unwrap() {
            let rgba: Vec<_> = frame
                .pixels
                .iter()
                .map(|p| {
                    if p.a == 0 {
                        [0; 4]
                    } else {
                        [p.r, p.g, p.b, p.a]
                    }
                })
                .collect();
            let delay = u64::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
            if let Some((last, held)) = spans.last_mut().filter(|(last, _)| *last == rgba) {
                assert_eq!(*last, rgba);
                *held += delay;
            } else {
                spans.push((rgba, delay));
            }
        }
        spans
    };
    let mut joins = 0;
    let mut background_joins = 0;
    for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
        for compat in [Compat::Default, Compat::Conservative] {
            for cut in [3, palette::MAX_PALETTE] {
                let prepared =
                    Prepared::with_cut(&analysis, &tree, search_for(effort).k, cut).unwrap();
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                for index in [0, 64, 160] {
                    let (reference, _) = encode_once_inner::<true, false>(
                        &job,
                        &prepared,
                        LambdaIndex(index),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    let (actual, _) = encode_once_inner::<true, true>(
                        &job,
                        &prepared,
                        LambdaIndex(index),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    assert!(
                        actual.bytes.len() <= reference.bytes.len(),
                        "{effort:?}, {compat:?}, cut={cut}, index={index}"
                    );
                    assert_eq!(
                        canonical(&actual.bytes),
                        canonical(&reference.bytes),
                        "{effort:?}, {compat:?}, cut={cut}, index={index}"
                    );
                    crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments)
                        .unwrap();
                    assert_eq!(actual.moments.first().unwrap().first, 0);
                    assert_eq!(
                        actual.moments.last().unwrap().last,
                        source.frame_count() - 1
                    );
                    joins += reference.moments.len() - actual.moments.len();
                    background_joins += actual
                        .moments
                        .iter()
                        .filter(|m| m.first < 5 && m.last >= 5)
                        .count();
                }
            }
        }
    }
    assert!(joins > 0);
    assert!(background_joins > 0);
}

fn zen_frames(bytes: &[u8]) -> Vec<(Vec<[u8; 4]>, u16)> {
    let mut decoder = zengif::Decoder::new(
        std::io::Cursor::new(bytes),
        zengif::Limits::none(),
        &zengif::Unstoppable,
    )
    .unwrap();
    decoder
        .decode_all()
        .unwrap()
        .into_iter()
        .map(|f| {
            let rgba: Vec<_> = f
                .pixels
                .iter()
                .map(|p| {
                    if p.a == 0 {
                        [0; 4]
                    } else {
                        [p.r, p.g, p.b, p.a]
                    }
                })
                .collect();
            (rgba, f.delay)
        })
        .collect::<Vec<_>>()
}

fn repeated_gif(bytes: &[u8]) -> Vec<u8> {
    let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
    let global = reader
        .global_palette()
        .map(|p| p.to_vec())
        .unwrap_or_default();
    let mut frames = Vec::new();
    while let Some(frame) = reader.read_next_frame().unwrap() {
        frames.push(frame.clone());
    }
    let mut output = Vec::new();
    {
        let mut writer =
            gif::Encoder::new(&mut output, reader.width(), reader.height(), &global).unwrap();
        for _ in 0..2 {
            for frame in &frames {
                writer.write_frame(frame).unwrap();
            }
        }
    }
    output
}

#[test]
fn priced_disposals_preserve_popups_alpha_and_actual_previous_canvases() {
    let endings = |bytes: &[u8]| {
        let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
        let mut result = Vec::new();
        while let Some(frame) = reader.read_next_frame().unwrap() {
            result.push(frame.dispose);
        }
        result
    };
    let mut previous_wins = 0;
    for (alpha, opaque_last) in [(false, false), (true, false), (true, true)] {
        let base: Vec<_> = (0..64 * 40)
            .map(|p| {
                let (x, y) = (p % 64, p / 64);
                if alpha && !(12..52).contains(&x) {
                    Px::TRANSPARENT
                } else if (x * 13 + y * 7) % 11 < 5 {
                    Px::opaque(20, 65, 120)
                } else {
                    Px::opaque(180, 215, 240)
                }
            })
            .collect();
        let mut builder = Animation::builder(64, 40).repeat(crate::Repeat::Infinite);
        for (t, delay) in [10, 2, 10, 3, 65_535].into_iter().enumerate() {
            let mut picture = base.clone();
            if opaque_last && t == 4 {
                for px in &mut picture {
                    if px.is_transparent() {
                        *px = Px::opaque(70, 80, 90);
                    }
                }
            }
            if t == 1 || t == 3 {
                for y in 5..27 {
                    for x in if t == 1 { 3..35 } else { 27..61 } {
                        picture[y * 64 + x] = if t == 1 {
                            Px::opaque(230, 20, 30)
                        } else {
                            Px::opaque(30, 200, 40)
                        };
                    }
                }
            }
            builder
                .push_pixels(picture, PlayedDelay::from_centiseconds(delay))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
            let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
            for compat in [Compat::Default, Compat::Conservative] {
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                let (reference, _) = encode_once_priced::<true, true, false>(
                    &job,
                    &prepared,
                    LambdaIndex(160),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                let (actual, _) = encode_once_priced::<true, true, true>(
                    &job,
                    &prepared,
                    LambdaIndex(160),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                assert!(actual.bytes.len() <= reference.bytes.len());
                assert_eq!(
                    zen_frames(&actual.bytes),
                    zen_frames(&reference.bytes),
                    "alpha={alpha}, {effort:?}, {compat:?}"
                );
                crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments)
                    .unwrap();
                assert!(zen_frames(&repeated_gif(&actual.bytes)) == zen_frames(&repeated_gif(&reference.bytes)),
                    "continuous repeats differ: alpha={alpha}, opaque_last={opaque_last}, {effort:?}, {compat:?}");
                let disposal = endings(&actual.bytes);
                if compat == Compat::Conservative {
                    assert!(!disposal.contains(&gif::DisposalMethod::Previous));
                }
                if effort == Effort::Fast {
                    assert_eq!(actual.bytes, reference.bytes);
                }
                if compat == Compat::Default && effort != Effort::Fast && !opaque_last {
                    previous_wins +=
                        usize::from(disposal.contains(&gif::DisposalMethod::Previous));
                    assert!(actual.bytes.len() < reference.bytes.len());
                }
            }
        }
    }
    assert_eq!(previous_wins, 4);
}

#[test]
fn disposal_pairs_preserve_random_masks_holds_and_repeated_state() {
    fn next(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed as usize
    }
    let mut seed = 0x8BAD_F00D_7135u64;
    let palette = [
        Px::opaque(15, 30, 65),
        Px::opaque(220, 235, 245),
        Px::opaque(235, 20, 35),
        Px::opaque(35, 200, 60),
    ];
    for case in 0..48 {
        let width = 1 + next(&mut seed) % 13;
        let height = 1 + next(&mut seed) % 9;
        let repeat = match case % 3 {
            0 => crate::Repeat::Once,
            1 => crate::Repeat::Times(2),
            _ => crate::Repeat::Infinite,
        };
        let mut builder = Animation::builder(width as u16, height as u16).repeat(repeat);
        let mut pixels = vec![Px::TRANSPARENT; width * height];
        for t in 0..4 + next(&mut seed) % 6 {
            if t == 0 || !next(&mut seed).is_multiple_of(4) {
                for px in &mut pixels {
                    if next(&mut seed).is_multiple_of(3) {
                        *px = Px::TRANSPARENT;
                    } else {
                        *px = palette[next(&mut seed) % palette.len()];
                    }
                }
            }
            if t == 0 {
                pixels[0] = palette[0];
            }
            let delay = [0, 1, 2, 3, 10, u16::MAX][next(&mut seed) % 6];
            builder
                .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(delay))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        for effort in [Effort::Normal, Effort::Max] {
            let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
            for compat in [Compat::Default, Compat::Conservative] {
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                let (before, _) = encode_once_priced::<true, true, false>(
                    &job,
                    &prepared,
                    LambdaIndex(160),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                let (after, _) = encode_once_priced::<true, true, true>(
                    &job,
                    &prepared,
                    LambdaIndex(160),
                    true,
                    false,
                )
                .unwrap()
                .unwrap();
                assert!(
                    after.bytes.len() <= before.bytes.len(),
                    "case={case}, {effort:?}, {compat:?}"
                );
                assert!(
                    zen_frames(&before.bytes) == zen_frames(&after.bytes),
                    "case={case}, {effort:?}, {compat:?}"
                );
                if repeat != crate::Repeat::Once {
                    assert!(
                        zen_frames(&repeated_gif(&before.bytes))
                            == zen_frames(&repeated_gif(&after.bytes)),
                        "repeated case={case}, {effort:?}, {compat:?}"
                    );
                }
                crate::verify::check_lossy(&after.bytes, &source, &[], &after.moments).unwrap();
            }
        }
    }
}

fn one_colour_masks(width: u16, height: u16, colour: Px) -> Animation {
    let mut builder = Animation::builder(width, height);
    for (frame, delay) in [1, 2, u16::MAX, 3, 100, 5].into_iter().enumerate() {
        let pixels = (0..usize::from(width) * usize::from(height))
            .map(|p| {
                let opaque = match frame {
                    0 | 5 => true,
                    1 | 2 => (p * 137 + p / 7 * 31) % 11 < 6,
                    3 => false,
                    _ => p % usize::from(width) >= usize::from(width) / 2,
                };
                if opaque {
                    colour
                } else {
                    Px::TRANSPARENT
                }
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(delay))
            .unwrap();
    }
    builder.finish().unwrap()
}

#[test]
fn one_exact_colour_preserves_every_lambda_and_both_parser_regimes() {
    for (width, height, colours, indices) in [
        (
            17,
            13,
            vec![
                [0, 0, 0],
                [255, 255, 255],
                [25, 70, 110],
                [13, 200, 41],
                [254, 1, 128],
            ],
            (0..=LambdaIndex::MAX.0).collect::<Vec<_>>(),
        ),
        (
            201,
            201,
            vec![[0, 0, 0], [25, 70, 110]],
            vec![0, 64, 88, 112, 160],
        ),
    ] {
        for rgb in colours {
            let source = one_colour_masks(width, height, Px::rgb(rgb));
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    assert!(lambda_independent(&job), "{rgb:?}");
                    let first = encode(&job, LambdaIndex(0)).unwrap();
                    crate::verify::check_lossy(&first.bytes, &source, &[], &first.moments)
                        .unwrap();
                    for &index in &indices {
                        let actual = encode(&job, LambdaIndex(index)).unwrap();
                        assert_eq!(
                            actual.bytes, first.bytes,
                            "{width}x{height}, {rgb:?}, {effort:?}, {compat:?}, lambda={index}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn wide_single_colour_updates_preserve_the_greedy_parse() {
    let width = 401;
    let height = 401;
    let pixels = width * height;
    let red = Px::opaque(255, 0, 0);
    let yellow = Px::opaque(255, 255, 0);
    let first: Vec<_> = (0..pixels)
        .map(|at| {
            if at % width == width - 1 {
                Px::TRANSPARENT
            } else {
                red
            }
        })
        .collect();
    for (paint, corner, reusable) in [
        (yellow, yellow, true),
        (Px::opaque(254, 0, 0), Px::opaque(254, 0, 0), false),
        (yellow, Px::TRANSPARENT, false),
        (yellow, Px::opaque(0, 255, 0), false),
    ] {
        let mut second: Vec<_> = (0..pixels)
            .map(|at| if at % width == 0 { red } else { paint })
            .collect();
        second[1] = corner;
        let mut builder = Animation::builder(width as u16, height as u16);
        let delay = PlayedDelay::from_centiseconds(10);
        builder.push_pixels(first.clone(), delay).unwrap();
        builder.push_pixels(second, delay).unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let effort = Effort::Normal;
        let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
        for compat in [Compat::Default, Compat::Conservative] {
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat,
                effort,
                stop: None,
            };
            assert_eq!(lambda_independent(&job), reusable);
            if reusable {
                let baseline = encode(&job, LambdaIndex(0)).unwrap();
                crate::verify::check_lossy(&baseline.bytes, &source, &[], &baseline.moments)
                    .unwrap();
                for index in [40, 64, 84, 104, 128, 160] {
                    let actual = encode(&job, LambdaIndex(index)).unwrap();
                    assert_eq!(actual.bytes, baseline.bytes, "lambda={index}");
                }
            }
        }
    }
}

#[test]
fn flat_opaque_frames_preserve_every_lambda_with_small_exact_palettes() {
    for rgb in [
        vec![[255, 0, 0], [255, 255, 0]],
        vec![[255, 0, 0], [0, 0, 255], [0, 255, 0]],
        vec![
            [255, 0, 0],
            [255, 255, 0],
            [0, 0, 255],
            [0, 0, 0],
            [255, 255, 255],
            [0, 255, 255],
            [255, 0, 255],
        ],
    ] {
        for (width, height, indices) in [
            (17, 13, (0..=160).collect::<Vec<_>>()),
            (201, 201, vec![0, 64, 88, 112, 160]),
        ] {
            let mut builder = Animation::builder(width, height);
            for colour in rgb.iter().chain(rgb.iter().take(2)) {
                builder
                    .push_pixels(
                        vec![Px::rgb(*colour); usize::from(width) * usize::from(height)],
                        PlayedDelay::from_centiseconds(10),
                    )
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    assert!(lambda_independent(&job));
                    let first = encode(&job, LambdaIndex(0)).unwrap();
                    crate::verify::check_lossy(&first.bytes, &source, &[], &first.moments)
                        .unwrap();
                    for &index in &indices {
                        assert_eq!(encode(&job, LambdaIndex(index)).unwrap().bytes,first.bytes,"{width}x{height}, palette={}, {effort:?}, {compat:?}, lambda={index}",rgb.len());
                    }
                }
            }
        }
    }
}

#[test]
fn flat_certificate_rejects_soft_changes_mixed_frames_and_large_palettes() {
    for (colours, mixed) in [
        (vec![[100, 100, 100], [101, 101, 101]], false),
        (vec![[255, 0, 0], [255, 255, 0]], true),
        (
            vec![
                [255, 0, 0],
                [255, 255, 0],
                [0, 0, 255],
                [0, 0, 0],
                [255, 255, 255],
                [0, 255, 255],
                [255, 0, 255],
                [128, 128, 128],
            ],
            false,
        ),
    ] {
        let mut builder = Animation::builder(16, 16);
        for rgb in &colours {
            builder
                .push_pixels(
                    (0..256)
                        .map(|p| {
                            Px::rgb(if mixed && p % 2 == 0 {
                                colours[0]
                            } else {
                                *rgb
                            })
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        assert_eq!(prepared.palette.colours.len(), colours.len());
        assert!(prepared.nearest_d2.iter().all(|&d| d == 0.0));
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Normal,
            stop: None,
        };
        assert!(!lambda_independent(&job));
    }
}

#[test]
fn lambda_independence_requires_exact_palette_and_original_pixels() {
    let source = one_colour_masks(17, 13, Px::opaque(25, 70, 110));
    let analysis = Analysis::new(&source);
    let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
    let mut prepared = Prepared::new(&analysis, &tree, 8).unwrap();
    let eligible = |prepared: &Prepared| {
        lambda_independent(&Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Normal,
            stop: None,
        })
    };
    assert!(eligible(&prepared));
    prepared.palette.colours[0][0] += 1;
    assert!(!eligible(&prepared));
    prepared.palette.colours[0][0] -= 1;
    prepared.palette_f[0][0] += 0.0625;
    assert!(!eligible(&prepared));
    prepared.palette_f[0][0] -= 0.0625;
    let different = one_colour_masks(17, 13, Px::opaque(26, 70, 110));
    assert!(!lambda_independent(&Job {
        selected_error: false,
        source: &different,
        analysis: &analysis,
        tree: Some(&tree),
        prepared: &prepared,
        blocks: &[],
        compat: Compat::Default,
        effort: Effort::Normal,
        stop: None,
    }));
}

#[cfg(feature = "parallel")]
#[test]
fn four_way_local_trials_preserve_serial_output_for_short_and_full_ladders() {
    // Fifteen colours give three choices for four workers; 64 colours give six.
    for colours in [15, 64, 255] {
        let mut builder = Animation::builder(480, 360);
        for frame in 0..3 {
            let pixels = (0..360)
                .flat_map(|y| {
                    (0..480).map(move |x| {
                        let moving =
                            frame > 0 && (20..280).contains(&x) && (30..230).contains(&y);
                        let id = ((x / 5 + y / 5 * 13 + if moving { frame * 17 } else { 0 })
                            % colours) as u8;
                        Px::opaque(
                            id.wrapping_mul(67),
                            id.wrapping_mul(137),
                            id.wrapping_mul(197),
                        )
                    })
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(10))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let options = crate::Options::new(crate::Fidelity::Exact).effort(Effort::Normal);
        let encode = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    crate::tooling::Session::new(&source, &options)
                        .unwrap()
                        .encode_at(88)
                        .unwrap()
                })
        };
        let serial = encode(1);
        for threads in [2, 8, 12] {
            assert_eq!(
                serial,
                encode(threads),
                "colours={colours}, threads={threads}"
            );
        }
        let decoded = Animation::decode(&serial, crate::DecodeLimits::default()).unwrap();
        assert_eq!(decoded.canvas(), source.canvas());
        assert_eq!(decoded.frame_count(), source.frame_count());
    }
}

#[test]
fn trial_buffers_reset_fields_keep_owned_results_and_bound_retention() {
    let resident = |b: &TrialBuffers| {
        b.classes.capacity()
            + 4 * b.ids.capacity()
            + b.class.capacity()
            + 4 * b.weight.capacity()
            + 4 * b.error.capacity()
            + b.indices.capacity()
    };
    for (width, height) in [(257u16, 193u16), (501, 401)] {
        let n = usize::from(width) * usize::from(height);
        let mut builder = Animation::builder(width, height);
        builder
            .push_pixels(
                vec![Px::opaque(37, 82, 121); n],
                PlayedDelay::from_centiseconds(10),
            )
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 4).unwrap();
        let global = View {
            colours: &prepared.palette.colours,
            palette_f: &prepared.palette_f,
            shortlist: &prepared.shortlist,
            nearest_d2: &prepared.nearest_d2,
            k: prepared.k,
        };
        let counted = [(1, n as u64)];
        let zero = vec![0.0; n];
        let weight = vec![1.0; n];
        let ruin = vec![false; n];
        let mut base = vec![NO_SCREEN; n];
        let mut classes = vec![NO_T; n];
        let full = Rect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        };
        let mut buffers = TrialBuffers::default();
        let mut scratch = Scratch::new();
        let mut work = LocalWork::default();
        let mut owned: Option<Coded> = None;
        let mut saved: Option<(Vec<u8>, Vec<u8>)> = None;
        for step in 0..3 {
            if step > 0 {
                base.fill(SHOWN);
                classes.fill(MUST_T);
                for y in 20..30 {
                    for x in 10..20 {
                        let p = y * usize::from(width) + x;
                        base[p] = NO_SCREEN;
                        classes[p] = NO_T;
                    }
                }
            }
            let input = TrialInput {
                analysis: &analysis,
                prepared: &prepared,
                global: &global,
                ladder: &[],
                counted: &counted,
                ids: &analysis.ids[0],
                base: &base,
                classes: &classes,
                screen_error: &zero,
                error_raw: &zero,
                ruin_rgb: &ruin,
                weight: &weight,
                area: Some(full),
                clears: (step == 2).then_some(full),
                width: usize::from(width),
                lambda: 0.8,
                k: prepared.k,
                compat: Compat::Default,
                stop: None,
                retain: step > 0,
            };
            let reused = trial_cost(&input, 0, &mut scratch, &mut work, &mut buffers).unwrap();
            let cold = trial_cost(
                &input,
                0,
                &mut Scratch::new(),
                &mut LocalWork::default(),
                &mut TrialBuffers::default(),
            )
            .unwrap();
            assert_eq!(reused.cost.to_bits(), cold.cost.to_bits());
            if let (Some(a), Some(b)) = (&reused.encoded, &cold.encoded) {
                assert_eq!(a.coded.rect, b.coded.rect);
                assert_eq!(a.coded.data, b.coded.data);
                assert_eq!(a.coded.indices, b.coded.indices);
            }
            if let (Some(previous), Some((data, indices))) = (&owned, &saved) {
                assert_eq!(&previous.data, data);
                assert_eq!(&previous.indices, indices);
            }
            owned = reused.encoded.map(|encoded| encoded.coded);
            saved = owned
                .as_ref()
                .map(|coded| (coded.data.clone(), coded.indices.clone()));
            if n > FOUR_TRIAL_CANVAS {
                assert_eq!(resident(&buffers), 0);
            } else {
                assert!(resident(&buffers) <= 15 * n);
            }
        }
    }
}

#[test]
fn table_trials_match_reencoding_with_clears_and_both_compatibility_modes() {
    for colours in [15, 64, 255] {
        let mut builder = Animation::builder(480, 360);
        for frame in 0..3 {
            builder
                .push_pixels(
                    (0..360)
                        .flat_map(|y| {
                            (0..480).map(move |x| {
                                if frame == 2 && !(20..440).contains(&x) {
                                    return Px::TRANSPARENT;
                                }
                                let moving = frame > 0
                                    && (20..280).contains(&x)
                                    && (30..230).contains(&y);
                                let id =
                                    ((x / 5 + y / 5 * 13 + if moving { frame * 17 } else { 0 })
                                        % colours)
                                        as u8;
                                Px::opaque(
                                    id.wrapping_mul(67),
                                    id.wrapping_mul(137),
                                    id.wrapping_mul(197),
                                )
                            })
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
            let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
            for compat in [Compat::Default, Compat::Conservative] {
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                for index in [0, 64, 112, 160] {
                    let (reference, cost) = encode_once_with_local::<false>(
                        &job,
                        &prepared,
                        LambdaIndex(index),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    let (reused, reused_cost) = encode_once_with_local::<true>(
                        &job,
                        &prepared,
                        LambdaIndex(index),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    assert_eq!(
                        reused.bytes, reference.bytes,
                        "colours={colours},compat={compat:?},index={index}"
                    );
                    assert_eq!(reused_cost.to_bits(), cost.to_bits());
                    crate::verify::check_lossy(&reused.bytes, &source, &[], &reused.moments)
                        .unwrap();
                }
            }
        }
    }
}

#[test]
fn opening_boost_applies_to_reusable_medium_indexed_canvases_not_tiny_icons() {
    assert_eq!(opening_multiplier(false, 64, 60 * 132, 12), 10.0);
    assert_eq!(opening_multiplier(false, 65, 60 * 132, 12), 1.0);
    assert_eq!(opening_multiplier(false, 64, 48 * 68, 12), 1.0);
    assert_eq!(opening_multiplier(false, 64, 60 * 132, 1), 1.0);
    assert_eq!(opening_multiplier(true, 64, 60 * 132, 12), 5.0);
}

#[test]
fn local_trials_sample_only_large_nearly_full_small_canvases() {
    let sizes = [3, 7, 15, 31, 63, 75];
    assert_eq!(local_trial_sizes(&sizes, 65_536, 65_536), [15, 31, 75]);
    assert_eq!(
        local_trial_sizes(&sizes, 39_999, 65_536),
        [7, 15, 31, 63, 75]
    );
    assert_eq!(
        local_trial_sizes(&sizes, 50_000, 921_600),
        [7, 15, 31, 63, 75]
    );
    assert_eq!(
        local_trial_sizes(&sizes, 50_000, 120_000),
        [7, 15, 31, 63, 75]
    );
    assert_eq!(local_trial_sizes(&sizes[..3], 65_536, 65_536), [3, 7, 15]);
}

#[test]
fn rich_local_books_are_bounded_to_tiny_rectangles_with_large_global_tables() {
    assert_eq!(local_colour_limit(1_440, 255), palette::MAX_PALETTE);
    assert_eq!(
        local_colour_limit(RICH_LOCAL_AREA, 129),
        palette::MAX_PALETTE
    );
    assert_eq!(
        local_colour_limit(RICH_LOCAL_AREA + 1, 255),
        LOCAL_MAX_COLOURS
    );
    assert_eq!(local_colour_limit(1_440, 128), LOCAL_MAX_COLOURS);
}

#[test]
fn tile_planning_matches_dense_probes_with_holds_and_unsettled_pixels() {
    let (w, h) = (385, 217);
    let mut builder = Animation::builder(w as u16, h as u16);
    let mut pixels = vec![Px::opaque(64, 75, 86); w * h];
    for t in 0..15 {
        // Alternating distant edits, a delay merge, a weak change and a partial tile.
        if t != 3 {
            let x = [15, 16, w - 1, 65, 120][t % 5];
            let y = [16, h - 1, 31][t % 3];
            pixels[y * w + x] = Px::opaque(65 + (t * 13) as u8, 75, 86);
        }
        builder
            .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(5))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    check_sparse_probes(&source);
}

#[test]
fn fast_frame_rectangles_match_full_scan_after_previous_disposal() {
    let (w, h) = (385, 217);
    let mut bytes = Vec::new();
    {
        let palette = [64, 75, 86, 65, 75, 86, 100, 75, 86, 210, 75, 86];
        let mut encoder = gif::Encoder::new(&mut bytes, w, h, &palette).unwrap();
        for t in 0..15 {
            let (left, top, width, height) = match t {
                0 => (0, 0, w, h),
                4 | 5 => (16, 16, 8, 9),
                _ if t % 2 == 0 => (w - 5, h - 7, 5, 7),
                _ => (t, 0, 9, 4),
            };
            let index = if t == 5 { 0 } else { (t % 4) as u8 };
            encoder
                .write_frame(&gif::Frame {
                    left,
                    top,
                    width,
                    height,
                    delay: 5,
                    dispose: if t == 2 {
                        gif::DisposalMethod::Previous
                    } else {
                        gif::DisposalMethod::Keep
                    },
                    buffer: std::borrow::Cow::Owned(vec![
                        index;
                        usize::from(width)
                            * usize::from(height)
                    ]),
                    ..gif::Frame::default()
                })
                .unwrap();
        }
    }
    let source = Animation::decode(&bytes, crate::DecodeLimits::default()).unwrap();
    assert!(source.structure().is_some());
    check_sparse_probes(&source);
}

fn check_sparse_probes(source: &Animation) {
    let mut analysis = Analysis::new(source);
    assert!(analysis.dirty_tiles.is_some());
    let fast = Analysis::for_effort(source, Effort::Fast);
    assert!(fast.weight_spans.is_some() && fast.dirty_tiles.is_none());
    let probe = |a: &Analysis, effort| {
        let tree = PaletteTree::new(a, 4);
        let prepared = Prepared::with_cut(a, &tree, 4, 2).unwrap();
        let job = Job {
            selected_error: false,
            source,
            analysis: a,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort,
            stop: None,
        };
        let (encoded, cost) = encode_once(&job, &prepared, LambdaIndex(64), true).unwrap();
        crate::verify::check_lossy(&encoded.bytes, source, &[], &encoded.moments).unwrap();
        (encoded.bytes, cost.to_bits())
    };
    assert_eq!(probe(&fast, Effort::Fast), probe(&analysis, Effort::Fast));
    for effort in [Effort::Normal, Effort::Fast] {
        let sparse = probe(&analysis, effort);
        let tiles = analysis.dirty_tiles.take();
        let spans = analysis.weight_spans.take();
        assert_eq!(sparse, probe(&analysis, effort));
        analysis.weight_spans = spans;
        analysis.dirty_tiles = tiles;
    }
}

#[test]
fn unchanged_pixels_near_motion_do_not_expand_the_repair_rectangle() {
    let mut first: Vec<_> = (0..256)
        .map(|p| {
            if p % 2 == 0 {
                Px::opaque(0, 0, 0)
            } else {
                Px::opaque(255, 255, 255)
            }
        })
        .collect();
    let mut builder = Animation::builder(16, 16);
    builder
        .push_pixels(first.clone(), PlayedDelay::from_centiseconds(10))
        .unwrap();
    first[8 * 16 + 8] = Px::opaque(255, 0, 0);
    builder
        .push_pixels(first, PlayedDelay::from_centiseconds(10))
        .unwrap();
    let source = builder.finish().unwrap();
    let analysis = Analysis::new(&source);
    assert!(analysis.quiet && analysis.moving[1][8 * 16 + 7]);
    // Force an inadequate palette so unchanged pixels have an observable repair cost.
    // This tests the rectangle decision, not admission by a perceptual judge.
    let tree = PaletteTree::new(&analysis, 1);
    let prepared = Prepared::with_cut(&analysis, &tree, 1, 1).unwrap();
    let job = Job {
        selected_error: false,
        source: &source,
        analysis: &analysis,
        tree: Some(&tree),
        prepared: &prepared,
        blocks: &[],
        compat: Compat::Default,
        effort: Effort::Normal,
        stop: None,
    };
    // Inspect the repair rectangle before the separate display-hold compaction.
    let (encoded, _) =
        encode_once_inner::<true, false>(&job, &prepared, LambdaIndex(64), false, false)
            .unwrap()
            .unwrap();
    let shown = Animation::decode(&encoded.bytes, crate::DecodeLimits::default()).unwrap();
    assert_eq!(shown.frame_count(), 2);
    assert_eq!(
        shown.structure().unwrap().frames[1].rect,
        Rect {
            x: 8,
            y: 8,
            w: 1,
            h: 1
        }
    );
    crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();
    // The one-colour palette draws the same colour even at the changed source pixel.
    let compact = encode(&job, LambdaIndex(64)).unwrap();
    assert_eq!(compact.moments.len(), 1);
    assert_eq!((compact.moments[0].first, compact.moments[0].last), (0, 1));
    assert_eq!(compact.moments[0].hash, encoded.moments[0].hash);
    assert_eq!(encoded.moments[0].hash, encoded.moments[1].hash);
    crate::verify::check_lossy(&compact.bytes, &source, &[], &compact.moments).unwrap();
}

#[test]
fn lambda_grid() {
    assert_eq!(LambdaIndex(64).value(), 1.0);
    assert!((LambdaIndex(80).value() - 2.0).abs() < 1e-5);
    assert!((LambdaIndex(48).value() - 0.5).abs() < 1e-6);
    assert!((LambdaIndex(0).value() - 1.0 / 16.0).abs() < 1e-6);
    let mut last = 0.0;
    for k in 0..=160u16 {
        let v = LambdaIndex(k).value();
        assert!(v > last);
        last = v;
    }
    assert_eq!(LambdaIndex::clamped(-5), LambdaIndex(0));
    assert_eq!(LambdaIndex::clamped(1000), LambdaIndex::MAX);
}
