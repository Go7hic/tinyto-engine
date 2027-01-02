    use super::*;

    #[test]
    fn older_anchor_is_dropped_from_the_b_tree_only_in_anchor_mode() {
        use crate::preset::{enter_tuning_scope, TuningTable};
        for (policy, active, mode, span) in [
            ("1", OlderAnchor::Full, 2, 4),
            ("anchor", OlderAnchor::AnchorOnly, 1, 8),
            ("0", OlderAnchor::Off, 2, 8),
            ("1", OlderAnchor::Full, 2, 4),
        ] {
            let table = TuningTable::from_map([
                ("R117_REFERENCES".to_owned(), policy.to_owned()),
                ("R118_B_REFERENCES".to_owned(), "2".to_owned()),
            ].into_iter().collect());
            let _scope = enter_tuning_scope(Some(table));
            assert!(older_anchor_policy() == active);
            assert_eq!(b_reference_mode(), mode);
            assert_eq!(longest_reordered_interval(1920 * 1080), span);
        }
    }

    /// A 1080p B hierarchy of sixteen pictures with the older anchor held 8 decoded pictures,
    /// where level 4.1 allows 6 at that size.
    #[test]
    fn the_longest_reordered_interval_fits_the_level_picture_buffer() {
        use super::super::encode::{decoded_picture_slots, Syntax};
        assert_eq!(level_picture_slots(1920 * 1088), 6);
        assert_eq!(level_picture_slots(1440 * 1080), 8);
        assert_eq!(level_picture_slots(1280 * 720), 12);
        assert_eq!(level_picture_slots(640 * 360), 16);
        for area in [1920 * 1088, 1440 * 1080, 1280 * 720, 640 * 360] {
            let group = longest_reordered_interval(area);
            let slots = |group: u8| {
                let depth = (group - 1).checked_ilog2().map_or(0, |depth| depth as u8 + 1);
                let syntax = Syntax {
                    video: true,
                    reorder: depth,
                    older_reference: depth > 0 && older_anchor_policy() == OlderAnchor::Full,
                    ..Default::default()
                };
                decoded_picture_slots(&syntax)
            };
            assert!(slots(group) <= level_picture_slots(area), "{area}: {group}");
            assert!(group == 64 || slots(group + 1) > level_picture_slots(area), "{area}: {group}");
        }
    }

    #[test]
    fn overlapping_scroll_matches_extend_the_mask_without_counting_twice() {
        let size = [16, 16];
        let raster = |offset: usize| {
            [16usize, 8, 8].map(|side| {
                let shift = if side == 16 { offset } else { offset / 2 };
                (0..side * side)
                    .map(|i| {
                        if i % side < side / 2 {
                            0
                        } else {
                            (1 + (i / side + shift).min(side - 1)) as u8
                        }
                    })
                    .collect::<Vec<_>>()
            })
        };
        let previous = raster(0);
        let current = raster(2);
        let input = CopyInputs {
            current: current.each_ref().map(Vec::as_slice),
            previous: previous.each_ref().map(Vec::as_slice),
            neutral_chroma: false,
        };
        for retain_overlap in [false, true] {
            let mut copies = [BlockCopies::default()];
            assert_eq!(find_copies(input, size, 0, false, &mut copies), 128);
            assert_eq!(find_copies(input, size, 2, retain_overlap, &mut copies), 64);
            let shared = 1 << cell_shift(0, 0);
            assert_eq!(copies[0].still & shared, shared);
            assert_eq!(
                copies[0].shifted & shared,
                if retain_overlap { shared } else { 0 }
            );
            assert_eq!(copies[0].mask().count_ones(), 3);
        }
    }

    #[test]
    fn encode_reordered_chain_matches_sequential_groups() {
        let [w, h] = [64usize, 64usize];
        let y_len = w * h;
        let c_len = (w / 2) * (h / 2);
        let make_frame = |t: usize| {
            let mut buf = vec![0u8; y_len + 2 * c_len];
            for y in 0..h {
                for x in 0..w {
                    buf[y * w + x] = ((x * 3 + y * 5 + t * 11) % 220 + 16) as u8;
                }
            }
            for i in 0..c_len {
                buf[y_len + i] = (110 + ((i + t * 7) % 35)) as u8;
                buf[y_len + c_len + i] = (120 + ((i * 2 + t * 5) % 35)) as u8;
            }
            buf
        };
        let frames: Vec<Vec<u8>> = (0..10).map(make_frame).collect();
        let idr_planes = [
            &frames[0][..y_len],
            &frames[0][y_len..y_len + c_len],
            &frames[0][y_len + c_len..],
        ];
        let color = Color { primaries: 1, transfer: 1, matrix: 1, full_range: false };
        let options = AdaptiveOptions::default();
        let mut seq = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        let mut chain = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        seq.set_idr_qp_offset(Some(0));
        chain.set_idr_qp_offset(Some(0));
        assert_eq!(seq.encode_idr(idr_planes).unwrap(), chain.encode_idr(idr_planes).unwrap());

        let g1: Vec<&[u8]> = frames[1..4].iter().map(Vec::as_slice).collect();
        let g2: Vec<&[u8]> = frames[4..7].iter().map(Vec::as_slice).collect();
        let g3: Vec<&[u8]> = frames[7..10].iter().map(Vec::as_slice).collect();
        fn make_group<'a>(slice: &'a [&'a [u8]], prev_poc: u8, end_of_input: bool) -> ReorderedGroup<'a> {
            ReorderedGroup {
                frames: slice,
                following: &[],
                filter_following: None,
                previous_poc: prev_poc,
                depth: 2,
                sizes: [0, 2],
                hierarchy: true,
                planned_span: true,
                quantizer_span: None,
                anchor_qp_offset: None,
                group_quantization: GroupQuantization::default(),
                nominal_span: 3,
                estimate_at_anchor_qp: false,
                terminal_disposable_qp: 0,
                previous_luma: None,
                end_of_input,
            }
        }
        let seq_out = vec![
            seq.encode_reordered_group(make_group(&g1, 0, false)).unwrap(),
            seq.encode_reordered_group(make_group(&g2, 3, false)).unwrap(),
            seq.encode_reordered_group(make_group(&g3, 6, true)).unwrap(),
        ];
        let chain_out = chain
            .encode_reordered_chain_with_workers(
                vec![
                    make_group(&g1, 0, false),
                    make_group(&g2, 3, false),
                    make_group(&g3, 6, true),
                ],
                4,
            )
            .unwrap();
        assert_eq!(seq_out, chain_out);
        assert_eq!(seq.configuration(), chain.configuration());
    }

    #[test]
    fn async_quality_tracker_matches_synchronous_bits() {
        let [w, h] = [64usize, 64usize];
        let y_len = w * h;
        let c_len = (w / 2) * (h / 2);
        let make_frame = |t: usize| {
            let mut buf = vec![0u8; y_len + 2 * c_len];
            for y in 0..h {
                for x in 0..w {
                    buf[y * w + x] = ((x * 5 + y * 3 + t * 13) % 220 + 16) as u8;
                }
            }
            for i in 0..c_len {
                buf[y_len + i] = (108 + ((i + t * 7) % 40)) as u8;
                buf[y_len + c_len + i] = (118 + ((i * 3 + t * 5) % 40)) as u8;
            }
            buf
        };
        let frames: Vec<Vec<u8>> = (0..10).map(make_frame).collect();
        let idr_planes = [
            &frames[0][..y_len],
            &frames[0][y_len..y_len + c_len],
            &frames[0][y_len + c_len..],
        ];
        let color = Color { primaries: 1, transfer: 1, matrix: 1, full_range: false };
        let options = AdaptiveOptions::default();
        let mut pics = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        pics.set_idr_qp_offset(Some(0));
        pics.enable_quality_tracking(true, None);
        pics.encode_idr(idr_planes).unwrap();
        let g1: Vec<&[u8]> = frames[1..9].iter().map(Vec::as_slice).collect();
        pics.encode_reordered_group(ReorderedGroup {
            frames: &g1,
            following: &[],
            filter_following: None,
            previous_poc: 0,
            depth: 3,
            sizes: [0, 2],
            hierarchy: true,
            planned_span: true,
            quantizer_span: None,
            anchor_qp_offset: None,
            group_quantization: GroupQuantization::default(),
            nominal_span: 8,
            estimate_at_anchor_qp: false,
            terminal_disposable_qp: 0,
            previous_luma: None,
            end_of_input: true,
        })
        .unwrap();
        let stats = pics.quality_stats().unwrap();
        assert_eq!(stats.frames, 9);
        assert!(stats.ssimulacra2.is_some());
        assert!(stats.min_ssimulacra2.is_some());

        // Verify QualityTracker async result equals synchronous measure_frame_quality bit-for-bit.
        let rec = pics.reference.as_ref().unwrap();
        let tracker = QualityTracker::new(true, None);
        let gop = tracker.next_gop();
        let src_planes = [
            &frames[5][..y_len],
            &frames[5][y_len..y_len + c_len],
            &frames[5][y_len + c_len..],
        ];
        tracker.record_frame(gop, 5, src_planes, rec, [w, h], pics.padded[0], false);
        tracker.record_frame(gop, 3, src_planes, rec, [w, h], pics.padded[0], false);
        let async_stats = tracker.summary();

        let mut sync_acc = QualityAccumulator {
            gop: 1,
            measure_ssimulacra2: true,
            ..QualityAccumulator::default()
        };
        for poc in [5u8, 3u8] {
            let fq = measure_frame_quality(1, poc, src_planes, rec, [w, h], pics.padded[0], false, true, None);
            sync_acc.insert(1, poc, fq);
        }
        let sync_stats = sync_acc.summary();
        assert_eq!(async_stats.psnr_y.to_bits(), sync_stats.psnr_y.to_bits());
        assert_eq!(async_stats.ssim_y.to_bits(), sync_stats.ssim_y.to_bits());
        assert_eq!(
            async_stats.ssimulacra2.unwrap().to_bits(),
            sync_stats.ssimulacra2.unwrap().to_bits()
        );
        assert_eq!(
            async_stats.min_ssimulacra2.unwrap().to_bits(),
            sync_stats.min_ssimulacra2.unwrap().to_bits()
        );
    }

    #[test]
    fn b_fork_pool_join_propagates_values_and_nested_calls() {
        let (a, b) = b_fork_pool::join(
            || {
                let (x, y) = b_fork_pool::join(|| 10usize, || 20usize);
                x + y
            },
            || 12usize,
        );
        assert_eq!((a, b), (30, 12));
    }
