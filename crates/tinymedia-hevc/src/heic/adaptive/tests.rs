    use super::*;

    #[test]
    fn small_intra_search_keeps_exact_detail_in_both_directions() {
        let refs = References::new(4, 8, |x, y| match (x, y) {
            (-1, -1) => Some(32),
            (-1, y) => Some(32 + (y as i32).min(6) * 32),
            (x, -1) => Some([32, 56, 84, 100, 120, 140, 160, 180][x as usize]),
            _ => None,
        });
        let options = AdaptiveOptions::default();
        let q = Quantization::new(25, 8, options.picture);
        let cases = [
            (10, [[32, 44, 58, 66], [64; 4], [96; 4], [128; 4]]),
            (
                26,
                [
                    [32, 56, 84, 100],
                    [48, 56, 84, 100],
                    [64, 56, 84, 100],
                    [80, 56, 84, 100],
                ],
            ),
        ];
        for (direction, source) in cases {
            let (mode, trial) =
                search_intra_part(&refs, source, 1, [direction, 0, 1], q, 8, options);
            assert_eq!(mode.value, direction);
            assert_eq!(trial.reconstructed, source);
            assert!(!trial.block.coded());
        }
    }

    #[test]
    fn scroll_copy_prefers_merge_only_for_identical_reconstructions() {
        let size = [32, 48];
        let [width, height] = size;
        let source = [
            vec![100u8; width * height],
            vec![128; width * height / 4],
            vec![128; width * height / 4],
        ];
        let mut reference = Reference::new(size);
        reference.known.fill(u16::MAX);
        reference.neutral_chroma = true;
        let choose = |reference: &Reference, y, shift, original, merge| {
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: width >> sub,
                        height: height >> sub,
                        stride: width >> sub,
                        rows: height >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options: AdaptiveOptions::default(),
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: true,
                reference: Some(reference),
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi:None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            picture.scroll_copy([0, y], MIN_CU, original, Vector::vertical(merge))
        };
        reference.planes[0].fill(100);
        // Copy either way across a CTU boundary without changing the picture.
        assert_eq!(choose(&reference, 24, 8, 0, 8), 8);
        assert_eq!(choose(&reference, 32, -8, -8, 0), 0);

        reference.planes[0][32 * width..40 * width].fill(120);
        // The decoded match takes precedence over the cheaper vector.
        assert_eq!(choose(&reference, 24, 8, 8, 8), 0);
        assert_eq!(choose(&reference, 32, -8, 0, 0), -8);

        reference.planes[0][24 * width..32 * width].fill(80);
        // Opposite errors tie on squared loss but reconstruct different samples.
        assert_eq!(choose(&reference, 24, 8, 0, 8), 0);

        reference.planes[0][24 * width..32 * width].fill(100);
        reference.known[0] &= !(1 << cell_shift(0, 24));
        assert_eq!(choose(&reference, 32, -8, 0, -8), 0);
    }

    #[test]
    fn scroll_edges_replicate_only_known_rows_in_all_planes() {
        let mut reference = Reference::new([16, 24]);
        for (component, plane) in reference.planes.iter_mut().enumerate() {
            let stride = 16 >> usize::from(component > 0);
            for (row, samples) in plane.chunks_exact_mut(stride).enumerate() {
                samples.fill((row * 5 + component) as u8);
            }
        }
        let options = AdaptiveOptions::default();
        let q = Quantization::new(20, 8, options.picture);
        for (y, shift, rows) in [
            (0, -4, [0, 0, 0, 0, 0, 1, 2, 3]),
            (16, 4, [20, 21, 22, 23, 23, 23, 23, 23]),
        ] {
            let source: [Vec<u8>; 3] = std::array::from_fn(|component| {
                let sub = usize::from(component != 0);
                let mut plane = vec![0; (16 >> sub) * (24 >> sub)];
                let stride = 16 >> sub;
                let step = 1 << sub;
                for (samples, expected) in plane
                    .chunks_exact_mut(stride)
                    .skip(y >> sub)
                    .zip(rows.into_iter().step_by(step))
                {
                    samples[..MIN_CU >> sub].fill(((expected >> sub) * 5 + component) as u8);
                }
                plane
            });
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: 16 >> sub,
                        height: 24 >> sub,
                        stride: 16 >> sub,
                        rows: 24 >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options,
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: false,
                reference: None,
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi: None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            let known = 1 << cell_shift(0, y);
            reference.known[0] = !known;
            assert!(picture.scroll_edge(&reference, 0, y, MIN_CU, q).is_none());
            reference.known[0] |= known;
            let unit = picture.scroll_edge(&reference, 0, y, MIN_CU, q).unwrap();
            assert_eq!((unit.vector.x, unit.vector.y), (0, i16::from(shift) * 4));
            assert!(!unit.coded());
            assert_eq!(unit.errors, [0; 3]);
            for component in [0, 1, 2] {
                let sub = usize::from(component != 0);
                let step = 1 << sub;
                let samples = unit.samples[component].chunks_exact(MIN_CU >> sub);
                for (line, expected) in samples.zip(rows.into_iter().step_by(step)) {
                    assert!(line
                        .iter()
                        .all(|&sample| usize::from(sample) == (expected >> sub) * 5 + component));
                }
            }
        }
    }

    #[test]
    fn scroll_edge_uses_short_residuals_for_new_rows() {
        let size = [16, 24];
        let mut reference = Reference::new(size);
        reference.known.fill(u16::MAX);
        for plane in &mut reference.planes {
            plane.fill(128);
        }
        let options = AdaptiveOptions::default();
        let q = Quantization::new(25, 8, options.picture);
        for (y, shift, new_start, new_rows) in [
            (0, -4, 0, 4),
            (16, 4, 20, 4),
            (0, -8, 0, 8),
            (16, 12, 16, 8),
        ] {
            let mut source = reference.planes.clone();
            for row in new_start..new_start + new_rows {
                let [left, right] = if row - new_start < 4 {
                    [35, 217]
                } else {
                    [204, 43]
                };
                source[0][row * size[0]..row * size[0] + 4].fill(left);
                source[0][row * size[0] + 4..row * size[0] + MIN_CU].fill(right);
            }
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: size[0] >> sub,
                        height: size[1] >> sub,
                        stride: size[0] >> sub,
                        rows: size[1] >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options,
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: false,
                reference: None,
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi: None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            let (whole, _) = picture.solve_temporal_unit(
                &reference,
                [0, y],
                MIN_CU,
                Vector::vertical(shift),
                q,
                [
                    TemporalPrediction::ExtendedVertical(shift),
                    TemporalPrediction::ExtendedVertical(shift / 2),
                    TemporalPrediction::ExtendedVertical(shift / 2),
                ],
            );
            let unit = picture.scroll_edge(&reference, 0, y, MIN_CU, q).unwrap();
            let blocks = &unit.partition.as_ref().unwrap().luma;
            if new_rows == MIN_CU {
                assert!(blocks.iter().all(Block::coded));
            } else {
                let copied = usize::from(shift < 0) * 2;
                assert!(blocks[copied..copied + 2]
                    .iter()
                    .all(|block| !block.coded()));
                assert!(blocks[2 - copied..4 - copied].iter().all(Block::coded));
            }
            assert!(unit.cost < whole.cost);
            assert!(unit.errors[0] <= whole.errors[0]);
            assert_eq!(unit.errors[1..], [0, 0]);
        }
    }

    #[test]
    fn neutral_video_chroma_recovers_when_reference_changes_color() {
        let dimensions = [24, 24];
        let mut pixels = [vec![0u8; 24 * 24], vec![128; 12 * 12], vec![128; 12 * 12]];
        let options = AdaptiveOptions {
            search_chroma: true,
            ..AdaptiveOptions::default()
        };
        let mut scratch = [PictureScratch::default(), PictureScratch::default()];
        let mut refs = [None, None];
        let no_copies = [BlockCopies::default()];
        for (poc, color) in [128, 128, 150, 128, 128, 128].into_iter().enumerate() {
            pixels[0].iter_mut().enumerate().for_each(|(i, value)| {
                *value = (16 + (i % 24 * 3 + i / 24 * 2 + poc) % 220) as u8;
            });
            pixels[1].fill(color);
            let pictures = std::array::from_fn::<_, 2, _>(|index| {
                let neutral = color == 128 && index == 1;
                let mode = if matches!(poc, 0 | 4) {
                    SliceMode::Idr {
                        neutral_chroma: neutral,
                        refinement: KeyframeRefinement::None,
                        key_offsets: None,
                    }
                } else {
                    SliceMode::Predicted {
                        poc: NonZeroU8::new(poc as u8).unwrap(),
                        references: ReferenceSet::Previous,
                        copies: &no_copies,
                        shift: 0,
                        split_scroll_edge: false,
                        allow_edge_search: false,
                        use_inter_neighbours: false,
                        neutral_input: neutral,
                        tracking: Some(ReferenceTracking {
                            previous: refs[index].as_ref(),
                            older: None,
                            bi: None,
                            extra_b: [None; 2],
                            qp_map: None,
                            coarse_source: None,
                            motion_flow: [None; 2],
                            extra_motion_flow: [None; 2],
                            projected_luma: None,
                            dependents: None,
                            refit_target: None,
                            search: ReferenceSearch::CoLocated,
                        }),
                    }
                };
                encode_picture(
                    dimensions,
                    dimensions,
                    pixels.each_ref().map(Vec::as_slice),
                    27,
                    8,
                    options,
                    mode,
                    &mut scratch[index],
                )
                .unwrap()
            });
            assert_eq!(pictures[0].sample, pictures[1].sample, "picture {poc}");
            let output_refs = pictures.map(|picture| picture.reference.unwrap());
            assert_eq!(output_refs[0].known, output_refs[1].known);
            assert_eq!(
                output_refs[0].planes, output_refs[1].planes,
                "picture {poc}"
            );
            assert_eq!(output_refs[1].neutral_chroma, matches!(poc, 0 | 1 | 4 | 5));
            for ((previous, next), scratch) in refs.iter_mut().zip(output_refs).zip(&mut scratch) {
                scratch.recycle_reference(previous.replace(next));
            }
        }
    }

    #[test]
    fn activity_release_counts_visible_samples_in_partial_ctu() {
        let side = 40;
        let area = side * side;
        let source = vec![128u8; area];
        let plane = Plane {
            source: &source,
            width: side,
            height: side,
            stride: side,
            rows: side,
            reconstructed: FrameBuf::new(),
        };
        let mut reference = vec![127; area];
        let release = BActivityRelease { activity: 0, prediction_mse: 1, steps: 1 };
        assert_eq!(plane.local_qp(32, 32, 22, 8, 2, None, Some((&reference, release))), 21);
        reference.fill(126);
        assert_eq!(plane.local_qp(32, 32, 22, 8, 2, None, Some((&reference, release))), 20);
    }

    #[test]
    fn shifted_reference_requires_all_source_rows() {
        let size = [64, 48];
        let mut reference = Reference::new(size);
        // The second column has different coverage above and below a CTU boundary.
        reference.known[1] = 0b0011 << 12;
        reference.known[3] = 0b0010 | (0b0010 << 4) | (0b0011 << 8);
        assert_eq!(reference.shifted_mask(32, 32, 16, -4, size), 0x22);
        assert_eq!(reference.shifted_mask(40, 24, 8, 4, size), 0x2000);
        assert_eq!(reference.shifted_mask(32, 24, 8, 4, size), 0);
        assert_eq!(reference.shifted_mask(32, 32, 8, -8, size), 1);
        assert_eq!(reference.shifted_mask(32, 0, 8, -2, size), 0);
        assert_eq!(reference.shifted_mask(32, 40, 8, 2, size), 0);
    }

#[cfg(test)]
mod community_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn block_ac_energy_neon_matches_scalar() {
        fn check<const N: usize>(seed: u32) {
            let mut block = [[0i32; N]; N];
            let mut s = seed;
            for row in &mut block {
                for v in row {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = ((s >> 22) & 0x3ff) as i32;
                }
            }
            assert_eq!(block_ac_energy(&block), block_ac_energy_scalar(&block));
        }
        check::<8>(1);
        check::<16>(2);
        check::<32>(3);
    }

    #[test]
    fn wpp_parallel_matches_serial_bit_exact() {
        let width = 320usize;
        let height = 192usize;
        let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    let v = ((col + shift * 3) * 5 + (row + shift * 2) * 3) % 219 + 16;
                    y[row * width + col] = v as u8;
                }
            }
            let cb = vec![120u8; (width / 2) * (height / 2)];
            let cr = vec![136u8; (width / 2) * (height / 2)];
            (y, cb, cr)
        };
        let frames: Vec<_> = (0..5).map(make_frame).collect();
        let encode_with = |wpp_mode: &str| {
            let mut map = HashMap::new();
            map.insert("R494_WPP".to_string(), wpp_mode.to_string());
            map.insert("R491_RSKIP".to_string(), "14,1,14".to_string());
            map.insert("R492_HEX_ME".to_string(), "2,12,16".to_string());
            map.insert("R493_PSY_RD".to_string(), "12".to_string());
            map.insert("R251_FULL_SAO".to_string(), "15,100,200,both".to_string());
            let table = crate::preset::TuningTable::from_map(map);
            let _scope = crate::preset::enter_tuning_scope(Some(table));
            let mut enc = crate::heic::VideoPictures::new(
                width as u32,
                height as u32,
                DEFAULT_COLOR,
                28,
                crate::heic::AdaptiveOptions {
                    sao: true,
                    adaptive_qp: true,
                    ..crate::heic::AdaptiveOptions::default()
                },
            )
            .unwrap();
            let cfg = enc.configuration().to_vec();
            let mut samples = Vec::new();
            let p0 = [frames[0].0.as_slice(), frames[0].1.as_slice(), frames[0].2.as_slice()];
            samples.push(enc.encode_idr(p0).unwrap());
            for (idx, f) in frames[1..].iter().enumerate() {
                let prev = [
                    frames[idx].0.as_slice(),
                    frames[idx].1.as_slice(),
                    frames[idx].2.as_slice(),
                ];
                let cur = [f.0.as_slice(), f.1.as_slice(), f.2.as_slice()];
                let poc = NonZeroU8::new((idx + 1) as u8).unwrap();
                if let Some(changed) = enc.encode_changed(cur, prev, poc, false).unwrap() {
                    match changed {
                        crate::heic::ChangedPicture::Predicted { sample, .. }
                        | crate::heic::ChangedPicture::MotionReference(sample) => {
                            samples.push(sample);
                        }
                    }
                }
            }
            (cfg, samples)
        };
        let serial = encode_with("serial");
        let parallel = encode_with("4");
        assert_eq!(serial.0, parallel.0, "WPP config mismatch");
        assert_eq!(serial.1.len(), parallel.1.len());
        for (i, (s, p)) in serial.1.iter().zip(&parallel.1).enumerate() {
            assert_eq!(s, p, "WPP frame {i} bitstream mismatch between serial and 4-worker parallel");
        }
    }

    #[test]
    fn role_rd_weight_and_ctu64_wpp_are_deterministic() {
        let mut map = HashMap::new();
        map.insert("R496_ROLE_RD_WEIGHT".to_string(), "7,6,8,10".to_string());
        let table = crate::preset::TuningTable::from_map(map);
        {
            let _scope = crate::preset::enter_tuning_scope(Some(table));
            assert_eq!(rd_weight_percent(1), Some(7));
            assert_eq!(rd_weight_percent(2), Some(6));
            assert_eq!(rd_weight_percent(4), Some(8));
            assert_eq!(rd_weight_percent(8), Some(10));
        }

        let width = 320usize;
        let height = 208usize; // non-multiple of 64 (208 % 64 == 16)
        let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    let v = ((col + shift * 2) * 7 + (row + shift * 3) * 5) % 219 + 16;
                    y[row * width + col] = v as u8;
                }
            }
            let cb = vec![122u8; (width / 2) * (height / 2)];
            let cr = vec![134u8; (width / 2) * (height / 2)];
            (y, cb, cr)
        };
        let frames: Vec<_> = (0..4).map(make_frame).collect();
        let encode_with = |wpp_mode: &str| {
            let mut m = HashMap::new();
            m.insert("R494_WPP".to_string(), wpp_mode.to_string());
            m.insert("R250_CTU".to_string(), "64".to_string());
            m.insert("R496_ROLE_RD_WEIGHT".to_string(), "7,6,8,10".to_string());
            m.insert("R493_PSY_RD".to_string(), "44".to_string());
            m.insert("R118_FLAT_QP".to_string(), "1".to_string());
            m.insert("R251_FULL_SAO".to_string(), "15,100,200,both".to_string());
            let _scope = crate::preset::enter_tuning_scope(Some(crate::preset::TuningTable::from_map(m)));
            let mut enc = crate::heic::VideoPictures::new(
                width as u32,
                height as u32,
                DEFAULT_COLOR,
                26,
                crate::heic::AdaptiveOptions {
                    sao: true,
                    adaptive_qp: true,
                    ..crate::heic::AdaptiveOptions::default()
                },
            )
            .unwrap();
            let cfg = enc.configuration().to_vec();
            let mut samples = Vec::new();
            let p0 = [frames[0].0.as_slice(), frames[0].1.as_slice(), frames[0].2.as_slice()];
            samples.push(enc.encode_idr(p0).unwrap());
            for (idx, f) in frames[1..].iter().enumerate() {
                let prev = [
                    frames[idx].0.as_slice(),
                    frames[idx].1.as_slice(),
                    frames[idx].2.as_slice(),
                ];
                let cur = [f.0.as_slice(), f.1.as_slice(), f.2.as_slice()];
                let poc = NonZeroU8::new((idx + 1) as u8).unwrap();
                if let Some(changed) = enc.encode_changed(cur, prev, poc, false).unwrap() {
                    match changed {
                        crate::heic::ChangedPicture::Predicted { sample, .. }
                        | crate::heic::ChangedPicture::MotionReference(sample) => {
                            samples.push(sample);
                        }
                    }
                }
            }
            (cfg, samples)
        };
        let serial = encode_with("serial");
        let parallel = encode_with("4");
        assert_eq!(serial.0, parallel.0, "CTU64 WPP config mismatch");
        assert_eq!(serial.1, parallel.1, "CTU64 WPP bitstream mismatch");
    }
}
