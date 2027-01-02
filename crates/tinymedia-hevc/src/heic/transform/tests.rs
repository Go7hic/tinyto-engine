use super::*;

#[cfg(all(target_arch = "aarch64", r153_intra_neon))]
#[test]
fn vector_hadamard_preserves_the_scalar_cost() {
    for block in [
        [[1023; 4]; 4],
        [[-1023; 4]; 4],
        [[-1023, 1023, -1023, 1023]; 4],
        [[1023, -1023, -1023, 1023]; 4],
    ] {
        assert_eq!(hadamard_cost(block), hadamard_cost_scalar(block));
    }
    let mut state = 8137u32;
    for _ in 0..4096 {
        let block = std::array::from_fn(|_| std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 20) % 2047) as i32 - 1023
        }));
        assert_eq!(hadamard_cost(block), hadamard_cost_scalar(block));
    }
}

#[test]
fn rate_suffix_keeps_the_strong_leading_levels() {
    let step = 262_144;
    let mut live = [[0; 8]; 8];
    live[0][0] = 3;
    live[0][1] = -8;
    live[7][7] = 1;
    let transformed = live.map(|row| row.map(|level| i64::from(level) * step));
    let diagonal = super::super::residual::Scan::Diagonal;

    assert!(trim_rate_suffix(
        &transformed, &live, diagonal, step, ScalingList::FLAT, 1, None,
    ).is_none());
    let (trimmed, _, _) = trim_rate_suffix(
        &transformed, &live, diagonal, step, ScalingList::FLAT, 64, None,
    ).unwrap();
    let (trimmed_sparse, _, _) = trim_rate_suffix(
        &transformed, &live, diagonal, step, ScalingList::FLAT, 64, Some(0b1001),
    ).unwrap();
    live[7][7] = 0;
    assert_eq!(*trimmed, live);
    assert_eq!(*trimmed_sparse, live);
}

#[test]
fn scaling_factors_preserve_the_rounded_matrix() {
    fn check<const N: usize>() {
        for (intra, base) in [(false, INTER), (true, INTRA)] {
            for mix in 0..=MAX_SCALING_MIX {
                let list = ScalingList { mix, intra };
                for y in 0..N {
                    for x in 0..N {
                        let expected = if N <= 4 {
                            16
                        } else {
                            let factor = u16::from(base[y / (N / 8)][x / (N / 8)] - 16);
                            16 + ((factor * u16::from(mix) + 50) / 100) as u8
                        };
                        assert_eq!(list.factor::<N>(x, y), expected);
                    }
                }
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[test]
fn fast_level_choice_matches_adjacent_level_search() {
    for step in [1, 2, 3, 7, 16, 33, 127, 1024, 34_967, 67_443_112] {
        for level in 1..=256 {
            for parts in -256..=341 {
                let value = level * step + parts * step / 512;
                assert_eq!(choose_level_fast(value, level, step), choose_level(value, level, step));
            }
        }
    }
}

#[test]
fn contiguous_forward_matches_scalar_at_eight_bit_extremes() {
    fn compare<const N: usize>() {
        let mut state = 123_456_789u32;
        let varied = std::array::from_fn(|_| std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) % 511) as i32 - 255
        }));
        for data in [varied, [[-255; N]; N], [[255; N]; N]] {
            let expected = forward(data, Kind::Dct);
            assert_eq!(forward_dct::<N, false>(data), expected);
            assert_eq!(forward_dct::<N, true>(data), expected);
        }
    }
    compare::<8>();
    compare::<16>();
    compare::<32>();
}

#[test]
fn contiguous_inverse_matches_scalar_rounding_and_clipping() {
    fn compare<const N: usize>() {
        let mut state = 123456789u32;
        for depth in [8, 10] {
            for scale in [40, 57, 181, 3648, 14_592] {
                for limit in [2, 31, 511, 4095] {
                    let coefficients: [[i32; N]; N] = std::array::from_fn(|_| {
                        std::array::from_fn(|_| {
                            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            ((state >> 16) as i32 % (2 * limit + 1)) - limit
                        })
                    });
                    let rows = vertical(coefficients, scale, Kind::Dct, depth);
                    let expected = std::array::from_fn(|y| {
                        std::array::from_fn(|x| horizontal(&rows[y], x, Kind::Dct, depth))
                    });
                    assert_eq!(inverse(coefficients, scale, Kind::Dct, depth), expected);
                }
            }
        }
    }
    compare::<8>();
    compare::<16>();
    compare::<32>();
}

#[test]
fn sparse_and_folded_inverse_match_contiguous_transform() {
    fn compare<const N: usize>() {
        let mut random = 1u32;
        for depth in [8, 10] {
            for scale in [40, 57, 228, 512, 3648, 14_592] {
                for scaling in [ScalingList::FLAT, ScalingList { mix: 125, intra: false }] {
                    for modulus in [1, 3, 31] {
                        let levels = std::array::from_fn::<_, N, _>(|_| std::array::from_fn(|_| {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            if (random >> 8) % modulus == 0 { (random >> 16) as i32 % 8191 - 4095 } else { 0 }
                        }));
                        let expected = inverse_dct(&levels, scale, depth, scaling);
                        assert_eq!(inverse_sparse_dct(&levels, scale, depth, scaling), expected);
                        assert_eq!(inverse_folded_dct(&levels, scale, depth, scaling), expected);
                    }
                }
            }
        }
    }
    compare::<8>();
    compare::<16>();
    compare::<32>();
}

#[test]
fn skip_quantizer_matches_full_search_and_sign_hiding() {
for qp in 0..=51 {
    let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
    for dead_zone in [false, true] {
        for rdoq in [false, true] {
            for hide_signs in [false, true] {
                let options = EncodeOptions {
                    dead_zone,
                    hide_signs,
                    ..EncodeOptions::default()
                };
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    // Exercise every legal signed 8-bit residual in every
                    // position, including DC and both sides of zero.
                    for seed in -255..=255 {
                        let input: [[i32; 4]; 4] = std::array::from_fn(|y| {
                            std::array::from_fn(|x| {
                                (seed + 255 + 29 * x as i32 + 47 * y as i32) % 511 - 255
                            })
                        });
                        let reference =
                            quantize_pair(input, scale, options, Kind::Skip, rdoq, scan, 0, 0)
                                .0;
                        assert_eq!(
                            quantize_skip(&input, scale, options, rdoq, scan),
                            Some(reference)
                        );
                    }
                }
            }
        }
    }
}
let options = EncodeOptions::default();
for (value, scale) in [(256, 40), (-1023, 45), (9, 83), (1, 36)] {
    let input = [[value; 4]; 4];
    assert!(quantize_skip(&input, scale, options, true, Scan::Diagonal).is_none());
    assert_eq!(
        quantize_block(input, scale, options, Kind::Skip, true, Scan::Diagonal),
        quantize_pair(
            input,
            scale,
            options,
            Kind::Skip,
            true,
            Scan::Diagonal,
            0,
            0
        )
        .0
    );
}
}

#[test]
fn four_point_trials_keep_dc_and_check_every_ac_position() {
let mut input = [[0; 4]; 4];
input[1][0] = 1; // Bypass the constant-input shortcut.
let step = 64 * 4 * 40;
for i in 0..16 {
    let mut prepared = [[0i64; 4]; 4];
    prepared[0][0] = -step;
    if i != 0 {
        prepared[i / 4][i % 4] = 2 * step;
    }
    let mut levels = [[0; 4]; 4];
    let trials = quantize_variants(
        &input, 40, EncodeOptions::default(), Kind::Dct, 8, true, Scan::Diagonal,
        2, 2, true, true, ScalingList::FLAT, 0, 1, 0, None, 1, None,
        &mut levels, Some(&prepared), None,
    );
    assert_eq!(levels[0][0], -1);
    if i == 0 {
        assert!(trials.iter().all(Option::is_none));
    } else {
        assert_eq!(levels[i / 4][i % 4], 2);
        assert!(trials.iter().flatten().any(|trial| {
            trial[0][0] == -1 && trial.as_flattened()[1..].iter().all(|&v| v == 0)
        }));
    }
}
}

#[test]
fn i32_quantize_variants_pipeline_matches_i64_bit_exact() {
fn check<const N: usize>(kind: Kind) {
    let mut state = (0x9e37_79b9u32).wrapping_mul(N as u32 + 17);
    let scales = [40, 57, 160, 576, 3648];
    let scalings = [
        ScalingList::FLAT,
        ScalingList { mix: 65, intra: true },
        ScalingList { mix: 125, intra: false },
    ];
    let scans = [Scan::Diagonal, Scan::Horizontal, Scan::Vertical];
    for (case, &scale) in scales.iter().enumerate() {
        let residual: [[i32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let raw = ((state >> 16) % 511) as i32 - 255;
                if case == 0 && (x + y) % 2 == 0 {
                    raw
                } else if case == 1 {
                    raw / 4
                } else {
                    raw
                }
            })
        });
        let transformed_i64 = forward(residual, kind);
        let transformed_i32: [[i32; N]; N] = transformed_i64.map(|row| {
            row.map(|v| i32::try_from(v).expect("8-bit forward transform fits i32"))
        });
        let scaling = scalings[case % scalings.len()];
        let scan = scans[case % scans.len()];
        for dead_zone in [false, true] {
            for rdoq in [false, true] {
                for hide_signs in [false, true] {
                    let options = EncodeOptions {
                        dead_zone,
                        hide_signs,
                        ..EncodeOptions::default()
                    };
                    for temporal_ac_bias in [None, Some(140), Some(171), Some(256)] {
                        let staged = case % 2 == 0;
                        let targeted = N == 8 && case % 2 == 1;
                        let ac = if case % 2 == 0 { 40 } else { 0 };
                        let group = if case % 2 == 0 { 40 } else { 0 };
                        let suffix_strength = if N >= 16 && case == 2 { 24 } else { 0 };
                        let suffix_rate = if case == 1 || case == 3 { 32 } else { 0 };
                        let shrink_rate = if N >= 16 && case == 3 { 24 } else { 0 };
                        let low_frequency = if N >= 16 && case == 0 { 4 } else { 0 };
                        let group_refinement = (N >= 16 && case == 4 && kind == Kind::Dct).then_some((
                            GroupRefinement {
                                qp: 26,
                                strength: 100,
                                min_side: 16,
                                alternatives: 2,
                                modes: 7,
                            },
                            12,
                        ));
                        let mut base_i64 = [[77; N]; N];
                        let trials_i64 = quantize_variants(
                            &residual,
                            scale,
                            options,
                            kind,
                            8,
                            rdoq,
                            scan,
                            ac,
                            group,
                            staged,
                            targeted,
                            scaling,
                            suffix_strength,
                            suffix_rate,
                            shrink_rate,
                            group_refinement,
                            low_frequency,
                            None,
                            &mut base_i64,
                            Some(&transformed_i64),
                            temporal_ac_bias,
                        );
                        let mut base_unprepared = [[77; N]; N];
                        let trials_unprepared = quantize_variants(
                            &residual,
                            scale,
                            options,
                            kind,
                            8,
                            rdoq,
                            scan,
                            ac,
                            group,
                            staged,
                            targeted,
                            scaling,
                            suffix_strength,
                            suffix_rate,
                            shrink_rate,
                            group_refinement,
                            low_frequency,
                            None,
                            &mut base_unprepared,
                            None,
                            temporal_ac_bias,
                        );
                        assert_eq!(base_unprepared, base_i64);
                        assert_eq!(trials_unprepared, trials_i64);

                        let mut base_direct_i32 = [[77; N]; N];
                        let trials_direct_i32 = quantize_variants_with::<i32, N>(
                            &transformed_i32,
                            scale,
                            options,
                            kind,
                            8,
                            rdoq,
                            scan,
                            ac,
                            group,
                            staged,
                            targeted,
                            scaling,
                            suffix_strength,
                            suffix_rate,
                            shrink_rate,
                            group_refinement,
                            low_frequency,
                            None,
                            &mut base_direct_i32,
                            temporal_ac_bias,
                        );
                        assert_eq!(base_direct_i32, base_i64);
                        assert_eq!(trials_direct_i32, trials_i64);
                    }
                }
            }
        }
    }
}
check::<4>(Kind::Dct);
check::<4>(Kind::Dst);
check::<8>(Kind::Dct);
check::<16>(Kind::Dct);
check::<32>(Kind::Dct);
}

#[cfg(test)]
mod group_refinement_tests {
    use super::*;

    #[test]
    fn refinement_preserves_dc_and_saves_coefficient_syntax() {
        let step = 32768;
        let scan = Scan::Diagonal;
        let setting = GroupRefinement {
            qp: 22, strength: 100, min_side: 16, alternatives: 4, modes: 7,
        };
        let mut base = [[0; 16]; 16];
        for (x, y, level) in [(0, 0, 5), (1, 0, -2), (4, 0, 1), (5, 0, -1),
                              (4, 2, 1), (0, 4, -1), (1, 5, 1)] {
            base[y][x] = level;
        }
        let target = base.map(|row| row.map(|level| i64::from(level) * step));
        hide_signs(&target, &mut base, step, scan, ScalingList::FLAT);
        let chosen = refine_residual_groups(&target, &base, step, ScalingList::FLAT,
                                           scan, setting, 12, true).unwrap();
        assert_eq!(chosen[0][0], base[0][0]);
        let bits = |levels: &[[i32; 16]; 16]| {
            let mut contexts = ResidualContexts::new(setting.qp, true, true);
            let mut counter = Cabac::counter(384);
            contexts.write_block(&mut counter, levels, true, scan, None, false);
            counter.rounded_bits(384)
        };
        assert!(bits(&chosen) < bits(&base));
        let mut parity_checked = chosen;
        hide_signs(&target, &mut parity_checked, step, scan, ScalingList::FLAT);
        assert_eq!(chosen, parity_checked);
    }
}
