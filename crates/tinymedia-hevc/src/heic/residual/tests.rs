use super::*;

#[test]
fn one_pass_count_keeps_bits_and_adapted_contexts() {
    let mut slow = ResidualContexts::new(24, true, true);
    let mut fast = slow;
    let mut slow_cabac = Cabac::counter(384);
    let mut fast_cabac = Cabac::counter(384);
    let mut state = 0x7967_ab34u32;
    for sample in 0..2_048 {
        let scan = std::array::from_fn(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i == sample % 16 || (state >> 24) < (sample % 4 * 64) as u32 {
                let magnitude = [1, 1, 1, 2, 3, 4, 7, 64][(state >> 18) as usize & 7];
                if state & 1 == 0 { magnitude } else { -magnitude }
            } else {
                0
            }
        });
        let mask = scan_mask(&scan);
        let hidden = sign_span(&scan).is_some();
        let luma = sample % 3 != 0;
        let set = sample / 3 % if luma { 4 } else { 2 };
        let levels = scan.into_iter().rev().filter(|&level| level != 0);
        let expected = slow.levels(&mut slow_cabac, levels, set, luma, hidden, mask.count_ones());
        let result = fast.count_levels(&mut fast_cabac, &scan, mask, set, luma, hidden);
        assert_eq!(result, expected, "group {sample}");
        assert_eq!(fast_cabac.count_checkpoint(), slow_cabac.count_checkpoint(), "group {sample}");
    }
}

#[test]
fn all_unit_count_levels_matches_levels_for_every_count() {
    let mut slow = ResidualContexts::new(24, true, true);
    let mut fast = slow;
    let mut slow_cabac = Cabac::counter(384);
    let mut fast_cabac = Cabac::counter(384);
    for count in 1..=16usize {
        let mut scan = [0i32; 16];
        for i in 0..count {
            scan[i] = if i & 1 == 0 { 1 } else { -1 };
        }
        let mask = scan_mask(&scan);
        for luma in [true, false] {
            let sets = if luma { 4 } else { 2 };
            for set in 0..sets {
                for hidden in [false, true] {
                    if hidden && count < 2 {
                        continue;
                    }
                    let levels = scan.into_iter().rev().filter(|&level| level != 0);
                    let expected = slow.levels(&mut slow_cabac, levels, set, luma, hidden, mask.count_ones());
                    let result = fast.count_levels(&mut fast_cabac, &scan, mask, set, luma, hidden);
                    assert_eq!(result, expected, "count={count} luma={luma} set={set} hidden={hidden}");
                    assert_eq!(
                        fast_cabac.count_checkpoint(),
                        slow_cabac.count_checkpoint(),
                        "count={count} luma={luma} set={set} hidden={hidden}"
                    );
                }
            }
        }
    }
}

#[test]
fn counted_write_group_matches_reference_across_sizes_and_edge_cases() {
    fn ref_write_group<const N: usize>(
        ctx: &mut ResidualContexts,
        cabac: &mut Cabac<'_, true>,
        scan: &[i32; 16],
        mask: u16,
        group: CoefficientGroup,
        mut greater_context: usize,
    ) -> (usize, bool) {
        let CoefficientGroup { index, last, neighbors: (right, below), luma, scan: scan_order } = group;
        let inferred = last.is_some() || index == 0;
        let active = inferred || mask != 0;
        if !inferred {
            let c = usize::from(!luma) * 2 + usize::from(right || below);
            cabac.bin(&mut ctx.group[c], active);
        }
        if !active {
            return (greater_context, false);
        }
        let end = last.unwrap_or(16);
        let row = significance_row(luma, scan_order, index == 0, (right, below));
        let significant = &const { significance_context_table(N) }[row];
        let start = usize::from(!inferred && mask & !1 == 0);
        for position in (start..end).rev() {
            cabac.bin(&mut ctx.significant[usize::from(significant[position])], mask & (1 << position) != 0);
        }
        let set = 2 * usize::from(luma && index != 0) + usize::from(greater_context == 0);
        if mask != 0 {
            let hidden = ctx.hide_signs && 15 - mask.leading_zeros() - mask.trailing_zeros() >= 4;
            let mut remaining = mask;
            let levels = std::iter::from_fn(move || {
                if remaining == 0 { return None; }
                let position = 15 - remaining.leading_zeros();
                remaining ^= 1 << position;
                Some(scan[position as usize])
            });
            greater_context = ctx.levels(cabac, levels, set, luma, hidden, mask.count_ones());
        }
        (greater_context, active)
    }

    fn check<const N: usize>() {
        let mut seed = 0x51a7_29c3u32;
        let patterns: [[i32; 16]; 7] = [
            [0; 16],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [2, -1, 1, 2, -1, 1, 0, -2, 1, 2, -1, 1, 2, 0, -1, 2],
            [2, -2, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0],
            [1, -1, 1, -1, 1, -1, 1, -1, 2, 1, -1, 2, 1, 0, 0, 0],
            [i32::MIN, 1, -2, 3, 0, 1, -1, 5, 0, 0, 0, 0, 0, 0, 0, 0],
            [-1, 2, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 1],
        ];
        for luma in [true, false] {
            for scan_order in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                for index in [0usize, 1] {
                    for right in [false, true] {
                        for below in [false, true] {
                            for &levels in &patterns {
                                let mask = scan_mask(&levels);
                                let last_opt = if mask != 0 && (seed & 1) != 0 {
                                    Some((15 - mask.leading_zeros()) as usize)
                                } else {
                                    None
                                };
                                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                let group = CoefficientGroup {
                                    index,
                                    last: last_opt,
                                    neighbors: (right, below),
                                    luma,
                                    scan: scan_order,
                                };
                                let range = 256 + ((seed >> 16) as u16 & 255);
                                let greater_in = (seed as usize) & 3;
                                let mut a_ctx = ResidualContexts::new(24, true, true);
                                let mut b_ctx = a_ctx;
                                let mut a_cab = Cabac::counter(range);
                                let mut b_cab = Cabac::counter(range);
                                let a_res = ref_write_group::<N>(&mut a_ctx, &mut a_cab, &levels, mask, group, greater_in);
                                let b_res = b_ctx.write_group::<N, true>(&mut b_cab, &levels, mask, group, greater_in);
                                assert_eq!(a_res, b_res);
                                assert_eq!(a_cab.count_checkpoint(), b_cab.count_checkpoint());
                                // Verify all adapted context states also match via a second reference pass.
                                let probe = CoefficientGroup { last: None, ..group };
                                let a2 = ref_write_group::<N>(&mut a_ctx, &mut a_cab, &patterns[2], scan_mask(&patterns[2]), probe, a_res.0);
                                let b2 = ref_write_group::<N>(&mut b_ctx, &mut b_cab, &patterns[2], scan_mask(&patterns[2]), probe, b_res.0);
                                assert_eq!(a2, b2);
                                assert_eq!(a_cab.count_checkpoint(), b_cab.count_checkpoint());
                            }
                        }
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
fn hide_signs_in_matches_scalar_reference_including_ties_and_scaling() {
    fn ref_hide_signs_in<const N: usize>(
        transformed: &[[i64; N]; N],
        coefficients: &mut [[i32; N]; N],
        step: i64,
        scan: Scan,
        scaling: super::super::transform::ScalingList,
        mut groups: u64,
    ) -> u64 {
        groups &= u64::MAX >> (64 - (N / 4) * (N / 4));
        let mut modified = 0u64;
        let points = scan.points();
        while groups != 0 {
            let group = groups.trailing_zeros() as usize;
            groups &= groups - 1;
            let gx = 4 * (group % (N / 4));
            let gy = 4 * (group / (N / 4));
            let (mut nonzero, parity) = sign_group_scalar(coefficients, [gx, gy], &points);
            if nonzero == 0 {
                continue;
            }
            let first = nonzero.trailing_zeros() as usize;
            let last = (u16::BITS - 1 - nonzero.leading_zeros()) as usize;
            let (x, y) = points[first];
            if last - first < 4 || parity & 1 == i32::from(coefficients[gy + y][gx + x] < 0) {
                continue;
            }
            let mut best = (i64::MAX, 0, 0, 0);
            while nonzero != 0 {
                let index = nonzero.trailing_zeros() as usize;
                nonzero &= nonzero - 1;
                let (x, y) = points[index];
                let level = coefficients[gy + y][gx + x];
                let magnitude = level.abs();
                let (local_step, factor) = if scaling.mix == 0 || N <= 4 {
                    (step, 1i64)
                } else {
                    let f = i64::from(scaling.factor::<N>(gx + x, gy + y));
                    ((step * f) >> 4, f)
                };
                let error = transformed[gy + y][gx + x].abs() - i64::from(magnitude) * local_step;
                let can_reduce = magnitude > 1 || (index != first && index != last);
                let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                let cost = (local_step - 2 * i64::from(delta) * error) * factor;
                if cost < best.0 {
                    best = (cost, x, y, level + delta * level.signum());
                }
            }
            let (_, x, y, level) = best;
            coefficients[gy + y][gx + x] = level;
            modified |= 1u64 << group;
        }
        modified
    }

    fn check<const N: usize>() {
        let scaled_set = super::super::transform::ScalingSet::still_scaled(100, 100);
        let scalings = [
            super::super::transform::ScalingList::FLAT,
            scaled_set.list(true, false),
            scaled_set.list(false, false),
        ];
        let all_groups = u64::MAX >> (64 - (N / 4) * (N / 4));
        let mut seed = 0x1357_9bdfu64;
        for &scaling in &scalings {
            for step in [0i64, 64, 32_768, 37_748_736, i64::from(i32::MAX) + 100] {
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    let levels: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        match (seed >> 58) & 7 {
                            0 | 1 | 2 => 0,
                            3 => 1,
                            4 => -1,
                            5 => 2,
                            6 => -3,
                            _ => if (x + y) & 1 == 0 { 1 } else { -2 },
                        }
                    }));
                    // Deliberately include exact-tie errors (0) and mixed signs.
                    let transformed: [[i64; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                        let f = i64::from(scaling.factor::<N>(x, y));
                        let local = if scaling.mix == 0 || N <= 4 { step } else { (step * f) >> 4 };
                        let jitter = match (x ^ y) & 3 {
                            0 => 0,
                            1 => local / 3,
                            2 => -(local / 3),
                            _ => local / 2,
                        };
                        i64::from(levels[y][x]) * local + jitter
                    }));
                    let mut expected = levels;
                    let mut actual = levels;
                    let exp_mod = ref_hide_signs_in(&transformed, &mut expected, step, scan, scaling, all_groups);
                    let act_mod = hide_signs_in(&transformed, &mut actual, step, scan, scaling, all_groups);
                    assert_eq!(act_mod, exp_mod);
                    assert_eq!(actual, expected);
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
fn counting_remaining_levels_matches_binary_prefix_and_suffix() {
    for rice in 0..=4 {
        for value in (0..=4096).chain([16_383, 65535, 1 << 30]) {
            let mut expected = (value >> rice).min(4) + 1;
            let mut remainder = value;
            let mut order = rice;
            if value >> rice >= 4 {
                remainder -= 4 << rice;
                order += 1;
                while remainder >= 1 << order {
                    expected += 1;
                    remainder -= 1 << order;
                    order += 1;
                }
            }
            let mut counter = Cabac::counter(384);
            write_remaining(&mut counter, value, rice);
            assert_eq!(counter.rounded_bits(384), i64::from(expected + order));
        }
    }
}

#[test]
fn hide_signs_in_i32_matches_hide_signs_in_including_i32_min_and_scaling() {
    fn check<const N: usize>() {
        let scaled_set = super::super::transform::ScalingSet::still_scaled(100, 100);
        let scalings = [
            ScalingList::FLAT,
            scaled_set.list(true, false),
            scaled_set.list(false, false),
        ];
        let all_groups = u64::MAX >> (64 - (N / 4) * (N / 4));
        let mut seed = 0x2468_ace1_9753_1357u64;
        for &scaling in &scalings {
            for step in [0i64, 64, 32_768, 37_748_736, i64::from(i32::MAX) + 100] {
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    let levels: [[i32; N]; N] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            match (seed >> 58) & 7 {
                                0 | 1 | 2 => 0,
                                3 => 1,
                                4 => -1,
                                5 => 2,
                                6 => -3,
                                _ => if (x + y) & 1 == 0 { 1 } else { -2 },
                            }
                        })
                    });
                    let transformed_i32: [[i32; N]; N] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            if x == 0 && y == 0 {
                                return i32::MIN;
                            }
                            if x == N - 1 && y == N - 1 {
                                return i32::MAX;
                            }
                            let f = i64::from(scaling.factor::<N>(x, y));
                            let local = if scaling.mix == 0 || N <= 4 {
                                step
                            } else {
                                (step * f) >> 4
                            };
                            let jitter = match (x ^ y) & 3 {
                                0 => 0,
                                1 => local / 3,
                                2 => -(local / 3),
                                _ => local / 2,
                            };
                            (i64::from(levels[y][x]).saturating_mul(local).saturating_add(jitter))
                                .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                                as i32
                        })
                    });
                    let transformed_i64: [[i64; N]; N] =
                        transformed_i32.map(|row| row.map(i64::from));
                    let mut expected = levels;
                    let mut actual = levels;
                    let exp_mod = hide_signs_in(
                        &transformed_i64,
                        &mut expected,
                        step,
                        scan,
                        scaling,
                        all_groups,
                    );
                    let act_mod = hide_signs_in_i32(
                        &transformed_i32,
                        &mut actual,
                        step,
                        scan,
                        scaling,
                        all_groups,
                    );
                    assert_eq!(act_mod, exp_mod);
                    assert_eq!(actual, expected);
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
fn small_count_levels_match_levels_across_all_counts_and_magnitudes() {
    let mut slow = ResidualContexts::new(24, true, true);
    let mut fast = slow;
    let mut slow_cabac = Cabac::counter(371);
    let mut fast_cabac = Cabac::counter(371);
    let values = [1, -1, 2, -2, 3, -4, 15, i32::MIN];
    // Exercise every 2-coeff and 3-coeff magnitude combination plus sparse/dense patterns.
    for &a in &values {
        for &b in &values {
            for (p0, p1) in [(0, 1), (0, 5), (3, 15)] {
                let mut scan = [0i32; 16];
                scan[p0] = a;
                scan[p1] = b;
                let mask = scan_mask(&scan);
                let hidden = p1 - p0 >= 4;
                let levels = scan.into_iter().rev().filter(|&level| level != 0);
                let expected = slow.levels(&mut slow_cabac, levels, 1, true, hidden, 2);
                let result = fast.count_levels(&mut fast_cabac, &scan, mask, 1, true, hidden);
                assert_eq!(result, expected);
                assert_eq!(fast_cabac.count_checkpoint(), slow_cabac.count_checkpoint());
            }
            for &c in &[1, -2, 3, i32::MIN] {
                let mut scan = [0i32; 16];
                scan[1] = a;
                scan[4] = b;
                scan[10] = c;
                let mask = scan_mask(&scan);
                let levels = scan.into_iter().rev().filter(|&level| level != 0);
                let expected = slow.levels(&mut slow_cabac, levels, 0, false, true, 3);
                let result = fast.count_levels(&mut fast_cabac, &scan, mask, 0, false, true);
                assert_eq!(result, expected);
                assert_eq!(fast_cabac.count_checkpoint(), slow_cabac.count_checkpoint());
            }
        }
    }
    // Single-2 and multi-2 max_mag == 2 groups for count 4..=16.
    for count in 4..=16usize {
        for two_pos in [0usize, count / 2, count - 1] {
            let mut scan = [0i32; 16];
            for i in 0..count {
                scan[i] = if i == two_pos { -2 } else { 1 };
            }
            let mask = scan_mask(&scan);
            let hidden = count - 1 >= 4;
            let levels = scan.into_iter().rev().filter(|&level| level != 0);
            let expected = slow.levels(&mut slow_cabac, levels, 2, true, hidden, count as u32);
            let result = fast.count_levels(&mut fast_cabac, &scan, mask, 2, true, hidden);
            assert_eq!(result, expected);
            assert_eq!(fast_cabac.count_checkpoint(), slow_cabac.count_checkpoint());
        }
    }
}

#[test]
fn last_diagonal_group_matches_rposition() {
    for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
        let order2 = scan.groups(2);
        for bits in 1u64..=0xF {
            let expected = order2
                .iter()
                .rposition(|&(x, y)| bits & (1u64 << (y * 2 + x)) != 0)
                .unwrap();
            assert_eq!(last_8x8_group(bits, scan), expected);
        }
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let order4 = Scan::Diagonal.groups(4);
    for bits in 1u64..=0xFFFF {
        if bits <= 256 || bits.is_power_of_two() || (bits & 0x1FF) == 0x155 {
            let expected = order4.iter().rposition(|&(x, y)| bits & (1u64 << (y * 4 + x)) != 0).unwrap();
            assert_eq!(last_diagonal_group::<16>(bits), expected);
        }
    }
    let order8 = Scan::Diagonal.groups(8);
    for bit in 0..64 {
        let bits = 1u64 << bit;
        let expected = order8.iter().rposition(|&(x, y)| bits & (1u64 << (y * 8 + x)) != 0).unwrap();
        assert_eq!(last_diagonal_group::<32>(bits), expected);
    }
    for _ in 0..2048 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let bits = if seed & 1 == 0 {
            seed & (seed.rotate_left(13)) & (seed.rotate_right(7))
        } else {
            seed
        };
        if bits != 0 {
            let expected = order8.iter().rposition(|&(x, y)| bits & (1u64 << (y * 8 + x)) != 0).unwrap();
            assert_eq!(last_diagonal_group::<32>(bits), expected);
        }
    }
}

#[test]
fn counted_write_block_matches_live_cabac_bit_count_and_range() {
    fn ref_write_block<const N: usize>(
        ctx: &mut ResidualContexts,
        cabac: &mut Cabac<'_, true>,
        coefficients: &[[i32; N]; N],
        luma: bool,
        scan_order: Scan,
        skip: Option<bool>,
    ) {
        let groups = N / 4;
        let order = scan_order.groups(groups);
        let points = scan_order.points();
        let read = |gx: usize, gy: usize| points.map(|(x, y)| coefficients[4 * gy + y][4 * gx + x]);
        let Some(last_group) = order.iter().rposition(|&(gx, gy)| read(gx, gy) != [0; 16]) else {
            return;
        };
        let (gx, gy) = order[last_group];
        let final_scan = read(gx, gy);
        let last_scan = final_scan.iter().rposition(|&v| v != 0).unwrap();
        let (x, y) = points[last_scan];
        let (x, y) = (4 * gx + x, 4 * gy + y);
        let (x, y) = if scan_order == Scan::Vertical { (y, x) } else { (x, y) };
        ctx.write_prefix::<N, true>(cabac, luma, skip, [x, y]);
        let mut coded = [[false; 8]; 8];
        let mut greater_context = 1usize;
        for index in (0..=last_group).rev() {
            let (gx, gy) = order[index];
            let scan = read(gx, gy);
            let mask = scan_mask(&scan);
            let right = gx + 1 < groups && coded[gy][gx + 1];
            let below = gy + 1 < groups && coded[gy + 1][gx];
            let inferred = index == last_group || index == 0;
            let active = inferred || mask != 0;
            if !inferred {
                let c = usize::from(!luma) * 2 + usize::from(right || below);
                cabac.bin(&mut ctx.group[c], active);
            }
            if !active {
                continue;
            }
            let end = if index == last_group { last_scan } else { 16 };
            let row = significance_row(luma, scan_order, index == 0, (right, below));
            let significant = &const { significance_context_table(N) }[row];
            let start = usize::from(!inferred && mask & !1 == 0);
            for position in (start..end).rev() {
                cabac.bin(
                    &mut ctx.significant[usize::from(significant[position])],
                    mask & (1 << position) != 0,
                );
            }
            let set = 2 * usize::from(luma && index != 0) + usize::from(greater_context == 0);
            if mask != 0 {
                let hidden = ctx.hide_signs && 15 - mask.leading_zeros() - mask.trailing_zeros() >= 4;
                let mut remaining = mask;
                let levels = std::iter::from_fn(move || {
                    if remaining == 0 {
                        return None;
                    }
                    let position = 15 - remaining.leading_zeros();
                    remaining ^= 1 << position;
                    Some(scan[position as usize])
                });
                greater_context = ctx.levels(cabac, levels, set, luma, hidden, mask.count_ones());
            }
            coded[gy][gx] = true;
        }
    }

    fn check<const N: usize>() {
        let mut seed = 0x4242_1337u32;
        for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
            for luma in [true, false] {
                for density in [0usize, 1, 2, 3, 4] {
                    let mut coeffs = [[0i32; N]; N];
                    match density {
                        0 => {
                            coeffs[N - 1][N - 1] = 1;
                        }
                        1 => {
                            coeffs[0][0] = -2;
                            coeffs[N - 4][N - 4] = 1;
                        }
                        2 => {
                            coeffs[0][1] = 1;
                            coeffs[2][0] = -1;
                            if N >= 8 {
                                coeffs[4][4] = 2;
                                coeffs[7][6] = -1;
                            }
                        }
                        3 => {
                            coeffs[0][0] = 3;
                        }
                        _ => {
                            for y in 0..N {
                                for x in 0..N {
                                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                    if (seed >> 26) == 0 {
                                        coeffs[y][x] = [1, -1, 2, -3, 5][((seed >> 16) as usize) % 5];
                                    }
                                }
                            }
                        }
                    }
                    let mut counted_ctx = ResidualContexts::new(26, true, true);
                    let mut ref_ctx = counted_ctx;
                    let mut live_ctx = counted_ctx;
                    let mut counter = Cabac::counter(510);
                    let mut ref_counter = Cabac::counter(510);
                    let mut sink = super::super::bits::Bits::default();
                    let mut live = Cabac::new(&mut sink);
                    counted_ctx.write_block(&mut counter, &coeffs, luma, scan, Some(false), false);
                    ref_write_block(&mut ref_ctx, &mut ref_counter, &coeffs, luma, scan, Some(false));
                    live_ctx.write_block(&mut live, &coeffs, luma, scan, Some(false), false);
                    assert_eq!(counter.range(), live.range());
                    assert_eq!(counter.count_checkpoint(), ref_counter.count_checkpoint());
                    // Second reference pass verifies every adapted context matches bit-for-bit.
                    ref_write_block(&mut counted_ctx, &mut counter, &coeffs, luma, scan, Some(false));
                    ref_write_block(&mut ref_ctx, &mut ref_counter, &coeffs, luma, scan, Some(false));
                    assert_eq!(counter.count_checkpoint(), ref_counter.count_checkpoint());
                }
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}
