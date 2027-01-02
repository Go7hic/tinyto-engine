use super::ScalingList;

type Levels<const N: usize> = [[i32; N]; N];

#[inline(always)]
pub(super) fn enabled(staged: bool) -> bool {
    let mode = crate::preset::hot_tuning().joint_project_mode();
    mode == 2 || mode == 1 && staged
}

#[cfg(all(r355_reference_motion, test))]
pub(super) fn discard_identical_weaker<const N: usize>(variants: &mut [Option<Box<Levels<N>>>; 2]) {
    if !crate::preset::hot_tuning().project_dedup() {
        return;
    }
    if let [Some(first), Some(second)] = variants {
        if first.as_flattened() == second.as_flattened() {
            variants[1] = None;
        }
    }
}

trait TransformCoeff: Copy {
    fn abs_i64(self) -> i64;
}

impl TransformCoeff for i64 {
    #[inline(always)]
    fn abs_i64(self) -> i64 {
        self.abs()
    }
}

impl TransformCoeff for i32 {
    #[inline(always)]
    fn abs_i64(self) -> i64 {
        i64::from(self).abs()
    }
}

/// Evaluate two strengths against the same unmodified quantized levels,
/// writing any pruned matrices directly into caller-owned stack slots (`c0`, `c1`)
/// with zero heap allocations.
#[inline(always)]
fn project_with_dirty_dedup_into_inner<T: TransformCoeff, const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[T; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
    dedup: bool,
    c0: &mut super::VariantSlot<N>,
    c1: &mut super::VariantSlot<N>,
) -> [u64; 2] {
    debug_assert!(matches!(N, 8 | 16 | 32) && ac >= 2 && group >= 2);
    c0.clear();
    c1.clear();
    let mut dirty = [0u64; 2];
    let mut synced_with_0 = STAGED && dedup;
    let group_price = (step.pow(2) as u64 >> 8) as i64;
    let factors = scaling.factors();
    let scale_div = (N / 8).max(1);
    let step_div16 = (step >= 0 && (step & 15) == 0).then_some(step >> 4);
    let ac_half = ac / 2;
    let group_half = group / 2;
    let quantizer_for = |factor: u8| {
        step_div16.map_or_else(
            || step * i64::from(factor) / 16,
            |unit| unit * i64::from(factor),
        )
    };
    let flat_params = factors.is_none().then(|| {
        let u = (step.pow(2) as u64 >> 9) as i64;
        (step, u * ac, u * ac_half)
    });
    for gy in (0..N).step_by(4) {
        // Both pruning strengths leave an empty 4x4 group untouched.
        let occupied = active_rows.map_or(u32::MAX, |rows| {
            rows[gy] | rows[gy + 1] | rows[gy + 2] | rows[gy + 3]
        });
        if occupied == 0 {
            continue;
        }
        for gx in (0..N).step_by(4) {
            if (occupied >> gx) & 15 == 0 {
                continue;
            }
            let group_params = if let Some(p) = flat_params {
                Some(p)
            } else if N == 32 {
                let f = factors.unwrap()[gy >> 2][gx >> 2];
                let q = quantizer_for(f);
                let u = (q.pow(2) as u64 >> 9) as i64;
                Some((q, u * ac, u * ac_half))
            } else {
                None
            };
            let high_group = gx + gy >= 8;
            let mut keep_bits = [0i64; 2];
            let mut keep_savings = [0i64; 2];
            let mut removals = [0u16; 2];
            let mut group_active = 0u16;
            for y in gy..gy + 4 {
                let mut active = active_rows.map_or(0b1111, |rows| (rows[y] >> gx) & 0b1111);
                while active != 0 {
                    let column = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let x = gx + column;
                    let level = i64::from(baseline[y][x].unsigned_abs());
                    if level == 0 || x + y == 0 {
                        continue;
                    }
                    let bit = 1u16 << ((y - gy) * 4 + column);
                    group_active |= bit;
                    let magnitude = transformed[y][x].abs_i64();
                    let (quantizer, u_ac, u_ac_half) = match group_params {
                        Some(p) => p,
                        None => {
                            let f = factors.unwrap()[y / scale_div][x / scale_div];
                            let q = quantizer_for(f);
                            let u = (q.pow(2) as u64 >> 9) as i64;
                            (q, u * ac, u * ac_half)
                        }
                    };
                    let q_level = level * quantizer;
                    let saving = q_level * (2 * magnitude - q_level);
                    let bits = 2 + i64::from(level.ilog2());
                    let weight = if high_group {
                        3
                    } else {
                        match x + y {
                            0..=2 => 1,
                            3..=5 => 2,
                            _ => 3,
                        }
                    };
                    if STAGED {
                        if saving <= u_ac_half * bits * weight {
                            removals[0] |= bit;
                            removals[1] |= bit;
                            continue;
                        }
                        keep_bits[1] += bits;
                        keep_savings[1] += saving;
                    }
                    if saving <= u_ac * bits * weight {
                        removals[0] |= bit;
                    } else {
                        keep_bits[0] += bits;
                        keep_savings[0] += saving;
                    }
                }
            }
            let group_bit = 1u64 << ((gy / 4) * (N / 4) + (gx / 4));
            let clear0 = gx + gy != 0
                && keep_bits[0] != 0
                && keep_savings[0] <= group_price * group * (keep_bits[0] + 3);
            let apply_group = |slot: &mut super::VariantSlot<N>, clear: bool, rem: u16| -> bool {
                if clear {
                    let levels = slot.get_or_init_from(baseline);
                    for row in &mut levels[gy..gy + 4] {
                        row[gx..gx + 4].fill(0);
                    }
                    true
                } else if rem != 0 {
                    let levels = slot.get_or_init_from(baseline);
                    let mut positions = rem;
                    while positions != 0 {
                        let index = positions.trailing_zeros() as usize;
                        positions &= positions - 1;
                        levels[gy + index / 4][gx + index % 4] = 0;
                    }
                    true
                } else {
                    false
                }
            };
            if !STAGED {
                if apply_group(c0, clear0, removals[0]) {
                    dirty[0] |= group_bit;
                }
            } else {
                let clear1 = gx + gy != 0
                    && keep_bits[1] != 0
                    && keep_savings[1] <= group_price * group_half * (keep_bits[1] + 3);
                let eff0 = if clear0 { group_active } else { removals[0] };
                let eff1 = if clear1 { group_active } else { removals[1] };
                if synced_with_0 {
                    if eff0 == eff1 {
                        if apply_group(c0, clear0, removals[0]) {
                            dirty[0] |= group_bit;
                            dirty[1] |= group_bit;
                        }
                    } else {
                        if dirty[1] != 0 {
                            if let Some(strong) = c0.as_ref() {
                                c1.get_or_init_from(strong);
                            }
                        }
                        synced_with_0 = false;
                        if apply_group(c0, clear0, removals[0]) {
                            dirty[0] |= group_bit;
                        }
                        if apply_group(c1, clear1, removals[1]) {
                            dirty[1] |= group_bit;
                        }
                    }
                } else {
                    if apply_group(c0, clear0, removals[0]) {
                        dirty[0] |= group_bit;
                    }
                    if apply_group(c1, clear1, removals[1]) {
                        dirty[1] |= group_bit;
                    }
                }
            }
        }
    }
    dirty
}

pub(super) fn project_with_dirty_dedup_into<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i64; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
    dedup: bool,
    c0: &mut super::VariantSlot<N>,
    c1: &mut super::VariantSlot<N>,
) -> [u64; 2] {
    project_with_dirty_dedup_into_inner::<i64, N, STAGED>(
        baseline,
        transformed,
        step,
        scaling,
        active_rows,
        ac,
        group,
        dedup,
        c0,
        c1,
    )
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_feature = "neon", r222_forward_neon)),
    allow(dead_code)
)]
pub(super) fn project_with_dirty_dedup_i32_into<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i32; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
    dedup: bool,
    c0: &mut super::VariantSlot<N>,
    c1: &mut super::VariantSlot<N>,
) -> [u64; 2] {
    project_with_dirty_dedup_into_inner::<i32, N, STAGED>(
        baseline,
        transformed,
        step,
        scaling,
        active_rows,
        ac,
        group,
        dedup,
        c0,
        c1,
    )
}

#[cfg(test)]
pub(super) fn project_with_dirty_dedup<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i64; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
    dedup: bool,
) -> ([Option<Box<Levels<N>>>; 2], [u64; 2]) {
    let mut c0 = super::VariantSlot::empty();
    let mut c1 = super::VariantSlot::empty();
    let dirty = project_with_dirty_dedup_into::<N, STAGED>(
        baseline,
        transformed,
        step,
        scaling,
        active_rows,
        ac,
        group,
        dedup,
        &mut c0,
        &mut c1,
    );
    ([c0.to_box(), c1.to_box()], dirty)
}

#[cfg(test)]
pub(super) fn project_with_dirty_dedup_i32<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i32; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
    dedup: bool,
) -> ([Option<Box<Levels<N>>>; 2], [u64; 2]) {
    let mut c0 = super::VariantSlot::empty();
    let mut c1 = super::VariantSlot::empty();
    let dirty = project_with_dirty_dedup_i32_into::<N, STAGED>(
        baseline,
        transformed,
        step,
        scaling,
        active_rows,
        ac,
        group,
        dedup,
        &mut c0,
        &mut c1,
    );
    ([c0.to_box(), c1.to_box()], dirty)
}

#[cfg(test)]
pub(super) fn project_with_dirty<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i64; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
) -> ([Option<Box<Levels<N>>>; 2], [u64; 2]) {
    project_with_dirty_dedup::<N, STAGED>(
        baseline,
        transformed,
        step,
        scaling,
        active_rows,
        ac,
        group,
        false,
    )
}

#[cfg(test)]
pub(super) fn project<const N: usize, const STAGED: bool>(
    baseline: &Levels<N>,
    transformed: &[[i64; N]; N],
    step: i64,
    scaling: ScalingList,
    active_rows: Option<&[u32; N]>,
    ac: i64,
    group: i64,
) -> [Option<Box<Levels<N>>>; 2] {
    project_with_dirty::<N, STAGED>(baseline, transformed, step, scaling, active_rows, ac, group).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn separate<const N: usize>(
        baseline: &Levels<N>,
        transformed: &[[i64; N]; N],
        step: i64,
        scaling: ScalingList,
        ac: i64,
        group: i64,
    ) -> Option<Box<Levels<N>>> {
        let mut levels = *baseline;
        let cost = |x: usize, y: usize, level: i32| {
            let quantizer = step * i64::from(scaling.factor::<N>(x, y)) / 16;
            let v = transformed[y][x];
            let delta = v - i64::from(level) * quantizer;
            let bits = 2 + i64::from(level.unsigned_abs().ilog2());
            (v.pow(2) - delta.pow(2), bits, quantizer)
        };
        for (y, row) in levels.iter_mut().enumerate() {
            for (x, level) in row.iter_mut().enumerate() {
                if *level != 0 && x + y != 0 {
                    let (saving, bits, quantizer) = cost(x, y, *level);
                    let weight = if x + y <= 2 {
                        1
                    } else if x + y <= 5 {
                        2
                    } else {
                        3
                    };
                    if saving <= quantizer.pow(2) / 512 * ac * bits * weight {
                        *level = 0;
                    }
                }
            }
        }
        for (gx, gy) in (0..N / 4)
            .flat_map(|y| (0..N / 4).map(move |x| (4 * x, 4 * y)))
            .skip(1)
        {
            let (mut saving, mut bits) = (0, 0);
            for y in gy..gy + 4 {
                for x in gx..gx + 4 {
                    if levels[y][x] != 0 {
                        let (s, b, _) = cost(x, y, levels[y][x]);
                        saving += s;
                        bits += b;
                    }
                }
            }
            if bits != 0 && saving <= step.pow(2) / 256 * group * (bits + 3) {
                for row in &mut levels[gy..gy + 4] {
                    row[gx..gx + 4].fill(0);
                }
            }
        }
        (levels != *baseline).then(|| Box::new(levels))
    }

    fn compare<const N: usize>() {
        for scaling in [
            ScalingList::FLAT,
            ScalingList {
                mix: 100,
                intra: false,
            },
            ScalingList {
                mix: 44,
                intra: true,
            },
        ] {
            for strength in [2, 15, 39, 65, 127, 220] {
                for case in 0..31 {
                    let step = 64 * N as i64 * (72 << (case % 8));
                    let levels: Levels<N> = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            let rank = ((167 * x + 31 * y + 13 * case) % 29) as i32;
                            if (x + 5 * y + case) % 7 < case % 7 {
                                0
                            } else {
                                rank - 14
                            }
                        })
                    });
                    let coefficients = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            let q = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                            let level = i64::from(levels[y][x]);
                            let remainder =
                                (i64::from(((79 * x + 23 * y + 7 * case) % 211) as u32) - 150) * q
                                    / 211;
                            level.signum() * (level.abs() * q + remainder)
                        })
                    });
                    let active = levels.map(|row| {
                        row.iter().enumerate().fold(0u32, |mask, (x, &level)| {
                            mask | (u32::from(level != 0) << x)
                        })
                    });
                    for mask in [None, Some(&active)] {
                        assert_eq!(
                            project::<N, false>(
                                &levels,
                                &coefficients,
                                step,
                                scaling,
                                mask,
                                strength,
                                strength + 7
                            ),
                            [
                                separate(
                                    &levels,
                                    &coefficients,
                                    step,
                                    scaling,
                                    strength,
                                    strength + 7
                                ),
                                None,
                            ]
                        );
                        assert_eq!(
                            project::<N, true>(
                                &levels,
                                &coefficients,
                                step,
                                scaling,
                                mask,
                                strength,
                                strength + 7
                            ),
                            [
                                separate(
                                    &levels,
                                    &coefficients,
                                    step,
                                    scaling,
                                    strength,
                                    strength + 7
                                ),
                                separate(
                                    &levels,
                                    &coefficients,
                                    step,
                                    scaling,
                                    strength / 2,
                                    (strength + 7) / 2
                                ),
                            ]
                        );
                        let (mut expected_dedup, expected_dirty) = project_with_dirty::<N, true>(
                            &levels,
                            &coefficients,
                            step,
                            scaling,
                            mask,
                            strength,
                            strength + 7,
                        );
                        let (actual_dedup, actual_dirty) = project_with_dirty_dedup::<N, true>(
                            &levels,
                            &coefficients,
                            step,
                            scaling,
                            mask,
                            strength,
                            strength + 7,
                            true,
                        );
                        if let [Some(first), Some(second)] = &expected_dedup {
                            if first.as_flattened() == second.as_flattened() {
                                expected_dedup[1] = None;
                            }
                        }
                        assert_eq!(actual_dedup, expected_dedup);
                        assert_eq!(actual_dirty[0], expected_dirty[0]);
                        if actual_dedup[1].is_some() {
                            assert_eq!(actual_dirty[1], expected_dirty[1]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn paired_projection_preserves_each_candidate() {
        compare::<8>();
        compare::<16>();
        compare::<32>();
    }

    #[test]
    fn paired_projection_i32_matches_i64_bit_exact() {
        fn check<const N: usize>() {
            for scaling in [
                ScalingList::FLAT,
                ScalingList { mix: 100, intra: false },
                ScalingList { mix: 44, intra: true },
            ] {
                for strength in [2, 15, 39, 127] {
                    for case in 0..16 {
                        let step = 64 * N as i64 * (40 << (case % 6));
                        let levels: Levels<N> = std::array::from_fn(|y| {
                            std::array::from_fn(|x| {
                                let rank = ((167 * x + 31 * y + 13 * case) % 19) as i32;
                                if (x + 5 * y + case) % 7 < case % 7 {
                                    0
                                } else {
                                    rank - 9
                                }
                            })
                        });
                        let coeff_i32: [[i32; N]; N] = std::array::from_fn(|y| {
                            std::array::from_fn(|x| {
                                if case == 0 && x == 1 && y == 1 && levels[y][x] != 0 {
                                    return i32::MIN;
                                }
                                let q = step * i64::from(scaling.factor::<N>(x, y)) / 16;
                                let level = i64::from(levels[y][x]);
                                let remainder =
                                    (i64::from(((79 * x + 23 * y + 7 * case) % 211) as u32) - 150)
                                        * q
                                        / 211;
                                (level.signum() * (level.abs() * q + remainder))
                                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                                    as i32
                            })
                        });
                        let coeff_i64: [[i64; N]; N] = coeff_i32.map(|row| row.map(i64::from));
                        let active = levels.map(|row| {
                            row.iter().enumerate().fold(0u32, |mask, (x, &level)| {
                                mask | (u32::from(level != 0) << x)
                            })
                        });
                        for mask in [None, Some(&active)] {
                            for dedup in [false, true] {
                                assert_eq!(
                                    project_with_dirty_dedup_i32::<N, false>(
                                        &levels, &coeff_i32, step, scaling, mask, strength, strength + 7, dedup,
                                    ),
                                    project_with_dirty_dedup::<N, false>(
                                        &levels, &coeff_i64, step, scaling, mask, strength, strength + 7, dedup,
                                    ),
                                );
                                assert_eq!(
                                    project_with_dirty_dedup_i32::<N, true>(
                                        &levels, &coeff_i32, step, scaling, mask, strength, strength + 7, dedup,
                                    ),
                                    project_with_dirty_dedup::<N, true>(
                                        &levels, &coeff_i64, step, scaling, mask, strength, strength + 7, dedup,
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        check::<8>();
        check::<16>();
        check::<32>();
    }
}
