use super::*;

#[derive(Clone, Copy)]
pub(in crate::heic) struct ResidualContexts {
    pub(super) last_x: [Context; 18],
    pub(super) last_y: [Context; 18],
    pub(super) group: [Context; 4],
    pub(super) significant: [Context; 42],
    pub(super) greater_one: [Context; 24],
    pub(super) greater_two: [Context; 6],
    pub(super) hide_signs: bool,
    pub(super) skip: [Context; 2],
}

#[derive(Clone, Copy)]
pub(super) struct CoefficientGroup {
    pub(super) index: usize,
    pub(super) last: Option<usize>,
    pub(super) neighbors: (bool, bool),
    pub(super) luma: bool,
    pub(super) scan: Scan,
}

impl ResidualContexts {
    pub fn new(qp: u8, hide_signs: bool, predicted: bool) -> Self {
        Self::with_init_type(qp, hide_signs, usize::from(predicted))
    }

    pub fn with_init_type(qp: u8, hide_signs: bool, index: usize) -> Self {
        let init = |value| Context::new(value, qp);
        Self {
            last_x: LAST[index].map(init),
            last_y: LAST[index].map(init),
            group: if index == 0 { [91, 171, 134, 141] } else { [121, 140, 61, 154] }.map(init),
            significant: SIGNIFICANT[index].map(init),
            greater_one: GREATER_ONE[index].map(init),
            greater_two: [
                [138, 153, 136, 167, 152, 152],
                [107, 167, 91, 122, 107, 167],
                [107, 167, 91, 107, 107, 167],
            ][index]
                .map(init),
            hide_signs,
            skip: [init(139); 2],
        }
    }

    pub fn blend_confidence(self, live: Self, percent: u8) -> Self {
        fn blend<const N: usize>(cold: [Context; N], live: [Context; N], percent: u8) -> [Context; N] {
            std::array::from_fn(|i| cold[i].blend_confidence(live[i], percent))
        }
        Self {
            last_x: blend(self.last_x, live.last_x, percent),
            last_y: blend(self.last_y, live.last_y, percent),
            group: blend(self.group, live.group, percent),
            significant: blend(self.significant, live.significant, percent),
            greater_one: blend(self.greater_one, live.greater_one, percent),
            greater_two: blend(self.greater_two, live.greater_two, percent),
            hide_signs: self.hide_signs,
            skip: blend(self.skip, live.skip, percent),
        }
    }

    pub fn write<const N: usize>(&mut self, cabac: &mut Cabac<'_>, coefficients: [[i32; N]; N]) {
        self.write_block(cabac, &coefficients, N == 16, Scan::Diagonal, None, false);
    }

    pub fn write_block<const N: usize, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        coefficients: &[[i32; N]; N],
        luma: bool,
        scan_order: Scan,
        skip: Option<bool>,
        only_dc: bool,
    ) {
        self.write_block_with_prefix(cabac, coefficients, luma, scan_order, skip, only_dc, None, None);
    }

    pub fn write_block_with_prefix<const N: usize, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        coefficients: &[[i32; N]; N],
        luma: bool,
        scan_order: Scan,
        skip: Option<bool>,
        only_dc: bool,
        prefixes: Option<&[u32]>,
        known_groups: Option<std::num::NonZeroU64>,
    ) {
        if cfg!(r325_direct_dc) && COUNT && only_dc {
            let magnitude = coefficients[0][0].unsigned_abs();
            if magnitude != 0 {
                if let Some(prefixes) = prefixes {
                    cabac.resume_count(prefixes[0]);
                } else {
                    self.write_prefix::<N, COUNT>(cabac, luma, skip, [0, 0]);
                }
                self.count_single_level(cabac, magnitude, 0, luma);
            }
            return;
        }
        let groups = N / 4;
        let order = scan_order.groups(groups);
        let points = scan_order.points();
        let block_and_mask = |gx: usize, gy: usize| {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r190_group_scan))]
            {
                scan_coefficient_group_with_mask(coefficients, 4 * gx, 4 * gy, scan_order)
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r190_group_scan)))]
            {
                let scanned = points.map(|(x, y)| coefficients[4 * gy + y][4 * gx + x]);
                (scanned, scan_mask(&scanned))
            }
        };
        let group_presence = (cfg!(r286_group_bitmap) && N >= 8 && !only_dc)
            .then(|| known_groups.map_or_else(|| coefficient_group_bitmap(coefficients), |mask| mask.get()));
        if group_presence == Some(0) {
            return;
        }
        let bitmap_has_group = |bits, x, y| bits & (1u64 << (y * groups + x)) != 0;
        let significant = |(x, y): (usize, usize)| match group_presence {
            Some(bits) => bitmap_has_group(bits, x, y),
            None => group_nonzero(coefficients, 4 * x, 4 * y),
        };
        let last_group = if only_dc || (COUNT && N == 4) || group_presence == Some(1) {
            Some(0)
        } else if let Some(bits) = group_presence {
            Some(if N == 8 {
                last_8x8_group(bits, scan_order)
            } else {
                last_diagonal_group::<N>(bits)
            })
        } else {
            order.iter().rposition(|&point| significant(point))
        };
        let Some(last_group) = last_group else {
            return;
        };
        let (gx, gy) = order[last_group];
        let (final_scan, final_mask) = block_and_mask(gx, gy);
        if final_mask == 0 { return; }
        let last_scan = usize::from(15 - final_mask.leading_zeros() as u16);
        let (x, y) = points[last_scan];
        let (x, y) = (4 * gx + x, 4 * gy + y);
        let (x, y) = if scan_order == Scan::Vertical {
            (y, x)
        } else {
            (x, y)
        };
        if let Some(prefixes) = prefixes {
            cabac.resume_count(prefixes[y * N + x]);
        } else {
            self.write_prefix::<N, COUNT>(cabac, luma, skip, [x, y]);
        }
        if cfg!(r286_single_dc) && COUNT && last_group == 0 && final_mask == 1 {
            // With only the DC coefficient, its significance and group are inferred.
            self.count_single_level(cabac, final_scan[0].unsigned_abs(), 0, luma);
            return;
        }
        #[cfg(all(r286_counted_bin, r269_packed_cabac, r144_count_levels))]
        if COUNT {
            let mut ctr = cabac.begin_count();
            let mut coded_bits = 0u64;
            let mut greater_context = 1usize;
            let mut next = last_group + 1;
            let group_base = usize::from(!luma) * 2;
            while next != 0 {
                let index = next - 1;
                #[cfg(all(r325_group_runs, r274_group_zero_runs))]
                if let Some(bits) = group_presence
                    && N >= 16
                    && index >= 4
                    && index != last_group
                    && bits & const { empty_group_windows(N / 4) }[index] == 0
                {
                    // Group zero and the last group have implicit flags. A
                    // window covers only interior groups with no right or
                    // lower significant neighbour, so all use one context.
                    let mut p = self.group[group_base].raw();
                    ctr.zero4_raw(&mut p);
                    next -= 4;
                    while next >= 5
                        && bits & const { empty_group_windows(N / 4) }[next - 1] == 0
                    {
                        ctr.zero4_raw(&mut p);
                        next -= 4;
                    }
                    self.group[group_base].set_raw(p);
                    continue;
                }
                next = index;
                let (gx, gy) = order[index];
                // Both neighbours precede the current group in reverse scan order.
                let presence = group_presence.unwrap_or(coded_bits);
                let right = gx + 1 < groups && bitmap_has_group(presence, gx + 1, gy);
                let below = gy + 1 < groups && bitmap_has_group(presence, gx, gy + 1);
                if cfg!(r149_sparse_cabac) && N >= 8 && index != 0 && index != last_group
                    && !significant((gx, gy))
                {
                    let context = group_base + usize::from(right || below);
                    ctr.zero1(&mut self.group[context]);
                    continue;
                }
                let (scan, mask) = if index == last_group {
                    (final_scan, final_mask)
                } else {
                    block_and_mask(gx, gy)
                };
                let group = CoefficientGroup {
                    index,
                    last: (index == last_group).then_some(last_scan),
                    neighbors: (right, below),
                    luma,
                    scan: scan_order,
                };
                let (next_greater, active) =
                    self.write_group_counted_state::<N>(&mut ctr, &scan, mask, group, greater_context);
                greater_context = next_greater;
                if group_presence.is_none() && active {
                    coded_bits |= 1u64 << (gy * groups + gx);
                }
            }
            cabac.end_count(ctr);
            return;
        }
        let mut coded = [[false; 8]; 8];
        let mut greater_context = 1usize;
        let mut next = last_group + 1;
        while next != 0 {
            let index = next - 1;
            #[cfg(all(r325_group_runs, r274_group_zero_runs))]
            if COUNT && N >= 16 && index >= 4 && index != last_group
                && group_presence.is_some_and(|bits| bits & const { empty_group_windows(N / 4) }[index] == 0)
            {
                // Group zero and the last group have implicit flags. A
                // window covers only interior groups with no right or
                // lower significant neighbour, so all use one context.
                cabac.count_zero4(&mut self.group[usize::from(!luma) * 2]);
                next -= 4;
                continue;
            }
            next = index;
            let (gx, gy) = order[index];
            // Both neighbours precede the current group in reverse scan order.
            let coded_group = |x, y| match group_presence {
                Some(bits) => bitmap_has_group(bits, x, y),
                None => coded[y][x],
            };
            let right = gx + 1 < groups && coded_group(gx + 1, gy);
            let below = gy + 1 < groups && coded_group(gx, gy + 1);
            if cfg!(r149_sparse_cabac) && N >= 8 && index != 0 && index != last_group
                && !significant((gx, gy))
            {
                let context = usize::from(!luma) * 2 + usize::from(right || below);
                cabac.bin(&mut self.group[context], false);
                continue;
            }
            let (scan, mask) = if index == last_group {
                (final_scan, final_mask)
            } else {
                block_and_mask(gx, gy)
            };
            let group = CoefficientGroup {
                index,
                last: (index == last_group).then_some(last_scan),
                neighbors: (right, below),
                luma,
                scan: scan_order,
            };
            let (next_greater, active) =
                self.write_group::<N, COUNT>(cabac, &scan, mask, group, greater_context);
            greater_context = next_greater;
            if group_presence.is_none() {
                coded[gy][gx] = active;
            }
        }
    }

    #[inline]
    pub(super) fn write_group<const N: usize, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        scan: &[i32; 16],
        mask: u16,
        group: CoefficientGroup,
        mut greater_context: usize,
    ) -> (usize, bool) {
        #[cfg(all(r286_counted_bin, r269_packed_cabac))]
        if COUNT {
            return self.write_group_counted::<N, COUNT>(cabac, scan, mask, group, greater_context);
        }
        let CoefficientGroup { index, last, neighbors: (right, below), luma, scan: scan_order } = group;
        let inferred = last.is_some() || index == 0;
        let active = inferred || mask != 0;
        if !inferred {
            let context = usize::from(!luma) * 2 + usize::from(right || below);
            cabac.bin(&mut self.group[context], active);
        }
        if !active {
            return (greater_context, false);
        }
        let end = last.unwrap_or(16);
        let row = significance_row(luma, scan_order, index == 0, (right, below));
        let significant = &const { significance_context_table(N) }[row];
        let start = usize::from(!inferred && mask & !1 == 0);
        debug_assert!(start == 0 || scan[0] != 0);
        #[cfg(r274_group_zero_runs)]
        let zero_runs = if COUNT && N >= 8 {
            let occupied = mask | (mask << 1) | (mask << 2) | (mask << 3);
            (const { significance_zero_runs(N) })[row] & !occupied & (u16::MAX << (start + 3))
        } else {
            0
        };
        let mut next = end;
        while next > start {
            let position = next - 1;
            let context = &mut self.significant[usize::from(significant[position])];
            #[cfg(r274_group_zero_runs)]
            if COUNT && zero_runs & (1 << position) != 0 {
                cabac.count_zero4(context);
                next -= 4;
                continue;
            }
            let nonzero = mask & (1 << position) != 0;
            cabac.bin(context, nonzero);
            next -= 1;
        }
        let set = 2 * usize::from(luma && index != 0) + usize::from(greater_context == 0);
        if mask != 0 {
            let hidden = self.hide_signs && 15 - mask.leading_zeros() - mask.trailing_zeros() >= 4;
            if COUNT && cfg!(r144_count_levels) {
                greater_context = self.count_levels(cabac, scan, mask, set, luma, hidden);
                return (greater_context, active);
            }
            let mut remaining = mask;
            let levels = std::iter::from_fn(move || {
                if remaining == 0 { return None; }
                let position = 15 - remaining.leading_zeros();
                remaining ^= 1 << position;
                Some(scan[position as usize])
            });
            greater_context = self.levels(cabac, levels, set, luma, hidden, mask.count_ones());
        }
        (greater_context, active)
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn write_group_counted_sig<const N: usize>(
        &mut self,
        ctr: &mut CountState,
        mask: u16,
        group: CoefficientGroup,
    ) -> bool {
        let CoefficientGroup { index, last, neighbors: (right, below), luma, scan: scan_order } = group;
        let inferred = last.is_some() || index == 0;
        if !inferred {
            let context = usize::from(!luma) * 2 + usize::from(right || below);
            if mask == 0 {
                ctr.zero1(&mut self.group[context]);
                return false;
            }
            ctr.one1(&mut self.group[context]);
        }
        let end = last.unwrap_or(16).min(16);
        let start = usize::from(!inferred && mask & !1 == 0);
        if N >= 8 {
            let plane_offset = if luma { 0 } else { 27 };
            let base_offset = if luma {
                let base = if N > 8 {
                    21
                } else if scan_order == Scan::Diagonal {
                    9
                } else {
                    15
                };
                base + 3 * usize::from(index != 0)
            } else if N == 8 {
                36
            } else {
                39
            };
            if right && below {
                let lo_main = start.max(usize::from(index == 0));
                count_same_ctx_run(ctr, &mut self.significant[base_offset + 2], mask, lo_main, end);
                if index == 0 && start == 0 && end > 0 {
                    ctr.bin(&mut self.significant[plane_offset], mask & 1 != 0);
                }
            } else if scan_order == Scan::Diagonal {
                match (right, below) {
                    (false, false) => {
                        if end > 6 {
                            count_same_ctx_run(
                                ctr,
                                &mut self.significant[base_offset],
                                mask,
                                start.max(6),
                                end,
                            );
                        }
                        let mid_hi = end.min(6);
                        let mid_lo = start.max(1);
                        if mid_hi > mid_lo {
                            count_same_ctx_run(
                                ctr,
                                &mut self.significant[base_offset + 1],
                                mask,
                                mid_lo,
                                mid_hi,
                            );
                        }
                        if start == 0 && end > 0 {
                            let dc_ctx = if index == 0 { plane_offset } else { base_offset + 2 };
                            ctr.bin(&mut self.significant[dc_ctx], mask & 1 != 0);
                        }
                    }
                    (false, true) => {
                        const FT_DIAG_LOCAL: u32 = diagonal_local_map(false, true);
                        if end > 11 {
                            count_same_ctx_run(
                                ctr,
                                &mut self.significant[base_offset],
                                mask,
                                start.max(11),
                                end,
                            );
                        }
                        let lo_main = start.max(usize::from(index == 0));
                        let rem_hi = end.min(11);
                        if rem_hi > lo_main {
                            count_mapped3_run(
                                ctr,
                                &mut self.significant[base_offset..base_offset + 3],
                                FT_DIAG_LOCAL,
                                mask,
                                lo_main,
                                rem_hi,
                            );
                        }
                        if index == 0 && start == 0 && end > 0 {
                            ctr.bin(&mut self.significant[plane_offset], mask & 1 != 0);
                        }
                    }
                    (true, false) => {
                        const TF_DIAG_LOCAL: u32 = diagonal_local_map(true, false);
                        let lo_main = start.max(usize::from(index == 0));
                        if end > lo_main {
                            count_mapped3_run(
                                ctr,
                                &mut self.significant[base_offset..base_offset + 3],
                                TF_DIAG_LOCAL,
                                mask,
                                lo_main,
                                end,
                            );
                        }
                        if index == 0 && start == 0 && end > 0 {
                            ctr.bin(&mut self.significant[plane_offset], mask & 1 != 0);
                        }
                    }
                    (true, true) => unreachable!(),
                }
            } else if (scan_order == Scan::Horizontal && right && !below)
                || (scan_order == Scan::Vertical && !right && below)
            {
                if end > 8 {
                    count_same_ctx_run(
                        ctr,
                        &mut self.significant[base_offset],
                        mask,
                        start.max(8),
                        end,
                    );
                }
                let mid_hi = end.min(8);
                let mid_lo = start.max(4);
                if mid_hi > mid_lo {
                    count_same_ctx_run(
                        ctr,
                        &mut self.significant[base_offset + 1],
                        mask,
                        mid_lo,
                        mid_hi,
                    );
                }
                let low_hi = end.min(4);
                let low_lo = start.max(usize::from(index == 0));
                if low_hi > low_lo {
                    count_same_ctx_run(
                        ctr,
                        &mut self.significant[base_offset + 2],
                        mask,
                        low_lo,
                        low_hi,
                    );
                }
                if index == 0 && start == 0 && end > 0 {
                    ctr.bin(&mut self.significant[plane_offset], mask & 1 != 0);
                }
            } else {
                let row = significance_row(luma, scan_order, index == 0, (right, below));
                let significant = &const { significance_context_table(N) }[row];
                #[cfg(r274_group_zero_runs)]
                let zero_runs = {
                    let occupied = mask | (mask << 1) | (mask << 2) | (mask << 3);
                    (const { significance_zero_runs(N) })[row] & !occupied & (u16::MAX << (start + 3))
                };
                let mut next = end;
                while next > start {
                    let position = next - 1;
                    let ctx_idx = usize::from(significant[position & 15]);
                    debug_assert!(ctx_idx < 42);
                    // SAFETY: significance_context_table only produces indices in 0..42.
                    let context = unsafe { self.significant.get_unchecked_mut(ctx_idx) };
                    #[cfg(r274_group_zero_runs)]
                    if zero_runs & (1 << position) != 0 {
                        let mut prob = context.raw();
                        ctr.zero4_raw(&mut prob);
                        context.set_raw(prob);
                        next -= 4;
                        continue;
                    }
                    ctr.bin(context, (mask >> position) & 1 != 0);
                    next -= 1;
                }
            }
        } else {
            let row = significance_row(luma, scan_order, index == 0, (right, below));
            let significant = &const { significance_context_table(N) }[row];
            let mut next = end;
            while next > start {
                let position = next - 1;
                let ctx_idx = usize::from(significant[position & 15]);
                debug_assert!(ctx_idx < 42);
                // SAFETY: significance_context_table only produces indices in 0..42.
                let context = unsafe { self.significant.get_unchecked_mut(ctx_idx) };
                ctr.bin(context, (mask >> position) & 1 != 0);
                next -= 1;
            }
        }
        true
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac, r144_count_levels))]
    #[inline(always)]
    pub(super) fn write_group_counted_state<const N: usize>(
        &mut self,
        ctr: &mut CountState,
        scan: &[i32; 16],
        mask: u16,
        group: CoefficientGroup,
        mut greater_context: usize,
    ) -> (usize, bool) {
        if !self.write_group_counted_sig::<N>(ctr, mask, group) {
            return (greater_context, false);
        }
        let set = 2 * usize::from(group.luma && group.index != 0) + usize::from(greater_context == 0);
        if mask != 0 {
            if cfg!(r271_single_level_count) && mask.is_power_of_two() {
                let magnitude = scan[(mask.trailing_zeros() as usize) & 15].unsigned_abs();
                greater_context = self.count_single_level_counted(ctr, magnitude, set, group.luma);
            } else {
                let hidden =
                    self.hide_signs && 15 - mask.leading_zeros() - mask.trailing_zeros() >= 4;
                greater_context =
                    self.count_levels_counted(ctr, scan, mask, set, group.luma, hidden);
            }
        }
        (greater_context, true)
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn write_group_counted<const N: usize, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        scan: &[i32; 16],
        mask: u16,
        group: CoefficientGroup,
        greater_context: usize,
    ) -> (usize, bool) {
        let mut ctr = cabac.begin_count();
        #[cfg(r144_count_levels)]
        {
            let result =
                self.write_group_counted_state::<N>(&mut ctr, scan, mask, group, greater_context);
            cabac.end_count(ctr);
            result
        }
        #[cfg(not(r144_count_levels))]
        {
            let mut greater_context = greater_context;
            if !self.write_group_counted_sig::<N>(&mut ctr, mask, group) {
                cabac.end_count(ctr);
                return (greater_context, false);
            }
            cabac.end_count(ctr);
            let set =
                2 * usize::from(group.luma && group.index != 0) + usize::from(greater_context == 0);
            if mask != 0 {
                let hidden =
                    self.hide_signs && 15 - mask.leading_zeros() - mask.trailing_zeros() >= 4;
                let mut remaining = mask;
                let levels = std::iter::from_fn(move || {
                    if remaining == 0 {
                        return None;
                    }
                    let position = 15 - remaining.leading_zeros();
                    remaining ^= 1 << position;
                    Some(scan[position as usize])
                });
                greater_context =
                    self.levels(cabac, levels, set, group.luma, hidden, mask.count_ones());
            }
            (greater_context, true)
        }
    }

    pub(super) fn count_levels<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        scan: &[i32; 16],
        mut mask: u16,
        set: usize,
        luma: bool,
        hidden: bool,
    ) -> usize {
        #[cfg(all(r286_counted_bin, r269_packed_cabac))]
        if COUNT {
            let mut ctr = cabac.begin_count();
            let ctx = self.count_levels_counted(&mut ctr, scan, mask, set, luma, hidden);
            cabac.end_count(ctr);
            return ctx;
        }
        if cfg!(r271_single_level_count) && mask.is_power_of_two() {
            debug_assert!(!hidden);
            let magnitude = scan[mask.trailing_zeros() as usize].unsigned_abs();
            return self.count_single_level(cabac, magnitude, set, luma);
        }
        let offset = 4 * set + if luma { 0 } else { 16 };
        let count = mask.count_ones();
        // Fast path when every nonzero coefficient in the 4x4 group has |level| == 1:
        // no greater_two, no Rice remainders, deterministic greater_one context walk 1->2->3...
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let all_unit = count >= 2 && unsafe {
            use std::arch::aarch64::*;
            let p = scan.as_ptr();
            let m0 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p)));
            let m1 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(4))));
            let m2 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(8))));
            let m3 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(12))));
            let mx = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
            vmaxvq_u32(mx) <= 1
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let all_unit = false;
        if all_unit {
            let g1_bins = count.min(8);
            // count >= 2 here because single-level masks returned above.
            cabac.bin(&mut self.greater_one[offset + 1], false);
            cabac.bin(&mut self.greater_one[offset + 2], false);
            let mut tail = g1_bins - 2;
            #[cfg(r274_group_zero_runs)]
            if tail >= 4 {
                cabac.count_zero4(&mut self.greater_one[offset + 3]);
                tail -= 4;
            }
            for _ in 0..tail {
                cabac.bin(&mut self.greater_one[offset + 3], false);
            }
            cabac.count_bypass(count - u32::from(hidden) + count.saturating_sub(8));
            return 3;
        }
        let mut bits = count - u32::from(hidden);
        let mut context = 1usize;
        let mut first_larger = None;
        let mut rice = 0;
        for _ in 0..count.min(8) {
            let position = 15 - mask.leading_zeros();
            mask ^= 1 << position;
            let magnitude = scan[position as usize].unsigned_abs();
            let larger = magnitude > 1;
            cabac.bin(&mut self.greater_one[offset + context], larger);
            if !larger {
                if context != 0 {
                    context = (context + 1).min(3);
                }
                continue;
            }
            let threshold = if context != 0 {
                first_larger = Some(magnitude > 2);
                context = 0;
                3
            } else {
                2
            };
            if magnitude >= threshold {
                bits += remaining_bit_count(magnitude - threshold, rice);
                rice = (rice + u32::from(magnitude > 3 << rice)).min(4);
            }
        }
        while mask != 0 {
            let position = 15 - mask.leading_zeros();
            mask ^= 1 << position;
            let magnitude = scan[position as usize].unsigned_abs();
            bits += remaining_bit_count(magnitude - 1, rice);
            rice = (rice + u32::from(magnitude > 3 << rice)).min(4);
        }
        if let Some(larger) = first_larger {
            cabac.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], larger);
        }
        // The signs and Rice remainders are bypass bins. Their counts can
        // accumulate during the greater-one pass without changing CABAC state.
        cabac.count_bypass(bits);
        context
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline]
    pub(super) fn count_levels_counted(
        &mut self,
        ctr: &mut CountState,
        scan: &[i32; 16],
        mut mask: u16,
        set: usize,
        luma: bool,
        hidden: bool,
    ) -> usize {
        if cfg!(r271_single_level_count) && mask.is_power_of_two() {
            debug_assert!(!hidden);
            let magnitude = scan[(mask.trailing_zeros() as usize) & 15].unsigned_abs();
            return self.count_single_level_counted(ctr, magnitude, set, luma);
        }
        let offset = 4 * set + if luma { 0 } else { 16 };
        let count = mask.count_ones();
        if count == 2 {
            let p0 = (15 - mask.leading_zeros()) as usize;
            let p1 = mask.trailing_zeros() as usize;
            let m0 = scan[p0 & 15].unsigned_abs();
            let m1 = scan[p1 & 15].unsigned_abs();
            let g1 = &mut self.greater_one[offset..offset + 4];
            if (m0 | m1) == 1 {
                ctr.zero1(&mut g1[1]);
                ctr.zero1(&mut g1[2]);
                ctr.add_bypass(2 - u32::from(hidden));
                return 3;
            }
            let mut bits = 2 - u32::from(hidden);
            if m0 == 1 {
                ctr.zero1(&mut g1[1]);
                ctr.one1(&mut g1[2]);
                let gt2 = m1 > 2;
                ctr.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], gt2);
                if gt2 {
                    bits += remaining_bit_count(m1 - 3, 0);
                }
                ctr.add_bypass(bits);
                return 0;
            }
            ctr.one1(&mut g1[1]);
            let gt1_second = m1 > 1;
            if gt1_second {
                ctr.one1(&mut g1[0]);
            } else {
                ctr.zero1(&mut g1[0]);
            }
            let gt2 = m0 > 2;
            ctr.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], gt2);
            let mut rice = 0u32;
            if gt2 {
                bits += remaining_bit_count(m0 - 3, 0);
                rice = u32::from(m0 > 3);
            }
            if gt1_second {
                bits += remaining_bit_count(m1 - 2, rice);
            }
            ctr.add_bypass(bits);
            return 0;
        }
        if count == 3 {
            let p0 = (15 - mask.leading_zeros()) as usize;
            let rem_mid = mask ^ (1u16 << p0);
            let p1 = (15 - rem_mid.leading_zeros()) as usize;
            let p2 = mask.trailing_zeros() as usize;
            let m0 = scan[p0 & 15].unsigned_abs();
            let m1 = scan[p1 & 15].unsigned_abs();
            let m2 = scan[p2 & 15].unsigned_abs();
            let g1 = &mut self.greater_one[offset..offset + 4];
            if (m0 | m1 | m2) == 1 {
                ctr.zero1(&mut g1[1]);
                ctr.zero1(&mut g1[2]);
                ctr.zero1(&mut g1[3]);
                ctr.add_bypass(3 - u32::from(hidden));
                return 3;
            }
            let mut bits = 3 - u32::from(hidden);
            let mut ctx = 1usize;
            let mut first_larger = None;
            let mut rice = 0u32;
            for mag in [m0, m1, m2] {
                if mag <= 1 {
                    ctr.zero1(&mut g1[ctx]);
                    if ctx != 0 {
                        ctx = (ctx + 1).min(3);
                    }
                } else {
                    ctr.one1(&mut g1[ctx]);
                    if ctx != 0 {
                        first_larger = Some(mag > 2);
                        ctx = 0;
                        if mag >= 3 {
                            bits += remaining_bit_count(mag - 3, 0);
                            rice = u32::from(mag > 3);
                        }
                    } else {
                        bits += remaining_bit_count(mag - 2, rice);
                        rice = (rice + u32::from(mag > (3 << rice))).min(4);
                    }
                }
            }
            if let Some(larger) = first_larger {
                ctr.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], larger);
            }
            ctr.add_bypass(bits);
            return ctx;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (max_mag, m0, m1, m2, m3) = unsafe {
            use std::arch::aarch64::*;
            let p = scan.as_ptr();
            let m0 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p)));
            let m1 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(4))));
            let m2 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(8))));
            let m3 = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(p.add(12))));
            let mx = vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3));
            (vmaxvq_u32(mx), m0, m1, m2, m3)
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if max_mag <= 1 && count >= 2 {
            let g1 = &mut self.greater_one[offset..offset + 4];
            let g1_bins = count.min(8);
            ctr.zero1(&mut g1[1]);
            ctr.zero1(&mut g1[2]);
            let tail = (g1_bins - 2) as usize;
            if tail != 0 {
                let mut p3 = g1[3].raw();
                ctr.count_zeros_raw(&mut p3, tail);
                g1[3].set_raw(p3);
            }
            ctr.add_bypass(count - u32::from(hidden) + count.saturating_sub(8));
            return 3;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if max_mag == 2 {
            // Every nonzero coefficient has |level| in {1, 2}: greater_two is always
            // false (if coded), rice stays 0, each subsequent |level|==2 in the first 8
            // adds 1 Rice bit, and coeffs 9..count add 1 + (|level|==2) bits each.
            let gt1 = unsafe {
                use std::arch::aarch64::*;
                const BITS: [[u32; 4]; 4] = [
                    [1, 2, 4, 8],
                    [16, 32, 64, 128],
                    [256, 512, 1024, 2048],
                    [4096, 8192, 16384, 32768],
                ];
                let one = vdupq_n_u32(1);
                let lane = |m, i: usize| vandq_u32(vcgtq_u32(m, one), vld1q_u32(BITS[i].as_ptr()));
                vaddvq_u32(vorrq_u32(
                    vorrq_u32(lane(m0, 0), lane(m1, 1)),
                    vorrq_u32(lane(m2, 2), lane(m3, 3)),
                )) as u16
            };
            let mut bits = count - u32::from(hidden);
            let g1 = &mut self.greater_one[offset..offset + 4];
            let mut rem = count.min(8);
            let mut context = 1usize;
            while rem != 0 {
                let pos = 15 - mask.leading_zeros();
                let bit_mask = 1u16 << pos;
                mask ^= bit_mask;
                rem -= 1;
                if gt1 & bit_mask == 0 {
                    ctr.zero1(&mut g1[context]);
                    context = (context + 1).min(3);
                } else {
                    ctr.one1(&mut g1[context]);
                    if rem != 0 {
                        let mut p0 = g1[0].raw();
                        if mask & gt1 == 0 {
                            ctr.count_zeros_raw(&mut p0, rem as usize);
                            g1[0].set_raw(p0);
                            ctr.zero1(&mut self.greater_two[set + if luma { 0 } else { 4 }]);
                            bits += count.saturating_sub(8);
                            ctr.add_bypass(bits);
                            return 0;
                        }
                        while rem != 0 {
                            let pos = 15 - mask.leading_zeros();
                            let bit_mask = 1u16 << pos;
                            mask ^= bit_mask;
                            rem -= 1;
                            let larger = usize::from(gt1 & bit_mask != 0);
                            ctr.bin_raw(&mut p0, larger);
                            bits += larger as u32;
                        }
                        g1[0].set_raw(p0);
                    }
                    ctr.zero1(&mut self.greater_two[set + if luma { 0 } else { 4 }]);
                    bits += mask.count_ones() + (mask & gt1).count_ones();
                    ctr.add_bypass(bits);
                    return 0;
                }
            }
            bits += mask.count_ones() + (mask & gt1).count_ones();
            ctr.add_bypass(bits);
            return context;
        }
        let mut bits = count - u32::from(hidden);
        let g1 = &mut self.greater_one[offset..offset + 4];
        let mut rem = count.min(8);
        let mut context = 1usize;
        let mut first_larger = None;
        let mut rice = 0u32;
        while rem != 0 {
            let pos = (15 - mask.leading_zeros()) as usize;
            mask ^= 1u16 << pos;
            rem -= 1;
            let magnitude = scan[pos & 15].unsigned_abs();
            if magnitude <= 1 {
                ctr.zero1(&mut g1[context]);
                context = (context + 1).min(3);
            } else {
                ctr.one1(&mut g1[context]);
                first_larger = Some(magnitude > 2);
                context = 0;
                if magnitude >= 3 {
                    bits += remaining_bit_count(magnitude - 3, 0);
                    rice = u32::from(magnitude > 3);
                }
                break;
            }
        }
        if rem != 0 {
            let mut p0 = g1[0].raw();
            while rem != 0 {
                let pos = (15 - mask.leading_zeros()) as usize;
                mask ^= 1u16 << pos;
                rem -= 1;
                let magnitude = scan[pos & 15].unsigned_abs();
                let larger = magnitude > 1;
                ctr.bin_raw(&mut p0, usize::from(larger));
                if larger {
                    bits += remaining_bit_count(magnitude - 2, rice);
                    rice = (rice + u32::from(magnitude > (3 << rice))).min(4);
                }
            }
            g1[0].set_raw(p0);
        }
        while mask != 0 {
            let pos = (15 - mask.leading_zeros()) as usize;
            mask ^= 1u16 << pos;
            let magnitude = scan[pos & 15].unsigned_abs();
            bits += remaining_bit_count(magnitude - 1, rice);
            rice = (rice + u32::from(magnitude > (3 << rice))).min(4);
        }
        if let Some(larger) = first_larger {
            ctr.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], larger);
        }
        ctr.add_bypass(bits);
        context
    }

    #[cfg(all(r286_counted_bin, r269_packed_cabac))]
    #[inline(always)]
    pub(super) fn count_single_level_counted(
        &mut self,
        ctr: &mut CountState,
        magnitude: u32,
        set: usize,
        luma: bool,
    ) -> usize {
        let offset = 4 * set + if luma { 0 } else { 16 };
        if magnitude <= 1 {
            ctr.zero1(&mut self.greater_one[offset + 1]);
            ctr.add_bypass(1);
            return 2;
        }
        ctr.one1(&mut self.greater_one[offset + 1]);
        let gt2 = magnitude > 2;
        if gt2 {
            ctr.one1(&mut self.greater_two[set + if luma { 0 } else { 4 }]);
            ctr.add_bypass(1 + remaining_bit_count(magnitude - 3, 0));
        } else {
            ctr.zero1(&mut self.greater_two[set + if luma { 0 } else { 4 }]);
            ctr.add_bypass(1);
        }
        0
    }

    #[inline]
    pub(super) fn count_single_level<const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, magnitude: u32, set: usize, luma: bool,
    ) -> usize {
        #[cfg(all(r286_counted_bin, r269_packed_cabac))]
        if COUNT {
            let mut ctr = cabac.begin_count();
            let ctx = self.count_single_level_counted(&mut ctr, magnitude, set, luma);
            cabac.end_count(ctr);
            return ctx;
        }
        let offset = 4 * set + if luma { 0 } else { 16 };
        let greater_one = magnitude > 1;
        cabac.bin(&mut self.greater_one[offset + 1], greater_one);
        let rice_bins = if greater_one {
            cabac.bin(&mut self.greater_two[set + if luma { 0 } else { 4 }], magnitude > 2);
            if magnitude > 2 { remaining_bit_count(magnitude - 3, 0) } else { 0 }
        } else {
            0
        };
        cabac.count_bypass(1 + rice_bins);
        if greater_one { 0 } else { 2 }
    }

    pub fn write_prefix<const N: usize, const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, luma: bool, skip: Option<bool>, [x, y]: [usize; 2],
    ) {
        if let Some(skip) = skip {
            cabac.bin(&mut self.skip[usize::from(!luma)], skip);
        }
        let log = N.ilog2() as usize;
        let (offset, shift) = if luma {
            (3 * (log - 2) + ((log - 1) >> 2), (log + 1) >> 2)
        } else {
            (15, log - 2)
        };
        let (suffix_x, bits_x) = last_position(cabac, &mut self.last_x, offset, shift, N, x);
        let (suffix_y, bits_y) = last_position(cabac, &mut self.last_y, offset, shift, N, y);
        bypass_bits(cabac, suffix_x, bits_x);
        bypass_bits(cabac, suffix_y, bits_y);
    }

    pub(super) fn levels<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        levels: impl Iterator<Item = i32> + Clone,
        set: usize,
        luma: bool,
        hidden: bool,
        count: u32,
    ) -> usize {
        let mut context = 1usize;
        let mut first_larger = None;
        for (index, level) in levels.clone().take(8).enumerate() {
            let magnitude = level.unsigned_abs();
            let ctx = 4 * set + context + if luma { 0 } else { 16 };
            cabac.bin(&mut self.greater_one[ctx], magnitude > 1);
            if magnitude > 1 {
                first_larger.get_or_insert((index, magnitude > 2));
                context = 0;
            } else if context != 0 {
                context = (context + 1).min(3);
            }
        }
        if let Some((_, larger)) = first_larger {
            cabac.bin(
                &mut self.greater_two[set + if luma { 0 } else { 4 }],
                larger,
            );
        }
        if COUNT {
            cabac.count_bypass(count - u32::from(hidden));
        } else if cfg!(r251_pack_cabac) {
            let written = count - u32::from(hidden);
            let signs = levels.clone().take(written as usize)
                .fold(0usize, |bits, level| (bits << 1) | usize::from(level < 0));
            cabac.bypass_value(signs, written);
        } else {
            let mut signs = levels.clone().peekable();
            while let Some(level) = signs.next() {
                if hidden && signs.peek().is_none() {
                    break;
                }
                cabac.bypass(level < 0);
            }
        }
        let mut rice = 0;
        for (index, level) in levels.enumerate() {
            let magnitude = level.unsigned_abs();
            let threshold = if index >= 8 {
                1
            } else if first_larger.is_some_and(|(first, _)| first == index) {
                3
            } else {
                2
            };
            if magnitude >= threshold {
                write_remaining(cabac, magnitude - threshold, rice);
                if magnitude > (3 << rice) {
                    rice = (rice + 1).min(4);
                }
            }
        }
        context
    }
}
