//! Diagonal coefficient scanning and HEVC residual binarization.

use super::cabac::{Cabac, Context};
#[cfg(all(r286_counted_bin, r269_packed_cabac))]
use super::cabac::CountState;
use super::transform::ScalingList;

// Initializers for initType 0, 1 and 2, from ITU-T H.265 clause 9.3.2.2.
const LAST: [[u8; 18]; 3] = [
    [
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    ],
    [
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
    ],
    [
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
    ],
];
const SIGNIFICANT: [[u8; 42]; 3] = [
    [
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141,
        179, 153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153,
        136, 139, 111, 136, 139, 111,
    ],
    [
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
    [
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
];
const GREATER_ONE: [[u8; 24]; 3] = [
    [
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166,
        182, 140, 227, 122, 197,
    ],
    [
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194,
        166, 167, 154, 167, 137, 182,
    ],
    [
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208,
        166, 167, 154, 152, 167, 182,
    ],
];

#[derive(Clone, Copy)]
pub(super) struct ResidualContexts {
    last_x: [Context; 18],
    last_y: [Context; 18],
    group: [Context; 4],
    significant: [Context; 42],
    greater_one: [Context; 24],
    greater_two: [Context; 6],
    hide_signs: bool,
    skip: [Context; 2],
}

#[derive(Clone, Copy)]
struct CoefficientGroup {
    index: usize,
    last: Option<usize>,
    neighbors: (bool, bool),
    luma: bool,
    scan: Scan,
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
    fn write_group<const N: usize, const COUNT: bool>(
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
    fn write_group_counted_sig<const N: usize>(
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
    fn write_group_counted_state<const N: usize>(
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
    fn write_group_counted<const N: usize, const COUNT: bool>(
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

    fn count_levels<const COUNT: bool>(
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
    fn count_levels_counted(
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
    fn count_single_level_counted(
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
    fn count_single_level<const COUNT: bool>(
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

    fn levels<const COUNT: bool>(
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

include!("residual_group_search.rs");
include!("residual_trellis.rs");

const fn significance_row(luma: bool, scan: Scan, first: bool, (right, below): (bool, bool)) -> usize {
    ((!luma) as usize * 3 + scan as usize) * 8
        + ((!first) as usize * 4) + (right as usize * 2) + below as usize
}

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
const fn diagonal_local_map(right: bool, below: bool) -> u32 {
    let points = Scan::Diagonal.points();
    let mut map = 0u32;
    let mut i = 0;
    while i < 16 {
        let (x, y) = points[i];
        let local = match (right, below) {
            (false, false) => if x + y == 0 { 2 } else { (x + y < 3) as usize },
            (true, false) => 2 - if y < 2 { y } else { 2 },
            (false, true) => 2 - if x < 2 { x } else { 2 },
            (true, true) => 2,
        };
        map |= (local as u32) << (2 * i);
        i += 1;
    }
    map
}

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
#[inline(always)]
fn count_same_ctx_run(
    ctr: &mut CountState,
    context: &mut Context,
    mask: u16,
    lo: usize,
    hi: usize,
) {
    if hi <= lo {
        return;
    }
    let len = hi - lo;
    debug_assert!(len <= 16 && hi <= 16);
    // Align bits [lo..hi) to the MSB of a u32 and zero all lower bits.
    let mut stream = (u32::from(mask) << (32 - hi)) & (!0u32 << (32 - len));
    let mut prob = context.raw();
    if stream == 0 {
        ctr.count_zeros_raw(&mut prob, len);
        context.set_raw(prob);
        return;
    }
    let mut rem = len;
    while stream != 0 {
        let zeros = stream.leading_zeros() as usize;
        if zeros != 0 {
            ctr.count_zeros_raw(&mut prob, zeros);
            stream <<= zeros;
            rem -= zeros;
        }
        ctr.one1_raw(&mut prob);
        stream <<= 1;
        rem -= 1;
    }
    if rem != 0 {
        ctr.count_zeros_raw(&mut prob, rem);
    }
    context.set_raw(prob);
}

#[cfg(all(r286_counted_bin, r269_packed_cabac))]
#[inline(always)]
fn count_mapped3_run(
    ctr: &mut CountState,
    sig: &mut [Context],
    local_map: u32,
    mask: u16,
    lo: usize,
    hi: usize,
) {
    debug_assert!(sig.len() >= 3 && lo < hi && hi <= 16);
    // SAFETY: caller passes a 3-element slice of self.significant.
    let mut probs = unsafe {
        [
            sig.get_unchecked(0).raw(),
            sig.get_unchecked(1).raw(),
            sig.get_unchecked(2).raw(),
        ]
    };
    let len = hi - lo;
    let range_mask = (((1u32 << len) - 1) << lo) as u16;
    if mask & range_mask == 0 {
        let mut pos = hi;
        while pos > lo {
            pos -= 1;
            let local = ((local_map >> (2 * pos)) & 3) as usize;
            debug_assert!(local < 3);
            // SAFETY: local_map stores 2-bit values in 0..=2 for pos < 16.
            ctr.zero1_raw(unsafe { probs.get_unchecked_mut(local) });
        }
    } else {
        let mut pos = hi;
        while pos > lo {
            pos -= 1;
            let local = ((local_map >> (2 * pos)) & 3) as usize;
            debug_assert!(local < 3);
            // SAFETY: local_map stores 2-bit values in 0..=2 for pos < 16.
            ctr.bin_raw(
                unsafe { probs.get_unchecked_mut(local) },
                usize::from((mask >> pos) & 1 != 0),
            );
        }
    }
    // SAFETY: caller passes a 3-element slice of self.significant.
    unsafe {
        sig.get_unchecked_mut(0).set_raw(probs[0]);
        sig.get_unchecked_mut(1).set_raw(probs[1]);
        sig.get_unchecked_mut(2).set_raw(probs[2]);
    }
}

const fn diag_group_index<const M: usize>(groups: usize) -> [u8; M] {
    let order = diagonal::<M>(groups);
    let mut index = [0u8; M];
    let mut i = 0;
    while i < M {
        let (x, y) = order[i];
        index[y * groups + x] = i as u8;
        i += 1;
    }
    index
}

const fn diag_hi_mask_4() -> u16 {
    let order = diagonal::<16>(4);
    let mut mask = 0u16;
    let mut i = 8;
    while i < 16 {
        let (x, y) = order[i];
        mask |= 1u16 << (y * 4 + x);
        i += 1;
    }
    mask
}

const fn diag_oct_masks_8() -> [u64; 8] {
    let order = diagonal::<64>(8);
    let mut masks = [0u64; 8];
    let mut i = 0;
    while i < 64 {
        let (x, y) = order[i];
        masks[i / 8] |= 1u64 << (y * 8 + x);
        i += 1;
    }
    masks
}

#[inline(always)]
fn last_8x8_group(bits: u64, scan_order: Scan) -> usize {
    debug_assert!(bits != 0 && bits < 16);
    if bits & 8 != 0 {
        3
    } else if scan_order == Scan::Horizontal {
        if bits & 4 != 0 { 2 } else if bits & 2 != 0 { 1 } else { 0 }
    } else if bits & 2 != 0 {
        2
    } else if bits & 4 != 0 {
        1
    } else {
        0
    }
}

#[inline(always)]
fn last_diagonal_group<const N: usize>(bits: u64) -> usize {
    debug_assert!(matches!(N, 16 | 32) && bits != 0);
    if N == 16 {
        const IDX: [u8; 16] = diag_group_index::<16>(4);
        const HI8: u16 = diag_hi_mask_4();
        let b = bits as u16;
        let mut rem = if b & HI8 != 0 { b & HI8 } else { b };
        let mut best = 0usize;
        while rem != 0 {
            let p = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let idx = usize::from(IDX[p]);
            if idx > best {
                best = idx;
            }
        }
        best
    } else {
        const IDX: [u8; 64] = diag_group_index::<64>(8);
        if bits.count_ones() <= 6 {
            let mut rem = bits;
            let mut best = 0usize;
            while rem != 0 {
                let p = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let idx = usize::from(IDX[p]);
                if idx > best {
                    best = idx;
                }
            }
            best
        } else {
            const OCT: [u64; 8] = diag_oct_masks_8();
            let mut oct = 7usize;
            while oct > 0 && (bits & OCT[oct]) == 0 {
                oct -= 1;
            }
            let mut rem = bits & OCT[oct];
            let mut best = oct * 8;
            while rem != 0 {
                let p = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let idx = usize::from(IDX[p]);
                if idx > best {
                    best = idx;
                }
            }
            best
        }
    }
}

#[cfg(all(r325_group_runs, r274_group_zero_runs))]
const fn empty_group_windows(groups: usize) -> [u64; 64] {
    let order = diagonal::<64>(groups);
    let mut windows = [0; 64];
    let mut end = 4;
    while end < groups * groups {
        let mut i = end - 3;
        while i <= end {
            let (x, y) = order[i];
            let position = y * groups + x;
            windows[end] |= 1 << position;
            if x + 1 < groups {
                windows[end] |= 1 << (position + 1);
            }
            if y + 1 < groups {
                windows[end] |= 1 << (position + groups);
            }
            i += 1;
        }
        end += 1;
    }
    windows
}

#[cfg(all(test, r325_group_runs, r274_group_zero_runs))]
#[test]
fn coefficient_group_windows_cover_the_flags_and_their_context() {
    for groups in [4, 8] {
        let order = Scan::Diagonal.groups(groups);
        let windows = empty_group_windows(groups);
        for end in 4..groups * groups {
            for active in 0..groups * groups {
                let blocked = order[end - 3..=end].iter().any(|&(x, y)| {
                    let [ax, ay] = [active % groups, active / groups];
                    (x == ax && y == ay) || (x + 1 == ax && y == ay) || (x == ax && y + 1 == ay)
                });
                assert_eq!(windows[end] & (1 << active) != 0, blocked);
            }
        }
    }
}

#[cfg(all(test, r325_direct_dc))]
#[test]
fn known_dc_only_and_scanned_dc_have_identical_cabac_counts() {
    fn check<const N: usize>() {
        for range in [256, 384, 510] {
            for value in [0, 1, -1, 2, -2, 3, 4, -19, 97] {
                let mut levels = [[0; N]; N];
                levels[0][0] = value;
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    for luma in [false, true] {
                        let state = ResidualContexts::new(23, true, true);
                        let mut regular = Cabac::counter(range);
                        let mut dc = Cabac::counter(range);
                        state.clone().write_block(&mut regular, &levels, luma, scan, None, false);
                        state.clone().write_block(&mut dc, &levels, luma, scan, None, true);
                        assert_eq!(regular.count_checkpoint(), dc.count_checkpoint());
                    }
                }
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<8>();
    check::<16>();
    check::<32>();
}

const fn significance_context_table(side: usize) -> [[u8; 16]; 48] {
    let mut rows = [[0; 16]; 48];
    let mut row = 0;
    while row < rows.len() {
        let luma = row < 24;
        let scan = [Scan::Diagonal, Scan::Horizontal, Scan::Vertical][row / 8 % 3];
        let first = row & 4 == 0;
        let right = row & 2 != 0;
        let below = row & 1 != 0;
        let points = scan.points();
        let mut i = 0;
        while i < 16 {
            let (x, y) = points[i];
            let context = if side == 4 {
                [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8][y * 4 + x]
            } else if first && x + y == 0 {
                0
            } else {
                let offset = if luma {
                    let base = if side > 8 { 21 } else if matches!(scan, Scan::Diagonal) { 9 } else { 15 };
                    base + 3 * (!first) as usize
                } else if side == 8 {
                    9
                } else {
                    12
                };
                let local = match (right, below) {
                    (false, false) => if x + y == 0 { 2 } else { (x + y < 3) as usize },
                    (true, false) => 2 - if y < 2 { y } else { 2 },
                    (false, true) => 2 - if x < 2 { x } else { 2 },
                    (true, true) => 2,
                };
                offset + local
            };
            rows[row][i] = (context + if luma { 0 } else { 27 }) as u8;
            i += 1;
        }
        row += 1;
    }
    rows
}

#[cfg(r274_group_zero_runs)]
const fn significance_zero_runs(side: usize) -> [u16; 48] {
    let table = significance_context_table(side);
    let mut runs = [0; 48];
    let mut row = 0;
    while row < runs.len() {
        let contexts = &table[row];
        let mut i = 3;
        while i < 16 {
            if contexts[i] == contexts[i - 1] && contexts[i] == contexts[i - 2]
                && contexts[i] == contexts[i - 3]
            {
                runs[row] |= 1 << i;
            }
            i += 1;
        }
        row += 1;
    }
    runs
}

#[inline]
fn scan_mask(coefficients: &[i32; 16]) -> u16 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        const BITS: [[u32; 4]; 4] = [
            [1, 2, 4, 8],
            [16, 32, 64, 128],
            [256, 512, 1024, 2048],
            [4096, 8192, 16384, 32768],
        ];
        // SAFETY: coefficients has 16 initialized i32 elements.
        unsafe {
            let ptr = coefficients.as_ptr();
            let lane = |i: usize| {
                vbicq_u32(vld1q_u32(BITS[i].as_ptr()), vceqzq_s32(vld1q_s32(ptr.add(4 * i))))
            };
            let combined = vorrq_u32(vorrq_u32(lane(0), lane(1)), vorrq_u32(lane(2), lane(3)));
            return vaddvq_u32(combined) as u16;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    coefficients.iter().enumerate().fold(0, |mask, (i, &level)| mask | u16::from(level != 0) << i)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r190_group_scan))]
#[inline]
fn scan_coefficient_group_with_mask<const N: usize>(
    coefficients: &[[i32; N]; N],
    x: usize,
    y: usize,
    scan: Scan,
) -> ([i32; 16], u16) {
    use std::arch::aarch64::*;
    const fn order(scan: Scan) -> [[u8; 16]; 4] {
        let coords = scan.points();
        let mut bytes = [[0; 16]; 4];
        let mut i = 0;
        while i < 64 {
            let (x, y) = coords[i / 4];
            bytes[i / 16][i % 16] = ((4 * y + x) * 4 + i % 4) as u8;
            i += 1;
        }
        bytes
    }
    const DIAGONAL: [[u8; 16]; 4] = order(Scan::Diagonal);
    const VERTICAL: [[u8; 16]; 4] = order(Scan::Vertical);
    const BITS: [[u32; 4]; 4] = [
        [1, 2, 4, 8],
        [16, 32, 64, 128],
        [256, 512, 1024, 2048],
        [4096, 8192, 16384, 32768],
    ];
    let mut output = [0; 16];
    // The group coordinates describe a complete 4×4 footprint. Slicing
    // each row keeps the four vector reads inside the transform.
    let rows = [&coefficients[y][x..x+4], &coefficients[y+1][x..x+4],
                &coefficients[y+2][x..x+4], &coefficients[y+3][x..x+4]];
    let destination = output.as_mut_ptr().cast::<u8>();
    let mask = unsafe {
        let [a, b, c, d] = rows.map(|row| vld1q_u8(row.as_ptr().cast::<u8>()));
        let [v0, v1, v2, v3] = match scan {
            Scan::Horizontal => [a, b, c, d],
            Scan::Diagonal | Scan::Vertical => {
                let table = uint8x16x4_t(a, b, c, d);
                let bytes = if scan == Scan::Diagonal { &DIAGONAL } else { &VERTICAL };
                [
                    vqtbl4q_u8(table, vld1q_u8(bytes[0].as_ptr())),
                    vqtbl4q_u8(table, vld1q_u8(bytes[1].as_ptr())),
                    vqtbl4q_u8(table, vld1q_u8(bytes[2].as_ptr())),
                    vqtbl4q_u8(table, vld1q_u8(bytes[3].as_ptr())),
                ]
            }
        };
        vst1q_u8(destination, v0);
        vst1q_u8(destination.add(16), v1);
        vst1q_u8(destination.add(32), v2);
        vst1q_u8(destination.add(48), v3);
        let lane = |v: uint8x16_t, i: usize| {
            vbicq_u32(vld1q_u32(BITS[i].as_ptr()), vceqzq_s32(vreinterpretq_s32_u8(v)))
        };
        let combined = vorrq_u32(vorrq_u32(lane(v0, 0), lane(v1, 1)), vorrq_u32(lane(v2, 2), lane(v3, 3)));
        vaddvq_u32(combined) as u16
    };
    (output, mask)
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r190_group_scan))]
#[inline]
fn scan_coefficient_group<const N: usize>(
    coefficients: &[[i32; N]; N],
    x: usize,
    y: usize,
    scan: Scan,
) -> [i32; 16] {
    scan_coefficient_group_with_mask(coefficients, x, y, scan).0
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon"))]
#[test]
fn vector_scan_mask_matches_scalar_across_all_patterns() {
    for pattern in 0..=u16::MAX {
        let coefficients: [i32; 16] = std::array::from_fn(|i| {
            if pattern & (1 << i) != 0 {
                if i % 2 == 0 { (i as i32) + 1 } else { -((i as i32) + 1) }
            } else {
                0
            }
        });
        assert_eq!(scan_mask(&coefficients), pattern);
    }
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r190_group_scan))]
#[test]
fn vector_group_scan_preserves_every_coefficient_byte() {
    let matrix: [[i32; 16]; 16] = std::array::from_fn(|y| std::array::from_fn(|x| {
        if (x + 3 * y) % 5 == 0 {
            0
        } else {
            (0x91a2b3c4_u32.rotate_left((x+y) as u32) ^ ((x+1) * (y+9)) as u32) as i32
        }
    }));
    for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
        for y in (0..16).step_by(4) {
            for x in (0..16).step_by(4) {
                let expected = scan.points().map(|(dx, dy)| matrix[y+dy][x+dx]);
                assert_eq!(scan_coefficient_group(&matrix, x, y, scan), expected);
                assert_eq!(
                    scan_coefficient_group_with_mask(&matrix, x, y, scan),
                    (expected, scan_mask(&expected))
                );
            }
        }
    }
}

#[inline]
fn group_nonzero<const N: usize>(levels: &[[i32; N]; N], x: usize, y: usize) -> bool {
    if cfg!(r149_sparse_cabac) {
        // OR the contiguous rows before making the nonzero decision.
        let row = |y: usize| {
            let [a, b, c, d]: [i32; 4] = levels[y][x..x + 4].try_into().unwrap();
            a | b | c | d
        };
        return row(y) | row(y + 1) | row(y + 2) | row(y + 3) != 0;
    }
    levels[y..y + 4].iter().any(|row| row[x..x + 4].iter().any(|&value| value != 0))
}

#[inline]
fn coefficient_group_bitmap<const N: usize>(levels: &[[i32; N]; N]) -> u64 {
    debug_assert!(matches!(N, 8 | 16 | 32));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;

        // SAFETY: N is 8, 16 or 32, so every 4x4 group load stays within its row.
        unsafe {
            let w0 = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            if N == 8 {
                let group = |y: usize, cx: usize| {
                    let load = |r: usize| vld1q_u32(levels.get_unchecked(r).as_ptr().add(cx).cast());
                    vorrq_u32(
                        vorrq_u32(load(y), load(y + 1)),
                        vorrq_u32(load(y + 2), load(y + 3)),
                    )
                };
                let top = vpmaxq_u32(group(0, 0), group(0, 4));
                let bottom = vpmaxq_u32(group(4, 0), group(4, 4));
                let flags = vpmaxq_u32(top, bottom);
                let mask = vtstq_u32(flags, flags);
                return u64::from(vaddvq_u32(vandq_u32(mask, w0)));
            }
            let row_flags = |y: usize, x: usize| {
                let group = |cx: usize| {
                    let load = |r: usize| vld1q_u32(levels.get_unchecked(r).as_ptr().add(cx).cast());
                    vorrq_u32(
                        vorrq_u32(load(y), load(y + 1)),
                        vorrq_u32(load(y + 2), load(y + 3)),
                    )
                };
                let pair = |cx: usize| vpmaxq_u32(group(cx), group(cx + 4));
                let flags = vpmaxq_u32(pair(x), pair(x + 8));
                vtstq_u32(flags, flags)
            };
            if N == 16 {
                let r0 = vandq_u32(row_flags(0, 0), w0);
                let r1 = vshlq_n_u32::<4>(vandq_u32(row_flags(4, 0), w0));
                let r2 = vshlq_n_u32::<8>(vandq_u32(row_flags(8, 0), w0));
                let r3 = vshlq_n_u32::<12>(vandq_u32(row_flags(12, 0), w0));
                let combined = vorrq_u32(vorrq_u32(r0, r1), vorrq_u32(r2, r3));
                u64::from(vaddvq_u32(combined))
            } else {
                let w1 = vld1q_u32([16u32, 32, 64, 128].as_ptr());
                let band_byte = |y: usize| {
                    vorrq_u32(
                        vandq_u32(row_flags(y, 0), w0),
                        vandq_u32(row_flags(y, 16), w1),
                    )
                };
                let lo_vec = vorrq_u32(
                    vorrq_u32(band_byte(0), vshlq_n_u32::<8>(band_byte(4))),
                    vorrq_u32(vshlq_n_u32::<16>(band_byte(8)), vshlq_n_u32::<24>(band_byte(12))),
                );
                let hi_vec = vorrq_u32(
                    vorrq_u32(band_byte(16), vshlq_n_u32::<8>(band_byte(20))),
                    vorrq_u32(vshlq_n_u32::<16>(band_byte(24)), vshlq_n_u32::<24>(band_byte(28))),
                );
                u64::from(vaddvq_u32(lo_vec)) | (u64::from(vaddvq_u32(hi_vec)) << 32)
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let mut bitmap = 0u64;
        for y in (0..N).step_by(4) {
            for x in (0..N).step_by(4) {
                bitmap |= u64::from(group_nonzero(levels, x, y)) << ((y / 4) * (N / 4) + x / 4);
            }
        }
        bitmap
    }
}

#[cfg(test)]
#[test]
fn coefficient_bitmap_matches_each_group() {
    fn check<const N: usize>() {
        for (fill, stride) in [(0, 1), (1, 61), (1, 13), (1, 5), (1, 1)] {
            let levels = std::array::from_fn::<_, N, _>(|y| std::array::from_fn::<_, N, _>(|x| {
                if (5 * y + 13 * x + (x ^ y)) % stride == 0 { i32::MIN * fill } else { 0 }
            }));
            let bits = coefficient_group_bitmap(&levels);
            for y in 0..N/4 {
                for x in 0..N/4 {
                    assert_eq!((bits >> (y * (N/4) + x)) & 1 != 0,
                        group_nonzero(&levels, 4 * x, 4 * y));
                }
            }
        }
    }
    check::<8>();
    check::<16>();
    check::<32>();
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Scan {
    Diagonal,
    Horizontal,
    Vertical,
}

impl Scan {
    pub fn for_mode(side: usize, luma: bool, mode: u8) -> Self {
        if side == 4 || (side == 8 && luma) {
            match mode {
                6..=14 => return Self::Vertical,
                22..=30 => return Self::Horizontal,
                _ => {}
            }
        }
        Self::Diagonal
    }

    pub(super) const fn points(self) -> [(usize, usize); 16] {
        const DIAGONAL: [(usize, usize); 16] = diagonal(4);
        const fn grid(vertical: bool) -> [(usize, usize); 16] {
            let mut points = [(0, 0); 16];
            let mut i = 0;
            while i < points.len() {
                points[i] = if vertical { (i / 4, i % 4) } else { (i % 4, i / 4) };
                i += 1;
            }
            points
        }
        match self {
            Self::Diagonal => DIAGONAL,
            Self::Horizontal => const { grid(false) },
            Self::Vertical => const { grid(true) },
        }
    }

    pub(super) fn groups(self, size: usize) -> &'static [(usize, usize)] {
        const D1: [(usize, usize); 1] = diagonal(1);
        const D2: [(usize, usize); 4] = diagonal(2);
        const D4: [(usize, usize); 16] = diagonal(4);
        const D8: [(usize, usize); 64] = diagonal(8);
        match (size, self) {
            (1, _) => &D1,
            (2, Self::Horizontal) => &[(0, 0), (1, 0), (0, 1), (1, 1)],
            (2, _) => &D2,
            (4, _) => &D4,
            (8, _) => &D8,
            _ => unreachable!(),
        }
    }
}

const fn diagonal<const N: usize>(side: usize) -> [(usize, usize); N] {
    let mut points = [(0, 0); N];
    let mut sum = 0usize;
    let mut index = 0;
    while sum < 2 * side - 1 {
        let mut x = sum.saturating_sub(side - 1);
        while x < side && x <= sum {
            points[index] = (x, sum - x);
            index += 1;
            x += 1;
        }
        sum += 1;
    }
    points
}

fn sign_span(scan: &[i32; 16]) -> Option<(usize, usize)> {
    let first = scan.iter().position(|&level| level != 0)?;
    let last = scan.iter().rposition(|&level| level != 0)?;
    (last - first >= 4).then_some((first, last))
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))))]
#[inline]
fn sign_group_scalar<const N: usize>(
    coefficients: &[[i32; N]; N],
    [gx, gy]: [usize; 2],
    points: &[(usize, usize); 16],
) -> (u16, i32) {
    let mut nonzero = 0u16;
    let mut parity = 0;
    for (index, &(x, y)) in points.iter().enumerate() {
        let level = coefficients[gy + y][gx + x];
        nonzero |= u16::from(level != 0) << index;
        parity ^= level;
    }
    (nonzero, parity & 1)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
const fn sign_scan_bits(scan: Scan) -> [[u32; 4]; 4] {
    let points = scan.points();
    let mut bits = [[0; 4]; 4];
    let mut i = 0;
    while i < points.len() {
        let (x, y) = points[i];
        bits[y][x] = 1 << i;
        i += 1;
    }
    bits
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
const SIGN_SCAN_BITS: [[[u32; 4]; 4]; 3] = [
    sign_scan_bits(Scan::Diagonal),
    sign_scan_bits(Scan::Horizontal),
    sign_scan_bits(Scan::Vertical),
];

const fn sign_points_u8(scan: Scan) -> [(u8, u8); 16] {
    let points = scan.points();
    let mut out = [(0, 0); 16];
    let mut i = 0;
    while i < 16 {
        out[i] = (points[i].0 as u8, points[i].1 as u8);
        i += 1;
    }
    out
}

const SIGN_POINTS: [[(u8, u8); 16]; 3] = [
    sign_points_u8(Scan::Diagonal),
    sign_points_u8(Scan::Horizontal),
    sign_points_u8(Scan::Vertical),
];

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
#[inline]
fn sign_group_neon<const N: usize>(
    coefficients: &[[i32; N]; N],
    [gx, gy]: [usize; 2],
    scan: Scan,
) -> (u16, i32) {
    use std::arch::aarch64::*;

    let bits = &SIGN_SCAN_BITS[scan as usize];
    let rows = &coefficients[gy..gy + 4];
    let column = |row: usize| rows[row][gx..gx + 4].as_ptr();
    // The row slices above contain every lane read by the four loads.
    unsafe {
        let a = vld1q_s32(column(0));
        let b = vld1q_s32(column(1));
        let c = vld1q_s32(column(2));
        let d = vld1q_s32(column(3));
        let present = |values, row: usize| {
            vbicq_u32(vld1q_u32(bits[row].as_ptr()), vceqzq_s32(values))
        };
        let mask = vorrq_u32(vorrq_u32(present(a, 0), present(b, 1)),
                            vorrq_u32(present(c, 2), present(d, 3)));
        let xor = veorq_s32(veorq_s32(a, b), veorq_s32(c, d));
        (vaddvq_u32(mask) as u16, vaddvq_s32(xor) & 1)
    }
}

trait TransformedCoeff: Copy {
    fn abs_i64(self) -> i64;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
    unsafe fn load_abs_pair(
        ptr: *const Self,
    ) -> (std::arch::aarch64::int64x2_t, std::arch::aarch64::int64x2_t);
}

impl TransformedCoeff for i64 {
    #[inline(always)]
    fn abs_i64(self) -> i64 {
        self.abs()
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
    #[inline(always)]
    unsafe fn load_abs_pair(
        ptr: *const Self,
    ) -> (std::arch::aarch64::int64x2_t, std::arch::aarch64::int64x2_t) {
        use std::arch::aarch64::*;
        // SAFETY: caller guarantees ptr points to at least 4 initialized i64 elements.
        unsafe { (vabsq_s64(vld1q_s64(ptr)), vabsq_s64(vld1q_s64(ptr.add(2)))) }
    }
}

impl TransformedCoeff for i32 {
    #[inline(always)]
    fn abs_i64(self) -> i64 {
        i64::from(self).abs()
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
    #[inline(always)]
    unsafe fn load_abs_pair(
        ptr: *const Self,
    ) -> (std::arch::aarch64::int64x2_t, std::arch::aarch64::int64x2_t) {
        use std::arch::aarch64::*;
        // SAFETY: caller guarantees ptr points to at least 4 initialized i32 elements.
        // Reinterpreting vabsq_s32 as u32 maps i32::MIN (0x8000_0000) to +2^31u32,
        // and vmovl_u32 zero-extends it to +2^31i64 == i64::from(i32::MIN).abs().
        unsafe {
            let mag = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(ptr)));
            (
                vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(mag))),
                vreinterpretq_s64_u64(vmovl_high_u32(mag)),
            )
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
#[inline(always)]
unsafe fn find_best_sign_flip_neon<const N: usize, T: TransformedCoeff>(
    rows_c: [std::arch::aarch64::int32x4_t; 4],
    rows_z: [std::arch::aarch64::uint32x4_t; 4],
    bits: [std::arch::aarch64::uint32x4_t; 4],
    transformed: &[[T; N]; N],
    gx: usize,
    gy: usize,
    step32: i32,
    first: usize,
    last: usize,
    nonzero: u16,
) -> usize {
    use std::arch::aarch64::*;
    debug_assert!(gx + 4 <= N && gy + 4 <= N && step32 >= 0);
    // SAFETY: caller guarantees gx + 4 <= N and gy + 4 <= N.
    unsafe {
        let step_v4 = vdupq_n_s32(step32);
        let step_v2 = vget_low_s32(step_v4);
        let one_s32 = vdupq_n_s32(1);
        let ep_bits = vdupq_n_u32((1u32 << first) | (1u32 << last));
        let min_sentinel = vdupq_n_s64(i64::MIN);

        // Uniform factor > 0 and local_step: minimizing (local_step - 2*delta*error)*factor
        // is equivalent to maximizing g = delta*error = |error| (if can_reduce) else error.
        let row_gains = |r: usize| -> (int64x2_t, int64x2_t) {
            let v = rows_c[r];
            let z = rows_z[r];
            let mag = vabsq_s32(v);
            let p_lo = vmull_s32(vget_low_s32(mag), step_v2);
            let p_hi = vmull_high_s32(mag, step_v4);

            let t_ptr = transformed.get_unchecked(gy + r).as_ptr().add(gx);
            let (t_lo, t_hi) = T::load_abs_pair(t_ptr);

            let e_lo = vsubq_s64(t_lo, p_lo);
            let e_hi = vsubq_s64(t_hi, p_hi);

            let no_red = vandq_u32(vtstq_u32(bits[r], ep_bits), vceqq_s32(mag, one_s32));
            let no_red_s32 = vreinterpretq_s32_u32(no_red);
            let no_red_lo = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(no_red_s32)));
            let no_red_hi = vreinterpretq_u64_s64(vmovl_high_s32(no_red_s32));

            let g_lo = vbslq_s64(no_red_lo, e_lo, vabsq_s64(e_lo));
            let g_hi = vbslq_s64(no_red_hi, e_hi, vabsq_s64(e_hi));

            let z_s32 = vreinterpretq_s32_u32(z);
            let z_lo = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(z_s32)));
            let z_hi = vreinterpretq_u64_s64(vmovl_high_s32(z_s32));

            (vbslq_s64(z_lo, min_sentinel, g_lo), vbslq_s64(z_hi, min_sentinel, g_hi))
        };

        let (g0_lo, g0_hi) = row_gains(0);
        let (g1_lo, g1_hi) = row_gains(1);
        let (g2_lo, g2_hi) = row_gains(2);
        let (g3_lo, g3_hi) = row_gains(3);

        let max2 = |a: int64x2_t, b: int64x2_t| vbslq_s64(vcgtq_s64(a, b), a, b);
        let m0 = max2(g0_lo, g0_hi);
        let m1 = max2(g1_lo, g1_hi);
        let m2 = max2(g2_lo, g2_hi);
        let m3 = max2(g3_lo, g3_hi);
        let m_all = max2(max2(m0, m1), max2(m2, m3));
        let max_gain = vgetq_lane_s64::<0>(m_all).max(vgetq_lane_s64::<1>(m_all));
        let max_v = vdupq_n_s64(max_gain);

        let row_hits = |g_lo: int64x2_t, g_hi: int64x2_t, r: usize| -> uint32x4_t {
            let eq_lo = vreinterpretq_u32_u64(vceqq_s64(g_lo, max_v));
            let eq_hi = vreinterpretq_u32_u64(vceqq_s64(g_hi, max_v));
            vandq_u32(vuzp1q_u32(eq_lo, eq_hi), bits[r])
        };

        let hits = vorrq_u32(
            vorrq_u32(row_hits(g0_lo, g0_hi, 0), row_hits(g1_lo, g1_hi, 1)),
            vorrq_u32(row_hits(g2_lo, g2_hi, 2), row_hits(g3_lo, g3_hi, 3)),
        );
        let hit_mask = (vaddvq_u32(hits) as u16) & nonzero;
        debug_assert!(hit_mask != 0);
        hit_mask.trailing_zeros() as usize
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
#[inline(always)]
unsafe fn find_best_sign_flip_neon_quad<const N: usize, T: TransformedCoeff>(
    rows_c: [std::arch::aarch64::int32x4_t; 4],
    rows_z: [std::arch::aarch64::uint32x4_t; 4],
    bits: [std::arch::aarch64::uint32x4_t; 4],
    transformed: &[[T; N]; N],
    gx: usize,
    gy: usize,
    steps: [i32; 4],
    factors: [u32; 4],
    first: usize,
    last: usize,
    nonzero: u16,
) -> usize {
    use std::arch::aarch64::*;
    debug_assert!(gx + 4 <= N && gy + 4 <= N);
    // SAFETY: caller guarantees gx + 4 <= N, gy + 4 <= N, steps[q] >= 0, factors[q] <= 255.
    unsafe {
        let one_s32 = vdupq_n_s32(1);
        let ep_bits = vdupq_n_u32((1u32 << first) | (1u32 << last));
        let max_v = vdupq_n_s64(i64::MAX);

        let mul_u8 = |u: int64x2_t, fac: u32| -> int64x2_t {
            let lo32 = vmovn_u64(vreinterpretq_u64_s64(u));
            let hi32 = vshrn_n_s64::<32>(u);
            let lo_prod = vreinterpretq_s64_u64(vmull_u32(lo32, vdup_n_u32(fac)));
            let hi_prod = vshlq_n_s64::<32>(vmull_s32(hi32, vdup_n_s32(fac as i32)));
            vaddq_s64(lo_prod, hi_prod)
        };

        let row_costs = |r: usize, step_lo: i32, step_hi: i32, fac_lo: u32, fac_hi: u32| -> (int64x2_t, int64x2_t) {
            let v = rows_c[r];
            let z = rows_z[r];
            let mag = vabsq_s32(v);
            let p_lo = vmull_s32(vget_low_s32(mag), vdup_n_s32(step_lo));
            let p_hi = vmull_s32(vget_high_s32(mag), vdup_n_s32(step_hi));

            let t_ptr = transformed.get_unchecked(gy + r).as_ptr().add(gx);
            let (t_lo, t_hi) = T::load_abs_pair(t_ptr);

            let e_lo = vsubq_s64(t_lo, p_lo);
            let e_hi = vsubq_s64(t_hi, p_hi);

            let no_red = vandq_u32(vtstq_u32(bits[r], ep_bits), vceqq_s32(mag, one_s32));
            let no_red_s32 = vreinterpretq_s32_u32(no_red);
            let no_red_lo = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(no_red_s32)));
            let no_red_hi = vreinterpretq_u64_s64(vmovl_high_s32(no_red_s32));

            let g_lo = vbslq_s64(no_red_lo, e_lo, vabsq_s64(e_lo));
            let g_hi = vbslq_s64(no_red_hi, e_hi, vabsq_s64(e_hi));

            let u_lo = vsubq_s64(vdupq_n_s64(i64::from(step_lo)), vshlq_n_s64::<1>(g_lo));
            let u_hi = vsubq_s64(vdupq_n_s64(i64::from(step_hi)), vshlq_n_s64::<1>(g_hi));

            let c_lo = mul_u8(u_lo, fac_lo);
            let c_hi = mul_u8(u_hi, fac_hi);

            let z_s32 = vreinterpretq_s32_u32(z);
            let z_lo = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(z_s32)));
            let z_hi = vreinterpretq_u64_s64(vmovl_high_s32(z_s32));

            (vbslq_s64(z_lo, max_v, c_lo), vbslq_s64(z_hi, max_v, c_hi))
        };

        let (c0_lo, c0_hi) = row_costs(0, steps[0], steps[1], factors[0], factors[1]);
        let (c1_lo, c1_hi) = row_costs(1, steps[0], steps[1], factors[0], factors[1]);
        let (c2_lo, c2_hi) = row_costs(2, steps[2], steps[3], factors[2], factors[3]);
        let (c3_lo, c3_hi) = row_costs(3, steps[2], steps[3], factors[2], factors[3]);

        let min2 = |a: int64x2_t, b: int64x2_t| vbslq_s64(vcgtq_s64(a, b), b, a);
        let m0 = min2(c0_lo, c0_hi);
        let m1 = min2(c1_lo, c1_hi);
        let m2 = min2(c2_lo, c2_hi);
        let m3 = min2(c3_lo, c3_hi);
        let m_all = min2(min2(m0, m1), min2(m2, m3));
        let min_cost = vgetq_lane_s64::<0>(m_all).min(vgetq_lane_s64::<1>(m_all));
        let min_v = vdupq_n_s64(min_cost);

        let row_hits = |c_lo: int64x2_t, c_hi: int64x2_t, r: usize| -> uint32x4_t {
            let eq_lo = vreinterpretq_u32_u64(vceqq_s64(c_lo, min_v));
            let eq_hi = vreinterpretq_u32_u64(vceqq_s64(c_hi, min_v));
            vandq_u32(vuzp1q_u32(eq_lo, eq_hi), bits[r])
        };

        let hits = vorrq_u32(
            vorrq_u32(row_hits(c0_lo, c0_hi, 0), row_hits(c1_lo, c1_hi, 1)),
            vorrq_u32(row_hits(c2_lo, c2_hi, 2), row_hits(c3_lo, c3_hi, 3)),
        );
        let hit_mask = (vaddvq_u32(hits) as u16) & nonzero;
        debug_assert!(hit_mask != 0);
        hit_mask.trailing_zeros() as usize
    }
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
#[test]
fn sign_group_mask_and_parity_match_each_scan() {
    for word in 0..=u16::MAX {
        // Exercise a strided group and all nonzero patterns with mixed signs.
        let mut coefficients = [[0i32; 8]; 8];
        for (i, level) in coefficients[4..].iter_mut().flat_map(|row| &mut row[4..]).enumerate() {
            if word & (1 << i) != 0 {
                *level = [2, -3, 5, -8][i % 4];
            }
        }
        for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
            assert_eq!(sign_group_neon(&coefficients, [4, 4], scan),
                       sign_group_scalar(&coefficients, [4, 4], &scan.points()));
        }
    }
}

#[test]
fn skipping_empty_sign_groups_preserves_repaired_levels() {
    fn check<const N: usize>() {
        let mut levels = [[0i32; N]; N];
        levels[0][0] = -1;
        levels[0][3] = 2;
        levels[N - 4][N - 4] = -1;
        levels[N - 1][N - 1] = 3;
        let transformed = std::array::from_fn(|y| {
            std::array::from_fn(|x| i64::from(levels[y][x]) * 64 + x as i64 - y as i64)
        });
        let groups = 1 | (1u64 << ((N / 4).pow(2) - 1));
        for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
            let mut dense = levels;
            let mut sparse = levels;
            let scaling = super::transform::ScalingList::FLAT;
            hide_signs(&transformed, &mut dense, 64, scan, scaling);
            hide_signs_in(&transformed, &mut sparse, 64, scan, scaling, groups);
            assert_eq!(dense, sparse);
        }
    }
    check::<8>();
    check::<16>();
    check::<32>();
}

pub(super) fn hide_signs<const N: usize>(
    transformed: &[[i64; N]; N],
    coefficients: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: super::transform::ScalingList,
) {
    let groups = u64::MAX >> (64 - (N / 4).pow(2));
    hide_signs_in(transformed, coefficients, step, scan, scaling, groups);
}

pub(super) fn hide_signs_in<const N: usize>(
    transformed: &[[i64; N]; N],
    coefficients: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    groups: u64,
) -> u64 {
    hide_signs_in_impl(transformed, coefficients, step, scan, scaling, groups)
}

pub(super) fn hide_signs_in_i32<const N: usize>(
    transformed: &[[i32; N]; N],
    levels: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    groups: u64,
) -> u64 {
    hide_signs_in_impl(transformed, levels, step, scan, scaling, groups)
}

#[inline(always)]
fn hide_signs_in_impl<const N: usize, T: TransformedCoeff>(
    transformed: &[[T; N]; N],
    coefficients: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    mut groups: u64,
) -> u64 {
    groups &= u64::MAX >> (64 - (N / 4) * (N / 4));
    let mut modified = 0u64;
    let points_u8 = &SIGN_POINTS[scan as usize];
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan)))]
    let points = scan.points();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
    let bits = {
        use std::arch::aarch64::*;
        let raw = &SIGN_SCAN_BITS[scan as usize];
        // SAFETY: raw has 4 initialized [u32; 4] rows.
        unsafe {
            [
                vld1q_u32(raw[0].as_ptr()),
                vld1q_u32(raw[1].as_ptr()),
                vld1q_u32(raw[2].as_ptr()),
                vld1q_u32(raw[3].as_ptr()),
            ]
        }
    };
    while groups != 0 {
        let group = groups.trailing_zeros() as usize;
        groups &= groups - 1;
        let gx = 4 * (group % (N / 4));
        let gy = 4 * (group / (N / 4));
        debug_assert!(gx + 4 <= N && gy + 4 <= N);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
        let (rows_c, rows_z, mut nonzero) = {
            use std::arch::aarch64::*;
            // SAFETY: groups was masked to (N/4)^2, so gx + 4 <= N and gy + 4 <= N.
            unsafe {
                let a = vld1q_s32(coefficients.get_unchecked(gy).as_ptr().add(gx));
                let b = vld1q_s32(coefficients.get_unchecked(gy + 1).as_ptr().add(gx));
                let c = vld1q_s32(coefficients.get_unchecked(gy + 2).as_ptr().add(gx));
                let d = vld1q_s32(coefficients.get_unchecked(gy + 3).as_ptr().add(gx));
                let z0 = vceqzq_s32(a);
                let z1 = vceqzq_s32(b);
                let z2 = vceqzq_s32(c);
                let z3 = vceqzq_s32(d);
                let mask = vorrq_u32(
                    vorrq_u32(vbicq_u32(bits[0], z0), vbicq_u32(bits[1], z1)),
                    vorrq_u32(vbicq_u32(bits[2], z2), vbicq_u32(bits[3], z3)),
                );
                ([a, b, c, d], [z0, z1, z2, z3], vaddvq_u32(mask) as u16)
            }
        };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan)))]
        let (mut nonzero, parity) = {
            if cfg!(r149_sparse_cabac) && N >= 16 && !group_nonzero(coefficients, gx, gy) {
                continue;
            }
            sign_group_scalar(coefficients, [gx, gy], &points)
        };
        if nonzero == 0 {
            continue;
        }
        let first = nonzero.trailing_zeros() as usize;
        let last = (u16::BITS - 1 - nonzero.leading_zeros()) as usize;
        if last - first < 4 {
            continue;
        }
        let (fx, fy) = points_u8[first & 15];
        // SAFETY: gx + fx < gx + 4 <= N and gy + fy < gy + 4 <= N.
        let first_level = unsafe {
            *coefficients
                .get_unchecked(gy + usize::from(fy))
                .get_unchecked(gx + usize::from(fx))
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
        let parity = {
            use std::arch::aarch64::*;
            // SAFETY: NEON arithmetic on registers already loaded.
            unsafe {
                let xor = veorq_s32(
                    veorq_s32(rows_c[0], rows_c[1]),
                    veorq_s32(rows_c[2], rows_c[3]),
                );
                vaddvq_s32(xor) & 1
            }
        };
        if parity & 1 == i32::from(first_level < 0) {
            continue;
        }
        // One level change toggles parity. Keep both endpoints nonzero so
        // the inferred sign and the last-coefficient position stay valid.
        if scaling.mix == 0 || N <= 4 {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
            if let Ok(step32) = i32::try_from(step) && step >= 0 {
                // SAFETY: gx + 4 <= N and gy + 4 <= N.
                let best_idx = unsafe {
                    find_best_sign_flip_neon(
                        rows_c, rows_z, bits, transformed, gx, gy, step32, first, last, nonzero,
                    )
                };
                let (bx, by) = points_u8[best_idx & 15];
                let (bx, by) = (usize::from(bx), usize::from(by));
                // SAFETY: gx + bx < N and gy + by < N.
                unsafe {
                    let slot = coefficients.get_unchecked_mut(gy + by).get_unchecked_mut(gx + bx);
                    let level = *slot;
                    let magnitude = level.abs();
                    let t_abs = transformed.get_unchecked(gy + by).get_unchecked(gx + bx).abs_i64();
                    let error = t_abs - i64::from(magnitude) * step;
                    let can_reduce = magnitude > 1 || (best_idx != first && best_idx != last);
                    let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                    *slot = level + delta * level.signum();
                }
                modified |= 1u64 << group;
                continue;
            }
            // Flat scaling (factor == 16 everywhere): avoid table lookups, 64-bit mul, and /16.
            let mut best = (i64::MAX, 0usize, 0usize, 0i32);
            while nonzero != 0 {
                let index = nonzero.trailing_zeros() as usize;
                nonzero &= nonzero - 1;
                let (x, y) = points_u8[index & 15];
                let (x, y) = (usize::from(x), usize::from(y));
                // SAFETY: gx + x < N and gy + y < N.
                let (level, t_abs) = unsafe {
                    (
                        *coefficients.get_unchecked(gy + y).get_unchecked(gx + x),
                        transformed.get_unchecked(gy + y).get_unchecked(gx + x).abs_i64(),
                    )
                };
                let magnitude = level.abs();
                let error = t_abs - i64::from(magnitude) * step;
                let can_reduce = magnitude > 1 || (index != first && index != last);
                let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                let cost = step - 2 * i64::from(delta) * error;
                if cost < best.0 {
                    best = (cost, x, y, level + delta * level.signum());
                }
            }
            let (_, x, y, level) = best;
            // SAFETY: gx + x < N and gy + y < N.
            unsafe {
                *coefficients.get_unchecked_mut(gy + y).get_unchecked_mut(gx + x) = level;
            }
        } else if N == 32 {
            // For N == 32, ScalingList::factor indexes [y / 4][x / 4], which is
            // constant across every position in a 4x4 coefficient group.
            let factor = i64::from(scaling.factor::<N>(gx, gy));
            let local_step = (step * factor) >> 4;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
            if let Ok(step32) = i32::try_from(local_step) && local_step >= 0 {
                // SAFETY: gx + 4 <= N and gy + 4 <= N.
                let best_idx = unsafe {
                    find_best_sign_flip_neon(
                        rows_c, rows_z, bits, transformed, gx, gy, step32, first, last, nonzero,
                    )
                };
                let (bx, by) = points_u8[best_idx & 15];
                let (bx, by) = (usize::from(bx), usize::from(by));
                // SAFETY: gx + bx < N and gy + by < N.
                unsafe {
                    let slot = coefficients.get_unchecked_mut(gy + by).get_unchecked_mut(gx + bx);
                    let level = *slot;
                    let magnitude = level.abs();
                    let t_abs = transformed.get_unchecked(gy + by).get_unchecked(gx + bx).abs_i64();
                    let error = t_abs - i64::from(magnitude) * local_step;
                    let can_reduce = magnitude > 1 || (best_idx != first && best_idx != last);
                    let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                    *slot = level + delta * level.signum();
                }
                modified |= 1u64 << group;
                continue;
            }
            let mut best = (i64::MAX, 0usize, 0usize, 0i32);
            while nonzero != 0 {
                let index = nonzero.trailing_zeros() as usize;
                nonzero &= nonzero - 1;
                let (x, y) = points_u8[index & 15];
                let (x, y) = (usize::from(x), usize::from(y));
                // SAFETY: gx + x < N and gy + y < N.
                let (level, t_abs) = unsafe {
                    (
                        *coefficients.get_unchecked(gy + y).get_unchecked(gx + x),
                        transformed.get_unchecked(gy + y).get_unchecked(gx + x).abs_i64(),
                    )
                };
                let magnitude = level.abs();
                let error = t_abs - i64::from(magnitude) * local_step;
                let can_reduce = magnitude > 1 || (index != first && index != last);
                let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                let cost = (local_step - 2 * i64::from(delta) * error) * factor;
                if cost < best.0 {
                    best = (cost, x, y, level + delta * level.signum());
                }
            }
            let (_, x, y, level) = best;
            // SAFETY: gx + x < N and gy + y < N.
            unsafe {
                *coefficients.get_unchecked_mut(gy + y).get_unchecked_mut(gx + x) = level;
            }
        } else if N == 16 {
            // For N == 16, ScalingList::factor indexes [y / 2][x / 2]: at most 4
            // quadrant factors per 4x4 group (and often all 4 are equal in top-left groups).
            let f00 = i64::from(scaling.factor::<N>(gx, gy));
            let f01 = i64::from(scaling.factor::<N>(gx + 2, gy));
            let f10 = i64::from(scaling.factor::<N>(gx, gy + 2));
            let f11 = i64::from(scaling.factor::<N>(gx + 2, gy + 2));
            let s00 = (step * f00) >> 4;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
            if f00 == f01 && f00 == f10 && f00 == f11 {
                if let Ok(step32) = i32::try_from(s00) && s00 >= 0 {
                    // SAFETY: gx + 4 <= N and gy + 4 <= N.
                    let best_idx = unsafe {
                        find_best_sign_flip_neon(
                            rows_c, rows_z, bits, transformed, gx, gy, step32, first, last, nonzero,
                        )
                    };
                    let (bx, by) = points_u8[best_idx & 15];
                    let (bx, by) = (usize::from(bx), usize::from(by));
                    // SAFETY: gx + bx < N and gy + by < N.
                    unsafe {
                        let slot = coefficients.get_unchecked_mut(gy + by).get_unchecked_mut(gx + bx);
                        let level = *slot;
                        let magnitude = level.abs();
                        let t_abs = transformed.get_unchecked(gy + by).get_unchecked(gx + bx).abs_i64();
                        let error = t_abs - i64::from(magnitude) * s00;
                        let can_reduce = magnitude > 1 || (best_idx != first && best_idx != last);
                        let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                        *slot = level + delta * level.signum();
                    }
                    modified |= 1u64 << group;
                    continue;
                }
            }
            let s01 = (step * f01) >> 4;
            let s10 = (step * f10) >> 4;
            let s11 = (step * f11) >> 4;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
            if (s00 as u64 | s01 as u64 | s10 as u64 | s11 as u64) <= i32::MAX as u64 {
                let steps32 = [s00 as i32, s01 as i32, s10 as i32, s11 as i32];
                let facs32 = [f00 as u32, f01 as u32, f10 as u32, f11 as u32];
                // SAFETY: gx + 4 <= N and gy + 4 <= N; all steps fit in 0..=i32::MAX.
                let best_idx = unsafe {
                    find_best_sign_flip_neon_quad(
                        rows_c, rows_z, bits, transformed, gx, gy, steps32, facs32, first, last,
                        nonzero,
                    )
                };
                let (bx, by) = points_u8[best_idx & 15];
                let (bx, by) = (usize::from(bx), usize::from(by));
                let q = ((by >> 1) << 1) | (bx >> 1);
                let local_step = [s00, s01, s10, s11][q];
                // SAFETY: gx + bx < N and gy + by < N.
                unsafe {
                    let slot = coefficients.get_unchecked_mut(gy + by).get_unchecked_mut(gx + bx);
                    let level = *slot;
                    let magnitude = level.abs();
                    let t_abs = transformed.get_unchecked(gy + by).get_unchecked(gx + bx).abs_i64();
                    let error = t_abs - i64::from(magnitude) * local_step;
                    let can_reduce = magnitude > 1 || (best_idx != first && best_idx != last);
                    let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                    *slot = level + delta * level.signum();
                }
                modified |= 1u64 << group;
                continue;
            }
            let factors = [f00, f01, f10, f11];
            let steps = [s00, s01, s10, s11];
            let mut best = (i64::MAX, 0usize, 0usize, 0i32);
            while nonzero != 0 {
                let index = nonzero.trailing_zeros() as usize;
                nonzero &= nonzero - 1;
                let (x, y) = points_u8[index & 15];
                let (x, y) = (usize::from(x), usize::from(y));
                let q = ((y >> 1) << 1) | (x >> 1);
                let factor = factors[q];
                let local_step = steps[q];
                // SAFETY: gx + x < N and gy + y < N.
                let (level, t_abs) = unsafe {
                    (
                        *coefficients.get_unchecked(gy + y).get_unchecked(gx + x),
                        transformed.get_unchecked(gy + y).get_unchecked(gx + x).abs_i64(),
                    )
                };
                let magnitude = level.abs();
                let error = t_abs - i64::from(magnitude) * local_step;
                let can_reduce = magnitude > 1 || (index != first && index != last);
                let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                let cost = (local_step - 2 * i64::from(delta) * error) * factor;
                if cost < best.0 {
                    best = (cost, x, y, level + delta * level.signum());
                }
            }
            let (_, x, y, level) = best;
            // SAFETY: gx + x < N and gy + y < N.
            unsafe {
                *coefficients.get_unchecked_mut(gy + y).get_unchecked_mut(gx + x) = level;
            }
        } else {
            let mut best = (i64::MAX, 0usize, 0usize, 0i32);
            while nonzero != 0 {
                let index = nonzero.trailing_zeros() as usize;
                nonzero &= nonzero - 1;
                let (x, y) = points_u8[index & 15];
                let (x, y) = (usize::from(x), usize::from(y));
                // SAFETY: gx + x < N and gy + y < N.
                let (level, t_abs) = unsafe {
                    (
                        *coefficients.get_unchecked(gy + y).get_unchecked(gx + x),
                        transformed.get_unchecked(gy + y).get_unchecked(gx + x).abs_i64(),
                    )
                };
                let magnitude = level.abs();
                let factor = i64::from(scaling.factor::<N>(gx + x, gy + y));
                let local_step = (step * factor) >> 4;
                let error = t_abs - i64::from(magnitude) * local_step;
                let can_reduce = magnitude > 1 || (index != first && index != last);
                let delta = if can_reduce && error <= 0 { -1 } else { 1 };
                // Change in squared error divided by the common factor step.
                let cost = (local_step - 2 * i64::from(delta) * error) * factor;
                if cost < best.0 {
                    best = (cost, x, y, level + delta * level.signum());
                }
            }
            let (_, x, y, level) = best;
            // SAFETY: gx + x < N and gy + y < N.
            unsafe {
                *coefficients.get_unchecked_mut(gy + y).get_unchecked_mut(gx + x) = level;
            }
        }
        modified |= 1u64 << group;
    }
    modified
}

fn last_position<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>,
    contexts: &mut [Context],
    offset: usize,
    shift: usize,
    side: usize,
    position: usize,
) -> (usize, u32) {
    let (prefix, suffix, bits) = if position < 4 {
        (position, 0, 0)
    } else {
        let bits = position.ilog2() - 1;
        (
            2 * (bits as usize + 1) + ((position >> bits) & 1),
            position & ((1 << bits) - 1),
            bits,
        )
    };
    let max = (side.ilog2() * 2 - 1) as usize;
    for bin in 0..(prefix + 1).min(max) {
        cabac.bin(&mut contexts[offset + (bin >> shift)], bin != prefix);
    }
    (suffix, bits)
}

fn bypass_bits<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: usize, width: u32) {
    if cfg!(r251_pack_cabac) {
        cabac.bypass_value(value, width);
        return;
    }
    if COUNT {
        cabac.count_bypass(width);
        return;
    }
    for shift in (0..width).rev() {
        cabac.bypass(value >> shift & 1 != 0);
    }
}

#[inline(always)]
fn remaining_bit_count(value: u32, rice: u32) -> u32 {
    let prefix = value >> rice;
    if prefix < 4 {
        prefix + 1 + rice
    } else {
        let remainder = value - (4 << rice);
        let start = rice + 1;
        let orders = (u64::from(remainder) + (1 << start)).ilog2() - start;
        6 + rice + 2 * orders
    }
}

fn write_remaining<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: u32, rice: u32) {
    if COUNT {
        cabac.count_bypass(remaining_bit_count(value, rice));
        return;
    }
    let prefix = value >> rice;
    for _ in 0..prefix.min(4) {
        cabac.bypass(true);
    }
    let mut remainder = value;
    let mut order = rice;
    if prefix >= 4 {
        remainder -= 4 << rice;
        order += 1;
        while remainder >= 1 << order {
            cabac.bypass(true);
            remainder -= 1 << order;
            order += 1;
        }
    }
    cabac.bypass(false);
    bypass_bits(cabac, remainder as usize, order);
}

#[cfg(test)]
mod tests {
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
}

#[cfg(r358_rate_replay)]
include!("residual_rate_replay.rs");
