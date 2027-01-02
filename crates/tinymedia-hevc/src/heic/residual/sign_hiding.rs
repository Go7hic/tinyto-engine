use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::heic) enum Scan {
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

    pub(in crate::heic) const fn points(self) -> [(usize, usize); 16] {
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

    pub(in crate::heic) fn groups(self, size: usize) -> &'static [(usize, usize)] {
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

pub(super) const fn diagonal<const N: usize>(side: usize) -> [(usize, usize); N] {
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

pub(super) fn sign_span(scan: &[i32; 16]) -> Option<(usize, usize)> {
    let first = scan.iter().position(|&level| level != 0)?;
    let last = scan.iter().rposition(|&level| level != 0)?;
    (last - first >= 4).then_some((first, last))
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon", r182_sign_scan))))]
#[inline]
pub(super) fn sign_group_scalar<const N: usize>(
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
pub(super) const fn sign_scan_bits(scan: Scan) -> [[u32; 4]; 4] {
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
pub(super) const SIGN_SCAN_BITS: [[[u32; 4]; 4]; 3] = [
    sign_scan_bits(Scan::Diagonal),
    sign_scan_bits(Scan::Horizontal),
    sign_scan_bits(Scan::Vertical),
];

pub(super) const fn sign_points_u8(scan: Scan) -> [(u8, u8); 16] {
    let points = scan.points();
    let mut out = [(0, 0); 16];
    let mut i = 0;
    while i < 16 {
        out[i] = (points[i].0 as u8, points[i].1 as u8);
        i += 1;
    }
    out
}

pub(super) const SIGN_POINTS: [[(u8, u8); 16]; 3] = [
    sign_points_u8(Scan::Diagonal),
    sign_points_u8(Scan::Horizontal),
    sign_points_u8(Scan::Vertical),
];

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r182_sign_scan))]
#[inline]
pub(super) fn sign_group_neon<const N: usize>(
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

pub(super) trait TransformedCoeff: Copy {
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
pub(super) unsafe fn find_best_sign_flip_neon<const N: usize, T: TransformedCoeff>(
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
pub(super) unsafe fn find_best_sign_flip_neon_quad<const N: usize, T: TransformedCoeff>(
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
    pub(super) fn check<const N: usize>() {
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
            let scaling = crate::heic::transform::ScalingList::FLAT;
            hide_signs(&transformed, &mut dense, 64, scan, scaling);
            hide_signs_in(&transformed, &mut sparse, 64, scan, scaling, groups);
            assert_eq!(dense, sparse);
        }
    }
    check::<8>();
    check::<16>();
    check::<32>();
}

pub(in crate::heic) fn hide_signs<const N: usize>(
    transformed: &[[i64; N]; N],
    coefficients: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: crate::heic::transform::ScalingList,
) {
    let groups = u64::MAX >> (64 - (N / 4).pow(2));
    hide_signs_in(transformed, coefficients, step, scan, scaling, groups);
}

pub(in crate::heic) fn hide_signs_in<const N: usize>(
    transformed: &[[i64; N]; N],
    coefficients: &mut [[i32; N]; N],
    step: i64,
    scan: Scan,
    scaling: ScalingList,
    groups: u64,
) -> u64 {
    hide_signs_in_impl(transformed, coefficients, step, scan, scaling, groups)
}

pub(in crate::heic) fn hide_signs_in_i32<const N: usize>(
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
pub(super) fn hide_signs_in_impl<const N: usize, T: TransformedCoeff>(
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

pub(super) fn last_position<const COUNT: bool>(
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

pub(super) fn bypass_bits<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: usize, width: u32) {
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
pub(super) fn remaining_bit_count(value: u32, rice: u32) -> u32 {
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

pub(super) fn write_remaining<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: u32, rice: u32) {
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
