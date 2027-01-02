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


mod contexts;
mod sign_hiding;
#[cfg(test)]
mod tests;

use contexts::*;
pub(super) use contexts::ResidualContexts;
use sign_hiding::*;
pub(super) use sign_hiding::{hide_signs, hide_signs_in, hide_signs_in_i32, Scan};

mod residual_group_search;
use residual_group_search::*;
pub(super) use residual_group_search::ResidualGroupSearch;
mod residual_trellis;
use residual_trellis::*;
pub(super) use residual_trellis::LiveTrellis;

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


#[cfg(r358_rate_replay)]
mod residual_rate_replay;
#[cfg(r358_rate_replay)]
use residual_rate_replay::*;
