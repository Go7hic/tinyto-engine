use super::*;

#[cfg(any(test, not(target_arch = "aarch64")))]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn texture_stats_scalar<const N: usize>(
    planes: [&[[i32; N]; N]; 3],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 8] {
    let mut totals = [0; 8];
    for row in y..y + side {
        for column in x..x + side {
            let [source, current, candidate] = planes.map(|p| p[row][column]);
            let values = [source, current, candidate, source * source,
                current * current, candidate * candidate, source * current, source * candidate];
            for (sum, value) in totals.iter_mut().zip(values) {
                *sum += value;
            }
        }
    }
    totals
}

#[cfg(any(test, not(target_arch = "aarch64")))]
pub(super) fn texture_stats_ref_scalar<const N: usize>(
    source_plane: &[[i32; N]; N],
    current_plane: &[[i32; N]; N],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 5] {
    let mut totals = [0; 5];
    for row in y..y + side {
        for column in x..x + side {
            let source = source_plane[row][column];
            let current = current_plane[row][column];
            totals[0] += source;
            totals[1] += current;
            totals[2] += source * source;
            totals[3] += current * current;
            totals[4] += source * current;
        }
    }
    totals
}

#[cfg(any(test, not(target_arch = "aarch64")))]
pub(super) fn texture_stats_trial_scalar<const N: usize>(
    source_plane: &[[i32; N]; N],
    candidate_plane: &[[i32; N]; N],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 3] {
    let mut totals = [0; 3];
    for row in y..y + side {
        for column in x..x + side {
            let source = source_plane[row][column];
            let candidate = candidate_plane[row][column];
            totals[0] += candidate;
            totals[1] += candidate * candidate;
            totals[2] += source * candidate;
        }
    }
    totals
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(super) fn texture_stats<const N: usize>(
    planes: [&[[i32; N]; N]; 3],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 8] {
    use std::arch::aarch64::{vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1q_s32, vmlaq_s32};

    assert!(x + side <= N && y + side <= N && side % 4 == 0);
    // The guard's tiles are at most 16×16 and have at most 10-bit
    // samples. The products and accumulated sums fit in signed lanes.
    unsafe {
        let mut sum = [vdupq_n_s32(0); 8];
        for row in y..y + side {
            for column in (x..x + side).step_by(4) {
                let [source, current, candidate] =
                    planes.map(|p| vld1q_s32(p[row].as_ptr().add(column)));
                sum[0] = vaddq_s32(sum[0], source);
                sum[1] = vaddq_s32(sum[1], current);
                sum[2] = vaddq_s32(sum[2], candidate);
                sum[3] = vmlaq_s32(sum[3], source, source);
                sum[4] = vmlaq_s32(sum[4], current, current);
                sum[5] = vmlaq_s32(sum[5], candidate, candidate);
                sum[6] = vmlaq_s32(sum[6], source, current);
                sum[7] = vmlaq_s32(sum[7], source, candidate);
            }
        }
        sum.map(|accumulator| vaddvq_s32(accumulator))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn texture_stats_ref<const N: usize>(
    source_plane: &[[i32; N]; N],
    current_plane: &[[i32; N]; N],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 5] {
    use std::arch::aarch64::{vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1q_s32, vmlaq_s32};

    assert!(x + side <= N && y + side <= N && side % 4 == 0);
    unsafe {
        let mut sum = [vdupq_n_s32(0); 5];
        for row in y..y + side {
            for column in (x..x + side).step_by(4) {
                let source = vld1q_s32(source_plane[row].as_ptr().add(column));
                let current = vld1q_s32(current_plane[row].as_ptr().add(column));
                sum[0] = vaddq_s32(sum[0], source);
                sum[1] = vaddq_s32(sum[1], current);
                sum[2] = vmlaq_s32(sum[2], source, source);
                sum[3] = vmlaq_s32(sum[3], current, current);
                sum[4] = vmlaq_s32(sum[4], source, current);
            }
        }
        sum.map(|accumulator| vaddvq_s32(accumulator))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn texture_stats_trial<const N: usize>(
    source_plane: &[[i32; N]; N],
    candidate_plane: &[[i32; N]; N],
    [x, y]: [usize; 2],
    side: usize,
) -> [i32; 3] {
    use std::arch::aarch64::{vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1q_s32, vmlaq_s32};

    assert!(x + side <= N && y + side <= N && side % 4 == 0);
    unsafe {
        let mut sum = [vdupq_n_s32(0); 3];
        for row in y..y + side {
            for column in (x..x + side).step_by(4) {
                let source = vld1q_s32(source_plane[row].as_ptr().add(column));
                let candidate = vld1q_s32(candidate_plane[row].as_ptr().add(column));
                sum[0] = vaddq_s32(sum[0], candidate);
                sum[1] = vmlaq_s32(sum[1], candidate, candidate);
                sum[2] = vmlaq_s32(sum[2], source, candidate);
            }
        }
        sum.map(|accumulator| vaddvq_s32(accumulator))
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) use texture_stats_scalar as texture_stats;
#[cfg(not(target_arch = "aarch64"))]
pub(super) use texture_stats_ref_scalar as texture_stats_ref;
#[cfg(not(target_arch = "aarch64"))]
pub(super) use texture_stats_trial_scalar as texture_stats_trial;

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn texture_tile_sums_match_scalar() {
    let planes: [[[i32; 32]; 32]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|y| std::array::from_fn(|x| {
            (i as i32 * 357 + y as i32 * 647 + x as i32 * 73) & 1023
        }))
    });
    let refs = [&planes[0], &planes[1], &planes[2]];
    for side in [4, 8, 16] {
        for y in (0..32).step_by(side) {
            for x in (0..32).step_by(side) {
                assert_eq!(texture_stats(refs, [x, y], side), texture_stats_scalar(refs, [x, y], side));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn split_texture_tile_sums_match_combined() {
    let planes: [[[i32; 32]; 32]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|y| std::array::from_fn(|x| {
            (i as i32 * 511 + y as i32 * 293 + x as i32 * 97) & 1023
        }))
    });
    let refs = [&planes[0], &planes[1], &planes[2]];
    for side in [4, 8, 16] {
        for y in (0..32).step_by(side) {
            for x in (0..32).step_by(side) {
                let [s0, s1, s2, v0, v1, v2, c01, c02] = texture_stats(refs, [x, y], side);
                assert_eq!(texture_stats_ref(&planes[0], &planes[1], [x, y], side), [s0, s1, v0, v1, c01]);
                assert_eq!(texture_stats_trial(&planes[0], &planes[2], [x, y], side), [s2, v2, c02]);
            }
        }
    }
}
