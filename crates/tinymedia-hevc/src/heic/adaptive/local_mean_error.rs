use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct EarlyZero {
    pub(super) estimated_bits: i64,
    pub(super) mean_milli: i64,
}

pub(super) fn early_zero_setting(role: u8) -> Option<EarlyZero> {
    (crate::scoped_once!(Option<(u8, EarlyZero)>, || {
        let raw = crate::preset::tuning_var("R318_EARLY_ZERO").ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        let estimated_bits = fields.next()?.parse::<i64>().ok()?.clamp(1, 24);
        let mean_milli = fields.next()?.parse::<i64>().ok()?.clamp(0, 3000);
        fields.next().is_none().then_some((roles, EarlyZero { estimated_bits, mean_milli }))
    })).filter(|(roles, _)| roles & role != 0).map(|(_, policy)| policy)
}

pub(super) fn prediction_only_error<const N: usize>(
    residual: &[[i32; N]; N], policy: EarlyZero, lambda: i64, ceiling: i64,
) -> Option<i64> {
    if ceiling <= lambda {
        return None;
    }
    let limit = (policy.estimated_bits * lambda).min(ceiling - lambda - 1);
    let mut error = 0;
    for row in residual {
        // The full encoder calls this only with eight-bit residuals.
        // A row of at most 32 values has squared sum below 2,081,000.
        let row_error = row.iter().map(|&value| value * value).sum::<i32>();
        error += i64::from(row_error);
        if error > limit {
            return None;
        }
    }
    let mean_limit = policy.mean_milli * (N * N) as i64;
    // In each 4×4 tile, the squared sum is at most 16 times
    // the sum of squares. When this bound fits, skip the second scan.
    if error * 1000 <= mean_limit {
        return Some(error);
    }
    (tile_mean_error::<N>(|x, y| residual[y][x]) * 1000 <= mean_limit * 16).then_some(error)
}

#[test]
fn early_zero_keeps_low_frequency_residuals() {
    let policy = EarlyZero { estimated_bits: 8, mean_milli: 500 };
    let alternating = std::array::from_fn::<_, 8, _>(|y| {
        std::array::from_fn::<_, 8, _>(|x| if (x + y) % 2 == 0 { 1 } else { -1 })
    });
    assert_eq!(prediction_only_error(&alternating, policy, 16, i64::MAX), Some(64));
    assert_eq!(prediction_only_error(&[[1; 8]; 8], policy, 16, i64::MAX), None);
    assert_eq!(prediction_only_error(&alternating, policy, 16, 80), None);
}

pub(super) fn local_motion_dc_percent() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R318_LOCAL_DC").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(0).clamp(0, 200))
}

pub(super) fn local_omission_milli() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R318_OMIT_LOCAL").ok()
        .and_then(|value| value.parse::<i64>().ok()).map(|n| n.clamp(0, 3000)))
}

pub(super) fn tile_mean_error<const N: usize>(error: impl Fn(usize, usize) -> i32) -> i64 {
    let mut energy = 0;
    for top in (0..N).step_by(4) {
        for left in (0..N).step_by(4) {
            let mut sum = 0;
            for y in top..top + 4 {
                for x in left..left + 4 {
                    sum += error(x, y);
                }
            }
            energy += i64::from(sum).pow(2);
        }
    }
    // The square of the mean multiplied by the tile area is sum² / 16.
    // Keep the numerator so a distortion threshold preserves fractions.
    energy
}

pub(super) fn local_omission_preserves_mean<const N: usize>(
    source: &[[i32; N]; N], predicted: &[[i32; N]; N], reconstructed: &[[i32; N]; N],
    limit_milli: Option<i64>,
) -> bool {
    let Some(milli) = limit_milli else { return true; };
    let before = tile_mean_error::<N>(|x, y| source[y][x] - reconstructed[y][x]);
    let after = tile_mean_error::<N>(|x, y| source[y][x] - predicted[y][x]);
    (after - before) * 1000 <= milli * (N * N * 16) as i64
}

#[cfg(test)]
#[test]
fn opposite_tile_means_survive_a_zero_block_mean() {
    let difference = |x, _| if x < 4 { 3 } else { -3 };
    assert_eq!(residual_moments::<8>(difference)[1], 0);
    assert_eq!(tile_mean_error::<8>(difference), 64 * 9 * 16);
}
