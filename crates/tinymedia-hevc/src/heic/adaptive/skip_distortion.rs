use super::*;

#[derive(Clone, Copy)]
pub(super) struct SkipDistortion {
    pub(super) mean_milli: [i64; 2],
    pub(super) tile_milli: [i64; 2],
    pub(super) tile_bias_milli: [i64; 2],
}

impl SkipDistortion {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, SkipDistortion)>, || {
            let value = crate::preset::tuning_var("R238_SKIP_DISTORTION").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let mut mse = || fields.next()?.parse::<i64>().ok().filter(|&v| (1..=32_000).contains(&v));
            let mean_milli = [mse()?, mse()?];
            let tile_milli = [mse()?, mse()?];
            let tile_bias_milli = match (fields.next(), fields.next()) {
                (None, None) => [0; 2],
                (Some(luma), Some(chroma)) => {
                    let limit = |value: &str| value.parse::<i64>().ok().filter(|v| (0..=4_000).contains(v));
                    [limit(luma)?, limit(chroma)?]
                }
                _ => return None,
            };
            Some((roles, Self { mean_milli, tile_milli, tile_bias_milli }))
        }))?;
        (roles & role != 0).then_some(policy)
    }

    pub(super) fn limit(self, original: i64, side: usize, chroma: bool) -> i64 {
        original.min((side * side) as i64 * self.mean_milli[usize::from(chroma)] / 1000)
    }

    pub(super) fn measure(
        self, side: usize, chroma: bool, limit: i64,
        difference: impl Fn(usize, usize) -> i32,
    ) -> Option<(i64, i64)> {
        let plane = usize::from(chroma);
        let tile = (8 >> plane).min(side);
        let area = (tile * tile) as i64;
        let limit = self.limit(limit, side, chroma);
        let tile_limit = area * self.tile_milli[plane] / 1000;
        let bias_limit = self.tile_bias_milli[plane];
        let mut error = 0i64;
        let mut bias = 0i64;
        for top in (0..side).step_by(tile) {
            for left in (0..side).step_by(tile) {
                let mut tile_error = 0i64;
                let mut tile_bias = 0i64;
                for y in top..top + tile {
                    for x in left..left + tile {
                        let delta = i64::from(difference(x, y));
                        tile_error += delta * delta;
                        tile_bias += delta;
                    }
                }
                error += tile_error;
                bias += tile_bias;
                if error > limit || tile_error > tile_limit
                    || (bias_limit != 0 && 1000 * tile_bias.abs() > area * bias_limit)
                {
                    return None;
                }
            }
        }
        Some((error, bias))
    }
}

#[cfg(test)]
#[test]
fn skip_tile_cap_rejects_a_local_error_hidden_by_the_average() {
    let guard = SkipDistortion {
        mean_milli: [2_500, 1_500], tile_milli: [4_000, 2_000], tile_bias_milli: [0; 2],
    };
    assert_eq!(guard.limit(10_000, 16, false), 640);
    assert_eq!(guard.measure(16, false, 10_000, |_, _| 1), Some((256, 256)));
    assert_eq!(guard.measure(16, false, 10_000, |x, y| if x < 8 && y < 8 { 3 } else { 0 }), None);
    assert_eq!(guard.measure(16, false, 255, |_, _| 1), None);
}

#[cfg(test)]
#[test]
fn opposite_color_errors_cannot_hide_tile_bias() {
    let guard = SkipDistortion {
        mean_milli: [2_000, 2_000], tile_milli: [4_000, 2_000], tile_bias_milli: [0, 750],
    };
    assert_eq!(guard.measure(8, true, 200, |x, _| if x < 4 { -1 } else { 1 }), None);
    assert_eq!(guard.measure(8, true, 200, |x, _| if x % 2 == 0 { -1 } else { 1 }), Some((64, 0)));
}
