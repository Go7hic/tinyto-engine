use super::*;

pub(super) const CACHED_DC_LEVELS: usize = 16;

std::thread_local! {
    static LIVE_DC_RATES: std::cell::RefCell<[[u16; CACHED_DC_LEVELS]; 6]> =
        const { std::cell::RefCell::new([[0; CACHED_DC_LEVELS]; 6]) };
}

pub(super) fn live_dc_enabled() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R358_LIVE_DC").as_deref() == Ok("1"))
}

pub(super) fn clear_live_dc_rates() {
    if live_dc_enabled() {
        LIVE_DC_RATES.with_borrow_mut(|rates| rates.fill([0; CACHED_DC_LEVELS]));
    }
}

pub(super) fn live_count_residual<const N: usize>(
    levels: &[[i32; N]; N], chroma: bool, scan: Scan, skip: Option<bool>, only_dc: bool,
) -> Option<i64> {
    let count = || {
        let (contexts, range) = live_residual_seed(chroma)?;
        Some(count_residual(contexts, range, levels, !chroma, scan, skip, only_dc))
    };
    if !matches!(N, 8 | 16 | 32) || !only_dc || skip.is_some() || !live_dc_enabled() {
        return count();
    }
    let level = levels[0][0].unsigned_abs() as usize;
    if level >= CACHED_DC_LEVELS || level == 0 {
        return count();
    }
    // A DC-only transform codes the same position and uses one bypass sign bit
    // for either sign. Its arithmetic model stays fixed during this CTU.
    let row = (N.ilog2() as usize - 3) * 2 + usize::from(chroma);
    LIVE_DC_RATES.with_borrow_mut(|rates| {
        let rate = &mut rates[row][level];
        if *rate == 0 {
            let measured = count()?;
            *rate = u16::try_from(measured + 1).unwrap();
        }
        Some(i64::from(*rate) - 1)
    })
}

#[cfg(test)]
#[test]
fn dc_only_live_rate_uses_magnitude_for_each_scan() {
    pub(super) fn compare<const N: usize>() {
        for qp in [0, 16, 23, 32, 51] {
            for predicted in [false, true] {
                let mut context = ResidualContexts::new(qp, true, predicted);
                let mut levels = [[0; N]; N];
                levels[0][0] = 4;
                levels[0][2] = -1;
                let mut writer = Cabac::counter(384);
                context.write_block(&mut writer, &levels, true, Scan::Diagonal, None, false);
                levels[0][2] = 0;
                for luma in [false, true] {
                    for range in [256, 301, 384, 510] {
                        for level in 1..CACHED_DC_LEVELS as i32 {
                            levels[0][0] = level;
                            let bits = count_residual(context, range, &levels, luma, Scan::Diagonal, None, true);
                            levels[0][0] = -level;
                            for scan in [Scan::Diagonal, Scan::Vertical, Scan::Horizontal] {
                                assert_eq!(count_residual(context, range, &levels, luma, scan, None, true), bits);
                            }
                        }
                    }
                }
            }
        }
    }
    compare::<8>();
    compare::<16>();
    compare::<32>();
}
