use super::*;

pub(super) const SHORT_SCANS: [Scan; 3] = [Scan::Diagonal, Scan::Horizontal, Scan::Vertical];
pub(super) const SHORT_SKIPS: [Option<bool>; 3] = [None, Some(false), Some(true)];
pub(super) const SHORT_RANGE: u16 = 384;

pub(super) fn residual_context_row(qp: u8, predicted: bool, chroma: bool) -> usize {
    (usize::from(predicted) * 2 + usize::from(chroma)) * 52 + usize::from(qp)
}

pub(super) fn transform_skip_index(skip: Option<bool>) -> usize {
    skip.map_or(0, |skip| 1 + usize::from(skip))
}

// Only for estimates starting at SHORT_RANGE with fresh contexts. A
// single coefficient cannot hide its sign and the sign bit is bypass-coded.
pub(super) struct ResidualPrefixes {
    pub(super) last: Box<[u32]>,
    pub(super) dc: [u8; 64],
}

pub(super) fn residual_prefixes<const N: usize>(
    qp: u8, predicted: bool, chroma: bool, skip: Option<bool>,
) -> Option<&'static ResidualPrefixes> {
    // The 4x4 block has three skip states, larger blocks have no flag.
    // Allocate only the sizes, planes and QPs reached in this process.
    pub(super) const ROWS: usize = 52 * 4 * 6;
    static PREFIXES: [std::sync::OnceLock<ResidualPrefixes>; ROWS] =
        [const { std::sync::OnceLock::new() }; ROWS];
    let slot = match (N, skip) {
        (4, _) => transform_skip_index(skip),
        (8, None) => 3,
        (16, None) => 4,
        (32, None) => 5,
        _ => return None,
    };
    let index = residual_context_row(qp, predicted, chroma) * 6 + slot;
    Some(PREFIXES[index].get_or_init(|| {
        let state = ResidualContexts::new(qp, false, predicted);
        let last = (0..N * N).map(|pos| {
            let mut contexts = state;
            let mut cabac = Cabac::counter(SHORT_RANGE);
            contexts.write_prefix::<N, true>(&mut cabac, !chroma, skip, [pos % N, pos / N]);
            cabac.count_checkpoint()
        }).collect::<Box<[_]>>();
        let mut levels = [[0; N]; N];
        let dc = std::array::from_fn(|level| {
            levels[0][0] = level as i32;
            let mut contexts = state;
            let mut cabac = Cabac::counter(SHORT_RANGE);
            contexts.write_block_with_prefix(&mut cabac, &levels, !chroma, Scan::Diagonal,
                skip, true, Some(&last), None);
            cabac.rounded_bits(SHORT_RANGE).try_into().unwrap()
        });
        ResidualPrefixes { last, dc }
    }))
}

pub(super) struct ShortRate<const N: usize>;

impl<const N: usize> ShortRate<N> {
    pub(super) const SCANS: usize = if N <= 8 { 3 } else { 1 };
    pub(super) const SKIPS: usize = if N == 4 { 3 } else { 1 };
    pub(super) const POSITIONS: usize = if N <= 8 { N * N } else { 1 };
    pub(super) const STRIDE: usize = 64 + (Self::POSITIONS - 1) * 7;

    pub(super) fn row(qp: u8, predicted: bool, chroma: bool, scan: Scan, skip: Option<bool>) -> usize {
        let group = residual_context_row(qp, predicted, chroma);
        let scan = if Self::SCANS == 1 { 0 } else { scan as usize };
        let skip = transform_skip_index(skip);
        ((group * Self::SCANS + scan) * Self::SKIPS + skip) * Self::STRIDE
    }

    pub(super) fn slot(position: usize, magnitude: usize) -> usize {
        if position == 0 { magnitude } else { 64 + (position - 1) * 7 + magnitude - 1 }
    }

    pub(super) fn table() -> &'static [u8] {
        static RATES: [std::sync::OnceLock<Box<[u8]>>; 4] =
            [const { std::sync::OnceLock::new() }; 4];
        RATES[(N.ilog2() - 2) as usize].get_or_init(|| {
            let mut rates = vec![0u8; 52 * 4 * Self::SCANS * Self::SKIPS * Self::STRIDE];
            let mut levels = [[0i32; N]; N];
            for predicted in [false, true] {
                for chroma in [false, true] {
                    for qp in 0..52 {
                        let start = ResidualContexts::new(qp, false, predicted);
                        for &scan in &SHORT_SCANS[..Self::SCANS] {
                            for &skip in &SHORT_SKIPS[..Self::SKIPS] {
                                let row = Self::row(qp, predicted, chroma, scan, skip);
                                for position in 0..Self::POSITIONS {
                                    let (x, y) = (position % N, position / N);
                                    let cap = if position == 0 { 64 } else { 8 };
                                    for magnitude in 1..cap {
                                        levels[y][x] = magnitude as i32;
                                        let mut contexts = start;
                                        let mut counter = Cabac::counter(SHORT_RANGE);
                                        contexts.write_block(&mut counter, &levels, !chroma, scan, skip, position == 0);
                                        rates[row + Self::slot(position, magnitude)] = counter.rounded_bits(SHORT_RANGE).try_into().unwrap();
                                    }
                                    levels[y][x] = 0;
                                }
                            }
                        }
                    }
                }
            }
            rates.into_boxed_slice()
        })
    }
}

impl ResidualRate {
    pub(super) fn short_residual_bits<const N: usize>(
        self, levels: &[[i32; N]; N], scan: Scan, skip: Option<bool>, active: i64, only_dc: bool,
    ) -> Option<i64> {
        if N != 4 && skip.is_some() { return None; }
        let (position, magnitude) = if only_dc {
            let magnitude = levels[0][0].unsigned_abs() as usize;
            if magnitude >= 64 { return None; }
            (0, magnitude)
        } else if N <= 8 && (3..=5).contains(&active) {
            // Two nonzero coefficients contribute at least six to this sum.
            let (position, level) = levels.iter().flatten().copied().enumerate().find(|&(_, v)| v != 0)?;
            (position, level.unsigned_abs() as usize)
        } else {
            return None;
        };
        let row = ShortRate::<N>::row(self.qp, self.predicted, self.chroma, scan, skip);
        let slot = ShortRate::<N>::slot(position, magnitude);
        Some(i64::from(ShortRate::<N>::table()[row + slot]))
    }
}

#[cfg(test)]
mod short_rate_tests {
    use super::*;

    fn compare<const N: usize>() {
        for chroma in [false, true] {
            for predicted in [false, true] {
                for qp in [0, 18, 21, 22, 23, 24, 32, 51] {
                    for &scan in &SHORT_SCANS {
                        for &skip in &SHORT_SKIPS[..ShortRate::<N>::SKIPS] {
                            for position in 0..ShortRate::<N>::POSITIONS {
                                let mut levels = [[0; N]; N];
                                let row = ShortRate::<N>::row(qp, predicted, chroma, scan, skip);
                                for magnitude in if position == 0 { [1usize, 3, 7, 23, 63] } else { [1, 2, 3, 5, 7] } {
                                    levels[position / N][position % N] = -(magnitude as i32);
                                    let mut contexts = ResidualContexts::new(qp, true, predicted);
                                    let mut cabac = Cabac::counter(SHORT_RANGE);
                                    contexts.write_block(&mut cabac, &levels, !chroma, scan, skip, position == 0);
                                    assert_eq!(i64::from(ShortRate::<N>::table()[row + ShortRate::<N>::slot(position, magnitude)]),
                                        cabac.rounded_bits(SHORT_RANGE));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn compare_prefix<const N: usize>() {
        for qp in [0u8, 20, 22, 24, 32, 51] {
            for seed in 1..=28u32 {
                let predicted = seed & 1 != 0;
                let chroma = seed & 2 != 0;
                let scan = SHORT_SCANS[seed as usize % 3];
                let skip = SHORT_SKIPS[seed as usize % ShortRate::<N>::SKIPS];
                let mut random = seed;
                let levels: [[i32; N]; N] = std::array::from_fn(|_| std::array::from_fn(|_| {
                    random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if (random >> 16) % 11 == 0 { ((random >> 16) % 23) as i32 - 11 } else { 0 }
                }));
                let mut direct = Cabac::counter(SHORT_RANGE);
                let mut cached = Cabac::counter(SHORT_RANGE);
                let contexts = ResidualContexts::new(qp, true, predicted);
                contexts.clone().write_block(&mut direct, &levels, !chroma, scan, skip, false);
                contexts.clone().write_block_with_prefix(&mut cached, &levels, !chroma, scan, skip, false,
                    residual_prefixes::<N>(qp, predicted, chroma, skip).map(|row| &*row.last), None);
                assert_eq!(direct.count_checkpoint(), cached.count_checkpoint());
            }
        }
    }

    #[test]
    fn cached_last_position_leaves_the_same_arithmetic_counter() {
        compare_prefix::<4>();
        compare_prefix::<8>();
        compare_prefix::<16>();
        compare_prefix::<32>();
    }

    fn compare_dc<const N: usize>() {
        for qp in 0..=51 {
            for predicted in [false, true] {
                for chroma in [false, true] {
                    for &skip in &SHORT_SKIPS[..ShortRate::<N>::SKIPS] {
                        let row = residual_prefixes::<N>(qp, predicted, chroma, skip).unwrap();
                        let mut levels = [[0; N]; N];
                        for (magnitude, &bits) in row.dc.iter().enumerate() {
                            for &scan in &SHORT_SCANS {
                                for hide in [false, true] {
                                    levels[0][0] = if hide { -(magnitude as i32) } else { magnitude as i32 };
                                    let mut state = ResidualContexts::new(qp, hide, predicted);
                                    let mut direct = Cabac::counter(SHORT_RANGE);
                                    state.write_block(&mut direct, &levels, !chroma, scan, skip, false);
                                    assert_eq!(i64::from(bits), direct.rounded_bits(SHORT_RANGE));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cached_dc_rates_match_full_scans_at_every_qp() {
        compare_dc::<4>();
        compare_dc::<8>();
        compare_dc::<16>();
        compare_dc::<32>();
        assert!(residual_prefixes::<8>(28, true, false, Some(true)).is_none());
    }

    #[test]
    fn short_rates_match_signed_coefficients_and_transform_flags() {
        compare::<4>();
        compare::<8>();
        compare::<16>();
        compare::<32>();
    }
}
