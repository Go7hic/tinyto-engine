#[cfg(r353_quant_rows)]
#[path = "quantization_rows_neon.rs"]
pub(super) mod vector_rows;

use super::QUANT_ODD_SCALES;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub(super) struct LevelBounds {
    pub one: u32,
    pub check_adjacent: u32,
}

impl LevelBounds {
    fn new(step: i64, dead_zone: bool, rdoq: bool) -> Self {
        let round = if dead_zone { step / 512 * 171 } else { step / 2 };
        let (mut one, mut check_adjacent) = (step - round, 2 * step - round);
        if rdoq {
            let square = step * step;
            let zero_to_one = (square + 2 * square / 12 + 2 * step - 1) / (2 * step);
            let one_to_two = (3 * square + 3 * square / 12 - 2 * square / 12) / (2 * step) + 1;
            // At a tie the quantizer keeps the initial level. The initial
            // level-one band can be shortened by either adjacent candidate.
            one = one.max(zero_to_one);
            check_adjacent = check_adjacent.min(one_to_two);
        }
        Self { one: one as u32, check_adjacent: check_adjacent as u32 }
    }
}

#[inline(always)]
pub(super) fn enabled() -> bool {
    crate::preset::hot_tuning().quant_bands_enabled()
}

pub(super) fn for_step(base_step: i64, dead_zone: bool, rdoq: bool) -> Option<&'static [LevelBounds; 256]> {
    const EXPONENTS: usize = 24;
    const ROUNDING_MODES: usize = 4;
    const SLOTS: usize = QUANT_ODD_SCALES.len() * EXPONENTS * ROUNDING_MODES;
    static TABLES: [OnceLock<[LevelBounds; 256]>; SLOTS] = [const { OnceLock::new() }; SLOTS];

    let unit = base_step / 16;
    if base_step % 16 != 0 || unit < 640 || base_step > i64::from(i32::MAX) / 32 {
        return None;
    }
    let exponent = unit.trailing_zeros() as usize;
    if exponent >= EXPONENTS {
        return None;
    }
    let odd = QUANT_ODD_SCALES.iter().position(|&q| q == (unit as u64 >> exponent))?;
    let mode = usize::from(dead_zone) + 2 * usize::from(rdoq);
    let table = &TABLES[(odd * EXPONENTS + exponent) * ROUNDING_MODES + mode];
    Some(table.get_or_init(|| std::array::from_fn(|factor| {
        LevelBounds::new(unit * factor.max(16) as i64, dead_zone, rdoq)
    })))
}

#[cfg(test)]
#[test]
fn zero_and_one_bands_match_the_scalar_quantizer_at_transitions() {
    use super::{choose_level, choose_level_fast};

    for side in [4, 8, 16, 32] {
        for qp in 0..=51 {
            let scale = [40, 45, 51, 57, 64, 72][qp % 6] << (qp / 6);
            let base = 64 * side * scale;
            for (dead_zone, rdoq) in [(false, false), (true, false), (false, true), (true, true)] {
                let table = for_step(base, dead_zone, rdoq).unwrap();
                assert!(table[16..].windows(2).all(|pair| pair[0].one <= pair[1].one));
                for (factor, bounds) in table.iter().enumerate().skip(16) {
                    let step = base * factor as i64 / 16;
                    let round = if dead_zone { step / 512 * 171 } else { step / 2 };
                    let one = i64::from(bounds.one);
                    let adjacent = i64::from(bounds.check_adjacent);
                    assert!(one < adjacent);
                    for value in [one - 2, one - 1, one, one + 1, adjacent - 2, adjacent - 1] {
                        let level = (value + round) / step;
                        let expect = i64::from(value >= one);
                        if rdoq && level != 0 {
                            assert_eq!(choose_level(value, level, step), expect);
                            assert_eq!(choose_level_fast(value, level, step), expect);
                        } else {
                            assert_eq!(level, expect);
                        }
                    }
                }
            }
        }
    }
}
