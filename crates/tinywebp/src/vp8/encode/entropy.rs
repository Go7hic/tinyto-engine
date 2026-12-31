use super::super::{BAND, CATEGORY_PROBS, COEFF_TYPE_SIZE, COEFF_UPDATE, ZIGZAG};

/// VP8 boolean range writer. A pending interval can carry into a previous byte.
pub(super) struct Writer {
    bytes: Vec<u8>,
    span: u32,
    low: u32,
    pending: i32,
}

impl Writer {
    pub(super) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            span: 255,
            low: 0,
            pending: -24,
        }
    }

    pub(super) fn bit(&mut self, probability: u8, value: bool) {
        let split = 1 + (((self.span - 1) * u32::from(probability)) >> 8);
        if value {
            self.low += split;
            self.span -= split;
        } else {
            self.span = split;
        }
        let mut shift = (self.span as u8).leading_zeros();
        self.span <<= shift;
        self.pending += shift as i32;
        if self.pending >= 0 {
            let emit = shift - self.pending as u32;
            if self.low & (1 << (32 - emit)) != 0 {
                for previous in self.bytes.iter_mut().rev() {
                    let (value, carry) = previous.overflowing_add(1);
                    *previous = value;
                    if !carry {
                        break;
                    }
                }
            }
            self.bytes.push((self.low >> (24 - emit)) as u8);
            self.low = (self.low << emit) & 0x00ff_ffff;
            shift = self.pending as u32;
            self.pending -= 8;
        }
        self.low <<= shift;
    }

    pub(super) fn value(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.bit(128, value & (1 << shift) != 0);
        }
    }

    pub(super) fn delta(&mut self, value: i32, width: u8) {
        self.bit(128, value != 0);
        if value != 0 {
            self.value(value.unsigned_abs(), width);
            self.bit(128, value < 0);
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        self.value(0, 32);
        self.bytes
    }
}

pub(super) const COEFF_SIZE: usize = COEFF_TYPE_SIZE * 4;
pub(super) type Levels = [i16; 16];
pub(super) type Probabilities = [u8; COEFF_SIZE];

/// Code the EOB, zero/nonzero node, magnitude branch and sign of each coefficient.
pub(super) fn coefficients(
    values: &Levels,
    plane: usize,
    first: usize,
    mut neighbor: usize,
    mut branch: impl FnMut(usize, bool),
    mut literal: impl FnMut(u8, bool),
) -> bool {
    let Some(last) = (first..16).rfind(|&i| values[ZIGZAG[i]] != 0) else {
        branch(offset(plane, first, neighbor), false);
        return false;
    };
    let mut check_end = true;
    for i in first..=last {
        let base = offset(plane, i, neighbor);
        if check_end {
            branch(base, true);
        }
        let signed = values[ZIGZAG[i]];
        let magnitude = signed.unsigned_abs();
        branch(base + 1, magnitude != 0);
        if magnitude == 0 {
            check_end = false;
            neighbor = 0;
        } else {
            magnitude_bits(
                magnitude,
                |node, bit| branch(base + node, bit),
                &mut literal,
            );
            literal(128, signed < 0);
            check_end = true;
            neighbor = if magnitude == 1 { 1 } else { 2 };
        }
    }
    if last < 15 {
        branch(offset(plane, last + 1, neighbor), false);
    }
    true
}

pub(super) fn offset(plane: usize, i: usize, neighbor: usize) -> usize {
    plane * COEFF_TYPE_SIZE + 11 * (3 * BAND[i] + neighbor)
}

pub(super) fn magnitude_bits(
    magnitude: u16,
    mut branch: impl FnMut(usize, bool),
    mut literal: impl FnMut(u8, bool),
) {
    branch(2, magnitude > 1);
    if magnitude == 1 {
        return;
    }
    branch(3, magnitude >= 5);
    if magnitude < 5 {
        branch(4, magnitude != 2);
        if magnitude >= 3 {
            branch(5, magnitude == 4);
        }
        return;
    }
    let category = match magnitude {
        5..=6 => 0,
        7..=10 => 1,
        11..=18 => 2,
        19..=34 => 3,
        35..=66 => 4,
        _ => 5,
    };
    branch(6, category >= 2);
    if category < 2 {
        branch(7, category != 0);
    } else {
        let pair = (category - 2) / 2;
        branch(8, pair != 0);
        branch(9 + pair, category % 2 == 1);
    }
    let extra = magnitude - (3 + (2 << category));
    let table = CATEGORY_PROBS[category];
    for (i, &probability) in table.iter().enumerate() {
        literal(probability, extra & (1 << (table.len() - i - 1)) != 0);
    }
}

pub(super) struct Rate {
    lookup: [[f32; 2]; 256],
}

impl Rate {
    pub(super) fn new() -> Self {
        Self {
            lookup: std::array::from_fn(|p| {
                let zero = (p.max(1) as f32) / 256.0;
                [-zero.log2(), -(1.0 - zero).log2()]
            }),
        }
    }

    pub(super) fn bit(&self, probability: u8, value: bool) -> f32 {
        self.lookup[usize::from(probability)][usize::from(value)]
    }

    pub(super) fn block(
        &self,
        values: &Levels,
        plane: usize,
        first: usize,
        neighbor: usize,
        probabilities: &Probabilities,
    ) -> f32 {
        let mut model = 0.0;
        let mut other = 0.0;
        coefficients(
            values,
            plane,
            first,
            neighbor,
            |index, value| model += self.bit(probabilities[index], value),
            |p, value| other += self.bit(p, value),
        );
        model + other
    }

    pub(super) fn train(
        &self,
        counts: &[[u32; 2]; COEFF_SIZE],
        initial: &Probabilities,
    ) -> Probabilities {
        std::array::from_fn(|i| {
            let [zero, one] = counts[i];
            let total = zero + one;
            if total == 0 {
                return initial[i];
            }
            let base = (((u64::from(zero) << 8) + u64::from(total) / 2) / u64::from(total))
                .clamp(1, 255) as u8;
            let cost = |p| zero as f32 * self.bit(p, false) + one as f32 * self.bit(p, true);
            let mut estimate = base;
            let mut best_cost = cost(base);
            for cand in [base.saturating_sub(1).max(1), base.saturating_add(1).min(255)] {
                let c = cost(cand);
                if c < best_cost {
                    best_cost = c;
                    estimate = cand;
                }
            }
            let overhead = 8.0 + self.bit(COEFF_UPDATE[i], true) - self.bit(COEFF_UPDATE[i], false);
            if best_cost + overhead < cost(initial[i]) {
                estimate
            } else {
                initial[i]
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8::BoolReader;

    #[test]
    fn roundtrips_boolean_codes_with_carry() {
        let mut writer = Writer::new();
        let mut events = Vec::new();
        let mut state = 19u32;
        for i in 0..4096 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let p = (state >> 24) as u8;
            let bit = (state as u8) < (255 - p) || i % 11 == 0;
            writer.bit(p, bit);
            events.push((p, bit));
        }
        let output = writer.finish();
        let mut reader = BoolReader::new(&output);
        for (p, b) in events {
            assert_eq!(reader.flag(p), b);
        }
        assert!(reader.valid());
    }
}

impl Rate {
    fn nonzero(&self, base: usize, magnitude: u16, probabilities: &Probabilities) -> f32 {
        let mut model = 0.0;
        let mut fixed = 1.0; // Sign.
        magnitude_bits(
            magnitude,
            |node, bit| model += self.bit(probabilities[base + node], bit),
            |probability, bit| fixed += self.bit(probability, bit),
        );
        model + fixed
    }

    /// Optimize levels jointly with EOB and each coefficient's context transition.
    pub(super) fn trellis(
        &self,
        source: [f32; 16],
        step: [i32; 2],
        plane: usize,
        first: usize,
        context: usize,
        probabilities: &Probabilities,
        penalty: f32,
        minimum: f32,
    ) -> Levels {
        // Context 3 is an interior zero, which cannot carry an EOB symbol.
        // An interior zero must eventually be followed by a nonzero level.
        let mut next = [0.0, 0.0, 0.0, f32::INFINITY];
        let mut choice = [[None; 4]; 16];
        let mut empty = 0.0;
        for i in (first..16).rev() {
            let value = source[ZIGZAG[i]];
            let fixed_step = step[usize::from(i > 0)] as f32;
            let exact = value.abs() / fixed_step;
            let nearest = exact.round_ties_even().clamp(1.0, 2047.0) as u16;
            let mut cands = [0u16; 4];
            let mut n_cands = 0usize;
            if exact >= minimum {
                cands[0] = nearest;
                n_cands = 1;
                if nearest > 1 {
                    cands[n_cands] = nearest - 1;
                    n_cands += 1;
                }
                let boundary = match nearest {
                    3 => 1,
                    6 => 4,
                    8 => 6,
                    12 => 10,
                    _ => 0,
                };
                if boundary != 0 {
                    cands[n_cands] = boundary;
                    n_cands += 1;
                }
                if exact > f32::from(nearest) && nearest < 2047 && n_cands < 4 {
                    cands[n_cands] = nearest + 1;
                    n_cands += 1;
                }
            }
            let base_weight = if plane == 2 {
                // Chroma 4:2:0 bilinear upsampling preserves DC at full gain
                // while attenuating high-frequency chroma AC by ~2.5x in RGB MSE.
                if i == 0 {
                    0.46
                } else if i < 4 {
                    0.27
                } else {
                    0.18
                }
            } else if i == 0 {
                0.36
            } else if i < 4 {
                0.28
            } else {
                0.25
            };
            // Walsh-Hadamard Y2 (plane 1) has Parseval norm 1/16 vs 1/4 for 4x4 DCT.
            let weight = if plane == 1 {
                base_weight * 0.25
            } else {
                base_weight
            };
            let distortion = |magnitude: u16| {
                let error = value.abs() - f32::from(magnitude) * fixed_step;
                weight * error * error
            };
            let zero = distortion(0);
            empty += zero;
            let mut current = [0.0; 4];
            for ctx in 0..3 {
                let at = offset(plane, i, ctx);
                let mut best = (
                    zero + next[3] + penalty * self.bit(probabilities[at + 1], false),
                    0i16,
                );
                if n_cands > 0 {
                    let nonzero = penalty * self.bit(probabilities[at + 1], true);
                    for &candidate in &cands[..n_cands] {
                        let incoming = usize::from(candidate > 1) + 1;
                        let value_cost = distortion(candidate)
                            + next[incoming]
                            + nonzero
                            + penalty * self.nonzero(at, candidate, probabilities);
                        if value_cost < best.0 {
                            let level = if value < 0.0 {
                                -(candidate as i16)
                            } else {
                                candidate as i16
                            };
                            best = (value_cost, level);
                        }
                    }
                }
                if ctx == 0 {
                    current[3] = best.0;
                    choice[i][3] = Some(best.1);
                }
                let stop = empty + penalty * self.bit(probabilities[at], false);
                let go = best.0 + penalty * self.bit(probabilities[at], true);
                if go < stop {
                    current[ctx] = go;
                    choice[i][ctx] = Some(best.1);
                } else {
                    current[ctx] = stop;
                }
            }
            next = current;
        }
        let mut values = [0; 16];
        let mut ctx = context;
        for i in first..16 {
            let Some(level) = choice[i][ctx] else {
                break;
            };
            values[ZIGZAG[i]] = level;
            ctx = match level.unsigned_abs() {
                0 => 3,
                1 => 1,
                _ => 2,
            };
        }
        values
    }
}
