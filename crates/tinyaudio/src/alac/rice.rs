use super::bits::{Cost, Reader, Sink};
use super::{invalid, io, Config};

#[derive(Clone, Copy)]
struct History {
    mean: u32,
    factor: u32,
    limit: u32,
    after_zero_run: bool,
}

impl History {
    fn new(config: &Config, factor: u32) -> Self {
        Self {
            mean: config.initial_history,
            factor: config.history_multiplier * factor / 4,
            limit: config.rice_limit,
            after_zero_run: false,
        }
    }

    #[inline]
    fn parameter(&self) -> u32 {
        ((self.mean >> 9) + 3).ilog2().min(self.limit)
    }

    #[inline]
    fn update(&mut self, value: u32) {
        self.mean = if value > 65_535 {
            65_535
        } else {
            self.mean + value * self.factor - ((self.mean * self.factor) >> 9)
        };
        self.after_zero_run = false;
    }

    #[inline]
    fn zero_parameter(&self) -> u32 {
        (self.mean.leading_zeros() - 24 + ((self.mean + 16) >> 6)).min(self.limit)
    }

    #[inline]
    fn after_run(&mut self, run: u32) {
        self.mean = 0;
        self.after_zero_run = run < 65_535;
    }
}

#[inline(always)]
fn read_scalar(reader: &mut Reader<'_>, parameter: u32, bits: u32) -> io::Result<u32> {
    let Some(word) = reader.peek_word(9 + parameter) else {
        return read_scalar_tail(reader, parameter, bits);
    };
    let prefix = word.leading_ones().min(9);
    if prefix == 9 {
        reader.advance(9);
        return reader.read(bits);
    }
    if parameter == 1 {
        reader.advance(prefix + 1);
        return Ok(prefix);
    }
    // A zero in the first parameter - 1 bits is the short zero remainder.
    // In that case the low bit in the preview belongs to the next field.
    let suffix = (word << (prefix + 1)) >> (32 - parameter);
    let remainder = suffix.saturating_sub(1);
    reader.advance(prefix + parameter + u32::from(remainder != 0));
    Ok(prefix * ((1 << parameter) - 1) + remainder)
}

#[cold]
fn read_scalar_tail(reader: &mut Reader<'_>, parameter: u32, bits: u32) -> io::Result<u32> {
    let prefix = reader.prefix()?;
    if prefix == 9 {
        return reader.read(bits);
    }
    if parameter == 1 {
        return Ok(prefix);
    }
    let divisor = (1 << parameter) - 1;
    let leading = reader.read(parameter - 1)?;
    let remainder = if leading == 0 {
        0
    } else {
        (leading << 1) + reader.read(1)? - 1
    };
    Ok(prefix * divisor + remainder)
}

#[inline]
fn write_scalar(sink: &mut impl Sink, value: u32, parameter: u32, bits: u32) {
    let divisor = (1 << parameter) - 1;
    if value >= 9 * divisor {
        sink.put(0x1ff, 9);
        sink.put(value, bits);
    } else {
        let prefix = value / divisor;
        sink.put(((1 << prefix) - 1) << 1, prefix + 1);
        if parameter > 1 {
            let remainder = value - prefix * divisor;
            if remainder == 0 {
                sink.put(0, parameter - 1);
            } else {
                sink.put(remainder + 1, parameter);
            }
        }
    }
}

pub fn decode(
    reader: &mut Reader<'_>,
    config: &Config,
    factor: u32,
    len: usize,
    bits: u32,
) -> io::Result<Vec<i32>> {
    let mut result = Vec::with_capacity(len);
    let mut history = History::new(config, factor);
    while result.len() < len {
        let scalar = read_scalar(reader, history.parameter(), bits)?;
        let value = scalar
            .checked_add(u32::from(history.after_zero_run))
            .ok_or_else(|| invalid("ALAC residual overflow"))?;
        if ambiguous_value(scalar, value, bits) {
            return Err(invalid("unsupported ALAC residual"));
        }
        result.push(((value >> 1) ^ 0u32.wrapping_sub(value & 1)) as i32);
        history.update(value);
        if history.mean < 128 && result.len() < len {
            if history.mean == 0 {
                return Err(invalid("ambiguous ALAC zero-run history"));
            }
            let run = read_scalar(reader, history.zero_parameter(), 16)?;
            if run as usize > len - result.len() {
                return Err(invalid("ALAC zero run exceeds the frame"));
            }
            result.resize(result.len() + run as usize, 0);
            history.after_run(run);
        }
    }
    Ok(result)
}

pub fn encode(
    sink: &mut impl Sink,
    config: &Config,
    factor: u32,
    residual: &[i32],
    bits: u32,
) -> bool {
    encode_from(sink, History::new(config, factor), residual, bits, 0)
}

#[inline]
fn encode_from(
    sink: &mut impl Sink,
    mut history: History,
    residual: &[i32],
    bits: u32,
    mut at: usize,
) -> bool {
    while at < residual.len() {
        let sample = residual[at];
        let value = ((sample << 1) ^ (sample >> 31)) as u32;
        let scalar = value.wrapping_sub(u32::from(history.after_zero_run));
        if ambiguous_value(scalar, value, bits) {
            return false;
        }
        write_scalar(sink, scalar, history.parameter(), bits);
        at += 1;
        history.update(value);
        if history.mean < 128
            && at < residual.len()
            && !write_run(sink, &mut history, residual, &mut at)
        {
            return false;
        }
    }
    true
}

fn zero_run_end(residual: &[i32], mut at: usize) -> usize {
    while residual.get(at) == Some(&0) {
        at += 1;
    }
    at
}

#[inline]
fn write_run(
    sink: &mut impl Sink,
    history: &mut History,
    residual: &[i32],
    at: &mut usize,
) -> bool {
    if history.mean == 0 {
        return false;
    }
    let end = zero_run_end(residual, *at);
    let run = (end - *at) as u32;
    write_scalar(sink, run, history.zero_parameter(), 16);
    history.after_run(run);
    *at = end;
    true
}

pub fn cost(config: &Config, factor: u32, residual: &[i32], bits: u32) -> Option<usize> {
    let mut cost = Cost(0);
    encode(&mut cost, config, factor, residual, bits).then_some(cost.0)
}

#[inline]
fn scalar_cost(value: u32, parameter: u32, bits: u32) -> usize {
    let divisor = (1 << parameter) - 1;
    if value >= 9 * divisor {
        return (9 + bits) as usize;
    }
    // A nonzero remainder uses one extra bit. Rounding the quotient up
    // accounts for it, and the escape check bounds the addition.
    (value.div_ceil(divisor) + parameter) as usize
}

pub fn factor_costs<const N: usize>(
    config: &Config,
    factors: [u32; N],
    residual: &[i32],
    bits: u32,
) -> [Option<usize>; N] {
    let mut histories = factors.map(|factor| History::new(config, factor));
    let mut costs = [0; N];
    let mut at = 0;
    let mut after_run = false;
    while at < residual.len() {
        let sample = residual[at];
        let value = ((sample << 1) ^ (sample >> 31)) as u32;
        let scalar = value.wrapping_sub(u32::from(after_run));
        if ambiguous_value(scalar, value, bits) {
            return [None; N];
        }
        let mut previous_parameter = 0;
        let mut previous_cost = 0;
        for (history, cost) in histories.iter_mut().zip(&mut costs) {
            let parameter = history.parameter();
            if parameter != previous_parameter {
                previous_cost = scalar_cost(scalar, parameter, bits);
                previous_parameter = parameter;
            }
            *cost += previous_cost;
            history.update(value);
        }
        at += 1;
        after_run = false;
        if at == residual.len() || histories.iter().all(|history| history.mean >= 128) {
            continue;
        }
        if histories
            .iter()
            .all(|history| (1..128).contains(&history.mean))
        {
            let end = zero_run_end(residual, at);
            let run = (end - at) as u32;
            for (history, cost) in histories.iter_mut().zip(&mut costs) {
                *cost += scalar_cost(run, history.zero_parameter(), 16);
                history.after_run(run);
            }
            at = end;
            after_run = run < 65_535;
        } else {
            // Once the factors disagree on a run, their cursor positions may
            // diverge. Finish each factor from its own accumulated state.
            return std::array::from_fn(|index| {
                let mut history = histories[index];
                let mut cost = Cost(costs[index]);
                let mut at = at;
                if history.mean < 128 && !write_run(&mut cost, &mut history, residual, &mut at) {
                    return None;
                }
                encode_from(&mut cost, history, residual, bits, at).then_some(cost.0)
            });
        }
    }
    costs.map(Some)
}

// Apple and FFmpeg differ at the unsigned history clamp boundary following a
// zero run. Exclude that value and the signed 32-bit endpoint from candidates.
#[inline]
fn ambiguous_value(scalar: u32, value: u32, bits: u32) -> bool {
    value == u32::MAX || (bits < 32 && value >= 1 << bits) || (scalar == 65_535 && value == 65_536)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_lookahead_consumes_the_same_bits_as_the_tail_path() {
        for parameter in 1..=14 {
            let divisor = (1 << parameter) - 1;
            for prefix in 0..=9 {
                for remainder in [0, 1, divisor - 1] {
                    let value = prefix * divisor + remainder;
                    for offset in 0..8 {
                        for has_following_field in [false, true] {
                            let mut writer = super::super::bits::Writer::new(0);
                            writer.put(0, offset);
                            write_scalar(&mut writer, value, parameter, 32);
                            if has_following_field {
                                writer.put(u32::MAX, 32);
                            }
                            let data = writer.finish();
                            let mut fast = Reader::new(&data);
                            let mut slow = Reader::new(&data);
                            fast.read(offset).unwrap();
                            slow.read(offset).unwrap();
                            assert_eq!(read_scalar(&mut fast, parameter, 32).unwrap(), value);
                            assert_eq!(read_scalar_tail(&mut slow, parameter, 32).unwrap(), value);
                            assert_eq!(fast.position(), slow.position());
                            if has_following_field {
                                assert_eq!(fast.read(32).unwrap(), u32::MAX);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_costs_match_individual_encodes_across_zero_runs() {
        let cases: &[&[i32]] = &[
            &[],
            &[0; 16],
            &[0, 0, 32_768, 5, 0, 0],
            &[1, 0, 3, 0, -4, 0, 0, 50, 70, 0],
            &[2_500, 120, 0, 7, -33, -2, 0, 1, 0, 0, 65_535],
            &[i32::MIN, 0, i32::MAX],
        ];
        for initial_history in [0, 10, 80, 128, 255] {
            let config = Config {
                frame_len: 4096,
                depth: 24,
                history_multiplier: 40,
                initial_history,
                rice_limit: 14,
                channels: 2,
                sample_rate: 192_000,
            };
            for bits in [8, 16, 17, 25, 32] {
                for residual in cases {
                    let prefix_factors = [2, 3, 4, 5, 6];
                    assert_eq!(
                        factor_costs(&config, prefix_factors, residual, bits),
                        prefix_factors.map(|factor| cost(&config, factor, residual, bits))
                    );
                    let finalist_factors = [0, 7];
                    assert_eq!(
                        factor_costs(&config, finalist_factors, residual, bits),
                        finalist_factors.map(|factor| cost(&config, factor, residual, bits))
                    );
                }
            }
        }
    }
}
