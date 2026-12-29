use super::bits::{signed, Reader, Sink};
use super::{invalid, io};

// At this width the sample difference is smaller than 2^25. With a shift
// of at least one and at most 30 taps, the correction is at most 30 * 2^24.
// The residual stays within that bound or its original magnitude because
// each correction has the same sign and adaptation stops at a sign change.
const MAX_BOUNDED_WIDTH: u32 = 25;
const DYNAMIC_ORDER: usize = 0;

#[derive(Clone)]
pub struct Predictor {
    pub mode: u32,
    pub shift: u32,
    pub factor: u32,
    // The packet stores the coefficient for the most recent sample first.
    pub coefficients: Vec<i16>,
}

impl Predictor {
    pub fn read(reader: &mut Reader<'_>, frames: usize) -> io::Result<Self> {
        let mode = reader.read(4)?;
        let shift = reader.read(4)?;
        let factor = reader.read(3)?;
        let order = reader.read(5)? as usize;
        if !matches!(mode, 0 | 15) || shift == 0 || (order != 31 && order >= frames) {
            return Err(invalid("unsupported ALAC predictor"));
        }
        let coefficients = (0..order)
            .map(|_| reader.read(16).map(|value| value as i16))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            mode,
            shift,
            factor,
            coefficients,
        })
    }

    pub fn write(&self, writer: &mut impl Sink) {
        writer.put(self.mode, 4);
        writer.put(self.shift, 4);
        writer.put(self.factor, 3);
        writer.put(self.coefficients.len() as u32, 5);
        for &value in &self.coefficients {
            writer.put(value as u32, 16);
        }
    }

    pub fn header_bits(&self) -> usize {
        16 * (1 + self.coefficients.len())
    }

    pub fn restore(&self, mut residual: Vec<i32>, width: u32) -> Option<Vec<i32>> {
        if self.mode == 15 {
            integrate(&mut residual, width);
        }
        let order = self.coefficients.len();
        if order == 0 {
            return Some(residual);
        }
        if order == 31 {
            integrate(&mut residual, width);
            return Some(residual);
        }
        // The Rice decoder returns signed residuals of this width, and each
        // reconstructed sample is sign-extended to the same width below.
        if width <= MAX_BOUNDED_WIDTH {
            match order {
                1 => self.restore_lpc::<true, 1>(&mut residual, width)?,
                2 => self.restore_lpc::<true, 2>(&mut residual, width)?,
                4 => self.restore_lpc::<true, 4>(&mut residual, width)?,
                6 => self.restore_lpc::<true, 6>(&mut residual, width)?,
                8 => self.restore_lpc::<true, 8>(&mut residual, width)?,
                _ => self.restore_lpc::<true, DYNAMIC_ORDER>(&mut residual, width)?,
            }
        } else {
            self.restore_lpc::<false, DYNAMIC_ORDER>(&mut residual, width)?;
        }
        Some(residual)
    }

    fn restore_lpc<const BOUNDED: bool, const ORDER: usize>(
        &self,
        residual: &mut [i32],
        width: u32,
    ) -> Option<()> {
        let order = if ORDER == DYNAMIC_ORDER {
            self.coefficients.len()
        } else {
            ORDER
        };
        let warmup_len = (order + 1).min(residual.len());
        integrate(&mut residual[..warmup_len], width);
        let mut state = Filter::new(self);
        for at in warmup_len..residual.len() {
            let (history, remaining) = residual.split_at_mut(at);
            let window = &history[at - warmup_len..];
            let error = remaining[0];
            let sample = state.project::<ORDER>(window)?.wrapping_add(error);
            state.adapt::<BOUNDED, ORDER>(window, error)?;
            remaining[0] = signed(sample, width);
        }
        Some(())
    }

    pub fn residual(&self, samples: &[i32], width: u32) -> Option<Vec<i32>> {
        // A trial matrix can produce values outside its nominal width. Keep
        // the checked path unless both the samples and residuals fit.
        let bounded = width <= MAX_BOUNDED_WIDTH
            && samples
                .iter()
                .all(|&sample| sample == signed(sample, width));
        let mut residual = if bounded {
            // The fitted orders can use fixed tap counts in the inner loops.
            match self.coefficients.len() {
                1 => self.residual_lpc::<true, 1>(samples, width)?,
                2 => self.residual_lpc::<true, 2>(samples, width)?,
                4 => self.residual_lpc::<true, 4>(samples, width)?,
                8 => self.residual_lpc::<true, 8>(samples, width)?,
                _ => self.residual_lpc::<true, DYNAMIC_ORDER>(samples, width)?,
            }
        } else {
            self.residual_lpc::<false, DYNAMIC_ORDER>(samples, width)?
        };
        if self.mode == 15 {
            for at in (1..residual.len()).rev() {
                residual[at] = signed(residual[at].wrapping_sub(residual[at - 1]), width);
            }
        }
        Some(residual)
    }

    fn residual_lpc<const BOUNDED: bool, const ORDER: usize>(
        &self,
        samples: &[i32],
        width: u32,
    ) -> Option<Vec<i32>> {
        let order = if ORDER == DYNAMIC_ORDER {
            self.coefficients.len()
        } else {
            ORDER
        };
        if order == 0 {
            return Some(
                samples
                    .iter()
                    .map(|&sample| signed(sample, width))
                    .collect(),
            );
        }
        let mut residual = Vec::with_capacity(samples.len());
        // The adaptive filter starts after its first differences. Order 31
        // uses first differences for the whole frame.
        let warmup_len = if order == 31 {
            samples.len()
        } else {
            (order + 1).min(samples.len())
        };
        residual.extend(samples.first().map(|&sample| signed(sample, width)));
        residual.extend(
            samples[..warmup_len]
                .windows(2)
                .map(|pair| signed(pair[1].wrapping_sub(pair[0]), width)),
        );
        if order != 31 {
            let mut state = Filter::new(self);
            for window in samples.windows(order + 2) {
                let (&sample, history) = window.split_last().unwrap();
                let error = signed(sample.wrapping_sub(state.project::<ORDER>(history)?), width);
                state.adapt::<BOUNDED, ORDER>(history, error)?;
                residual.push(error);
            }
        }
        Some(residual)
    }
}

fn integrate(samples: &mut [i32], width: u32) {
    for at in 1..samples.len() {
        samples[at] = signed(samples[at].wrapping_add(samples[at - 1]), width);
    }
}

struct Filter {
    // Both projection and adaptation traverse taps from oldest to newest.
    weights: [i16; 31],
    order: usize,
    shift: u32,
}

impl Filter {
    fn new(predictor: &Predictor) -> Self {
        let order = predictor.coefficients.len();
        let mut weights = [0; 31];
        for (weight, &coefficient) in weights.iter_mut().zip(predictor.coefficients.iter().rev()) {
            *weight = coefficient;
        }
        Self {
            weights,
            order,
            shift: predictor.shift,
        }
    }

    #[inline]
    fn project<const ORDER: usize>(&self, window: &[i32]) -> Option<i32> {
        let anchor = window[0];
        let order = if ORDER == DYNAMIC_ORDER {
            self.order
        } else {
            ORDER
        };
        let sum =
            self.weights[..order]
                .iter()
                .zip(&window[1..])
                .fold(0i32, |sum, (&weight, &sample)| {
                    sum.wrapping_add(i32::from(weight).wrapping_mul(sample.wrapping_sub(anchor)))
                });
        // Reference decoders use different intermediate widths when rounding.
        let rounded = sum.checked_add(1 << (self.shift - 1))?;
        Some(anchor.wrapping_add(rounded >> self.shift))
    }

    #[inline]
    fn adapt<const BOUNDED: bool, const ORDER: usize>(
        &mut self,
        window: &[i32],
        mut residual: i32,
    ) -> Option<()> {
        if residual == 0 {
            return Some(());
        }
        if !BOUNDED && residual == i32::MIN {
            return None;
        }
        let direction = residual.signum();
        let mut remaining = residual.unsigned_abs();
        // The magnitude of a negative arithmetic right shift rounds up.
        let bias = u32::from(residual < 0) * ((1u32 << self.shift) - 1);
        let anchor = window[0];
        let order = if ORDER == DYNAMIC_ORDER {
            self.order
        } else {
            ORDER
        };
        for (distance, (&sample, weight)) in window[1..]
            .iter()
            .zip(&mut self.weights[..order])
            .enumerate()
        {
            let delta = anchor.wrapping_sub(sample);
            let step = delta.signum() * direction;
            *weight = weight.wrapping_sub(step as i16);
            let distance = (distance + 1) as i32;
            if BOUNDED {
                let amount = ((delta.unsigned_abs() + bias) >> self.shift) * distance as u32;
                if amount >= remaining {
                    break;
                }
                remaining -= amount;
            } else {
                // Keep the arithmetic within the range shared by Apple and FFmpeg.
                let correction = (delta.checked_mul(step)? >> self.shift).checked_mul(distance)?;
                residual = residual.checked_sub(correction)?;
                if residual == i32::MIN {
                    return None;
                }
                if residual.signum() != direction {
                    break;
                }
            }
        }
        Some(())
    }
}

fn autocorrelations<const ORDER: usize>(differences: &[f64]) -> [f64; ORDER] {
    let mut sums = [-0.0; ORDER];
    // Accumulate the first products for shorter lags before the full window.
    let (prefix, tail) = differences.split_at(ORDER - 1);
    for (lag, sum) in sums.iter_mut().enumerate() {
        for (&right, &left) in prefix[lag..].iter().zip(prefix) {
            *sum += right * left;
        }
    }
    // Each lag retains the same summation order while sharing the traversal.
    for (&right, history) in tail.iter().zip(differences.windows(ORDER)) {
        for (sum, &left) in sums.iter_mut().zip(history.iter().rev()) {
            *sum += right * left;
        }
    }
    sums
}

/// Fit an autoregressive model to first differences, then convert its
/// coefficients to the anchored predictor that ALAC carries in a packet.
pub fn fitted<const ORDER: usize>(samples: &[i32]) -> Vec<Predictor> {
    let mut result = vec![Predictor {
        mode: 0,
        shift: 9,
        factor: 4,
        coefficients: Vec::new(),
    }];
    if samples.len() < 16 {
        return result;
    }
    result.push(Predictor {
        mode: 0,
        shift: 9,
        factor: 4,
        coefficients: vec![512],
    });
    let differences: Vec<_> = samples
        .windows(2)
        .map(|pair| f64::from(pair[1]) - f64::from(pair[0]))
        .collect();
    let correlations = autocorrelations::<ORDER>(&differences);
    let mut weights = [0.0; ORDER];
    let mut error = correlations[0];
    for lag in 1..ORDER {
        if error <= correlations[0] * 1e-9 {
            break;
        }
        let predicted: f64 = weights[..lag - 1]
            .iter()
            .zip(correlations[1..lag].iter().rev())
            .map(|(weight, corr)| weight * corr)
            .sum();
        let reflection = (correlations[lag] - predicted) / error;
        if !reflection.is_finite() || reflection.abs() >= 1.0 {
            break;
        }
        let previous = weights;
        for at in 0..lag - 1 {
            weights[at] = previous[at] - reflection * previous[lag - 2 - at];
        }
        weights[lag - 1] = reflection;
        error *= 1.0 - reflection * reflection;
        let order = lag + 1;
        if matches!(order, 2 | 4 | 8) {
            let mut coefficients = Vec::with_capacity(order);
            let mut previous: i32 = -512;
            let mut valid = true;
            for &coefficient in &weights[..lag] {
                let scaled = (coefficient * 512.0).round();
                if !scaled.is_finite() || scaled < f64::from(i16::MIN) || scaled > f64::from(i16::MAX) {
                    valid = false;
                    break;
                }
                let value = scaled as i32;
                let Ok(tap) = i16::try_from(value - previous) else {
                    valid = false;
                    break;
                };
                coefficients.push(tap);
                previous = value;
            }
            if valid {
                if let Ok(last) = i16::try_from(-previous) {
                    coefficients.push(last);
                    result.push(Predictor {
                        mode: 0,
                        shift: 9,
                        factor: 4,
                        coefficients,
                    });
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autocorrelations_keep_each_lag_in_sample_order() {
        let differences: Vec<_> = [
            0.0,
            1.0,
            -7.0,
            4_294_967_295.0,
            -4_294_967_294.0,
            19_503.0,
            -891.0,
            0.0,
        ]
        .into_iter()
        .cycle()
        .take(65)
        .collect();
        for (lag, sum) in autocorrelations::<8>(&differences).into_iter().enumerate() {
            let expected: f64 = differences[lag..]
                .iter()
                .zip(&differences)
                .map(|(right, left)| right * left)
                .sum();
            assert_eq!(sum.to_bits(), expected.to_bits(), "lag {lag}");
        }
    }

    #[test]
    fn bounded_adaptation_matches_checked_at_sample_limits() {
        for width in [16, 17, MAX_BOUNDED_WIDTH] {
            let lo = -(1 << (width - 1));
            let hi = -lo - 1;
            let samples: Vec<_> = [lo, hi, -1, hi, lo, 0, 123, lo, hi]
                .into_iter()
                .cycle()
                .take(83)
                .collect();
            for order in [1, 2, 4, 8, 30] {
                for shift in [1, 7, 15] {
                    let predictor = Predictor {
                        mode: 0,
                        shift,
                        factor: 4,
                        coefficients: vec![0; order],
                    };
                    let checked = predictor
                        .residual_lpc::<false, DYNAMIC_ORDER>(&samples, width)
                        .unwrap();
                    assert_eq!(predictor.residual(&samples, width).unwrap(), checked);
                    assert_eq!(predictor.restore(checked, width).unwrap(), samples);
                }
            }
        }
    }
}
