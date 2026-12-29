use std::{borrow::Cow, ops::Range};

use super::bits::{signed, Cost, Reader, Sink, Writer};
use super::predict::{self, Predictor};
use super::{invalid, io, rice, Config, Effort};

const SINGLE: u32 = 0;
const PAIR: u32 = 1;
const LFE: u32 = 3;
const END: u32 = 7;
const STEREO_PROBE_FRAMES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Matrix {
    shift: u32,
    weight: u32,
    low_bits: u32,
}

impl Matrix {
    fn independent(low_bits: u32) -> Self {
        Self {
            shift: 0,
            weight: 0,
            low_bits,
        }
    }

    fn width(self, config: &Config, channels: usize) -> u32 {
        config.depth - self.low_bits + channels as u32 - 1
    }

    fn forward(self, pcm: &[Vec<i32>], frames: usize) -> Vec<Vec<i32>> {
        let mut channels: Vec<Vec<_>> = pcm
            .iter()
            .map(|samples| {
                samples[..frames]
                    .iter()
                    .map(|sample| sample >> self.low_bits)
                    .collect()
            })
            .collect();
        if self.weight != 0 {
            let (left, right) = channels.split_at_mut(1);
            for (left, right) in left[0].iter_mut().zip(&mut right[0]) {
                let difference = left.wrapping_sub(*right);
                *left =
                    right.wrapping_add(difference.wrapping_mul(self.weight as i32) >> self.shift);
                *right = difference;
            }
        }
        channels
    }

    fn restore(
        self,
        channels: &mut [Vec<i32>],
        lows: &[u32],
        depth: u32,
        check_width: bool,
    ) -> bool {
        if self.weight != 0 {
            let (first, second) = channels.split_at_mut(1);
            for (mixed, difference) in first[0].iter_mut().zip(&mut second[0]) {
                let right =
                    mixed.wrapping_sub(difference.wrapping_mul(self.weight as i32) >> self.shift);
                *mixed = right.wrapping_add(*difference);
                *difference = right;
            }
        }
        let mut exact = true;
        if self.low_bits == 0 {
            for sample in channels.iter_mut().flatten() {
                let high = *sample;
                *sample = signed(high, depth);
                if check_width {
                    exact &= *sample == high;
                }
            }
        } else {
            // Each low-bit word contains a frame in channel order.
            let mask = (1 << self.low_bits) - 1;
            let count = channels.len();
            for (channel, samples) in channels.iter_mut().enumerate() {
                debug_assert_eq!(lows.len(), samples.len());
                let offset = (count - channel - 1) as u32 * self.low_bits;
                for (sample, &packed) in samples.iter_mut().zip(lows) {
                    let low = (packed >> offset) & mask;
                    let high = *sample;
                    *sample = signed((high << self.low_bits) | low as i32, depth);
                    if check_width {
                        exact &= (*sample >> self.low_bits) == high;
                    }
                }
            }
        }
        exact
    }
}

struct Coding {
    matrix: Matrix,
    predictors: Vec<Predictor>,
    source_residuals: Option<Vec<Vec<i32>>>,
}

struct ChannelEncoding {
    predictor: Predictor,
    residual: Vec<i32>,
    bits: usize,
}

struct Encoding {
    matrix: Matrix,
    channels: Vec<ChannelEncoding>,
}

struct Element {
    kind: u32,
    tag: u32,
    pcm: Vec<Vec<i32>>,
    coding: Option<Coding>,
    source: Range<usize>,
}

impl Element {
    fn read(
        reader: &mut Reader<'_>,
        config: &Config,
        frames: usize,
        reuse_residuals: bool,
    ) -> io::Result<Self> {
        let start = reader.position();
        let kind = reader.read(3)?;
        let channels = match kind {
            SINGLE | LFE => 1,
            PAIR => 2,
            _ => return Err(invalid("unsupported ALAC channel element")),
        };
        let tag = reader.read(4)?;
        if reader.read(12)? != 0 {
            return Err(invalid("unknown ALAC element flags"));
        }
        let has_size = reader.read(1)? != 0;
        let low_bits = reader.read(2)? * 8;
        let raw = reader.read(1)? != 0;
        let declared = if has_size {
            reader.read(32)? as usize
        } else {
            config.frame_len
        };
        if declared != frames || low_bits > 16 || (low_bits != 0 && (config.depth < 24 || raw)) {
            return Err(invalid("invalid ALAC element size or depth"));
        }
        let (pcm, coding) = if raw {
            let mut pcm = vec![Vec::with_capacity(frames); channels];
            for _ in 0..frames {
                for channel in &mut pcm {
                    channel.push(reader.signed(config.depth)?);
                }
            }
            (pcm, None)
        } else {
            let matrix = Matrix {
                shift: reader.read(8)?,
                weight: reader.read(8)?,
                low_bits,
            };
            let width = matrix.width(config, channels);
            if matrix.shift > 31
                || matrix.weight > 127
                || (channels == 1 && matrix.weight != 0)
                || width > 32
            {
                return Err(invalid("unsupported ALAC stereo transform"));
            }
            let predictors = (0..channels)
                .map(|_| Predictor::read(reader, frames))
                .collect::<io::Result<Vec<_>>>()?;
            let lows = if low_bits > 0 {
                (0..frames)
                    .map(|_| reader.read(low_bits * channels as u32))
                    .collect::<io::Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            let keep_residuals = reuse_residuals && predictors.iter().all(|p| p.mode == 0);
            let mut source_residuals = keep_residuals.then(|| Vec::with_capacity(channels));
            let mut pcm = Vec::with_capacity(channels);
            for p in &predictors {
                let residual = rice::decode(reader, config, p.factor, frames, width)?;
                if let Some(cached) = &mut source_residuals {
                    cached.push(residual.clone());
                }
                pcm.push(
                    p.restore(residual, width)
                        .ok_or_else(|| invalid("ambiguous ALAC predictor arithmetic"))?,
                );
            }
            // Reusing residuals requires the forward transform to reproduce the
            // coded samples. Restoring the original bit depth can truncate high bits.
            if !matrix.restore(&mut pcm, &lows, config.depth, keep_residuals) {
                source_residuals = None;
            }
            (
                pcm,
                Some(Coding {
                    matrix,
                    predictors,
                    source_residuals,
                }),
            )
        };
        Ok(Self {
            kind,
            tag,
            pcm,
            coding,
            source: start..reader.position(),
        })
    }

    fn choose(&self, config: &Config, frames: usize, effort: Effort) -> Option<Encoding> {
        let original = self.coding.as_ref();
        let channels = self.pcm.len();
        let initial = original.map_or_else(
            || {
                Matrix::independent(if config.depth == 32 && channels == 2 {
                    8
                } else {
                    0
                })
            },
            |coding| coding.matrix,
        );
        let mut matrices = vec![initial];
        if effort != Effort::Fast && initial.low_bits > 0 {
            let fewer_low_bits = Matrix {
                low_bits: initial.low_bits - 8,
                ..initial
            };
            if effort == Effort::Balanced
                && config.sample_rate >= 96_000
                && config.depth - initial.low_bits == 16
                && channels == 2
                && frames >= 4 * STEREO_PROBE_FRAMES
            {
                matrices.extend(self.stereo_challenger(initial, fewer_low_bits, config));
            } else {
                matrices.push(fewer_low_bits);
            }
        }
        if effort == Effort::Maximum && channels == 2 {
            matrices.push(Matrix::independent(initial.low_bits));
            matrices.push(Matrix {
                shift: 1,
                weight: 1,
                ..initial
            });
        }

        let mut best = None;
        let mut best_bits = self.source.len();
        for (index, matrix) in matrices.iter().copied().enumerate() {
            if matrices[..index].contains(&matrix) {
                continue;
            }
            let width = matrix.width(config, channels);
            if width > 32 {
                continue;
            }
            let mut bits = 39
                + 32 * usize::from(frames != config.frame_len)
                + frames * channels * matrix.low_bits as usize;
            let mut encoded = Vec::with_capacity(channels);
            for (channel, samples) in matrix.forward(&self.pcm, frames).iter().enumerate() {
                let Some(available) = best_bits.checked_sub(bits).filter(|&bits| bits > 0) else {
                    break;
                };
                let Some(encoding) = choose_predictor(
                    samples,
                    width,
                    config,
                    original.filter(|old| old.matrix == matrix).map(|old| {
                        (
                            &old.predictors[channel],
                            old.source_residuals.as_ref().map(|r| r[channel].as_slice()),
                        )
                    }),
                    effort,
                    available,
                ) else {
                    break;
                };
                bits += encoding.bits;
                encoded.push(encoding);
            }
            if encoded.len() == channels && bits < best_bits {
                best_bits = bits;
                best = Some(Encoding {
                    matrix,
                    channels: encoded,
                });
            }
        }
        best
    }

    fn stereo_challenger(
        &self,
        initial: Matrix,
        fewer_low_bits: Matrix,
        config: &Config,
    ) -> Option<Matrix> {
        if !self.high_samples_are_rough(initial.low_bits) {
            return Some(fewer_low_bits);
        }
        let Some(initial_bits) = self.probe_matrix(initial, config) else {
            return Some(fewer_low_bits);
        };
        // Test stereo weights in quarters as well as the smaller low-byte
        // split. Always keep the source matrix in the full-packet search.
        let weights = (0..=4)
            .filter(|&weight| u64::from(weight) << initial.shift != u64::from(initial.weight) << 2)
            .map(|weight| Matrix {
                shift: 2,
                weight,
                ..initial
            });
        let (bits, matrix) = weights
            .chain(std::iter::once(fewer_low_bits))
            .filter_map(|matrix| self.probe_matrix(matrix, config).map(|bits| (bits, matrix)))
            .min_by_key(|&(bits, _)| bits)?;
        (bits < initial_bits).then_some(matrix)
    }

    fn high_samples_are_rough(&self, low_bits: u32) -> bool {
        // Smooth upper samples can benefit substantially from compressing
        // more of the low bits, even if a first-order prefix says otherwise.
        // Measure second differences at evenly spaced points in the packet.
        self.pcm.iter().all(|channel| {
            let last = channel.len() - 3;
            let roughness: u32 = (0..STEREO_PROBE_FRAMES)
                .map(|probe| {
                    let at = probe * last / (STEREO_PROBE_FRAMES - 1);
                    let a = channel[at] >> low_bits;
                    let b = channel[at + 1] >> low_bits;
                    let c = channel[at + 2] >> low_bits;
                    (a - 2 * b + c).unsigned_abs()
                })
                .sum();
            roughness > 128 * STEREO_PROBE_FRAMES as u32
        })
    }

    fn probe_matrix(&self, matrix: Matrix, config: &Config) -> Option<usize> {
        let channels = self.pcm.len();
        let width = matrix.width(config, channels);
        if width > 32 {
            return None;
        }
        // Price a short prefix with first differences before fitting any LPC
        // coefficients. Include the low bits carried verbatim in the packet.
        let mut cost = Cost(STEREO_PROBE_FRAMES * channels * matrix.low_bits as usize);
        let mut residual = Vec::with_capacity(STEREO_PROBE_FRAMES);
        for channel in matrix.forward(&self.pcm, STEREO_PROBE_FRAMES) {
            let mut previous = 0i32;
            residual.clear();
            for sample in channel {
                residual.push(signed(sample.wrapping_sub(previous), width));
                previous = sample;
            }
            if !rice::encode(&mut cost, config, 4, &residual, width) {
                return None;
            }
        }
        Some(cost.0)
    }

    fn write(
        &self,
        writer: &mut Writer,
        config: &Config,
        frames: usize,
        coding: &Encoding,
    ) -> io::Result<()> {
        let matrix = coding.matrix;
        let width = matrix.width(config, self.pcm.len());
        let has_size = frames != config.frame_len;
        writer.put(self.kind, 3);
        writer.put(self.tag, 4);
        writer.put(0, 12);
        writer.put(u32::from(has_size), 1);
        writer.put(matrix.low_bits / 8, 2);
        writer.put(0, 1);
        if has_size {
            writer.put(frames as u32, 32);
        }
        writer.put(matrix.shift, 8);
        writer.put(matrix.weight, 8);
        for channel in &coding.channels {
            channel.predictor.write(writer);
        }
        if matrix.low_bits > 0 {
            let mask = (1 << matrix.low_bits) - 1;
            match self.pcm.as_slice() {
                [first, second] => {
                    for (&left, &right) in first.iter().zip(second) {
                        let packed = (left as u32) << matrix.low_bits | (right as u32) & mask;
                        writer.put(packed, 2 * matrix.low_bits);
                    }
                }
                [channel] => {
                    for &sample in channel {
                        writer.put(sample as u32, matrix.low_bits);
                    }
                }
                _ => unreachable!("an ALAC element has one or two channels"),
            }
        }
        for channel in &coding.channels {
            if !rice::encode(
                writer,
                config,
                channel.predictor.factor,
                &channel.residual,
                width,
            ) {
                return Err(invalid("ALAC residual no longer fits the selected coding"));
            }
        }
        Ok(())
    }
}

fn choose_predictor(
    samples: &[i32],
    depth: u32,
    config: &Config,
    original: Option<(&Predictor, Option<&[i32]>)>,
    effort: Effort,
    available: usize,
) -> Option<ChannelEncoding> {
    let mut candidates = if effort == Effort::Maximum {
        predict::fitted::<8>(samples)
    } else {
        predict::fitted::<4>(samples)
    };
    if let Some((predictor, _)) = original {
        candidates.insert(0, predictor.clone());
    }
    let source_residual = original.and_then(|(_, residual)| residual);
    let residual_for = |trial, predictor: &Predictor, frames| match (trial, source_residual) {
        (0, Some(source)) => Some(Cow::Borrowed(&source[..frames])),
        _ => predictor
            .residual(&samples[..frames], depth)
            .map(Cow::Owned),
    };
    const BALANCED_FACTORS: [u32; 5] = [2, 3, 4, 5, 6];
    let group_costs = effort == Effort::Balanced && config.sample_rate >= 192_000;
    let factors = match effort {
        Effort::Fast => &[3, 4, 5][..],
        Effort::Balanced => &BALANCED_FACTORS,
        Effort::Maximum => &[1, 2, 3, 4, 5, 6, 7],
    };
    // Rank on the beginning of each frame. The selected trials still use
    // exact whole-frame costs, including their headers and zero runs.
    let probe_len = samples.len().min(256);
    let mut ranked = Vec::with_capacity(candidates.len());
    for (trial, predictor) in candidates.iter().enumerate() {
        let Some(probe) = residual_for(trial, predictor, probe_len) else {
            continue;
        };
        let prefix_costs =
            group_costs.then(|| rice::factor_costs(config, BALANCED_FACTORS, &probe, depth));
        let mut factor_costs: Vec<_> = factors
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, factor)| {
                let cost = prefix_costs.as_ref().map_or_else(
                    || rice::cost(config, factor, &probe, depth),
                    |costs| costs[index],
                );
                cost.map(|bits| (bits, factor))
            })
            .collect();
        if !factors.contains(&predictor.factor) {
            if let Some(cost) = rice::cost(config, predictor.factor, &probe, depth) {
                factor_costs.push((cost, predictor.factor));
            }
        }
        factor_costs.sort_unstable();
        if let Some(&(bits, _)) = factor_costs.first() {
            let estimate = bits * samples.len() / probe_len + predictor.header_bits();
            ranked.push((estimate, trial, factor_costs));
        }
    }
    ranked.sort_unstable_by_key(|&(estimate, trial, _)| (estimate, trial));
    let finalist_count = if effort == Effort::Maximum { 3 } else { 2 };
    let factor_count = if samples.len() <= probe_len { 1 } else { 2 };
    let mut best = None;
    let mut best_bits = available;
    for (rank, (_, trial, factor_costs)) in ranked.into_iter().enumerate() {
        if samples.len() > probe_len
            && rank >= finalist_count
            && !(trial == 0 && original.is_some())
        {
            continue;
        }
        let predictor = &candidates[trial];
        let Some(residual) = residual_for(trial, predictor, samples.len()) else {
            continue;
        };
        let paired_costs = match factor_costs.as_slice() {
            [(_, first), (_, second), ..] if group_costs && factor_count == 2 => Some(
                rice::factor_costs(config, [*first, *second], &residual, depth),
            ),
            _ => None,
        };
        let header_bits = predictor.header_bits();
        let mut best_factor = None;
        for (index, (_, factor)) in factor_costs.into_iter().take(factor_count).enumerate() {
            let exact = paired_costs.as_ref().map_or_else(
                || rice::cost(config, factor, &residual, depth),
                |costs| costs[index],
            );
            if let Some(bits) = exact {
                let cost = header_bits + bits;
                if cost < best_bits {
                    best_bits = cost;
                    best_factor = Some(factor);
                }
            }
        }
        if let Some(factor) = best_factor {
            let mut predictor = predictor.clone();
            predictor.factor = factor;
            // The writer can reuse the residuals priced by the search.
            best = Some(ChannelEncoding {
                predictor,
                residual: residual.into_owned(),
                bits: best_bits,
            });
        }
    }
    best
}

fn read(
    source: &[u8],
    config: &Config,
    frames: usize,
    reuse_residuals: bool,
) -> io::Result<Vec<Element>> {
    let mut reader = Reader::new(source);
    let mut elements = Vec::with_capacity(config.channels);
    let mut channels = 0;
    while channels < config.channels {
        let element = Element::read(&mut reader, config, frames, reuse_residuals)?;
        channels += element.pcm.len();
        elements.push(element);
    }
    if channels != config.channels || reader.read(3)? != END {
        return Err(invalid(
            "ALAC packet has an unexpected channel count or end marker",
        ));
    }
    reader.finish()?;
    Ok(elements)
}

pub fn recompress(
    source: &[u8],
    config: &Config,
    frames: usize,
    effort: Effort,
) -> io::Result<Option<Vec<u8>>> {
    let reuse_residuals = config.sample_rate >= 96_000;
    let elements = read(source, config, frames, reuse_residuals)?;
    let mut changed = false;
    let mut writer = Writer::new(source.len());
    for element in &elements {
        if let Some(candidate) = element.choose(config, frames, effort) {
            element.write(&mut writer, config, frames, &candidate)?;
            changed = true;
        } else {
            writer.copy(source, element.source.start, element.source.end)?;
        }
    }
    writer.put(END, 3);
    let result = writer.finish();
    if !changed || result.len() >= source.len() {
        return Ok(None);
    }
    let decoded = read(&result, config, frames, false)?;
    let equal = decoded.len() == elements.len()
        && decoded
            .iter()
            .zip(&elements)
            .all(|(new, old)| new.kind == old.kind && new.tag == old.tag && new.pcm == old.pcm);
    if !equal {
        return Err(invalid("ALAC candidate did not decode to the source PCM"));
    }
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_residuals_require_an_exact_stereo_transform() {
        let config = Config {
            frame_len: 16,
            depth: 24,
            history_multiplier: 40,
            initial_history: 10,
            rice_limit: 14,
            channels: 2,
            sample_rate: 96_000,
        };
        let matrix = Matrix::independent(8);
        let element = Element {
            kind: PAIR,
            tag: 0,
            pcm: vec![vec![0; config.frame_len]; 2],
            coding: None,
            source: 0..0,
        };

        for high in [32_767, 52_000] {
            let encoding = Encoding {
                matrix,
                channels: (0..2)
                    .map(|_| ChannelEncoding {
                        predictor: Predictor {
                            mode: 0,
                            shift: 9,
                            factor: 4,
                            coefficients: Vec::new(),
                        },
                        residual: vec![high; config.frame_len],
                        bits: 0,
                    })
                    .collect(),
            };
            let mut writer = Writer::new(128);
            element
                .write(&mut writer, &config, config.frame_len, &encoding)
                .unwrap();
            writer.put(END, 3);
            let packet = writer.finish();
            let reread = read(&packet, &config, config.frame_len, true).unwrap();
            let coding = reread[0].coding.as_ref().unwrap();
            let cached = coding.source_residuals.as_ref();
            assert_eq!(cached.is_some(), high == 32_767);
            if let Some(cached) = cached {
                let channels = matrix.forward(&reread[0].pcm, config.frame_len);
                for (predictor, (samples, expected)) in
                    coding.predictors.iter().zip(channels.iter().zip(cached))
                {
                    assert_eq!(
                        predictor.residual(samples, 17).as_deref(),
                        Some(expected.as_slice())
                    );
                }
            }
        }
    }

    #[test]
    fn stereo_probe_keeps_the_full_search_for_smooth_high_samples() {
        let frames = 4096;
        let config = Config {
            frame_len: frames,
            depth: 24,
            history_multiplier: 40,
            initial_history: 10,
            rice_limit: 14,
            channels: 2,
            sample_rate: 96_000,
        };
        let smooth = (0..frames as i32).map(|at| -500_000 + 119 * at);
        let element = Element {
            kind: PAIR,
            tag: 0,
            pcm: vec![
                smooth.clone().collect(),
                smooth.map(|sample| sample / 2).collect(),
            ],
            coding: None,
            source: 0..0,
        };
        assert_eq!(
            element.stereo_challenger(Matrix::independent(8), Matrix::independent(0), &config),
            Some(Matrix::independent(0)),
        );
    }
}
