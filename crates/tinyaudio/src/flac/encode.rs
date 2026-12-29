use super::bits::{crc16, crc8, Writer};
use super::frame::{predict, unfold, Frame, StreamInfo, FIXED, SAMPLE_RATES};
use std::borrow::Cow;
use std::cell::RefCell;

const MAX_ORDER: usize = 12;

#[derive(Default)]
struct EncodeScratch {
    partitions: Vec<PartitionStats>,
    window: Vec<f64>,
    samples_i32: Vec<i32>,
    trial_residual: Vec<u32>,
    free_residuals: Vec<Vec<u32>>,
    side: Vec<i64>,
    mid: Vec<i64>,
}

impl EncodeScratch {
    fn take_residual(&mut self) -> Vec<u32> {
        let mut buf = self.free_residuals.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    fn return_residual(&mut self, mut buf: Vec<u32>) {
        if self.free_residuals.len() < 8 && buf.capacity() > 0 {
            buf.clear();
            self.free_residuals.push(buf);
        }
    }

    fn recycle_subframe(&mut self, subframe: Subframe<'_>) {
        if let Coding::Predicted { residual, .. } = subframe.coding {
            self.return_residual(residual);
        }
    }
}

thread_local! {
    static ENCODE_SCRATCH: RefCell<EncodeScratch> = RefCell::new(EncodeScratch::default());
}

fn with_scratch<R>(f: impl FnOnce(&mut EncodeScratch) -> R) -> R {
    ENCODE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = EncodeScratch::default();
            f(&mut local)
        }
    })
}

#[derive(Clone, Copy)]
pub struct Search {
    pub lpc_order: usize,
    pub extended_lpc_order: Option<usize>,
    pub predictors: usize,
    pub partition_order: u8,
    pub coefficient_bits: u8,
    pub estimate_gap: Option<f64>,
}

pub fn frame(decoded: &Frame, source: &[u8], bits: u8, search: Search) -> Option<Vec<u8>> {
    encode(
        &decoded.channels,
        &source[..decoded.header - 1],
        decoded.len,
        bits,
        search,
    )
}

pub fn from_pcm(
    channels: &[Vec<i64>],
    number: u32,
    info: &StreamInfo,
    search: Search,
) -> Vec<u8> {
    let header = pcm_header(channels[0].len(), number, info);
    encode(channels, &header, usize::MAX, info.bits, search).unwrap()
}

pub fn from_silence(block: usize, number: u32, info: &StreamInfo) -> Vec<u8> {
    let header = pcm_header(block, number, info);
    let silence = Subframe {
        samples: Cow::Borrowed(&[0]),
        wasted: 0,
        width: info.bits,
        bit_len: 8 + usize::from(info.bits),
        coding: Coding::Constant,
    };
    write_frame(
        &header,
        usize::MAX,
        (info.channels - 1) as u8,
        &[&silence; 8][..info.channels],
    )
    .unwrap()
}

fn pcm_header(block: usize, number: u32, info: &StreamInfo) -> Vec<u8> {
    let block_code = match block {
        1024 => 10,
        4096 => 12,
        1..=256 => 6,
        _ => 7,
    };
    let rate = info.rate;
    let rate_code = if let Some(index) = SAMPLE_RATES.iter().position(|&common| rate == common) {
        index as u8 + 1
    } else if rate % 1000 == 0 && rate / 1000 <= u8::MAX as u32 {
        12
    } else if rate <= u16::MAX as u32 {
        13
    } else if rate <= 655_350 && rate.is_multiple_of(10) {
        14
    } else {
        0 // The exact sample rate is carried in STREAMINFO.
    };
    let depth_code = match info.bits {
        8 => 1,
        16 => 4,
        24 => 6,
        32 => 7,
        _ => unreachable!(),
    };
    let mut header = vec![0xff, 0xf8, (block_code << 4) | rate_code, depth_code << 1];
    if number < 128 {
        header.push(number as u8);
    } else {
        let width = 2 + number.ilog2().saturating_sub(10).div_ceil(5);
        let remaining = (width - 1) * 6;
        header.push((0xff << (8 - width)) | (number >> remaining) as u8);
        for index in (0..width - 1).rev() {
            header.push(0x80 | ((number >> (index * 6)) as u8 & 63));
        }
    }
    match block_code {
        6 => header.push((block - 1) as u8),
        7 => header.extend_from_slice(&((block - 1) as u16).to_be_bytes()),
        _ => {}
    }
    match rate_code {
        12 => header.push((rate / 1000) as u8),
        13 => header.extend_from_slice(&(rate as u16).to_be_bytes()),
        14 => header.extend_from_slice(&((rate / 10) as u16).to_be_bytes()),
        _ => {}
    }
    header
}

fn encode(
    channels: &[Vec<i64>],
    header: &[u8],
    size_limit: usize,
    bits: u8,
    search: Search,
) -> Option<Vec<u8>> {
    with_scratch(|scratch| {
        let plain: Vec<_> = channels
            .iter()
            .map(|channel| Subframe::plan(channel, bits, search, scratch))
            .collect();
        if plain.len() != 2 {
            let plans: Vec<_> = plain.iter().collect();
            let result = write_frame(header, size_limit, (plain.len() - 1) as u8, &plans);
            for subframe in plain {
                scratch.recycle_subframe(subframe);
            }
            return result;
        }
        let left = &channels[0];
        let right = &channels[1];
        let mut side_buf = std::mem::take(&mut scratch.side);
        let mut mid_buf = std::mem::take(&mut scratch.mid);
        side_buf.clear();
        mid_buf.clear();
        side_buf.reserve(left.len());
        mid_buf.reserve(left.len());
        for (&a, &b) in left.iter().zip(right) {
            side_buf.push(a - b);
            mid_buf.push((a + b) >> 1);
        }
        let side = Subframe::plan(&side_buf, bits + 1, search, scratch);
        let mid = Subframe::plan(&mid_buf, bits, search, scratch);
        let choices = [
            (1, [&plain[0], &plain[1]]),
            (8, [&plain[0], &side]),
            (9, [&side, &plain[1]]),
            (10, [&mid, &side]),
        ];
        let (assignment, plans) = choices
            .into_iter()
            .min_by_key(|(_, plans)| plans[0].bit_len + plans[1].bit_len)
            .unwrap();
        let result = write_frame(header, size_limit, assignment, &plans);
        scratch.recycle_subframe(side);
        scratch.recycle_subframe(mid);
        for subframe in plain {
            scratch.recycle_subframe(subframe);
        }
        scratch.side = side_buf;
        scratch.mid = mid_buf;
        result
    })
}

fn write_frame(
    header: &[u8],
    size_limit: usize,
    assignment: u8,
    plans: &[&Subframe<'_>],
) -> Option<Vec<u8>> {
    let payload_bits: usize = plans.iter().map(|plan| plan.bit_len).sum();
    let size = header.len() + 1 + payload_bits.div_ceil(8) + 2;
    if size >= size_limit {
        return None;
    }
    let mut bytes = Vec::with_capacity(size);
    bytes.extend_from_slice(header);
    bytes[3] = (assignment << 4) | (bytes[3] & 15);
    bytes.push(crc8(&bytes));
    let mut writer = Writer::new(bytes);
    for plan in plans {
        plan.write(&mut writer);
    }
    let mut bytes = writer.finish();
    bytes.extend_from_slice(&crc16(&bytes).to_be_bytes());
    debug_assert_eq!(bytes.len(), size);
    Some(bytes)
}

struct Subframe<'a> {
    samples: Cow<'a, [i64]>,
    wasted: u8,
    width: u8,
    bit_len: usize,
    coding: Coding,
}

enum Coding {
    Constant,
    Verbatim,
    Predicted {
        predictor: Predictor,
        residual: Vec<u32>,
        rice: RicePlan,
    },
}

impl<'a> Subframe<'a> {
    fn plan(
        samples: &'a [i64],
        width: u8,
        search: Search,
        scratch: &mut EncodeScratch,
    ) -> Self {
        if samples.iter().all(|&sample| sample == samples[0]) {
            return Self {
                samples: Cow::Borrowed(samples),
                wasted: 0,
                width,
                bit_len: 8 + usize::from(width),
                coding: Coding::Constant,
            };
        }
        let mask = samples.iter().fold(0, |mask, value| mask | *value);
        let wasted = (mask.trailing_zeros() as u8).min(width - 1);
        let width = width - wasted;
        let samples = if wasted == 0 {
            Cow::Borrowed(samples)
        } else {
            Cow::Owned(samples.iter().map(|sample| sample >> wasted).collect())
        };
        let header_bits = 8 + usize::from(wasted);
        let mut best = Self {
            bit_len: header_bits + samples.len() * usize::from(width),
            samples,
            wasted,
            width,
            coding: Coding::Verbatim,
        };
        let absolute = fixed_estimate_sums(&best.samples);
        let mut ranked: Vec<_> = FIXED
            .iter()
            .enumerate()
            .take(best.samples.len())
            .map(|(order, weights)| {
                let predictor = Predictor::new(order, weights);
                let cost = predictor.estimate_from_sum(absolute[order], best.samples.len(), width);
                (cost, predictor)
            })
            .collect();
        if best.samples.len() >= 64 {
            ranked.extend(
                linear_predictors(&best.samples, search, &mut scratch.window)
                    .into_iter()
                    .map(|predictor| (predictor.estimate(&best.samples, width), predictor)),
            );
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        if width <= 31 {
            scratch.samples_i32.clear();
            scratch.samples_i32.reserve(best.samples.len());
            scratch
                .samples_i32
                .extend(best.samples.iter().map(|&sample| sample as i32));
        } else {
            scratch.samples_i32.clear();
        }
        let mut remaining = search.predictors;
        let mut try_higher_order = search.extended_lpc_order.is_some();
        let ceiling = search.estimate_gap.map_or(f64::INFINITY, |gap| {
            ranked[0].0 + gap * best.samples.len() as f64
        });
        let mut trial_residual = std::mem::take(&mut scratch.trial_residual);
        for (estimate, predictor) in ranked {
            if remaining == 0 || estimate > ceiling {
                break;
            }
            if predictor.precision != 0 && predictor.order > search.lpc_order {
                // Let one competitive higher order join the original shortlist.
                if !try_higher_order {
                    continue;
                }
                try_higher_order = false;
            } else {
                remaining -= 1;
            }
            if !predictor.residual_for_width_into(
                &best.samples,
                &scratch.samples_i32,
                width,
                &mut trial_residual,
            ) {
                continue;
            }
            let rice = RicePlan::choose(
                &trial_residual,
                predictor.order,
                search.partition_order,
                &mut scratch.partitions,
            );
            let bits = header_bits + predictor.overhead(width) + rice.bit_len;
            if bits < best.bit_len {
                best.bit_len = bits;
                let mut chosen = scratch.take_residual();
                std::mem::swap(&mut chosen, &mut trial_residual);
                let prev = std::mem::replace(
                    &mut best.coding,
                    Coding::Predicted {
                        predictor,
                        residual: chosen,
                        rice,
                    },
                );
                if let Coding::Predicted { residual, .. } = prev {
                    scratch.return_residual(residual);
                }
            }
        }
        scratch.trial_residual = trial_residual;
        best
    }

    fn write(&self, writer: &mut Writer) {
        let kind = match &self.coding {
            Coding::Constant => 0,
            Coding::Verbatim => 1,
            Coding::Predicted { predictor, .. } => predictor.kind(),
        };
        writer.put(u64::from(kind << 1 | u8::from(self.wasted != 0)), 8);
        if self.wasted != 0 {
            writer.unary(u32::from(self.wasted - 1));
        }
        let unencoded = match &self.coding {
            Coding::Constant => 1,
            Coding::Verbatim => self.samples.len(),
            Coding::Predicted { predictor, .. } => predictor.order,
        };
        for &sample in &self.samples[..unencoded] {
            writer.put(sample as u64, self.width);
        }
        if let Coding::Predicted {
            predictor,
            residual,
            rice,
        } = &self.coding
        {
            if predictor.precision != 0 {
                writer.put(u64::from(predictor.precision - 1), 4);
                writer.put(u64::from(predictor.shift), 5);
                for &weight in predictor.weights() {
                    writer.put(weight as u64, predictor.precision);
                }
            }
            rice.write(writer, residual, predictor.order);
        }
    }
}

struct Predictor {
    order: usize,
    coefficients: [i64; MAX_ORDER],
    precision: u8,
    shift: u8,
}

impl Predictor {
    fn new(order: usize, weights: &[i64]) -> Self {
        let mut coefficients = [0; MAX_ORDER];
        coefficients[..order].copy_from_slice(weights);
        Self {
            order,
            coefficients,
            precision: 0,
            shift: 0,
        }
    }

    fn weights(&self) -> &[i64] {
        &self.coefficients[..self.order]
    }

    fn kind(&self) -> u8 {
        let base = if self.precision == 0 { 8 } else { 31 };
        base + self.order as u8
    }

    fn overhead(&self, width: u8) -> usize {
        self.order * (usize::from(width) + usize::from(self.precision))
            + if self.precision == 0 { 0 } else { 9 }
    }

    fn estimate(&self, samples: &[i64], width: u8) -> f64 {
        let absolute = match self.order {
            0 => self.estimate_windows::<1>(samples),
            1 => self.estimate_windows::<2>(samples),
            2 => self.estimate_windows::<3>(samples),
            3 => self.estimate_windows::<4>(samples),
            4 => self.estimate_windows::<5>(samples),
            5 => self.estimate_windows::<6>(samples),
            6 => self.estimate_windows::<7>(samples),
            7 => self.estimate_windows::<8>(samples),
            8 => self.estimate_windows::<9>(samples),
            9 => self.estimate_windows::<10>(samples),
            10 => self.estimate_windows::<11>(samples),
            11 => self.estimate_windows::<12>(samples),
            12 => self.estimate_windows::<13>(samples),
            _ => {
                let coefficients = self.weights();
                samples
                    .windows(self.order + 1)
                    .step_by(7)
                    .map(|window| {
                        let (&value, history) = window.split_last().unwrap();
                        (value - predict(history, coefficients, self.shift)).unsigned_abs()
                    })
                    .sum()
            }
        };
        self.estimate_from_sum(absolute, samples.len(), width)
    }

    fn estimate_from_sum(&self, absolute: u64, length: usize, width: u8) -> f64 {
        let residuals = length - self.order;
        let count = residuals.div_ceil(7);
        let mean = absolute as f64 / count as f64;
        self.overhead(width) as f64 + residuals as f64 * (1.0 + 1.4 * mean).log2()
    }

    fn estimate_windows<const N: usize>(&self, samples: &[i64]) -> u64 {
        let mut rev = [0i64; N];
        for i in 0..N - 1 {
            rev[i] = self.coefficients[N - 2 - i];
        }
        let shift = self.shift;
        samples
            .array_windows::<N>()
            .step_by(7)
            .map(|window| {
                let mut acc = 0i64;
                for i in 0..N - 1 {
                    acc += rev[i] * window[i];
                }
                (window[N - 1] - (acc >> shift)).unsigned_abs()
            })
            .sum()
    }

    #[cfg(test)]
    fn residual_for_width(&self, samples: &[i64], width: u8) -> Option<Vec<u32>> {
        let samples_i32: Vec<i32> = if width <= 31 {
            samples.iter().map(|&s| s as i32).collect()
        } else {
            Vec::new()
        };
        let mut out = Vec::new();
        self.residual_for_width_into(samples, &samples_i32, width, &mut out)
            .then_some(out)
    }

    fn residual_for_width_into(
        &self,
        samples: &[i64],
        samples_i32: &[i32],
        width: u8,
        out: &mut Vec<u32>,
    ) -> bool {
        let maximum_sample = 1u64 << (width - 1);
        let gain: u64 = self.weights().iter().map(|w| w.unsigned_abs()).sum();
        let maximum_prediction = (gain * maximum_sample).div_ceil(1 << self.shift);
        if maximum_prediction + maximum_sample > i32::MAX as u64 {
            return self.residual_into(samples, out);
        }
        if samples_i32.len() == samples.len() {
            match self.order {
                0 => {
                    out.clear();
                    out.reserve(samples_i32.len());
                    out.extend(samples_i32.iter().map(|&s| fold(i64::from(s))));
                    return true;
                }
                1 => self.bulk_i32::<2>(samples_i32, out),
                2 => self.bulk_i32::<3>(samples_i32, out),
                3 => self.bulk_i32::<4>(samples_i32, out),
                4 => self.bulk_i32::<5>(samples_i32, out),
                5 => self.bulk_i32::<6>(samples_i32, out),
                6 => self.bulk_i32::<7>(samples_i32, out),
                7 => self.bulk_i32::<8>(samples_i32, out),
                8 => self.bulk_i32::<9>(samples_i32, out),
                9 => self.bulk_i32::<10>(samples_i32, out),
                10 => self.bulk_i32::<11>(samples_i32, out),
                11 => self.bulk_i32::<12>(samples_i32, out),
                12 => self.bulk_i32::<13>(samples_i32, out),
                _ => return self.residual_into(samples, out),
            }
            return true;
        }
        match self.order {
            0 => self.bulk::<1>(samples, out),
            1 => self.bulk::<2>(samples, out),
            2 => self.bulk::<3>(samples, out),
            3 => self.bulk::<4>(samples, out),
            4 => self.bulk::<5>(samples, out),
            5 => self.bulk::<6>(samples, out),
            6 => self.bulk::<7>(samples, out),
            7 => self.bulk::<8>(samples, out),
            8 => self.bulk::<9>(samples, out),
            9 => self.bulk::<10>(samples, out),
            10 => self.bulk::<11>(samples, out),
            11 => self.bulk::<12>(samples, out),
            12 => self.bulk::<13>(samples, out),
            _ => return self.residual_into(samples, out),
        }
        true
    }

    fn bulk_i32<const N: usize>(&self, samples: &[i32], out: &mut Vec<u32>) {
        out.clear();
        let count = samples.len() + 1 - N;
        out.reserve(count);
        let mut rev = [0i64; N];
        for i in 0..N - 1 {
            rev[i] = i64::from(self.coefficients[N - 2 - i] as i32);
        }
        let shift = self.shift;
        out.extend(samples.array_windows::<N>().map(|window| {
            let mut acc = 0i64;
            for i in 0..N - 1 {
                acc += rev[i] * i64::from(window[i]);
            }
            fold(i64::from(window[N - 1]) - (acc >> shift))
        }));
    }

    fn bulk<const N: usize>(&self, samples: &[i64], out: &mut Vec<u32>) {
        out.clear();
        let count = samples.len() + 1 - N;
        out.reserve(count);
        let mut rev = [0i64; N];
        for i in 0..N - 1 {
            rev[i] = i64::from(self.coefficients[N - 2 - i] as i32);
        }
        let shift = self.shift;
        out.extend(samples.array_windows::<N>().map(|window| {
            let mut acc = 0i64;
            for i in 0..N - 1 {
                acc += rev[i] * i64::from(window[i] as i32);
            }
            fold(window[N - 1] - (acc >> shift))
        }));
    }

    #[cfg(test)]
    fn residual(&self, samples: &[i64]) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        self.residual_into(samples, &mut out).then_some(out)
    }

    fn residual_into(&self, samples: &[i64], out: &mut Vec<u32>) -> bool {
        match self.order {
            0 => self.residual_windows::<1>(samples, out),
            1 => self.residual_windows::<2>(samples, out),
            2 => self.residual_windows::<3>(samples, out),
            3 => self.residual_windows::<4>(samples, out),
            4 => self.residual_windows::<5>(samples, out),
            5 => self.residual_windows::<6>(samples, out),
            6 => self.residual_windows::<7>(samples, out),
            7 => self.residual_windows::<8>(samples, out),
            8 => self.residual_windows::<9>(samples, out),
            9 => self.residual_windows::<10>(samples, out),
            10 => self.residual_windows::<11>(samples, out),
            11 => self.residual_windows::<12>(samples, out),
            12 => self.residual_windows::<13>(samples, out),
            _ => self.residual_generic(samples, out),
        }
    }

    fn residual_windows<const N: usize>(&self, samples: &[i64], out: &mut Vec<u32>) -> bool {
        out.clear();
        out.reserve(samples.len() + 1 - N);
        let mut rev = [0i64; N];
        for i in 0..N - 1 {
            rev[i] = self.coefficients[N - 2 - i];
        }
        let shift = self.shift;
        for window in samples.array_windows::<N>() {
            let mut acc = 0i64;
            for i in 0..N - 1 {
                acc += rev[i] * window[i];
            }
            let Some(folded) = fold_residual(window[N - 1] - (acc >> shift)) else {
                return false;
            };
            out.push(folded);
        }
        true
    }

    fn residual_generic(&self, samples: &[i64], out: &mut Vec<u32>) -> bool {
        out.clear();
        out.reserve(samples.len() - self.order);
        let coefficients = self.weights();
        for window in samples.windows(self.order + 1) {
            let (&sample, history) = window.split_last().unwrap();
            let Some(folded) = fold_residual(sample - predict(history, coefficients, self.shift))
            else {
                return false;
            };
            out.push(folded);
        }
        true
    }
}

fn fixed_estimate_sums(mut samples: &[i64]) -> [u64; FIXED.len()] {
    let mut sums = [0; FIXED.len()];
    // The fixed predictors are successive differences. Their sampled residuals
    // start one sample later per order, so each sketch can share these differences.
    while let Some(&[a, b, c, d, e]) = samples.first_chunk() {
        let ab = b - a;
        let bc = c - b;
        let cd = d - c;
        let de = e - d;
        let abc = bc - ab;
        let bcd = cd - bc;
        let cde = de - cd;
        let abcd = bcd - abc;
        let bcde = cde - bcd;
        sums[0] += a.unsigned_abs();
        sums[1] += ab.unsigned_abs();
        sums[2] += abc.unsigned_abs();
        sums[3] += abcd.unsigned_abs();
        sums[4] += (bcde - abcd).unsigned_abs();
        samples = samples.get(7..).unwrap_or_default();
    }
    for (order, (&sample, sum)) in samples.iter().zip(&mut sums).enumerate() {
        *sum += (sample - predict(&samples[..order], FIXED[order], 0)).unsigned_abs();
    }
    sums
}

#[test]
fn fixed_estimates_keep_the_original_sampling_for_short_blocks_and_tails() {
    let samples: Vec<_> = (0..4096)
        .map(|index| i64::from((index * index * 19 % 1021) - 510) << 23)
        .collect();
    for length in (1..=31).chain(4088..=4096) {
        let block = &samples[..length];
        let sums = fixed_estimate_sums(block);
        for (order, weights) in FIXED.iter().enumerate().take(length) {
            let predictor = Predictor::new(order, weights);
            assert_eq!(
                predictor.estimate_from_sum(sums[order], length, 33),
                predictor.estimate(block, 33)
            );
        }
    }
}

fn fold_residual(sample: i64) -> Option<u32> {
    (sample.unsigned_abs() <= i32::MAX as u64).then_some(fold(sample))
}

#[test]
fn fixed_windows_match_sliced_history_at_every_order() {
    let weights = [7, -5, 4, -11, 8, 15, -3, 17, 21, -1, 19, -23];
    let samples: Vec<_> = (0..251i64)
        .map(|index| ((index * 317 + index * index * 109) % 13391) - 6677)
        .collect();
    for order in 0..=MAX_ORDER {
        let mut predictor = Predictor::new(order, &weights[..order]);
        predictor.shift = 4;
        let expected: Option<Vec<_>> = (order..samples.len())
            .map(|at| fold_residual(samples[at] - predict(&samples[..at], &weights[..order], 4)))
            .collect();
        assert_eq!(predictor.residual(&samples), expected, "order {order}");
        assert_eq!(
            predictor.residual_for_width(&samples, 16),
            expected,
            "order {order}"
        );
        let mut sum = 0;
        let mut count = 0;
        for at in (order..samples.len()).step_by(7) {
            sum += (samples[at] - predict(&samples[..at], &weights[..order], 4)).unsigned_abs();
            count += 1;
        }
        let mean = (sum as f64) / f64::from(count);
        let estimate = predictor.overhead(24) as f64
            + (samples.len() - order) as f64 * (1.0 + 1.4 * mean).log2();
        assert_eq!(predictor.estimate(&samples, 24), estimate, "order {order}");
    }
    assert_eq!(
        Predictor::new(1, &[1]).residual(&[i32::MIN as i64, 0]),
        None
    );
}

fn fold(sample: i64) -> u32 {
    ((sample << 1) ^ (sample >> 63)) as u32
}

fn linear_predictors(samples: &[i64], search: Search, window: &mut Vec<f64>) -> Vec<Predictor> {
    let edge = (samples.len() / 8).max(1);
    let reciprocal = edge.is_power_of_two().then_some(1.0 / edge as f64);
    let taper = |index: usize| match reciprocal {
        Some(scale) => index as f64 * scale,
        None => index as f64 / edge as f64,
    };
    let (front, rest) = samples.split_at(edge - 1);
    let (middle, back) = rest.split_at(rest.len() - front.len());
    window.clear();
    window.reserve(samples.len());
    window.extend(
        front
            .iter()
            .enumerate()
            .map(|(at, &sample)| sample as f64 * taper(at + 1)),
    );
    window.extend(middle.iter().map(|&sample| sample as f64));
    window.extend(
        back.iter()
            .enumerate()
            .map(|(at, &sample)| sample as f64 * taper(back.len() - at)),
    );
    let lpc_order = search.extended_lpc_order.unwrap_or(search.lpc_order);
    let mut correlation = [0.0; MAX_ORDER + 1];
    match lpc_order {
        4 => correlation[..5].copy_from_slice(&autocorrelation::<5>(window)),
        8 => correlation[..9].copy_from_slice(&autocorrelation::<9>(window)),
        12 => correlation.copy_from_slice(&autocorrelation::<13>(window)),
        _ => {
            for (lag, value) in correlation.iter_mut().enumerate().take(lpc_order + 1) {
                *value = window[lag..].iter().zip(window.iter()).map(|(a, b)| a * b).sum();
            }
        }
    }
    let mut candidates = Vec::with_capacity(lpc_order);
    let mut filter = [0.0; MAX_ORDER];
    let mut error = correlation[0];
    for order in 1..=lpc_order {
        if error <= correlation[0] * 1e-12 {
            break;
        }
        let previous = filter;
        let estimate: f64 = previous[..order - 1]
            .iter()
            .zip(correlation[1..order].iter().rev())
            .map(|(a, b)| a * b)
            .sum();
        let reflection = (correlation[order] - estimate) / error;
        if !reflection.is_finite() || reflection.abs() >= 1.0 {
            break;
        }
        for at in 0..order - 1 {
            filter[at] = previous[at] - reflection * previous[order - 2 - at];
        }
        filter[order - 1] = reflection;
        error *= 1.0 - reflection * reflection;
        if let Some(predictor) = quantize(&filter[..order], search.coefficient_bits) {
            candidates.push(predictor);
        }
    }
    candidates
}

#[cfg(target_arch = "aarch64")]
fn autocorrelation<const LAGS: usize>(window: &[f64]) -> [f64; LAGS] {
    use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64};

    let mut values = [-0.0; LAGS];
    let pairs = LAGS / 2;
    let has_odd = LAGS % 2 != 0;
    // Accumulate independent lags in parallel, keeping exact IEEE-754 mul then add order per lag.
    // SAFETY: aarch64 always supports NEON; `span` has exact length `LAGS`.
    unsafe {
        let mut acc = [vdupq_n_f64(-0.0); 8];
        debug_assert!(pairs <= acc.len());
        let mut odd = -0.0f64;
        for span in window.array_windows::<LAGS>() {
            let sample = span[0];
            let vs = vdupq_n_f64(sample);
            let ptr = span.as_ptr();
            for p in 0..pairs {
                let v = vld1q_f64(ptr.add(p * 2));
                acc[p] = vaddq_f64(acc[p], vmulq_f64(v, vs));
            }
            if has_odd {
                odd += span[LAGS - 1] * sample;
            }
        }
        for p in 0..pairs {
            vst1q_f64(values.as_mut_ptr().add(p * 2), acc[p]);
        }
        if has_odd {
            values[LAGS - 1] = odd;
        }
    }
    let tail = window.len() + 1 - LAGS;
    for (lag, value) in values.iter_mut().enumerate() {
        for (&delayed, &sample) in window[tail + lag..].iter().zip(&window[tail..]) {
            *value += delayed * sample;
        }
    }
    values
}

#[cfg(not(target_arch = "aarch64"))]
fn autocorrelation<const LAGS: usize>(window: &[f64]) -> [f64; LAGS] {
    let mut values = [-0.0; LAGS];
    // Accumulate independent lags in parallel, in the original sum order for each lag.
    for span in window.array_windows::<LAGS>() {
        let sample = span[0];
        for lag in 0..LAGS {
            values[lag] += span[lag] * sample;
        }
    }
    let tail = window.len() + 1 - LAGS;
    for (lag, value) in values.iter_mut().enumerate() {
        for (&delayed, &sample) in window[tail + lag..].iter().zip(&window[tail..]) {
            *value += delayed * sample;
        }
    }
    values
}

#[test]
fn autocorrelation_matches_scalar_sum_order() {
    fn check<const LAGS: usize>(window: &[f64]) {
        for (lag, actual) in autocorrelation::<LAGS>(window).iter().enumerate() {
            let expected: f64 = window[lag..].iter().zip(window).map(|(a, b)| a * b).sum();
            assert_eq!(actual.to_bits(), expected.to_bits(), "lag {lag}");
        }
    }
    let data: Vec<_> = (0..801)
        .map(|at| f64::from((at * 63 % 371) - 190) / f64::from(at % 15 + 1))
        .collect();
    for end in [64, 127, 256, 401, data.len()] {
        check::<5>(&data[..end]);
        check::<9>(&data[..end]);
        check::<13>(&data[..end]);
    }
    check::<13>(&[-0.0; 64]);
}

fn quantize(weights: &[f64], bits: u8) -> Option<Predictor> {
    let peak = weights
        .iter()
        .fold(0.0f64, |largest, weight| largest.max(weight.abs()));
    let limit = f64::from((1i32 << (bits - 1)) - 1);
    let shift = (0..=15)
        .rev()
        .find(|&shift| peak * f64::from(1 << shift) <= limit - 0.5)?;
    let mut fixed = [0; MAX_ORDER];
    let mut error = 0.0;
    let scale = f64::from(1 << shift);
    for (stored, &weight) in fixed.iter_mut().zip(weights) {
        error += weight * scale;
        *stored = error.round() as i64;
        error -= *stored as f64;
    }
    let precision = fixed
        .iter()
        .map(|&value| signed_width(fold(value)))
        .max()?
        .max(1);
    (precision <= 15).then_some(Predictor {
        order: weights.len(),
        coefficients: fixed,
        precision,
        shift,
    })
}

fn signed_width(folded: u32) -> u8 {
    (32 - folded.leading_zeros()) as u8
}

#[derive(Clone, Copy)]
enum Partition {
    Rice(u8),
    Raw(u8),
}

struct RicePlan {
    width: u8,
    order: u8,
    codes: Vec<Partition>,
    bit_len: usize,
}

impl RicePlan {
    fn choose(
        samples: &[u32],
        warmup: usize,
        max_order: u8,
        partitions: &mut Vec<PartitionStats>,
    ) -> Self {
        let block = samples.len() + warmup;
        let max_order = max_order
            .min(block.trailing_zeros() as u8)
            .min((block / (warmup + 1)).ilog2() as u8);
        let mut tree = PartitionTree::new(samples, block >> max_order, warmup, partitions);
        let (mut width, mut order, mut bit_len) = (4, 0, usize::MAX);
        for candidate in 0..=max_order {
            let mut counts = [6, 6];
            let partitions = 1 << candidate;
            for node in partitions..2 * partitions {
                for (index, (_, bits)) in tree.codes(node).into_iter().enumerate() {
                    counts[index] += bits;
                }
            }
            for (index, count) in counts.into_iter().enumerate() {
                if count < bit_len as u64 {
                    width = 4 + index as u8;
                    order = candidate;
                    bit_len = count as usize;
                }
            }
        }
        let partitions = 1 << order;
        let codes = (partitions..2 * partitions)
            .map(|node| tree.codes(node)[usize::from(width - 4)].0)
            .collect();
        Self {
            width,
            order,
            bit_len,
            codes,
        }
    }

    fn write(&self, writer: &mut Writer, samples: &[u32], warmup: usize) {
        writer.put(u64::from(self.width - 4), 2);
        writer.put(u64::from(self.order), 4);
        let stride = (samples.len() + warmup) >> self.order;
        for (&code, part) in self.codes.iter().zip(parts(samples, stride, warmup)) {
            match code {
                Partition::Rice(parameter) => {
                    writer.put(u64::from(parameter), self.width);
                    writer.write_rice_slice(part, parameter);
                }
                Partition::Raw(bits) => {
                    writer.put((1 << self.width) - 1, self.width);
                    writer.put(u64::from(bits), 5);
                    for &sample in part {
                        writer.put(unfold(sample) as u64, bits);
                    }
                }
            }
        }
    }
}

fn parts(samples: &[u32], stride: usize, warmup: usize) -> impl Iterator<Item = &[u32]> {
    let (first, other) = samples.split_at(stride - warmup);
    std::iter::once(first).chain(other.chunks_exact(stride))
}

#[derive(Clone, Default)]
struct PartitionStats {
    sum: u64,
    largest: u32,
    len: u64,
    known: u32,
    quotients: [u64; 31],
}

/// Coarser partitions combine their children's exact quotient sums.
struct PartitionTree<'a> {
    samples: &'a [u32],
    stride: usize,
    warmup: usize,
    leaves: usize,
    nodes: &'a mut [PartitionStats],
}

impl<'a> PartitionTree<'a> {
    fn new(
        samples: &'a [u32],
        stride: usize,
        warmup: usize,
        partitions: &'a mut Vec<PartitionStats>,
    ) -> Self {
        let leaves = (samples.len() + warmup) / stride;
        if partitions.len() < 2 * leaves {
            partitions.resize(2 * leaves, PartitionStats::default());
        }
        let nodes = &mut partitions[..2 * leaves];
        // Reset the validity bits for every candidate. Quotient storage is
        // filled again on demand, so the cached values need not be cleared.
        for (node, part) in nodes[leaves..]
            .iter_mut()
            .zip(parts(samples, stride, warmup))
        {
            let mut sum = 0u64;
            let mut largest = 0u32;
            for &sample in part {
                sum += u64::from(sample);
                largest = largest.max(sample);
            }
            node.known = 0;
            node.len = part.len() as u64;
            node.sum = sum;
            node.largest = largest;
        }
        for index in (1..leaves).rev() {
            let (left, right) = (&nodes[2 * index], &nodes[2 * index + 1]);
            let (sum, largest, len) = (
                left.sum + right.sum,
                left.largest.max(right.largest),
                left.len + right.len,
            );
            let node = &mut nodes[index];
            node.known = 0;
            node.sum = sum;
            node.largest = largest;
            node.len = len;
        }
        Self {
            samples,
            stride,
            warmup,
            leaves,
            nodes,
        }
    }

    fn quotient_sum(&mut self, index: usize, parameter: u32) -> u64 {
        let node = &self.nodes[index];
        if node.largest >> parameter == 0 {
            return 0;
        }
        if parameter == 0 {
            return node.sum;
        }
        let flag = 1 << parameter;
        let slot = parameter as usize;
        if node.known & flag != 0 {
            return node.quotients[slot];
        }
        let sum = if index < self.leaves {
            self.quotient_sum(index * 2, parameter) + self.quotient_sum(index * 2 + 1, parameter)
        } else {
            let leaf = index - self.leaves;
            let start = (leaf * self.stride).saturating_sub(self.warmup);
            let end = (leaf + 1) * self.stride - self.warmup;
            // Neighboring Rice parameters reuse the same shifted residuals.
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            let mut s2 = 0u64;
            let mut s3 = 0u64;
            for &sample in &self.samples[start..end] {
                let shifted = sample >> parameter;
                s0 += u64::from(shifted);
                s1 += u64::from(shifted >> 1);
                s2 += u64::from(shifted >> 2);
                s3 += u64::from(shifted >> 3);
            }
            let sums = [s0, s1, s2, s3];
            let node = &mut self.nodes[index];
            for (offset, (&sum, stored)) in sums.iter().zip(&mut node.quotients[slot..]).enumerate()
            {
                *stored = sum;
                node.known |= flag << offset;
            }
            return s0;
        };
        let node = &mut self.nodes[index];
        node.known |= flag;
        node.quotients[slot] = sum;
        sum
    }

    fn codes(&mut self, index: usize) -> [(Partition, u64); 2] {
        let node = &self.nodes[index];
        let length = node.len;
        let mean = (node.sum / length).max(1).ilog2().min(30);
        let width = signed_width(node.largest);
        let raw = if width < 32 {
            5 + length * u64::from(width)
        } else {
            u64::MAX - 5
        };
        let mut best = [
            (Partition::Raw(width), raw + 4),
            (Partition::Raw(width), raw + 5),
        ];
        let p0 = mean.saturating_sub(1);
        let p1 = mean;
        let p2 = (mean + 1).min(30);
        let p3 = mean.min(14);
        let mut try_param = |tree: &mut Self, parameter: u32| {
            let bits = length * (1 + u64::from(parameter)) + tree.quotient_sum(index, parameter);
            for (method, entry) in best.iter_mut().enumerate() {
                let header = 4 + method as u32;
                if parameter < (1 << header) - 1 && bits + u64::from(header) < entry.1 {
                    *entry = (Partition::Rice(parameter as u8), bits + u64::from(header));
                }
            }
        };
        try_param(self, p0);
        if p1 != p0 {
            try_param(self, p1);
        }
        if p2 != p1 {
            try_param(self, p2);
        }
        if p3 != p0 && p3 != p1 && p3 != p2 {
            try_param(self, p3);
        }
        best
    }
}

#[test]
fn reused_partition_storage_keeps_rice_codes_after_shape_changes() {
    let mut partitions = Vec::new();
    for (block, warmup, mask) in [
        (4096, 4, 0xffff),
        (127, 3, 0),
        (2048, 8, 0xff),
        (4096, 2, 0xff_ffff),
    ] {
        let residuals: Vec<_> = (warmup..block)
            .map(|i| (73_219 * i as u32 + 31) & mask)
            .collect();
        let reused = RicePlan::choose(&residuals, warmup, 5, &mut partitions);
        let fresh = RicePlan::choose(&residuals, warmup, 5, &mut Vec::new());
        let encode = |plan: &RicePlan| {
            let mut writer = Writer::new(Vec::new());
            plan.write(&mut writer, &residuals, warmup);
            writer.finish()
        };
        assert_eq!(reused.bit_len, fresh.bit_len);
        assert_eq!(encode(&reused), encode(&fresh));
    }
}
