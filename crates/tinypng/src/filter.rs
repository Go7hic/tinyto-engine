//! PNG row prediction on bytes, including packed low-depth indexed rows.

pub(crate) fn plain(samples: &[u8], row_bytes: usize, output_len: usize) -> Vec<u8> {
    let mut output = Vec::with_capacity(output_len);
    for row in samples.chunks_exact(row_bytes) {
        output.push(0);
        output.extend_from_slice(row);
    }
    output
}

#[cfg(feature = "apng-native")]
pub(crate) fn fixed_into(
    rows: &mut [u8],
    samples: &[u8],
    row_bytes: usize,
    stride: usize,
    kind: u8,
) {
    let zero = vec![0; row_bytes];
    let mut above = zero.as_slice();
    for (y, (row, filtered)) in samples
        .chunks_exact(row_bytes + 1)
        .zip(rows.chunks_exact_mut(row_bytes + 1))
        .enumerate()
    {
        let row = &row[1..];
        let (method, filtered) = filtered.split_first_mut().unwrap();
        *method = if y == 0 && kind > 1 { 1 } else { kind };
        match *method {
            0 => filtered.copy_from_slice(row),
            1 => {
                predict_sub(filtered, row, stride);
            }
            2 => {
                predict_up(filtered, row, above);
            }
            3 => {
                predict_avg(filtered, row, above, stride);
            }
            4 => {
                predict_paeth(filtered, row, above, stride);
            }
            _ => unreachable!(),
        }
        above = row;
    }
}

#[cfg(feature = "apng-native")]
pub(crate) fn entropy_sub_up_into(
    rows: &mut [u8],
    samples: &[u8],
    row_bytes: usize,
    stride: usize,
) {
    let entropy_reward = |row: &[u8]| {
        let mut counts = [0u32; 256];
        for &byte in row {
            counts[usize::from(byte)] += 1;
        }
        counts
            .into_iter()
            .filter(|&count| count > 1)
            .map(|count| {
                let count = f64::from(count);
                count * count.log2()
            })
            .sum::<f64>()
    };
    let mut up = vec![0; row_bytes];
    let zero = vec![0; row_bytes];
    let mut above = zero.as_slice();
    for (row, filtered) in samples
        .chunks_exact(row_bytes + 1)
        .zip(rows.chunks_exact_mut(row_bytes + 1))
    {
        let row = &row[1..];
        let (method, filtered) = filtered.split_first_mut().unwrap();
        predict_sub(filtered, row, stride);
        predict_up(&mut up, row, above);
        *method = 1;
        if entropy_reward(&up) > entropy_reward(filtered) {
            filtered.copy_from_slice(&up);
            *method = 2;
        }
        above = row;
    }
}

#[inline]
fn filter_adaptive_row(
    dst: &mut [u8],
    row: &[u8],
    above: &[u8],
    stride: usize,
    scratch: &mut [u8],
) -> bool {
    let (method, out) = dst.split_first_mut().unwrap();
    *method = 0;
    out.copy_from_slice(row);
    let mut best = score(row);
    for filter in 1..=4 {
        let cost = match filter {
            1 => predict_sub(scratch, row, stride),
            2 => predict_up(scratch, row, above),
            3 => predict_avg(scratch, row, above, stride),
            4 => predict_paeth(scratch, row, above, stride),
            _ => unreachable!(),
        };
        if cost < best {
            best = cost;
            *method = filter;
            out.copy_from_slice(scratch);
        }
    }
    *method != 0
}

pub(crate) fn adaptive(
    samples: &[u8],
    row_bytes: usize,
    stride: usize,
    output_len: usize,
) -> (Vec<u8>, bool) {
    let line = row_bytes + 1;
    let mut output = vec![0u8; output_len];

    #[cfg(feature = "parallel")]
    {
        let rows = if row_bytes > 0 {
            samples.len() / row_bytes
        } else {
            0
        };
        if samples.len() >= 32 * 1024 && rows >= 16 {
            use rayon::prelude::*;
            const CHUNK_ROWS: usize = 32;
            let zero = vec![0u8; row_bytes];
            let varies = output
                .par_chunks_mut(CHUNK_ROWS * line)
                .enumerate()
                .map(|(chunk_idx, out_chunk)| {
                    let first_y = chunk_idx * CHUNK_ROWS;
                    let mut scratch = vec![0u8; row_bytes];
                    let mut chunk_varies = false;
                    for (dy, dst) in out_chunk.chunks_exact_mut(line).enumerate() {
                        let y = first_y + dy;
                        let row = &samples[y * row_bytes..(y + 1) * row_bytes];
                        let above = if y == 0 {
                            zero.as_slice()
                        } else {
                            &samples[(y - 1) * row_bytes..y * row_bytes]
                        };
                        chunk_varies |=
                            filter_adaptive_row(dst, row, above, stride, &mut scratch);
                    }
                    chunk_varies
                })
                .reduce(|| false, |a, b| a | b);
            return (output, varies);
        }
    }

    let mut scratch = vec![0; row_bytes];
    let zero = vec![0; row_bytes];
    let mut above = zero.as_slice();
    let mut varies = false;
    for (row, dst) in samples
        .chunks_exact(row_bytes)
        .zip(output.chunks_exact_mut(line))
    {
        varies |= filter_adaptive_row(dst, row, above, stride, &mut scratch);
        above = row;
    }
    (output, varies)
}

fn build_fixed_block(
    samples: &[u8],
    row_bytes: usize,
    stride: usize,
    zero: &[u8],
    first: usize,
    end: usize,
    kind: u8,
) -> Vec<u8> {
    let line = row_bytes + 1;
    let mut trial = vec![0u8; (end - first) * line];
    for (dy, dst) in trial.chunks_exact_mut(line).enumerate() {
        let y = first + dy;
        let row = &samples[y * row_bytes..(y + 1) * row_bytes];
        let above = if y == 0 {
            zero
        } else {
            &samples[(y - 1) * row_bytes..y * row_bytes]
        };
        let (method, output) = dst.split_first_mut().unwrap();
        *method = kind;
        match kind {
            0 => output.copy_from_slice(row),
            1 => {
                predict_sub(output, row, stride);
            }
            2 => {
                predict_up(output, row, above);
            }
            3 => {
                predict_avg(output, row, above, stride);
            }
            4 => {
                predict_paeth(output, row, above, stride);
            }
            _ => unreachable!(),
        }
    }
    trial
}

/// Reuses a single fixed predictor in each 32-row block. The current schedule
/// is another candidate. Estimate each one with the preceding bytes in view,
/// then let the full compressor decide whether the new schedule is worthwhile.
pub(crate) fn block_schedule(
    samples: &[u8],
    row_bytes: usize,
    stride: usize,
    baseline: &[u8],
) -> Option<Vec<u8>> {
    const ROWS: usize = 32;
    const HISTORY: usize = 4096;
    if samples.len() < 32 * 1024 || samples.len() > 1024 * 1024 {
        return None;
    }
    let line = row_bytes + 1;
    let mut selected = Vec::with_capacity(baseline.len());
    let zero = vec![0; row_bytes];
    let rows = samples.len() / row_bytes;
    for first in (0..rows).step_by(ROWS) {
        let end = (first + ROWS).min(rows);
        let original = &baseline[first * line..end * line];
        let history = &selected[selected.len().saturating_sub(HISTORY)..];

        let eval_trial = |kind: u8| -> Option<(usize, Vec<u8>)> {
            let trial = build_fixed_block(samples, row_bytes, stride, &zero, first, end, kind);
            if trial == original {
                return None;
            }
            let mut probe = Vec::with_capacity(history.len() + trial.len());
            probe.extend_from_slice(history);
            probe.extend_from_slice(&trial);
            Some((super::deflate::quick_bits(&probe), trial))
        };

        let eval_original = || {
            let mut probe = Vec::with_capacity(history.len() + original.len());
            probe.extend_from_slice(history);
            probe.extend_from_slice(original);
            super::deflate::quick_bits(&probe)
        };

        #[cfg(feature = "parallel")]
        let (mut best_score, candidates): (usize, Vec<Option<(usize, Vec<u8>)>>) = {
            use rayon::prelude::*;
            rayon::join(eval_original, || {
                (0u8..=4).into_par_iter().map(eval_trial).collect()
            })
        };
        #[cfg(not(feature = "parallel"))]
        let (mut best_score, candidates): (usize, Vec<Option<(usize, Vec<u8>)>>) = (
            eval_original(),
            (0u8..=4).map(eval_trial).collect(),
        );

        let mut best: Option<Vec<u8>> = None;
        for candidate in candidates.into_iter().flatten() {
            if candidate.0 < best_score {
                best_score = candidate.0;
                best = Some(candidate.1);
            }
        }
        match best {
            Some(chosen) => selected.extend_from_slice(&chosen),
            None => selected.extend_from_slice(original),
        }
    }
    (selected != baseline).then_some(selected)
}

#[inline]
fn score(row: &[u8]) -> u64 {
    row.iter()
        .map(|&byte| u64::from((byte as i8).unsigned_abs()))
        .sum()
}

#[inline]
fn predict_sub(output: &mut [u8], row: &[u8], stride: usize) -> u64 {
    let first = stride.min(row.len());
    let mut cost = 0u64;
    for (&byte, residual) in row[..first].iter().zip(&mut output[..first]) {
        *residual = byte;
        cost += u64::from((byte as i8).unsigned_abs());
    }
    for ((&byte, &left), residual) in row[first..]
        .iter()
        .zip(&row[..row.len() - first])
        .zip(&mut output[first..])
    {
        let r = byte.wrapping_sub(left);
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    cost
}

#[inline]
fn predict_up(output: &mut [u8], row: &[u8], above: &[u8]) -> u64 {
    let mut cost = 0u64;
    for ((&byte, &up), residual) in row.iter().zip(above).zip(output.iter_mut()) {
        let r = byte.wrapping_sub(up);
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    cost
}

#[inline]
fn predict_avg(output: &mut [u8], row: &[u8], above: &[u8], stride: usize) -> u64 {
    let first = stride.min(row.len());
    let mut cost = 0u64;
    for ((&byte, &up), residual) in row[..first]
        .iter()
        .zip(&above[..first])
        .zip(&mut output[..first])
    {
        let r = byte.wrapping_sub(up >> 1);
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    let tail_len = row.len() - first;
    for (((&byte, &left), &up), residual) in row[first..]
        .iter()
        .zip(&row[..tail_len])
        .zip(&above[first..])
        .zip(&mut output[first..])
    {
        let pred = ((u16::from(left) + u16::from(up)) >> 1) as u8;
        let r = byte.wrapping_sub(pred);
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    cost
}

#[inline]
fn predict_paeth(output: &mut [u8], row: &[u8], above: &[u8], stride: usize) -> u64 {
    let first = stride.min(row.len());
    let mut cost = 0u64;
    // For x < stride, left == 0 and upper_left == 0, so paeth(0, up, 0) == up always.
    for ((&byte, &up), residual) in row[..first]
        .iter()
        .zip(&above[..first])
        .zip(&mut output[..first])
    {
        let r = byte.wrapping_sub(up);
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    let tail_len = row.len() - first;
    for ((((&byte, &left), &up), &upper_left), residual) in row[first..]
        .iter()
        .zip(&row[..tail_len])
        .zip(&above[first..])
        .zip(&above[..tail_len])
        .zip(&mut output[first..])
    {
        let r = byte.wrapping_sub(paeth(left, up, upper_left));
        *residual = r;
        cost += u64::from((r as i8).unsigned_abs());
    }
    cost
}

#[inline(always)]
pub(crate) fn paeth(left: u8, up: u8, upper_left: u8) -> u8 {
    let (a, b, c) = (i16::from(left), i16::from(up), i16::from(upper_left));
    let (da, db, dc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
    if da <= db && da <= dc {
        left
    } else if db <= dc {
        up
    } else {
        upper_left
    }
}
