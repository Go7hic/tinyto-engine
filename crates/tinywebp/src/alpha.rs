//! Lossless transparency coding for WebP's lossy VP8 image data.

use super::{
    animation, decode, encode_bitstream,
    riff::{set_riff_size, vp8_dimensions, Chunk, Extended, ALPHA_FLAG, ANIMATION_FLAG},
};

/// Recompresses the separate alpha streams of a still or animated WebP picture.
/// The result is strictly smaller than both the source and `byte_ceiling`.
/// Every VP8 and VP8L colour stream stays byte-for-byte intact.
pub fn recompress_alpha(source: &[u8], byte_ceiling: usize) -> Option<Vec<u8>> {
    let picture = Extended::read(source)?;
    if picture.flags & ALPHA_FLAG == 0 {
        return None;
    }
    if picture.flags & ANIMATION_FLAG != 0 {
        return animation::repack_alpha(source, picture)
            .filter(|output| output.len() < byte_ceiling);
    }
    let mut trailing = picture.chunks;
    let mut seen_vp8 = false;
    let mut alpha = None;
    while !trailing.is_empty() {
        let start = source.len() - trailing.len();
        let chunk = Chunk::take(&mut trailing)?;
        match &chunk.tag {
            b"ALPH" if !seen_vp8 && alpha.is_none() => alpha = Some((start, chunk)),
            b"VP8 " if !seen_vp8 && alpha.is_some() => {
                if vp8_dimensions(chunk.payload)? != picture.canvas {
                    return None;
                }
                seen_vp8 = true;
            }
            b"VP8X" | b"VP8 " | b"ALPH" | b"VP8L" | b"ANIM" | b"ANMF" => return None,
            _ => {}
        }
    }
    if !seen_vp8 {
        return None;
    }
    let (start, chunk) = alpha?;
    let overhead = source.len() - chunk.payload.len().next_multiple_of(2);
    let coded = repack_plane(
        chunk.payload,
        picture.canvas,
        byte_ceiling.saturating_sub(overhead).div_ceil(2),
    )?;
    let mut output =
        Vec::with_capacity(source.len() - chunk.whole.len() + coded.len().next_multiple_of(2) + 8);
    output.extend_from_slice(&source[..start]);
    chunk.write_replacement(&mut output, &coded);
    output.extend_from_slice(&source[start + chunk.whole.len()..]);
    set_riff_size(&mut output);
    Some(output)
}

#[derive(Clone, Copy)]
enum Filter {
    None = 0,
    Horizontal = 1,
    Vertical = 2,
    Gradient = 3,
}

const FILTERS: [Filter; 4] = [
    Filter::None,
    Filter::Horizontal,
    Filter::Vertical,
    Filter::Gradient,
];

impl Filter {
    fn from_header(header: u8) -> Self {
        FILTERS[usize::from((header >> 2) & 3)]
    }

    fn prediction(self, samples: &[u8], width: usize, x: usize, i: usize) -> u8 {
        match self {
            Self::None => 0,
            _ if i == 0 => 0,
            _ if x == 0 => samples[i - width],
            _ if i < width => samples[i - 1],
            Self::Horizontal => samples[i - 1],
            Self::Vertical => samples[i - width],
            Self::Gradient => (i16::from(samples[i - 1]) + i16::from(samples[i - width])
                - i16::from(samples[i - width - 1]))
            .clamp(0, 255) as u8,
        }
    }

    fn residuals(self, samples: &[u8], width: usize, residuals: &mut [u8]) {
        if samples.is_empty() {
            return;
        }
        match self {
            Self::None => residuals.copy_from_slice(samples),
            Self::Horizontal => {
                residuals[0] = samples[0];
                for x in 1..width {
                    residuals[x] = samples[x].wrapping_sub(samples[x - 1]);
                }
                for (row_idx, (res_row, smp_row)) in residuals
                    .chunks_exact_mut(width)
                    .zip(samples.chunks_exact(width))
                    .enumerate()
                    .skip(1)
                {
                    let prev_first = samples[(row_idx - 1) * width];
                    res_row[0] = smp_row[0].wrapping_sub(prev_first);
                    for x in 1..width {
                        res_row[x] = smp_row[x].wrapping_sub(smp_row[x - 1]);
                    }
                }
            }
            Self::Vertical => {
                residuals[0] = samples[0];
                for x in 1..width {
                    residuals[x] = samples[x].wrapping_sub(samples[x - 1]);
                }
                for ((res_row, smp_row), prev_row) in residuals
                    .chunks_exact_mut(width)
                    .skip(1)
                    .zip(samples.chunks_exact(width).skip(1))
                    .zip(samples.chunks_exact(width))
                {
                    for ((r, &s), &p) in res_row.iter_mut().zip(smp_row).zip(prev_row) {
                        *r = s.wrapping_sub(p);
                    }
                }
            }
            Self::Gradient => {
                residuals[0] = samples[0];
                for x in 1..width {
                    residuals[x] = samples[x].wrapping_sub(samples[x - 1]);
                }
                for ((res_row, smp_row), prev_row) in residuals
                    .chunks_exact_mut(width)
                    .skip(1)
                    .zip(samples.chunks_exact(width).skip(1))
                    .zip(samples.chunks_exact(width))
                {
                    res_row[0] = smp_row[0].wrapping_sub(prev_row[0]);
                    for x in 1..width {
                        let pred = (i16::from(smp_row[x - 1]) + i16::from(prev_row[x])
                            - i16::from(prev_row[x - 1]))
                        .clamp(0, 255) as u8;
                        res_row[x] = smp_row[x].wrapping_sub(pred);
                    }
                }
            }
        }
    }
}

pub(super) fn decode_plane(input: &[u8], (width, height): (usize, usize)) -> Option<Vec<u8>> {
    let (&header, stream) = input.split_first()?;
    let count = width.checked_mul(height)?;
    if header & 0xe0 != 0 || count == 0 || count > super::MAX_PIXELS {
        return None;
    }
    let mut samples = match header & 3 {
        0 if stream.len() == count => stream.to_vec(),
        1 => decode::decode_image_stream(stream, width, height)?
            .into_iter()
            .map(|pixel| (pixel >> 8) as u8)
            .collect(),
        _ => return None,
    };
    let filter = Filter::from_header(header);
    if !matches!(filter, Filter::None) {
        for i in 0..samples.len() {
            samples[i] = samples[i].wrapping_add(filter.prediction(&samples, width, i % width, i));
        }
    }
    Some(samples)
}

pub(super) fn encode_vp8_alpha(samples: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut best = Vec::with_capacity(1 + samples.len());
    best.push(0);
    best.extend_from_slice(samples);
    let results = super::par_map(FILTERS.to_vec(), |filter| {
        let mut residuals = vec![0; samples.len()];
        filter.residuals(samples, width, &mut residuals);
        let mut rgba = vec![0; samples.len() * 4];
        for (pixel, &residual) in rgba.chunks_exact_mut(4).zip(&residuals) {
            pixel.copy_from_slice(&[0, residual, 0, 255]);
        }
        encode_bitstream(&rgba, width as u32, height as u32, true)
            .ok()
            .map(|coded| (filter, coded))
    });
    for (filter, mut coded) in results.into_iter().flatten() {
        if (coded.len() - 4).div_ceil(2) < best.len().div_ceil(2) {
            coded[4] = (filter as u8) << 2 | 1;
            best = coded.split_off(4);
        }
    }
    best
}

pub(super) fn recompress_plane(input: &[u8], dimensions: (usize, usize)) -> Option<Vec<u8>> {
    repack_plane(input, dimensions, input.len().div_ceil(2))
}

fn repack_plane(input: &[u8], dimensions: (usize, usize), words_ceiling: usize) -> Option<Vec<u8>> {
    let mut best_words = input.len().div_ceil(2).min(words_ceiling);
    if best_words <= 1 {
        return None;
    }
    let (width, height) = dimensions;
    let original = decode_plane(input, dimensions)?;
    let mut best = None;
    let mut residuals = vec![0; original.len()];
    let (entropy, runs) = estimate_filters(&original, width, &mut residuals);
    drop(residuals);
    let mut try_filter = [false; 4];
    try_filter[entropy as usize] = true;
    try_filter[runs as usize] = true;
    if input[0] & 3 == 1 {
        try_filter[Filter::from_header(input[0]) as usize] = true;
    }
    let filters: Vec<Filter> = FILTERS
        .into_iter()
        .filter(|filter| try_filter[*filter as usize])
        .collect();
    let results = super::par_map(filters, |filter| {
        let mut residuals = vec![0; original.len()];
        filter.residuals(&original, width, &mut residuals);
        let mut rgba = vec![0; original.len() * 4];
        for (pixel, &residual) in rgba.chunks_exact_mut(4).zip(&residuals) {
            pixel.copy_from_slice(&[0, residual, 0, 255]);
        }
        let coded = encode_bitstream(&rgba, width as u32, height as u32, false).ok()?;
        Some((filter, coded))
    });
    for result in results {
        let (filter, mut coded) = result?;
        // The lossless image header is implicit here. Retain the level-reduction hint.
        let words = (coded.len() - 4).div_ceil(2);
        if words < best_words {
            best_words = words;
            let offset = 4;
            coded[offset] = (input[0] & 0x10) | (filter as u8) << 2 | 1;
            best = Some(coded.split_off(offset));
        }
    }
    let best = best?;
    (decode_plane(&best, dimensions)? == original).then_some(best)
}

fn estimate_filters(samples: &[u8], width: usize, residuals: &mut [u8]) -> (Filter, Filter) {
    let mut best_entropy = (f64::INFINITY, Filter::None);
    let mut best_runs = (f64::INFINITY, Filter::None);
    for filter in FILTERS {
        filter.residuals(samples, width, residuals);
        let mut counts = [0; 256];
        let mut literals = [0; 256];
        let mut literal_count = 0;
        for (i, &value) in residuals.iter().enumerate() {
            counts[usize::from(value)] += 1;
            // The encoder can replace stretches matching the left pixel or
            // the previous row with cheap forward copies.
            if (i == 0 || value != residuals[i - 1]) && (i < width || value != residuals[i - width])
            {
                literals[usize::from(value)] += 1;
                literal_count += 1;
            }
        }
        let entropy = entropy_bits(&counts, samples.len());
        // Approximate the control cost of starting a new literal or copy.
        let runs = entropy_bits(&literals, literal_count) + 2.0 * literal_count as f64;
        if entropy < best_entropy.0 {
            best_entropy = (entropy, filter);
        }
        if runs < best_runs.0 {
            best_runs = (runs, filter);
        }
    }
    (best_entropy.1, best_runs.1)
}

fn entropy_bits(counts: &[usize; 256], total: usize) -> f64 {
    let log_total = (total as f64).log2();
    counts
        .iter()
        .filter(|&&count| count != 0)
        .map(|&count| {
            let count = count as f64;
            count * (log_total - count.log2())
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_filters_handle_wrapping_and_single_pixel_edges() {
        let expected = [250, 5, 0, 7];
        let inputs = [
            [0, 250, 5, 0, 7],
            [4, 250, 11, 6, 7],
            [8, 250, 11, 6, 2],
            [12, 250, 11, 6, 7],
        ];
        for input in inputs {
            assert_eq!(
                decode_plane(&input, (2, 2)).as_deref(),
                Some(expected.as_slice())
            );
        }

        for filter in FILTERS.into_iter().skip(1) {
            let input = [(filter as u8) << 2, 250, 11, 251, 7];
            for dimensions in [(1, 4), (4, 1)] {
                assert_eq!(
                    decode_plane(&input, dimensions).as_deref(),
                    Some(expected.as_slice())
                );
            }
        }
        assert!(decode_plane(&[0x20, 0], (1, 1)).is_none());
        assert!(decode_plane(&[0, 0], (1, 2)).is_none());
    }

    #[test]
    fn fast_filter_residuals_match_pointwise_prediction() {
        let samples: Vec<u8> = (0..63u8).map(|i| i.wrapping_mul(37)).collect();
        for width in [1, 3, 7, 9, 63] {
            let mut fast = vec![0u8; samples.len()];
            for filter in FILTERS {
                filter.residuals(&samples, width, &mut fast);
                for (i, &sample) in samples.iter().enumerate() {
                    let expected = sample.wrapping_sub(filter.prediction(&samples, width, i % width, i));
                    assert_eq!(fast[i], expected);
                }
            }
        }
    }
}
