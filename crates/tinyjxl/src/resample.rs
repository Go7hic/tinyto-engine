use super::{
    BitWriter, DecodeError, EncodeError, MAX_SIDE, Pixels, Raster, decode, encode_lossless,
    write_headers,
};

// The default JPEG XL 2× and 4× upsampling weights (ISO/IEC 18181-1).
const WEIGHTS_2: [f32; 15] = [
    -0.01716200,
    -0.03452303,
    -0.04022174,
    -0.02921014,
    -0.00624645,
    0.14111091,
    0.28896755,
    0.00278718,
    -0.01610267,
    0.56661550,
    0.03777607,
    -0.01986694,
    -0.03144731,
    -0.01185068,
    -0.00213539,
];
const WEIGHTS_4: [f32; 55] = [
    -0.02419067,
    -0.03491987,
    -0.03693351,
    -0.03094285,
    -0.00529785,
    -0.01663432,
    -0.03556863,
    -0.03888905,
    -0.03516850,
    -0.00989469,
    0.23651958,
    0.33392945,
    -0.01073543,
    -0.01313181,
    -0.03556694,
    0.13048175,
    0.40103025,
    0.03951150,
    -0.02077584,
    0.46914198,
    -0.00209270,
    -0.01484589,
    -0.04064806,
    0.18942530,
    0.56279892,
    0.06674400,
    -0.02335494,
    -0.03551682,
    -0.00754830,
    -0.02267919,
    -0.02363578,
    0.00315804,
    -0.03399098,
    -0.01359519,
    -0.00091653,
    -0.00335467,
    -0.01163294,
    -0.01610294,
    -0.00974088,
    -0.00191622,
    -0.01095446,
    -0.03198464,
    -0.04455121,
    -0.02799790,
    -0.00645912,
    0.06390599,
    0.22963888,
    0.00630981,
    -0.01897349,
    0.67537268,
    0.08483369,
    -0.02534994,
    -0.02205197,
    -0.01667999,
    -0.00384443,
];

/// Encode a reduced RGB raster using JPEG XL frame upsampling at display time.
/// Opaque alpha is preserved when present. Refinement fits the reduced samples
/// against the full-size raster using the decoder's interpolation filter.
pub fn encode_subsampled(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    factor: u8,
    refinement: u8,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height, factor) = (width as usize, height as usize, usize::from(factor));
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || width * height > 4_000_000
    {
        return Err(EncodeError::Dimensions);
    }
    if !matches!(factor, 2 | 4) || refinement > 8 {
        return Err(EncodeError::Quantization);
    }
    let (samples, channels) = match pixels {
        Pixels::Rgb(samples) => (samples, 3),
        Pixels::Rgba(samples) => (samples, 4),
    };
    if samples.len() != width * height * channels {
        return Err(EncodeError::RasterLength);
    }
    if channels == 4 && samples.iter().skip(3).step_by(4).any(|&alpha| alpha != 255) {
        return Err(EncodeError::Unsupported);
    }
    let coded_width = width.div_ceil(factor);
    let coded_height = height.div_ceil(factor);
    let mut reduced = Vec::with_capacity(coded_width * coded_height);
    for y in (0..height).step_by(factor) {
        for x in (0..width).step_by(factor) {
            let right = (x + factor).min(width);
            let bottom = (y + factor).min(height);
            let mut sum = [0.0; 3];
            for row in y..bottom {
                let start = (row * width + x) * channels;
                let len = (right - x) * channels;
                for pixel in samples[start..][..len].chunks_exact(channels) {
                    for c in 0..3 {
                        sum[c] += f32::from(pixel[c]);
                    }
                }
            }
            reduced.push(sum.map(|value| value / ((bottom - y) * (right - x)) as f32));
        }
    }
    if refinement > 0 {
        let xs = coordinates(width, coded_width, factor);
        let ys = coordinates(height, coded_height, factor);
        let filter = Kernel::new(factor);
        let mut change = vec![[0.0; 3]; reduced.len()];
        for _ in 0..refinement {
            change.fill([0.0; 3]);
            for (row, &y) in samples.chunks_exact(width * channels).zip(&ys) {
                for (pixel, &x) in row.chunks_exact(channels).zip(&xs) {
                    let weights = filter.weights(x.phase, y.phase);
                    let indices = indices(x, y, coded_width);
                    let rendered = filtered(weights, &indices, |index| reduced[index]);
                    let residual =
                        std::array::from_fn::<_, 3, _>(|c| f32::from(pixel[c]) - rendered[c]);
                    for (&weight, index) in weights.iter().zip(indices) {
                        for c in 0..3 {
                            change[index][c] += residual[c] * weight;
                        }
                    }
                }
            }
            let step = 0.85 / (factor * factor) as f32;
            for (pixel, delta) in reduced.iter_mut().zip(&change) {
                for c in 0..3 {
                    pixel[c] = (pixel[c] + step * delta[c]).clamp(0.0, 255.0);
                }
            }
        }
    }
    let mut packed = Vec::with_capacity(reduced.len() * channels);
    for pixel in reduced {
        packed.extend(pixel.map(|channel| channel.round_ties_even() as u8));
        if channels == 4 {
            packed.push(255);
        }
    }
    let pixels = if channels == 4 {
        Pixels::Rgba(&packed)
    } else {
        Pixels::Rgb(&packed)
    };
    let coded = encode_lossless(pixels, coded_width as u32, coded_height as u32)?;
    let (group_side, data) = decode::group_data(&coded).map_err(|_| EncodeError::Unsupported)?;
    let mut frame = BitWriter::default();
    write_headers(
        &mut frame,
        width,
        height,
        channels == 4,
        group_side,
        factor.ilog2() as u16,
        false,
    );
    frame.output.extend_from_slice(data);
    Ok(frame.output)
}

pub(super) fn upsample(
    raster: Raster,
    width: usize,
    height: usize,
    factor: usize,
) -> Result<Raster, DecodeError> {
    let (coded_width, coded_height) = (raster.width as usize, raster.height as usize);
    let channels = usize::from(raster.channels);
    let mut output = Vec::new();
    output
        .try_reserve_exact(width * height * channels)
        .map_err(|_| DecodeError::Allocation)?;
    let xs = coordinates(width, coded_width, factor);
    let ys = coordinates(height, coded_height, factor);
    let filter = Kernel::new(factor);
    for y in ys {
        for &x in &xs {
            let indices = indices(x, y, coded_width);
            let weights = filter.weights(x.phase, y.phase);
            let pixel = filtered::<4>(weights, &indices, |index| {
                let start = index * channels;
                std::array::from_fn(|c| {
                    if c >= channels {
                        0.0
                    } else {
                        f32::from(raster.samples[start + c]) * (1.0 / 255.0)
                    }
                })
            });
            output.extend(
                pixel[..channels]
                    .iter()
                    .map(|&value| (255.0 * value).round_ties_even() as u8),
            );
        }
    }
    Ok(Raster {
        width: width as u32,
        height: height as u32,
        channels: raster.channels,
        samples: output,
    })
}

fn filtered<const C: usize>(
    weights: &[f32; 25],
    indices: &[usize; 25],
    sample: impl Fn(usize) -> [f32; C],
) -> [f32; C] {
    let middle = sample(indices[12]);
    let (mut sum, mut min, mut max) = ([0.0; C], middle, middle);
    for (&weight, &index) in weights.iter().zip(indices) {
        let sample = sample(index);
        for c in 0..C {
            min[c] = min[c].min(sample[c]);
            max[c] = max[c].max(sample[c]);
            sum[c] = weight.mul_add(sample[c], sum[c]);
        }
    }
    std::array::from_fn(|c| sum[c].clamp(min[c], max[c]))
}

#[derive(Clone, Copy)]
struct Coordinate {
    phase: usize,
    source: [usize; 5],
}

fn coordinates(output: usize, coded: usize, factor: usize) -> Vec<Coordinate> {
    (0..output)
        .map(|at| Coordinate {
            phase: at % factor,
            source: std::array::from_fn(|tap| {
                let period = 2 * coded as isize;
                let at = (at as isize / factor as isize + tap as isize - 2).rem_euclid(period);
                at.min(period - 1 - at) as usize
            }),
        })
        .collect()
}

fn indices(x: Coordinate, y: Coordinate, stride: usize) -> [usize; 25] {
    std::array::from_fn(|i| y.source[i / 5] * stride + x.source[i % 5])
}

struct Kernel {
    factor: usize,
    weights: [[f32; 25]; 16],
}

impl Kernel {
    fn new(factor: usize) -> Self {
        let encoded: &[f32] = if factor == 2 { &WEIGHTS_2 } else { &WEIGHTS_4 };
        let half = factor / 2;
        let tap_index = |phase, tap| {
            if phase < half {
                5 * phase + tap
            } else {
                5 * (factor - 1 - phase) + 4 - tap
            }
        };
        let mut weights = [[0.0; 25]; 16];
        for (phase, kernel) in weights[..factor * factor].iter_mut().enumerate() {
            for (tap, weight) in kernel.iter_mut().enumerate() {
                let x = tap_index(phase % factor, tap % 5);
                let y = tap_index(phase / factor, tap / 5);
                let (low, high) = (x.min(y), x.max(y));
                let index = 5 * half * low - low * low.saturating_sub(1) / 2 + high - low;
                *weight = encoded[index];
            }
        }
        Self { factor, weights }
    }

    fn weights(&self, x: usize, y: usize) -> &[f32; 25] {
        &self.weights[y * self.factor + x]
    }
}
