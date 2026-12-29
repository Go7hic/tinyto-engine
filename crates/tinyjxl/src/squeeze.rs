//! Still-image JPEG XL Modular coding with quantized Squeeze detail bands.

use super::{BitWriter, COPY, EncodeError, Image, Pixels, ans, lossy, photo, plane_residuals, xyb};
use lossy::ActivitySplit;

const GROUP_SIDE: usize = 1024;
const MAX_LEVELS: u8 = 6;
pub(super) const MAX_STEP: u16 = 2048;

/// Encode with Squeeze transforms and separate luma and chroma detail steps.
/// Unit steps reconstruct the original samples, including straight alpha.
pub fn encode_squeezed(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    levels: u8,
    luminance: u16,
    chroma: u16,
) -> Result<Vec<u8>, EncodeError> {
    encode(
        pixels,
        (width, height),
        levels,
        [luminance, chroma, chroma],
        false,
    )
}

/// Encode a Squeeze frame in the JPEG XL XYB color space, preserving straight alpha.
pub fn encode_squeezed_xyb(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    levels: u8,
    detail_steps: [u16; 3],
) -> Result<Vec<u8>, EncodeError> {
    encode(pixels, (width, height), levels, detail_steps, true)
}

fn encode(
    pixels: Pixels<'_>,
    (width, height): (u32, u32),
    levels: u8,
    strengths: [u16; 3],
    opsin: bool,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = (width as usize, height as usize);
    if !(1..=GROUP_SIDE).contains(&width) || !(1..=GROUP_SIDE).contains(&height) {
        return Err(EncodeError::Dimensions);
    }
    if !(1..=MAX_LEVELS).contains(&levels)
        || strengths.iter().any(|step| !(1..=MAX_STEP).contains(step))
    {
        return Err(EncodeError::Quantization);
    }
    let (samples, channels) = match pixels {
        Pixels::Rgb(samples) => (samples, 3),
        Pixels::Rgba(samples) => (samples, 4),
    };
    if samples.len() != width * height * channels {
        return Err(EncodeError::RasterLength);
    }
    let image = Image {
        width,
        height,
        samples,
        channels,
    };
    let start = Shape { width, height };
    let mut shape = start;
    let mut axes = Vec::new();
    for _ in 0..levels {
        for axis in [Axis::Horizontal, Axis::Vertical] {
            if axis.inner(shape) > 1 {
                axes.push(axis);
                shape = axis.split(shape).0;
            }
        }
    }
    if axes.is_empty() {
        return super::encode_lossless(pixels, width as u32, height as u32);
    }
    let mut planes = Vec::with_capacity(axes.len() * 3 + channels);
    planes.resize_with(axes.len() * 3 + 3, || Band {
        predictor: 0,
        step: 1,
        width: 0,
        tokens: Vec::new(),
    });
    let mut color_planes: [Vec<i16>; 3] = std::array::from_fn(|_| Vec::with_capacity(start.len()));
    let xyb = opsin.then(xyb::Encoder::new);
    for pixel in samples.chunks_exact(channels) {
        let color = match &xyb {
            Some(xyb) => xyb.convert(pixel[0], pixel[1], pixel[2]),
            None => {
                let [luma, co, cg, _] = photo::Transform::YCoCg.samples(pixel);
                [luma, co, cg]
            }
        };
        for (plane, sample) in color_planes.iter_mut().zip(color) {
            plane.push(sample);
        }
    }
    for (channel, (values, strength)) in color_planes.into_iter().zip(strengths).enumerate() {
        let (base, details) = decompose(start, values, &axes, strength as i16)?;
        for (index, band) in std::iter::once(base).chain(details).enumerate() {
            planes[3 * index + channel] = band;
        }
    }
    if channels == 4 {
        planes.push(Band {
            predictor: 5,
            step: 1,
            width,
            tokens: plane_residuals(width, height, |x, y| {
                i16::from(samples[(y * width + x) * 4 + 3])
            }),
        });
    }
    let mut models = Vec::new();
    let mut bands = Vec::with_capacity(planes.len());
    for plane in &planes {
        let (split, histograms) = plane.models()?;
        bands.push((split, models.len()));
        models.extend(histograms);
    }
    let mut group = BitWriter::default();
    group.put(u16::from(!opsin), 1);
    if opsin {
        for value in xyb::DC_WEIGHTS {
            group.put(value, 16);
        }
    }
    group.put(1, 1); // Global Modular tree.
    let predictors: Vec<_> = planes
        .iter()
        .zip(&bands)
        .map(|(band, &(split, _))| (band.predictor, band.step, split))
        .collect();
    let map = lossy::prediction_tree(&mut group, &predictors);
    photo::config(&mut group, &map, &models, false);
    group.put(1, 1); // Use the global tree.
    group.put(1, 1); // Default weighted predictor parameters.
    if opsin {
        group.put(1, 2); // Squeeze only.
    } else {
        group.put(2, 2);
        group.put(0, 4); // Two transforms.
        group.put(0, 2); // Reversible color transform.
        group.put(0, 5); // Starts at channel zero.
        group.put(0, 2); // YCoCg.
    }
    group.put(2, 2); // Squeeze transform.
    group.put(1, 2);
    group.put((axes.len() - 1) as u16, 4);
    for axis in axes {
        group.put(u16::from(axis == Axis::Horizontal), 1);
        group.put(1, 1); // In-place insertion of details.
        group.put(0, 5); // Starts at channel zero.
        group.put(2, 2); // Three color planes.
    }
    let mut stream = ans::Encoder::new();
    for (band, &(split, offset)) in planes.iter().zip(&bands).rev() {
        for (at, &code) in band.tokens.iter().enumerate().rev() {
            let context = split.map_or(0, |split| band.activity(at, split));
            let model = &models[offset + context];
            let (symbol, extra, width) = model.uint.token(usize::from(code));
            stream.push(&model.ans, symbol, extra, width);
        }
    }
    stream.finish(&mut group);
    group.align();
    Ok(image.assemble_frame(GROUP_SIDE, BitWriter::default(), vec![group.output], opsin))
}

struct Band {
    predictor: u16,
    step: i16,
    width: usize,
    tokens: Vec<u16>,
}

impl Band {
    fn models(&self) -> Result<(Option<ActivitySplit>, Vec<photo::Histogram>), EncodeError> {
        let mut counts = [0; photo::RESIDUAL_VALUES];
        for &token in &self.tokens {
            let count = counts
                .get_mut(usize::from(token))
                .ok_or(EncodeError::Quantization)?;
            *count += 1;
        }
        let copies = [0; super::SYMBOLS - COPY];
        let histogram = |counts| photo::Histogram::from_residuals(counts, &copies, 0);
        if self.predictor != 0 || self.tokens.len() < 256 {
            return Ok((None, vec![histogram(&counts)]));
        }
        let mut best = None;
        let mut best_cost = photo::entropy(&counts);
        for property in [4, 5] {
            for threshold in [0, self.step as u16] {
                let split = ActivitySplit {
                    property,
                    threshold,
                };
                let mut conditioned = [[0; photo::RESIDUAL_VALUES]; 2];
                for (index, &token) in self.tokens.iter().enumerate() {
                    conditioned[self.activity(index, split)][usize::from(token)] += 1;
                }
                let cost =
                    photo::entropy(&conditioned[0]) + photo::entropy(&conditioned[1]) + 160.0;
                if cost < best_cost {
                    best = Some((split, conditioned));
                    best_cost = cost;
                }
            }
        }
        Ok(match best {
            Some((split, [quiet, active])) => {
                (Some(split), vec![histogram(&quiet), histogram(&active)])
            }
            None => (None, vec![histogram(&counts)]),
        })
    }

    fn activity(&self, at: usize, split: ActivitySplit) -> usize {
        let left = (at % self.width != 0).then(|| at - 1);
        let top = at.checked_sub(self.width);
        let neighbor = if split.property == 4 {
            top.or(left)
        } else {
            left.or(top)
        };
        let token = neighbor.map_or(0, |index| self.tokens[index]);
        let magnitude = u32::from(token.div_ceil(2)) * self.step as u32;
        usize::from(magnitude > u32::from(split.threshold))
    }
}

fn decompose(
    start: Shape,
    values: Vec<i16>,
    axes: &[Axis],
    strength: i16,
) -> Result<(Band, Vec<Band>), EncodeError> {
    let mut pyramid = Vec::with_capacity(axes.len());
    let mut shape = start;
    let mut low = values;
    for &axis in axes {
        let (reduced, detail) = axis.split(shape);
        let mut next = vec![0; reduced.len()];
        let mut differences = vec![0; detail.len()];
        for outer in 0..axis.outer(shape) {
            for pair in 0..axis.inner(detail) {
                let a = low[axis.at(shape, outer, pair * 2)];
                let b = low[axis.at(shape, outer, pair * 2 + 1)];
                next[axis.at(reduced, outer, pair)] = a - (a - b) / 2;
                differences[axis.at(detail, outer, pair)] = a - b;
            }
            if axis.inner(shape) % 2 != 0 {
                let last = axis.inner(detail);
                next[axis.at(reduced, outer, last)] = low[axis.at(shape, outer, last * 2)];
            }
        }
        pyramid.push((shape, axis, differences));
        shape = reduced;
        low = next;
    }
    let base = Band {
        predictor: 5,
        step: 1,
        width: shape.width,
        tokens: plane_residuals(shape.width, shape.height, |x, y| low[y * shape.width + x]),
    };
    let mut bands = Vec::with_capacity(axes.len());
    for (level, (shape, axis, differences)) in pyramid.into_iter().enumerate().rev() {
        let (_, detail) = axis.split(shape);
        // A unit change in a coarse band is visible across a wider area.
        let step = (strength >> level).max(1);
        let mut tokens = vec![0; detail.len()];
        low = axis
            .combine(shape, &low, |i, prediction| {
                let delta = i32::from(differences[i]) - prediction;
                let step = i32::from(step);
                let quantized = (delta + delta.signum() * (step / 2)) / step;
                tokens[i] = ((quantized << 1) ^ (quantized >> 31)) as u16;
                quantized * step
            })
            .ok_or(EncodeError::Quantization)?;
        bands.push(Band {
            predictor: 0,
            step,
            width: detail.width,
            tokens,
        });
    }
    Ok((base, bands))
}

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Shape {
    fn len(self) -> usize {
        self.width * self.height
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Axis {
    Horizontal,
    Vertical,
}

impl Axis {
    pub(super) fn inner(self, shape: Shape) -> usize {
        match self {
            Self::Horizontal => shape.width,
            Self::Vertical => shape.height,
        }
    }

    fn outer(self, shape: Shape) -> usize {
        match self {
            Self::Horizontal => shape.height,
            Self::Vertical => shape.width,
        }
    }

    fn at(self, shape: Shape, outer: usize, inner: usize) -> usize {
        match self {
            Self::Horizontal => outer * shape.width + inner,
            Self::Vertical => inner * shape.width + outer,
        }
    }

    pub(super) fn split(self, shape: Shape) -> (Shape, Shape) {
        match self {
            Self::Horizontal => (
                Shape {
                    width: shape.width.div_ceil(2),
                    ..shape
                },
                Shape {
                    width: shape.width / 2,
                    ..shape
                },
            ),
            Self::Vertical => (
                Shape {
                    height: shape.height.div_ceil(2),
                    ..shape
                },
                Shape {
                    height: shape.height / 2,
                    ..shape
                },
            ),
        }
    }

    pub(super) fn combine(
        self,
        shape: Shape,
        low: &[i16],
        mut detail: impl FnMut(usize, i32) -> i32,
    ) -> Option<Vec<i16>> {
        let (low_shape, detail_shape) = self.split(shape);
        let mut samples = vec![0; shape.len()];
        for outer in 0..self.outer(shape) {
            let average = |i| low[self.at(low_shape, outer, i)];
            let mut previous = i32::from(average(0));
            for pair in 0..self.inner(detail_shape) {
                let at = self.at(detail_shape, outer, pair);
                let mean = i32::from(average(pair));
                let next = i32::from(average((pair + 1).min(self.inner(low_shape) - 1)));
                let tendency = tendency(previous, mean, next);
                let difference = detail(at, tendency) + tendency;
                let first = mean + difference / 2;
                previous = first - difference;
                samples[self.at(shape, outer, pair * 2)] = i16::try_from(first).ok()?;
                samples[self.at(shape, outer, pair * 2 + 1)] = i16::try_from(previous).ok()?;
            }
            if self.inner(shape) % 2 != 0 {
                let last = self.inner(low_shape) - 1;
                samples[self.at(shape, outer, last * 2)] = average(last);
            }
        }
        Some(samples)
    }
}

// The trend term is part of the standardized inverse Squeeze transform.
fn tendency(left: i32, mid: i32, right: i32) -> i32 {
    let direction = (left - right).signum();
    if !(left.min(right)..=left.max(right)).contains(&mid) {
        return 0;
    }
    let a = (left - mid).abs();
    let b = (mid - right).abs();
    let ideal = (4 * a + 3 * b + 6) / 12;
    let toward_left = 2 * a + 1;
    let toward_right = 2 * b;
    let limited = ideal.min(toward_left);
    direction
        * if limited + (limited & 1) > toward_right {
            toward_right
        } else {
            limited
        }
}
