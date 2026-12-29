//! Closed-loop quantization of JPEG XL Modular prediction residuals.

use super::{
    BitWriter, Codes, EncodeError, Image, MATCH_GROUP, MAX_SIDE, PREFIX_UINT, Palette, Pixels,
    SYMBOLS, encode_lossless, photo, tokens, write_modular_header, write_plane_codes, write_tokens,
};
use std::cmp::Reverse;

/// Map a still with at most 512 colors to representatives while preserving every alpha sample.
pub fn encode_indexed(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    max_colors: u16,
) -> Result<Vec<u8>, EncodeError> {
    let (cols, rows) = (width as usize, height as usize);
    if !(1..=MAX_SIDE).contains(&cols) || !(1..=MAX_SIDE).contains(&rows) || cols * rows > 4_000_000
    {
        return Err(EncodeError::Dimensions);
    }
    if !(4..=512).contains(&max_colors) {
        return Err(EncodeError::Quantization);
    }
    let (samples, channels) = match pixels {
        Pixels::Rgb(samples) => (samples, 3),
        Pixels::Rgba(samples) => (samples, 4),
    };
    if samples.len() != cols * rows * channels {
        return Err(EncodeError::RasterLength);
    }
    let image = Image {
        width: cols,
        height: rows,
        samples,
        channels,
    };
    let palette = Palette::from_image(&image, 3).ok_or(EncodeError::Unsupported)?;
    let max_colors = usize::from(max_colors);
    if palette.colors.len() <= max_colors {
        return encode_lossless(pixels, width, height);
    }
    let mut counts = vec![0; palette.colors.len()];
    for &index in &palette.indices {
        counts[usize::from(index)] += 1;
    }
    let mut rank: Vec<_> = (0..palette.colors.len()).collect();
    rank.sort_unstable_by_key(|&index| (Reverse(counts[index]), palette.colors[index]));
    let mut nearest = vec![(u32::MAX, 0); counts.len()];
    for step in 0..max_colors {
        let index = if step < 4 {
            rank[step]
        } else {
            // Reverse iteration gives ties to the earlier, more common color.
            *rank.iter().rev().max_by_key(|&&i| nearest[i].0).unwrap()
        };
        let chosen = palette.colors[index];
        for (entry, &color) in nearest.iter_mut().zip(&palette.colors) {
            let cost = color_distance(chosen, color);
            if cost < entry.0 {
                *entry = (cost, index);
            }
        }
    }
    let mut packed = samples.to_vec();
    for (pixel, index) in packed.chunks_exact_mut(channels).zip(palette.indices) {
        let color = palette.colors[nearest[usize::from(index)].1];
        pixel[..3].copy_from_slice(&color[..3]);
    }
    let pixels = if channels == 3 {
        Pixels::Rgb(&packed)
    } else {
        Pixels::Rgba(&packed)
    };
    encode_lossless(pixels, width, height)
}

fn color_distance(a: [u8; 4], b: [u8; 4]) -> u32 {
    let [r, g, b, _] = std::array::from_fn(|i| i32::from(a[i]) - i32::from(b[i]));
    let luma = 30 * r + 59 * g + 11 * b;
    (luma * luma + 170 * (r * r + g * g + b * b)) as u32
}

/// Encode full-size 8-bit sRGB with quantized luminance and color residuals.
/// An alpha plane uses unit steps and retains every input alpha sample.
pub fn encode_quantized(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    luminance: u8,
    color: u8,
) -> Result<Vec<u8>, EncodeError> {
    let (width, height) = (width as usize, height as usize);
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || width * height > 4_000_000
    {
        return Err(EncodeError::Dimensions);
    }
    if !(1..=128).contains(&luminance) || !(1..=128).contains(&color) {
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
    let steps = [luminance, color, color, 1].map(i16::from);
    let group_side = MATCH_GROUP;
    let mut counts = [[0; SYMBOLS]; 4];
    let mut groups = Vec::new();
    for (x, y) in image.groups(group_side) {
        let width = group_side.min(image.width - x);
        let height = group_side.min(image.height - y);
        let mut planes = vec![Vec::new(); channels];
        for (channel, plane) in planes.iter_mut().enumerate() {
            *plane = quantize(&image, (x, y), (width, height), channel, steps[channel]);
            tokens(plane, PREFIX_UINT, |symbol, _, _| {
                counts[channel][symbol] += 1
            });
        }
        groups.push(planes);
    }
    let codes: Vec<_> = counts[..channels]
        .iter()
        .map(|histogram| Codes::new(histogram))
        .collect();
    let distances = Codes::new(&[0, 1]);
    let mut global = BitWriter::default();
    global.put(1, 1); // Default LF dequantization.
    global.put(1, 1); // Global Modular tree.
    let predictors: Vec<_> = steps[..channels]
        .iter()
        .map(|&step| (5, step, None))
        .collect();
    let order = prediction_tree(&mut global, &predictors);
    write_plane_codes(
        &mut global,
        &codes,
        &distances,
        order.into_iter(),
        PREFIX_UINT,
    );
    write_modular_header(&mut global, true, None);
    let single = groups.len() == 1;
    let encoded = groups
        .into_iter()
        .map(|planes| {
            let mut writer = if single {
                std::mem::take(&mut global)
            } else {
                let mut writer = BitWriter::default();
                write_modular_header(&mut writer, false, None);
                writer
            };
            for (code, plane) in codes.iter().zip(planes) {
                write_tokens(&mut writer, code, &distances, &plane, PREFIX_UINT);
            }
            writer.align();
            writer.output
        })
        .collect();
    Ok(image.assemble(group_side, global, encoded))
}

#[derive(Clone, Copy)]
pub(super) struct ActivitySplit {
    pub(super) property: u16,
    pub(super) threshold: u16,
}

pub(super) fn prediction_tree(
    out: &mut BitWriter,
    predictors: &[(u16, i16, Option<ActivitySplit>)],
) -> Vec<usize> {
    enum Node {
        Planes(usize, usize),
        Activity(usize, usize),
    }
    let mut slots = 0;
    let offsets: Vec<_> = predictors
        .iter()
        .map(|(_, _, split)| {
            let offset = slots;
            slots += 1 + usize::from(split.is_some());
            offset
        })
        .collect();
    let mut nodes = vec![Node::Planes(0, predictors.len())];
    let mut fields = Vec::new();
    let mut order = Vec::new();
    let mut index = 0;
    while let Some(node) = nodes.get(index) {
        match *node {
            Node::Planes(lo, hi) if hi - lo > 1 => {
                let split = (lo + hi) / 2;
                fields.extend([1, (2 * (split - 1)) as u16]);
                nodes.extend([Node::Planes(split, hi), Node::Planes(lo, split)]);
            }
            Node::Planes(plane, _) if predictors[plane].2.is_some() => {
                let split = predictors[plane].2.as_ref().unwrap();
                fields.extend([split.property + 1, 2 * split.threshold]);
                nodes.extend([Node::Activity(plane, 1), Node::Activity(plane, 0)]);
            }
            Node::Planes(plane, _) | Node::Activity(plane, 0) => {
                write_leaf(&mut fields, predictors[plane].0, predictors[plane].1);
                order.push(offsets[plane]);
            }
            Node::Activity(plane, class) => {
                write_leaf(&mut fields, predictors[plane].0, predictors[plane].1);
                order.push(offsets[plane] + class);
            }
        }
        index += 1;
    }
    photo::write_tree(&fields, out);
    order
}

fn write_leaf(fields: &mut Vec<u16>, predictor: u16, step: i16) {
    let exponent = step.trailing_zeros() as u16;
    let mantissa = (step as u16 >> exponent) - 1;
    fields.extend([0, predictor, 0, exponent, mantissa]);
}

fn quantize(
    image: &Image<'_>,
    (x_start, y_start): (usize, usize),
    (width, height): (usize, usize),
    channel: usize,
    step: i16,
) -> Vec<u16> {
    let mut previous = vec![0i16; width];
    let mut residuals = Vec::with_capacity(width * height);
    for y in 0..height {
        let mut left = previous[0];
        let mut diagonal = left;
        for (x, top) in previous.iter_mut().enumerate() {
            let at = ((y_start + y) * image.width + x_start + x) * image.channels;
            let pixel = &image.samples[at..][..image.channels];
            let value = photo::Transform::YCoCg.samples(pixel)[channel];
            let north = if y == 0 { left } else { *top };
            let prediction = (left + north - diagonal).clamp(left.min(north), left.max(north));
            let delta = value - prediction;
            let quantized = rounded_delta(delta, step);
            let reconstructed = prediction + quantized * step;
            residuals.push(((quantized << 1) ^ (quantized >> 15)) as u16);
            diagonal = if y == 0 { reconstructed } else { *top };
            *top = reconstructed;
            left = reconstructed;
        }
    }
    residuals
}

pub(super) fn rounded_delta(value: i16, step: i16) -> i16 {
    (value + value.signum() * (step / 2)) / step
}
