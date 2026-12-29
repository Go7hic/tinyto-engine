//! Native 8-bit JPEG coding for grayscale and RGB, and pixel reconstruction including CMYK.
//!
//! The encoder writes sequential DCT data and image-specific Huffman tables.
//! RGB input supports full chroma resolution or 4:2:0 sampling.

#![deny(unsafe_code)]

mod decode;
mod entropy;
mod file;
mod lossy;
mod pixels;
mod scan_bound;
mod transcode;
mod transform;

use std::fmt;

pub use file::{Block, Component, Jpeg, ReadError, ReadLimits, Segment};
pub use lossy::ProgressiveEncoder;
pub use pixels::{decode_pixels, DecodedJpeg, PixelDecodeError};

pub struct Raster<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: Pixels<'a>,
}

pub enum Pixels<'a> {
    Gray8(&'a [u8]),
    /// Tightly packed RGB samples in sRGB space.
    Rgb8(&'a [u8]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    Yuv444,
    Yuv420,
}

pub struct Options {
    pub quality: u8,
    pub sampling: Sampling,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            quality: 85,
            sampling: Sampling::Yuv420,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum EncodeError {
    Dimensions,
    Quality,
    SampleCount { expected: usize, actual: usize },
    ResourceLimit,
    Entropy,
    ColorProfile,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimensions => f.write_str("JPEG dimensions must be in 1..=65535"),
            Self::Quality => f.write_str("JPEG quality must be in 1..=100"),
            Self::SampleCount { expected, actual } => {
                write!(f, "expected {expected} JPEG samples, received {actual}")
            }
            Self::ResourceLimit => f.write_str("JPEG exceeds the encoder's working memory limit"),
            Self::Entropy => f.write_str("could not encode the JPEG coefficients"),
            Self::ColorProfile => f.write_str("JPEG ICC profile exceeds the APP2 segment limit"),
        }
    }
}

impl std::error::Error for EncodeError {}

pub fn encode(raster: Raster<'_>, options: &Options) -> Result<Vec<u8>, EncodeError> {
    let (width, height, color, samples) = raster_samples(&raster)?;
    if width * height > 32 * 1024 * 1024 {
        return Err(EncodeError::ResourceLimit);
    }
    if !(1..=100).contains(&options.quality) {
        return Err(EncodeError::Quality);
    }
    encode_baseline(width, height, color, samples, options)
}

fn raster_samples<'a>(raster: &Raster<'a>) -> Result<(usize, usize, bool, &'a [u8]), EncodeError> {
    let (width, height) = (raster.width as usize, raster.height as usize);
    if !(1..=usize::from(u16::MAX)).contains(&width)
        || !(1..=usize::from(u16::MAX)).contains(&height)
    {
        return Err(EncodeError::Dimensions);
    }
    let color = matches!(raster.pixels, Pixels::Rgb8(_));
    let samples = match raster.pixels {
        Pixels::Gray8(samples) | Pixels::Rgb8(samples) => samples,
    };
    let pixels = width
        .checked_mul(height)
        .ok_or(EncodeError::ResourceLimit)?;
    let expected = pixels
        .checked_mul(if color { 3 } else { 1 })
        .ok_or(EncodeError::ResourceLimit)?;
    if samples.len() != expected {
        return Err(EncodeError::SampleCount {
            expected,
            actual: samples.len(),
        });
    }
    Ok((width, height, color, samples))
}

fn encode_baseline(
    width: usize,
    height: usize,
    color: bool,
    samples: &[u8],
    options: &Options,
) -> Result<Vec<u8>, EncodeError> {
    let subsample = color && options.sampling == Sampling::Yuv420;
    let quant = transform::tables(options.quality);
    let mut scan = entropy::Scan::new();
    let mcu = if subsample { 16 } else { 8 };
    for y in (0..height).step_by(mcu) {
        for x in (0..width).step_by(mcu) {
            if color {
                encode_rgb_mcu(samples, (width, height), (x, y), mcu, &quant, &mut scan);
            } else {
                let block = std::array::from_fn(|index| {
                    let px = (x + index % 8).min(width - 1);
                    let py = (y + index / 8).min(height - 1);
                    f32::from(samples[py * width + px]) - 128.0
                });
                scan.block(0, &transform::quantize(block, &quant[0]));
            }
        }
    }

    let tables = scan.tables(color);
    let mut output = vec![0xff, 0xd8];
    marker(
        &mut output,
        0xe0,
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00",
    );
    let mut dqt = Vec::new();
    for (id, table) in quant[..if color { 2 } else { 1 }].iter().enumerate() {
        dqt.push(id as u8);
        dqt.extend(transform::ZIGZAG.iter().map(|&index| table[index]));
    }
    marker(&mut output, 0xdb, &dqt);
    let mut frame = vec![8];
    frame.extend_from_slice(&(height as u16).to_be_bytes());
    frame.extend_from_slice(&(width as u16).to_be_bytes());
    if color {
        frame.extend_from_slice(&[
            3,
            1,
            if subsample { 0x22 } else { 0x11 },
            0,
            2,
            0x11,
            1,
            3,
            0x11,
            1,
        ]);
    } else {
        frame.extend_from_slice(&[1, 1, 0x11, 0]);
    }
    marker(&mut output, 0xc0, &frame);
    let mut dht = Vec::new();
    for (table, id) in tables.iter().zip([0x00, 0x10, 0x01, 0x11]) {
        table.append(&mut dht, id);
    }
    marker(&mut output, 0xc4, &dht);
    let header: &[u8] = if color {
        &[3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]
    } else {
        &[1, 1, 0, 0, 63, 0]
    };
    marker(&mut output, 0xda, header);
    scan.write(&mut output, &tables);
    output.extend_from_slice(&[0xff, 0xd9]);
    Ok(output)
}

fn marker(output: &mut Vec<u8>, kind: u8, payload: &[u8]) {
    output.extend_from_slice(&[0xff, kind]);
    output.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    output.extend_from_slice(payload);
}

fn encode_rgb_mcu(
    rgb: &[u8],
    (width, height): (usize, usize),
    (x, y): (usize, usize),
    side: usize,
    quant: &[[u8; 64]; 2],
    scan: &mut entropy::Scan,
) {
    let samples = rgb_mcu(rgb, (width, height), (x, y), side);
    for row in (0..side).step_by(8) {
        for col in (0..side).step_by(8) {
            let luma = std::array::from_fn(|i| samples[(row + i / 8) * side + col + i % 8][0]);
            scan.block(0, &transform::quantize(luma, &quant[0]));
        }
    }
    for component in 1..=2 {
        scan.block(
            component,
            &transform::quantize(chroma_block(&samples, side, component), &quant[1]),
        );
    }
}

fn rgb_mcu(
    rgb: &[u8],
    (width, height): (usize, usize),
    (x, y): (usize, usize),
    side: usize,
) -> [[f32; 3]; 16 * 16] {
    let mut samples = [[0.0f32; 3]; 16 * 16];
    for row in 0..side {
        let py = (y + row).min(height - 1);
        for col in 0..side {
            let px = (x + col).min(width - 1);
            let i = 3 * (py * width + px);
            let [r, g, b] = [rgb[i], rgb[i + 1], rgb[i + 2]].map(f32::from);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            samples[row * side + col] = [
                luma.round() - 128.0,
                ((b - luma) * (0.5 / (1.0 - 0.114)))
                    .round()
                    .clamp(-128.0, 127.0),
                ((r - luma) * (0.5 / (1.0 - 0.299)))
                    .round()
                    .clamp(-128.0, 127.0),
            ];
        }
    }
    samples
}

fn chroma_block(samples: &[[f32; 3]; 16 * 16], side: usize, component: usize) -> [f32; 64] {
    std::array::from_fn(|i| {
        if side == 8 {
            samples[i][component]
        } else {
            let k = (i / 8) * 2 * side + (i % 8) * 2;
            (samples[k][component]
                + samples[k + 1][component]
                + samples[k + side][component]
                + samples[k + side + 1][component])
                * 0.25
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpeg_decoder::{Decoder, PixelFormat};
    use std::io::Cursor;

    #[test]
    fn baseline_roundtrip_decodes_odd_dimensions_and_both_sampling_modes() {
        let (width, height) = (43, 29);
        let rgb: Vec<_> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [
                    ((x * 4) + 26) as u8,
                    (y * 5 + 31) as u8,
                    (x * 3 + y * 2) as u8,
                ]
            })
            .collect();
        for sampling in [Sampling::Yuv444, Sampling::Yuv420] {
            let data = encode(
                Raster {
                    width,
                    height,
                    pixels: Pixels::Rgb8(&rgb),
                },
                &Options {
                    quality: 92,
                    sampling,
                },
            )
            .unwrap();
            let mut decoder = Decoder::new(Cursor::new(data));
            let decoded = decoder.decode().unwrap();
            let info = decoder.info().unwrap();
            assert_eq!(
                (
                    u32::from(info.width),
                    u32::from(info.height),
                    info.pixel_format
                ),
                (width, height, PixelFormat::RGB24)
            );
            let error: u64 = decoded
                .iter()
                .zip(&rgb)
                .map(|(a, &b)| u64::from(a.abs_diff(b)).pow(2))
                .sum();
            assert!(error < (rgb.len() as u64) * 9);
        }
    }

    #[test]
    fn encodes_gray_and_handles_one_pixel() {
        for (sample, quality) in [(0, 100), (255, 100), (128, 1), (163, 90)] {
            let bytes = encode(
                Raster {
                    width: 1,
                    height: 1,
                    pixels: Pixels::Gray8(&[sample]),
                },
                &Options {
                    quality,
                    ..Options::default()
                },
            )
            .unwrap();
            let mut decoder = Decoder::new(Cursor::new(bytes));
            let pixels = decoder.decode().unwrap();
            assert_eq!(decoder.info().unwrap().pixel_format, PixelFormat::L8);
            assert!(pixels[0].abs_diff(sample) <= 1);
        }
    }
}
