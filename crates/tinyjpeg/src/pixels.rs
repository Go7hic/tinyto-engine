use std::fmt;

use super::{transform, Component, Jpeg, ReadError};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[derive(Debug)]
pub struct DecodedJpeg {
    pub width: u32,
    pub height: u32,
    /// One channel for grayscale, three for RGB, or four for CMYK.
    /// CMYK is ordered C, M, Y, K, with zero denoting no ink.
    pub channels: usize,
    pub pixels: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PixelDecodeError {
    Bitstream(ReadError),
    InvalidColor(&'static str),
    UnsupportedColor,
    ResourceLimit,
}

impl fmt::Display for PixelDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bitstream(error) => error.fmt(f),
            Self::InvalidColor(reason) => write!(f, "invalid JPEG colour information: {reason}"),
            Self::UnsupportedColor => f.write_str("unsupported JPEG colour model"),
            Self::ResourceLimit => f.write_str("JPEG exceeds the pixel, coefficient or scan limit"),
        }
    }
}

impl std::error::Error for PixelDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bitstream(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ReadError> for PixelDecodeError {
    fn from(error: ReadError) -> Self {
        match error {
            ReadError::ResourceLimit => Self::ResourceLimit,
            error => Self::Bitstream(error),
        }
    }
}

/// Decode stored JPEG samples with no orientation or ICC transform applied.
pub fn decode_pixels(input: &[u8], max_pixels: usize) -> Result<DecodedJpeg, PixelDecodeError> {
    Jpeg::read_for_pixels(input, max_pixels)?.decode_pixels(max_pixels)
}

impl Jpeg<'_> {
    /// Reconstruct a parsed image without applying orientation or an ICC transform.
    pub fn decode_pixels(&self, max_pixels: usize) -> Result<DecodedJpeg, PixelDecodeError> {
        let (width, height) = self.dimensions();
        let size = [usize::from(width), usize::from(height)];
        let area = size[0] * size[1];
        if area > max_pixels {
            return Err(PixelDecodeError::ResourceLimit);
        }
        let (pixels, channels) = match self.components() {
            [gray] => (component_pixels(gray, size)?, 1),
            [_, _, _] => (color_pixels(self, size, area)?, 3),
            [_, _, _, _] => (cmyk_pixels(self, size, area)?, 4),
            _ => return Err(PixelDecodeError::UnsupportedColor),
        };
        Ok(DecodedJpeg {
            width: u32::from(width),
            height: u32::from(height),
            channels,
            pixels,
        })
    }
}

enum Color {
    Rgb([usize; 3]),
    Ycbcr,
}

fn color_hints(picture: &Jpeg<'_>) -> Result<(Option<u8>, bool), PixelDecodeError> {
    let mut adobe = None;
    let mut jfif = false;
    for segment in picture.metadata() {
        match segment.marker {
            0xe0 if segment.data.starts_with(b"JFIF\0") => {
                let header = segment
                    .data
                    .get(..14)
                    .ok_or(PixelDecodeError::InvalidColor("truncated JFIF header"))?;
                let thumbnail = usize::from(header[12]) * usize::from(header[13]) * 3;
                if segment.data.len() < 14 + thumbnail {
                    return Err(PixelDecodeError::InvalidColor("truncated JFIF thumbnail"));
                }
                jfif = true;
            }
            0xee if segment.data.starts_with(b"Adobe") => {
                let transform = *segment
                    .data
                    .get(11)
                    .ok_or(PixelDecodeError::InvalidColor("truncated Adobe APP14"))?;
                if adobe
                    .replace(transform)
                    .is_some_and(|value| value != transform)
                {
                    return Err(PixelDecodeError::InvalidColor(
                        "conflicting Adobe transforms",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok((adobe, jfif))
}

fn component_order<const N: usize>(picture: &Jpeg<'_>, ids: [u8; N]) -> Option<[usize; N]> {
    let mut order = [0; N];
    for (slot, id) in order.iter_mut().zip(ids) {
        *slot = picture
            .components()
            .iter()
            .position(|channel| channel.id() == id)?;
    }
    Some(order)
}

fn color_model(picture: &Jpeg<'_>) -> Result<Color, PixelDecodeError> {
    let (adobe, jfif) = color_hints(picture)?;
    let rgb_order = component_order(picture, *b"RGB");
    match (adobe, jfif, rgb_order) {
        (Some(0), true, _) => Err(PixelDecodeError::InvalidColor(
            "JFIF and Adobe transforms disagree",
        )),
        (Some(0), false, order) => Ok(Color::Rgb(order.unwrap_or([0, 1, 2]))),
        (Some(1), _, _) | (None, true, _) | (None, false, None) => Ok(Color::Ycbcr),
        (None, false, Some(order)) => Ok(Color::Rgb(order)),
        (Some(_), _, _) => Err(PixelDecodeError::UnsupportedColor),
    }
}

fn sampling_grid(components: &[Component]) -> [usize; 2] {
    components
        .iter()
        .fold([1, 1], |[h, v], c| [h.max(c.h), v.max(c.v)])
}

fn color_pixels(
    picture: &Jpeg<'_>,
    size: [usize; 2],
    area: usize,
) -> Result<Vec<u8>, PixelDecodeError> {
    let components = picture.components();
    let grid = sampling_grid(components);
    let (order, convert): (_, fn(u8, u8, u8) -> [u8; 3]) = match color_model(picture)? {
        Color::Rgb(order) => (order, |r, g, b| [r, g, b]),
        Color::Ycbcr => ([0, 1, 2], ycbcr),
    };
    let planes = [
        Plane::new(&components[order[0]], grid, size)?,
        Plane::new(&components[order[1]], grid, size)?,
        Plane::new(&components[order[2]], grid, size)?,
    ];
    let mut output = Vec::new();
    let total = area.checked_mul(3).ok_or(PixelDecodeError::ResourceLimit)?;
    output
        .try_reserve_exact(total)
        .map_err(|_| PixelDecodeError::ResourceLimit)?;
    output.resize(total, 0);
    let width = size[0];
    #[cfg(not(target_arch = "wasm32"))]
    {
        output
            .par_chunks_exact_mut(width * 3)
            .enumerate()
            .for_each_init(
                || (vec![0u8; width], vec![0u8; width], vec![0u8; width]),
                |(first, second, third), (y, dst)| {
                    let rows = [
                        planes[0].row(y, first),
                        planes[1].row(y, second),
                        planes[2].row(y, third),
                    ];
                    for (out, ((&a, &b), &c)) in dst
                        .chunks_exact_mut(3)
                        .zip(rows[0].iter().zip(rows[1]).zip(rows[2]))
                    {
                        let px = convert(a, b, c);
                        out[0] = px[0];
                        out[1] = px[1];
                        out[2] = px[2];
                    }
                },
            );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let (mut first, mut second, mut third) = (vec![0; width], vec![0; width], vec![0; width]);
        for (y, dst) in output.chunks_exact_mut(width * 3).enumerate() {
            let rows = [
                planes[0].row(y, &mut first),
                planes[1].row(y, &mut second),
                planes[2].row(y, &mut third),
            ];
            for (out, ((&a, &b), &c)) in dst
                .chunks_exact_mut(3)
                .zip(rows[0].iter().zip(rows[1]).zip(rows[2]))
            {
                let px = convert(a, b, c);
                out[0] = px[0];
                out[1] = px[1];
                out[2] = px[2];
            }
        }
    }
    Ok(output)
}

enum Inks {
    Direct,
    Inverted,
    Ycck,
}

impl Inks {
    fn pixel(&self, a: u8, b: u8, c: u8, k: u8) -> [u8; 4] {
        match self {
            Self::Direct => [a, b, c, k],
            Self::Inverted => [255 - a, 255 - b, 255 - c, 255 - k],
            Self::Ycck => {
                // YCCK represents the three ink amounts through the YCbCr matrix.
                // Adobe's stored K uses the opposite polarity.
                let [c, m, y] = ycbcr(a, b, c);
                [c, m, y, 255 - k]
            }
        }
    }
}

fn cmyk_pixels(
    picture: &Jpeg<'_>,
    size: [usize; 2],
    area: usize,
) -> Result<Vec<u8>, PixelDecodeError> {
    let (adobe, jfif) = color_hints(picture)?;
    if jfif {
        return Err(PixelDecodeError::InvalidColor(
            "a four-component frame is not JFIF",
        ));
    }
    let named = component_order(picture, *b"CMYK");
    let (order, inks) = match adobe {
        Some(0) => (named.unwrap_or([0, 1, 2, 3]), Inks::Inverted),
        Some(2) => ([0, 1, 2, 3], Inks::Ycck),
        None => (
            named.ok_or(PixelDecodeError::UnsupportedColor)?,
            Inks::Direct,
        ),
        _ => return Err(PixelDecodeError::UnsupportedColor),
    };
    let components = picture.components();
    let grid = sampling_grid(components);
    let [a, b, c, k] = order.map(|id| Plane::new(&components[id], grid, size));
    let (a, b, c, k) = (a?, b?, c?, k?);
    let mut output = Vec::new();
    let total = area.checked_mul(4).ok_or(PixelDecodeError::ResourceLimit)?;
    output
        .try_reserve_exact(total)
        .map_err(|_| PixelDecodeError::ResourceLimit)?;
    output.resize(total, 0);
    let width = size[0];
    #[cfg(not(target_arch = "wasm32"))]
    {
        output
            .par_chunks_exact_mut(width * 4)
            .enumerate()
            .for_each_init(
                || std::array::from_fn::<_, 4, _>(|_| vec![0u8; width]),
                |buffers, (row, dst)| {
                    let [first, second, third, fourth] = buffers;
                    let a = a.row(row, first);
                    let b = b.row(row, second);
                    let c = c.row(row, third);
                    let k = k.row(row, fourth);
                    for (x, out) in dst.chunks_exact_mut(4).enumerate() {
                        let px = inks.pixel(a[x], b[x], c[x], k[x]);
                        out.copy_from_slice(&px);
                    }
                },
            );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut buffers = std::array::from_fn::<_, 4, _>(|_| vec![0; width]);
        for (row, dst) in output.chunks_exact_mut(width * 4).enumerate() {
            let [first, second, third, fourth] = &mut buffers;
            let a = a.row(row, first);
            let b = b.row(row, second);
            let c = c.row(row, third);
            let k = k.row(row, fourth);
            for (x, out) in dst.chunks_exact_mut(4).enumerate() {
                let px = inks.pixel(a[x], b[x], c[x], k[x]);
                out.copy_from_slice(&px);
            }
        }
    }
    Ok(output)
}

fn component_pixels(
    component: &Component,
    [width, height]: [usize; 2],
) -> Result<Vec<u8>, PixelDecodeError> {
    let length = width * height;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(length)
        .map_err(|_| PixelDecodeError::ResourceLimit)?;
    pixels.resize(length, 0);

    let columns = width.div_ceil(8);
    let quantization = component.quantization();
    let strip_bytes = width * 8;
    let decode_strip = |(block_row, strip): (usize, &mut [u8])| {
        let y = block_row * 8;
        let rows = 8.min(height - y);
        let row_blocks = &component.blocks[block_row * component.stride..][..columns];
        for (block_col, block) in row_blocks.iter().enumerate() {
            let x = block_col * 8;
            let samples = transform::inverse(block, quantization);
            let cols = 8.min(width - x);
            for row in 0..rows {
                let start = row * width + x;
                strip[start..start + cols].copy_from_slice(&samples[row * 8..row * 8 + cols]);
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        pixels
            .par_chunks_mut(strip_bytes)
            .enumerate()
            .for_each(decode_strip);
    }
    #[cfg(target_arch = "wasm32")]
    {
        pixels
            .chunks_mut(strip_bytes)
            .enumerate()
            .for_each(decode_strip);
    }
    Ok(pixels)
}

struct Plane {
    samples: Vec<u8>,
    width: usize,
    horizontal: Axis,
    vertical: Axis,
}

impl Plane {
    fn new(
        component: &Component,
        [grid_x, grid_y]: [usize; 2],
        [width, height]: [usize; 2],
    ) -> Result<Self, PixelDecodeError> {
        let cols = (width * component.h).div_ceil(grid_x);
        let rows = (height * component.v).div_ceil(grid_y);
        Ok(Self {
            samples: component_pixels(component, [cols, rows])?,
            width: cols,
            horizontal: Axis::new(width, cols, component.h, grid_x),
            vertical: Axis::new(height, rows, component.v, grid_y),
        })
    }

    fn row<'a>(&'a self, y: usize, buffer: &'a mut [u8]) -> &'a [u8] {
        let vertical = self.vertical.at(y);
        let upper = self
            .samples
            .chunks_exact(self.width)
            .nth(vertical.low)
            .unwrap();
        if self.horizontal.taps.is_empty() && vertical.weight == 0 {
            return upper;
        }
        let lower = self
            .samples
            .chunks_exact(self.width)
            .nth(vertical.high)
            .unwrap();
        let bottom = vertical.weight;
        let top = self.vertical.denominator - bottom;
        if self.horizontal.taps.is_empty() {
            let bias = self.vertical.denominator / 2;
            for ((out, &a), &b) in buffer.iter_mut().zip(upper).zip(lower) {
                *out = ((top * u32::from(a) + bottom * u32::from(b) + bias)
                    / self.vertical.denominator) as u8;
            }
        } else {
            let divisor = self.horizontal.denominator * self.vertical.denominator;
            let bias = divisor / 2;
            for (out, tap) in buffer.iter_mut().zip(&self.horizontal.taps) {
                let right = tap.weight;
                let left = self.horizontal.denominator - right;
                let a = left * u32::from(upper[tap.low]) + right * u32::from(upper[tap.high]);
                let b = left * u32::from(lower[tap.low]) + right * u32::from(lower[tap.high]);
                *out = ((top * a + bottom * b + bias) / divisor) as u8;
            }
        }
        buffer
    }
}

#[derive(Clone, Copy)]
struct Tap {
    low: usize,
    high: usize,
    weight: u32,
}

struct Axis {
    taps: Vec<Tap>,
    denominator: u32,
}

impl Axis {
    fn new(output: usize, input: usize, sampling: usize, grid: usize) -> Self {
        if sampling == grid {
            return Self {
                taps: Vec::new(),
                denominator: 1,
            };
        }
        // JFIF aligns sample centres. Clamp indices rather than drawing from MCU padding.
        let denominator = 2 * grid as i64;
        let last = (input - 1) as i64;
        let taps = (0..output)
            .map(|position| {
                let numerator = (2 * position + 1) as i64 * sampling as i64 - grid as i64;
                let low = numerator.div_euclid(denominator);
                Tap {
                    low: low.clamp(0, last) as usize,
                    high: (low + 1).clamp(0, last) as usize,
                    weight: numerator.rem_euclid(denominator) as u32,
                }
            })
            .collect();
        Self {
            taps,
            denominator: denominator as u32,
        }
    }

    fn at(&self, position: usize) -> Tap {
        self.taps.get(position).copied().unwrap_or(Tap {
            low: position,
            high: position,
            weight: 0,
        })
    }
}

fn ycbcr(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    // Full-range JFIF conversion in Q16, rounded once after accumulating each channel.
    let y = i32::from(y) * 65_536;
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [
        y + 91_881 * cr,
        y - 22_554 * cb - 46_802 * cr,
        y + 116_130 * cb,
    ]
    .map(|channel| ((channel + 32_768) >> 16).clamp(0, 255) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpeg_decoder::{Decoder, PixelFormat};
    use std::io::Cursor;

    #[test]
    fn decodes_odd_progressive_and_sequential_components() {
        for jpeg in [
            &include_bytes!("../tests/fixtures/jpeg/odd-progressive-restarts.jpg")[..],
            &include_bytes!("../tests/fixtures/jpeg/odd-separate-scans.jpg")[..],
        ] {
            let mut decoder = Decoder::new(Cursor::new(jpeg));
            let expected = decoder.decode().unwrap();
            let info = decoder.info().unwrap();
            assert_eq!(info.pixel_format, PixelFormat::RGB24);
            let actual = decode_pixels(jpeg, 5_000).unwrap();
            assert_eq!(
                (actual.width, actual.height),
                (u32::from(info.width), u32::from(info.height))
            );
            assert_eq!(actual.channels, 3);
            assert_eq!(actual.pixels.len(), expected.len());
            let errors: Vec<_> = actual
                .pixels
                .iter()
                .zip(expected)
                .map(|(&a, b)| a.abs_diff(b))
                .collect();
            assert!(errors.iter().all(|&error| error <= 4));
            assert!(
                errors
                    .iter()
                    .map(|&error| usize::from(error))
                    .sum::<usize>()
                    < errors.len()
            );
        }
    }

    #[test]
    fn rejects_a_frame_over_the_pixel_cap_before_processing_scan_data() {
        let header = [0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 1, 0, 1, 0, 1, 1, 0x11, 0];
        assert_eq!(
            decode_pixels(&header, 1024).unwrap_err(),
            PixelDecodeError::ResourceLimit,
        );
    }
}
