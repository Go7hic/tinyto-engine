//! Lossless conversion of Windows and OS/2 bitmap rasters to PNG.

#![forbid(unsafe_code)]

use tinypng::{self as png, Pixels, Raster};
use std::collections::HashMap;

const FILE_HEADER: usize = 14;
const MAX_PIXELS: usize = 32 << 20;

enum Samples {
    Indexed(Vec<u8>, Vec<[u8; 4]>),
    Rgb(Vec<[u8; 3]>),
    Rgba(Vec<[u8; 4]>),
}

pub struct Bitmap {
    width: u32,
    height: u32,
    density: Option<(u32, u32)>,
    srgb: bool,
    samples: Samples,
}

impl Bitmap {
    /// Reads a supported bitmap in display order with straight alpha.
    pub fn read(input: &[u8]) -> Option<Self> {
        if !input.starts_with(b"BM")
            || u32_at(input, 2)? as usize != input.len()
            || u32_at(input, 6)? != 0
        {
            return None;
        }
        let offset = u32_at(input, 10)? as usize;
        let header_end = FILE_HEADER.checked_add(u32_at(input, FILE_HEADER)? as usize)?;
        let header = input.get(FILE_HEADER..header_end)?;
        let data = input.get(offset..)?;
        let (width, signed_height, planes, depth, compression, density, colors, table_stride) =
            match header.len() {
                12 => (
                    u32::from(u16_at(header, 4)?),
                    i32::from(u16_at(header, 6)?),
                    u16_at(header, 8)?,
                    u16_at(header, 10)?,
                    0,
                    None,
                    0,
                    3,
                ),
                40 | 108 => {
                    let x = i32_at(header, 24)?;
                    let y = i32_at(header, 28)?;
                    let bytes = u32_at(header, 20)? as usize;
                    if x < 0 || y < 0 || bytes != 0 && bytes != data.len() {
                        return None;
                    }
                    (
                        i32_at(header, 4)?.try_into().ok()?,
                        i32_at(header, 8)?,
                        u16_at(header, 12)?,
                        u16_at(header, 14)?,
                        u32_at(header, 16)?,
                        (x != 0 || y != 0).then_some((x as u32, y as u32)),
                        u32_at(header, 32)? as usize,
                        4,
                    )
                }
                _ => return None,
            };
        let height = signed_height.unsigned_abs();
        let count = (width as usize).checked_mul(height as usize)?;
        if planes != 1 || count == 0 || count > MAX_PIXELS {
            return None;
        }

        let srgb = header.len() == 108;
        let explicit_alpha = srgb && compression == 3 && depth == 32;
        if srgb
            && (!explicit_alpha
                || u32_at(header, 56)? != 0x7352_4742
                || (
                    u32_at(header, 40)?,
                    u32_at(header, 44)?,
                    u32_at(header, 48)?,
                    u32_at(header, 52)?,
                ) != (0x00ff_0000, 0x0000_ff00, 0x0000_00ff, 0xff00_0000))
        {
            return None;
        }
        let rle = matches!((compression, depth), (1, 8) | (2, 4));
        if !(compression == 0 || explicit_alpha || rle && signed_height > 0) {
            return None;
        }
        let indexed = matches!(depth, 1 | 4 | 8);
        let entries = if indexed {
            let max = 1 << depth;
            if colors == 0 {
                max
            } else if colors <= max {
                colors
            } else {
                return None;
            }
        } else {
            if colors != 0 || !matches!(depth, 24 | 32) || header.len() == 12 && depth != 24 {
                return None;
            }
            0
        };
        let table_end = header_end + table_stride * entries;
        let table = input.get(header_end..table_end)?;
        if input.get(table_end..offset)?.iter().any(|&byte| byte != 0) {
            return None;
        }

        let cols = width as usize;
        let lines = height as usize;
        let samples = if rle {
            Samples::Indexed(
                read_rle(data, cols, lines, depth)?,
                read_palette(table, table_stride),
            )
        } else {
            let stride = (cols * usize::from(depth)).div_ceil(32) * 4;
            if data.len() != stride * lines {
                return None;
            }
            let row = |y| {
                let stored = if signed_height < 0 { y } else { lines - y - 1 };
                &data[stored * stride..(stored + 1) * stride]
            };
            if indexed {
                let mut indices = Vec::with_capacity(count);
                for y in 0..lines {
                    let row = row(y);
                    indices.extend((0..cols).map(|x| packed_index(row, x, depth)));
                }
                Samples::Indexed(indices, read_palette(table, table_stride))
            } else if explicit_alpha {
                let mut rgba = Vec::with_capacity(count);
                for y in 0..lines {
                    rgba.extend(
                        row(y)[..cols * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&[b, g, r, a]| [r, g, b, a]),
                    );
                }
                Samples::Rgba(rgba)
            } else {
                let mut rgb = Vec::with_capacity(count);
                let step = usize::from(depth / 8);
                if step == 4 && !matches!(data[3], 0 | 255) {
                    return None;
                }
                for y in 0..lines {
                    for pixel in row(y)[..cols * step].chunks_exact(step) {
                        if step == 4 && pixel[3] != data[3] {
                            return None;
                        }
                        rgb.push([pixel[2], pixel[1], pixel[0]]);
                    }
                }
                Samples::Rgb(rgb)
            }
        };
        if let Samples::Indexed(indices, palette) = &samples {
            if indices
                .iter()
                .any(|&index| usize::from(index) >= palette.len())
            {
                return None;
            }
        }
        Some(Self {
            width,
            height,
            density,
            srgb,
            samples,
        })
    }

    /// Builds the same full-color staging raster as the existing PNG route.
    pub fn staging_png(&self) -> Option<Vec<u8>> {
        match &self.samples {
            Samples::Rgb(rgb) => self.encode(Pixels::Rgb8(rgb.as_flattened()), true),
            Samples::Rgba(rgba) => self.encode(Pixels::Rgba8(rgba.as_flattened()), true),
            Samples::Indexed(indices, palette) => {
                let rgb: Vec<_> = indices
                    .iter()
                    .flat_map(|&i| {
                        let [r, g, b, _] = palette[usize::from(i)];
                        [r, g, b]
                    })
                    .collect();
                self.encode(Pixels::Rgb8(&rgb), true)
            }
        }
    }

    /// Encodes the exact palette directly when it can represent the raster.
    /// A translucent raster can also benefit from retaining separate channels.
    pub fn native_png(&self) -> Option<Vec<u8>> {
        let (indices, palette) = indexed_colors(self.rgba())?;
        let mut output = self.encode(
            Pixels::Indexed {
                indices: &indices,
                palette: &palette,
            },
            false,
        )?;
        let alternate = match &self.samples {
            Samples::Indexed(original, original_palette) if !original.eq(&indices) => self.encode(
                Pixels::Indexed {
                    indices: original,
                    palette: original_palette,
                },
                false,
            ),
            Samples::Rgba(rgba) => self.encode(Pixels::Rgba8(rgba.as_flattened()), false),
            _ => None,
        };
        if let Some(alternate) = alternate.filter(|candidate| candidate.len() < output.len()) {
            output = alternate;
        }
        Some(output)
    }

    /// Verifies a candidate before publication.
    pub fn matches_png(&self, bytes: &[u8]) -> bool {
        let Ok(png) = png::Png::read(bytes, png::ReadLimits::default()) else {
            return false;
        };
        png.dimensions() == (self.width, self.height) && png.rgba8().into_iter().eq(self.rgba())
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns exact straight-alpha 8-bit samples in display order.
    pub fn rgba(&self) -> impl Iterator<Item = [u8; 4]> + '_ {
        let len = self.width as usize * self.height as usize;
        (0..len).map(|i| match &self.samples {
            Samples::Indexed(indices, palette) => palette[usize::from(indices[i])],
            Samples::Rgb(rgb) => {
                let [r, g, b] = rgb[i];
                [r, g, b, 255]
            }
            Samples::Rgba(rgba) => rgba[i],
        })
    }

    fn encode(&self, pixels: Pixels<'_>, staging: bool) -> Option<Vec<u8>> {
        let raster = Raster {
            width: self.width,
            height: self.height,
            pixels,
        };
        png::encode_bitmap_png(raster, self.density, self.srgb, staging).ok()
    }
}

fn u16_at(bytes: &[u8], start: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(start..start + 2)?.try_into().ok()?,
    ))
}

fn u32_at(bytes: &[u8], start: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(start..start + 4)?.try_into().ok()?,
    ))
}

fn i32_at(bytes: &[u8], start: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        bytes.get(start..start + 4)?.try_into().ok()?,
    ))
}

fn read_palette(table: &[u8], stride: usize) -> Vec<[u8; 4]> {
    table
        .chunks_exact(stride)
        .map(|entry| [entry[2], entry[1], entry[0], 255])
        .collect()
}

fn packed_index(bytes: &[u8], x: usize, depth: u16) -> u8 {
    let depth = usize::from(depth);
    let bit = x * depth;
    (bytes[bit / 8] >> (8 - depth - bit % 8)) & (255 >> (8 - depth))
}

fn read_rle(mut bytes: &[u8], width: usize, height: usize, depth: u16) -> Option<Vec<u8>> {
    let mut indices = vec![0; width * height];
    let (mut x, mut y) = (0, 0);
    while let Some((&[count, value], remaining)) = bytes.split_first_chunk::<2>() {
        bytes = remaining;
        match (count, value) {
            (0, 0) if y < height => {
                x = 0;
                y += 1;
            }
            (0, 1) => return bytes.iter().all(|&byte| byte == 0).then_some(indices),
            (0, 2) => {
                let (&[dx, dy], rest) = bytes.split_first_chunk::<2>()?;
                bytes = rest;
                x += usize::from(dx);
                y += usize::from(dy);
                if x > width || y >= height {
                    return None;
                }
            }
            (0, 0) => return None,
            _ => {
                let len = usize::from(if count == 0 { value } else { count });
                if y >= height || x + len > width {
                    return None;
                }
                let start = (height - y - 1) * width + x;
                let dest = &mut indices[start..start + len];
                if count == 0 {
                    let payload = (len * usize::from(depth)).div_ceil(8);
                    let padded = payload.next_multiple_of(2);
                    let literal = bytes.get(..padded)?;
                    for (i, index) in dest.iter_mut().enumerate() {
                        *index = packed_index(literal, i, depth);
                    }
                    bytes = &bytes[padded..];
                } else if depth == 8 {
                    dest.fill(value);
                } else {
                    for (i, index) in dest.iter_mut().enumerate() {
                        *index = if i % 2 == 0 { value >> 4 } else { value & 15 };
                    }
                }
                x += len;
            }
        }
    }
    None
}

fn indexed_colors(pixels: impl Iterator<Item = [u8; 4]>) -> Option<(Vec<u8>, Vec<[u8; 4]>)> {
    let mut lookup = HashMap::new();
    let mut indices = Vec::new();
    let mut palette = Vec::new();
    for color in pixels {
        let index = match lookup.get(&color) {
            Some(&index) => index,
            None => {
                let index = u8::try_from(palette.len()).ok()?;
                palette.push(color);
                lookup.insert(color, index);
                index
            }
        };
        indices.push(index);
    }
    Some((indices, palette))
}
