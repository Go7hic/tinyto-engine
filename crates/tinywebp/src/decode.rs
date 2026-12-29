//! Lossless VP8L frame decoding, following RFC 9649 section 3.

use super::{
    stream::{LENGTH_ORDER, NEIGHBORS},
    transform, MAX_PIXELS,
};

const CACHE_BASE: usize = 256 + 24;
const MAX_PREFIX_GROUPS: usize = 4096;
const LOOKUP_BITS: u8 = 8;

pub(super) fn dimensions(input: &[u8]) -> Option<(usize, usize)> {
    let [0x2f, a, b, c, d] = *input.first_chunk::<5>()? else {
        return None;
    };
    let header = u32::from_le_bytes([a, b, c, d]);
    (header >> 29 == 0).then_some((
        (header & 0x3fff) as usize + 1,
        ((header >> 14) & 0x3fff) as usize + 1,
    ))
}

pub(super) fn decode_rgba(input: &[u8]) -> Option<Vec<u8>> {
    let (width, height) = dimensions(input)?;
    let pixels = decode_image_stream(&input[5..], width, height)?;
    let mut rgba = Vec::with_capacity(pixels.len() * 4);
    for pixel in pixels {
        let [blue, green, red, alpha] = pixel.to_le_bytes();
        rgba.extend_from_slice(&[red, green, blue, alpha]);
    }
    Some(rgba)
}

pub(super) fn decode_image_stream(
    input: &[u8],
    original_width: usize,
    height: usize,
) -> Option<Vec<u32>> {
    let count = original_width.checked_mul(height)?;
    if count == 0 || count > MAX_PIXELS {
        return None;
    }
    let mut bits = Bits::new(input);
    let mut transforms = Vec::new();
    let mut seen = 0;
    let mut width = original_width;
    while bits.read(1)? != 0 {
        let kind = bits.read(2)?;
        if seen & (1 << kind) != 0 {
            return None;
        }
        seen |= 1 << kind;
        transforms.push(match kind {
            0 | 1 => {
                let tile = Tiles::read(&mut bits, width, height)?;
                if kind == 0 {
                    if tile.pixels.iter().any(|pixel| ((pixel >> 8) & 255) > 13) {
                        return None;
                    }
                    Transform::Predictor(tile)
                } else {
                    Transform::Color(tile)
                }
            }
            2 => Transform::SubtractGreen,
            3 => {
                let size = bits.read(8)? + 1;
                let mut colors = read_image(&mut bits, size, 1, false)?;
                for i in 1..size {
                    colors[i] = add_channels(colors[i], colors[i - 1]);
                }
                let packing = match size {
                    1..=2 => 8,
                    3..=4 => 4,
                    5..=16 => 2,
                    _ => 1,
                };
                let previous_width = width;
                width = width.div_ceil(packing);
                Transform::Palette {
                    colors,
                    packing,
                    width: previous_width,
                }
            }
            _ => unreachable!(),
        });
    }

    let mut image = read_image(&mut bits, width, height, true)?;
    for transform in transforms.into_iter().rev() {
        match transform {
            Transform::Predictor(tiles) => restore_prediction(&mut image, width, &tiles),
            Transform::Color(tiles) => {
                for (index, pixel) in image.iter_mut().enumerate() {
                    let [green_to_red, green_to_blue, red_to_blue, _] =
                        tiles.at(index % width, index / width).to_le_bytes();
                    let [blue, green, red, alpha] = pixel.to_le_bytes();
                    let red = red.wrapping_add(color_delta(green_to_red, green));
                    let blue = blue
                        .wrapping_add(color_delta(green_to_blue, green))
                        .wrapping_add(color_delta(red_to_blue, red));
                    *pixel = u32::from_le_bytes([blue, green, red, alpha]);
                }
            }
            Transform::SubtractGreen => {
                for pixel in &mut image {
                    let green = (*pixel >> 8) & 255;
                    *pixel = add_channels(*pixel, (green << 16) | green);
                }
            }
            Transform::Palette {
                colors,
                packing,
                width: expanded_width,
            } => {
                let bits_per_index = 8 / packing;
                let mask = (1 << bits_per_index) - 1;
                let mut expanded = Vec::with_capacity(expanded_width * height);
                for row in image.chunks_exact(width) {
                    for x in 0..expanded_width {
                        let index = ((row[x / packing] >> (8 + (x % packing) * bits_per_index))
                            as usize)
                            & mask;
                        expanded.push(colors.get(index).copied().unwrap_or(0));
                    }
                }
                image = expanded;
                width = expanded_width;
            }
        }
    }

    Some(image)
}

enum Transform {
    Predictor(Tiles),
    Color(Tiles),
    SubtractGreen,
    Palette {
        colors: Vec<u32>,
        packing: usize,
        width: usize,
    },
}

struct Tiles {
    bits: usize,
    columns: usize,
    pixels: Vec<u32>,
}

impl Tiles {
    fn read(bits: &mut Bits<'_>, width: usize, height: usize) -> Option<Self> {
        let tile_bits = bits.read(3)? + 2;
        let columns = width.div_ceil(1 << tile_bits);
        Some(Self {
            bits: tile_bits,
            columns,
            pixels: read_image(bits, columns, height.div_ceil(1 << tile_bits), false)?,
        })
    }

    fn at(&self, x: usize, y: usize) -> u32 {
        self.pixels[(y >> self.bits) * self.columns + (x >> self.bits)]
    }
}

fn add_channels(pixel: u32, other: u32) -> u32 {
    let low = (pixel & 0x00ff_00ff).wrapping_add(other & 0x00ff_00ff);
    let high = (pixel & 0xff00_ff00).wrapping_add(other & 0xff00_ff00);
    (low & 0x00ff_00ff) | (high & 0xff00_ff00)
}

fn color_delta(coefficient: u8, channel: u8) -> u8 {
    ((i16::from(coefficient as i8) * i16::from(channel as i8)) >> 5) as u8
}

fn restore_prediction(image: &mut [u32], width: usize, tiles: &Tiles) {
    for i in 0..image.len() {
        let (x, y) = (i % width, i / width);
        let predictor = match (x, y) {
            (0, 0) => 0xff00_0000,
            (_, 0) => image[i - 1],
            (0, _) => image[i - width],
            _ => {
                let top_right = if x == width - 1 {
                    image[i - x]
                } else {
                    image[i - width + 1]
                };
                transform::predict_pixel(
                    (tiles.at(x, y) >> 8) as u8,
                    image[i - 1],
                    image[i - width],
                    image[i - width - 1],
                    top_right,
                )
            }
        };
        image[i] = add_channels(image[i], predictor);
    }
}

fn read_image(bits: &mut Bits<'_>, width: usize, height: usize, spatial: bool) -> Option<Vec<u32>> {
    let cache_bits = if bits.read(1)? == 0 {
        0
    } else {
        let width = bits.read(4)?;
        if !(1..=11).contains(&width) {
            return None;
        }
        width
    };
    let mut cache = if cache_bits == 0 {
        Vec::new()
    } else {
        vec![0u32; 1 << cache_bits]
    };
    let groups = if spatial && bits.read(1)? != 0 {
        Some(Tiles::read(bits, width, height)?)
    } else {
        None
    };
    let group_count = groups.as_ref().map_or(1, |tiles| {
        tiles
            .pixels
            .iter()
            .map(|&pixel| group_index(pixel))
            .max()
            .unwrap_or(0)
            + 1
    });
    if group_count > MAX_PREFIX_GROUPS {
        return None;
    }
    let mut codes = Vec::with_capacity(group_count);
    for _ in 0..group_count {
        codes.push([
            read_prefix(bits, CACHE_BASE + cache.len())?,
            read_prefix(bits, 256)?,
            read_prefix(bits, 256)?,
            read_prefix(bits, 256)?,
            read_prefix(bits, 40)?,
        ]);
    }

    let count = width * height;
    let mut pixels = Vec::with_capacity(count);
    let cache_pixel = |cache: &mut [u32], pixel: u32| {
        if cache_bits != 0 {
            let index = pixel.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits);
            cache[index as usize] = pixel;
        }
    };
    while pixels.len() < count {
        let group = groups.as_ref().map_or(0, |tiles| {
            group_index(tiles.at(pixels.len() % width, pixels.len() / width))
        });
        let [green, red, blue, alpha, distance] = &codes[group];
        let symbol = green.read(bits)?;
        let pixel = match symbol {
            0..=255 => {
                let red = red.read(bits)? as u8;
                let blue = blue.read(bits)? as u8;
                let alpha = alpha.read(bits)? as u8;
                u32::from_le_bytes([blue, symbol as u8, red, alpha])
            }
            256..CACHE_BASE => {
                let length = expand_prefix(bits, symbol - 256)?;
                let distance_symbol = distance.read(bits)?;
                let distance = expand_prefix(bits, distance_symbol)?;
                let distance = if let Some(&(x, y)) = NEIGHBORS.get(distance - 1) {
                    (x + y * width as isize).max(1) as usize
                } else {
                    distance - NEIGHBORS.len()
                };
                let start = pixels.len().checked_sub(distance)?;
                if length > count - pixels.len() {
                    return None;
                }
                for i in 0..length {
                    let pixel = pixels[start + i];
                    pixels.push(pixel);
                    cache_pixel(&mut cache, pixel);
                }
                continue;
            }
            _ => *cache.get(symbol - CACHE_BASE)?,
        };
        pixels.push(pixel);
        cache_pixel(&mut cache, pixel);
    }
    Some(pixels)
}

fn group_index(pixel: u32) -> usize {
    ((pixel >> 8) & 0xffff) as usize
}

fn expand_prefix(bits: &mut Bits<'_>, symbol: usize) -> Option<usize> {
    if symbol < 4 {
        return Some(symbol + 1);
    }
    let extra = (symbol - 2) / 2;
    Some(((2 + (symbol & 1)) << extra) + bits.read(extra as u8)? + 1)
}

fn read_prefix(bits: &mut Bits<'_>, alphabet: usize) -> Option<Prefix> {
    let mut lengths = vec![0; alphabet];
    if bits.read(1)? != 0 {
        let two_symbols = bits.read(1)? != 0;
        let width = if bits.read(1)? == 0 { 1 } else { 8 };
        *lengths.get_mut(bits.read(width)?)? = 1;
        if two_symbols {
            *lengths.get_mut(bits.read(8)?)? = 1;
        }
    } else {
        let mut code_lengths = [0; 19];
        let count = bits.read(4)? + 4;
        for &index in &LENGTH_ORDER[..count] {
            code_lengths[index] = bits.read(3)? as u8;
        }
        let code = Prefix::new(&code_lengths)?;
        let limit = if bits.read(1)? != 0 {
            let width = 2 * bits.read(3)? + 2;
            bits.read(width as u8)? + 2
        } else {
            alphabet
        };
        if limit > alphabet {
            return None;
        }
        let mut index = 0;
        let mut previous = 8;
        for _ in 0..limit {
            if index == alphabet {
                break;
            }
            let (value, repeat) = match code.read(bits)? {
                value @ 0..=15 => {
                    if value != 0 {
                        previous = value as u8;
                    }
                    (value as u8, 1)
                }
                16 => (previous, bits.read(2)? + 3),
                17 => (0, bits.read(3)? + 3),
                18 => (0, bits.read(7)? + 11),
                _ => return None,
            };
            lengths.get_mut(index..index + repeat)?.fill(value);
            index += repeat;
        }
    }
    Prefix::new(&lengths)
}

enum Prefix {
    Constant(usize),
    Tree(Box<Tree>),
}

struct Tree {
    lookup: [u16; 1 << LOOKUP_BITS],
    ends: [u16; 16],
    offsets: [i32; 16],
    symbols: Vec<u16>,
}

impl Prefix {
    fn new(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &width in lengths.iter().filter(|&&width| width != 0) {
            counts[usize::from(width)] += 1;
        }
        let count = counts.iter().copied().sum::<u16>();
        if count == 1 {
            return (counts[1] == 1)
                .then(|| Self::Constant(lengths.iter().position(|&width| width == 1).unwrap()));
        }
        let mut ends = [0; 16];
        let mut offsets = [0; 16];
        let mut next = [0; 16];
        let mut index = 0;
        for width in 1..16 {
            let start = ends[width - 1] * 2;
            let end = start + counts[width];
            if end > 1 << width {
                return None;
            }
            next[width] = start;
            ends[width] = end;
            offsets[width] = i32::from(index) - i32::from(start);
            index += counts[width];
        }
        if ends[15] != 1 << 15 {
            return None;
        }
        let mut tree = Box::new(Tree {
            lookup: [0; 1 << LOOKUP_BITS],
            ends,
            offsets,
            symbols: vec![0; count as usize],
        });
        for (symbol, &width) in lengths.iter().enumerate().filter(|&(_, &width)| width != 0) {
            let code = &mut next[usize::from(width)];
            tree.symbols[(i32::from(*code) + offsets[usize::from(width)]) as usize] = symbol as u16;
            if width <= LOOKUP_BITS {
                let reversed = usize::from(code.reverse_bits() >> (16 - width));
                for entry in tree.lookup.iter_mut().skip(reversed).step_by(1 << width) {
                    *entry = ((symbol as u16) << 4) | u16::from(width);
                }
            }
            *code += 1;
        }
        Some(Self::Tree(tree))
    }

    fn read(&self, bits: &mut Bits<'_>) -> Option<usize> {
        let tree = match self {
            Self::Constant(symbol) => return Some(*symbol),
            Self::Tree(tree) => tree,
        };
        if let Some(value) = bits.peek(LOOKUP_BITS) {
            let hit = tree.lookup[value];
            if hit != 0 {
                bits.advance((hit & 15) as u8);
                return Some(usize::from(hit >> 4));
            }
        }
        let mut code = 0;
        for width in 1..16 {
            code = (code << 1) | bits.read(1)? as u16;
            if code < tree.ends[width] {
                return Some(usize::from(
                    tree.symbols[(i32::from(code) + tree.offsets[width]) as usize],
                ));
            }
        }
        None
    }
}

struct Bits<'a> {
    input: &'a [u8],
    buffered: u32,
    available: u8,
}

impl<'a> Bits<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self {
            input,
            buffered: 0,
            available: 0,
        }
    }

    fn peek(&mut self, width: u8) -> Option<usize> {
        while self.available < width {
            let (&byte, rest) = self.input.split_first()?;
            self.buffered |= u32::from(byte) << self.available;
            self.available += 8;
            self.input = rest;
        }
        Some((self.buffered & ((1 << width) - 1)) as usize)
    }

    fn advance(&mut self, width: u8) {
        self.buffered >>= width;
        self.available -= width;
    }

    fn read(&mut self, width: u8) -> Option<usize> {
        let value = self.peek(width)?;
        self.advance(width);
        Some(value)
    }
}
