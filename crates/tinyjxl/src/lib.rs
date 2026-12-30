//! Native JPEG XL Modular and VarDCT coding for packed sRGB stills.
//!
//! The encoder accepts 8-bit RGB and straight-alpha RGBA. Readback supports
//! bare and boxed streams and a bounded set of still-picture coding tools.

#![deny(unsafe_code)]

use std::collections::HashMap;

use tinyimg_entropy::BitWriter;

mod ans;
mod decode;
mod lossy;
mod matches;
mod photo;
mod prefix;
mod raw;
mod resample;
mod squeeze;
mod vardct;
mod weighted;
mod xyb;
use matches::{Matcher, Token};
use photo::Uint;
use prefix::{alphabet, Codes};

pub use decode::{decode, DecodeError, Raster};
pub use lossy::{encode_indexed, encode_quantized};
pub use raw::{decode_lossless_u16, encode_lossless_u16, RawRaster};
pub use resample::encode_subsampled;
pub use squeeze::{encode_squeezed, encode_squeezed_xyb};
pub use vardct::{encode_vardct, encode_vardct_tuned, PreparedVarDct, VarDctOptions, VarDctTuning};

const GROUP: usize = 256;
const MATCH_GROUP: usize = 512;
const PALETTE_GROUP: usize = 1024;
const MAX_SIDE: usize = 16_384;
const MAX_PIXELS: usize = 25_000_000;
const COPY: usize = 224;
const MIN_COPY: usize = 3;
const MAX_COPY: usize = u16::MAX as usize;
const SYMBOLS: usize = COPY + 17;
const PREFIX_UINT: Uint = Uint(0, 0, 0);
const PALETTE_UINT: Uint = Uint(5, 0, 0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    Dimensions,
    RasterLength,
    Quantization,
    Unsupported,
}

/// Packed sRGB samples, in row order, with straight alpha when present.
#[derive(Clone, Copy)]
pub enum Pixels<'a> {
    Rgb(&'a [u8]),
    Rgba(&'a [u8]),
}

/// Encode one 8-bit sRGB still as a bare JPEG XL codestream.
///
/// Supports up to 25 million pixels and preserves transparent RGB samples.
pub fn encode_lossless(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, EncodeError> {
    let width = width as usize;
    let height = height as usize;
    if !(1..=MAX_SIDE).contains(&width)
        || !(1..=MAX_SIDE).contains(&height)
        || width * height > MAX_PIXELS
    {
        return Err(EncodeError::Dimensions);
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
    if samples.iter().all(|&sample| sample == 0) {
        return Ok(photo::encode_zero(&image));
    }
    let palette = Palette::from_image(&image, channels);
    // Limit the hash-chain candidate, which retains backward references for the frame.
    let search = (4_096..=1_000_000).contains(&(width * height));
    let long_color = (search && palette.is_none())
        .then(|| image.match_candidate())
        .flatten();
    // Long copies win on ramps and repeated tiles, but photographs with flat areas can also
    // pass the copy probe, so the context model competes for every larger unindexed raster.
    let mut output = if palette.is_none() && width * height >= 16_384 {
        let photo = photo::encode(&image);
        image
            .encode_below(None, false, false, photo.len())
            .unwrap_or(photo)
    } else {
        image.encode(None, false, false)
    };
    if let Some(palette) = &palette {
        if search && palette.colors.len() > 16 {
            #[cfg(feature = "parallel")]
            let (plain, searched) = rayon::join(
                || image.encode(Some(palette), false, false),
                || image.encode(Some(palette), true, false),
            );
            #[cfg(not(feature = "parallel"))]
            let (plain, searched) = (
                image.encode(Some(palette), false, false),
                image.encode(Some(palette), true, false),
            );
            keep_smaller(&mut output, plain);
            keep_smaller(&mut output, searched);
        } else {
            keep_smaller(&mut output, image.encode(Some(palette), false, false));
        }
        if image.palette_context_candidate(palette, output.len()) {
            keep_smaller(&mut output, photo::encode_palette(&image, palette));
        }
    } else if let Some(identity) = long_color {
        if let Some(long) = image.encode_below(None, true, identity, output.len()) {
            output = long;
        }
    }
    if channels == 4 && palette.as_ref().is_none_or(Palette::has_shared_rgb) {
        if let Some(rgb) = Palette::from_image(&image, 3) {
            if search && rgb.colors.len() > 16 {
                #[cfg(feature = "parallel")]
                let (plain, searched) = rayon::join(
                    || image.encode(Some(&rgb), false, false),
                    || image.encode(Some(&rgb), true, false),
                );
                #[cfg(not(feature = "parallel"))]
                let (plain, searched) = (
                    image.encode(Some(&rgb), false, false),
                    image.encode(Some(&rgb), true, false),
                );
                keep_smaller(&mut output, plain);
                keep_smaller(&mut output, searched);
            } else {
                keep_smaller(&mut output, image.encode(Some(&rgb), false, false));
            }
            if image.palette_context_candidate(&rgb, output.len()) {
                keep_smaller(&mut output, photo::encode_palette(&image, &rgb));
            }
        }
    }
    if let Some(separable) = photo::encode_separable(&image) {
        keep_smaller(&mut output, separable);
    }
    Ok(output)
}

fn keep_smaller(output: &mut Vec<u8>, candidate: Vec<u8>) {
    if candidate.len() < output.len() {
        *output = candidate;
    }
}

struct Image<'a> {
    width: usize,
    height: usize,
    samples: &'a [u8],
    channels: usize,
}

struct Palette {
    channels: usize,
    colors: Vec<[u8; 4]>,
    indices: Vec<u16>,
}

impl Palette {
    fn from_image(image: &Image<'_>, channels: usize) -> Option<Self> {
        const MAX_COLORS: usize = 512;
        let pixel_key = |pixel: &[u8]| {
            let mut color = [0; 4];
            color[..channels].copy_from_slice(&pixel[..channels]);
            color
        };
        let mut lookup = HashMap::new();
        let mut indices = Vec::new();
        for pixel in image.samples.chunks_exact(image.channels) {
            let next = lookup.len() as u16;
            indices.push(*lookup.entry(pixel_key(pixel)).or_insert(next));
            if lookup.len() > MAX_COLORS {
                return None;
            }
        }
        let mut ordered: Vec<_> = lookup.into_iter().collect();
        ordered.sort_unstable_by_key(|&([r, g, b, a], _)| {
            (
                u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114,
                [r, g, b, a],
            )
        });
        let mut remap = [0; MAX_COLORS];
        let colors = ordered
            .into_iter()
            .enumerate()
            .map(|(index, (color, old))| {
                remap[usize::from(old)] = index as u16;
                color
            })
            .collect();
        for index in &mut indices {
            *index = remap[usize::from(*index)];
        }
        Some(Self {
            channels,
            colors,
            indices,
        })
    }

    fn has_shared_rgb(&self) -> bool {
        let mut seen = std::collections::HashSet::new();
        self.colors
            .iter()
            .any(|&[r, g, b, _]| !seen.insert([r, g, b]))
    }

    fn residuals(&self) -> Vec<u16> {
        let width = self.colors.len();
        plane_residuals(width, self.channels, |x, y| i16::from(self.colors[x][y]))
    }
}

struct PaletteCodeCounts {
    counts: [u32; SYMBOLS],
    base_extra: usize,
    extra: usize,
}

impl PaletteCodeCounts {
    fn new() -> Self {
        Self {
            counts: [0; SYMBOLS],
            base_extra: 0,
            extra: 0,
        }
    }

    fn add(&mut self, value: u16, copy: bool, base_symbol: usize, base_extra: u8) {
        self.base_extra += usize::from(base_extra);
        let (symbol, extra) = if copy {
            (base_symbol, base_extra)
        } else {
            let (symbol, _, extra) = PALETTE_UINT.token(usize::from(value));
            (symbol, extra)
        };
        self.counts[symbol] += 1;
        self.extra += usize::from(extra);
    }

    fn preference(&self, base: &Codes, counts: &[u32], dense: &Codes, groups: usize) -> bool {
        let header_bits = |code: &Codes, uint: Uint| {
            let mut header = BitWriter::default();
            uint.header(&mut header);
            alphabet(&mut header, code.alphabet());
            code.header(&mut header);
            header.output.len() * 8 + usize::from(header.bits)
        };
        let base_bits = base.bits(counts) + self.base_extra + header_bits(base, PREFIX_UINT);
        let dense_bits = dense.bits(&self.counts) + self.extra + header_bits(dense, PALETTE_UINT);
        // Include a margin for byte alignment and TOC entry size changes.
        dense_bits + 32 * (groups + 1) < base_bits
    }
}

impl Image<'_> {
    fn compact_alpha_palette(&self, palette: &Palette) -> bool {
        self.channels == 4
            && self.width.max(self.height) <= MATCH_GROUP
            && (palette.channels < self.channels || palette.has_shared_rgb())
    }

    fn palette_context_candidate(&self, palette: &Palette, bytes: usize) -> bool {
        let pixels = self.width * self.height;
        let channels = 1 + self.channels - palette.channels;
        let sparse_alpha = self.compact_alpha_palette(palette)
            && (palette.channels == self.channels || palette.colors.len() == 1)
            && bytes * 40 >= pixels;
        (4_096..=1_000_000).contains(&pixels)
            && self.width <= PALETTE_GROUP
            && self.height <= PALETTE_GROUP
            && bytes >= 1024
            && (bytes * 16 >= pixels || sparse_alpha)
            && bytes * 4 < pixels * channels
    }

    fn match_candidate(&self) -> Option<bool> {
        let width = self.width.min(192);
        let height = self.height.min(8);
        let x = (self.width - width) / 2;
        let span = self.height - height;
        let mut totals = [0; 3];
        let mut values = Vec::new();
        let mut parsed = Vec::new();
        let mut matcher = Matcher::default();
        for y in [span / 4, span / 2, span * 3 / 4] {
            for identity in [false, true] {
                self.color_residuals(x, y, width, height, identity, &mut values);
                for plane in values.chunks_exact(width * height) {
                    if !identity {
                        let mut literals = Cost::default();
                        tokens(plane, PREFIX_UINT, |symbol, _, extra| {
                            literals.sample(symbol, extra)
                        });
                        totals[0] += literals.bits();
                    }
                    let mut literals = Cost::default();
                    let mut distances = Cost::default();
                    parsed.clear();
                    matcher.parse(plane, width, &mut parsed);
                    for &token in &parsed {
                        let (symbol, _, extra) = hybrid(token.value);
                        if let Some(distance) = token.distance {
                            let (distance, _, distance_extra) = hybrid(distance);
                            distances.sample(distance, distance_extra);
                            literals.sample(COPY + symbol, extra);
                        } else {
                            literals.sample(symbol, extra);
                        }
                    }
                    totals[1 + usize::from(identity)] += literals.bits() + distances.bits();
                }
            }
        }
        let identity = totals[2] < totals[1];
        let selected = totals[1 + usize::from(identity)];
        (selected * 10 < totals[0] * 9).then_some(identity)
    }

    fn encode(&self, palette: Option<&Palette>, search: bool, identity: bool) -> Vec<u8> {
        let mut output = self
            .encode_below(palette, search, identity, usize::MAX)
            .unwrap();
        if let Some(palette) = palette.filter(|_| search) {
            let channels = 1 + self.channels - palette.channels;
            // Refine only compressible indexed rasters, not noisy palette data.
            if output.len() * 4 < self.width * self.height * channels {
                let refined = self
                    .encode_with_parser(Some(palette), true, identity, usize::MAX, true)
                    .unwrap();
                keep_smaller(&mut output, refined);
            }
        }
        output
    }

    fn encode_below(
        &self,
        palette: Option<&Palette>,
        search: bool,
        identity: bool,
        limit: usize,
    ) -> Option<Vec<u8>> {
        self.encode_with_parser(palette, search, identity, limit, false)
    }

    fn parallel_prefix_counts(
        &self,
        groups: impl Iterator<Item = (usize, usize)>,
        group_size: usize,
        identity: bool,
        workers: usize,
    ) -> ([[u32; SYMBOLS]; 4], usize) {
        let groups: Vec<_> = groups.collect();
        let batch_size = groups.len().div_ceil(workers);
        let batches = groups.chunks(batch_size).collect();
        let populations = photo::ordered_batches(batches, |batch| {
            let mut counts = [[0; SYMBOLS]; 4];
            let mut extra_bits = 0;
            let mut residuals = Vec::new();
            for &(x, y) in batch {
                self.residuals(x, y, group_size, &mut residuals, None, identity);
                for (values, counts) in residuals
                    .chunks_exact(residuals.len() / self.channels)
                    .zip(&mut counts)
                {
                    tokens(values, PREFIX_UINT, |symbol, _, extra| {
                        counts[symbol] += 1;
                        extra_bits += usize::from(extra);
                    });
                }
            }
            (counts, extra_bits)
        });
        let mut counts = [[0; SYMBOLS]; 4];
        let mut extra_bits = 0;
        for (batch_counts, batch_extra_bits) in populations {
            for (total, local) in counts
                .iter_mut()
                .flatten()
                .zip(batch_counts.into_iter().flatten())
            {
                *total += local;
            }
            extra_bits += batch_extra_bits;
        }
        (counts, extra_bits)
    }

    fn encode_with_parser(
        &self,
        palette: Option<&Palette>,
        search: bool,
        identity: bool,
        limit: usize,
        refined: bool,
    ) -> Option<Vec<u8>> {
        let channels = palette.map_or(self.channels, |p| 1 + self.channels - p.channels);
        let group_size = if search { MATCH_GROUP } else { GROUP };
        let single_group = self.width <= group_size && self.height <= group_size;
        let mut counts = [[0; SYMBOLS]; 4];
        let mut distance_counts = [0; 18];
        let mut extra_bits = 0;
        let mut matcher = search.then(Matcher::default);
        let mut group_tokens = Vec::new();
        let mut residuals = Vec::new();
        let mut palette_codes = palette.map(|_| PaletteCodeCounts::new());
        let palette_residuals = palette.map(Palette::residuals);
        if let Some(table) = &palette_residuals {
            tokens(table, PREFIX_UINT, |symbol, _, extra| {
                counts[0][symbol] += 1;
                if let Some(code) = &mut palette_codes {
                    code.base_extra += usize::from(extra);
                }
                if symbol >= COPY {
                    distance_counts[1] += 1;
                }
            });
            if let Some(code) = &mut palette_codes {
                tokens(table, PALETTE_UINT, |symbol, _, extra| {
                    code.counts[symbol] += 1;
                    code.extra += usize::from(extra);
                });
            }
        }
        let mut groups = self.groups(group_size);
        if palette.is_none() && !search && limit != usize::MAX {
            let workers = photo::group_workers(self.width * self.height);
            if workers > 1 {
                // Fixed prefix tokenization has no state shared between groups.
                // Consume these groups here and pass their combined counts to the writer.
                (counts, extra_bits) =
                    self.parallel_prefix_counts(groups.by_ref(), group_size, identity, workers);
            }
        }
        for (x, y) in groups {
            self.residuals(x, y, group_size, &mut residuals, palette, identity);
            for (channel, (values, counts)) in residuals
                .chunks_exact(residuals.len() / channels)
                .zip(&mut counts)
                .enumerate()
            {
                if let Some(matcher) = &mut matcher {
                    let mut parsed = Vec::new();
                    let mut width = group_size.min(self.width - x);
                    if single_group {
                        if let Some(palette) = palette {
                            width = width.max(palette.colors.len());
                        }
                    }
                    if refined {
                        matcher.parse_refined(values, width, &mut parsed);
                    } else {
                        matcher.parse(values, width, &mut parsed);
                    }
                    let mut palette = palette_codes.as_mut().filter(|_| channel == 0);
                    for token in &parsed {
                        let (symbol, _, extra) = hybrid(token.value);
                        if let Some(distance) = token.distance {
                            distance_counts[hybrid(distance).0] += 1;
                            counts[COPY + symbol] += 1;
                        } else {
                            counts[symbol] += 1;
                        }
                        if let Some(code) = &mut palette {
                            let copy = token.distance.is_some();
                            code.add(token.value, copy, symbol + COPY * usize::from(copy), extra);
                        }
                    }
                    group_tokens.push(parsed);
                } else if let Some(code) = palette_codes.as_mut().filter(|_| channel == 0) {
                    residual_tokens(values, |value, copy| {
                        let (symbol, _, extra) = hybrid(value);
                        let symbol = symbol + COPY * usize::from(copy);
                        counts[symbol] += 1;
                        extra_bits += usize::from(extra);
                        code.add(value, copy, symbol, extra);
                    });
                } else if limit == usize::MAX {
                    tokens(values, PREFIX_UINT, |symbol, _, _| counts[symbol] += 1);
                } else {
                    tokens(values, PREFIX_UINT, |symbol, _, extra| {
                        counts[symbol] += 1;
                        extra_bits += usize::from(extra);
                    });
                }
            }
        }
        let mut codes: Vec<_> = counts[..channels]
            .iter()
            .map(|hist| Codes::new(hist))
            .collect();
        // The prefix payload alone is a lower bound. Skip the second raster
        // pass when it cannot beat the complete photo candidate.
        let bits = codes
            .iter()
            .zip(&counts)
            .map(|(code, counts)| code.bits(counts))
            .sum::<usize>();
        if limit != usize::MAX && (bits + extra_bits).div_ceil(8) >= limit {
            return None;
        }
        let mut index_uint = PREFIX_UINT;
        if let Some(palette) = palette_codes {
            let dense = Codes::new(&palette.counts);
            let groups = self.width.div_ceil(group_size) * self.height.div_ceil(group_size);
            if palette.preference(&codes[0], &counts[0], &dense, groups) {
                codes[0] = dense;
                index_uint = PALETTE_UINT;
            }
        }
        if !search || distance_counts.iter().all(|&n| n == 0) {
            distance_counts[1] = 1;
        }
        let distances = Codes::new(&distance_counts);
        let mut global = BitWriter::default();
        // The single-group stream includes the palette as the first meta channel.
        // Its table and index plane share the first histogram.
        let meta_channel = palette.is_some() && single_group;
        write_global(
            &mut global,
            &codes,
            &distances,
            usize::from(meta_channel),
            index_uint,
        );
        write_modular_header(
            &mut global,
            !identity,
            palette.map(|p| (p.colors.len(), p.channels)),
        );
        if let Some(table) = &palette_residuals {
            write_tokens(&mut global, &codes[0], &distances, table, index_uint);
        }
        let mut groups = Vec::new();
        let mut parsed = group_tokens.into_iter();
        for (x, y) in self.groups(group_size) {
            let mut writer = if single_group {
                std::mem::take(&mut global)
            } else {
                let mut group = BitWriter::default();
                write_modular_header(&mut group, false, None);
                group
            };
            if search {
                for (channel, code) in codes.iter().enumerate() {
                    let uint = if channel == 0 {
                        index_uint
                    } else {
                        PREFIX_UINT
                    };
                    for Token { value, distance } in parsed.next().unwrap() {
                        let (symbol, extra, width) = if distance.is_some() {
                            hybrid(value)
                        } else {
                            uint.token(usize::from(value))
                        };
                        code.write(
                            &mut writer,
                            if distance.is_some() {
                                COPY + symbol
                            } else {
                                symbol
                            },
                        );
                        writer.put(extra, width);
                        if let Some(distance) = distance {
                            let (symbol, extra, width) = hybrid(distance);
                            distances.write(&mut writer, symbol);
                            writer.put(extra, width);
                        }
                    }
                }
            } else {
                self.residuals(x, y, group_size, &mut residuals, palette, identity);
                for (channel, (values, code)) in residuals
                    .chunks_exact(residuals.len() / channels)
                    .zip(&codes)
                    .enumerate()
                {
                    let uint = if channel == 0 {
                        index_uint
                    } else {
                        PREFIX_UINT
                    };
                    write_tokens(&mut writer, code, &distances, values, uint);
                }
            }
            writer.align();
            groups.push(writer.output);
        }

        let output = self.assemble(group_size, global, groups);
        (output.len() < limit).then_some(output)
    }

    fn assemble(&self, group_size: usize, global: BitWriter, groups: Vec<Vec<u8>>) -> Vec<u8> {
        self.assemble_frame(group_size, global, groups, false)
    }

    fn assemble_frame(
        &self,
        group_size: usize,
        mut global: BitWriter,
        groups: Vec<Vec<u8>>,
        xyb: bool,
    ) -> Vec<u8> {
        let mut header = BitWriter::default();
        write_headers(
            &mut header,
            self.width,
            self.height,
            self.channels == 4,
            group_size,
            0,
            xyb,
        );
        if groups.len() != 1 {
            global.align();
            toc_entry(&mut header, global.output.len());
            let lf_group_size = 8 * group_size;
            let lf_groups =
                self.width.div_ceil(lf_group_size) * self.height.div_ceil(lf_group_size);
            // Empty LF groups and the Modular frame's empty HF global group.
            for _ in 0..=lf_groups {
                toc_entry(&mut header, 0);
            }
        }
        for group in &groups {
            toc_entry(&mut header, group.len());
        }
        header.align();
        let mut output = header.output;
        output.reserve(global.output.len() + groups.iter().map(Vec::len).sum::<usize>());
        output.extend(global.output);
        for group in groups {
            output.extend(group);
        }
        output
    }

    fn groups(&self, group_size: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.height)
            .step_by(group_size)
            .flat_map(move |y| (0..self.width).step_by(group_size).map(move |x| (x, y)))
    }

    fn residuals(
        &self,
        x: usize,
        y: usize,
        group_size: usize,
        output: &mut Vec<u16>,
        palette: Option<&Palette>,
        identity: bool,
    ) {
        let width = group_size.min(self.width - x);
        let height = group_size.min(self.height - y);
        if let Some(palette) = palette {
            output.clear();
            fill_plane_residuals(output, width, height, |col, row| {
                palette.indices[(y + row) * self.width + x + col] as i16
            });
            if palette.channels < self.channels {
                fill_plane_residuals(output, width, height, |col, row| {
                    i16::from(self.samples[((y + row) * self.width + x + col) * self.channels + 3])
                });
            }
            return;
        }
        self.color_residuals(x, y, width, height, identity, output);
    }

    fn color_residuals(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        identity: bool,
        output: &mut Vec<u16>,
    ) {
        let area = width * height;
        output.resize(area * self.channels, 0);
        let mut previous = [[0i16; 4]; MATCH_GROUP];
        for row in 0..height {
            let start = ((y + row) * self.width + x) * self.channels;
            let pixels = &self.samples[start..start + width * self.channels];
            let mut left = previous[0];
            let mut top_left = left;
            for (col, pixel) in pixels.chunks_exact(self.channels).enumerate() {
                let (r, g, b) = (
                    i16::from(pixel[0]),
                    i16::from(pixel[1]),
                    i16::from(pixel[2]),
                );
                let co = r - b;
                let mid = b + (co >> 1);
                let cg = g - mid;
                let alpha = i16::from(*pixel.get(3).unwrap_or(&0));
                let current = if identity {
                    [r, g, b, alpha]
                } else {
                    [mid + (cg >> 1), co, cg, alpha]
                };
                let top = if row == 0 { left } else { previous[col] };
                for c in 0..self.channels {
                    let diagonal = if row == 0 { left[c] } else { top_left[c] };
                    output[c * area + row * width + col] =
                        gradient_residual(current[c], left[c], top[c], diagonal);
                }
                previous[col] = current;
                left = current;
                top_left = top;
            }
        }
    }
}

fn write_headers(
    out: &mut BitWriter,
    width: usize,
    height: usize,
    alpha: bool,
    group_size: usize,
    upsampling: u16,
    xyb: bool,
) {
    write_image_header(out, width, height, alpha, xyb);
    out.put(0, 1); // Explicit frame header.
    out.put(0, 2); // Regular frame.
    out.put(1, 1); // Modular coding.
    out.put(0, 2); // Default frame flags.
    if !xyb {
        out.put(0, 1); // No YCbCr.
    }
    out.put(upsampling, 2);
    if alpha {
        out.put(upsampling, 2);
    }
    out.put((group_size / 128).ilog2() as u16, 2);
    write_still_frame_tail(out, alpha, false, 0);
}

fn write_image_header(out: &mut BitWriter, width: usize, height: usize, alpha: bool, xyb: bool) {
    out.put(0x0aff, 16);
    out.put(0, 1); // Explicit dimensions.
    dimension(out, height);
    out.put(0, 3); // No aspect ratio shortcut.
    dimension(out, width);
    out.put(0, 1); // Explicit image metadata.
    out.put(0, 1); // No extra metadata fields.
    out.put(0, 1); // Integer samples.
    out.put(0, 2); // 8-bit samples.
    out.put(1, 1); // 16-bit intermediate buffer is sufficient.
    out.put(u16::from(alpha), 2);
    if alpha {
        out.put(1, 1); // Default extra channel is 8-bit straight alpha.
    }
    out.put(u16::from(xyb), 1);
    out.put(1, 1); // Default sRGB color encoding.
    out.put(0, 2); // No extensions.
    out.put(1, 1); // Default transform data.
    out.align();
}

#[derive(Clone, Copy)]
struct Placement {
    width: usize,
    height: usize,
    x: usize,
    y: usize,
}

const CROP_FIELD: [(u32, u8); 4] = [(0, 8), (256, 11), (2304, 14), (18_688, 30)];

fn write_still_frame_tail(out: &mut BitWriter, alpha: bool, gaborish: bool, epf: u8) {
    write_placed_frame_tail(out, alpha, gaborish, epf, None);
}

fn write_placed_frame_tail(
    out: &mut BitWriter,
    alpha: bool,
    gaborish: bool,
    epf: u8,
    crop: Option<(Placement, (usize, usize))>,
) {
    out.put(0, 2); // One pass.
    out.put(u16::from(crop.is_some()), 1);
    if let Some((placement, (width, height))) = crop {
        for val in [placement.x * 2, placement.y * 2, width, height] {
            let bucket = CROP_FIELD.partition_point(|&(offset, _)| offset as usize <= val) - 1;
            let (offset, bits) = CROP_FIELD[bucket];
            out.put(bucket as u16, 2);
            wide(out, val - offset as usize, bits);
        }
    }
    out.put(0, 2); // Replace color.
    if crop.is_some() {
        out.put(0, 2); // Transparent reference slot.
    }
    if alpha {
        out.put(0, 2); // Replace alpha.
        if crop.is_some() {
            out.put(0, 2);
        }
    }
    out.put(1, 1); // Last frame.
    out.put(0, 2); // No frame name.
    out.put(0, 1); // Explicit loop filter.
    out.put(u16::from(gaborish), 1);
    if gaborish {
        out.put(0, 1); // Default Gaborish weights.
    }
    out.put(u16::from(epf), 2);
    if epf != 0 {
        out.put(0, 3); // Default sharpness, difference weights and sigma.
    }
    out.put(0, 2); // No loop filter extensions.
    out.put(0, 2); // No frame extensions.
    out.put(0, 1); // Natural TOC order.
    out.align();
}

fn wide(out: &mut BitWriter, value: usize, width: u8) {
    let low = width.min(16);
    out.put((value & ((1 << low) - 1)) as u16, low);
    if width > low {
        out.put((value >> low) as u16, width - low);
    }
}

fn dimension(out: &mut BitWriter, size: usize) {
    let bucket = usize::from(size > 512) + usize::from(size > 8192);
    out.put(bucket as u16, 2);
    wide(out, size - 1, [9, 13, 18][bucket]);
}

fn toc_entry(out: &mut BitWriter, size: usize) {
    let offsets = [0, 1024, 17_408, 4_211_712];
    let bucket = usize::from(size >= offsets[1])
        + usize::from(size >= offsets[2])
        + usize::from(size >= offsets[3]);
    out.put(bucket as u16, 2);
    wide(out, size - offsets[bucket], [10, 14, 22, 30][bucket]);
}

fn write_modular_header(out: &mut BitWriter, global: bool, palette: Option<(usize, usize)>) {
    out.put(1, 1); // Global tree.
    out.put(1, 1); // Default weighted predictor parameters.
    out.put(u16::from(global), 2); // Transform count.
    if let Some((colors, channels)) = palette {
        out.put(1, 2); // Palette.
        out.put(0, 5); // Starts at channel zero.
        out.put((channels - 2) as u16, 2);
        if colors < 256 {
            out.put(0, 2);
            out.put(colors as u16, 8);
        } else {
            out.put(1, 2);
            out.put((colors - 256) as u16, 10);
        }
        out.put(0, 2); // No delta palette.
        out.put(0, 4); // Predictor for delta indices.
    } else if global {
        out.put(0, 2); // Reversible color transform.
        out.put(0, 5); // Starts at channel zero.
        out.put(0, 2); // YCoCg.
    }
}

fn write_global(
    out: &mut BitWriter,
    codes: &[Codes],
    distances: &Codes,
    meta_channels: usize,
    index_uint: Uint,
) {
    out.put(1, 1); // Default LF dequantization.
    out.put(1, 1); // Global modular tree present.
    out.put(0, 1); // Tree uses no LZ77.
    out.put(1, 1); // Simple tree context map.
    out.put(0, 2); // All tree fields share one histogram.
    out.put(1, 1); // Prefix coding.
    out.put(0, 4); // HybridUint(0, 0, 0).
    let tree_code = Codes::new(&[1; 4]);
    alphabet(out, tree_code.alphabet());
    tree_code.header(out);

    // Breadth-first channel decision tree. Greater-than branches come first.
    let mut nodes = vec![(0, codes.len())];
    let mut i = 0;
    while let Some(&(lo, hi)) = nodes.get(i) {
        let fields = if hi - lo == 1 {
            // Leaf marker, clamped gradient predictor, offset 0, multiplier 1.
            [0, 5, 0, 0, 0]
        } else {
            let split = (lo + hi) / 2;
            nodes.push((split, hi));
            nodes.push((lo, split));
            // Channel property and signed threshold.
            [1, (2 * (split - 1 + meta_channels)) as u16, 0, 0, 0]
        };
        for &value in &fields[..if hi - lo == 1 { 5 } else { 2 }] {
            let (symbol, extra, width) = hybrid(value);
            tree_code.write(out, symbol);
            out.put(extra, width);
        }
        i += 1;
    }

    let order = nodes
        .iter()
        .filter(|&&(lo, hi)| hi - lo == 1)
        .map(|&(lo, _)| lo);
    write_plane_codes(out, codes, distances, order, index_uint);
}

fn write_plane_codes(
    out: &mut BitWriter,
    codes: &[Codes],
    distances: &Codes,
    order: impl Iterator<Item = usize>,
    index_uint: Uint,
) {
    out.put(1, 1); // LZ77 on.
    out.put(0, 2); // First copy symbol is 224.
    out.put(0, 2); // Minimum copy length is 3.
    out.put(0, 4); // Copy lengths use HybridUint(0, 0, 0).
    out.put(1, 1); // Simple context map.
    let map_width = codes.len().ilog2() as u8 + 1;
    out.put(map_width as u16, 2);
    for index in order {
        out.put((index + 1) as u16, map_width);
    }
    out.put(0, map_width); // Distance histogram.
    out.put(1, 1); // Prefix codes.
    PREFIX_UINT.header(out); // Distance histogram.
    index_uint.header(out);
    for _ in 1..codes.len() {
        PREFIX_UINT.header(out);
    }
    alphabet(out, distances.alphabet());
    for code in codes {
        alphabet(out, code.alphabet());
    }
    distances.header(out);
    for code in codes {
        code.header(out);
    }
}

struct Cost {
    counts: [u32; SYMBOLS],
    extra: usize,
}

impl Default for Cost {
    fn default() -> Self {
        Self {
            counts: [0; SYMBOLS],
            extra: 0,
        }
    }
}

impl Cost {
    fn sample(&mut self, symbol: usize, extra: u8) {
        self.counts[symbol] += 1;
        self.extra += usize::from(extra);
    }

    fn bits(&self) -> usize {
        let total: u32 = self.counts.iter().sum();
        self.extra
            + self
                .counts
                .iter()
                .filter(|&&n| n != 0)
                .map(|&n| n as usize * total.div_ceil(n).next_power_of_two().ilog2() as usize)
                .sum::<usize>()
    }
}

fn hybrid(value: u16) -> (usize, u16, u8) {
    if value == 0 {
        return (0, 0, 0);
    }
    let extra_width = value.ilog2() as u8;
    (
        usize::from(extra_width) + 1,
        value - (1 << extra_width),
        extra_width,
    )
}

fn gradient_residual(sample: i16, left: i16, top: i16, diagonal: i16) -> u16 {
    let gradient = left + top - diagonal;
    let prediction = gradient.clamp(left.min(top), left.max(top));
    let diff = sample - prediction;
    ((diff << 1) ^ (diff >> 15)) as u16
}

fn plane_residuals(width: usize, height: usize, sample: impl Fn(usize, usize) -> i16) -> Vec<u16> {
    let mut output = Vec::with_capacity(width * height);
    fill_plane_residuals(&mut output, width, height, sample);
    output
}

fn fill_plane_residuals(
    output: &mut Vec<u16>,
    width: usize,
    height: usize,
    sample: impl Fn(usize, usize) -> i16,
) {
    for y in 0..height {
        for x in 0..width {
            let top = if y == 0 { 0 } else { sample(x, y - 1) };
            let left = if x == 0 { top } else { sample(x - 1, y) };
            let top = if y == 0 { left } else { top };
            let diagonal = if x == 0 || y == 0 {
                left
            } else {
                sample(x - 1, y - 1)
            };
            output.push(gradient_residual(sample(x, y), left, top, diagonal));
        }
    }
}

fn write_tokens(out: &mut BitWriter, code: &Codes, distances: &Codes, values: &[u16], uint: Uint) {
    tokens(values, uint, |symbol, extra, width| {
        code.write(out, symbol);
        out.put(extra, width);
        if symbol >= COPY {
            distances.write(out, 1);
        }
    });
}

fn tokens(values: &[u16], uint: Uint, mut visit: impl FnMut(usize, u16, u8)) {
    residual_tokens(values, |value, copy| {
        if copy {
            let (symbol, extra, width) = hybrid(value);
            visit(COPY + symbol, extra, width);
        } else {
            let (symbol, extra, width) = uint.token(usize::from(value));
            visit(symbol, extra, width);
        }
    });
}

fn residual_tokens(values: &[u16], mut visit: impl FnMut(u16, bool)) {
    let mut i = 0;
    while i < values.len() {
        let value = values[i];
        visit(value, false);
        i += 1;
        let repeats = values[i..]
            .iter()
            .take(MAX_COPY + MIN_COPY)
            .take_while(|&&next| next == value)
            .count();
        if repeats > MIN_COPY {
            visit((repeats - MIN_COPY) as u16, true);
            i += repeats;
        }
    }
}

#[cfg(test)]
mod tests;
