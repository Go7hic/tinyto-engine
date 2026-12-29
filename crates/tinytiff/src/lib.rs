//! Sample-preserving DEFLATE recompression of classic TIFFs.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use tinypng::{deflate, inflate};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const WIDTH: u16 = 256;
const HEIGHT: u16 = 257;
const BITS: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const FILL_ORDER: u16 = 266;
const STRIP_OFFSETS: u16 = 273;
const SAMPLES: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_COUNTS: u16 = 279;
const PLANAR: u16 = 284;
const PREDICTOR: u16 = 317;
const TILE_WIDTH: u16 = 322;
const TILE_HEIGHT: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_COUNTS: u16 = 325;
const EXTRA_SAMPLES: u16 = 338;
const SAMPLE_FORMAT: u16 = 339;
const EXIF_IFD: u16 = 34665;

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const UNDEFINED: u16 = 7;

const RAW: u32 = 1;
const LZW: u32 = 5;
const DEFLATE: u32 = 8;
const LEGACY_DEFLATE: u32 = 32946;
const PACKBITS: u32 = 32773;
const MAX_RASTER_BYTES: usize = 128 * 1024 * 1024;
const MAX_INPUT_BYTES: usize = 2 * MAX_RASTER_BYTES;
const MAX_BLOCKS: usize = 32_768;
const MAX_PAGES: usize = 256;
const STRIP_TARGET_BYTES: usize = 128 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(detail) => write!(f, "invalid TIFF: {detail}"),
            Self::Unsupported(detail) => write!(f, "unsupported TIFF: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

/// Returns a strictly smaller TIFF after verifying every page.
///
/// Supports strip- and tile-organized grayscale and RGB, with optional alpha,
/// at 8 or 16 bits per sample. Keeps page order, tile geometry, byte order,
/// and supported field payloads. Unknown tags and opaque offset references
/// are declined because their payloads cannot safely be relocated.
pub fn recompress(input: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    recompress_as(input, DEFLATE)
}

/// Decoded byte count for a layout that can be recoded as baseline TIFF with LZW.
pub fn lzw_raster_bytes(input: &[u8]) -> Option<usize> {
    let tiff = Tiff::read(input).ok()?;
    Some(tiff.single_lzw_page()?.encoding.layout.decoded_bytes)
}

/// Recode a single-image TIFF as LZW strips, including raw and PackBits tiles.
pub fn recompress_lzw(input: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    recompress_as(input, LZW)
}

/// Checks decoded samples, directory order and the retained metadata tags.
pub fn same_samples_and_tags(before: &[u8], after: &[u8]) -> bool {
    Tiff::read(before).and_then(|original| {
        let rewritten = Tiff::read(after)?;
        Ok(original.endian.little == rewritten.endian.little
            && original.pages.len() == rewritten.pages.len()
            && original.pages.iter().zip(&rewritten.pages).all(|(before, after)| {
                before.decode_in_layout(after.encoding.layout.tiled)
                    .is_ok_and(|raster| before.matches(after, &raster))
            }))
    }).unwrap_or(false)
}

fn recompress_as(input: &[u8], compression: u32) -> Result<Option<Vec<u8>>, Error> {
    let original = Tiff::read(input)?;
    if compression == LZW && original.single_lzw_page().is_none() {
        return Ok(None);
    }
    let mut output = input[..8].to_vec();
    let mut next_link = 4;
    let mut rasters = Vec::with_capacity(original.pages.len());
    for page in &original.pages {
        let layout = if compression == LZW {
            page.strip_layout()
        } else {
            page.encoding.layout
        }.optimized();
        let raster = page.decode_in_layout(layout.tiled)?;
        let base = output.len();
        let limit = input.len() - base;
        let copy = (original.pages.len() > 1)
            .then(|| {
                let blocks = page.blocks.iter().copied().map(Cow::Borrowed);
                page.write_page(page.encoding, blocks, base, limit)
            })
            .flatten();
        let limit = copy.as_ref().map_or(limit, |page| page.bytes.len());
        let can_predict = layout.row_bytes > page.pixel_bytes;
        let best_limit = AtomicUsize::new(limit);
        let encode = |predicted| {
            let current_limit = best_limit.load(Ordering::Relaxed);
            let result = page.encode(&raster, layout, compression, predicted, base, &best_limit, current_limit);
            if let Some(ref packed) = result {
                // Allow unpredicted to win ties even if predicted finishes first.
                let new_limit = packed.bytes.len() + usize::from(predicted);
                best_limit.fetch_min(new_limit, Ordering::Relaxed);
            }
            result
        };
        let best = if can_predict {
            #[cfg(not(target_arch = "wasm32"))]
            let (unpredicted, predicted) = rayon::join(|| encode(false), || encode(true));
            #[cfg(target_arch = "wasm32")]
            let (unpredicted, predicted) = {
                let predict_first = compression == LZW
                    && page.encoding.layout.tiled
                    && page.encoding.compression == PACKBITS;
                if predict_first {
                    let p = encode(true);
                    let u = encode(false);
                    (u, p)
                } else {
                    let u = encode(false);
                    let p = encode(true);
                    (u, p)
                }
            };
            // The unpredicted form wins a tie.
            match (unpredicted, predicted) {
                (Some(u), Some(p)) => Some(if p.bytes.len() < u.bytes.len() { p } else { u }),
                (Some(u), None) => Some(u),
                (None, Some(p)) => Some(p),
                (None, None) => None,
            }
        } else {
            encode(false)
        };
        let Some(candidate) = best.or(copy) else {
            return Ok(None);
        };
        output[next_link..next_link + 4]
            .copy_from_slice(&original.endian.long(candidate.directory));
        output.extend_from_slice(&candidate.bytes);
        next_link = output.len() - 4;
        rasters.push(raster);
    }

    let rewritten = Tiff::read(&output)?;
    let verified = rewritten.pages.len() == original.pages.len() && {
        #[cfg(not(target_arch = "wasm32"))]
        {
            original
                .pages
                .par_iter()
                .zip(rewritten.pages.par_iter())
                .zip(rasters.par_iter())
                .all(|((before, after), raster)| before.matches(after, raster))
        }
        #[cfg(target_arch = "wasm32")]
        {
            original
                .pages
                .iter()
                .zip(rewritten.pages.iter())
                .zip(rasters.iter())
                .all(|((before, after), raster)| before.matches(after, raster))
        }
    };
    if !verified {
        return Err(Error::Invalid("recompression round trip"));
    }
    Ok(Some(output))
}

#[derive(Clone, Copy)]
struct Endian {
    little: bool,
}

impl Endian {
    fn u16(self, bytes: &[u8]) -> u16 {
        let bytes = [bytes[0], bytes[1]];
        if self.little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        }
    }

    fn u32(self, bytes: &[u8]) -> u32 {
        let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if self.little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    }

    fn short(self, value: u16) -> [u8; 2] {
        if self.little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    }

    fn long(self, value: u32) -> [u8; 4] {
        if self.little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Tag<'a> {
    id: u16,
    kind: u16,
    count: usize,
    data: &'a [u8],
}

impl Tag<'_> {
    fn ints(&self, endian: Endian) -> Option<impl Iterator<Item = u32> + '_> {
        let width = match self.kind {
            SHORT => 2,
            LONG => 4,
            _ => return None,
        };
        Some(self.data.chunks_exact(width).map(move |bytes| {
            if width == 2 {
                u32::from(endian.u16(bytes))
            } else {
                endian.u32(bytes)
            }
        }))
    }
}

struct Tiff<'a> {
    endian: Endian,
    pages: Vec<Page<'a>>,
}

struct Page<'a> {
    endian: Endian,
    tags: Vec<Tag<'a>>,
    exif: Option<Vec<Tag<'a>>>,
    blocks: Vec<&'a [u8]>,
    width: usize,
    height: usize,
    pixel_bytes: usize,
    sample_bytes: usize,
    encoding: Encoding,
}

#[derive(Clone, Copy)]
struct Layout {
    row_bytes: usize,
    rows_per_block: usize,
    decoded_bytes: usize,
    tiled: bool,
}

impl Layout {
    fn block_bytes(self) -> usize {
        self.row_bytes * self.rows_per_block
    }

    fn block_count(self) -> usize {
        self.decoded_bytes.div_ceil(self.block_bytes())
    }

    fn table_tags(self) -> (u16, u16) {
        if self.tiled {
            (TILE_OFFSETS, TILE_COUNTS)
        } else {
            (STRIP_OFFSETS, STRIP_COUNTS)
        }
    }

    fn optimized(self) -> Self {
        if self.tiled {
            return self;
        }
        let height = self.decoded_bytes / self.row_bytes;
        Self {
            rows_per_block: (STRIP_TARGET_BYTES / self.row_bytes).max(1).min(height),
            ..self
        }
    }
}

#[derive(Clone, Copy)]
struct Encoding {
    layout: Layout,
    compression: u32,
    predicted: bool,
}

impl Encoding {
    fn can_use_lzw_strips(self) -> bool {
        !self.layout.tiled || matches!(self.compression, RAW | PACKBITS)
    }
}

struct PackedPage {
    bytes: Vec<u8>,
    directory: u32,
}

impl<'a> Tiff<'a> {
    fn single_lzw_page(&self) -> Option<&Page<'a>> {
        let [page] = self.pages.as_slice() else {
            return None;
        };
        page.encoding.can_use_lzw_strips().then_some(page)
    }

    fn read(source: &'a [u8]) -> Result<Self, Error> {
        let invalid = Error::Invalid("header or directory");
        if source.len() > MAX_INPUT_BYTES {
            return Err(Error::Unsupported("input exceeds 256 MiB"));
        }
        let header = source.get(..8).ok_or(Error::Invalid("short header"))?;
        let little = match &header[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(invalid),
        };
        let endian = Endian { little };
        match endian.u16(&header[2..4]) {
            42 => {}
            43 => return Err(Error::Unsupported("BigTIFF")),
            _ => return Err(invalid),
        }
        let mut offset = endian.u32(&header[4..]) as usize;
        let mut ranges = Vec::from([0..8]);
        let mut seen = HashSet::new();
        let mut pages = Vec::new();
        let mut decoded = MAX_RASTER_BYTES;
        let mut blocks = MAX_BLOCKS;
        while offset != 0 {
            if !seen.insert(offset) {
                return Err(Error::Invalid("cyclic image directory chain"));
            }
            if pages.len() == MAX_PAGES {
                return Err(Error::Unsupported("too many pages"));
            }
            let (page, next) = Page::read(source, offset, endian, &mut ranges)?;
            decoded = decoded
                .checked_sub(page.encoding.layout.decoded_bytes)
                .ok_or(Error::Unsupported("raster exceeds 128 MiB"))?;
            blocks = blocks
                .checked_sub(page.blocks.len())
                .ok_or(Error::Unsupported("too many strips or tiles"))?;
            pages.push(page);
            offset = next;
        }
        if pages.is_empty() {
            return Err(Error::Invalid("missing image directory"));
        }
        check_ranges(source, &mut ranges)?;
        Ok(Self { endian, pages })
    }
}

impl<'a> Page<'a> {
    fn read(
        source: &'a [u8],
        offset: usize,
        endian: Endian,
        ranges: &mut Vec<Range<usize>>,
    ) -> Result<(Self, usize), Error> {
        let (tags, next) = read_directory(source, offset, endian, Directory::Image, ranges)?;

        let tag = |id| tags.iter().find(|tag| tag.id == id);
        let number = |id, default| {
            tag(id)
                .and_then(|tag| tag.ints(endian)?.next())
                .unwrap_or(default)
        };
        let exif = tag(EXIF_IFD)
            .map(|tag| {
                let offset = endian.u32(tag.data) as usize;
                read_directory(source, offset, endian, Directory::Exif, ranges)
                    .map(|(tags, _)| tags)
            })
            .transpose()?;
        let width = number(WIDTH, 0) as usize;
        let height = number(HEIGHT, 0) as usize;
        let samples = number(SAMPLES, 1) as usize;
        let photometric = number(PHOTOMETRIC, u32::MAX);
        let color_samples = match photometric {
            0 | 1 => 1,
            2 => 3,
            _ => return Err(Error::Unsupported("photometric interpretation")),
        };
        if number(FILL_ORDER, 1) != 1 || number(PLANAR, 1) != 1 {
            return Err(Error::Unsupported("fill order or separate planes"));
        }
        if samples != color_samples + tag(EXTRA_SAMPLES).map_or(0, |tag| tag.count)
            || samples > color_samples + 1
            || tag(EXTRA_SAMPLES)
                .and_then(|tag| tag.ints(endian))
                .is_some_and(|mut values| values.any(|value| value > 2))
        {
            return Err(Error::Unsupported("sample layout"));
        }
        let bits = number(BITS, 1);
        if !matches!(bits, 8 | 16)
            || !uniform_channel_tag(tag(BITS), endian, samples, bits)
            || !uniform_channel_tag(tag(SAMPLE_FORMAT), endian, samples, 1)
        {
            return Err(Error::Unsupported("sample depth or type"));
        }
        let sample_bytes = (bits / 8) as usize;
        let pixel_bytes = samples * sample_bytes;
        let layout = read_layout(&tags, endian, width, height, pixel_bytes)?;
        let compression = number(COMPRESSION, RAW);
        if !matches!(compression, RAW | DEFLATE | LEGACY_DEFLATE | PACKBITS | LZW) {
            return Err(Error::Unsupported("strip or tile compression"));
        }
        let predicted = match number(PREDICTOR, 1) {
            1 => false,
            2 if matches!(compression, DEFLATE | LEGACY_DEFLATE | LZW) => true,
            _ => return Err(Error::Unsupported("predictor")),
        };

        let block_count = layout.block_count();
        if block_count > MAX_BLOCKS {
            return Err(Error::Unsupported("too many strips or tiles"));
        }
        let (offset_tag, count_tag) = layout.table_tags();
        let offsets = tag(offset_tag).filter(|tag| tag.count == block_count);
        let counts = tag(count_tag).filter(|tag| tag.count == block_count);
        let (Some(offsets), Some(counts)) = (
            offsets.and_then(|tag| tag.ints(endian)),
            counts.and_then(|tag| tag.ints(endian)),
        ) else {
            return Err(Error::Invalid("strip or tile table"));
        };
        let mut blocks = Vec::with_capacity(block_count);
        for (offset, count) in offsets.zip(counts) {
            let (offset, count) = (offset as usize, count as usize);
            if count == 0 {
                return Err(Error::Invalid("empty strip or tile"));
            }
            blocks.push(span(source, offset, count)?);
            ranges.push(offset..offset + count);
        }
        let page = Self {
            endian,
            tags,
            exif,
            blocks,
            width,
            height,
            pixel_bytes,
            sample_bytes,
            encoding: Encoding {
                layout,
                compression,
                predicted,
            },
        };
        Ok((page, next))
    }

    fn retained_tags(&self, tiled: bool) -> impl Iterator<Item = &Tag<'_>> {
        self.tags.iter().filter(move |tag| {
            (tiled || !matches!(tag.id, TILE_WIDTH | TILE_HEIGHT)) && !matches!(
                tag.id,
                COMPRESSION
                    | PREDICTOR
                    | ROWS_PER_STRIP
                    | STRIP_OFFSETS
                    | STRIP_COUNTS
                    | TILE_OFFSETS
                    | TILE_COUNTS
                    | EXIF_IFD
            )
        })
    }

    fn matches(&self, rewritten: &Self, raster: &[u8]) -> bool {
        let layout = rewritten.encoding.layout;
        let compatible_layout = layout.tiled == self.encoding.layout.tiled
            || (self.encoding.layout.tiled
                && self.encoding.can_use_lzw_strips()
                && !layout.tiled
                && rewritten.encoding.compression == LZW);
        let blocks_match = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                rewritten
                    .blocks
                    .par_iter()
                    .zip(raster.par_chunks(layout.block_bytes()))
                    .all(|(block, samples)| {
                        rewritten
                            .decode_block(block, samples.len())
                            .is_ok_and(|decoded| decoded.as_ref() == samples)
                    })
            }
            #[cfg(target_arch = "wasm32")]
            {
                rewritten
                    .blocks
                    .iter()
                    .zip(raster.chunks(layout.block_bytes()))
                    .all(|(block, samples)| {
                        rewritten
                            .decode_block(block, samples.len())
                            .is_ok_and(|decoded| decoded.as_ref() == samples)
                    })
            }
        };
        compatible_layout
            && self.retained_tags(layout.tiled).eq(rewritten.retained_tags(layout.tiled))
            && self.exif == rewritten.exif
            && layout.decoded_bytes == raster.len()
            && blocks_match
    }

    fn strip_layout(&self) -> Layout {
        let row_bytes = self.width * self.pixel_bytes;
        Layout {
            row_bytes,
            rows_per_block: self.height,
            decoded_bytes: row_bytes * self.height,
            tiled: false,
        }
    }

    fn decode_in_layout(&self, tiled: bool) -> Result<Vec<u8>, Error> {
        let layout = self.encoding.layout;
        if layout.tiled && !tiled {
            return self.decode_tiles_to_strips();
        }
        let block_bytes = layout.block_bytes();
        #[cfg(not(target_arch = "wasm32"))]
        if self.blocks.len() > 1 {
            let mut raster = vec![0u8; layout.decoded_bytes];
            raster
                .par_chunks_mut(block_bytes)
                .zip(self.blocks.par_iter())
                .try_for_each(|(dest, block)| -> Result<(), Error> {
                    let decoded = self.decode_block(block, dest.len())?;
                    dest.copy_from_slice(&decoded);
                    Ok(())
                })?;
            return Ok(raster);
        }
        let mut raster = Vec::with_capacity(layout.decoded_bytes);
        for block in &self.blocks {
            let size = block_bytes.min(layout.decoded_bytes - raster.len());
            raster.extend_from_slice(&self.decode_block(block, size)?);
        }
        Ok(raster)
    }

    fn decode_tiles_to_strips(&self) -> Result<Vec<u8>, Error> {
        let tile = self.encoding.layout;
        let strip = self.strip_layout();
        let columns = strip.row_bytes.div_ceil(tile.row_bytes);
        let tile_size = tile.block_bytes();
        #[cfg(not(target_arch = "wasm32"))]
        let decoded_tiles: Vec<Cow<'_, [u8]>> = if self.blocks.len() > 1 {
            self.blocks
                .par_iter()
                .map(|block| self.decode_block(block, tile_size))
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            self.blocks
                .iter()
                .map(|block| self.decode_block(block, tile_size))
                .collect::<Result<Vec<_>, Error>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let decoded_tiles: Vec<Cow<'_, [u8]>> = self
            .blocks
            .iter()
            .map(|block| self.decode_block(block, tile_size))
            .collect::<Result<Vec<_>, Error>>()?;

        let mut raster = vec![0; strip.decoded_bytes];
        for (index, samples) in decoded_tiles.iter().enumerate() {
            let x = (index % columns) * tile.row_bytes;
            let y = (index / columns) * tile.rows_per_block;
            let bytes = tile.row_bytes.min(strip.row_bytes - x);
            let rows = tile.rows_per_block.min(self.height - y);
            for row in 0..rows {
                let start = (y + row) * strip.row_bytes + x;
                let tile_start = row * tile.row_bytes;
                raster[start..start + bytes].copy_from_slice(&samples[tile_start..tile_start + bytes]);
            }
        }
        Ok(raster)
    }

    fn decode_block<'b>(&self, block: &'b [u8], size: usize) -> Result<Cow<'b, [u8]>, Error> {
        let mut samples = match self.encoding.compression {
            RAW if block.len() == size => return Ok(Cow::Borrowed(block)),
            RAW => return Err(Error::Invalid("uncompressed block length")),
            DEFLATE | LEGACY_DEFLATE => {
                inflate::decompress(block, size).map_err(|_| Error::Invalid("DEFLATE block"))?
            }
            PACKBITS => decode_packbits(block, size)?,
            LZW => lzw::decode(block, size)?,
            _ => return Err(Error::Invalid("unexpected block format")),
        };
        if self.encoding.predicted {
            self.unpredict(&mut samples, self.encoding.layout.row_bytes);
        }
        Ok(Cow::Owned(samples))
    }

    fn unpredict(&self, samples: &mut [u8], row_bytes: usize) {
        let stride = self.pixel_bytes;
        if self.sample_bytes == 1 {
            for row in samples.chunks_exact_mut(row_bytes) {
                match stride {
                    1 => {
                        let mut acc = row[0];
                        for byte in &mut row[1..] {
                            acc = acc.wrapping_add(*byte);
                            *byte = acc;
                        }
                    }
                    2 => {
                        let (mut a, mut b) = (row[0], row[1]);
                        for px in row[2..].chunks_exact_mut(2) {
                            a = a.wrapping_add(px[0]);
                            b = b.wrapping_add(px[1]);
                            px[0] = a;
                            px[1] = b;
                        }
                    }
                    3 => {
                        let (mut r, mut g, mut b) = (row[0], row[1], row[2]);
                        for px in row[3..].chunks_exact_mut(3) {
                            r = r.wrapping_add(px[0]);
                            g = g.wrapping_add(px[1]);
                            b = b.wrapping_add(px[2]);
                            px[0] = r;
                            px[1] = g;
                            px[2] = b;
                        }
                    }
                    4 => {
                        let (mut r, mut g, mut b, mut a) = (row[0], row[1], row[2], row[3]);
                        for px in row[4..].chunks_exact_mut(4) {
                            r = r.wrapping_add(px[0]);
                            g = g.wrapping_add(px[1]);
                            b = b.wrapping_add(px[2]);
                            a = a.wrapping_add(px[3]);
                            px[0] = r;
                            px[1] = g;
                            px[2] = b;
                            px[3] = a;
                        }
                    }
                    _ => {
                        for at in stride..row.len() {
                            row[at] = row[at].wrapping_add(row[at - stride]);
                        }
                    }
                }
            }
        } else if self.endian.little {
            for row in samples.chunks_exact_mut(row_bytes) {
                for at in (stride..row.len()).step_by(2) {
                    let left = u16::from_le_bytes([row[at - stride], row[at - stride + 1]]);
                    let value = u16::from_le_bytes([row[at], row[at + 1]]).wrapping_add(left);
                    let [lo, hi] = value.to_le_bytes();
                    row[at] = lo;
                    row[at + 1] = hi;
                }
            }
        } else {
            for row in samples.chunks_exact_mut(row_bytes) {
                for at in (stride..row.len()).step_by(2) {
                    let left = u16::from_be_bytes([row[at - stride], row[at - stride + 1]]);
                    let value = u16::from_be_bytes([row[at], row[at + 1]]).wrapping_add(left);
                    let [hi, lo] = value.to_be_bytes();
                    row[at] = hi;
                    row[at + 1] = lo;
                }
            }
        }
    }

    fn predict_into(&self, source: &[u8], output: &mut [u8], row_bytes: usize) {
        let left = self.pixel_bytes;
        if self.sample_bytes == 1 {
            for (src, dst) in source
                .chunks_exact(row_bytes)
                .zip(output.chunks_exact_mut(row_bytes))
            {
                dst[..left].copy_from_slice(&src[..left]);
                for ((&cur, &prev), out) in src[left..].iter().zip(src).zip(&mut dst[left..]) {
                    *out = cur.wrapping_sub(prev);
                }
            }
        } else if self.endian.little {
            for (src, dst) in source
                .chunks_exact(row_bytes)
                .zip(output.chunks_exact_mut(row_bytes))
            {
                dst[..left].copy_from_slice(&src[..left]);
                for ((cur, prev), out) in src[left..]
                    .chunks_exact(2)
                    .zip(src.chunks_exact(2))
                    .zip(dst[left..].chunks_exact_mut(2))
                {
                    let diff = u16::from_le_bytes([cur[0], cur[1]])
                        .wrapping_sub(u16::from_le_bytes([prev[0], prev[1]]));
                    let [lo, hi] = diff.to_le_bytes();
                    out[0] = lo;
                    out[1] = hi;
                }
            }
        } else {
            for (src, dst) in source
                .chunks_exact(row_bytes)
                .zip(output.chunks_exact_mut(row_bytes))
            {
                dst[..left].copy_from_slice(&src[..left]);
                for ((cur, prev), out) in src[left..]
                    .chunks_exact(2)
                    .zip(src.chunks_exact(2))
                    .zip(dst[left..].chunks_exact_mut(2))
                {
                    let diff = u16::from_be_bytes([cur[0], cur[1]])
                        .wrapping_sub(u16::from_be_bytes([prev[0], prev[1]]));
                    let [hi, lo] = diff.to_be_bytes();
                    out[0] = hi;
                    out[1] = lo;
                }
            }
        }
    }

    fn encode_block(&self, block: &[u8], row_bytes: usize, compression: u32, predicted: bool) -> Vec<u8> {
        let encode = if compression == LZW {
            lzw::encode
        } else {
            deflate::compress
        };
        if predicted {
            let mut scratch = vec![0u8; block.len()];
            self.predict_into(block, &mut scratch, row_bytes);
            encode(&scratch)
        } else {
            encode(block)
        }
    }

    fn encode(
        &self,
        raster: &[u8],
        layout: Layout,
        compression: u32,
        predicted: bool,
        base: usize,
        shared_limit: &AtomicUsize,
        initial_limit: usize,
    ) -> Option<PackedPage> {
        let block_bytes = layout.block_bytes();
        let running = AtomicUsize::new(0);
        #[cfg(not(target_arch = "wasm32"))]
        let encoded_blocks: Option<Vec<Vec<u8>>> = raster
            .par_chunks(block_bytes)
            .map(|block| {
                let limit = shared_limit.load(Ordering::Relaxed);
                if running.load(Ordering::Relaxed) >= limit {
                    return None;
                }
                let encoded = self.encode_block(block, layout.row_bytes, compression, predicted);
                let total = running.fetch_add(encoded.len(), Ordering::Relaxed) + encoded.len();
                if total >= shared_limit.load(Ordering::Relaxed) {
                    return None;
                }
                Some(encoded)
            })
            .collect();
        #[cfg(target_arch = "wasm32")]
        let encoded_blocks: Option<Vec<Vec<u8>>> = {
            let mut scratch = Vec::new();
            let encode = if compression == LZW {
                lzw::encode
            } else {
                deflate::compress
            };
            let mut blocks = Vec::new();
            for block in raster.chunks(block_bytes) {
                let limit = shared_limit.load(Ordering::Relaxed);
                if running.load(Ordering::Relaxed) >= limit {
                    return None;
                }
                let encoded = if predicted {
                    scratch.resize(block.len(), 0);
                    self.predict_into(block, &mut scratch, layout.row_bytes);
                    encode(&scratch)
                } else {
                    encode(block)
                };
                let total = running.fetch_add(encoded.len(), Ordering::Relaxed) + encoded.len();
                if total >= limit {
                    return None;
                }
                blocks.push(encoded);
            }
            Some(blocks)
        };
        let encoded_blocks = encoded_blocks?;
        let encoding = Encoding {
            layout,
            compression,
            predicted,
        };
        let limit = shared_limit.load(Ordering::Relaxed).min(initial_limit);
        self.write_page(encoding, encoded_blocks.into_iter().map(Cow::Owned), base, limit)
    }

    fn write_page<'b>(
        &self,
        encoding: Encoding,
        blocks: impl Iterator<Item = Cow<'b, [u8]>>,
        base: usize,
        limit: usize,
    ) -> Option<PackedPage> {
        let mut output = Vec::new();
        let endian = self.endian;
        let exif_offset = match &self.exif {
            Some(tags) => Some(write_directory(&mut output, tags, endian, base, limit)?),
            None => None,
        };
        let exif_pointer = exif_offset.map(|offset| endian.long(offset));
        let mut offsets = Vec::new();
        let mut counts = Vec::new();
        for block in blocks {
            if output.len() + block.len() >= limit {
                return None;
            }
            offsets.extend(endian.long((base + output.len()) as u32));
            counts.extend(endian.long(block.len() as u32));
            append_aligned(&mut output, &block);
        }
        let block_count = offsets.len() / 4;
        let (offset_tag, count_tag) = encoding.layout.table_tags();
        let compression = endian.short(encoding.compression as u16);
        let predictor = endian.short(2);
        let rows = endian.long(encoding.layout.rows_per_block as u32);
        let mut tags: Vec<_> = self.retained_tags(encoding.layout.tiled).copied().collect();
        tags.extend([
            Tag {
                id: COMPRESSION,
                kind: SHORT,
                count: 1,
                data: &compression,
            },
            Tag {
                id: offset_tag,
                kind: LONG,
                count: block_count,
                data: &offsets,
            },
            Tag {
                id: count_tag,
                kind: LONG,
                count: block_count,
                data: &counts,
            },
        ]);
        if !encoding.layout.tiled {
            tags.push(Tag {
                id: ROWS_PER_STRIP,
                kind: LONG,
                count: 1,
                data: &rows,
            });
        }
        if encoding.predicted {
            tags.push(Tag {
                id: PREDICTOR,
                kind: SHORT,
                count: 1,
                data: &predictor,
            });
        }
        if let Some(pointer) = &exif_pointer {
            tags.push(Tag {
                id: EXIF_IFD,
                kind: LONG,
                count: 1,
                data: pointer,
            });
        }
        tags.sort_unstable_by_key(|tag| tag.id);
        let directory = write_directory(&mut output, &tags, endian, base, limit)?;
        Some(PackedPage {
            bytes: output,
            directory,
        })
    }
}

fn read_layout(
    tags: &[Tag<'_>],
    endian: Endian,
    width: usize,
    height: usize,
    pixel_bytes: usize,
) -> Result<Layout, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Invalid("image dimensions"));
    }
    let number = |id, default| {
        tags.iter()
            .find(|tag| tag.id == id)
            .and_then(|tag| tag.ints(endian)?.next())
            .map_or(default, |value| value as usize)
    };
    let tiled = tags.iter().any(|tag| {
        matches!(
            tag.id,
            TILE_WIDTH | TILE_HEIGHT | TILE_OFFSETS | TILE_COUNTS
        )
    });
    let (block_width, rows_per_block, decoded_rows) = if tiled {
        if tags
            .iter()
            .any(|tag| matches!(tag.id, ROWS_PER_STRIP | STRIP_OFFSETS | STRIP_COUNTS))
        {
            return Err(Error::Unsupported("mixed strip and tile tags"));
        }
        let tile_width = number(TILE_WIDTH, 0);
        let tile_height = number(TILE_HEIGHT, 0);
        if tile_width == 0 || tile_height == 0 || tile_width % 16 != 0 || tile_height % 16 != 0 {
            return Err(Error::Unsupported("tile dimensions"));
        }
        let rows = width
            .div_ceil(tile_width)
            .checked_mul(height.div_ceil(tile_height))
            .and_then(|count| count.checked_mul(tile_height))
            .ok_or(Error::Unsupported("oversized tile raster"))?;
        (tile_width, tile_height, rows)
    } else {
        let rows = number(ROWS_PER_STRIP, height).min(height);
        if rows == 0 {
            return Err(Error::Invalid("rows per strip"));
        }
        (width, rows, height)
    };
    let row_bytes = block_width
        .checked_mul(pixel_bytes)
        .ok_or(Error::Unsupported("raster size"))?;
    let decoded_bytes = row_bytes
        .checked_mul(decoded_rows)
        .filter(|&size| size <= MAX_RASTER_BYTES)
        .ok_or(Error::Unsupported("raster exceeds 128 MiB"))?;
    Ok(Layout {
        row_bytes,
        rows_per_block,
        decoded_bytes,
        tiled,
    })
}

#[derive(Clone, Copy)]
enum Directory {
    Image,
    Exif,
}

fn read_directory<'a>(
    source: &'a [u8],
    start: usize,
    endian: Endian,
    directory: Directory,
    ranges: &mut Vec<Range<usize>>,
) -> Result<(Vec<Tag<'a>>, usize), Error> {
    if start < 8 {
        return Err(Error::Invalid("directory offset"));
    }
    let count = usize::from(endian.u16(span(source, start, 2)?));
    let block = span(source, start, 2 + count * 12 + 4)?;
    let entries_end = block.len() - 4;
    let next = endian.u32(&block[entries_end..]) as usize;
    if next != 0 && matches!(directory, Directory::Exif) {
        return Err(Error::Unsupported("linked EXIF directories"));
    }
    ranges.push(start..start + block.len());
    let mut tags = Vec::new();
    for field in block[2..entries_end].chunks_exact(12) {
        let id = endian.u16(field);
        let kind = endian.u16(&field[2..]);
        let count = endian.u32(&field[4..]) as usize;
        let size = field_size(directory, id, kind, count)?;
        if tags
            .last()
            .is_some_and(|previous: &Tag<'_>| previous.id >= id)
        {
            return Err(Error::Invalid("unordered or duplicate directory tags"));
        }
        let data = if size <= 4 {
            &field[8..8 + size]
        } else {
            let offset = endian.u32(&field[8..]) as usize;
            let data = span(source, offset, size)?;
            ranges.push(offset..offset + size);
            data
        };
        tags.push(Tag {
            id,
            kind,
            count,
            data,
        });
    }
    Ok((tags, next))
}

fn write_directory(
    output: &mut Vec<u8>,
    tags: &[Tag<'_>],
    endian: Endian,
    base: usize,
    limit: usize,
) -> Option<u32> {
    let mut directory = Vec::new();
    directory.extend(endian.short(tags.len() as u16));
    for tag in tags {
        directory.extend(endian.short(tag.id));
        directory.extend(endian.short(tag.kind));
        directory.extend(endian.long(tag.count as u32));
        if tag.data.len() <= 4 {
            let mut inline = [0; 4];
            inline[..tag.data.len()].copy_from_slice(tag.data);
            directory.extend(inline);
        } else {
            if output.len() + tag.data.len() >= limit {
                return None;
            }
            directory.extend(endian.long((base + output.len()) as u32));
            append_aligned(output, tag.data);
        }
    }
    directory.extend(endian.long(0));
    if output.len() + directory.len() >= limit {
        return None;
    }
    let offset = (base + output.len()) as u32;
    output.extend(directory);
    Some(offset)
}

fn uniform_channel_tag(tag: Option<&Tag<'_>>, endian: Endian, channels: usize, value: u32) -> bool {
    tag.is_none_or(|tag| {
        tag.count == channels
            && tag
                .ints(endian)
                .is_some_and(|mut values| values.all(|v| v == value))
    })
}

fn span(bytes: &[u8], offset: usize, size: usize) -> Result<&[u8], Error> {
    offset
        .checked_add(size)
        .and_then(|end| bytes.get(offset..end))
        .ok_or(Error::Invalid("offset outside the file"))
}

fn field_size(directory: Directory, id: u16, kind: u16, count: usize) -> Result<usize, Error> {
    let allowed = match directory {
        Directory::Image => image_field(id, kind, count)?,
        Directory::Exif => exif_field(id, kind, count)?,
    };
    if !allowed || count == 0 {
        return Err(Error::Invalid("field type or count"));
    }
    let width = match kind {
        SHORT => 2,
        LONG => 4,
        RATIONAL => 8,
        _ => 1,
    };
    count.checked_mul(width).ok_or(Error::Invalid("field size"))
}

fn image_field(id: u16, kind: u16, count: usize) -> Result<bool, Error> {
    Ok(match id {
        WIDTH | HEIGHT | ROWS_PER_STRIP | TILE_WIDTH | TILE_HEIGHT => {
            matches!(kind, SHORT | LONG) && count == 1
        }
        COMPRESSION | PHOTOMETRIC | FILL_ORDER | 274 | SAMPLES | PLANAR | 296 | PREDICTOR => {
            kind == SHORT && count == 1
        }
        STRIP_OFFSETS | STRIP_COUNTS | TILE_OFFSETS | TILE_COUNTS => {
            matches!(kind, SHORT | LONG) && count <= MAX_BLOCKS
        }
        BITS | EXTRA_SAMPLES | SAMPLE_FORMAT | 280 | 281 => kind == SHORT && count <= 4,
        254 | EXIF_IFD => kind == LONG && count == 1,
        255 => kind == SHORT && count == 1,
        297 => kind == SHORT && count == 2,
        269..=272 | 285 | 305 | 306 | 315 | 316 | 33432 => kind == ASCII,
        282 | 283 | 286 | 287 => kind == RATIONAL && count == 1,
        318 => kind == RATIONAL && count == 2,
        319 => kind == RATIONAL && count == 6,
        700 => kind == BYTE,
        34675 => kind == UNDEFINED,
        _ => {
            return Err(Error::Unsupported(
                "private, auxiliary, or unrecognized tag",
            ))
        }
    })
}

fn exif_field(id: u16, kind: u16, count: usize) -> Result<bool, Error> {
    Ok(match id {
        // Only fields whose payloads contain no offsets into this or another directory.
        0x829a | 0x829d | 0x920a => kind == RATIONAL && count == 1,
        0x8822 | 0x9207..=0x9209 | 0xa001 => kind == SHORT && count == 1,
        0x8827 => kind == SHORT,
        0x9000 | 0xa000 => kind == UNDEFINED && count == 4,
        0x9003 | 0x9004 | 0x9010..=0x9012 | 0x9290..=0x9292 => kind == ASCII,
        0xa002 | 0xa003 => matches!(kind, SHORT | LONG) && count == 1,
        _ => return Err(Error::Unsupported("EXIF tag outside the supported subset")),
    })
}

fn check_ranges(source: &[u8], ranges: &mut [Range<usize>]) -> Result<(), Error> {
    ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let mut end = 0;
    for range in ranges {
        if range.start < end {
            return Err(Error::Invalid("overlapping data ranges"));
        }
        if source[end..range.start].iter().any(|&byte| byte != 0) {
            return Err(Error::Unsupported("data outside referenced ranges"));
        }
        end = range.end;
    }
    if source[end..].iter().any(|&byte| byte != 0) {
        return Err(Error::Unsupported("data after the last referenced range"));
    }
    Ok(())
}

fn append_aligned(output: &mut Vec<u8>, bytes: &[u8]) {
    output.extend_from_slice(bytes);
    if output.len() % 2 != 0 {
        output.push(0);
    }
}

fn decode_packbits(mut input: &[u8], size: usize) -> Result<Vec<u8>, Error> {
    let mut output = Vec::with_capacity(size);
    let invalid = Error::Invalid("PackBits block");
    while let Some((&control, tail)) = input.split_first() {
        input = tail;
        match control {
            0..=127 => {
                let count = usize::from(control) + 1;
                if count > size - output.len() || count > input.len() {
                    return Err(invalid);
                }
                output.extend_from_slice(&input[..count]);
                input = &input[count..];
            }
            128 => {}
            _ => {
                let count = 257 - usize::from(control);
                if count > size - output.len() {
                    return Err(invalid);
                }
                let (&byte, tail) = input
                    .split_first()
                    .ok_or(Error::Invalid("short PackBits run"))?;
                output.resize(output.len() + count, byte);
                input = tail;
            }
        }
    }
    if output.len() != size {
        return Err(invalid);
    }
    Ok(output)
}

mod lzw;
#[cfg(test)]
mod tests;
