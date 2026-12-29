//! File-level PNG reading and rewriting while retaining the source sample representation.

use super::{
    deflate, encode_rows_with_chunks, encode_with_chunks, filter, inflate, Pixels, Raster,
};
use std::fmt;

#[cfg(feature = "apng-native")]
mod animation;
#[cfg(feature = "apng-native")]
pub use animation::{recompress_apng, recompress_apng_outcome, ApngOutcome};

pub(crate) const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// Resource limits for decompressed scanlines and expanded palette-search input.
#[derive(Clone, Copy)]
pub struct ReadLimits {
    pub max_decoded_bytes: usize,
    pub max_pixels: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            max_decoded_bytes: 256 << 20,
            max_pixels: 32 << 20,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PngError {
    Invalid(&'static str),
    Unsupported(&'static str),
    ResourceLimit,
    Encode(super::EncodeError),
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid PNG: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported PNG: {reason}"),
            Self::ResourceLimit => f.write_str("PNG exceeds the decoded image limit"),
            Self::Encode(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PngError {}

#[derive(Clone, Copy)]
struct Chunk<'a> {
    kind: [u8; 4],
    data: &'a [u8],
    encoded: &'a [u8],
}

#[derive(Clone, Copy)]
struct Header {
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
    interlaced: bool,
}

impl Header {
    fn parse(data: &[u8]) -> Result<Self, PngError> {
        if data.len() != 13 {
            return Err(PngError::Invalid("IHDR length"));
        }
        let width = u32::from_be_bytes(data[..4].try_into().unwrap());
        let height = u32::from_be_bytes(data[4..8].try_into().unwrap());
        let (depth, color) = (data[8], data[9]);
        let valid_depth = match color {
            0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
            3 => matches!(depth, 1 | 2 | 4 | 8),
            2 | 4 | 6 => matches!(depth, 8 | 16),
            _ => false,
        };
        if width == 0
            || height == 0
            || width > i32::MAX as u32
            || height > i32::MAX as u32
            || !valid_depth
            || data[10] != 0
            || data[11] != 0
            || data[12] > 1
        {
            return Err(PngError::Invalid("IHDR fields"));
        }
        Ok(Self {
            width,
            height,
            depth,
            color,
            interlaced: data[12] == 1,
        })
    }

    fn channels(self) -> usize {
        match self.color {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            _ => unreachable!(),
        }
    }

    fn passes(self) -> Result<Vec<Pass>, PngError> {
        let width = self.width as usize;
        let height = self.height as usize;
        let geometry: &[_] = if self.interlaced {
            &ADAM7
        } else {
            &[(0, 0, 1, 1)]
        };
        let mut offset = 0usize;
        let mut passes = Vec::with_capacity(geometry.len());
        for &(x, y, dx, dy) in geometry {
            let columns = width.saturating_sub(x).div_ceil(dx);
            let rows = height.saturating_sub(y).div_ceil(dy);
            if columns == 0 || rows == 0 {
                continue;
            }
            let bytes = columns
                .checked_mul(self.channels() * usize::from(self.depth))
                .ok_or(PngError::ResourceLimit)?
                .div_ceil(8);
            let len = (bytes + 1)
                .checked_mul(rows)
                .ok_or(PngError::ResourceLimit)?;
            let end = offset.checked_add(len).ok_or(PngError::ResourceLimit)?;
            passes.push(Pass {
                x,
                y,
                dx,
                dy,
                columns,
                bytes,
                start: offset,
                end,
            });
            offset = end;
        }
        Ok(passes)
    }
}

struct Pass {
    x: usize,
    y: usize,
    dx: usize,
    dy: usize,
    columns: usize,
    bytes: usize,
    start: usize,
    end: usize,
}

/// A validated static PNG. All original ancillary chunks remain borrowed from the input.
pub struct Png<'a> {
    input: &'a [u8],
    header: Header,
    chunks: Vec<Chunk<'a>>,
    idat_bytes: usize,
    passes: Vec<Pass>,
    filtered: Vec<u8>,
    unfiltered: Vec<u8>,
    palette: Vec<[u8; 4]>,
    transparent: Option<[u16; 3]>,
}

/// Exact palette and unpacked indices in display order, including pixels from Adam7 passes.
pub struct Indexed<'a> {
    pub palette: &'a [[u8; 4]],
    pub indices: Vec<u8>,
}

impl<'a> Png<'a> {
    /// Reads standard static PNG color types, including packed samples, 16-bit, and Adam7.
    pub fn read(input: &'a [u8], limits: ReadLimits) -> Result<Self, PngError> {
        let chunks = read_chunks(input)?;
        let header = Header::parse(chunks[0].data)?;
        let pixel_count = (header.width as usize)
            .checked_mul(header.height as usize)
            .ok_or(PngError::ResourceLimit)?;
        if pixel_count > limits.max_pixels || pixel_count > isize::MAX as usize / 8 {
            return Err(PngError::ResourceLimit);
        }

        let mut palette = Vec::new();
        let mut transparent = None;
        let mut compressed = Vec::new();
        let mut saw_data = false;
        let mut after_data = false;
        let mut saw_transparency = false;
        for chunk in &chunks[1..] {
            if saw_data && &chunk.kind != b"IDAT" {
                after_data = true;
            }
            match &chunk.kind {
                b"IHDR" => return Err(PngError::Invalid("duplicate IHDR")),
                b"acTL" | b"fcTL" | b"fdAT" => return Err(PngError::Unsupported("animation")),
                b"PLTE" => {
                    let count = chunk.data.len() / 3;
                    if saw_data
                        || !palette.is_empty()
                        || saw_transparency
                        || matches!(header.color, 0 | 4)
                        || count == 0
                        || count > 256
                        || chunk.data.len() % 3 != 0
                        || (header.color == 3 && count > 1 << header.depth)
                    {
                        return Err(PngError::Invalid("PLTE fields or order"));
                    }
                    palette.extend(chunk.data.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]));
                }
                b"tRNS" => {
                    if saw_data || saw_transparency {
                        return Err(PngError::Invalid("tRNS order"));
                    }
                    saw_transparency = true;
                    let data = chunk.data;
                    let sample = |at: usize| u16::from_be_bytes([data[at], data[at + 1]]);
                    match header.color {
                        0 if data.len() == 2 => transparent = Some([sample(0); 3]),
                        2 if data.len() == 6 => {
                            transparent = Some([sample(0), sample(2), sample(4)])
                        }
                        3 if !data.is_empty() && data.len() <= palette.len() => {
                            for (color, alpha) in palette.iter_mut().zip(data) {
                                color[3] = *alpha;
                            }
                        }
                        _ => return Err(PngError::Invalid("tRNS fields")),
                    }
                    let max = u16::MAX >> (16 - header.depth);
                    if transparent.is_some_and(|color| color.iter().any(|&v| v > max)) {
                        return Err(PngError::Invalid("tRNS sample exceeds depth"));
                    }
                }
                b"IDAT" => {
                    if after_data || (header.color == 3 && palette.is_empty()) {
                        return Err(PngError::Invalid("IDAT order"));
                    }
                    saw_data = true;
                    compressed.extend_from_slice(chunk.data);
                }
                b"IEND" => {}
                _ if chunk.kind[0].is_ascii_uppercase() => {
                    return Err(PngError::Unsupported("unknown critical chunk"));
                }
                _ => {}
            }
        }
        if !saw_data {
            return Err(PngError::Invalid("missing IDAT"));
        }
        let passes = header.passes()?;
        let decoded_bytes = passes.last().expect("nonempty image").end;
        if decoded_bytes > limits.max_decoded_bytes || decoded_bytes > isize::MAX as usize {
            return Err(PngError::ResourceLimit);
        }
        let filtered = inflate::decompress(&compressed, decoded_bytes)
            .map_err(|_| PngError::Invalid("IDAT zlib stream"))?;
        let mut unfiltered = filtered.clone();
        let stride = (header.channels() * usize::from(header.depth)).div_ceil(8);
        for pass in &passes {
            unfilter(&mut unfiltered[pass.start..pass.end], pass.bytes, stride)?;
            if header.color == 3 {
                for row in unfiltered[pass.start..pass.end].chunks_exact(pass.bytes + 1) {
                    if (0..pass.columns)
                        .any(|x| usize::from(sample(&row[1..], x, header.depth)) >= palette.len())
                    {
                        return Err(PngError::Invalid("palette index exceeds PLTE"));
                    }
                }
            }
        }
        Ok(Self {
            input,
            header,
            chunks,
            idat_bytes: compressed.len(),
            passes,
            filtered,
            unfiltered,
            palette,
            transparent,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.header.width, self.header.height)
    }

    pub fn bit_depth(&self) -> u8 {
        self.header.depth
    }

    /// Whether an sRGB8 encoder can carry the decoded samples without losing precision,
    /// color interpretation, orientation, or an animation.
    pub fn can_convert_to_srgb8(&self) -> bool {
        let srgb = self.chunks.iter().any(|chunk| &chunk.kind == b"sRGB");
        self.header.depth <= 8
            && !self.chunks.iter().any(|chunk| match &chunk.kind {
                b"iCCP" | b"cICP" | b"sBIT" | b"eXIf" | b"acTL" => true,
                b"gAMA" | b"cHRM" => !srgb,
                _ => false,
            })
    }

    pub fn indexed(&self) -> Option<Indexed<'_>> {
        (self.header.color == 3).then(|| Indexed {
            palette: &self.palette,
            indices: self.map_pixels(|row, x| sample(row, x, self.header.depth) as u8),
        })
    }

    /// Writes a candidate supplied by a palette search and carries eligible source metadata.
    /// Palette entries and index values are emitted as supplied. The caller judges fidelity.
    pub fn encode_indexed(&self, palette: &[[u8; 4]], indices: &[u8]) -> Result<Vec<u8>, PngError> {
        self.encode_with_metadata(Pixels::Indexed { indices, palette }, false)
    }

    /// Encodes bounded four-bit palette rows with additional scanline-aligned DEFLATE matches.
    pub fn encode_indexed_scanlines(
        &self,
        palette: &[[u8; 4]],
        indices: &[u8],
    ) -> Result<Vec<u8>, PngError> {
        // Keep total rows within `deflate::archive::GROUP_BYTES` (3 * 65_535 = 196_605) so
        // `log_costs()` never indexes out of bounds on low-match 4-bit indexed images.
        const MAX_INDEXED_SCANLINE_BYTES: usize = 3 * 65_535;
        let line = (self.header.width as usize).div_ceil(2) + 1;
        let rows = line.checked_mul(self.header.height as usize);
        if !(5..=16).contains(&palette.len())
            || self.header.interlaced
            || line > 32_768 / 3
            || !rows.is_some_and(|size| (64 * 1024..=MAX_INDEXED_SCANLINE_BYTES).contains(&size))
        {
            return Err(PngError::Unsupported("bounded four-bit indexed scanlines"));
        }
        self.encode_with_metadata(Pixels::Indexed { indices, palette }, true)
    }

    fn encode_with_metadata(
        &self,
        pixels: Pixels<'_>,
        scanlines: bool,
    ) -> Result<Vec<u8>, PngError> {
        if !self.allows_indexed_rewrite() {
            return Err(PngError::Unsupported(
                "indexed rewrite for source samples or metadata",
            ));
        }
        let mut chunks = self.chunks.iter().skip(1);
        let before: Vec<_> = chunks
            .by_ref()
            .take_while(|chunk| &chunk.kind != b"IDAT")
            .filter(|chunk| chunk.kind[0].is_ascii_lowercase() && &chunk.kind != b"tRNS")
            .map(|chunk| chunk.encoded)
            .collect();
        let after = chunks
            .filter(|chunk| chunk.kind[0].is_ascii_lowercase())
            .map(|chunk| chunk.encoded);
        let raster = Raster {
            width: self.header.width,
            height: self.header.height,
            pixels,
        };
        let encoded = if scanlines {
            encode_rows_with_chunks(
                raster,
                before.into_iter(),
                after,
                |samples, row_bytes, _, len| {
                    let rows = filter::plain(samples, row_bytes, len);
                    deflate::indexed_scanlines_zlib(&rows, row_bytes + 1)
                },
            )
        } else {
            encode_with_chunks(raster, before.into_iter(), after, false)
        };
        encoded.map_err(PngError::Encode)
    }

    /// Recompresses the IDAT sequence, preserving the sample representation and every other chunk.
    /// Returns None when no smaller stream can be written without invalidating metadata.
    pub fn recompress(&self) -> Option<Vec<u8>> {
        self.recompress_with_filters(false)
    }

    /// Recompresses the original row filters and, when different, filter None.
    /// Keeps the palette, indices and all non-IDAT chunks byte-for-byte.
    pub fn recompress_indexed(&self, effort: crate::DeflateEffort) -> Option<Vec<u8>> {
        if self.header.color != 3 || self.blocks_critical_edit() {
            return None;
        }
        let mut unfiltered = self.unfiltered.clone();
        for pass in &self.passes {
            for row in unfiltered[pass.start..pass.end].chunks_exact_mut(pass.bytes + 1) {
                row[0] = 0;
            }
        }
        let (mut best, best_rows) = if unfiltered != self.filtered {
            #[cfg(feature = "parallel")]
            let (orig, plain) = rayon::join(
                || deflate::indexed_zlib(&self.filtered, effort),
                || deflate::indexed_zlib(&unfiltered, effort),
            );
            #[cfg(not(feature = "parallel"))]
            let (orig, plain) = (
                deflate::indexed_zlib(&self.filtered, effort),
                deflate::indexed_zlib(&unfiltered, effort),
            );
            if plain.len() < orig.len() {
                (plain, unfiltered.as_slice())
            } else {
                (orig, self.filtered.as_slice())
            }
        } else {
            (
                deflate::indexed_zlib(&self.filtered, effort),
                self.filtered.as_slice(),
            )
        };
        // Flat graphics often repeat the same few scanlines. A single tree
        // can model that long run without adding another block header.
        if effort == crate::DeflateEffort::Smart
            && self.palette.len() <= 8
            && best_rows.len() <= 128 * 1024
            && best.len() <= best_rows.len() / 64
        {
            let single_tree = deflate::indexed_single_tree_zlib(best_rows);
            if single_tree.len() < best.len() {
                best = single_tree;
            }
        }
        if inflate::decompress(&best, best_rows.len()).ok()? != best_rows {
            return None;
        }
        self.replace_idat(&best)
    }

    /// Rewrites IDAT with a zlib stream of the original filtered rows.
    /// Retains all other chunks and checks the new stream against the original rows.
    pub fn recompress_idat_using(
        &self,
        compress: impl FnOnce(&[u8]) -> Option<Vec<u8>>,
    ) -> Option<Vec<u8>> {
        if self.blocks_critical_edit() {
            return None;
        }
        let encoded = compress(&self.filtered)?;
        let output = self.replace_idat(&encoded)?;
        let decoded = inflate::decompress(&encoded, self.filtered.len()).ok()?;
        (decoded == self.filtered).then_some(output)
    }

    pub(super) fn recompress_with_filters(&self, search_filters: bool) -> Option<Vec<u8>> {
        if self.blocks_critical_edit() {
            return None;
        }
        let encoded = recompress_scanlines(
            self.header,
            &self.passes,
            &self.filtered,
            &self.unfiltered,
            search_filters,
        );
        let output = self.replace_idat(&encoded)?;
        // The rows may carry other filters now, so the samples they reconstruct are compared.
        let mut decoded = inflate::decompress(&encoded, self.filtered.len()).ok()?;
        if decoded.len() != self.filtered.len() {
            return None;
        }
        let stride = (self.header.channels() * usize::from(self.header.depth)).div_ceil(8);
        for pass in &self.passes {
            unfilter(&mut decoded[pass.start..pass.end], pass.bytes, stride).ok()?;
            let same = decoded[pass.start..pass.end]
                .chunks_exact(pass.bytes + 1)
                .zip(self.unfiltered[pass.start..pass.end].chunks_exact(pass.bytes + 1))
                .all(|(after, before)| after[1..] == before[1..]);
            if !same {
                return None;
            }
        }
        Some(output)
    }

    fn replace_idat(&self, encoded: &[u8]) -> Option<Vec<u8>> {
        let original_wire_bytes: usize = self
            .chunks
            .iter()
            .filter(|c| &c.kind == b"IDAT")
            .map(|c| c.encoded.len())
            .sum();
        if encoded.len() + encoded.len().div_ceil(super::IDAT_CHUNK_SIZE) * 12 >= original_wire_bytes {
            return None;
        }
        let mut output = Vec::with_capacity(self.input.len() - self.idat_bytes + encoded.len());
        output.extend_from_slice(SIGNATURE);
        let mut wrote_data = false;
        for chunk in &self.chunks {
            if &chunk.kind == b"IDAT" {
                if !wrote_data {
                    super::write_idat(&mut output, encoded);
                    wrote_data = true;
                }
            } else {
                output.extend_from_slice(chunk.encoded);
            }
        }
        Some(output)
    }

    /// Checks the original sample layout and byte-for-byte equality of every non-IDAT chunk.
    pub fn same_samples_and_chunks(&self, other: &Png<'_>) -> bool {
        let non_data = |chunk: &&Chunk<'_>| &chunk.kind != b"IDAT";
        let same_chunks = self.chunks.iter().filter(non_data).map(|chunk| chunk.encoded).eq(
            other.chunks.iter().filter(non_data).map(|chunk| chunk.encoded),
        );
        same_chunks && self.passes.iter().all(|pass| {
            self.unfiltered[pass.start..pass.end]
                .chunks_exact(pass.bytes + 1)
                .zip(other.unfiltered[pass.start..pass.end].chunks_exact(pass.bytes + 1))
                .all(|(before, after)| before[1..] == after[1..])
        })
    }

    /// Expands exact native samples to 16-bit RGBA in display order. Low-depth samples
    /// are replicated over the full 16-bit range. Color profiles are retained as chunks.
    pub fn rgba16(&self) -> Vec<[u16; 4]> {
        self.map_rgba(|pixel| pixel)
    }

    /// Expands samples to 8-bit RGBA in display order, using the most significant bits.
    pub fn rgba8(&self) -> Vec<[u8; 4]> {
        self.map_rgba(|pixel| pixel.map(|value| (value >> 8) as u8))
    }

    fn map_rgba<T: Copy + Default>(&self, convert: impl Fn([u16; 4]) -> T) -> Vec<T> {
        let channels = self.header.channels();
        self.map_pixels(|row, x| {
            let sample_at = |channel| sample(row, x * channels + channel, self.header.depth);
            let pixel = if self.header.color == 3 {
                self.palette[usize::from(sample_at(0))].map(|v| u16::from(v) * 257)
            } else {
                let first = sample_at(0);
                let rgb = if matches!(self.header.color, 0 | 4) {
                    [first; 3]
                } else {
                    [first, sample_at(1), sample_at(2)]
                };
                let alpha = match self.header.color {
                    4 | 6 => expand(sample_at(channels - 1), self.header.depth),
                    _ if self.transparent == Some(rgb) => 0,
                    _ => u16::MAX,
                };
                let [r, g, b] = rgb.map(|s| expand(s, self.header.depth));
                [r, g, b, alpha]
            };
            convert(pixel)
        })
    }

    fn map_pixels<T: Copy + Default>(&self, convert: impl Fn(&[u8], usize) -> T) -> Vec<T> {
        let width = self.header.width as usize;
        let mut pixels = vec![T::default(); width * self.header.height as usize];
        for pass in &self.passes {
            for (y, row) in self.unfiltered[pass.start..pass.end]
                .chunks_exact(pass.bytes + 1)
                .enumerate()
            {
                let line = (pass.y + y * pass.dy) * width;
                for x in 0..pass.columns {
                    pixels[line + pass.x + x * pass.dx] = convert(&row[1..], x);
                }
            }
        }
        pixels
    }

    /// Whether changing the palette or sample representation can preserve the source metadata.
    pub fn allows_indexed_rewrite(&self) -> bool {
        self.header.depth != 16
            && !self.blocks_critical_edit()
            && !self.chunks.iter().any(|chunk| {
                matches!(&chunk.kind, b"bKGD" | b"hIST" | b"sBIT" | b"sPLT" | b"pCAL")
                    || (&chunk.kind == b"iCCP" && matches!(self.header.color, 0 | 4))
            })
    }

    fn blocks_critical_edit(&self) -> bool {
        self.chunks.iter().any(|chunk| blocks_critical_edit(&chunk.kind))
    }
}

fn build_adaptive_scanlines(
    header: Header,
    passes: &[Pass],
    filtered_len: usize,
    unfiltered: &[u8],
    search_filters: bool,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let mut adaptive = Vec::with_capacity(filtered_len);
    let mut schedule = None;
    let stride = (header.channels() * usize::from(header.depth)).div_ceil(8);
    for pass in passes {
        let mut samples = Vec::with_capacity(pass.end - pass.start);
        for row in unfiltered[pass.start..pass.end].chunks_exact(pass.bytes + 1) {
            samples.extend_from_slice(&row[1..]);
        }
        let baseline = filter::adaptive(&samples, pass.bytes, stride, pass.end - pass.start).0;
        if search_filters && passes.len() == 1 {
            schedule = filter::block_schedule(&samples, pass.bytes, stride, &baseline);
        }
        adaptive.extend_from_slice(&baseline);
    }
    (adaptive, schedule)
}

fn recompress_scanlines(
    header: Header,
    passes: &[Pass],
    filtered: &[u8],
    unfiltered: &[u8],
    search_filters: bool,
) -> Vec<u8> {
    #[cfg(feature = "parallel")]
    let (mut best, (adaptive, schedule)) = rayon::join(
        || deflate::compress(filtered),
        || build_adaptive_scanlines(header, passes, filtered.len(), unfiltered, search_filters),
    );
    #[cfg(not(feature = "parallel"))]
    let (mut best, (adaptive, schedule)) = (
        deflate::compress(filtered),
        build_adaptive_scanlines(header, passes, filtered.len(), unfiltered, search_filters),
    );

    let compress_adaptive = adaptive != filtered;
    match (schedule, compress_adaptive) {
        (Some(sched), true) => {
            #[cfg(feature = "parallel")]
            let (sched_bytes, adap_bytes) =
                rayon::join(|| deflate::compress(&sched), || deflate::compress(&adaptive));
            #[cfg(not(feature = "parallel"))]
            let (sched_bytes, adap_bytes) =
                (deflate::compress(&sched), deflate::compress(&adaptive));
            if sched_bytes.len() < best.len() {
                best = sched_bytes;
            }
            if adap_bytes.len() < best.len() {
                best = adap_bytes;
            }
        }
        (Some(sched), false) => {
            let sched_bytes = deflate::compress(&sched);
            if sched_bytes.len() < best.len() {
                best = sched_bytes;
            }
        }
        (None, true) => {
            let adap_bytes = deflate::compress(&adaptive);
            if adap_bytes.len() < best.len() {
                best = adap_bytes;
            }
        }
        (None, false) => {}
    }
    best
}

fn blocks_critical_edit(kind: &[u8; 4]) -> bool {
    matches!(kind, b"caBX" | b"dSIG")
        || (kind[0].is_ascii_lowercase() && kind[3].is_ascii_uppercase() && !known_unsafe_ancillary(kind))
}

fn known_unsafe_ancillary(kind: &[u8; 4]) -> bool {
    matches!(
        kind,
        b"tRNS"
            | b"cHRM"
            | b"gAMA"
            | b"iCCP"
            | b"sBIT"
            | b"sRGB"
            | b"cICP"
            | b"mDCV"
            | b"cLLI"
            | b"bKGD"
            | b"hIST"
            | b"sPLT"
            | b"pCAL"
            | b"sCAL"
            | b"oFFs"
            | b"sTER"
            | b"tIME"
    )
}

fn read_chunks(input: &[u8]) -> Result<Vec<Chunk<'_>>, PngError> {
    let mut remaining = input
        .strip_prefix(SIGNATURE)
        .ok_or(PngError::Invalid("signature"))?;
    let mut chunks = Vec::new();
    while let Some(header) = remaining.get(..8) {
        let length = u32::from_be_bytes(header[..4].try_into().unwrap());
        let kind: [u8; 4] = header[4..8].try_into().unwrap();
        if length > i32::MAX as u32
            || !kind.iter().all(u8::is_ascii_alphabetic)
            || kind[2].is_ascii_lowercase()
        {
            return Err(PngError::Invalid("chunk header"));
        }
        let length = length as usize;
        let encoded = remaining
            .get(..length + 12)
            .ok_or(PngError::Invalid("truncated chunk"))?;
        let data = &encoded[8..length + 8];
        let checksum = u32::from_be_bytes(encoded[length + 8..].try_into().unwrap());
        if super::chunk_crc(&kind, data) != checksum {
            return Err(PngError::Invalid("chunk CRC"));
        }
        if chunks.is_empty() && &kind != b"IHDR" {
            return Err(PngError::Invalid("IHDR must be first"));
        }
        chunks.push(Chunk {
            kind,
            data,
            encoded,
        });
        remaining = &remaining[encoded.len()..];
        if &kind == b"IEND" {
            if length != 0 || !remaining.is_empty() {
                return Err(PngError::Invalid("IEND length or trailing bytes"));
            }
            return Ok(chunks);
        }
    }
    Err(PngError::Invalid("missing IEND"))
}

fn unfilter(bytes: &mut [u8], row_bytes: usize, stride: usize) -> Result<(), PngError> {
    let zero = vec![0; row_bytes];
    let mut above = zero.as_slice();
    let first = stride.min(row_bytes);
    for row in bytes.chunks_exact_mut(row_bytes + 1) {
        let (&mut method, row) = row.split_first_mut().unwrap();
        match method {
            0 => {}
            1 => {
                for x in first..row_bytes {
                    row[x] = row[x].wrapping_add(row[x - stride]);
                }
            }
            2 => {
                for (dst, &up) in row.iter_mut().zip(above) {
                    *dst = dst.wrapping_add(up);
                }
            }
            3 => {
                for x in 0..first {
                    row[x] = row[x].wrapping_add(above[x] >> 1);
                }
                for x in first..row_bytes {
                    let pred = ((u16::from(row[x - stride]) + u16::from(above[x])) >> 1) as u8;
                    row[x] = row[x].wrapping_add(pred);
                }
            }
            4 => {
                // For x < stride, left == 0 and upper_left == 0, so paeth(0, up, 0) == up.
                for x in 0..first {
                    row[x] = row[x].wrapping_add(above[x]);
                }
                for x in first..row_bytes {
                    let pred = filter::paeth(row[x - stride], above[x], above[x - stride]);
                    row[x] = row[x].wrapping_add(pred);
                }
            }
            _ => return Err(PngError::Invalid("unknown row filter")),
        }
        above = row;
    }
    Ok(())
}

fn sample(row: &[u8], index: usize, depth: u8) -> u16 {
    match depth {
        16 => u16::from_be_bytes([row[2 * index], row[2 * index + 1]]),
        8 => u16::from(row[index]),
        _ => {
            let depth = usize::from(depth);
            let bit = index * depth;
            u16::from((row[bit / 8] >> (8 - depth - bit % 8)) & ((1 << depth) - 1))
        }
    }
}

fn expand(value: u16, depth: u8) -> u16 {
    value * (u16::MAX / (u16::MAX >> (16 - depth)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn external_bytes(input: &[u8]) -> Vec<u8> {
        let mut reader = png::Decoder::new(Cursor::new(input)).read_info().unwrap();
        let mut samples = vec![0; reader.output_buffer_size()];
        let frame = reader.next_frame(&mut samples).unwrap();
        reader.finish().unwrap();
        samples.truncate(frame.buffer_size());
        samples
    }

    fn make_png(
        header: [u8; 13],
        filtered: &[u8],
        before: &[([u8; 4], &[u8])],
        after: &[([u8; 4], &[u8])],
    ) -> Vec<u8> {
        let len = u16::try_from(filtered.len()).unwrap();
        let mut stored = vec![0x78, 0x01, 0x01];
        stored.extend_from_slice(&len.to_le_bytes());
        stored.extend_from_slice(&(!len).to_le_bytes());
        stored.extend_from_slice(filtered);
        let (a, b) = filtered.iter().fold((1u32, 0u32), |(a, b), byte| {
            let a = (a + u32::from(*byte)) % 65521;
            (a, (b + a) % 65521)
        });
        stored.extend_from_slice(&(b << 16 | a).to_be_bytes());
        let mut png = SIGNATURE.to_vec();
        super::super::write_chunk(&mut png, b"IHDR", &header);
        for (kind, data) in before {
            super::super::write_chunk(&mut png, kind, data);
        }
        let (first, second) = stored.split_at(8);
        super::super::write_chunk(&mut png, b"IDAT", first);
        super::super::write_chunk(&mut png, b"IDAT", second);
        for (kind, data) in after {
            super::super::write_chunk(&mut png, kind, data);
        }
        super::super::write_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn encodes_repeated_indexed_scanlines_with_transparency_and_odd_width() {
        const WIDTH: u32 = 513;
        const HEIGHT: u32 = 288;
        let row_bytes = (WIDTH as usize).div_ceil(2);
        let mut filtered = vec![0; (row_bytes + 1) * HEIGHT as usize];
        for (y, row) in filtered.chunks_exact_mut(row_bytes + 1).enumerate() {
            if y % 8 == 0 {
                let offset = y % 31;
                row[1 + offset..33 + offset].fill(0x12);
                row[33 + offset..65 + offset].fill(0x23);
            } else {
                row[0] = 2;
            }
        }
        let mut header = [0; 13];
        header[..4].copy_from_slice(&WIDTH.to_be_bytes());
        header[4..8].copy_from_slice(&HEIGHT.to_be_bytes());
        header[8..10].copy_from_slice(&[4, 3]);
        let mut original = SIGNATURE.to_vec();
        super::super::write_chunk(&mut original, b"IHDR", &header);
        super::super::write_chunk(
            &mut original,
            b"PLTE",
            &[0, 0, 0, 50, 80, 110, 150, 180, 210, 255, 255, 255, 3, 7, 13],
        );
        super::super::write_chunk(&mut original, b"tRNS", &[0, 128]);
        super::super::write_idat(&mut original, &deflate::stored_zlib(&filtered));
        super::super::write_chunk(&mut original, b"tEXt", b"Comment\0after IDAT");
        super::super::write_chunk(&mut original, b"IEND", &[]);

        let png = Png::read(&original, ReadLimits::default()).unwrap();
        let indexed = png.indexed().unwrap();
        let repacked = png
            .encode_indexed_scanlines(indexed.palette, &indexed.indices)
            .unwrap();
        let reloaded = Png::read(&repacked, ReadLimits::default()).unwrap();
        assert!(repacked.len() < original.len());
        assert!(png.same_samples_and_chunks(&reloaded));
        assert_eq!(external_bytes(&original), external_bytes(&repacked));
    }

    #[test]
    fn repacks_interlaced_indexed_rows_without_changing_samples_or_chunks() {
        let (width, height) = (33, 21);
        let mut filtered = Vec::new();
        for (x, y, dx, dy) in ADAM7 {
            let columns = (x..width).step_by(dx).count();
            for row in (y..height).step_by(dy) {
                filtered.push(2);
                let first = if row == y { 0x55 } else { 0 };
                filtered.resize(filtered.len() + columns.div_ceil(8), first);
            }
        }
        let original = make_png(
            [0, 0, 0, 33, 0, 0, 0, 21, 1, 3, 0, 0, 1],
            &filtered,
            &[
                (*b"PLTE", &[13, 35, 97, 233, 44, 91]),
                (*b"tRNS", &[0, 137]),
            ],
            &[(*b"tEXt", b"Comment\0after IDAT")],
        );
        let png = Png::read(&original, ReadLimits::default()).unwrap();
        let repacked = png.recompress_indexed(crate::DeflateEffort::Smart).unwrap();
        let reloaded = Png::read(&repacked, ReadLimits::default()).unwrap();
        assert!(repacked.len() < original.len());
        assert!(png.same_samples_and_chunks(&reloaded));
        assert_eq!(external_bytes(&original), external_bytes(&repacked));
    }

    #[test]
    fn preserves_adam7_sixteen_bit_samples_and_non_idat_chunks() {
        let pixel = |x: usize, y: usize| [x as u16 * 101, y as u16 * 7, 37, 0];
        let mut filtered = Vec::new();
        let (width, height) = (7, 9);
        for (x, y, dx, dy) in ADAM7 {
            for row in (y..height).step_by(dy) {
                if x < width {
                    filtered.push(0);
                    for col in (x..width).step_by(dx) {
                        filtered.extend(pixel(col, row).into_iter().flat_map(u16::to_be_bytes));
                    }
                }
            }
        }
        let png = make_png(
            [0, 0, 0, 7, 0, 0, 0, 9, 16, 6, 0, 0, 1],
            &filtered,
            &[
                (*b"pHYs", &[0, 0, 11, 19, 0, 0, 11, 19, 1]),
                (*b"vpAg", b"private"),
            ],
            &[
                (*b"tEXt", b"Description\0after IDAT"),
                (*b"tIME", &[0x07, 0xea, 1, 2, 3, 4, 5]),
            ],
        );
        let document = Png::read(&png, ReadLimits::default()).unwrap();
        let expanded = document.rgba16();
        let expected: Vec<_> = (0..height)
            .flat_map(|y| (0..width).map(move |x| pixel(x, y)))
            .collect();
        assert_eq!(expanded, expected);
        assert!(!document.allows_indexed_rewrite());
        let recompressed = document.recompress().unwrap();
        let non_idat = |bytes| {
            read_chunks(bytes)
                .unwrap()
                .into_iter()
                .filter(|chunk| &chunk.kind != b"IDAT")
                .map(|chunk| chunk.encoded.to_vec())
                .collect::<Vec<_>>()
        };
        assert_eq!(non_idat(&recompressed), non_idat(&png));
        let expected: Vec<_> = expected
            .into_iter()
            .flatten()
            .flat_map(u16::to_be_bytes)
            .collect();
        assert_eq!(external_bytes(&png), expected);
        assert_eq!(external_bytes(&recompressed), expected);
    }

    #[test]
    fn handles_packed_samples_and_transparent_color_keys() {
        let png = make_png(
            [0, 0, 0, 3, 0, 0, 0, 2, 2, 0, 0, 0, 0],
            &[0, 0b00_01_10_11, 1, 0b11_10_01_00],
            &[(*b"tRNS", &[0, 1]), (*b"gAMA", &[0, 0, 177, 143])],
            &[(*b"tEXt", b"Comment\0kept")],
        );
        let document = Png::read(&png, ReadLimits::default()).unwrap();
        let expected = [0, 85, 170, 255, 170, 85].map(|v| [v, v, v, if v == 85 { 0 } else { 255 }]);
        assert_eq!(document.rgba8(), expected);
        let output = document
            .encode_indexed(&expected[..4], &[0, 1, 2, 3, 2, 1])
            .unwrap();
        assert_eq!(
            Png::read(&output, ReadLimits::default()).unwrap().rgba8(),
            expected
        );
        assert_eq!(external_bytes(&output), [0x18, 0xe4]);
        let metadata: Vec<_> = read_chunks(&output)
            .unwrap()
            .into_iter()
            .filter(|chunk| matches!(&chunk.kind, b"gAMA" | b"tEXt"))
            .map(|chunk| chunk.kind)
            .collect();
        assert_eq!(metadata, [*b"gAMA", *b"tEXt"]);
    }

    #[test]
    fn reads_each_static_color_type_and_depth_from_an_independent_writer() {
        use png::{BitDepth, ColorType, Transformations};

        for (kind, depths) in [
            (ColorType::Grayscale, &[1, 2, 4, 8, 16][..]),
            (ColorType::Indexed, &[1, 2, 4, 8]),
            (ColorType::Rgb, &[8, 16]),
            (ColorType::GrayscaleAlpha, &[8, 16]),
            (ColorType::Rgba, &[8, 16]),
        ] {
            for &depth in depths {
                let mut input = Vec::new();
                let depth_enum = BitDepth::from_u8(depth).unwrap();
                let mut encoder = png::Encoder::new(&mut input, 7, 5);
                encoder.set_color(kind);
                encoder.set_depth(depth_enum);
                encoder.set_filter(png::FilterType::Paeth);
                if kind == ColorType::Indexed {
                    encoder.set_palette(vec![13, 35, 97, 233, 44, 91]);
                    encoder.set_trns(vec![0, 137]);
                }
                let bytes_per_row = (7 * kind.samples() * usize::from(depth)).div_ceil(8);
                let samples: Vec<_> = (0..bytes_per_row * 5)
                    .map(|at| {
                        if kind == ColorType::Indexed {
                            match depth {
                                1 => 0x55,
                                2 => 0x11,
                                4 => 0x01,
                                _ => (at % 2) as u8,
                            }
                        } else {
                            (at * 93 + 9) as u8
                        }
                    })
                    .collect();
                let mut writer = encoder.write_header().unwrap();
                writer.write_image_data(&samples).unwrap();
                writer.finish().unwrap();

                let mut decoder = png::Decoder::new(Cursor::new(&input));
                decoder.set_transformations(Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut output = vec![0; reader.output_buffer_size()];
                let frame = reader.next_frame(&mut output).unwrap();
                output.truncate(frame.buffer_size());
                let channels = frame.color_type.samples();
                let unpacked = if frame.bit_depth == BitDepth::Sixteen {
                    output
                        .chunks_exact(2)
                        .map(|p| u16::from_be_bytes([p[0], p[1]]))
                        .collect::<Vec<_>>()
                } else {
                    output.into_iter().map(|v| u16::from(v) * 257).collect()
                };
                let expected: Vec<_> = unpacked
                    .chunks_exact(channels)
                    .map(|p| match frame.color_type {
                        ColorType::Grayscale => [p[0], p[0], p[0], u16::MAX],
                        ColorType::GrayscaleAlpha => [p[0], p[0], p[0], p[1]],
                        ColorType::Rgb => [p[0], p[1], p[2], u16::MAX],
                        ColorType::Rgba => [p[0], p[1], p[2], p[3]],
                        ColorType::Indexed => unreachable!("EXPAND resolves palette indices"),
                    })
                    .collect();
                let actual = Png::read(&input, ReadLimits::default()).unwrap().rgba16();
                assert_eq!(actual, expected, "{kind:?} {depth}");
            }
        }
    }

    #[test]
    fn rejects_malformed_chunks_and_honors_edit_barriers() {
        let header = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
        let png = make_png(header, &[0, 0], &[(*b"vpAG", b"unsafe to copy")], &[]);
        let document = Png::read(&png, ReadLimits::default()).unwrap();
        assert!(document.recompress().is_none());
        assert!(!document.allows_indexed_rewrite());
        let mut corrupted = png.clone();
        corrupted[29] ^= 1;
        assert!(matches!(
            Png::read(&corrupted, ReadLimits::default()),
            Err(PngError::Invalid("chunk CRC"))
        ));
        assert!(matches!(
            Png::read(
                &png,
                ReadLimits {
                    max_pixels: 0,
                    ..ReadLimits::default()
                }
            ),
            Err(PngError::ResourceLimit)
        ));
        let animated = make_png(
            header,
            &[0, 0],
            &[(*b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0])],
            &[],
        );
        assert!(matches!(
            Png::read(&animated, ReadLimits::default()),
            Err(PngError::Unsupported("animation"))
        ));
    }
}
