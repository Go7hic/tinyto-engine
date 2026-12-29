//! Tinyto's native reader and encoder for static PNG.
//!
//! Samples are supplied in display row order and with straight alpha. The
//! encoder writes a non-interlaced PNG without ancillary color or application
//! metadata. It retains all supplied sample values, including RGB under zero
//! alpha.

#![deny(unsafe_code)]

pub mod deflate;
mod file;
mod filter;
pub mod inflate;
pub mod quantize;

pub use deflate::archive::Effort as DeflateEffort;

pub use file::{Indexed, Png, PngError, ReadLimits};
#[cfg(feature = "apng-native")]
pub use file::{recompress_apng, recompress_apng_outcome, ApngOutcome};

use std::fmt;

/// Borrowed, tightly packed rows in top-to-bottom order.
pub struct Raster<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: Pixels<'a>,
}

/// Each byte is one channel or palette index before PNG packing.
pub enum Pixels<'a> {
    Gray8(&'a [u8]),
    Rgb8(&'a [u8]),
    Rgba8(&'a [u8]),
    GrayAlpha16(&'a [u16]),
    Rgba16(&'a [u16]),
    Indexed {
        indices: &'a [u8],
        palette: &'a [[u8; 4]],
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum EncodeError {
    InvalidDimensions,
    SizeOverflow,
    SampleCount { expected: usize, actual: usize },
    InvalidPaletteSize(usize),
    InvalidIndex { position: usize, index: u8 },
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "PNG dimensions must be in 1..=2^31-1"),
            Self::SizeOverflow => write!(f, "PNG raster is too large for this platform"),
            Self::SampleCount { expected, actual } => {
                write!(f, "expected {expected} raster bytes, received {actual}")
            }
            Self::InvalidPaletteSize(size) => {
                write!(f, "PNG palette has {size} entries, expected 1..=256")
            }
            Self::InvalidIndex { position, index } => {
                write!(
                    f,
                    "palette index {index} at pixel {position} is out of range"
                )
            }
        }
    }
}

impl std::error::Error for EncodeError {}

/// Encodes the raster without changing its samples. Indexed rows are packed
/// at the smallest bit depth that holds the supplied palette.
pub fn encode_png(raster: Raster<'_>) -> Result<Vec<u8>, EncodeError> {
    encode_with_chunks(raster, std::iter::empty(), std::iter::empty(), false)
}

/// Encodes a raster with its physical pixel density in pixels per metre.
pub fn encode_png_with_density(raster: Raster<'_>, x: u32, y: u32) -> Result<Vec<u8>, EncodeError> {
    let mut density = [0; 9];
    density[..4].copy_from_slice(&x.to_be_bytes());
    density[4..8].copy_from_slice(&y.to_be_bytes());
    density[8] = 1;
    let mut chunk = Vec::with_capacity(21);
    write_chunk(&mut chunk, b"pHYs", &density);
    encode_with_chunks(
        raster,
        std::iter::once(chunk.as_slice()),
        std::iter::empty(),
        true,
    )
}

pub fn encode_bitmap_png(
    raster: Raster<'_>,
    density: Option<(u32, u32)>,
    srgb: bool,
    staging: bool,
) -> Result<Vec<u8>, EncodeError> {
    let indexed = matches!(raster.pixels, Pixels::Indexed { .. });
    let mut chunks = Vec::with_capacity(34);
    if srgb {
        write_chunk(&mut chunks, b"sRGB", &[0]);
    }
    if let Some((x, y)) = density {
        let mut phys = [0; 9];
        phys[..4].copy_from_slice(&x.to_be_bytes());
        phys[4..8].copy_from_slice(&y.to_be_bytes());
        phys[8] = 1;
        write_chunk(&mut chunks, b"pHYs", &phys);
    }
    encode_rows_with_chunks(
        raster,
        std::iter::once(chunks.as_slice()),
        std::iter::empty(),
        |samples, row_bytes, stride, len| {
            if staging {
                let mut rows = Vec::with_capacity(len);
                for row in samples.chunks_exact(row_bytes) {
                    rows.push(1);
                    rows.extend_from_slice(&row[..stride]);
                    rows.extend(row[stride..].iter().zip(row).map(|(&a, &b)| a.wrapping_sub(b)));
                }
                return deflate::stored_zlib(&rows);
            }
            let (adaptive, varied) = filter::adaptive(samples, row_bytes, stride, len);
            if indexed && varied {
                #[cfg(feature = "parallel")]
                let (stream, plain) = rayon::join(
                    || deflate::bmp_zlib(&adaptive),
                    || deflate::bmp_zlib(&filter::plain(samples, row_bytes, len)),
                );
                #[cfg(not(feature = "parallel"))]
                let (stream, plain) = (
                    deflate::bmp_zlib(&adaptive),
                    deflate::bmp_zlib(&filter::plain(samples, row_bytes, len)),
                );
                if plain.len() < stream.len() {
                    plain
                } else {
                    stream
                }
            } else {
                deflate::bmp_zlib(&adaptive)
            }
        },
    )
}

fn encode_with_chunks<'a>(
    raster: Raster<'_>,
    before_palette: impl Iterator<Item = &'a [u8]>,
    after_data: impl Iterator<Item = &'a [u8]>,
    search_filters: bool,
) -> Result<Vec<u8>, EncodeError> {
    encode_rows_with_chunks(raster, before_palette, after_data, |samples, row_bytes, stride, len| {
        let (mut baseline, varies) = filter::adaptive(samples, row_bytes, stride, len);
        let mut compressed = if varies {
            let plain = filter::plain(samples, row_bytes, len);
            #[cfg(feature = "parallel")]
            let (adap_bytes, plain_bytes) =
                rayon::join(|| deflate::compress(&baseline), || deflate::compress(&plain));
            #[cfg(not(feature = "parallel"))]
            let (adap_bytes, plain_bytes) =
                (deflate::compress(&baseline), deflate::compress(&plain));
            if plain_bytes.len() < adap_bytes.len() {
                baseline = plain;
                plain_bytes
            } else {
                adap_bytes
            }
        } else {
            deflate::compress(&baseline)
        };
        if search_filters {
            if let Some(schedule) = filter::block_schedule(samples, row_bytes, stride, &baseline) {
                let bytes = deflate::compress(&schedule);
                if bytes.len() < compressed.len() {
                    compressed = bytes;
                }
            }
        }
        compressed
    })
}

fn encode_rows_with_chunks<'a>(
    raster: Raster<'_>,
    before_palette: impl Iterator<Item = &'a [u8]>,
    after_data: impl Iterator<Item = &'a [u8]>,
    compress: impl FnOnce(&[u8], usize, usize, usize) -> Vec<u8>,
) -> Result<Vec<u8>, EncodeError> {
    let Raster {
        width,
        height,
        pixels,
    } = raster;
    if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(EncodeError::InvalidDimensions);
    }
    let rows = usize::try_from(height).map_err(|_| EncodeError::SizeOverflow)?;
    let columns = usize::try_from(width).map_err(|_| EncodeError::SizeOverflow)?;

    let packed;
    let (samples, palette, depth, color_type, row_bytes, filter_stride) = match pixels {
        Pixels::Indexed { indices, palette } => {
            let count = columns.checked_mul(rows).ok_or(EncodeError::SizeOverflow)?;
            check_len(indices, count)?;
            let depth = match palette.len() {
                1..=2 => 1,
                3..=4 => 2,
                5..=16 => 4,
                17..=256 => 8,
                size => return Err(EncodeError::InvalidPaletteSize(size)),
            };
            for (position, &index) in indices.iter().enumerate() {
                if usize::from(index) >= palette.len() {
                    return Err(EncodeError::InvalidIndex { position, index });
                }
            }
            let row_bytes = columns.div_ceil(8 / usize::from(depth));
            if depth == 8 {
                (indices, palette, depth, 3, row_bytes, 1)
            } else {
                let size = row_bytes
                    .checked_mul(rows)
                    .ok_or(EncodeError::SizeOverflow)?;
                packed = pack_indices(indices, size, columns, row_bytes, depth);
                (packed.as_slice(), palette, depth, 3, row_bytes, 1)
            }
        }
        Pixels::GrayAlpha16(values) | Pixels::Rgba16(values) => {
            let (color_type, channels) = if matches!(pixels, Pixels::GrayAlpha16(_)) {
                (4, 2)
            } else {
                (6, 4)
            };
            let row_values = columns.checked_mul(channels).ok_or(EncodeError::SizeOverflow)?;
            let expected = row_values.checked_mul(rows).ok_or(EncodeError::SizeOverflow)?;
            if values.len() != expected {
                return Err(EncodeError::SampleCount { expected, actual: values.len() });
            }
            let bytes = expected.checked_mul(2).ok_or(EncodeError::SizeOverflow)?;
            if bytes > isize::MAX as usize {
                return Err(EncodeError::SizeOverflow);
            }
            packed = values.iter().flat_map(|value| value.to_be_bytes()).collect();
            (packed.as_slice(), &[][..], 16, color_type, row_values * 2, channels * 2)
        }
        pixels => {
            let (samples, color_type, stride) = match pixels {
                Pixels::Gray8(samples) => (samples, 0, 1),
                Pixels::Rgb8(samples) => (samples, 2, 3),
                Pixels::Rgba8(samples) => (samples, 6, 4),
                Pixels::Indexed { .. } | Pixels::GrayAlpha16(_) | Pixels::Rgba16(_) => unreachable!(),
            };
            let row_bytes = columns
                .checked_mul(stride)
                .ok_or(EncodeError::SizeOverflow)?;
            check_len(
                samples,
                row_bytes
                    .checked_mul(rows)
                    .ok_or(EncodeError::SizeOverflow)?,
            )?;
            (samples, &[][..], 8, color_type, row_bytes, stride)
        }
    };

    let filtered_len = samples
        .len()
        .checked_add(rows)
        .ok_or(EncodeError::SizeOverflow)?;
    if filtered_len > isize::MAX as usize {
        return Err(EncodeError::SizeOverflow);
    }
    let compressed = compress(samples, row_bytes, filter_stride, filtered_len);

    let mut output = file::SIGNATURE.to_vec();
    let mut header = [0; 13];
    header[..4].copy_from_slice(&width.to_be_bytes());
    header[4..8].copy_from_slice(&height.to_be_bytes());
    header[8] = depth;
    header[9] = color_type;
    write_chunk(&mut output, b"IHDR", &header);
    for chunk in before_palette {
        output.extend_from_slice(chunk);
    }
    if !palette.is_empty() {
        let rgb: Vec<_> = palette
            .iter()
            .flat_map(|entry| entry[..3].iter().copied())
            .collect();
        write_chunk(&mut output, b"PLTE", &rgb);
        if let Some(last) = palette.iter().rposition(|entry| entry[3] != 255) {
            let alpha: Vec<_> = palette[..=last].iter().map(|entry| entry[3]).collect();
            write_chunk(&mut output, b"tRNS", &alpha);
        }
    }
    write_idat(&mut output, &compressed);
    for chunk in after_data {
        output.extend_from_slice(chunk);
    }
    write_chunk(&mut output, b"IEND", &[]);
    Ok(output)
}

fn check_len(samples: &[u8], expected: usize) -> Result<(), EncodeError> {
    if samples.len() == expected {
        Ok(())
    } else {
        Err(EncodeError::SampleCount {
            expected,
            actual: samples.len(),
        })
    }
}

fn pack_indices(indices: &[u8], size: usize, width: usize, row_bytes: usize, depth: u8) -> Vec<u8> {
    let mut packed = vec![0; size];
    let per_byte = 8 / usize::from(depth);
    for (row, output) in indices
        .chunks_exact(width)
        .zip(packed.chunks_exact_mut(row_bytes))
    {
        for (column, &index) in row.iter().enumerate() {
            let shift = (per_byte - 1 - column % per_byte) * usize::from(depth);
            output[column / per_byte] |= index << shift;
        }
    }
    packed
}

const IDAT_CHUNK_SIZE: usize = 1024 * 1024;

fn write_idat(output: &mut Vec<u8>, compressed: &[u8]) {
    for chunk in compressed.chunks(IDAT_CHUNK_SIZE) {
        write_chunk(output, b"IDAT", chunk);
    }
}

fn write_chunk(output: &mut Vec<u8>, name: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_be_bytes());
    output.extend_from_slice(name);
    output.extend_from_slice(data);
    output.extend_from_slice(&chunk_crc(name, data).to_be_bytes());
}

fn chunk_crc(name: &[u8; 4], data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            return chunk_crc_aarch64(name, data);
        }
    }
    chunk_crc_slice8(name, data)
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
fn chunk_crc_aarch64(name: &[u8; 4], data: &[u8]) -> u32 {
    #[target_feature(enable = "crc")]
    unsafe fn inner(name: &[u8; 4], data: &[u8]) -> u32 {
        use std::arch::aarch64::{__crc32b, __crc32d, __crc32w};
        let mut crc = __crc32w(u32::MAX, u32::from_le_bytes(*name));
        let chunks = data.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            let word = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            crc = __crc32d(crc, word);
        }
        for &byte in rem {
            crc = __crc32b(crc, byte);
        }
        !crc
    }
    // SAFETY: Caller verified `is_aarch64_feature_detected!("crc")`.
    unsafe { inner(name, data) }
}

fn chunk_crc_slice8(name: &[u8; 4], data: &[u8]) -> u32 {
    const TABLES: [[u32; 256]; 8] = crc_tables();
    let mut crc = u32::MAX;
    for &byte in name {
        crc = (crc >> 8) ^ TABLES[0][((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let lo = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = TABLES[7][(lo & 0xff) as usize]
            ^ TABLES[6][((lo >> 8) & 0xff) as usize]
            ^ TABLES[5][((lo >> 16) & 0xff) as usize]
            ^ TABLES[4][(lo >> 24) as usize]
            ^ TABLES[3][(hi & 0xff) as usize]
            ^ TABLES[2][((hi >> 8) & 0xff) as usize]
            ^ TABLES[1][((hi >> 16) & 0xff) as usize]
            ^ TABLES[0][(hi >> 24) as usize];
    }
    for &byte in rem {
        crc = (crc >> 8) ^ TABLES[0][((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    !crc
}

const fn crc_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 == 0 {
                crc >> 1
            } else {
                (crc >> 1) ^ 0xedb8_8320
            };
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1;
    while t < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

#[cfg(test)]
mod tests;
