//! Bit-packed integer sample decoding/encoding (8/10/12/14/16-bit) and TIFF/DNG predictors
//! (Predictor 2 horizontal differencing, Predictor 3 IEEE-754 floating-point differencing).

use crate::Error;

/// Unpack one uncompressed or Deflate-decoded TIFF/DNG row-major tile/strip into `u16` samples.
///
/// Follows TIFF 6.0 / DNG 1.4:
/// - 8-bit: one byte per sample.
/// - 16-bit: little- or big-endian two-byte samples per the TIFF byte order.
/// - 10/12/14-bit (and any 9..=15-bit): packed MSB-first bitstream within each row,
///   with each row padded to the next byte boundary.
pub fn unpack_integer_samples(
    bytes: &[u8],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
) -> Result<Vec<u16>, Error> {
    let row_samples = width
        .checked_mul(samples_per_pixel)
        .ok_or(Error::Invalid("row sample overflow"))?;
    let total_samples = row_samples
        .checked_mul(height)
        .ok_or(Error::Invalid("tile sample overflow"))?;

    match bits_per_sample {
        8 => {
            if bytes.len() < total_samples {
                return Err(Error::Invalid("truncated 8-bit sample buffer"));
            }
            Ok(bytes[..total_samples].iter().map(|&b| u16::from(b)).collect())
        }
        16 => {
            let needed = total_samples
                .checked_mul(2)
                .ok_or(Error::Invalid("16-bit byte overflow"))?;
            if bytes.len() < needed {
                return Err(Error::Invalid("truncated 16-bit sample buffer"));
            }
            let mut out = Vec::with_capacity(total_samples);
            if little_endian {
                for chunk in bytes[..needed].chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            } else {
                for chunk in bytes[..needed].chunks_exact(2) {
                    out.push(u16::from_be_bytes([chunk[0], chunk[1]]));
                }
            }
            Ok(out)
        }
        bits @ 9..=15 => {
            let bits_usize = usize::from(bits);
            let row_bits = row_samples
                .checked_mul(bits_usize)
                .ok_or(Error::Invalid("packed row bit overflow"))?;
            let row_bytes = row_bits.div_ceil(8);
            let needed = row_bytes
                .checked_mul(height)
                .ok_or(Error::Invalid("packed tile byte overflow"))?;
            if bytes.len() < needed {
                return Err(Error::Invalid("truncated bit-packed sample buffer"));
            }
            let mask = (1u32 << bits) - 1;
            let mut out = Vec::with_capacity(total_samples);
            for row in bytes[..needed].chunks_exact(row_bytes) {
                let mut acc: u32 = 0;
                let mut avail: u32 = 0;
                let mut cursor = 0usize;
                for _ in 0..row_samples {
                    while avail < u32::from(bits) {
                        acc = (acc << 8) | u32::from(row[cursor]);
                        cursor += 1;
                        avail += 8;
                    }
                    avail -= u32::from(bits);
                    out.push(((acc >> avail) & mask) as u16);
                }
            }
            Ok(out)
        }
        _ => Err(Error::Unsupported("unsupported integer bit depth")),
    }
}

/// Pack `u16` samples into byte-aligned 8-bit/16-bit or MSB-first bit-packed 9..=15-bit rows.
pub fn pack_integer_samples(
    samples: &[u16],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
) -> Result<Vec<u8>, Error> {
    let row_samples = width
        .checked_mul(samples_per_pixel)
        .ok_or(Error::Invalid("row sample overflow"))?;
    let total_samples = row_samples
        .checked_mul(height)
        .ok_or(Error::Invalid("tile sample overflow"))?;
    if samples.len() != total_samples {
        return Err(Error::Invalid("sample count mismatch"));
    }

    match bits_per_sample {
        8 => Ok(samples.iter().map(|&s| s as u8).collect()),
        16 => {
            let mut out = Vec::with_capacity(total_samples * 2);
            if little_endian {
                for &s in samples {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            } else {
                for &s in samples {
                    out.extend_from_slice(&s.to_be_bytes());
                }
            }
            Ok(out)
        }
        bits @ 9..=15 => {
            let bits_usize = usize::from(bits);
            let row_bytes = (row_samples * bits_usize).div_ceil(8);
            let mut out = Vec::with_capacity(row_bytes * height);
            let mask = (1u32 << bits) - 1;
            for row in samples.chunks_exact(row_samples) {
                let mut acc: u32 = 0;
                let mut filled: u32 = 0;
                for &sample in row {
                    acc = (acc << bits) | (u32::from(sample) & mask);
                    filled += u32::from(bits);
                    while filled >= 8 {
                        filled -= 8;
                        out.push((acc >> filled) as u8);
                    }
                }
                if filled > 0 {
                    out.push((acc << (8 - filled)) as u8);
                }
            }
            Ok(out)
        }
        _ => Err(Error::Unsupported("unsupported integer bit depth")),
    }
}

/// Expected uncompressed byte count for one strip or tile.
pub fn decoded_block_bytes(
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
) -> Result<usize, Error> {
    let row_samples = width
        .checked_mul(samples_per_pixel)
        .ok_or(Error::Invalid("row sample overflow"))?;
    let row_bits = row_samples
        .checked_mul(usize::from(bits_per_sample))
        .ok_or(Error::Invalid("row bit overflow"))?;
    let row_bytes = row_bits.div_ceil(8);
    row_bytes
        .checked_mul(height)
        .ok_or(Error::Invalid("block byte overflow"))
}

/// Reverse TIFF Predictor 2 (horizontal differencing) in place for 8-bit or 16-bit integer blocks.
pub fn unpredict_horizontal_int(
    bytes: &mut [u8],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
) -> Result<(), Error> {
    let sample_bytes = match bits_per_sample {
        8 => 1usize,
        16 => 2usize,
        _ => return Err(Error::Unsupported("predictor 2 requires 8- or 16-bit samples")),
    };
    let pixel_bytes = samples_per_pixel * sample_bytes;
    let row_bytes = width * pixel_bytes;
    if bytes.len() != row_bytes * height {
        return Err(Error::Invalid("predictor 2 buffer length mismatch"));
    }
    if sample_bytes == 1 {
        for row in bytes.chunks_exact_mut(row_bytes) {
            for i in pixel_bytes..row_bytes {
                row[i] = row[i].wrapping_add(row[i - pixel_bytes]);
            }
        }
    } else if little_endian {
        for row in bytes.chunks_exact_mut(row_bytes) {
            for i in (pixel_bytes..row_bytes).step_by(2) {
                let prev = u16::from_le_bytes([row[i - pixel_bytes], row[i - pixel_bytes + 1]]);
                let cur = u16::from_le_bytes([row[i], row[i + 1]]);
                let [lo, hi] = cur.wrapping_add(prev).to_le_bytes();
                row[i] = lo;
                row[i + 1] = hi;
            }
        }
    } else {
        for row in bytes.chunks_exact_mut(row_bytes) {
            for i in (pixel_bytes..row_bytes).step_by(2) {
                let prev = u16::from_be_bytes([row[i - pixel_bytes], row[i - pixel_bytes + 1]]);
                let cur = u16::from_be_bytes([row[i], row[i + 1]]);
                let [hi, lo] = cur.wrapping_add(prev).to_be_bytes();
                row[i] = hi;
                row[i + 1] = lo;
            }
        }
    }
    Ok(())
}

/// Apply TIFF Predictor 2 (horizontal differencing) for 8-bit or 16-bit integer blocks.
pub fn predict_horizontal_int(
    src: &[u8],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
) -> Result<Vec<u8>, Error> {
    let sample_bytes = match bits_per_sample {
        8 => 1usize,
        16 => 2usize,
        _ => return Err(Error::Unsupported("predictor 2 requires 8- or 16-bit samples")),
    };
    let pixel_bytes = samples_per_pixel * sample_bytes;
    let row_bytes = width * pixel_bytes;
    if src.len() != row_bytes * height {
        return Err(Error::Invalid("predictor 2 buffer length mismatch"));
    }
    let mut dst = vec![0u8; src.len()];
    if sample_bytes == 1 {
        for (s, d) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
            d[..pixel_bytes].copy_from_slice(&s[..pixel_bytes]);
            for i in pixel_bytes..row_bytes {
                d[i] = s[i].wrapping_sub(s[i - pixel_bytes]);
            }
        }
    } else if little_endian {
        for (s, d) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
            d[..pixel_bytes].copy_from_slice(&s[..pixel_bytes]);
            for i in (pixel_bytes..row_bytes).step_by(2) {
                let prev = u16::from_le_bytes([s[i - pixel_bytes], s[i - pixel_bytes + 1]]);
                let cur = u16::from_le_bytes([s[i], s[i + 1]]);
                let [lo, hi] = cur.wrapping_sub(prev).to_le_bytes();
                d[i] = lo;
                d[i + 1] = hi;
            }
        }
    } else {
        for (s, d) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
            d[..pixel_bytes].copy_from_slice(&s[..pixel_bytes]);
            for i in (pixel_bytes..row_bytes).step_by(2) {
                let prev = u16::from_be_bytes([s[i - pixel_bytes], s[i - pixel_bytes + 1]]);
                let cur = u16::from_be_bytes([s[i], s[i + 1]]);
                let [hi, lo] = cur.wrapping_sub(prev).to_be_bytes();
                d[i] = hi;
                d[i + 1] = lo;
            }
        }
    }
    Ok(dst)
}

/// Apply TIFF Predictor 3 (floating-point byte-plane shuffle + horizontal byte diff,
/// per Adobe TIFF Technical Note 3 / DNG 1.4 spec) for 16-, 24-, or 32-bit float blocks.
///
/// `factor` is 1 for Predictor 3 (normal), 2 for Predictor 34894 (2x horizontal stride),
/// or 4 for Predictor 34895 (4x horizontal stride).
pub fn predict_floating_point(
    src: &[u8],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
    factor: usize,
) -> Result<Vec<u8>, Error> {
    let bps = match bits_per_sample {
        16 => 2usize,
        24 => 3usize,
        32 => 4usize,
        _ => return Err(Error::Unsupported("float predictor requires 16/24/32-bit float")),
    };
    let row_samples = width * samples_per_pixel;
    let row_bytes = row_samples * bps;
    if src.len() != row_bytes * height {
        return Err(Error::Invalid("float predictor buffer length mismatch"));
    }
    let stride = samples_per_pixel * factor;
    let mut dst = vec![0u8; src.len()];
    let mut plane = vec![0u8; row_bytes];
    for (s_row, d_row) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
        // Reorder bytes into big-endian significance planes (MSB plane first, LSB plane last).
        for sample_idx in 0..row_samples {
            let base = sample_idx * bps;
            for b in 0..bps {
                let src_byte = if little_endian {
                    s_row[base + (bps - 1 - b)]
                } else {
                    s_row[base + b]
                };
                plane[b * row_samples + sample_idx] = src_byte;
            }
        }
        // Horizontal byte differencing across the entire concatenated row with `stride`.
        let copy_len = stride.min(row_bytes);
        d_row[..copy_len].copy_from_slice(&plane[..copy_len]);
        for i in stride..row_bytes {
            d_row[i] = plane[i].wrapping_sub(plane[i - stride]);
        }
    }
    Ok(dst)
}

/// Reverse TIFF Predictor 3 (floating-point horizontal byte diff + unshuffle).
pub fn unpredict_floating_point(
    src: &[u8],
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    little_endian: bool,
    factor: usize,
) -> Result<Vec<u8>, Error> {
    let bps = match bits_per_sample {
        16 => 2usize,
        24 => 3usize,
        32 => 4usize,
        _ => return Err(Error::Unsupported("float predictor requires 16/24/32-bit float")),
    };
    let row_samples = width * samples_per_pixel;
    let row_bytes = row_samples * bps;
    if src.len() != row_bytes * height {
        return Err(Error::Invalid("float predictor buffer length mismatch"));
    }
    let stride = samples_per_pixel * factor;
    let mut dst = vec![0u8; src.len()];
    let mut plane = vec![0u8; row_bytes];
    for (s_row, d_row) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
        plane.copy_from_slice(s_row);
        for i in stride..row_bytes {
            plane[i] = plane[i].wrapping_add(plane[i - stride]);
        }
        for sample_idx in 0..row_samples {
            let base = sample_idx * bps;
            for b in 0..bps {
                let val = plane[b * row_samples + sample_idx];
                if little_endian {
                    d_row[base + (bps - 1 - b)] = val;
                } else {
                    d_row[base + b] = val;
                }
            }
        }
    }
    Ok(dst)
}
