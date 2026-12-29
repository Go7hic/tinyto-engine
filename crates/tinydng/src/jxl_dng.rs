//! DNG 1.7 JPEG XL lossless tile bridge (`Compression = 52546`) backed by `tinyjxl`.

use crate::Error;

/// Encode a single DNG tile (`1` or `3` channels, `8..=16` bits) as a bare JXL Modular codestream.
pub fn encode_tile(
    samples: &[u16],
    tile_w: usize,
    tile_h: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    is_cfa: bool,
) -> Result<Vec<u8>, Error> {
    let w = u32::try_from(tile_w).map_err(|_| Error::Invalid("JXL tile width overflow"))?;
    let h = u32::try_from(tile_h).map_err(|_| Error::Invalid("JXL tile height overflow"))?;
    let ch = u8::try_from(samples_per_pixel).map_err(|_| Error::Unsupported("unsupported JXL channel count"))?;
    let bps = u8::try_from(bits_per_sample).map_err(|_| Error::Unsupported("unsupported JXL bit depth"))?;
    tinyjxl::encode_lossless_u16(samples, w, h, ch, bps, is_cfa)
        .map_err(|_| Error::Unsupported("tinyjxl lossless RAW tile encode failed"))
}

/// Decode a single DNG 1.7 JXL Modular tile back to row-major `u16` samples.
pub fn decode_tile(
    bytes: &[u8],
    tile_w: usize,
    tile_h: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
) -> Result<Vec<u16>, Error> {
    let raster = tinyjxl::decode_lossless_u16(bytes)
        .map_err(|e| match e {
            tinyjxl::DecodeError::Truncated => Error::Invalid("tinyjxl decode truncated"),
            tinyjxl::DecodeError::Invalid => Error::Invalid("tinyjxl decode invalid"),
            tinyjxl::DecodeError::Unsupported => Error::Unsupported("tinyjxl decode unsupported"),
            tinyjxl::DecodeError::Dimensions => Error::Invalid("tinyjxl decode dimensions"),
            tinyjxl::DecodeError::TrailingData => Error::Invalid("tinyjxl decode trailing"),
            tinyjxl::DecodeError::Allocation => Error::Invalid("tinyjxl decode alloc"),
        })?;
    if raster.width as usize != tile_w
        || raster.height as usize != tile_h
        || usize::from(raster.channels) != samples_per_pixel
        || u16::from(raster.bits_per_sample) != bits_per_sample
    {
        return Err(Error::Invalid("decoded JXL tile geometry mismatch"));
    }
    Ok(raster.samples)
}
