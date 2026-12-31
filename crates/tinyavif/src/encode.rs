//! AV1 intra coding for opaque still pictures.

mod angles;
mod aq;
mod cfl;
mod dct;
mod palette;
mod palette_quantizer;
mod probability;
mod qmatrix;
mod quant;
mod range;
mod rdoq;
pub(super) mod read_lossless;
pub(super) mod read_lossy;
mod read_partition;
mod residual;
mod segments;

use std::{error::Error, fmt, num::NonZeroU8, sync::Arc};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::{
    sequence::Bits as HeaderBits, write_av1_still, write_av1_still_with_alpha_and_metadata,
    write_av1_still_with_metadata, DecodeError, StillMetadata, WriteError,
};
use palette::{Palette, PaletteCoder, Palettes};
pub use qmatrix::PhotoMatrixLevel;
use quant::{PartitionOp, QuantizedBlock, QuantizedTile};
use range::RangeWriter;
use residual::ResidualCoder;

const SUPERBLOCK: usize = 64;
const MIN_BLOCK: usize = 8;
const TRANSFORM: usize = 4;
const MAX_FRAME_SIDE: usize = 65536;
const MAX_TILE_SIDE: usize = 4096;
const MAX_TILE_SUPERBLOCKS: usize = (4096 / SUPERBLOCK) * (2304 / SUPERBLOCK);
const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;

/// Color primaries signaled in the AV1 sequence header and AVIF `colr` box.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorPrimaries {
    /// ITU-R BT.709 / sRGB (CICP 1).
    #[default]
    Bt709,
    /// SMPTE EG 432-1 / Display P3 (CICP 12).
    DisplayP3,
}

impl ColorPrimaries {
    pub(super) fn code(self) -> u32 {
        match self {
            Self::Bt709 => 1,
            Self::DisplayP3 => 12,
        }
    }

    pub(super) fn from_code(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::Bt709),
            12 => Some(Self::DisplayP3),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeError {
    Dimensions,
    SampleCount,
    Transparency,
    PaletteSize,
    Container(WriteError),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimensions => f.write_str("image dimensions must be in 1..=65536"),
            Self::SampleCount => f.write_str("RGBA sample count does not match image dimensions"),
            Self::Transparency => f.write_str("the AV1 still encoder requires opaque pixels"),
            Self::PaletteSize => f.write_str("palette size must be in 2..=8"),
            Self::Container(error) => error.fmt(f),
        }
    }
}

impl Error for EncodeError {}

/// Encode an RGBA raster (opaque or transparent) as a lossless 8-bit AVIF still.
///
/// When all pixels are opaque, writes a single-item opaque AVIF. When any pixel has
/// alpha < 255, writes a primary lossless RGB item paired with a lossless monochrome
/// auxiliary alpha item. Automatically splits frames exceeding single-tile limits into
/// multiple uniform AV1 tiles.
pub fn encode_still_rgba_lossless(
    rgba: &[u8],
    width: u32,
    height: u32,
    primaries: ColorPrimaries,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_rgba_lossless_with_metadata(
        rgba,
        width,
        height,
        primaries,
        StillMetadata::default(),
    )
}

/// Encode an RGBA raster (opaque or transparent) as a lossless 8-bit AVIF still with optional
/// EXIF/XMP metadata items attached.
pub fn encode_still_rgba_lossless_with_metadata(
    rgba: &[u8],
    width: u32,
    height: u32,
    primaries: ColorPrimaries,
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let picture = Picture::new_rgba(rgba, width, height)?;
    if !picture.has_transparency() {
        let sample = encode_av1_sample(picture, 0, ColorFormat::Rgb, primaries, Search::Baseline)?;
        return write_av1_still_with_metadata(&sample, metadata).map_err(EncodeError::Container);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let (color_res, alpha_res) = rayon::join(
        || encode_av1_sample(picture, 0, ColorFormat::Rgb, primaries, Search::Baseline),
        || {
            encode_av1_sample(
                picture.as_alpha(),
                0,
                ColorFormat::Mono8,
                ColorPrimaries::Bt709,
                Search::Baseline,
            )
        },
    );
    #[cfg(target_arch = "wasm32")]
    let (color_res, alpha_res) = (
        encode_av1_sample(picture, 0, ColorFormat::Rgb, primaries, Search::Baseline),
        encode_av1_sample(
            picture.as_alpha(),
            0,
            ColorFormat::Mono8,
            ColorPrimaries::Bt709,
            Search::Baseline,
        ),
    );
    let color_sample = color_res?;
    let alpha_sample = alpha_res?;
    write_av1_still_with_alpha_and_metadata(&color_sample, &alpha_sample, metadata)
        .map_err(EncodeError::Container)
}

/// Encode an RGBA raster (opaque or transparent) as a lossy AVIF photo still.
///
/// When all pixels are opaque, writes a single-item opaque AVIF with `primaries`.
/// When any pixel has alpha < 255, bleeds RGB into fully transparent pixels before
/// encoding the color item and attaches a monochrome auxiliary alpha item (lossless
/// when `alpha_quantizer` is `None`, or lossy at `alpha_quantizer` when `Some`).
/// Automatically splits frames exceeding single-tile limits into multiple uniform AV1 tiles.
#[allow(clippy::too_many_arguments)]
pub fn encode_still_rgba_lossy_photo(
    rgba: &[u8],
    dimensions: [u32; 2],
    quantizer: NonZeroU8,
    alpha_quantizer: Option<NonZeroU8>,
    primaries: ColorPrimaries,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    quantizers: PhotoPlaneQuantizerOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_rgba_lossy_photo_with_metadata(
        rgba,
        dimensions,
        quantizer,
        alpha_quantizer,
        primaries,
        options,
        blocks,
        residual,
        quantizers,
        StillMetadata::default(),
    )
}

/// Encode an RGBA raster (opaque or transparent) as a lossy AVIF photo still with optional
/// EXIF/XMP metadata items attached.
#[allow(clippy::too_many_arguments)]
pub fn encode_still_rgba_lossy_photo_with_metadata(
    rgba: &[u8],
    [width, height]: [u32; 2],
    quantizer: NonZeroU8,
    alpha_quantizer: Option<NonZeroU8>,
    primaries: ColorPrimaries,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    quantizers: PhotoPlaneQuantizerOptions,
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let picture = Picture::new_rgba(rgba, width, height)?;
    let angles = quantizers.angles;
    let format = match options.coding.color {
        PhotoColor::Bt709Eight => ColorFormat::Yuv444,
        PhotoColor::Bt709Ten => ColorFormat::Bt709Ten,
        PhotoColor::Bt601Ten => ColorFormat::Bt601Ten,
    };
    let search = Search::Photo {
        options,
        blocks,
        residual,
        chroma: angles.chroma,
        chroma_angle_rate: angles.chroma_angle_rate,
        chroma_ac_deltas: quantizers.chroma_ac_deltas,
    };
    if !picture.has_transparency() {
        let sample = encode_av1_sample(picture, quantizer.get(), format, primaries, search)?;
        return write_av1_still_with_metadata(&sample, metadata).map_err(EncodeError::Container);
    }
    let bled = bleed_transparent_rgb(rgba, picture.width, picture.height);
    let color_picture = Picture {
        rgba: &bled,
        ..picture
    };
    // AVIF §4 requires the auxiliary alpha item (8-bit Mono8) to match the primary item's bit depth.
    let alpha_matched_format = if format.ten_bit() {
        ColorFormat::Yuv444
    } else {
        format
    };
    let (alpha_q, alpha_search) = match alpha_quantizer {
        None => (0, Search::Baseline),
        Some(q) => (
            q.get(),
            Search::Photo {
                options: PhotoSearchOptions {
                    coding: PhotoCoding {
                        quantization: PhotoOptions {
                            adaptive_quantization: 0,
                            coefficient_pruning: options.coding.quantization.coefficient_pruning,
                            fine_partitions: options.coding.quantization.fine_partitions,
                        },
                        color: PhotoColor::Bt709Eight,
                        partition_search: options.coding.partition_search,
                    },
                    refinement: None,
                    diagonal_rate_cost: options.diagonal_rate_cost,
                    matrices: [options.matrices[0], PhotoMatrixLevel::Flat],
                },
                blocks: PhotoBlockOptions {
                    limit_to_16x16: blocks.limit_to_16x16,
                    directional_chroma: false,
                },
                residual: PhotoResidualOptions {
                    coefficient_level_strength: [residual.coefficient_level_strength[0], 0],
                    large_solid_blocks: residual.large_solid_blocks,
                },
                chroma: PhotoChromaSearchOptions {
                    prediction: angles.chroma.prediction,
                    spatial_rate: None,
                    dc_deltas: [0; 2],
                },
                chroma_angle_rate: None,
                chroma_ac_deltas: None,
            },
        ),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (color_res, alpha_res) = rayon::join(
        || {
            encode_av1_sample(
                color_picture,
                quantizer.get(),
                alpha_matched_format,
                primaries,
                search,
            )
        },
        || {
            encode_av1_sample(
                picture.as_alpha(),
                alpha_q,
                ColorFormat::Mono8,
                ColorPrimaries::Bt709,
                alpha_search,
            )
        },
    );
    #[cfg(target_arch = "wasm32")]
    let (color_res, alpha_res) = (
        encode_av1_sample(
            color_picture,
            quantizer.get(),
            alpha_matched_format,
            primaries,
            search,
        ),
        encode_av1_sample(
            picture.as_alpha(),
            alpha_q,
            ColorFormat::Mono8,
            ColorPrimaries::Bt709,
            alpha_search,
        ),
    );
    let color_sample = color_res?;
    let alpha_sample = alpha_res?;
    write_av1_still_with_alpha_and_metadata(&color_sample, &alpha_sample, metadata)
        .map_err(EncodeError::Container)
}

/// Reusable pre-processed RGBA state for multi-Q lossy AVIF photo search.
///
/// Pre-bleeds RGB into fully transparent pixels and optionally pre-encodes the
/// lossless monochrome alpha AV1 OBU once so repeated quality trials only
/// re-encode the color item.
pub struct PreparedRgbaPhoto {
    width: u32,
    height: u32,
    has_transparency: bool,
    color_rgba: Vec<u8>,
    alpha_rgba: Vec<u8>,
    lossless_alpha_sample: Option<Vec<u8>>,
}

impl PreparedRgbaPhoto {
    /// Prepare an RGBA raster for repeated lossy photo encoding trials.
    ///
    /// Set `prepare_lossless_alpha` to `true` when trials will use lossless alpha
    /// (`alpha_quantizer == None`) so the alpha AV1 OBU is encoded once up front.
    pub fn new(
        rgba: &[u8],
        [width, height]: [u32; 2],
        prepare_lossless_alpha: bool,
    ) -> Result<Self, EncodeError> {
        let picture = Picture::new_rgba(rgba, width, height)?;
        let has_transparency = picture.has_transparency();
        if !has_transparency {
            return Ok(Self {
                width,
                height,
                has_transparency: false,
                color_rgba: rgba.to_vec(),
                alpha_rgba: Vec::new(),
                lossless_alpha_sample: None,
            });
        }
        let (bled, alpha_sample) = if prepare_lossless_alpha {
            #[cfg(not(target_arch = "wasm32"))]
            let (bled, alpha_res) = rayon::join(
                || bleed_transparent_rgb(rgba, picture.width, picture.height),
                || {
                    encode_av1_sample(
                        picture.as_alpha(),
                        0,
                        ColorFormat::Mono8,
                        ColorPrimaries::Bt709,
                        Search::Baseline,
                    )
                },
            );
            #[cfg(target_arch = "wasm32")]
            let (bled, alpha_res) = (
                bleed_transparent_rgb(rgba, picture.width, picture.height),
                encode_av1_sample(
                    picture.as_alpha(),
                    0,
                    ColorFormat::Mono8,
                    ColorPrimaries::Bt709,
                    Search::Baseline,
                ),
            );
            (bled, Some(alpha_res?))
        } else {
            (bleed_transparent_rgb(rgba, picture.width, picture.height), None)
        };
        Ok(Self {
            width,
            height,
            has_transparency: true,
            color_rgba: bled,
            alpha_rgba: rgba.to_vec(),
            lossless_alpha_sample: alpha_sample,
        })
    }

    pub fn has_transparency(&self) -> bool {
        self.has_transparency
    }
}

/// Encode a lossy AVIF photo still reusing pre-bled RGB and cached lossless alpha from `prepared`.
#[allow(clippy::too_many_arguments)]
pub fn encode_still_rgba_lossy_photo_with_prepared(
    prepared: &PreparedRgbaPhoto,
    quantizer: NonZeroU8,
    alpha_quantizer: Option<NonZeroU8>,
    primaries: ColorPrimaries,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    quantizers: PhotoPlaneQuantizerOptions,
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, EncodeError> {
    let angles = quantizers.angles;
    let format = match options.coding.color {
        PhotoColor::Bt709Eight => ColorFormat::Yuv444,
        PhotoColor::Bt709Ten => ColorFormat::Bt709Ten,
        PhotoColor::Bt601Ten => ColorFormat::Bt601Ten,
    };
    let search = Search::Photo {
        options,
        blocks,
        residual,
        chroma: angles.chroma,
        chroma_angle_rate: angles.chroma_angle_rate,
        chroma_ac_deltas: quantizers.chroma_ac_deltas,
    };
    let color_picture = Picture::new_rgba(&prepared.color_rgba, prepared.width, prepared.height)?;
    if !prepared.has_transparency {
        let sample = encode_av1_sample(color_picture, quantizer.get(), format, primaries, search)?;
        return write_av1_still_with_metadata(&sample, metadata).map_err(EncodeError::Container);
    }
    let alpha_matched_format = if format.ten_bit() {
        ColorFormat::Yuv444
    } else {
        format
    };
    if alpha_quantizer.is_none() {
        if let Some(alpha_sample) = &prepared.lossless_alpha_sample {
            let color_sample = encode_av1_sample(
                color_picture,
                quantizer.get(),
                alpha_matched_format,
                primaries,
                search,
            )?;
            return write_av1_still_with_alpha_and_metadata(&color_sample, alpha_sample, metadata)
                .map_err(EncodeError::Container);
        }
    }
    let alpha_picture = Picture::new_rgba(&prepared.alpha_rgba, prepared.width, prepared.height)?;
    let (alpha_q, alpha_search) = match alpha_quantizer {
        None => (0, Search::Baseline),
        Some(q) => (
            q.get(),
            Search::Photo {
                options: PhotoSearchOptions {
                    coding: PhotoCoding {
                        quantization: PhotoOptions {
                            adaptive_quantization: 0,
                            coefficient_pruning: options.coding.quantization.coefficient_pruning,
                            fine_partitions: options.coding.quantization.fine_partitions,
                        },
                        color: PhotoColor::Bt709Eight,
                        partition_search: options.coding.partition_search,
                    },
                    refinement: None,
                    diagonal_rate_cost: options.diagonal_rate_cost,
                    matrices: [options.matrices[0], PhotoMatrixLevel::Flat],
                },
                blocks: PhotoBlockOptions {
                    limit_to_16x16: blocks.limit_to_16x16,
                    directional_chroma: false,
                },
                residual: PhotoResidualOptions {
                    coefficient_level_strength: [residual.coefficient_level_strength[0], 0],
                    large_solid_blocks: residual.large_solid_blocks,
                },
                chroma: PhotoChromaSearchOptions {
                    prediction: angles.chroma.prediction,
                    spatial_rate: None,
                    dc_deltas: [0; 2],
                },
                chroma_angle_rate: None,
                chroma_ac_deltas: None,
            },
        ),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (color_res, alpha_res) = rayon::join(
        || {
            encode_av1_sample(
                color_picture,
                quantizer.get(),
                alpha_matched_format,
                primaries,
                search,
            )
        },
        || {
            encode_av1_sample(
                alpha_picture.as_alpha(),
                alpha_q,
                ColorFormat::Mono8,
                ColorPrimaries::Bt709,
                alpha_search,
            )
        },
    );
    #[cfg(target_arch = "wasm32")]
    let (color_res, alpha_res) = (
        encode_av1_sample(
            color_picture,
            quantizer.get(),
            alpha_matched_format,
            primaries,
            search,
        ),
        encode_av1_sample(
            alpha_picture.as_alpha(),
            alpha_q,
            ColorFormat::Mono8,
            ColorPrimaries::Bt709,
            alpha_search,
        ),
    );
    let color_sample = color_res?;
    let alpha_sample = alpha_res?;
    write_av1_still_with_alpha_and_metadata(&color_sample, &alpha_sample, metadata)
        .map_err(EncodeError::Container)
}

fn bleed_transparent_rgb(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    let count = width * height;
    let mut out = rgba.to_vec();
    let mut dist = vec![u32::MAX; count];
    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
        if pixel[3] > 0 {
            dist[i] = 0;
        }
    }
    // Forward pass (top-left -> bottom-right): Manhattan nearest opaque pixel.
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if dist[idx] == 0 {
                continue;
            }
            let mut best = dist[idx];
            let mut src = None;
            if x > 0 {
                let d = dist[idx - 1].saturating_add(1);
                if d < best {
                    best = d;
                    src = Some(idx - 1);
                }
            }
            if y > 0 {
                let d = dist[idx - width].saturating_add(1);
                if d < best {
                    best = d;
                    src = Some(idx - width);
                }
            }
            if let Some(s) = src {
                dist[idx] = best;
                let dst = idx * 4;
                let s4 = s * 4;
                out[dst] = out[s4];
                out[dst + 1] = out[s4 + 1];
                out[dst + 2] = out[s4 + 2];
            }
        }
    }
    // Backward pass (bottom-right -> top-left): refine from right/bottom edges.
    for y in (0..height).rev() {
        let row = y * width;
        for x in (0..width).rev() {
            let idx = row + x;
            if dist[idx] == 0 {
                continue;
            }
            let mut best = dist[idx];
            let mut src = None;
            if x + 1 < width {
                let d = dist[idx + 1].saturating_add(1);
                if d < best {
                    best = d;
                    src = Some(idx + 1);
                }
            }
            if y + 1 < height {
                let d = dist[idx + width].saturating_add(1);
                if d < best {
                    best = d;
                    src = Some(idx + width);
                }
            }
            if let Some(s) = src {
                dist[idx] = best;
                let dst = idx * 4;
                let s4 = s * 4;
                out[dst] = out[s4];
                out[dst + 1] = out[s4 + 1];
                out[dst + 2] = out[s4 + 2];
            }
        }
    }
    // If the entire image is fully transparent, zero out RGB for maximum compressibility.
    if dist.iter().all(|&d| d == u32::MAX) {
        for px in out.chunks_exact_mut(4) {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        }
    }
    out
}

/// Encode an opaque sRGB raster as a lossless 8-bit AVIF still.
///
/// The encoder uses exact spatial prediction and palettes where possible.
/// Other blocks carry a reversible transform of the prediction error.
/// Dimensions are in visible pixels and RGBA samples are tightly packed.
pub fn encode_still_lossless(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    encode_still(
        Picture::new(rgba, width, height)?,
        0,
        ColorFormat::Rgb,
        Search::Baseline,
    )
}

/// Encode an opaque sRGB raster as an 8-bit AVIF still at the given AV1 Q index.
/// Larger indices use coarser quantization. The input is tightly packed RGBA.
pub fn encode_still_lossy(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
) -> Result<Vec<u8>, EncodeError> {
    encode_still(
        Picture::new(rgba, width, height)?,
        quantizer.get(),
        ColorFormat::Yuv444,
        Search::Baseline,
    )
}

/// Encode opaque sRGB with extra luma and chroma prediction candidates.
pub fn encode_still_lossy_photo(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_options(rgba, width, height, quantizer, PhotoOptions::default())
}

/// Quantization options for the AV1 photo encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoOptions {
    /// Q-index change per doubling of local texture activity. Zero disables it.
    pub adaptive_quantization: u8,
    /// Rate weight for pruning trailing high-frequency coefficients, in percent.
    pub coefficient_pruning: u8,
    /// Favor smaller prediction blocks in textured areas.
    pub fine_partitions: bool,
}

impl Default for PhotoOptions {
    fn default() -> Self {
        Self {
            adaptive_quantization: 0,
            coefficient_pruning: 50,
            fine_partitions: false,
        }
    }
}

/// Encode opaque sRGB with the photo predictors and the requested quantization options.
pub fn encode_still_lossy_photo_with_options(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    options: PhotoOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_coding(
        rgba,
        width,
        height,
        quantizer,
        PhotoCoding {
            quantization: options,
            ..PhotoCoding::default()
        },
    )
}

/// Color matrix and sample precision of the coded AV1 image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhotoColor {
    #[default]
    Bt709Eight,
    Bt709Ten,
    Bt601Ten,
}

/// Options for the photo encoder's color precision and block search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoCoding {
    pub quantization: PhotoOptions,
    pub color: PhotoColor,
    /// Compare the rate and distortion of a 16×16 block and four 8×8 blocks.
    pub partition_search: bool,
}

impl Default for PhotoCoding {
    fn default() -> Self {
        Self {
            quantization: PhotoOptions::default(),
            color: PhotoColor::Bt601Ten,
            partition_search: true,
        }
    }
}

/// Encode opaque 8-bit sRGB input using the selected AV1 photo coding tools.
pub fn encode_still_lossy_photo_with_coding(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    coding: PhotoCoding,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_search(
        rgba,
        width,
        height,
        quantizer,
        PhotoSearchOptions {
            coding,
            ..PhotoSearchOptions::default()
        },
    )
}

/// The texture measure used to choose each spatial quantization segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentActivity {
    Curvature,
    Variance,
}

/// Spatial quantization and loop-filter controls for photo coding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoRefinement {
    /// Q-index change per unit of log texture activity, relative to the image mean.
    pub strength: u8,
    /// Q-index spacing between the seven possible segments.
    pub q_step: NonZeroU8,
    pub activity: SegmentActivity,
    /// Scale the default U-plane deblocking strength. 100 retains the default.
    pub chroma_u_deblock_percent: u16,
    /// Enable the directional enhancement filter.
    pub cdef: bool,
}

/// Encode opaque sRGB with block-level quantization segments instead of superblock delta-Q.
pub fn encode_still_lossy_photo_with_refinement(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    coding: PhotoCoding,
    refinement: PhotoRefinement,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_search(
        rgba,
        width,
        height,
        quantizer,
        PhotoSearchOptions {
            coding,
            refinement: Some(refinement),
            ..PhotoSearchOptions::default()
        },
    )
}

/// Encode a photo with 113°, 135° and 157° luma predictions in the mode search.
/// The rate cost is the estimated number of bits for selecting a diagonal mode.
pub fn encode_still_lossy_photo_with_directional_search(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    coding: PhotoCoding,
    refinement: Option<PhotoRefinement>,
    diagonal_rate_cost: NonZeroU8,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_search(
        rgba,
        width,
        height,
        quantizer,
        PhotoSearchOptions {
            coding,
            refinement,
            diagonal_rate_cost: Some(diagonal_rate_cost),
            ..PhotoSearchOptions::default()
        },
    )
}

/// Explicit search and quantization options for an opaque AV1 photo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoSearchOptions {
    pub coding: PhotoCoding,
    pub refinement: Option<PhotoRefinement>,
    pub diagonal_rate_cost: Option<NonZeroU8>,
    /// Quantization matrix levels for luma and shared U/V chroma.
    pub matrices: [PhotoMatrixLevel; 2],
}

impl Default for PhotoSearchOptions {
    fn default() -> Self {
        Self {
            coding: PhotoCoding::default(),
            refinement: Some(PhotoRefinement {
                strength: 10,
                q_step: NonZeroU8::new(8).unwrap(),
                activity: SegmentActivity::Variance,
                chroma_u_deblock_percent: 100,
                cdef: true,
            }),
            diagonal_rate_cost: NonZeroU8::new(5),
            matrices: [PhotoMatrixLevel::Flat; 2],
        }
    }
}

/// Optional partition and chroma prediction controls for photo encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoBlockOptions {
    /// Limit square coding blocks to 16×16 pixels.
    pub limit_to_16x16: bool,
    /// Consider vertical, horizontal and Paeth chroma prediction on complete 8×8 and 16×16 blocks.
    pub directional_chroma: bool,
}

impl Default for PhotoBlockOptions {
    fn default() -> Self {
        Self {
            limit_to_16x16: false,
            directional_chroma: true,
        }
    }
}

/// Encode a photo using the supplied prediction and quantization options.
pub fn encode_still_lossy_photo_with_search(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_block_search(
        rgba,
        width,
        height,
        quantizer,
        options,
        PhotoBlockOptions::default(),
    )
}

/// Additional controls for reducing the residual and partition costs of an AV1 photo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoResidualOptions {
    /// Luma and shared chroma weights for lowering AC levels, in 1/64 units of the usual rate weight.
    pub coefficient_level_strength: [u8; 2],
    /// Allow full 32×32 solid-color blocks with the finer partition limit enabled.
    pub large_solid_blocks: bool,
}

impl Default for PhotoResidualOptions {
    fn default() -> Self {
        Self {
            coefficient_level_strength: [64, 64],
            large_solid_blocks: false,
        }
    }
}

/// Encode a photo with additional partition and chroma prediction controls.
pub fn encode_still_lossy_photo_with_block_search(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_residual_search(
        rgba,
        width,
        height,
        quantizer,
        options,
        blocks,
        PhotoResidualOptions::default(),
    )
}

/// Encode a photo with additional coefficient and partition search controls.
pub fn encode_still_lossy_photo_with_residual_search(
    rgba: &[u8],
    width: u32,
    height: u32,
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_smooth_partitions(
        rgba,
        [width, height],
        quantizer,
        options,
        blocks,
        residual,
        0,
    )
}

/// Encode a photo with a bounded color range for large, smooth blocks.
///
/// With the 16×16 limit and large solid blocks enabled, a full 32×32 block
/// may be used if the range within each 8-bit RGB channel is at most
/// `max_color_span`. A span of zero requires identical source pixels.
pub fn encode_still_lossy_photo_with_smooth_partitions(
    rgba: &[u8],
    dimensions: [u32; 2],
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    max_color_span: u8,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_prediction_search(
        rgba,
        dimensions,
        quantizer,
        options,
        blocks,
        residual,
        PhotoPredictionOptions {
            max_color_span,
            ..PhotoPredictionOptions::default()
        },
    )
}

/// Controls smooth-region partitioning and optional luma angle refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoPredictionOptions {
    /// Maximum per-channel RGB span for large blocks when large solid blocks are enabled.
    pub max_color_span: u8,
    /// Extra rate units charged for a nonzero luma angle delta. None disables the search.
    pub luma_angle_rate: Option<NonZeroU8>,
}

impl Default for PhotoPredictionOptions {
    fn default() -> Self {
        Self {
            max_color_span: 0,
            luma_angle_rate: NonZeroU8::new(4),
        }
    }
}

/// Encode a photo with an optional search over nonzero luma angle deltas.
pub fn encode_still_lossy_photo_with_prediction_search(
    rgba: &[u8],
    dimensions: [u32; 2],
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    prediction: PhotoPredictionOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_chroma_search(
        rgba,
        dimensions,
        quantizer,
        options,
        blocks,
        residual,
        PhotoChromaSearchOptions {
            prediction,
            ..PhotoChromaSearchOptions::default()
        },
    )
}

/// Optional chroma prediction and quantization controls for photo encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoChromaSearchOptions {
    /// Luma angle and smooth partition controls.
    pub prediction: PhotoPredictionOptions,
    /// Rate units per plane for the shortlisted spatial predictors.
    ///
    /// This applies to complete 8×8 and 16×16 blocks with directional chroma enabled.
    pub spatial_rate: Option<NonZeroU8>,
    /// Quantizer index offsets for the U and V DC coefficients, in that order.
    ///
    /// Offsets are clamped to AV1's signed 7-bit range.
    pub dc_deltas: [i8; 2],
}

impl Default for PhotoChromaSearchOptions {
    fn default() -> Self {
        Self {
            prediction: PhotoPredictionOptions::default(),
            spatial_rate: NonZeroU8::new(5),
            dc_deltas: [0; 2],
        }
    }
}

/// Encode a photo with shortlisted chroma predictors and plane-specific DC quantization.
pub fn encode_still_lossy_photo_with_chroma_search(
    rgba: &[u8],
    dimensions: [u32; 2],
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    chroma: PhotoChromaSearchOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_angle_search(
        rgba,
        dimensions,
        quantizer,
        options,
        blocks,
        residual,
        PhotoAngleSearchOptions {
            chroma,
            ..PhotoAngleSearchOptions::default()
        },
    )
}

/// Optional angle refinement for chroma spatial prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoAngleSearchOptions {
    /// Chroma quantization and spatial search controls.
    pub chroma: PhotoChromaSearchOptions,
    /// Extra rate units per plane for a nonzero directional angle delta.
    ///
    /// When enabled, the chroma spatial shortlist also evaluates nearby angles.
    pub chroma_angle_rate: Option<NonZeroU8>,
}

impl Default for PhotoAngleSearchOptions {
    fn default() -> Self {
        Self {
            chroma: PhotoChromaSearchOptions::default(),
            chroma_angle_rate: NonZeroU8::new(4),
        }
    }
}

/// Encode a photo with optional directional angle refinement for both chroma planes.
pub fn encode_still_lossy_photo_with_angle_search(
    rgba: &[u8],
    dimensions: [u32; 2],
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    angles: PhotoAngleSearchOptions,
) -> Result<Vec<u8>, EncodeError> {
    encode_still_lossy_photo_with_plane_quantizers(
        rgba,
        dimensions,
        quantizer,
        options,
        blocks,
        residual,
        PhotoPlaneQuantizerOptions {
            angles,
            ..PhotoPlaneQuantizerOptions::default()
        },
    )
}

/// Optional AC quantizer control for each chroma plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotoPlaneQuantizerOptions {
    /// Existing photo prediction and chroma DC controls.
    pub angles: PhotoAngleSearchOptions,
    /// AC quantizer index offsets for U and V. An absent override uses the shared default.
    ///
    /// Offsets are clamped to AV1's signed 7-bit range.
    pub chroma_ac_deltas: Option<[i8; 2]>,
}

impl Default for PhotoPlaneQuantizerOptions {
    fn default() -> Self {
        Self {
            angles: PhotoAngleSearchOptions::default(),
            chroma_ac_deltas: Some([0, 0]),
        }
    }
}

/// Encode a photo with independently selected U and V AC quantizer offsets.
pub fn encode_still_lossy_photo_with_plane_quantizers(
    rgba: &[u8],
    [width, height]: [u32; 2],
    quantizer: NonZeroU8,
    options: PhotoSearchOptions,
    blocks: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    quantizers: PhotoPlaneQuantizerOptions,
) -> Result<Vec<u8>, EncodeError> {
    let angles = quantizers.angles;
    let format = match options.coding.color {
        PhotoColor::Bt709Eight => ColorFormat::Yuv444,
        PhotoColor::Bt709Ten => ColorFormat::Bt709Ten,
        PhotoColor::Bt601Ten => ColorFormat::Bt601Ten,
    };
    encode_still(
        Picture::new(rgba, width, height)?,
        quantizer.get(),
        format,
        Search::Photo {
            options,
            blocks,
            residual,
            chroma: angles.chroma,
            chroma_angle_rate: angles.chroma_angle_rate,
            chroma_ac_deltas: quantizers.chroma_ac_deltas,
        },
    )
}

/// Reduce the colors in each 64×64 region, then encode it with AV1 palettes.
/// Intended for opaque sRGB graphics. The local palette size is in 2..=8.
pub fn encode_still_palette_lossy(
    rgba: &[u8],
    width: u32,
    height: u32,
    colors: u8,
) -> Result<Vec<u8>, EncodeError> {
    if !(2..=8).contains(&colors) {
        return Err(EncodeError::PaletteSize);
    }
    let picture = Picture::new(rgba, width, height)?;
    let reduced = palette_quantizer::reduce_colors(picture, usize::from(colors));
    encode_reduced_palette(picture, &reduced, Search::Baseline)
}

/// Encode opaque sRGB graphics with independently quantized luma and chroma palettes.
/// Each palette limit must be in 2..=8.
pub fn encode_still_palette_planes(
    rgba: &[u8],
    width: u32,
    height: u32,
    luma_colors: u8,
    chroma_colors: u8,
) -> Result<Vec<u8>, EncodeError> {
    if !(2..=8).contains(&luma_colors) || !(2..=8).contains(&chroma_colors) {
        return Err(EncodeError::PaletteSize);
    }
    let picture = Picture::new(rgba, width, height)?;
    let reduced = palette_quantizer::reduce_planes(
        picture,
        usize::from(luma_colors),
        usize::from(chroma_colors),
    );
    encode_reduced_palette(picture, &reduced, Search::Palette)
}

fn encode_reduced_palette(
    picture: Picture<'_>,
    reduced: &[u8],
    search: Search,
) -> Result<Vec<u8>, EncodeError> {
    encode_still(
        Picture {
            rgba: reduced,
            ..picture
        },
        0,
        ColorFormat::Yuv444,
        search,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorFormat {
    Rgb,
    Yuv444,
    Bt601Ten,
    Bt709Ten,
    Mono8,
}

impl ColorFormat {
    fn ten_bit(self) -> bool {
        matches!(self, Self::Bt601Ten | Self::Bt709Ten)
    }

    pub(super) fn monochrome(self) -> bool {
        self == Self::Mono8
    }

    fn matrix(self) -> u32 {
        match self {
            Self::Rgb => 0,
            Self::Bt601Ten => 6,
            _ => 1,
        }
    }

    fn yuv(self, gbr: [u8; 3]) -> [i32; 3] {
        if self == Self::Mono8 {
            return [i32::from(gbr[0]), 128, 128];
        }
        let coefficients = match self {
            Self::Bt601Ten => [
                [4899, 9617, 1868],
                [-2765, -5427, 8192],
                [8192, -6860, -1332],
            ],
            Self::Bt709Ten => [
                [3483, 11718, 1183],
                [-1877, -6315, 8192],
                [8192, -7441, -751],
            ],
            _ => return rgb_to_yuv(gbr),
        };
        // Convert at the coded precision, with no intermediate 8-bit YCbCr.
        let [g, b, r] = gbr.map(i32::from);
        // Reduce 1023/255 to 341/85. The largest weighted numerator,
        // including the chroma center and rounding, fits in i32.
        const DIVISOR: i32 = 85 * 16384;
        std::array::from_fn(|plane| {
            let [kr, kg, kb] = coefficients[plane];
            let raw = kr * r + kg * g + kb * b;
            let offset = if plane == 0 { 0 } else { 512 };
            ((raw * 341 + DIVISOR * offset + DIVISOR / 2) / DIVISOR).clamp(0, 1023)
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Search {
    Baseline,
    Palette,
    Photo {
        options: PhotoSearchOptions,
        blocks: PhotoBlockOptions,
        residual: PhotoResidualOptions,
        chroma: PhotoChromaSearchOptions,
        chroma_angle_rate: Option<NonZeroU8>,
        chroma_ac_deltas: Option<[i8; 2]>,
    },
}

impl Search {
    fn photo(self) -> Option<PhotoSearchOptions> {
        match self {
            Self::Photo { options, .. } => Some(options),
            _ => None,
        }
    }

    fn chroma(self) -> PhotoChromaSearchOptions {
        match self {
            Self::Photo { chroma, .. } => chroma,
            _ => PhotoChromaSearchOptions {
                prediction: PhotoPredictionOptions {
                    max_color_span: 0,
                    luma_angle_rate: None,
                },
                spatial_rate: None,
                dc_deltas: [0; 2],
            },
        }
    }

    fn chroma_dc_deltas(self) -> [i8; 2] {
        self.chroma().dc_deltas.map(|delta| delta.clamp(-64, 63))
    }

    fn chroma_quantizers(self, qindex: u8) -> ChromaQuantizers {
        let ac = match self {
            Self::Photo {
                chroma_ac_deltas: Some(deltas),
                ..
            } => deltas.map(|delta| delta.clamp(-64, 63)),
            _ => [chroma_ac_delta(qindex) as i8; 2],
        };
        ChromaQuantizers {
            dc: self.chroma_dc_deltas(),
            ac,
        }
    }

    fn matrices(self) -> [PhotoMatrixLevel; 2] {
        self.photo()
            .map_or([PhotoMatrixLevel::Flat; 2], |options| options.matrices)
    }
}

#[derive(Clone, Copy)]
struct ChromaQuantizers {
    dc: [i8; 2],
    ac: [i8; 2],
}

impl ChromaQuantizers {
    fn separate_uv(self) -> bool {
        self.dc[0] != self.dc[1] || self.ac[0] != self.ac[1]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TileGrid {
    pub(super) sb_cols: usize,
    pub(super) sb_rows: usize,
    pub(super) cols_log2: u32,
    pub(super) rows_log2: u32,
    pub(super) tile_width_sb: usize,
    pub(super) tile_height_sb: usize,
    pub(super) tile_cols: usize,
    pub(super) tile_rows: usize,
}

fn tile_log2(blk_size: usize, target: usize) -> u32 {
    let mut k = 0u32;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

impl TileGrid {
    pub(super) fn for_frame(width: usize, height: usize) -> Self {
        let sb_cols = width.div_ceil(SUPERBLOCK);
        let sb_rows = height.div_ceil(SUPERBLOCK);
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, sb_cols * sb_rows));
        let mut cols_log2 = min_log2_cols;
        let mut rows_log2 = min_log2_tiles.saturating_sub(cols_log2);
        if rows_log2 > max_log2_rows {
            cols_log2 = (cols_log2 + rows_log2 - max_log2_rows).min(max_log2_cols);
            rows_log2 = max_log2_rows;
        }
        let (tile_width_sb, tile_height_sb) = loop {
            let tw = (sb_cols + (1usize << cols_log2) - 1) >> cols_log2;
            let th = (sb_rows + (1usize << rows_log2) - 1) >> rows_log2;
            if tw <= max_tile_width_sb && tw * th <= MAX_TILE_SUPERBLOCKS {
                break (tw, th);
            }
            if rows_log2 < max_log2_rows {
                rows_log2 += 1;
            } else if cols_log2 < max_log2_cols {
                cols_log2 += 1;
            } else {
                break (tw, th);
            }
        };
        let tile_cols = sb_cols.div_ceil(tile_width_sb);
        let tile_rows = sb_rows.div_ceil(tile_height_sb);
        Self {
            sb_cols,
            sb_rows,
            cols_log2,
            rows_log2,
            tile_width_sb,
            tile_height_sb,
            tile_cols,
            tile_rows,
        }
    }

    pub(super) fn num_tiles(self) -> usize {
        self.tile_cols * self.tile_rows
    }

    fn write_tile_info(self, bits: &mut Bits) {
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, self.sb_cols);
        let max_log2_cols = tile_log2(1, self.sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, self.sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, self.sb_cols * self.sb_rows));
        let min_log2_rows = min_log2_tiles.saturating_sub(self.cols_log2);

        bits.write(1, 1); // Uniform tile spacing.
        let mut k = min_log2_cols;
        while k < max_log2_cols {
            if k < self.cols_log2 {
                bits.write(1, 1);
                k += 1;
            } else {
                bits.write(0, 1);
                break;
            }
        }
        let mut k = min_log2_rows;
        while k < max_log2_rows {
            if k < self.rows_log2 {
                bits.write(1, 1);
                k += 1;
            } else {
                bits.write(0, 1);
                break;
            }
        }
        if self.cols_log2 > 0 || self.rows_log2 > 0 {
            bits.write(0, self.rows_log2 + self.cols_log2); // context_update_tile_id = 0
            bits.write(3, 2); // tile_size_bytes_minus_1 = 3 (4-byte LE sizes)
        }
    }

    pub(super) fn read_tile_info(
        bits: &mut HeaderBits<'_>,
        sb_cols: usize,
        sb_rows: usize,
    ) -> Result<(Self, usize), WriteError> {
        if !bits.flag()? {
            return Err(WriteError::UnsupportedSequence);
        }
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, sb_cols * sb_rows));
        let mut cols_log2 = min_log2_cols;
        while cols_log2 < max_log2_cols && bits.flag()? {
            cols_log2 += 1;
        }
        let min_log2_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_rows;
        while rows_log2 < max_log2_rows && bits.flag()? {
            rows_log2 += 1;
        }
        let tile_width_sb = (sb_cols + (1usize << cols_log2) - 1) >> cols_log2;
        let tile_height_sb = (sb_rows + (1usize << rows_log2) - 1) >> rows_log2;
        if tile_width_sb > max_tile_width_sb || tile_width_sb * tile_height_sb > MAX_TILE_SUPERBLOCKS
        {
            return Err(WriteError::UnsupportedSequence);
        }
        let tile_size_bytes = if cols_log2 > 0 || rows_log2 > 0 {
            let _context_update_tile_id = bits.get((rows_log2 + cols_log2) as usize)?;
            bits.get(2)? as usize + 1
        } else {
            0
        };
        let tile_cols = sb_cols.div_ceil(tile_width_sb);
        let tile_rows = sb_rows.div_ceil(tile_height_sb);
        Ok((
            Self {
                sb_cols,
                sb_rows,
                cols_log2,
                rows_log2,
                tile_width_sb,
                tile_height_sb,
                tile_cols,
                tile_rows,
            },
            tile_size_bytes,
        ))
    }

    pub(super) fn split_tiles<'a>(
        self,
        mut body: &'a [u8],
        tile_size_bytes: usize,
    ) -> Result<Vec<&'a [u8]>, DecodeError> {
        let total = self.num_tiles();
        if total == 1 {
            return Ok(vec![body]);
        }
        let (&flag_byte, rest) = body.split_first().ok_or(DecodeError::Bitstream)?;
        if flag_byte != 0 {
            return Err(DecodeError::Unsupported);
        }
        body = rest;
        let mut tiles = Vec::with_capacity(total);
        for index in 0..total {
            if index + 1 == total {
                if body.is_empty() {
                    return Err(DecodeError::Bitstream);
                }
                tiles.push(body);
            } else {
                let (len_bytes, rest) = body
                    .split_at_checked(tile_size_bytes)
                    .ok_or(DecodeError::Bitstream)?;
                let mut raw = 0u32;
                for (i, &b) in len_bytes.iter().enumerate() {
                    raw |= u32::from(b) << (8 * i);
                }
                let len = (raw as usize)
                    .checked_add(1)
                    .ok_or(DecodeError::Bitstream)?;
                let (tile, next) = rest.split_at_checked(len).ok_or(DecodeError::Bitstream)?;
                tiles.push(tile);
                body = next;
            }
        }
        Ok(tiles)
    }
}

fn encode_still(
    picture: Picture<'_>,
    qindex: u8,
    format: ColorFormat,
    search: Search,
) -> Result<Vec<u8>, EncodeError> {
    let sample = encode_av1_sample(picture, qindex, format, ColorPrimaries::Bt709, search)?;
    write_av1_still(&sample).map_err(EncodeError::Container)
}

fn encode_av1_sample(
    picture: Picture<'_>,
    qindex: u8,
    format: ColorFormat,
    primaries: ColorPrimaries,
    search: Search,
) -> Result<Vec<u8>, EncodeError> {
    let grid = TileGrid::for_frame(picture.width, picture.height);
    let mono = format.monochrome();
    let refinement = (qindex != 0)
        .then(|| search.photo().and_then(|options| options.refinement))
        .flatten();
    let adaptive = qindex != 0
        && refinement.is_none()
        && search
            .photo()
            .is_some_and(|options| options.coding.quantization.adaptive_quantization != 0);
    let mut filters = LoopFilters::new(qindex, refinement);
    let frame = if grid.num_tiles() == 1 {
        let optimize_filters = qindex != 0 && matches!(search, Search::Photo { .. });
        let tile = if optimize_filters {
            let mut deferred = Tile::new(picture, qindex, search, format).analyze_wavefront();
            let depth = if format.ten_bit() { 10 } else { 8 };
            filters = read_lossy::filters::optimize_loop_filters(
                &deferred.source,
                &mut deferred.recon,
                &deferred.blocks,
                [picture.width, picture.height],
                [deferred.coded_width, deferred.coded_height],
                depth,
                qindex,
                filters,
            );
            deferred.finish(filters.restoration.as_ref())
        } else {
            Tile::new(picture, qindex, search, format).encode()
        };
        let mut frame = frame_header(grid, qindex, adaptive, refinement, &filters, search, mono);
        frame.extend_from_slice(&tile);
        frame
    } else {
        let mut frame = frame_header(grid, qindex, adaptive, refinement, &filters, search, mono);
        frame.push(0); // tile_start_and_end_present_flag = 0 + 7 alignment zero bits
        let total = grid.num_tiles();
        let mut tile_specs = Vec::with_capacity(total);
        for tr in 0..grid.tile_rows {
            let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
            let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(picture.height - y0);
            for tc in 0..grid.tile_cols {
                let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
                let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(picture.width - x0);
                tile_specs.push((x0, y0, tile_w, tile_h));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let tiles: Vec<Vec<u8>> = tile_specs
            .into_par_iter()
            .map(|(x0, y0, tile_w, tile_h)| {
                let sub = picture.tile(x0, y0, tile_w, tile_h);
                Tile::new(sub, qindex, search, format).encode()
            })
            .collect();
        #[cfg(target_arch = "wasm32")]
        let tiles: Vec<Vec<u8>> = tile_specs
            .into_iter()
            .map(|(x0, y0, tile_w, tile_h)| {
                let sub = picture.tile(x0, y0, tile_w, tile_h);
                Tile::new(sub, qindex, search, format).encode()
            })
            .collect();
        for (index, tile) in tiles.iter().enumerate() {
            if index + 1 < total {
                let size_minus_1 = tile
                    .len()
                    .checked_sub(1)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or(EncodeError::Container(WriteError::FileTooLarge))?;
                frame.extend_from_slice(&size_minus_1.to_le_bytes());
            }
            frame.extend_from_slice(tile);
        }
        frame
    };
    let mut sample = Vec::with_capacity(frame.len() + 24);
    let sequence = sequence_header(
        picture.width as u32,
        picture.height as u32,
        format,
        primaries,
        filters.cdef,
        filters.restoration.is_some(),
        !mono && search.chroma_quantizers(qindex).separate_uv(),
    );
    obu(&mut sample, 1, &sequence);
    obu(&mut sample, 6, &frame);
    Ok(sample)
}

fn obu(output: &mut Vec<u8>, kind: u8, payload: &[u8]) {
    output.push((kind << 3) | 2);
    let mut left = payload.len();
    while left >= 128 {
        output.push(((left & 127) as u8) | 128);
        left >>= 7;
    }
    output.push(left as u8);
    output.extend_from_slice(payload);
}

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    bit: u8,
}

impl Bits {
    fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count == 32 || value < 1 << count);
        for shift in (0..count).rev() {
            if self.bit == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= (((value >> shift) & 1) as u8) << (7 - self.bit);
            self.bit = (self.bit + 1) & 7;
        }
    }

    fn write_quantizer_delta(&mut self, delta: i8) {
        self.write(u32::from(delta != 0), 1);
        if delta != 0 {
            self.write(u32::from(delta as u8 & 127), 7);
        }
    }
}

fn sequence_header(
    width: u32,
    height: u32,
    format: ColorFormat,
    primaries: ColorPrimaries,
    cdef: bool,
    restoration: bool,
    separate_uv: bool,
) -> Vec<u8> {
    let mut bits = Bits::default();
    let width_bits = (32 - (width - 1).leading_zeros()).max(1);
    let height_bits = (32 - (height - 1).leading_zeros()).max(1);
    let area = u64::from(width) * u64::from(height);
    let level = if width.min(height) < 16 || width > 16384 || height > 8704 || area > 35_651_584 {
        31 // Annex A maximum parameters.
    } else if width > 8192 || height > 4352 || area > 8_912_896 {
        16 // Level 6.0.
    } else {
        13 // Level 5.1.
    };
    let mono = format.monochrome();
    bits.write(if mono { 0 } else { 1 }, 3); // Profile 0 (Main) for monochrome, 1 (High) for 4:4:4.
    bits.write(3, 2); // Still picture and reduced still-picture header.
    bits.write(level, 5);
    bits.write(width_bits - 1, 4);
    bits.write(height_bits - 1, 4);
    bits.write(width - 1, width_bits);
    bits.write(height - 1, height_bits);
    bits.write(0, 4); // 64×64 superblocks; no intra filters or superresolution.
    bits.write(u32::from(cdef), 1);
    bits.write(u32::from(restoration), 1);
    bits.write(u32::from(format.ten_bit()), 1);
    if mono {
        bits.write(1, 1); // mono_chrome = 1
        bits.write(0, 1); // color_description_present_flag = 0 (unspecified CICP for alpha)
        bits.write(1, 1); // color_range = 1 (full range)
    } else {
        bits.write(1, 1); // Explicit CICP color description.
        bits.write(primaries.code(), 8);
        bits.write(13, 8); // sRGB transfer.
        bits.write(format.matrix(), 8);
        if !(format == ColorFormat::Rgb && primaries == ColorPrimaries::Bt709) {
            bits.write(1, 1); // Full range.
        }
        bits.write(u32::from(separate_uv), 1);
    }
    bits.write(0, 1); // No film grain.
    bits.write(1, 1); // Trailing bits for the sequence header OBU.
    bits.bytes
}

#[derive(Clone)]
pub(in crate::encode) struct LoopFilters {
    pub(in crate::encode) y_v: u32,
    pub(in crate::encode) y_h: u32,
    pub(in crate::encode) u: u32,
    pub(in crate::encode) v: u32,
    pub(in crate::encode) sharpness: u32,
    pub(in crate::encode) cdef: bool,
    pub(in crate::encode) cdef_damping: u32,
    pub(in crate::encode) cdef_y_pri: u32,
    pub(in crate::encode) cdef_y_sec: u32,
    pub(in crate::encode) cdef_uv_pri: u32,
    pub(in crate::encode) cdef_uv_sec: u32,
    pub(in crate::encode) restoration: Option<read_lossy::filters::RestorationPlan>,
}

impl LoopFilters {
    fn new(qindex: u8, refinement: Option<PhotoRefinement>) -> Self {
        let q = u32::from(qindex);
        let level = (q / 4).min(50);
        let u_percent =
            refinement.map_or(100, |options| u32::from(options.chroma_u_deblock_percent));
        Self {
            y_v: level,
            y_h: level,
            u: (level / 2 * u_percent / 100).min(63),
            v: level / 2,
            sharpness: 0,
            cdef: qindex != 0 && refinement.is_none_or(|options| options.cdef),
            cdef_damping: q / 64,
            cdef_y_pri: q / 21,
            cdef_y_sec: u32::from(q >= 64),
            cdef_uv_pri: q / 32,
            cdef_uv_sec: u32::from(q >= 96),
            restoration: None,
        }
    }
}

fn frame_header(
    grid: TileGrid,
    qindex: u8,
    adaptive: bool,
    refinement: Option<PhotoRefinement>,
    filters: &LoopFilters,
    search: Search,
    mono: bool,
) -> Vec<u8> {
    let mut bits = Bits::default();
    bits.write(0, 1); // Adapt tile CDFs.
    bits.write(u32::from(qindex == 0), 1); // Screen tools for the lossless palette.
    if qindex == 0 {
        bits.write(1, 1); // Integer motion vectors.
    }
    bits.write(0, 1); // Render size is the coded size.
    if qindex == 0 {
        bits.write(0, 1); // No intra block copy.
    }
    grid.write_tile_info(&mut bits);
    bits.write(u32::from(qindex), 8);
    bits.write_quantizer_delta(0); // Luma DC.
    let separate_uv = if mono {
        false
    } else {
        let quantizers = search.chroma_quantizers(qindex);
        let [u_dc, v_dc] = quantizers.dc;
        let [u_ac, v_ac] = quantizers.ac;
        let separate_uv = quantizers.separate_uv();
        if separate_uv {
            bits.write(1, 1); // Separate deltas for U and V.
        }
        bits.write_quantizer_delta(u_dc);
        bits.write_quantizer_delta(u_ac);
        if separate_uv {
            bits.write_quantizer_delta(v_dc);
            bits.write_quantizer_delta(v_ac);
        }
        separate_uv
    };
    let matrix = search.matrices();
    let uses_matrix = if mono {
        matrix[0] != PhotoMatrixLevel::Flat
    } else {
        matrix != [PhotoMatrixLevel::Flat; 2]
    };
    bits.write(u32::from(uses_matrix), 1);
    if uses_matrix {
        let [y, uv] = matrix;
        bits.write(y as u32, 4);
        // AV1 §5.9.12: qm_u is always coded when using_qmatrix == 1, even for monochrome.
        bits.write(if mono { 0 } else { uv as u32 }, 4);
        if separate_uv {
            bits.write(uv as u32, 4);
        }
    }
    bits.write(u32::from(refinement.is_some()), 1);
    if let Some(options) = refinement {
        segments::Segments::write_header_features(&mut bits, qindex, options);
    }
    if qindex == 0 {
        bits.write(0, 1); // Default transform set. Lossless selects 4×4 WHT.
    } else {
        bits.write(u32::from(adaptive), 1); // Delta-Q present.
        if adaptive {
            bits.write(aq::SHIFT, 2);
            bits.write(0, 1); // No loop-filter deltas.
        }
        bits.write(filters.y_v, 6);
        bits.write(filters.y_h, 6);
        if !mono && (filters.y_v | filters.y_h) != 0 {
            bits.write(filters.u, 6);
            bits.write(filters.v, 6);
        }
        bits.write(filters.sharpness, 3);
        bits.write(0, 1); // Loop-filter delta flag.
        if filters.cdef {
            bits.write(filters.cdef_damping, 2); // CDEF damping minus three.
            bits.write(0, 2); // One strength shared by all superblocks.
            bits.write(filters.cdef_y_pri, 4); // Primary and secondary luma strength.
            bits.write(filters.cdef_y_sec, 2);
            if !mono {
                bits.write(filters.cdef_uv_pri, 4); // Primary and secondary chroma strength.
                bits.write(filters.cdef_uv_sec, 2);
            }
        }
        if let Some(lr) = &filters.restoration {
            let planes = if mono { 1 } else { 3 };
            for p in 0..planes {
                bits.write(if lr.enabled[p] { 2 } else { 0 }, 2);
            }
            if lr.any_enabled() {
                bits.write(u32::from(lr.unit_size > 64), 1);
                if lr.unit_size > 64 {
                    bits.write(u32::from(lr.unit_size > 128), 1);
                }
            }
        }
        bits.write(0, 1); // Largest available transform.
        bits.write(1, 1); // Reduced intra transform set.
    }
    bits.bytes
}

fn chroma_ac_delta(qindex: u8) -> u8 {
    qindex / 8
}

#[derive(Clone, Copy)]
struct Picture<'a> {
    rgba: &'a [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    alpha_only: bool,
}

impl<'a> Picture<'a> {
    fn new(rgba: &'a [u8], width: u32, height: u32) -> Result<Self, EncodeError> {
        let pic = Self::new_rgba(rgba, width, height)?;
        if pic.has_transparency() {
            return Err(EncodeError::Transparency);
        }
        Ok(pic)
    }

    fn new_rgba(rgba: &'a [u8], width: u32, height: u32) -> Result<Self, EncodeError> {
        let width = width as usize;
        let height = height as usize;
        if !(1..=MAX_FRAME_SIDE).contains(&width) || !(1..=MAX_FRAME_SIDE).contains(&height) {
            return Err(EncodeError::Dimensions);
        }
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(EncodeError::Dimensions)?;
        if rgba.len() != expected {
            return Err(EncodeError::SampleCount);
        }
        Ok(Self {
            rgba,
            stride: width,
            x0: 0,
            y0: 0,
            width,
            height,
            alpha_only: false,
        })
    }

    fn has_transparency(self) -> bool {
        self.rgba.chunks_exact(4).any(|pixel| pixel[3] != 255)
    }

    fn as_alpha(self) -> Self {
        Self {
            alpha_only: true,
            ..self
        }
    }

    fn tile(self, x0: usize, y0: usize, width: usize, height: usize) -> Self {
        Self {
            x0: self.x0 + x0,
            y0: self.y0 + y0,
            width,
            height,
            ..self
        }
    }

    fn gbr(self, x: usize, y: usize) -> [u8; 3] {
        let x = self.x0 + x.min(self.width - 1);
        let y = self.y0 + y.min(self.height - 1);
        let at = (y * self.stride + x) * 4;
        if self.alpha_only {
            let a = self.rgba[at + 3];
            [a, 128, 128]
        } else {
            [self.rgba[at + 1], self.rgba[at + 2], self.rgba[at]]
        }
    }

    fn yuv(self, x: usize, y: usize) -> [i32; 3] {
        rgb_to_yuv(self.gbr(x, y))
    }

    fn dc4<const C: usize>(
        self,
        x: usize,
        y: usize,
        plane: &impl Fn([u8; 3]) -> [u8; C],
    ) -> [u8; C] {
        let samples = 4 * (usize::from(y > 0) + usize::from(x > 0));
        if samples == 0 {
            return [128; C];
        }
        let mut sum = [0usize; C];
        for i in 0..4 {
            if y > 0 {
                let values = plane(self.gbr(x + i, y - 1));
                for (total, value) in sum.iter_mut().zip(values) {
                    *total += usize::from(value);
                }
            }
            if x > 0 {
                let values = plane(self.gbr(x - 1, y + i));
                for (total, value) in sum.iter_mut().zip(values) {
                    *total += usize::from(value);
                }
            }
        }
        sum.map(|total| ((total + samples / 2) / samples) as u8)
    }
}

fn rgb_to_yuv(gbr: [u8; 3]) -> [i32; 3] {
    let [g, b, r] = gbr.map(i32::from);
    let y = (3483 * r + 11718 * g + 1183 * b + 8192) >> 14;
    let u = ((-1877 * r - 6315 * g + 8192 * b + 8192) >> 14) + 128;
    let v = ((8192 * r - 7441 * g - 751 * b + 8192) >> 14) + 128;
    [y, u.min(255), v.min(255)]
}

/// Contiguous green (or alpha) plane padded by 1 sample on right and bottom
/// so curvature/variance kernels read neighbors without per-pixel clamping.
pub(super) struct GreenPlane {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) stride: usize,
    pub(super) data: Vec<u8>,
}

/// Pre-converted contiguous planar Y/U/V + Green source planes for a tile.
pub(super) struct SourcePlanes {
    pub(super) coded_width: usize,
    pub(super) mono: bool,
    pub(super) y: Vec<i16>,
    pub(super) u: Vec<i16>,
    pub(super) v: Vec<i16>,
    pub(super) green: GreenPlane,
}

impl SourcePlanes {
    fn new(picture: Picture<'_>, coded_width: usize, coded_height: usize, format: ColorFormat) -> Self {
        let width = picture.width;
        let height = picture.height;
        let green_stride = width + 1;
        let mut green_data = vec![0u8; green_stride * (height + 1)];
        let mono = format.monochrome();
        let mut y_plane = vec![0i16; coded_width * coded_height];
        let (mut u_plane, mut v_plane) = if mono {
            (Vec::new(), Vec::new())
        } else {
            (
                vec![0i16; coded_width * coded_height],
                vec![0i16; coded_width * coded_height],
            )
        };

        const DIVISOR_10: u32 = 85 * 16384;
        const SHIFT_10: u32 = 32 + DIVISOR_10.ilog2();
        const MUL_10: u64 = ((1u64 << SHIFT_10) + DIVISOR_10 as u64 - 1) / DIVISOR_10 as u64;

        let convert_ten = |r: i32, g: i32, b: i32, coeffs: &[[i32; 3]; 3]| -> [i16; 3] {
            const DIV_I: i32 = DIVISOR_10 as i32;
            let eval = |plane: usize| -> i16 {
                let [kr, kg, kb] = coeffs[plane];
                let raw = kr * r + kg * g + kb * b;
                let offset = if plane == 0 { 0 } else { 512 };
                let num = raw * 341 + DIV_I * offset + DIV_I / 2;
                let q = ((u64::from(num as u32) * MUL_10) >> SHIFT_10) as i32;
                q.clamp(0, 1023) as i16
            };
            [eval(0), eval(1), eval(2)]
        };

        let pic_stride = picture.stride;
        let x0 = picture.x0;
        let y0 = picture.y0;
        let rgba = picture.rgba;
        let alpha_only = picture.alpha_only;

        if mono {
            let fill_mono_row = |(row_idx, (g_row, y_row)): (usize, (&mut [u8], &mut [i16]))| {
                let src_base = ((y0 + row_idx) * pic_stride + x0) * 4;
                let chan = if alpha_only { 3 } else { 1 };
                for x in 0..width {
                    let s = rgba[src_base + x * 4 + chan];
                    g_row[x] = s;
                    y_row[x] = i16::from(s);
                }
                let last = g_row[width - 1];
                g_row[width] = last;
                y_row[width..].fill(i16::from(last));
            };
            #[cfg(not(target_arch = "wasm32"))]
            if height >= 64 {
                green_data[..height * green_stride]
                    .par_chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_mono_row);
            } else {
                green_data[..height * green_stride]
                    .chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_mono_row);
            }
            #[cfg(target_arch = "wasm32")]
            green_data[..height * green_stride]
                .chunks_exact_mut(green_stride)
                .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .enumerate()
                .for_each(fill_mono_row);
        } else {
            const COEFFS_601: [[i32; 3]; 3] = [
                [4899, 9617, 1868],
                [-2765, -5427, 8192],
                [8192, -6860, -1332],
            ];
            const COEFFS_709: [[i32; 3]; 3] = [
                [3483, 11718, 1183],
                [-1877, -6315, 8192],
                [8192, -7441, -751],
            ];
            let fill_color_row = |(row_idx, (((g_row, y_row), u_row), v_row)): (
                usize,
                (((&mut [u8], &mut [i16]), &mut [i16]), &mut [i16]),
            )| {
                let src_base = ((y0 + row_idx) * pic_stride + x0) * 4;
                let src_row = &rgba[src_base..src_base + width * 4];
                match format {
                    ColorFormat::Bt601Ten => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            g_row[x] = px[1];
                            let [yv, uv, vv] = convert_ten(
                                i32::from(px[0]),
                                i32::from(px[1]),
                                i32::from(px[2]),
                                &COEFFS_601,
                            );
                            y_row[x] = yv;
                            u_row[x] = uv;
                            v_row[x] = vv;
                        }
                    }
                    ColorFormat::Bt709Ten => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            g_row[x] = px[1];
                            let [yv, uv, vv] = convert_ten(
                                i32::from(px[0]),
                                i32::from(px[1]),
                                i32::from(px[2]),
                                &COEFFS_709,
                            );
                            y_row[x] = yv;
                            u_row[x] = uv;
                            v_row[x] = vv;
                        }
                    }
                    _ => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            let r = i32::from(px[0]);
                            let g = i32::from(px[1]);
                            let b = i32::from(px[2]);
                            g_row[x] = px[1];
                            y_row[x] = ((3483 * r + 11718 * g + 1183 * b + 8192) >> 14) as i16;
                            u_row[x] =
                                ((((-1877 * r - 6315 * g + 8192 * b + 8192) >> 14) + 128).min(255))
                                    as i16;
                            v_row[x] =
                                ((((8192 * r - 7441 * g - 751 * b + 8192) >> 14) + 128).min(255))
                                    as i16;
                        }
                    }
                }
                g_row[width] = g_row[width - 1];
                let ly = y_row[width - 1];
                let lu = u_row[width - 1];
                let lv = v_row[width - 1];
                y_row[width..].fill(ly);
                u_row[width..].fill(lu);
                v_row[width..].fill(lv);
            };
            #[cfg(not(target_arch = "wasm32"))]
            if height >= 64 {
                green_data[..height * green_stride]
                    .par_chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .zip(u_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .zip(v_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_color_row);
            } else {
                green_data[..height * green_stride]
                    .chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .zip(u_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .zip(v_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_color_row);
            }
            #[cfg(target_arch = "wasm32")]
            green_data[..height * green_stride]
                .chunks_exact_mut(green_stride)
                .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .zip(u_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .zip(v_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .enumerate()
                .for_each(fill_color_row);
        }

        // Pad the extra bottom row of green_data and any bottom padding rows of Y/U/V.
        let last_g = (height - 1) * green_stride;
        green_data.copy_within(last_g..last_g + green_stride, height * green_stride);
        if height < coded_height {
            let last_y = (height - 1) * coded_width;
            for r in height..coded_height {
                y_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                if !mono {
                    u_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                    v_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                }
            }
        }

        Self {
            coded_width,
            mono,
            y: y_plane,
            u: u_plane,
            v: v_plane,
            green: GreenPlane {
                width,
                height,
                stride: green_stride,
                data: green_data,
            },
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Mode {
    #[default]
    Dc = 0,
    Vertical = 1,
    Horizontal = 2,
    D45 = 3,
    D135 = 4,
    D113 = 5,
    D157 = 6,
    D203 = 7,
    D67 = 8,
    Smooth = 9,
    SmoothVertical = 10,
    SmoothHorizontal = 11,
    Paeth = 12,
}

impl Mode {
    fn symbol(self) -> usize {
        self as usize
    }

    fn angle_context(self) -> Option<usize> {
        match self {
            Self::Vertical => Some(0),
            Self::Horizontal => Some(1),
            Self::D45 => Some(2),
            Self::D135 => Some(3),
            Self::D113 => Some(4),
            Self::D157 => Some(5),
            Self::D203 => Some(6),
            Self::D67 => Some(7),
            _ => None,
        }
    }

    fn luma_context(self) -> usize {
        // AV1 §9.3 Intra_Mode_Context[13].
        match self {
            Self::Dc | Self::Smooth | Self::Paeth => 0,
            Self::Vertical | Self::SmoothVertical => 1,
            Self::Horizontal | Self::SmoothHorizontal => 2,
            Self::D45 | Self::D67 => 3,
            Self::D135 | Self::D113 | Self::D157 | Self::D203 => 4,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct EncodedBlock {
    segment: u8,
    width: usize,
    height: usize,
    luma: Mode,
    palettes: Palettes,
    skip: bool,
}

#[derive(Clone, Copy, Default)]
struct Coding {
    segment: u8,
    luma: Mode,
    luma_angle_delta: i8,
    chroma: Mode,
    chroma_angle_delta: i8,
    palettes: Palettes,
    skip: bool,
}

struct Block<'a> {
    picture: Picture<'a>,
    x: usize,
    y: usize,
    block_width: usize,
    block_height: usize,
    width: usize,
    height: usize,
}

impl<'a> Block<'a> {
    fn new(
        picture: Picture<'a>,
        x: usize,
        y: usize,
        block_width: usize,
        block_height: usize,
    ) -> Self {
        Self {
            picture,
            x,
            y,
            block_width,
            block_height,
            width: block_width.min(picture.width - x),
            height: block_height.min(picture.height - y),
        }
    }

    fn palette_cost(&self, coding: &Coding) -> u32 {
        let luma = coding.palettes.y.as_ref().map_or(0, |palette| {
            8 + 6 * palette.size() as u32 + self.index_cost(|[y, _, _]| [y])
        });
        let chroma = coding.palettes.uv.as_ref().map_or(0, |palette| {
            8 + 13 * palette.size() as u32 + self.index_cost(|[_, u, v]| [u, v])
        });
        8 + luma + chroma
    }

    fn index_cost<const C: usize>(&self, plane: impl Fn([u8; 3]) -> [u8; C]) -> u32 {
        let sample = |x, y| plane(self.picture.gbr(self.x + x, self.y + y));
        let mut cost = 0;
        for y in 0..self.height {
            for x in 0..self.width {
                let value = sample(x, y);
                let left = x != 0 && sample(x - 1, y) == value;
                let above = y != 0 && sample(x, y - 1) == value;
                cost += match (left, above) {
                    (true, true) => 0,
                    (false, false) => 3,
                    _ => 1,
                };
            }
        }
        cost
    }

    fn predict_exactly(&self) -> Option<Coding> {
        let (luma, y) = self.choose(|[g, _, _]| [g])?;
        let (chroma, uv) = if self.picture.alpha_only {
            (Mode::Dc, None)
        } else {
            self.choose(|[_, b, r]| [b, r])?
        };
        Some(Coding {
            luma,
            chroma,
            palettes: Palettes { y, uv },
            skip: true,
            ..Coding::default()
        })
    }

    fn choose_small_block(&self) -> (Coding, Option<[[[i32; 16]; 4]; 3]>) {
        let exact = self.predict_exactly();
        // An 8×8 map often reuses its neighbors. Budget half a bit per
        // pixel for the map plus the color table for each coded plane group.
        let palette_cost = exact.map_or(0, |coding| {
            let y = coding.palettes.y.map_or(0, |p| 32 + 5 * p.size() as u32);
            let uv = coding.palettes.uv.map_or(0, |p| 32 + 13 * p.size() as u32);
            y + uv
        });
        if let Some(coding) = exact.filter(|_| palette_cost == 0) {
            return (coding, None);
        }
        let (luma, luma_cost, luma_wht) = self.residual_mode_single(0);
        let (chroma, chroma_cost, u_wht, v_wht) = if self.picture.alpha_only {
            (Mode::Dc, 0, [[0; 16]; 4], [[0; 16]; 4])
        } else {
            self.residual_mode_chroma()
        };
        if let Some(coding) = exact.filter(|_| palette_cost <= luma_cost + chroma_cost) {
            return (coding, None);
        }
        (
            Coding {
                luma,
                chroma,
                ..Coding::default()
            },
            Some([luma_wht, u_wht, v_wht]),
        )
    }

    fn plane_wht(&self, plane: usize, mode: Mode) -> (u32, [[i32; 16]; 4]) {
        let mut bits = 0u32;
        let mut coeffs = [[0i32; 16]; 4];
        let mut idx = 0;
        for y in (self.y..self.y + MIN_BLOCK).step_by(TRANSFORM) {
            for x in (self.x..self.x + MIN_BLOCK).step_by(TRANSFORM) {
                let (b, c) = residual::estimate_with_coeffs(self.residuals(plane, mode, x, y));
                bits += b;
                coeffs[idx] = c;
                idx += 1;
            }
        }
        (bits, coeffs)
    }

    fn residual_mode_single(&self, plane: usize) -> (Mode, u32, [[i32; 16]; 4]) {
        let (mut best, mut best_coeffs) = self.plane_wht(plane, Mode::Dc);
        let mut selected = Mode::Dc;
        if self.y > 0 {
            let (bits, coeffs) = self.plane_wht(plane, Mode::Vertical);
            let total = 4 + bits;
            if total < best {
                selected = Mode::Vertical;
                best = total;
                best_coeffs = coeffs;
            }
        }
        if self.x > 0 {
            let (bits, coeffs) = self.plane_wht(plane, Mode::Horizontal);
            let total = 4 + bits;
            if total < best {
                return (Mode::Horizontal, total, coeffs);
            }
        }
        (selected, best, best_coeffs)
    }

    fn residual_mode_chroma(&self) -> (Mode, u32, [[i32; 16]; 4], [[i32; 16]; 4]) {
        let eval = |mode| {
            let base = if mode == Mode::Dc { 0 } else { 4 };
            let (bu, cu) = self.plane_wht(1, mode);
            let (bv, cv) = self.plane_wht(2, mode);
            (base + bu + bv, cu, cv)
        };
        let mut selected = Mode::Dc;
        let (mut best, mut best_u, mut best_v) = eval(Mode::Dc);
        if self.y > 0 {
            let (bits, cu, cv) = eval(Mode::Vertical);
            if bits < best {
                selected = Mode::Vertical;
                best = bits;
                best_u = cu;
                best_v = cv;
            }
        }
        if self.x > 0 {
            let (bits, cu, cv) = eval(Mode::Horizontal);
            if bits < best {
                return (Mode::Horizontal, bits, cu, cv);
            }
        }
        (selected, best, best_u, best_v)
    }

    fn residuals(&self, plane: usize, mode: Mode, x: usize, y: usize) -> [i16; 16] {
        let dc = if mode == Mode::Dc {
            self.picture.dc4(x, y, &|gbr| [gbr[plane]])[0]
        } else {
            0
        };
        std::array::from_fn(|index| {
            let i = x + index % TRANSFORM;
            let j = y + index / TRANSFORM;
            let predicted = match mode {
                Mode::Dc => dc,
                Mode::Vertical => self.picture.gbr(i, y - 1)[plane],
                Mode::Horizontal => self.picture.gbr(x - 1, j)[plane],
                _ => unreachable!("lossless transforms use spatial modes"),
            };
            i16::from(self.picture.gbr(i, j)[plane]) - i16::from(predicted)
        })
    }

    fn choose<const C: usize>(
        &self,
        plane: impl Fn([u8; 3]) -> [u8; C],
    ) -> Option<(Mode, Option<Palette<C>>)> {
        // An accepted block reconstructs the source exactly, so the original
        // pixels preceding this block are also its reconstructed reference.
        let above = self.y > 0;
        let left = self.x > 0;
        // Lossless coding predicts each 4×4 transform, even with skipped
        // coefficients. One average across the whole block is insufficient.
        if self.matches_dc(&plane) {
            return Some((Mode::Dc, None));
        }
        let matches = |predict: &dyn Fn(usize, usize) -> [u8; C]| {
            (0..self.height).all(|j| {
                (0..self.width)
                    .all(|i| plane(self.picture.gbr(self.x + i, self.y + j)) == predict(i, j))
            })
        };
        if above && matches(&|i, _| plane(self.picture.gbr(self.x + i, self.y - 1))) {
            return Some((Mode::Vertical, None));
        }
        if left && matches(&|_, j| plane(self.picture.gbr(self.x - 1, self.y + j))) {
            return Some((Mode::Horizontal, None));
        }

        Palette::collect(self.width, self.height, |i, j| {
            plane(self.picture.gbr(self.x + i, self.y + j))
        })
        .map(|palette| (Mode::Dc, Some(palette)))
    }

    fn matches_dc<const C: usize>(&self, plane: &impl Fn([u8; 3]) -> [u8; C]) -> bool {
        for y in (0..self.height).step_by(TRANSFORM) {
            for x in (0..self.width).step_by(TRANSFORM) {
                let dc = self.picture.dc4(self.x + x, self.y + y, plane);
                for j in y..(y + TRANSFORM).min(self.height) {
                    for i in x..(x + TRANSFORM).min(self.width) {
                        if plane(self.picture.gbr(self.x + i, self.y + j)) != dc {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
enum Partition {
    Keep,
    Horizontal,
    Vertical,
    Split,
}

fn split_probability(cdf: &[u16], has_rows: bool) -> u16 {
    let members = if has_rows {
        [1, 3, 4, 5, 6, 8]
    } else {
        [2, 3, 4, 6, 7, 9]
    };
    members
        .into_iter()
        .map(|symbol| cdf[symbol] - cdf[symbol - 1])
        .sum()
}

struct Tile<'a> {
    picture: Picture<'a>,
    coded_width: usize,
    coded_height: usize,
    qindex: u8,
    search: Search,
    format: ColorFormat,
    mono: bool,
    rectangles: bool,
    rd_partition: bool,
    source: Option<Arc<SourcePlanes>>,
    superblock_q: Option<aq::SuperblockQuantizers>,
    segments: Option<segments::Segments>,
    blocks: Vec<EncodedBlock>,
    writer: RangeWriter,
    palette: Box<PaletteCoder>,
    residual: Option<Box<ResidualCoder>>,
    quantized: Option<Box<QuantizedTile>>,
    partition_8: [[u16; 5]; 4],
    partitions: [[[u16; 11]; 4]; 3],
    skip: [[u16; 3]; 3],
    luma: [[[u16; 14]; 5]; 5],
    chroma: [[u16; 14]; 3],
    chroma_with_cfl: [[u16; 15]; 13],
    angle: [[u16; 8]; 8],
}

impl<'a> Tile<'a> {
    fn new(picture: Picture<'a>, qindex: u8, search: Search, format: ColorFormat) -> Self {
        let cols = picture.width.div_ceil(MIN_BLOCK);
        let rows = picture.height.div_ceil(MIN_BLOCK);
        let coded_width = cols * MIN_BLOCK;
        let coded_height = rows * MIN_BLOCK;
        let options = search.photo();
        let coding = options.map(|options| options.coding);
        let photo = coding.map(|coding| coding.quantization);
        let source = (qindex != 0)
            .then(|| Arc::new(SourcePlanes::new(picture, coded_width, coded_height, format)));
        let segments = source
            .as_ref()
            .and_then(|src| {
                options
                    .and_then(|options| options.refinement)
                    .map(|options| segments::Segments::new(&src.green, qindex, options))
            });
        let superblock_q = source
            .as_ref()
            .and_then(|src| {
                photo
                    .filter(|_| segments.is_none())
                    .filter(|options| options.adaptive_quantization != 0)
                    .map(|options| {
                        aq::SuperblockQuantizers::new(
                            &src.green,
                            qindex,
                            options.adaptive_quantization,
                        )
                    })
            });
        Self {
            picture,
            coded_width,
            coded_height,
            qindex,
            search,
            format,
            mono: format.monochrome(),
            rectangles: search == Search::Palette,
            rd_partition: coding.is_some_and(|options| options.partition_search),
            source,
            superblock_q,
            segments,
            blocks: vec![EncodedBlock::default(); cols * rows],
            writer: RangeWriter::new(),
            palette: Box::new(PaletteCoder::new()),
            residual: (qindex == 0)
                .then(|| Box::new(ResidualCoder::new(coded_width, coded_height))),
            quantized: (qindex != 0).then(|| {
                Box::new(QuantizedTile::new_for_entropy(
                    coded_width,
                    coded_height,
                    qindex,
                    format,
                    search,
                ))
            }),
            partition_8: probability::PARTITION_8,
            partitions: [
                probability::PARTITION_16,
                probability::PARTITION_32,
                probability::PARTITION_64,
            ],
            skip: probability::SKIP,
            luma: probability::LUMA,
            chroma: probability::CHROMA,
            chroma_with_cfl: probability::CHROMA_WITH_CFL,
            angle: probability::ANGLE,
        }
    }

    fn encode(mut self) -> Vec<u8> {
        if let Some(source) = self.source.clone() {
            let sb_cols = self.picture.width.div_ceil(SUPERBLOCK);
            let sb_rows = self.picture.height.div_ceil(SUPERBLOCK);
            let total_sb = sb_cols * sb_rows;
            let mut bottom_rows = vec![[[0i16; 3]; 64]; total_sb];
            let mut right_cols = vec![[[0i16; 3]; 64]; total_sb];
            let mut ready: Vec<Option<Vec<PartitionOp>>> = (0..total_sb).map(|_| None).collect();
            let mut next_write = 0usize;

            let picture = self.picture;
            let coded_width = self.coded_width;
            let coded_height = self.coded_height;
            let base_q = self.qindex;
            let format = self.format;
            let search = self.search;
            let rd_partition = self.rd_partition;

            let max_wave = 2 * (sb_rows - 1) + (sb_cols - 1);
            for wave in 0..=max_wave {
                let sy_min = wave.saturating_sub(sb_cols - 1).div_ceil(2);
                let sy_max = (wave / 2).min(sb_rows - 1);
                let run_sb = |sy: usize| {
                    let sx = wave - 2 * sy;
                    let idx = sy * sb_cols + sx;
                    let sb_q = self
                        .superblock_q
                        .as_ref()
                        .map_or(base_q, |aq| aq.target(idx));
                    let top = (sy > 0).then(|| &bottom_rows[(sy - 1) * sb_cols + sx]);
                    let top_right = (sy > 0 && sx + 1 < sb_cols)
                        .then(|| &bottom_rows[(sy - 1) * sb_cols + (sx + 1)]);
                    let left = (sx > 0).then(|| &right_cols[sy * sb_cols + (sx - 1)]);
                    let corner = (sx > 0 && sy > 0)
                        .then(|| bottom_rows[(sy - 1) * sb_cols + (sx - 1)][63]);
                    let mut worker = QuantizedTile::new_for_superblock(
                        Arc::clone(&source),
                        coded_width,
                        coded_height,
                        picture.width,
                        picture.height,
                        sb_q,
                        format,
                        search,
                        sx * SUPERBLOCK,
                        sy * SUPERBLOCK,
                        top,
                        top_right,
                        left,
                        corner,
                    );
                    let mut ops = Vec::with_capacity(64);
                    worker.analyze_partition(
                        picture,
                        sx * SUPERBLOCK,
                        sy * SUPERBLOCK,
                        SUPERBLOCK,
                        coded_width,
                        coded_height,
                        rd_partition,
                        self.segments.as_ref(),
                        &mut ops,
                    );
                    let (bottom, right) = worker.extract_borders();
                    (idx, bottom, right, ops)
                };

                #[cfg(not(target_arch = "wasm32"))]
                let wave_results: Vec<_> = if sy_max > sy_min {
                    (sy_min..=sy_max).into_par_iter().map(run_sb).collect()
                } else {
                    (sy_min..=sy_max).map(run_sb).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let wave_results: Vec<_> = (sy_min..=sy_max).map(run_sb).collect();

                for (idx, bottom, right, ops) in wave_results {
                    bottom_rows[idx] = bottom;
                    right_cols[idx] = right;
                    ready[idx] = Some(ops);
                }
                while next_write < total_sb {
                    let Some(ops) = ready[next_write].take() else {
                        break;
                    };
                    if let Some(quantizers) = &mut self.superblock_q {
                        quantizers.advance();
                    }
                    self.write_superblock_ops(ops);
                    next_write += 1;
                }
            }
            debug_assert_eq!(next_write, total_sb);
            return self.writer.finish();
        }

        for y in (0..self.picture.height).step_by(SUPERBLOCK) {
            for x in (0..self.picture.width).step_by(SUPERBLOCK) {
                self.partition(x, y, SUPERBLOCK);
            }
        }
        self.writer.finish()
    }

    fn analyze_wavefront(self) -> DeferredTile<'a> {
        let source = self
            .source
            .clone()
            .expect("analyze_wavefront requires lossy photo source");
        let sb_cols = self.picture.width.div_ceil(SUPERBLOCK);
        let sb_rows = self.picture.height.div_ceil(SUPERBLOCK);
        let total_sb = sb_cols * sb_rows;
        let mut bottom_rows = vec![[[0i16; 3]; 64]; total_sb];
        let mut right_cols = vec![[[0i16; 3]; 64]; total_sb];
        let mut all_ops: Vec<Option<Vec<PartitionOp>>> = (0..total_sb).map(|_| None).collect();
        let mut full_recon = vec![[0u16; 3]; self.coded_width * self.coded_height];
        let block_stride = self.coded_width / MIN_BLOCK;
        let mut blocks = vec![EncodedBlock::default(); block_stride * (self.coded_height / MIN_BLOCK)];

        let picture = self.picture;
        let coded_width = self.coded_width;
        let coded_height = self.coded_height;
        let base_q = self.qindex;
        let format = self.format;
        let search = self.search;
        let rd_partition = self.rd_partition;

        let max_wave = 2 * (sb_rows - 1) + (sb_cols - 1);
        for wave in 0..=max_wave {
            let sy_min = wave.saturating_sub(sb_cols - 1).div_ceil(2);
            let sy_max = (wave / 2).min(sb_rows - 1);
            let run_sb = |sy: usize| {
                let sx = wave - 2 * sy;
                let idx = sy * sb_cols + sx;
                let sb_q = self
                    .superblock_q
                    .as_ref()
                    .map_or(base_q, |aq| aq.target(idx));
                let top = (sy > 0).then(|| &bottom_rows[(sy - 1) * sb_cols + sx]);
                let top_right = (sy > 0 && sx + 1 < sb_cols)
                    .then(|| &bottom_rows[(sy - 1) * sb_cols + (sx + 1)]);
                let left = (sx > 0).then(|| &right_cols[sy * sb_cols + (sx - 1)]);
                let corner = (sx > 0 && sy > 0)
                    .then(|| bottom_rows[(sy - 1) * sb_cols + (sx - 1)][63]);
                let mut worker = QuantizedTile::new_for_superblock(
                    Arc::clone(&source),
                    coded_width,
                    coded_height,
                    picture.width,
                    picture.height,
                    sb_q,
                    format,
                    search,
                    sx * SUPERBLOCK,
                    sy * SUPERBLOCK,
                    top,
                    top_right,
                    left,
                    corner,
                );
                let mut ops = Vec::with_capacity(64);
                worker.analyze_partition(
                    picture,
                    sx * SUPERBLOCK,
                    sy * SUPERBLOCK,
                    SUPERBLOCK,
                    coded_width,
                    coded_height,
                    rd_partition,
                    self.segments.as_ref(),
                    &mut ops,
                );
                let (bottom, right) = worker.extract_borders();
                let mut tile_buf = vec![[0u16; 3]; 64 * 64];
                worker.extract_sb_pixels(
                    &mut tile_buf,
                    64,
                    0,
                    0,
                    64.min(coded_width - sx * SUPERBLOCK),
                    64.min(coded_height - sy * SUPERBLOCK),
                );
                (idx, sx * SUPERBLOCK, sy * SUPERBLOCK, bottom, right, ops, tile_buf)
            };

            #[cfg(not(target_arch = "wasm32"))]
            let wave_results: Vec<_> = if sy_max > sy_min {
                (sy_min..=sy_max).into_par_iter().map(run_sb).collect()
            } else {
                (sy_min..=sy_max).map(run_sb).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let wave_results: Vec<_> = (sy_min..=sy_max).map(run_sb).collect();

            for (idx, sb_x, sb_y, bottom, right, ops, tile_buf) in wave_results {
                bottom_rows[idx] = bottom;
                right_cols[idx] = right;
                let rows = 64.min(coded_height - sb_y);
                let cols = 64.min(coded_width - sb_x);
                for r in 0..rows {
                    let dst = (sb_y + r) * coded_width + sb_x;
                    full_recon[dst..dst + cols]
                        .copy_from_slice(&tile_buf[r * 64..r * 64 + cols]);
                }
                for op in &ops {
                    if let PartitionOp::Block {
                        x,
                        y,
                        side,
                        segment,
                        quantized,
                    } = op
                    {
                        let coding = quantized.coding();
                        let state = EncodedBlock {
                            segment: *segment,
                            width: *side,
                            height: *side,
                            luma: coding.luma,
                            skip: coding.skip,
                            ..EncodedBlock::default()
                        };
                        let span = side / MIN_BLOCK;
                        for row in (*y..*y + *side).step_by(MIN_BLOCK) {
                            let start = row / MIN_BLOCK * block_stride + *x / MIN_BLOCK;
                            blocks[start..start + span].fill(state);
                        }
                    }
                }
                all_ops[idx] = Some(ops);
            }
        }

        let ops: Vec<Vec<PartitionOp>> = all_ops.into_iter().map(|o| o.unwrap()).collect();
        DeferredTile {
            tile: self,
            sb_cols,
            sb_rows,
            ops,
            source,
            recon: full_recon,
            blocks,
            coded_width,
            coded_height,
        }
    }

    fn write_superblock_ops(&mut self, ops: Vec<PartitionOp>) {
        for op in ops {
            match op {
                PartitionOp::Split { x, y, side } => {
                    let [above, left] = self.neighbors(x, y);
                    let context = usize::from(above.width > 0 && above.width < side)
                        + 2 * usize::from(left.height > 0 && left.height < side);
                    let half = side / 2;
                    let has_rows = y + half < self.coded_height;
                    let has_cols = x + half < self.coded_width;
                    self.write_partition(side, context, has_rows, has_cols, Partition::Split);
                }
                PartitionOp::Block {
                    x,
                    y,
                    side,
                    segment,
                    quantized,
                } => {
                    let block = Block::new(self.picture, x, y, side, side);
                    let [above, left] = self.neighbors(x, y);
                    let context = if side == MIN_BLOCK {
                        0
                    } else {
                        usize::from(above.width > 0 && above.width < side)
                            + 2 * usize::from(left.height > 0 && left.height < side)
                    };
                    self.write_partition(side, context, true, true, Partition::Keep);
                    let coding = Coding {
                        segment,
                        ..quantized.coding()
                    };
                    self.write_block(&block, coding, above, left, Some(&quantized), None);
                }
            }
        }
    }

    fn cell(&self, x: usize, y: usize) -> usize {
        y / MIN_BLOCK * (self.coded_width / MIN_BLOCK) + x / MIN_BLOCK
    }

    fn partition(&mut self, x: usize, y: usize, side: usize) {
        if x >= self.picture.width || y >= self.picture.height {
            return;
        }
        let [above, left] = self.neighbors(x, y);
        let context = usize::from(above.width > 0 && above.width < side)
            + 2 * usize::from(left.height > 0 && left.height < side);
        let half = side / 2;
        let has_rows = y + half < self.coded_height;
        let has_cols = x + half < self.coded_width;
        let block = Block::new(self.picture, x, y, side, side);
        let may_keep =
            has_rows && has_cols && x + side <= self.coded_width && y + side <= self.coded_height;
        if may_keep {
            let (coding, wht_coeffs) = if side == MIN_BLOCK {
                let (c, w) = block.choose_small_block();
                (Some(c), w)
            } else {
                (block.predict_exactly(), None)
            };
            if self.rectangles && side > MIN_BLOCK {
                if let Some((partition, halves)) = self.palette_halves(&block, coding.as_ref()) {
                    self.write_partition(side, context, has_rows, has_cols, partition);
                    for (half, coding) in halves {
                        let [above, left] = self.neighbors(half.x, half.y);
                        self.write_block(&half, coding, above, left, None, None);
                    }
                    return;
                }
            }
            if let Some(coding) = coding {
                self.write_partition(side, context, has_rows, has_cols, Partition::Keep);
                self.write_block(&block, coding, above, left, None, wht_coeffs.as_ref());
                return;
            }
        }

        debug_assert!(side > MIN_BLOCK);
        self.write_partition(side, context, has_rows, has_cols, Partition::Split);
        self.partition(x, y, half);
        self.partition(x + half, y, half);
        self.partition(x, y + half, half);
        self.partition(x + half, y + half, half);
    }

    fn neighbors(&self, x: usize, y: usize) -> [EncodedBlock; 2] {
        let above = if y > 0 {
            self.blocks[self.cell(x, y - 1)]
        } else {
            EncodedBlock::default()
        };
        let left = if x > 0 {
            self.blocks[self.cell(x - 1, y)]
        } else {
            EncodedBlock::default()
        };
        [above, left]
    }

    fn palette_halves(
        &self,
        block: &Block<'a>,
        whole: Option<&Coding>,
    ) -> Option<(Partition, [(Block<'a>, Coding); 2])> {
        if whole.is_some_and(|c| c.palettes.y.is_none() && c.palettes.uv.is_none()) {
            return None;
        }
        let side = block.block_width;
        let half = side / 2;
        let mut best_cost = whole.map_or(u32::MAX, |coding| block.palette_cost(coding));
        let mut best = None;
        for (partition, width, height, dx, dy) in [
            (Partition::Horizontal, side, half, 0, half),
            (Partition::Vertical, half, side, half, 0),
        ] {
            let first = Block::new(block.picture, block.x, block.y, width, height);
            let second = Block::new(block.picture, block.x + dx, block.y + dy, width, height);
            if let (Some(a), Some(b)) = (first.predict_exactly(), second.predict_exactly()) {
                let cost = 8 + first.palette_cost(&a) + second.palette_cost(&b);
                if cost < best_cost {
                    best_cost = cost;
                    best = Some((partition, [(first, a), (second, b)]));
                }
            }
        }
        best
    }

    fn write_partition(
        &mut self,
        side: usize,
        context: usize,
        has_rows: bool,
        has_cols: bool,
        partition: Partition,
    ) {
        let cdf: &mut [u16] = if side == MIN_BLOCK {
            &mut self.partition_8[context]
        } else {
            &mut self.partitions[side.ilog2() as usize - 4][context]
        };
        match (has_rows, has_cols) {
            (true, true) => self.writer.symbol(partition as usize, cdf),
            (false, false) => {} // Split is implicit at the corner.
            _ => {
                // At one edge the decoder folds the full distribution into
                // a temporary two-symbol model. The original CDF stays intact.
                let probability = split_probability(cdf, has_rows);
                self.writer
                    .symbol_static(1, &[32768 - probability, 32768, 0]);
            }
        }
    }

    fn write_block(
        &mut self,
        block: &Block<'_>,
        coding: Coding,
        above: EncodedBlock,
        left: EncodedBlock,
        quantized: Option<&QuantizedBlock>,
        wht_coeffs: Option<&[[[i32; 16]; 4]; 3]>,
    ) {
        let Coding {
            luma,
            luma_angle_delta,
            chroma,
            chroma_angle_delta,
            palettes,
            skip,
            segment,
        } = coding;
        let near_skip = usize::from(above.skip) + usize::from(left.skip);
        self.writer
            .symbol(usize::from(skip), &mut self.skip[near_skip]);
        let segment = if self.segments.is_some() {
            let above_left = (block.x != 0 && block.y != 0)
                .then(|| self.blocks[self.cell(block.x - 1, block.y - 1)].segment);
            let neighbors = [
                above_left,
                (block.y != 0).then_some(above.segment),
                (block.x != 0).then_some(left.segment),
            ];
            self.segments
                .as_mut()
                .unwrap()
                .write_id(&mut self.writer, neighbors, segment, skip)
        } else {
            0
        };
        if let Some(quantizers) = &mut self.superblock_q {
            quantizers.write_delta(&mut self.writer);
        }
        self.writer.symbol(
            luma.symbol(),
            &mut self.luma[above.luma.luma_context()][left.luma.luma_context()],
        );
        if let Some(context) = luma.angle_context() {
            self.writer
                .symbol((3 + luma_angle_delta) as usize, &mut self.angle[context]);
        }
        if !self.mono {
            let chroma_cdf: &mut [u16] = if quantized.is_some() {
                &mut self.chroma_with_cfl[luma as usize]
            } else {
                &mut self.chroma[luma as usize]
            };
            let alphas = quantized.map_or([0; 2], |block| block.alphas);
            if alphas == [0; 2] {
                self.writer.symbol(chroma.symbol(), chroma_cdf);
            } else {
                self.writer.symbol(13, chroma_cdf); // Chroma predicted from reconstructed luma.
                self.quantized
                    .as_mut()
                    .unwrap()
                    .write_alphas(&mut self.writer, alphas);
            }
            if let Some(context) = chroma.angle_context() {
                self.writer
                    .symbol((3 + chroma_angle_delta) as usize, &mut self.angle[context]);
            }
        }
        if let Some(quantized) = quantized {
            if !skip {
                self.quantized
                    .as_mut()
                    .unwrap()
                    .write(&mut self.writer, block, quantized);
            }
        } else {
            self.palette.write_modes(
                &mut self.writer,
                [block.block_width, block.block_height],
                [luma == Mode::Dc, !self.mono && chroma == Mode::Dc],
                palettes,
                above.palettes,
                left.palettes,
                block.y % SUPERBLOCK != 0,
            );
            self.palette.write_maps(
                &mut self.writer,
                block.width,
                block.height,
                palettes,
                |x, y| block.picture.gbr(block.x + x, block.y + y),
            );
            if !skip {
                self.write_residuals(block, wht_coeffs.expect("non-skip lossless block has precomputed WHT"));
            }
        }

        let state = EncodedBlock {
            segment,
            width: block.block_width,
            height: block.block_height,
            luma,
            palettes,
            skip,
        };
        for y in (block.y..block.y + block.height).step_by(MIN_BLOCK) {
            let start = self.cell(block.x, y);
            let end = start + block.width.div_ceil(MIN_BLOCK);
            self.blocks[start..end].fill(state);
        }
    }

    fn write_residuals(&mut self, block: &Block<'_>, coeffs: &[[[i32; 16]; 4]; 3]) {
        // Each transform predicts from the preceding reconstructed samples.
        let residual = self.residual.as_mut().unwrap();
        let count = if self.mono { 1 } else { 3 };
        for (plane, plane_coeffs) in coeffs[..count].iter().enumerate() {
            let mut idx = 0;
            for y in (block.y..block.y + MIN_BLOCK).step_by(TRANSFORM) {
                for x in (block.x..block.x + MIN_BLOCK).step_by(TRANSFORM) {
                    residual.write_coeffs(&mut self.writer, plane, x, y, &plane_coeffs[idx]);
                    idx += 1;
                }
            }
        }
    }
}

struct DeferredTile<'a> {
    tile: Tile<'a>,
    sb_cols: usize,
    sb_rows: usize,
    ops: Vec<Vec<PartitionOp>>,
    source: Arc<SourcePlanes>,
    recon: Vec<[u16; 3]>,
    blocks: Vec<EncodedBlock>,
    coded_width: usize,
    coded_height: usize,
}

impl<'a> DeferredTile<'a> {
    fn finish(mut self, restoration: Option<&read_lossy::filters::RestorationPlan>) -> Vec<u8> {
        let mut lr_coder = restoration
            .map(|plan| read_lossy::filters::LrCoder::new(plan.clone(), self.tile.mono));
        let mut iter = self.ops.into_iter();
        for sy in 0..self.sb_rows {
            for sx in 0..self.sb_cols {
                if let Some(lr) = &mut lr_coder {
                    lr.write_sb(&mut self.tile.writer, sx, sy);
                }
                if let Some(quantizers) = &mut self.tile.superblock_q {
                    quantizers.advance();
                }
                let ops = iter.next().unwrap();
                self.tile.write_superblock_ops(ops);
            }
        }
        self.tile.writer.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_prediction_follows_each_transform() {
        let mut rgba = [128; 16 * 16 * 4];
        for x in 8..16 {
            rgba[(7 * 16 + x) * 4 + 1] = if x < 12 { 64 } else { 192 };
        }
        let picture = Picture {
            rgba: &rgba,
            stride: 16,
            x0: 0,
            y0: 0,
            width: 16,
            height: 16,
            alpha_only: false,
        };
        let block = Block {
            picture,
            x: 8,
            y: 8,
            block_width: 8,
            block_height: 8,
            width: 8,
            height: 8,
        };
        // The DC across the whole 8×8 block is 128. The upper-left
        // transform would actually predict (4 * 64 + 4 * 128) / 8.
        assert_eq!(picture.dc4(8, 8, &|[g, _, _]| [g]), [96]);
        assert!(!block.matches_dc(&|[g, _, _]| [g]));
    }
}
