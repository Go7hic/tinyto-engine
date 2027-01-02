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
mod bitstream;
mod planes;
mod tile;

use bitstream::*;
pub(super) use bitstream::TileGrid;
use planes::*;
pub(super) use planes::{GreenPlane, SourcePlanes};
use tile::*;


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
