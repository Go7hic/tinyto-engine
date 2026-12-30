//! HEIC container writing for a single opaque HEVC image.

mod adaptive;
pub(crate) use adaptive::{matched_video_qp, print_rate_stats};
mod bits;
mod cabac;
mod deblock;
mod dependent_rate;
mod encode;
pub(crate) use encode::level_picture_slots;
mod forecast_motion;
mod intra;
mod metal;
mod motion;
mod temporal_motion;
mod residual;
mod transform;
mod video;
mod wpp;
mod score;
pub(crate) use score::ScoreCache;

pub use crate::heif::{Color, StillMetadata};
pub use adaptive::{
    encode_adaptive, encode_adaptive_10, encode_adaptive_picture, AdaptiveOptions, Yuv42010,
};
pub use encode::{encode_yuv420, encode_yuv420_with_options, EncodeOptions, Yuv420};
use std::{error::Error, fmt};
pub use video::{
    ChangedPicture, GroupQuantization, QualityStats, ReferenceBudgetModel, VideoPictures,
};
pub(crate) use video::{longest_reordered_interval, AnchorIntervals, ReorderedGroup};
#[cfg(r305_anchor_path)]
pub(crate) use video::AnchorPathPreview;

/// A length-prefixed HEVC random access picture and its decoder configuration.
///
/// Supply an hvcC record with VPS, SPS and PPS out of band. Dimensions,
/// colour properties and the configuration must match the coded picture.
pub struct Still<'a> {
    pub width: u32,
    pub height: u32,
    pub color: Option<Color>,
    pub configuration: &'a [u8],
    pub sample: &'a [u8],
}

/// An independently decodable intra picture with out-of-band parameter sets.
pub struct IntraPicture {
    /// HEVCDecoderConfigurationRecord (hvcC payload).
    pub configuration: Vec<u8>,
    /// One IDR access unit with a four-byte NAL length prefix.
    pub sample: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteError {
    Dimensions,
    Configuration,
    Sample,
    FileTooLarge,
    Raster,
    Quantization,
    ChromaOffset,
}

impl fmt::Display for WriteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Dimensions => "HEIC dimensions must be positive",
            Self::Configuration => "expected an opaque Main or Main 10 HEVC configuration",
            Self::Sample => "expected one length-prefixed HEVC random access picture",
            Self::FileTooLarge => "HEIC exceeds 32-bit container offsets",
            Self::Raster => "HEIC plane sizes must match the 4:2:0 dimensions",
            Self::Quantization => "HEVC quantization parameter must be in 0..=51",
            Self::ChromaOffset => "HEVC chroma QP offsets must be in -12..=12",
        })
    }
}
impl Error for WriteError {}

/// Encode an 8-bit RGBA raster as a pure-Rust HEIC still image using adaptive HEVC Main
/// intra coding (RDOQ, SAO, adaptive QP, chroma search, deblocking).
///
/// Supports arbitrary positive dimensions (even or odd, including >2.2MP photos via parallel
/// ISO/IEC 23008-12 `grid` tiling) and automatic auxiliary alpha (`auxl` / `auxC`) whenever
/// any pixel has `alpha < 255`. `qp` ranges from 0 (highest quality) to 51.
/// `color` defaults to full-range BT.709 / sRGB and requires `matrix == 1` (BT.709).
pub fn encode_still_rgba_heic(
    rgba: &[u8],
    width: u32,
    height: u32,
    qp: u8,
    color: Option<Color>,
) -> Result<Vec<u8>, WriteError> {
    encode_still_rgba_heic_with_alpha_qp(rgba, width, height, qp, None, color)
}

/// Same as [`encode_still_rgba_heic`], with an explicit QP for the auxiliary alpha plane
/// when the image contains non-opaque pixels.
pub fn encode_still_rgba_heic_with_alpha_qp(
    rgba: &[u8],
    width: u32,
    height: u32,
    qp: u8,
    alpha_qp: Option<u8>,
    color: Option<Color>,
) -> Result<Vec<u8>, WriteError> {
    encode_still_rgba_heic_with_metadata(
        rgba,
        width,
        height,
        qp,
        alpha_qp,
        color,
        StillMetadata::default(),
    )
}

/// Pre-converted YUV420 still image source for fast multi-QP HEIC encoding.
///
/// Preparing a [`StillSource`] once avoids repeating RGBA-to-YUV420 conversion and alpha
/// scanning across rate/quality search trials.
pub struct StillSource {
    width: u32,
    height: u32,
    color: Color,
    has_alpha: bool,
    layout: StillLayout,
}

enum StillLayout {
    Single(PreparedTile),
    Grid {
        tile_w: u32,
        tile_h: u32,
        rows: u8,
        cols: u8,
        tiles: Vec<PreparedTile>,
    },
}

struct PreparedTile {
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
    alpha_y: Option<Vec<u8>>,
}

impl StillSource {
    /// Validate and pre-convert an 8-bit RGBA raster into YUV420 planes ready for
    /// single-tile or parallel grid HEIC encoding.
    pub fn from_rgba(
        rgba: &[u8],
        width: u32,
        height: u32,
        color: Option<Color>,
    ) -> Result<Self, WriteError> {
        if width == 0 || height == 0 {
            return Err(WriteError::Dimensions);
        }
        let w = width as usize;
        let h = height as usize;
        let expected = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(4))
            .ok_or(WriteError::Dimensions)?;
        if rgba.len() != expected {
            return Err(WriteError::Raster);
        }
        let color = color.unwrap_or(Color {
            primaries: 1,
            transfer: 13,
            matrix: 1,
            full_range: true,
        });
        if color.matrix != 1 {
            return Err(WriteError::Configuration);
        }
        let has_alpha = rgba_has_non_opaque_alpha(rgba);

        let single_tile_ok = width & 1 == 0
            && height & 1 == 0
            && width <= 4216
            && height <= 4216
            && u64::from(width.next_multiple_of(8)) * u64::from(height.next_multiple_of(8))
                <= 2_228_224;

        let layout = if single_tile_ok {
            let (y, cb, cr) = rgba_region_to_yuv420(rgba, w, h, 0, 0, w, h, color);
            let alpha_y = has_alpha.then(|| extract_alpha_region(rgba, w, h, 0, 0, w, h));
            StillLayout::Single(PreparedTile { y, cb, cr, alpha_y })
        } else {
            let (tile_w, tile_h, cols, rows) = plan_heic_grid(width, height)?;
            let jobs: Vec<(usize, usize)> = (0..usize::from(rows))
                .flat_map(|r| (0..usize::from(cols)).map(move |c| (r, c)))
                .collect();
            let tiles: Vec<PreparedTile> = jobs
                .iter()
                .map(|&(r, c)| {
                    let ox = c * tile_w as usize;
                    let oy = r * tile_h as usize;
                    let (y, cb, cr) = rgba_region_to_yuv420(
                        rgba,
                        w,
                        h,
                        ox,
                        oy,
                        tile_w as usize,
                        tile_h as usize,
                        color,
                    );
                    let alpha_y = has_alpha.then(|| {
                        extract_alpha_region(rgba, w, h, ox, oy, tile_w as usize, tile_h as usize)
                    });
                    PreparedTile { y, cb, cr, alpha_y }
                })
                .collect();
            StillLayout::Grid {
                tile_w,
                tile_h,
                rows,
                cols,
                tiles,
            }
        };

        Ok(Self {
            width,
            height,
            color,
            has_alpha,
            layout,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// Encode this prepared source to a HEIC bitstream at `qp`.
    pub fn encode_heic(
        &self,
        qp: u8,
        alpha_qp: Option<u8>,
        metadata: StillMetadata<'_>,
    ) -> Result<Vec<u8>, WriteError> {
        let (bytes, _) = self.encode_internal(qp, alpha_qp, metadata, false)?;
        Ok(bytes)
    }

    /// Encode this prepared source to `(heic_bytes, recon_rgba)` where `recon_rgba` is the
    /// encoder's exact post-deblock + post-SAO reconstructed picture in 8-bit RGBA (`w * h * 4`).
    pub fn encode_heic_with_recon(
        &self,
        qp: u8,
        alpha_qp: Option<u8>,
        metadata: StillMetadata<'_>,
    ) -> Result<(Vec<u8>, Vec<u8>), WriteError> {
        let (bytes, recon) = self.encode_internal(qp, alpha_qp, metadata, true)?;
        Ok((bytes, recon.ok_or(WriteError::Raster)?))
    }

    fn encode_internal(
        &self,
        qp: u8,
        alpha_qp: Option<u8>,
        metadata: StillMetadata<'_>,
        want_recon: bool,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>), WriteError> {
        if qp > 51 || alpha_qp.is_some_and(|q| q > 51) {
            return Err(WriteError::Quantization);
        }
        let effective_alpha_qp = alpha_qp.unwrap_or_else(|| qp.saturating_sub(8).min(18));
        match &self.layout {
            StillLayout::Single(tile) => {
                let yuv = Yuv420 {
                    width: self.width,
                    height: self.height,
                    y: &tile.y,
                    cb: &tile.cb,
                    cr: &tile.cr,
                    color: Some(self.color),
                };
                let (color_pic, color_ref) = if want_recon {
                    adaptive::encode_still_with_recon(yuv, qp, still_color_options())?
                } else {
                    (encode_adaptive_picture(yuv, qp, still_color_options())?, None)
                };
                let (alpha_pic, alpha_ref) = if let Some(ref alpha_y) = tile.alpha_y {
                    let (pic, aref) = encode_alpha_plane(
                        alpha_y,
                        self.width as usize,
                        self.height as usize,
                        effective_alpha_qp,
                        want_recon,
                    )?;
                    (Some(pic), aref)
                } else {
                    (None, None)
                };
                let heic = crate::heif::write_with_alpha_and_metadata(
                    crate::heif::ImageItem {
                        brand: b"heic",
                        item: b"hvc1",
                        config_box: b"hvcC",
                        configuration: &color_pic.configuration,
                        width: self.width,
                        height: self.height,
                        depth: 8,
                        color: Some(self.color),
                        sample: &color_pic.sample,
                    },
                    alpha_pic.as_ref().map(|a| crate::heif::AlphaItem {
                        item: b"hvc1",
                        config_box: b"hvcC",
                        configuration: &a.configuration,
                        depth: 8,
                        sample: &a.sample,
                    }),
                    metadata,
                )
                .ok_or(WriteError::FileTooLarge)?;

                let recon_rgba = if want_recon {
                    let cref = color_ref.ok_or(WriteError::Raster)?;
                    let padded_w = (self.width as usize).next_multiple_of(8);
                    let mut rgba = vec![255u8; self.width as usize * self.height as usize * 4];
                    let [ry, rcb, rcr] = cref.planes();
                    let ra = alpha_ref.as_ref().map(|r| r.planes()[0]);
                    write_yuv420_tile_to_rgba(
                        [ry, rcb, rcr],
                        ra,
                        padded_w,
                        self.width as usize,
                        self.height as usize,
                        self.color,
                        &mut rgba,
                        self.width as usize,
                        self.height as usize,
                        0,
                        0,
                    );
                    Some(rgba)
                } else {
                    None
                };
                Ok((heic, recon_rgba))
            }
            StillLayout::Grid {
                tile_w,
                tile_h,
                rows,
                cols,
                tiles,
            } => {
                let (color_pics, color_refs, alpha_pics, alpha_refs) =
                    encode_prepared_grid_tiles_parallel(
                        tiles,
                        *tile_w as usize,
                        *tile_h as usize,
                        self.color,
                        qp,
                        self.has_alpha.then_some(effective_alpha_qp),
                        want_recon,
                    )?;
                let color_tiles: Vec<crate::heif::TileSample<'_>> = color_pics
                    .iter()
                    .map(|pic| crate::heif::TileSample {
                        configuration: &pic.configuration,
                        sample: &pic.sample,
                    })
                    .collect();
                let alpha_tiles_vec: Option<Vec<crate::heif::TileSample<'_>>> =
                    alpha_pics.as_ref().map(|pics| {
                        pics.iter()
                            .map(|pic| crate::heif::TileSample {
                                configuration: &pic.configuration,
                                sample: &pic.sample,
                            })
                            .collect()
                    });
                let heic = crate::heif::write_grid_with_metadata(
                    crate::heif::GridImage {
                        brand: b"heic",
                        item: b"hvc1",
                        config_box: b"hvcC",
                        width: self.width,
                        height: self.height,
                        tile_width: *tile_w,
                        tile_height: *tile_h,
                        rows: *rows,
                        cols: *cols,
                        depth: 8,
                        color: Some(self.color),
                        tiles: &color_tiles,
                        alpha_tiles: alpha_tiles_vec.as_deref(),
                    },
                    metadata,
                )
                .ok_or(WriteError::FileTooLarge)?;

                let recon_rgba = if want_recon {
                    let crefs = color_refs.ok_or(WriteError::Raster)?;
                    let w = self.width as usize;
                    let h = self.height as usize;
                    let tw = *tile_w as usize;
                    let th = *tile_h as usize;
                    let padded_tw = tw.next_multiple_of(8);
                    let mut rgba = vec![255u8; w * h * 4];
                    for r in 0..usize::from(*rows) {
                        for c in 0..usize::from(*cols) {
                            let idx = r * usize::from(*cols) + c;
                            let [ry, rcb, rcr] = crefs[idx].planes();
                            let ra = alpha_refs.as_ref().map(|v| v[idx].planes()[0]);
                            write_yuv420_tile_to_rgba(
                                [ry, rcb, rcr],
                                ra,
                                padded_tw,
                                tw,
                                th,
                                self.color,
                                &mut rgba,
                                w,
                                h,
                                c * tw,
                                r * th,
                            );
                        }
                    }
                    Some(rgba)
                } else {
                    None
                };
                Ok((heic, recon_rgba))
            }
        }
    }
}

/// Encode a pre-converted [`StillSource`] to `(heic_bytes, recon_rgba)` where `recon_rgba` is
/// the encoder's post-deblock + post-SAO reconstructed picture in 8-bit RGBA (`width * height * 4`).
pub fn encode_still_prepared_heic_with_recon(
    source: &StillSource,
    qp: u8,
    alpha_qp: Option<u8>,
    metadata: StillMetadata<'_>,
) -> Result<(Vec<u8>, Vec<u8>), WriteError> {
    source.encode_heic_with_recon(qp, alpha_qp, metadata)
}

/// Encode an 8-bit RGBA raster as a pure-Rust HEIC still image with optional auxiliary alpha,
/// automatic grid tiling for odd or >2.2MP sizes, and optional ISO/IEC 23008-12 EXIF/XMP metadata.
pub fn encode_still_rgba_heic_with_metadata(
    rgba: &[u8],
    width: u32,
    height: u32,
    qp: u8,
    alpha_qp: Option<u8>,
    color: Option<Color>,
    metadata: StillMetadata<'_>,
) -> Result<Vec<u8>, WriteError> {
    if qp > 51 || alpha_qp.is_some_and(|q| q > 51) {
        return Err(WriteError::Quantization);
    }
    let source = StillSource::from_rgba(rgba, width, height, color)?;
    source.encode_heic(qp, alpha_qp, metadata)
}

fn still_color_options() -> AdaptiveOptions {
    let mut options = AdaptiveOptions::default();
    options.search_chroma = true;
    options.sao = true;
    options.rdoq = true;
    options.adaptive_qp = true;
    options.transform_skip = true;
    // Flat quantization matrices + intra Lagrangian lambda (~0.08 * QStep^2),
    // single-slice continuous CABAC, live CABAC residual bit counting, live trellis RDOQ across
    // all scan orders & 4x4 DST/DCT, 2-phase SATD + 6-mode MPM-guaranteed intra RDO with 4-mode
    // 4x4 PART_NxN, full 5-mode exact RDO chroma intra search, depth-2 RQT, strong intra smoothing,
    // 8x8-variance spatial AQ, deblocking (-1,-1), chroma QP offsets (-3,-3), and fast 3-plane SAO.
    options.picture.chroma_qp_offsets = [-3, -3];
    options.still_intra_depth = 2;
    options.still_intra_modes = 6;
    options.still_key_transform = true;
    options.still_refine_intra = true;
    options.still_full_sao = true;
    options.still_rd_permille = 40;
    options.still_sao_rates = [100, 100, 100];
    options.still_single_slice = true;
    options.still_exact_rate = true;
    options.still_trellis_strength = 75;
    options.still_trellis_all_scans = true;
    options.still_chroma_rdo = true;
    options.still_strong_smooth = true;
    options.still_deblock_offsets = [-1, -1];
    options.still_full_satd = true;
    options.still_aq_mode = 1;
    options.still_aq_strength = 7;
    options.still_aq_range = 3;
    options
}

fn still_alpha_options() -> AdaptiveOptions {
    let mut options = AdaptiveOptions::default();
    options.search_chroma = false;
    options.sao = true;
    options.rdoq = true;
    options.adaptive_qp = true;
    options.transform_skip = true;
    options.still_rd_permille = 40;
    options.still_single_slice = true;
    options.still_exact_rate = true;
    options.still_trellis_strength = 75;
    options.still_trellis_all_scans = true;
    options
}

fn alpha_color() -> Color {
    Color {
        primaries: 1,
        transfer: 13,
        matrix: 1,
        full_range: true,
    }
}

fn plan_heic_grid(width: u32, height: u32) -> Result<(u32, u32, u8, u8), WriteError> {
    let even_w = width.checked_next_multiple_of(2).ok_or(WriteError::Dimensions)?;
    let even_h = height.checked_next_multiple_of(2).ok_or(WriteError::Dimensions)?;
    let pad_w = even_w.checked_next_multiple_of(8).ok_or(WriteError::Dimensions)?;
    let pad_h = even_h.checked_next_multiple_of(8).ok_or(WriteError::Dimensions)?;

    // Odd-sized image that fits in a single HEVC picture: use a 1×1 grid for exact output crop.
    if even_w <= 2048
        && even_h <= 2048
        && u64::from(pad_w) * u64::from(pad_h) <= 2_228_224
    {
        return Ok((even_w, even_h, 1, 1));
    }

    let mut tile_w = 512u32.min(even_w);
    let mut tile_h = 512u32.min(even_h);
    while width.div_ceil(tile_w) > 256 && tile_w < 2048 {
        tile_w = (tile_w * 2).min(2048);
    }
    while height.div_ceil(tile_h) > 256 && tile_h < 2048 {
        tile_h = (tile_h * 2).min(2048);
    }
    let cols = width.div_ceil(tile_w);
    let rows = height.div_ceil(tile_h);
    if cols == 0
        || rows == 0
        || cols > 256
        || rows > 256
        || tile_w > 4216
        || tile_h > 4216
        || u64::from(tile_w.next_multiple_of(8)) * u64::from(tile_h.next_multiple_of(8)) > 2_228_224
    {
        return Err(WriteError::Dimensions);
    }
    Ok((tile_w, tile_h, cols as u8, rows as u8))
}

fn rgba_has_non_opaque_alpha(rgba: &[u8]) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        let mut chunks = rgba.chunks_exact(64);
        for chunk in &mut chunks {
            unsafe {
                let px = vld4q_u8(chunk.as_ptr());
                if vminvq_u8(px.3) != 255 {
                    return true;
                }
            }
        }
        return chunks.remainder().chunks_exact(4).any(|px| px[3] != 255);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        rgba.chunks_exact(4).any(|px| px[3] != 255)
    }
}

fn extract_alpha_region(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    origin_x: usize,
    origin_y: usize,
    tile_w: usize,
    tile_h: usize,
) -> Vec<u8> {
    let mut y_plane = vec![255u8; tile_w * tile_h];
    if origin_x + tile_w <= img_w && origin_y + tile_h <= img_h {
        for row in 0..tile_h {
            let src_row = &rgba[((origin_y + row) * img_w + origin_x) * 4..][..tile_w * 4];
            let dst_row = &mut y_plane[row * tile_w..(row + 1) * tile_w];
            for (dst, px) in dst_row.iter_mut().zip(src_row.chunks_exact(4)) {
                *dst = px[3];
            }
        }
    } else {
        for row in 0..tile_h {
            let sy = (origin_y + row).min(img_h - 1);
            let row_dst = row * tile_w;
            for col in 0..tile_w {
                let sx = (origin_x + col).min(img_w - 1);
                y_plane[row_dst + col] = rgba[(sy * img_w + sx) * 4 + 3];
            }
        }
    }
    y_plane
}

fn encode_alpha_plane(
    y_plane: &[u8],
    tile_w: usize,
    tile_h: usize,
    alpha_qp: u8,
    want_recon: bool,
) -> Result<(IntraPicture, Option<adaptive::Reference>), WriteError> {
    let cw = tile_w / 2;
    let ch = tile_h / 2;
    let neutral = vec![128u8; cw * ch];
    let yuv = Yuv420 {
        width: tile_w as u32,
        height: tile_h as u32,
        y: y_plane,
        cb: &neutral,
        cr: &neutral,
        color: Some(alpha_color()),
    };
    if want_recon {
        adaptive::encode_still_with_recon(yuv, alpha_qp, still_alpha_options())
    } else {
        Ok((encode_adaptive_picture(yuv, alpha_qp, still_alpha_options())?, None))
    }
}

#[allow(clippy::too_many_arguments)]
fn rgba_region_to_yuv420(
    rgba: &[u8],
    img_w: usize,
    img_h: usize,
    origin_x: usize,
    origin_y: usize,
    tile_w: usize,
    tile_h: usize,
    color: Color,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y_plane = vec![0u8; tile_w * tile_h];
    let cw = tile_w / 2;
    let ch = tile_h / 2;
    let mut cb_plane = vec![128u8; cw * ch];
    let mut cr_plane = vec![128u8; cw * ch];

    // BT.709 coefficients (exact 14-bit fixed point):
    // Y  =  0.2126 R + 0.7152 G + 0.0722 B
    // Cb = -0.1146 R - 0.3854 G + 0.5000 B
    // Cr =  0.5000 R - 0.4542 G - 0.0458 B
    let to_y = |r: i32, g: i32, b: i32| -> u8 {
        if color.full_range {
            ((3483 * r + 11718 * g + 1183 * b + 8192) >> 14).clamp(0, 255) as u8
        } else {
            (((2992 * r + 10064 * g + 1016 * b + 8192) >> 14) + 16).clamp(16, 235) as u8
        }
    };
    let to_cb_cr = |r: i32, g: i32, b: i32| -> (u8, u8) {
        if color.full_range {
            let cb = (((-1877 * r - 6315 * g + 8192 * b + 8192) >> 14) + 128).clamp(0, 255) as u8;
            let cr = (((8192 * r - 7441 * g - 751 * b + 8192) >> 14) + 128).clamp(0, 255) as u8;
            (cb, cr)
        } else {
            let cb = (((-1649 * r - 5547 * g + 7196 * b + 8192) >> 14) + 128).clamp(16, 240) as u8;
            let cr = (((7196 * r - 6537 * g - 659 * b + 8192) >> 14) + 128).clamp(16, 240) as u8;
            (cb, cr)
        }
    };

    if origin_x + tile_w <= img_w && origin_y + tile_h <= img_h {
        let row_stride = img_w * 4;
        for cy in 0..ch {
            let y0 = cy * 2;
            let y1 = y0 + 1;
            let src0 = &rgba[(origin_y + y0) * row_stride + origin_x * 4..][..tile_w * 4];
            let src1 = &rgba[(origin_y + y1) * row_stride + origin_x * 4..][..tile_w * 4];
            let (dst_y0, dst_y1) = y_plane[y0 * tile_w..(y1 + 1) * tile_w].split_at_mut(tile_w);
            let dst_cb = &mut cb_plane[cy * cw..(cy + 1) * cw];
            let dst_cr = &mut cr_plane[cy * cw..(cy + 1) * cw];
            let mut x = 0usize;

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            unsafe {
                x = rgba_pair_rows_to_yuv420_neon(
                    src0,
                    src1,
                    dst_y0,
                    dst_y1,
                    dst_cb,
                    dst_cr,
                    color.full_range,
                );
            }

            while x < tile_w {
                let cx = x >> 1;
                let i0 = x * 4;
                let i1 = (x + 1) * 4;
                let (r00, g00, b00) = (i32::from(src0[i0]), i32::from(src0[i0 + 1]), i32::from(src0[i0 + 2]));
                let (r01, g01, b01) = (i32::from(src0[i1]), i32::from(src0[i1 + 1]), i32::from(src0[i1 + 2]));
                let (r10, g10, b10) = (i32::from(src1[i0]), i32::from(src1[i0 + 1]), i32::from(src1[i0 + 2]));
                let (r11, g11, b11) = (i32::from(src1[i1]), i32::from(src1[i1 + 1]), i32::from(src1[i1 + 2]));
                dst_y0[x] = to_y(r00, g00, b00);
                dst_y0[x + 1] = to_y(r01, g01, b01);
                dst_y1[x] = to_y(r10, g10, b10);
                dst_y1[x + 1] = to_y(r11, g11, b11);
                let (cb, cr) = to_cb_cr(
                    (r00 + r01 + r10 + r11 + 2) >> 2,
                    (g00 + g01 + g10 + g11 + 2) >> 2,
                    (b00 + b01 + b10 + b11 + 2) >> 2,
                );
                dst_cb[cx] = cb;
                dst_cr[cx] = cr;
                x += 2;
            }
        }
        return (y_plane, cb_plane, cr_plane);
    }

    for row in 0..tile_h {
        let sy = (origin_y + row).min(img_h - 1);
        let row_base = row * tile_w;
        for col in 0..tile_w {
            let sx = (origin_x + col).min(img_w - 1);
            let idx = (sy * img_w + sx) * 4;
            y_plane[row_base + col] = to_y(
                i32::from(rgba[idx]),
                i32::from(rgba[idx + 1]),
                i32::from(rgba[idx + 2]),
            );
        }
    }
    for cy in 0..ch {
        let y0 = cy * 2;
        for cx in 0..cw {
            let x0 = cx * 2;
            let mut sr = 0i32;
            let mut sg = 0i32;
            let mut sb = 0i32;
            for dy in 0..2 {
                let sy = (origin_y + y0 + dy).min(img_h - 1);
                for dx in 0..2 {
                    let sx = (origin_x + x0 + dx).min(img_w - 1);
                    let idx = (sy * img_w + sx) * 4;
                    sr += i32::from(rgba[idx]);
                    sg += i32::from(rgba[idx + 1]);
                    sb += i32::from(rgba[idx + 2]);
                }
            }
            let (cb, cr) = to_cb_cr((sr + 2) >> 2, (sg + 2) >> 2, (sb + 2) >> 2);
            cb_plane[cy * cw + cx] = cb;
            cr_plane[cy * cw + cx] = cr;
        }
    }

    (y_plane, cb_plane, cr_plane)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn rgba_pair_rows_to_yuv420_neon(
    src0: &[u8],
    src1: &[u8],
    dst_y0: &mut [u8],
    dst_y1: &mut [u8],
    dst_cb: &mut [u8],
    dst_cr: &mut [u8],
    full_range: bool,
) -> usize {
    use std::arch::aarch64::*;

    let width = dst_y0.len();
    let (yr, yg, yb, y_off, y_min, y_max) = if full_range {
        (3483i32, 11718i32, 1183i32, 0i32, 0i32, 255i32)
    } else {
        (2992i32, 10064i32, 1016i32, 16i32, 16i32, 235i32)
    };
    let (cbr, cbg, cbb, crr, crg, crb, c_min, c_max) = if full_range {
        (-1877i32, -6315i32, 8192i32, 8192i32, -7441i32, -751i32, 0i32, 255i32)
    } else {
        (-1649i32, -5547i32, 7196i32, 7196i32, -6537i32, -659i32, 16i32, 240i32)
    };

    let round = vdupq_n_s32(8192);
    let vy_off = vdupq_n_s32(y_off);
    let vy_min = vdupq_n_s32(y_min);
    let vy_max = vdupq_n_s32(y_max);
    let vc_off = vdupq_n_s32(128);
    let vc_min = vdupq_n_s32(c_min);
    let vc_max = vdupq_n_s32(c_max);

    let compute_y4 = |r: int32x4_t, g: int32x4_t, b: int32x4_t| -> uint16x4_t {
        let acc = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(round, r, yr), g, yg), b, yb);
        let shifted = vaddq_s32(vshrq_n_s32::<14>(acc), vy_off);
        vqmovun_s32(vmaxq_s32(vminq_s32(shifted, vy_max), vy_min))
    };
    let compute_y16 = |r: uint8x16_t, g: uint8x16_t, b: uint8x16_t| -> uint8x16_t {
        let r_lo = vmovl_u8(vget_low_u8(r));
        let r_hi = vmovl_high_u8(r);
        let g_lo = vmovl_u8(vget_low_u8(g));
        let g_hi = vmovl_high_u8(g);
        let b_lo = vmovl_u8(vget_low_u8(b));
        let b_hi = vmovl_high_u8(b);
        let y0 = compute_y4(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r_lo))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g_lo))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b_lo))),
        );
        let y1 = compute_y4(
            vreinterpretq_s32_u32(vmovl_high_u16(r_lo)),
            vreinterpretq_s32_u32(vmovl_high_u16(g_lo)),
            vreinterpretq_s32_u32(vmovl_high_u16(b_lo)),
        );
        let y2 = compute_y4(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r_hi))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g_hi))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b_hi))),
        );
        let y3 = compute_y4(
            vreinterpretq_s32_u32(vmovl_high_u16(r_hi)),
            vreinterpretq_s32_u32(vmovl_high_u16(g_hi)),
            vreinterpretq_s32_u32(vmovl_high_u16(b_hi)),
        );
        vcombine_u8(vqmovn_u16(vcombine_u16(y0, y1)), vqmovn_u16(vcombine_u16(y2, y3)))
    };

    let compute_c4 = |r: int32x4_t, g: int32x4_t, b: int32x4_t, cr: i32, cg: i32, cb: i32| -> uint16x4_t {
        let acc = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(round, r, cr), g, cg), b, cb);
        let shifted = vaddq_s32(vshrq_n_s32::<14>(acc), vc_off);
        vqmovun_s32(vmaxq_s32(vminq_s32(shifted, vc_max), vc_min))
    };

    let mut x = 0usize;
    while x + 16 <= width {
        let p0 = vld4q_u8(src0.as_ptr().add(x * 4));
        let p1 = vld4q_u8(src1.as_ptr().add(x * 4));

        vst1q_u8(dst_y0.as_mut_ptr().add(x), compute_y16(p0.0, p0.1, p0.2));
        vst1q_u8(dst_y1.as_mut_ptr().add(x), compute_y16(p1.0, p1.1, p1.2));

        let r_avg = vrshrq_n_u16::<2>(vaddq_u16(vpaddlq_u8(p0.0), vpaddlq_u8(p1.0)));
        let g_avg = vrshrq_n_u16::<2>(vaddq_u16(vpaddlq_u8(p0.1), vpaddlq_u8(p1.1)));
        let b_avg = vrshrq_n_u16::<2>(vaddq_u16(vpaddlq_u8(p0.2), vpaddlq_u8(p1.2)));

        let r0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r_avg)));
        let r1 = vreinterpretq_s32_u32(vmovl_high_u16(r_avg));
        let g0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g_avg)));
        let g1 = vreinterpretq_s32_u32(vmovl_high_u16(g_avg));
        let b0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b_avg)));
        let b1 = vreinterpretq_s32_u32(vmovl_high_u16(b_avg));

        let cb_u8 = vqmovn_u16(vcombine_u16(
            compute_c4(r0, g0, b0, cbr, cbg, cbb),
            compute_c4(r1, g1, b1, cbr, cbg, cbb),
        ));
        let cr_u8 = vqmovn_u16(vcombine_u16(
            compute_c4(r0, g0, b0, crr, crg, crb),
            compute_c4(r1, g1, b1, crr, crg, crb),
        ));
        vst1_u8(dst_cb.as_mut_ptr().add(x >> 1), cb_u8);
        vst1_u8(dst_cr.as_mut_ptr().add(x >> 1), cr_u8);

        x += 16;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn write_yuv420_tile_to_rgba(
    planes: [&[u8]; 3],
    alpha_y: Option<&[u8]>,
    y_stride: usize,
    tile_w: usize,
    tile_h: usize,
    color: Color,
    dst_rgba: &mut [u8],
    img_w: usize,
    img_h: usize,
    origin_x: usize,
    origin_y: usize,
) {
    let c_stride = y_stride >> 1;
    let cw = tile_w >> 1;
    let ch = tile_h >> 1;
    let copy_w = tile_w.min(img_w.saturating_sub(origin_x));
    let copy_h = tile_h.min(img_h.saturating_sub(origin_y));

    for y in 0..copy_h {
        let y_row = &planes[0][y * y_stride..y * y_stride + copy_w];
        let a_row = alpha_y.map(|a| &a[y * y_stride..y * y_stride + copy_w]);
        let cy0 = (y >> 1).min(ch - 1);
        let cy1 = if y & 1 == 0 {
            cy0.saturating_sub(1)
        } else {
            (cy0 + 1).min(ch - 1)
        };
        let cb0 = &planes[1][cy0 * c_stride..cy0 * c_stride + cw];
        let cb1 = &planes[1][cy1 * c_stride..cy1 * c_stride + cw];
        let cr0 = &planes[2][cy0 * c_stride..cy0 * c_stride + cw];
        let cr1 = &planes[2][cy1 * c_stride..cy1 * c_stride + cw];
        let dst_row = &mut dst_rgba[((origin_y + y) * img_w + origin_x) * 4..][..copy_w * 4];
        for x in 0..copy_w {
            let cx0 = (x >> 1).min(cw - 1);
            let cx1 = if x & 1 == 0 {
                cx0.saturating_sub(1)
            } else {
                (cx0 + 1).min(cw - 1)
            };
            // Bilinear 4:2:0 -> 4:4:4 chroma upsampling in fixed point (16x scaled).
            let cb16 = 9 * i32::from(cb0[cx0])
                + 3 * i32::from(cb0[cx1])
                + 3 * i32::from(cb1[cx0])
                + i32::from(cb1[cx1])
                - 128 * 16;
            let cr16 = 9 * i32::from(cr0[cx0])
                + 3 * i32::from(cr0[cx1])
                + 3 * i32::from(cr1[cx0])
                + i32::from(cr1[cx1])
                - 128 * 16;
            let (r, g, b) = if color.full_range {
                let yv = i32::from(y_row[x]) << 14;
                // cb16/cr16 are 16x; multiply by coeff/16 so result is 14-bit fixed point.
                let r = ((yv + 1613 * cr16 + 8192) >> 14).clamp(0, 255) as u8;
                let g = ((yv - 192 * cb16 - 479 * cr16 + 8192) >> 14).clamp(0, 255) as u8;
                let b = ((yv + 1900 * cb16 + 8192) >> 14).clamp(0, 255) as u8;
                (r, g, b)
            } else {
                let yv = 19077 * (i32::from(y_row[x]) - 16);
                let r = ((yv + 1836 * cr16 + 8192) >> 14).clamp(0, 255) as u8;
                let g = ((yv - 218 * cb16 - 546 * cr16 + 8192) >> 14).clamp(0, 255) as u8;
                let b = ((yv + 2163 * cb16 + 8192) >> 14).clamp(0, 255) as u8;
                (r, g, b)
            };
            let dst = x * 4;
            dst_row[dst] = r;
            dst_row[dst + 1] = g;
            dst_row[dst + 2] = b;
            dst_row[dst + 3] = a_row.map_or(255, |a| a[x]);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn encode_prepared_grid_tiles_parallel(
    tiles: &[PreparedTile],
    tile_w: usize,
    tile_h: usize,
    color: Color,
    qp: u8,
    alpha_qp: Option<u8>,
    want_recon: bool,
) -> Result<
    (
        Vec<IntraPicture>,
        Option<Vec<adaptive::Reference>>,
        Option<Vec<IntraPicture>>,
        Option<Vec<adaptive::Reference>>,
    ),
    WriteError,
> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let n = tiles.len();
    let workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n)
        .max(1);
    let next_idx = AtomicUsize::new(0);
    let color_results: Vec<
        std::sync::Mutex<Option<Result<(IntraPicture, Option<adaptive::Reference>), WriteError>>>,
    > = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    let alpha_results: Vec<
        std::sync::Mutex<Option<Result<(IntraPicture, Option<adaptive::Reference>), WriteError>>>,
    > = if alpha_qp.is_some() {
        (0..n).map(|_| std::sync::Mutex::new(None)).collect()
    } else {
        Vec::new()
    };

    let tuning = crate::preset::current_tuning();
    let next_idx_ref = &next_idx;
    let color_results_ref = &color_results;
    let alpha_results_ref = &alpha_results;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let worker_tuning = tuning.clone();
            scope.spawn(move || {
                let _tuning_scope = crate::preset::enter_tuning_scope(worker_tuning);
                loop {
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    let tile = &tiles[idx];
                    let yuv = Yuv420 {
                        width: tile_w as u32,
                        height: tile_h as u32,
                        y: &tile.y,
                        cb: &tile.cb,
                        cr: &tile.cr,
                        color: Some(color),
                    };
                    let color_res = if want_recon {
                        adaptive::encode_still_with_recon(yuv, qp, still_color_options())
                    } else {
                        encode_adaptive_picture(yuv, qp, still_color_options()).map(|p| (p, None))
                    };
                    *color_results_ref[idx].lock().unwrap() = Some(color_res);

                    if let (Some(aqp), Some(alpha_y)) = (alpha_qp, tile.alpha_y.as_deref()) {
                        let alpha_res =
                            encode_alpha_plane(alpha_y, tile_w, tile_h, aqp, want_recon);
                        *alpha_results_ref[idx].lock().unwrap() = Some(alpha_res);
                    }
                }
            });
        }
    });

    let mut color_pics = Vec::with_capacity(n);
    let mut color_refs = want_recon.then(|| Vec::with_capacity(n));
    for slot in color_results {
        let (pic, cref) = slot.into_inner().unwrap().ok_or(WriteError::Sample)??;
        color_pics.push(pic);
        if let Some(refs) = color_refs.as_mut() {
            refs.push(cref.ok_or(WriteError::Raster)?);
        }
    }
    let (alpha_pics, alpha_refs) = if alpha_qp.is_some() {
        let mut pics = Vec::with_capacity(n);
        let mut refs = want_recon.then(|| Vec::with_capacity(n));
        for slot in alpha_results {
            let (pic, aref) = slot.into_inner().unwrap().ok_or(WriteError::Sample)??;
            pics.push(pic);
            if let Some(ref_vec) = refs.as_mut() {
                ref_vec.push(aref.ok_or(WriteError::Raster)?);
            }
        }
        (Some(pics), refs)
    } else {
        (None, None)
    };

    Ok((color_pics, color_refs, alpha_pics, alpha_refs))
}

/// Write an HEIC item without changing its coded picture bytes.
pub fn write_still(still: Still<'_>) -> Result<Vec<u8>, WriteError> {
    if still.width == 0 || still.height == 0 {
        return Err(WriteError::Dimensions);
    }
    let (profile, depth, length_size) = configuration(still.configuration)?;
    check_picture(still.sample, length_size)?;
    crate::heif::write(crate::heif::ImageItem {
        brand: if profile == 2 { b"heix" } else { b"heic" },
        item: b"hvc1",
        config_box: b"hvcC",
        configuration: still.configuration,
        width: still.width,
        height: still.height,
        depth,
        color: still.color,
        sample: still.sample,
    })
    .ok_or(WriteError::FileTooLarge)
}

fn configuration(config: &[u8]) -> Result<(u8, u8, usize), WriteError> {
    let invalid = WriteError::Configuration;
    let (header, mut tail) = config.split_at_checked(23).ok_or(invalid)?;
    let profile = header[1] & 31;
    let depth = 8 + (header[17] & 7);
    let length_size = usize::from(header[21] & 3) + 1;
    if header[0] != 1
        || !matches!(profile, 1 | 2)
        || header[16] & 3 != 1
        || header[17] & 7 != header[18] & 7
        || !matches!(depth, 8 | 10)
        || (profile == 1 && depth != 8)
        || length_size == 3
    {
        return Err(invalid);
    }

    let mut parameter_sets = 0;
    for _ in 0..header[22] {
        let (array, rest) = tail.split_at_checked(3).ok_or(invalid)?;
        tail = rest;
        let kind = array[0] & 63;
        let count = u16::from_be_bytes([array[1], array[2]]);
        if (32..=34).contains(&kind) {
            if array[0] & 0x80 == 0 || count == 0 {
                return Err(invalid);
            }
            parameter_sets |= 1 << (kind - 32);
        }
        for _ in 0..count {
            let (size, rest) = tail.split_at_checked(2).ok_or(invalid)?;
            let size = usize::from(u16::from_be_bytes([size[0], size[1]]));
            let (nal, rest) = rest.split_at_checked(size).ok_or(invalid)?;
            if nal_type(nal) != Some(kind) {
                return Err(invalid);
            }
            tail = rest;
        }
    }
    if !tail.is_empty() || parameter_sets != 0b111 {
        return Err(invalid);
    }
    Ok((profile, depth, length_size))
}

fn nal_type(nal: &[u8]) -> Option<u8> {
    let [first, second, ..] = nal else {
        return None;
    };
    // Only single-layer samples, with a valid temporal identifier.
    (first & 0x81 == 0 && second >> 3 == 0 && second & 7 != 0).then_some((first >> 1) & 63)
}

fn check_picture(mut sample: &[u8], length_size: usize) -> Result<(), WriteError> {
    let invalid = WriteError::Sample;
    let mut picture = false;
    while !sample.is_empty() {
        let (size, rest) = sample.split_at_checked(length_size).ok_or(invalid)?;
        let len = size
            .iter()
            .fold(0usize, |len, &byte| (len << 8) | usize::from(byte));
        let (nal, rest) = rest.split_at_checked(len).ok_or(invalid)?;
        let kind = nal_type(nal).ok_or(invalid)?;
        match kind {
            16..=21 => {
                let first_slice = nal.get(2).ok_or(invalid)? & 0x80 != 0;
                if first_slice == picture {
                    return Err(invalid);
                }
                picture = true;
            }
            35 | 38..=40 => {}
            _ => return Err(invalid),
        }
        sample = rest;
    }
    if picture {
        Ok(())
    } else {
        Err(invalid)
    }
}
