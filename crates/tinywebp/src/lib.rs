//! Native WebP still decoding and lossless coding.

#![forbid(unsafe_code)]

mod alpha;
mod animation;
mod decode;
mod riff;
mod still;
mod stream;
mod transform;
mod vp8;

use std::{error::Error, fmt, sync::OnceLock};
use stream::{ImageKind, ImageStream};
use tinyimg_entropy::BitWriter;

pub use alpha::recompress_alpha;
pub use animation::{recompress_animation, recompress_vp8_animation};
pub use still::{
    decode_lossless, decode_lossless_srgb, decode_lossy, recompress_lossless,
    recompress_vp8_still, LosslessRaster, LossyRaster,
};
pub use vp8::encode::{encode_lossy, LossyOptions};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn par_join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    rayon::join(a, b)
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn par_join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    (a(), b())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn par_map<T, R, F>(items: Vec<T>, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync + Send,
{
    use rayon::prelude::*;
    if items.len() <= 1 {
        items.into_iter().map(f).collect()
    } else {
        items.into_par_iter().map(f).collect()
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn par_map<T, R, F>(items: Vec<T>, f: F) -> Vec<R>
where
    F: Fn(T) -> R,
{
    items.into_iter().map(f).collect()
}

const LOG_LUT_LEN: usize = 1 << 16;

pub(crate) fn slog_f64_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(LOG_LUT_LEN);
        table.push(0.0);
        for v in 1..LOG_LUT_LEN as u32 {
            let f = f64::from(v);
            table.push(f * f.log2());
        }
        table
    })
}

#[inline(always)]
pub(crate) fn slog_f64(table: &[f64], v: u32) -> f64 {
    if let Some(&val) = table.get(v as usize) {
        val
    } else {
        let f = f64::from(v);
        f * f.log2()
    }
}

pub(crate) fn log2_f32_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(LOG_LUT_LEN);
        table.push(0.0);
        for v in 1..LOG_LUT_LEN as u32 {
            table.push((v as f32).log2());
        }
        table
    })
}

#[inline(always)]
pub(crate) fn log2_f32(table: &[f32], v: u32) -> f32 {
    if let Some(&val) = table.get(v as usize) {
        val
    } else {
        (v as f32).log2()
    }
}

struct Choice {
    stream: ImageStream,
    header: BitWriter,
    data: Vec<u32>,
    stride: usize,
    kind: ImageKind,
}

impl Choice {
    fn byte_len(&self) -> usize {
        self.stream.byte_len()
    }

    fn smaller(self, other: Self) -> Self {
        if other.byte_len().div_ceil(2) < self.byte_len().div_ceil(2) {
            other
        } else {
            self
        }
    }
}

const PHOTO_MIN_PIXELS: usize = 192 * 1024;
const ENTROPY_TILE_BITS: u8 = 3;
const MAX_PIXELS: usize = 25_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodeError {
    Dimensions,
    SampleCount,
    ResourceLimit,
    LossyOptions,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Dimensions => "WebP dimensions must be in 1..=16384",
            Self::SampleCount => "RGBA sample count does not match WebP dimensions",
            Self::ResourceLimit => "WebP raster exceeds the encoder's working set limit",
            Self::LossyOptions => "Invalid VP8 encoding settings",
        })
    }
}

impl Error for EncodeError {}

/// Encode tightly packed 8-bit RGBA as a still WebP. Hidden RGB is retained.
pub fn encode_lossless(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodeError> {
    let bitstream = encode_bitstream(rgba, width, height, false)?;
    let pad = bitstream.len() & 1;
    let mut output = Vec::with_capacity(20 + bitstream.len() + pad);
    output.extend_from_slice(b"RIFF");
    output.extend_from_slice(&((12 + bitstream.len() + pad) as u32).to_le_bytes());
    output.extend_from_slice(b"WEBPVP8L");
    output.extend_from_slice(&(bitstream.len() as u32).to_le_bytes());
    output.extend_from_slice(&bitstream);
    output.resize(output.len() + pad, 0);
    Ok(output)
}

fn encode_bitstream(
    rgba: &[u8],
    width: u32,
    height: u32,
    refine_prediction: bool,
) -> Result<Vec<u8>, EncodeError> {
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err(EncodeError::Dimensions);
    }
    let count = width as usize * height as usize;
    if rgba.len() != count * 4 {
        return Err(EncodeError::SampleCount);
    }
    // The matcher keeps a bounded window. The raster, residuals and tokens
    // still scale with image size.
    if count > MAX_PIXELS {
        return Err(EncodeError::ResourceLimit);
    }
    let width = width as usize;
    let height = height as usize;
    let pixels: Vec<_> = rgba
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes([p[2], p[1], p[0], p[3]]))
        .collect();
    let alpha = rgba.iter().skip(3).step_by(4).any(|&sample| sample != 255);
    let header = || {
        let mut bits = BitWriter {
            output: vec![0x2f],
            pending: 0,
            bits: 0,
        };
        bits.put((width - 1) as u16, 14);
        bits.put((height - 1) as u16, 14);
        bits.put(u16::from(alpha), 1);
        bits.put(0, 3);
        bits
    };
    let finish = |mut bits: BitWriter, data: &[u32], stride, kind| {
        bits.put(0, 1); // End of the transform list.
        Choice {
            header: bits.clone(),
            stream: stream::prepare_image(bits, data, stride, kind),
            data: data.to_vec(),
            stride,
            kind,
        }
    };
    let write_prediction_header = |modes: &[u32], tile_bits: u8, subtract_green| {
        let mut bits = header();
        if subtract_green {
            bits.put(1, 1);
            bits.put(2, 2);
        }
        bits.put(1, 1);
        bits.put(0, 2);
        bits.put(u16::from(tile_bits - 2), 3);
        stream::write_image(
            &mut bits,
            modes,
            width.div_ceil(1usize << tile_bits),
            ImageKind::Subimage,
        );
        bits
    };
    let write_color_transform = |bits: &mut BitWriter, color_modes: &[u32], tile_bits: u8| {
        if color_modes.iter().all(|&m| (m & 0x00ff_ffff) == 0) {
            return;
        }
        let uniform = color_modes.len() >= 2 && color_modes.iter().all(|&m| m == color_modes[0]);
        let effective_bits = if uniform {
            let large_bits = (usize::BITS - (width.max(height) - 1).leading_zeros()).min(9) as u8;
            large_bits.max(tile_bits)
        } else {
            tile_bits
        };
        bits.put(1, 1);
        bits.put(1, 2);
        bits.put(u16::from(effective_bits - 2), 3);
        if effective_bits != tile_bits {
            let tile = 1usize << effective_bits;
            let compact = vec![color_modes[0]; width.div_ceil(tile) * height.div_ceil(tile)];
            stream::write_image(bits, &compact, width.div_ceil(tile), ImageKind::Subimage);
        } else {
            stream::write_image(
                bits,
                color_modes,
                width.div_ceil(1usize << tile_bits),
                ImageKind::Subimage,
            );
        }
    };
    let finish_with_color = |pred_bits: BitWriter, residuals: &[u32], kind: ImageKind| {
        let bit_bytes = |bits: &BitWriter| (bits.output.len() * 8 + usize::from(bits.bits)) as f64 / 8.0;
        let eval_cc = |tb: u8| {
            let (cm, cr) = transform::cross_color(residuals, width, height, tb);
            let mut cb = pred_bits.clone();
            write_color_transform(&mut cb, &cm, tb);
            let est = transform::literal_estimate(&cr, width) + bit_bytes(&cb);
            (est, cb, cr)
        };
        let (c4, (c5, c6)) = par_join(|| eval_cc(4), || par_join(|| eval_cc(5), || eval_cc(6)));
        let best_cc = [c4, c5, c6]
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        let (_, best_cb, best_cr) = best_cc;
        let (plain, colored) = par_join(
            || finish(pred_bits, residuals, width, kind),
            || finish(best_cb, &best_cr, width, kind),
        );
        plain.smaller(colored)
    };
    let prediction_header = |modes: &[u32], tile_bits, subtract_green| {
        let original = write_prediction_header(modes, tile_bits, subtract_green);
        if modes.len() < 2 || modes.iter().any(|&mode| mode != modes[0]) {
            return original;
        }
        // A uniform predictor produces the same residuals at any tile size.
        let large_bits = (usize::BITS - (width.max(height) - 1).leading_zeros()).min(9) as u8;
        if large_bits <= tile_bits {
            return original;
        }
        let tile = 1 << large_bits;
        let compact_modes = vec![modes[0]; width.div_ceil(tile) * height.div_ceil(tile)];
        let compact = write_prediction_header(&compact_modes, large_bits, subtract_green);
        let bit_len = |bits: &BitWriter| bits.output.len() * 8 + usize::from(bits.bits);
        if bit_len(&compact) < bit_len(&original) {
            compact
        } else {
            original
        }
    };

    let mut best;
    if let Some((palette, indices, stride)) = transform::indexed(&pixels, width) {
        let mut bits = header();
        bits.put(1, 1);
        bits.put(3, 2);
        bits.put((palette.len() - 1) as u16, 8);
        stream::write_image(&mut bits, &palette, palette.len(), ImageKind::Subimage);
        // For a small, unpacked palette with alpha, flat areas can compress
        // as runs while the remaining indices are cheap to write directly.
        let try_runs = alpha && (17..=64).contains(&palette.len()) && indices.len() >= 4096;
        // With constant RGB, predicting the alpha channel can compress a
        // smooth mask more effectively than predicting arbitrary indices.
        let try_alpha_pred = alpha && palette.len() > 16 && pixels.len() >= 4096 && {
            let rgb = pixels[0] & 0x00ff_ffff;
            pixels.iter().all(|&pixel| pixel & 0x00ff_ffff == rgb)
        };
        let ((c_pixels, c_runs), (c_indexed, c_alpha)) = par_join(
            || {
                par_join(
                    || finish(header(), &pixels, width, ImageKind::Pixels),
                    || {
                        try_runs
                            .then(|| finish(bits.clone(), &indices, stride, ImageKind::IndexedRuns))
                    },
                )
            },
            || {
                par_join(
                    || finish(bits.clone(), &indices, stride, ImageKind::Indexed),
                    || {
                        try_alpha_pred.then(|| {
                            let (modes, residuals) =
                                transform::predict_alpha(&pixels, width, height);
                            let bits = prediction_header(&modes, 5u8, false);
                            finish(bits, &residuals, width, ImageKind::AlphaResiduals)
                        })
                    },
                )
            },
        );
        best = c_pixels;
        for candidate in [c_runs, Some(c_indexed), c_alpha].into_iter().flatten() {
            if candidate.byte_len() < best.byte_len() {
                best = candidate;
            }
        }
    } else {
        let green: Vec<_> = pixels
            .iter()
            .copied()
            .map(transform::subtract_green)
            .collect();
        let mut green_bits = header();
        green_bits.put(1, 1);
        green_bits.put(2, 2);
        let green_kind = if alpha {
            ImageKind::Pixels
        } else {
            ImageKind::SubtractGreen
        };
        let photo = !alpha && count >= PHOTO_MIN_PIXELS;
        let mixed =
            alpha && count >= PHOTO_MIN_PIXELS && rgba.iter().skip(3).step_by(4).any(|&a| a == 255);

        enum PredResult {
            Photo {
                modes: Vec<u32>,
                residuals: Vec<u32>,
                estimate: f64,
            },
            Other {
                uniform: bool,
                predicted_len: usize,
                ordinary: Choice,
                runs: Option<Choice>,
                raw: Option<Choice>,
                refine_mixed: Option<(Choice, Choice)>,
            },
        }

        let (green_choice, pred_result) = par_join(
            || finish(green_bits, &green, width, green_kind),
            || {
                let (modes, residuals) = if photo || mixed {
                    transform::predict::<true, 16>(&green, width, height)
                } else {
                    transform::predict::<false, 16>(&green, width, height)
                };
                let uniform = modes.iter().all(|&mode| mode == modes[0]);
                let kind = if mixed {
                    ImageKind::MixedResiduals
                } else if alpha {
                    ImageKind::Pixels
                } else if photo {
                    // A single predictor across the whole image is a cheap signal
                    // that repeated residuals can extend over more rows.
                    if uniform {
                        ImageKind::SmoothResiduals
                    } else {
                        ImageKind::PhotoResiduals
                    }
                } else {
                    ImageKind::OpaqueResiduals
                };
                if matches!(kind, ImageKind::PhotoResiduals) {
                    let estimate = transform::literal_estimate(&residuals, width);
                    PredResult::Photo {
                        modes,
                        residuals,
                        estimate,
                    }
                } else {
                    let bits = prediction_header(&modes, transform::TILE_BITS, true);
                    let try_runs = matches!(kind, ImageKind::OpaqueResiduals)
                        && count >= 4096
                        && modes.iter().all(|&mode| mode == 0xff00_0200)
                        && residuals.iter().filter(|&&pixel| pixel == 0).count() > count * 3 / 4;
                    // Highly regular alpha gradients can also benefit from predicting
                    // RGB directly. Their simple residuals use the ordinary matcher.
                    let rgb_gradient =
                        alpha && !mixed && (4096..=1024 * 1024).contains(&count) && uniform && {
                            let sample = residuals.iter().step_by(257);
                            let size = sample.len();
                            sample.filter(|&&pixel| pixel == 0).count() * 32 >= size * 31
                        };
                    let smooth_photo = matches!(kind, ImageKind::SmoothResiduals)
                        && count <= 1024 * 1024
                        && stream::has_sparse_residuals(&residuals);
                    let try_raw = rgb_gradient || smooth_photo;
                    let try_refine_mixed = refine_prediction && mixed && count <= 1024 * 1024;

                    let ((ordinary, runs), (raw, refine_mixed)) = par_join(
                        || {
                            par_join(
                                || finish(bits.clone(), &residuals, width, kind),
                                || {
                                    try_runs.then(|| {
                                        finish(
                                            bits.clone(),
                                            &residuals,
                                            width,
                                            ImageKind::RunResiduals,
                                        )
                                    })
                                },
                            )
                        },
                        || {
                            par_join(
                                || {
                                    try_raw.then(|| {
                                        let raw = transform::predict_uniform(
                                            &pixels,
                                            width,
                                            (modes[0] >> 8) as u8,
                                        );
                                        let bits =
                                            prediction_header(&modes, transform::TILE_BITS, false);
                                        let raw_kind = if smooth_photo {
                                            ImageKind::SmoothRunResiduals
                                        } else {
                                            kind
                                        };
                                        finish(bits, &raw, width, raw_kind)
                                    })
                                },
                                || {
                                    try_refine_mixed.then(|| {
                                        par_join(
                                            || {
                                                let (modes, residuals) = transform::predict_entropy(
                                                    &green,
                                                    width,
                                                    height,
                                                    ENTROPY_TILE_BITS,
                                                    true,
                                                );
                                                finish(
                                                    prediction_header(
                                                        &modes,
                                                        ENTROPY_TILE_BITS,
                                                        true,
                                                    ),
                                                    &residuals,
                                                    width,
                                                    kind,
                                                )
                                            },
                                            || {
                                                let (modes, residuals) = transform::predict_entropy(
                                                    &pixels,
                                                    width,
                                                    height,
                                                    ENTROPY_TILE_BITS,
                                                    true,
                                                );
                                                finish(
                                                    prediction_header(
                                                        &modes,
                                                        ENTROPY_TILE_BITS,
                                                        false,
                                                    ),
                                                    &residuals,
                                                    width,
                                                    kind,
                                                )
                                            },
                                        )
                                    })
                                },
                            )
                        },
                    );
                    let predicted_len = ordinary.byte_len();
                    PredResult::Other {
                        uniform,
                        predicted_len,
                        ordinary,
                        runs,
                        raw,
                        refine_mixed,
                    }
                }
            },
        );

        // Also keep a close runner-up so optimal DP + meta-Huffman refinement
        // can decide between close transform pipelines (e.g. Pred+Color vs Green vs Raw).
        let mut runner_up: Option<Choice> = None;
        let consider = |best: &mut Choice, runner_up: &mut Option<Choice>, cand: Choice| {
            if cand.byte_len().div_ceil(2) < best.byte_len().div_ceil(2) {
                let prev = std::mem::replace(best, cand);
                if runner_up
                    .as_ref()
                    .is_none_or(|r| prev.byte_len() < r.byte_len())
                {
                    *runner_up = Some(prev);
                }
            } else if runner_up
                .as_ref()
                .is_none_or(|r| cand.byte_len() < r.byte_len())
            {
                *runner_up = Some(cand);
            }
        };
        best = green_choice;
        let green_len = best.byte_len();
        match pred_result {
            PredResult::Photo {
                modes,
                residuals,
                estimate,
            } => {
                // Evaluate predictor tile sizes 3 (8x8), 4 (16x16), and 5 (32x32) on SubtractGreen,
                // plus Predictor+CrossColor directly on raw RGB pixels (tile sizes 3 and 4).
                let bit_bytes =
                    |bits: &BitWriter| (bits.output.len() * 8 + usize::from(bits.bits)) as f64 / 8.0;
                if estimate <= best.byte_len() as f64 * 1.08 {
                    let ((e3, (e4, e5)), (r3, r4)) = par_join(
                        || {
                            par_join(
                                || {
                                    let (m, r) =
                                        transform::predict_entropy(&green, width, height, 3, false);
                                    let h = prediction_header(&m, 3, true);
                                    let est = transform::literal_estimate(&r, width) + bit_bytes(&h);
                                    (est, h, r)
                                },
                                || {
                                    par_join(
                                        || {
                                            let (m, r) = transform::predict_entropy(
                                                &green, width, height, 4, false,
                                            );
                                            let h = prediction_header(&m, 4, true);
                                            let est = transform::literal_estimate(&r, width)
                                                + bit_bytes(&h);
                                            (est, h, r)
                                        },
                                        || {
                                            let (m, r) = transform::predict_entropy(
                                                &green, width, height, 5, false,
                                            );
                                            let h = prediction_header(&m, 5, true);
                                            let est = transform::literal_estimate(&r, width)
                                                + bit_bytes(&h);
                                            (est, h, r)
                                        },
                                    )
                                },
                            )
                        },
                        || {
                            par_join(
                                || {
                                    let (m, r) = transform::predict_entropy(
                                        &pixels, width, height, 3, false,
                                    );
                                    let h = prediction_header(&m, 3, false);
                                    let est = transform::literal_estimate(&r, width) + bit_bytes(&h);
                                    (est, h, r)
                                },
                                || {
                                    let (m, r) = transform::predict_entropy(
                                        &pixels, width, height, 4, false,
                                    );
                                    let h = prediction_header(&m, 4, false);
                                    let est = transform::literal_estimate(&r, width) + bit_bytes(&h);
                                    (est, h, r)
                                },
                            )
                        },
                    );
                    let base_h = prediction_header(&modes, transform::TILE_BITS, true);
                    let base_est = estimate + bit_bytes(&base_h);
                    let (_, best_g_h, best_g_r) = [e3, e4, e5, (base_est, base_h, residuals)]
                        .into_iter()
                        .min_by(|a, b| a.0.total_cmp(&b.0))
                        .unwrap();
                    let (_, best_r_h, best_r_r) = if r3.0 < r4.0 { r3 } else { r4 };
                    let (cand_green, cand_raw) = par_join(
                        || finish_with_color(best_g_h, &best_g_r, ImageKind::PhotoResiduals),
                        || finish_with_color(best_r_h, &best_r_r, ImageKind::PhotoResiduals),
                    );
                    consider(&mut best, &mut runner_up, cand_green);
                    consider(&mut best, &mut runner_up, cand_raw);
                } else {
                    let candidate = finish_with_color(
                        prediction_header(&modes, transform::TILE_BITS, true),
                        &residuals,
                        ImageKind::PhotoResiduals,
                    );
                    consider(&mut best, &mut runner_up, candidate);
                }
            }
            PredResult::Other {
                uniform,
                predicted_len,
                ordinary,
                runs,
                raw,
                refine_mixed,
            } => {
                consider(&mut best, &mut runner_up, ordinary);
                if let Some(runs) = runs {
                    consider(&mut best, &mut runner_up, runs);
                }
                if let Some(raw) = raw {
                    consider(&mut best, &mut runner_up, raw);
                }
                // Mixed rasters are large and gain little from the slower
                // selection. Elsewhere try it when the basic predictors came
                // close to the best stream.
                if !mixed && !uniform && predicted_len <= best.byte_len() * 108 / 100 {
                    let (e3, e4) = par_join(
                        || {
                            let (m, r) =
                                transform::predict_entropy(&green, width, height, 3, alpha);
                            let h = prediction_header(&m, 3, true);
                            let est = transform::literal_estimate(&r, width)
                                + (h.output.len() * 8 + usize::from(h.bits)) as f64 / 8.0;
                            (est, h, r)
                        },
                        || {
                            let (m, r) =
                                transform::predict_entropy(&green, width, height, 4, alpha);
                            let h = prediction_header(&m, 4, true);
                            let est = transform::literal_estimate(&r, width)
                                + (h.output.len() * 8 + usize::from(h.bits)) as f64 / 8.0;
                            (est, h, r)
                        },
                    );
                    let (_, bits, residuals) = if e3.0 <= e4.0 { e3 } else { e4 };
                    let entropy_kind = if alpha {
                        ImageKind::Pixels
                    } else {
                        ImageKind::OpaqueResiduals
                    };
                    let candidate = if count >= 4096 {
                        finish_with_color(bits, &residuals, entropy_kind)
                    } else {
                        finish(bits, &residuals, width, entropy_kind)
                    };
                    consider(&mut best, &mut runner_up, candidate);
                }
                if let Some((refine_green, refine_pixels)) = refine_mixed {
                    consider(&mut best, &mut runner_up, refine_green);
                    consider(&mut best, &mut runner_up, refine_pixels);
                }
            }
        }
        // Without subtract-green the raw stream is rarely much smaller, so
        // skip it once prediction has clearly beaten the green stream.
        if best.byte_len() * 5 > green_len * 4 {
            let candidate = finish(header(), &pixels, width, ImageKind::Pixels);
            consider(&mut best, &mut runner_up, candidate);
        }

        let refine_second = runner_up.filter(|r| {
            count <= 1024 * 1024 && r.byte_len() <= best.byte_len() * 102 / 100
        });
        let Choice {
            stream,
            header,
            data,
            stride,
            kind,
        } = best;
        let refined = if let Some(second) = refine_second {
            let (a, b) = par_join(
                || stream::refine_final(header, &data, stride, kind, stream),
                || {
                    stream::refine_final(
                        second.header,
                        &second.data,
                        second.stride,
                        second.kind,
                        second.stream,
                    )
                },
            );
            a.smaller(b)
        } else {
            stream::refine_final(header, &data, stride, kind, stream)
        };
        let mut out = refined.write();
        out.align();
        return Ok(out.output);
    }

    let Choice {
        stream,
        header,
        data,
        stride,
        kind,
    } = best;
    let mut best = stream::refine_final(header, &data, stride, kind, stream).write();
    best.align();
    Ok(best.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_photo_rgba(w: u32, h: u32, alpha: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        let mut state = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((state >> 24) as i32 % 17) - 8;
                let r = ((x * 255 / w) as i32 + noise).clamp(0, 255) as u8;
                let g = ((y * 255 / h) as i32 + (noise / 2)).clamp(0, 255) as u8;
                let b = (((x + y) * 127 / (w + h)) as i32 - noise).clamp(0, 255) as u8;
                let a = if alpha {
                    if (x / 16 + y / 16) % 3 == 0 {
                        255
                    } else {
                        ((x * 3 + y * 5) & 255) as u8
                    }
                } else {
                    255
                };
                out.extend_from_slice(&[r, g, b, a]);
            }
        }
        out
    }

    fn make_smooth_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 255 / w) as u8;
                let g = (y * 255 / h) as u8;
                let b = ((x / 4 + y / 4) & 255) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }

    fn make_indexed_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let idx = ((x / 8) ^ (y / 8)) & 31;
                let r = (idx * 8) as u8;
                let g = ((idx * 13) & 255) as u8;
                let b = ((idx * 29) & 255) as u8;
                let a = if idx % 4 == 0 { 255 } else { (idx * 7) as u8 };
                out.extend_from_slice(&[r, g, b, a]);
            }
        }
        out
    }

    fn make_anim_webp(frames: &[(&[u8], u32, u32)], w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF\x00\x00\x00\x00WEBP");
        riff::write_header(&mut out, b"VP8X", 10);
        out.extend_from_slice(&[riff::ANIMATION_FLAG | riff::ALPHA_FLAG, 0, 0, 0]);
        out.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
        out.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
        riff::write_header(&mut out, b"ANIM", 6);
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        for &(vp8l_bs, fw, fh) in frames {
            let padded = vp8l_bs.len().next_multiple_of(2);
            riff::write_header(&mut out, b"ANMF", 16 + 8 + padded);
            out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&(fw - 1).to_le_bytes()[..3]);
            out.extend_from_slice(&(fh - 1).to_le_bytes()[..3]);
            out.extend_from_slice(&[40, 0, 0, 0]);
            riff::write_header(&mut out, b"VP8L", vp8l_bs.len());
            out.extend_from_slice(vp8l_bs);
            if vp8l_bs.len() & 1 != 0 {
                out.push(0);
            }
        }
        riff::set_riff_size(&mut out);
        out
    }

    #[test]
    fn lossless_roundtrip_all_modes() {
        let cases: Vec<(&str, Vec<u8>, u32, u32, bool)> = vec![
            ("photo_512", make_photo_rgba(512, 512, false), 512, 512, false),
            ("medium_256", make_photo_rgba(256, 256, false), 256, 256, false),
            ("mixed_512", make_photo_rgba(512, 512, true), 512, 512, true),
            ("smooth_512", make_smooth_rgba(512, 512), 512, 512, false),
            ("indexed_256", make_indexed_rgba(256, 256), 256, 256, false),
        ];
        for (name, rgba, w, h, refine) in &cases {
            let bs = encode_bitstream(rgba, *w, *h, *refine).unwrap();
            let decoded = decode::decode_rgba(&bs).unwrap();
            assert_eq!(decoded, *rgba, "pixel mismatch on {name}");
        }
    }

    #[test]
    fn parallel_animation_recompress_preserves_order_and_pixels() {
        let mut expected_rgba = Vec::new();
        let mut frame_streams = Vec::new();
        for f in 0..6u32 {
            let mut rgba = make_photo_rgba(96, 96, false);
            for (i, b) in rgba.iter_mut().enumerate() {
                if i % 4 != 3 {
                    *b = b.wrapping_add((f * 23) as u8);
                }
            }
            let mut bits = BitWriter {
                output: vec![0x2f],
                pending: 0,
                bits: 0,
            };
            bits.put(95, 14);
            bits.put(95, 14);
            bits.put(0, 1);
            bits.put(0, 3);
            bits.put(0, 1);
            let pixels: Vec<u32> = rgba
                .chunks_exact(4)
                .map(|p| u32::from_le_bytes([p[2], p[1], p[0], p[3]]))
                .collect();
            stream::write_image(&mut bits, &pixels, 96, ImageKind::Pixels);
            bits.align();
            expected_rgba.push(rgba);
            frame_streams.push(bits.output);
        }
        // Include duplicate frames to verify deduplication and exact order preservation.
        let order = [0usize, 1, 2, 0, 3, 4, 5, 2];
        let anim_frames: Vec<(&[u8], u32, u32)> = order
            .iter()
            .map(|&idx| (frame_streams[idx].as_slice(), 96, 96))
            .collect();
        let anim = make_anim_webp(&anim_frames, 96, 96);
        let recompressed = recompress_animation(&anim).unwrap();
        assert!(recompressed.len() < anim.len());

        // Decode every ANMF frame in order and verify pixel-exact identity.
        let ext = riff::Extended::read(&recompressed).unwrap();
        let mut chunks = ext.chunks;
        let mut frame_idx = 0;
        while !chunks.is_empty() {
            let chunk = riff::Chunk::take(&mut chunks).unwrap();
            if &chunk.tag == b"ANMF" {
                let mut sub = &chunk.payload[16..];
                let vp8l = riff::Chunk::take(&mut sub).unwrap();
                assert_eq!(&vp8l.tag, b"VP8L");
                let decoded = decode::decode_rgba(vp8l.payload).unwrap();
                assert_eq!(decoded, expected_rgba[order[frame_idx]]);
                frame_idx += 1;
            }
        }
        assert_eq!(frame_idx, order.len());
    }

    #[test]
    fn match_len_matches_naive_at_every_offset() {
        for len in 0..=40 {
            let a: Vec<u32> = (0..len as u32).map(|i| i.wrapping_mul(0x9e37_79b1)).collect();
            for diff_at in 0..=len {
                let mut b = a.clone();
                if diff_at < len {
                    b[diff_at] ^= 1;
                }
                assert_eq!(stream::match_len(&a, &b), diff_at);
            }
        }
    }
}
