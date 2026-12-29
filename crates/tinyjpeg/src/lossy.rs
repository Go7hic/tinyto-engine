//! Progressive JPEG encoding with a forward transform reusable across quality trials.

use super::{
    chroma_block,
    file::{Scan, Selector},
    raster_samples, rgb_mcu,
    transform::{self, ZIGZAG},
    Block, EncodeError, Jpeg, Raster, ReadLimits, Sampling, Segment,
};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const JFIF: &[u8] = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00";
// The search retains one transform at a time. Budget for both it and the
// padded quantized frame it needs while writing a candidate.
const MAX_WORKING_BYTES: usize = 1280 << 20;

#[derive(PartialEq, Eq)]
enum ScanLayout {
    Progressive,
    GrayBands,
    GrayRefinement(u8),
    Sequential,
}

pub struct ProgressiveEncoder {
    frame: Vec<u8>,
    components: Vec<Vec<PreparedBlock>>,
}

#[derive(Clone, Copy)]
struct PreparedBlock {
    coefficients: [f32; 64],
    deadzone: f32,
}

impl PreparedBlock {
    fn new(samples: [f32; 64]) -> Self {
        let coefficients = transform::forward(samples);
        let activity = coefficients[1..].iter().map(|v| v * v).sum::<f32>().sqrt() / 8.;
        // Texture masks small coefficient errors. Smooth blocks retain more
        // near-zero coefficients to keep gradients and edges stable.
        let deadzone = 0.55 + 0.05 * (activity / 16.).min(2.);
        Self {
            coefficients,
            deadzone,
        }
    }
}

impl ProgressiveEncoder {
    pub fn new(raster: Raster<'_>, sampling: Sampling) -> Result<Self, EncodeError> {
        let (width, height, color, samples) = raster_samples(&raster)?;
        let luma_sampling = if color && sampling == Sampling::Yuv420 {
            2
        } else {
            1
        };
        let side = luma_sampling * 8;
        let columns = width.div_ceil(side);
        let rows = height.div_ceil(side);
        let components = if color { 3 } else { 1 };
        let blocks = columns
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(luma_sampling * luma_sampling + components - 1))
            .ok_or(EncodeError::ResourceLimit)?;
        let bytes_per_block = std::mem::size_of::<PreparedBlock>()
            + std::mem::size_of::<Block>()
            + std::mem::size_of::<u64>();
        if blocks > MAX_WORKING_BYTES / bytes_per_block
            || blocks > ReadLimits::default().max_coefficient_bytes / std::mem::size_of::<Block>()
        {
            return Err(EncodeError::ResourceLimit);
        }
        let mut transformed = Vec::with_capacity(components);
        for index in 0..components {
            let scale = if index == 0 { luma_sampling } else { 1 };
            let count = columns * rows * scale * scale;
            let mut blocks = Vec::new();
            blocks
                .try_reserve_exact(count)
                .map_err(|_| EncodeError::ResourceLimit)?;
            blocks.resize(
                count,
                PreparedBlock {
                    coefficients: [0.; 64],
                    deadzone: 0.55,
                },
            );
            transformed.push(blocks);
        }

        if color {
            let [y_blocks, cb_blocks, cr_blocks] = transformed.as_mut_slice() else {
                unreachable!()
            };
            let stride = columns * luma_sampling;
            let y_row_len = luma_sampling * stride;
            let process_row = |(row, ((y_row, cb_row), cr_row)): (
                usize,
                ((&mut [PreparedBlock], &mut [PreparedBlock]), &mut [PreparedBlock]),
            )| {
                let y = row * side;
                for column in 0..columns {
                    let x = column * side;
                    let mcu = rgb_mcu(samples, (width, height), (x, y), side);
                    for v in 0..luma_sampling {
                        for h in 0..luma_sampling {
                            let block = std::array::from_fn(|i| {
                                mcu[(v * 8 + i / 8) * side + h * 8 + i % 8][0]
                            });
                            y_row[v * stride + column * luma_sampling + h] =
                                PreparedBlock::new(block);
                        }
                    }
                    cb_row[column] = PreparedBlock::new(chroma_block(&mcu, side, 1));
                    cr_row[column] = PreparedBlock::new(chroma_block(&mcu, side, 2));
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                y_blocks
                    .par_chunks_mut(y_row_len)
                    .zip(cb_blocks.par_chunks_mut(columns))
                    .zip(cr_blocks.par_chunks_mut(columns))
                    .enumerate()
                    .for_each(process_row);
            }
            #[cfg(target_arch = "wasm32")]
            {
                y_blocks
                    .chunks_mut(y_row_len)
                    .zip(cb_blocks.chunks_mut(columns))
                    .zip(cr_blocks.chunks_mut(columns))
                    .enumerate()
                    .for_each(process_row);
            }
        } else {
            let process_gray_row = |(row, gray_row): (usize, &mut [PreparedBlock])| {
                let y = row * side;
                for column in 0..columns {
                    let x = column * side;
                    let block = std::array::from_fn(|i| {
                        let px = (x + i % 8).min(width - 1);
                        let py = (y + i / 8).min(height - 1);
                        f32::from(samples[py * width + px]) - 128.
                    });
                    gray_row[column] = PreparedBlock::new(block);
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                transformed[0]
                    .par_chunks_mut(columns)
                    .enumerate()
                    .for_each(process_gray_row);
            }
            #[cfg(target_arch = "wasm32")]
            {
                transformed[0]
                    .chunks_mut(columns)
                    .enumerate()
                    .for_each(process_gray_row);
            }
        }

        let mut frame = vec![8];
        frame.extend((height as u16).to_be_bytes());
        frame.extend((width as u16).to_be_bytes());
        frame.push(components as u8);
        frame.extend([1, if luma_sampling == 2 { 0x22 } else { 0x11 }, 0]);
        if color {
            frame.extend([2, 0x11, 1, 3, 0x11, 1]);
        }
        Ok(Self {
            frame,
            components: transformed,
        })
    }

    /// Encodes the prepared pixels at a whole-number quality of 1 to 100.
    /// The ICC profile, when supplied, describes those input pixels.
    pub fn encode(&self, quality: u8, icc: Option<&[u8]>) -> Result<Vec<u8>, EncodeError> {
        self.encode_with_tables(f32::from(quality), icc, false, ScanLayout::Progressive)
    }

    /// Tries a quantization profile for subsampled photographs. It keeps more
    /// of the low chroma frequencies and quantizes mid and high luma more coarsely.
    pub fn encode_with_chroma_detail(
        &self,
        quality: u8,
        icc: Option<&[u8]>,
    ) -> Result<Vec<u8>, EncodeError> {
        self.encode_with_tables(f32::from(quality), icc, true, ScanLayout::Progressive)
    }

    /// Writes full-precision low and high AC bands separately in a grayscale frame.
    /// Band-specific Huffman tables can leave room for finer quantization.
    pub fn encode_grayscale_bands(
        &self,
        quality: u8,
        icc: Option<&[u8]>,
    ) -> Result<Vec<u8>, EncodeError> {
        self.encode_grayscale_bands_at(f32::from(quality), icc)
    }

    /// Allows a sub-step in the grayscale quantization ladder when a caller has a tight byte budget.
    pub fn encode_grayscale_bands_at(
        &self,
        quality: f32,
        icc: Option<&[u8]>,
    ) -> Result<Vec<u8>, EncodeError> {
        let layout = if self.components.len() == 1 {
            ScanLayout::GrayBands
        } else {
            ScanLayout::Progressive
        };
        self.encode_with_tables(quality, icc, true, layout)
    }

    /// Try a finer gray quantizer while keeping the incumbent's coefficient threshold.
    pub fn refine_grayscale_bands(&self, quality: u8) -> Result<Vec<u8>, EncodeError> {
        self.refine_grayscale_bands_at(quality, 0.5)
    }

    /// Encode a fine step without moving the coefficient cutoff of the base quality.
    pub fn refine_grayscale_bands_at(
        &self,
        quality: u8,
        step: f32,
    ) -> Result<Vec<u8>, EncodeError> {
        if self.components.len() != 1 {
            return Err(EncodeError::Quality);
        }
        self.encode_with_tables(
            f32::from(quality) + step,
            None,
            true,
            ScanLayout::GrayRefinement(quality),
        )
    }

    /// Use a finer step of the normal colour quantization ladder for a scan trial.
    pub fn refine_color_scan(&self, quality: u8) -> Result<Vec<u8>, EncodeError> {
        if self.components.len() != 3 {
            return Err(EncodeError::Quality);
        }
        self.encode_with_tables(
            (f32::from(quality) + 1.5).min(100.),
            None,
            false,
            ScanLayout::Progressive,
        )
    }

    /// Writes one baseline scan with the prepared transform's quantization profile.
    pub fn encode_sequential(
        &self,
        quality: u8,
        icc: Option<&[u8]>,
    ) -> Result<Vec<u8>, EncodeError> {
        self.encode_with_tables(f32::from(quality), icc, false, ScanLayout::Sequential)
    }

    fn encode_with_tables(
        &self,
        quality: f32,
        icc: Option<&[u8]>,
        chroma_detail: bool,
        layout: ScanLayout,
    ) -> Result<Vec<u8>, EncodeError> {
        if !(1.0..=100.0).contains(&quality) {
            return Err(EncodeError::Quality);
        }
        let profiles = icc_segments(icc.unwrap_or_default())?;
        let mut jpeg = Jpeg::frame(
            &[],
            0xc2,
            &self.frame,
            ReadLimits::default(),
            true,
            usize::MAX,
        )
        .map_err(|_| EncodeError::ResourceLimit)?;
        jpeg.metadata.push(Segment {
            marker: 0xe0,
            data: JFIF,
        });
        jpeg.metadata
            .extend(profiles.iter().map(|data| Segment { marker: 0xe2, data }));

        let mut tables = progressive_tables(quality, chroma_detail);
        let gray_bands = layout == ScanLayout::GrayBands;
        let gray_refinement = if let ScanLayout::GrayRefinement(anchor) = layout {
            tables[0][0] = tables[0][0].saturating_sub(1).max(1);
            Some(progressive_tables(f32::from(anchor), true)[0].map(|value| 1.0 / f32::from(value)))
        } else {
            None
        };
        if gray_bands {
            // Favor the larger structures in downsampled grayscale scans. The
            // low and mid bands use the finer table without an extra weight.
            for (index, quant) in tables[0].iter_mut().enumerate() {
                if index / 8 + index % 8 >= 6 {
                    *quant = (1.15 * f32::from(*quant)).round().min(255.) as u8;
                }
            }
        }
        let deadzone_scale = if gray_bands { 1.10 } else { 1. };
        let quantize_block = |((block, mask), source): ((&mut Block, &mut u64), &PreparedBlock),
                              reciprocal: &[f32; 64]| {
            for i in 0..64 {
                let value = source.coefficients[i] * reciprocal[i];
                let support = gray_refinement
                    .as_ref()
                    .map_or(value, |table| source.coefficients[i] * table[i]);
                block[i] = if i != 0 && support.abs() < source.deadzone * deadzone_scale {
                    0
                } else {
                    value.round() as i16
                };
            }
            for (k, &i) in ZIGZAG.iter().enumerate().skip(1) {
                *mask |= u64::from(block[i] != 0) << k;
            }
        };
        for (index, (component, transformed)) in
            jpeg.components.iter_mut().zip(&self.components).enumerate()
        {
            let table = tables[usize::from(index != 0)];
            let reciprocal = table.map(|value| 1.0 / f32::from(value));
            component.table = Some(table.map(u16::from));
            #[cfg(not(target_arch = "wasm32"))]
            if transformed.len() >= 256 {
                component
                    .blocks
                    .par_iter_mut()
                    .zip(component.ac_masks.par_iter_mut())
                    .zip(transformed.par_iter())
                    .for_each(|item| quantize_block(item, &reciprocal));
                continue;
            }
            component
                .blocks
                .iter_mut()
                .zip(&mut component.ac_masks)
                .zip(transformed)
                .for_each(|item| quantize_block(item, &reciprocal));
        }
        if layout == ScanLayout::Sequential {
            jpeg.marker = 0xc0;
            let selectors = (0..jpeg.components.len())
                .map(|component| {
                    let chroma = usize::from(component != 0);
                    Selector {
                        component,
                        dc: chroma,
                        ac: 4 + chroma,
                    }
                })
                .collect();
            let scan = Scan {
                selectors,
                first: 0,
                last: 63,
                high: 0,
                low: 0,
            };
            return jpeg.recode_scans(&[scan]).ok_or(EncodeError::Entropy);
        }
        if layout == ScanLayout::GrayBands {
            return jpeg.recode_grayscale_bands(5).ok_or(EncodeError::Entropy);
        }
        if gray_refinement.is_some() {
            return jpeg.recode_grayscale_bands(9).ok_or(EncodeError::Entropy);
        }
        let plan = jpeg.progressive_plan().ok_or(EncodeError::Entropy)?;
        if chroma_detail && jpeg.components.len() == 3 {
            let detail = detail_scan_plan();
            #[cfg(not(target_arch = "wasm32"))]
            let (bytes, alternate) =
                rayon::join(|| jpeg.recode_scans(&plan), || jpeg.recode_scans(&detail));
            #[cfg(target_arch = "wasm32")]
            let (bytes, alternate) = (jpeg.recode_scans(&plan), jpeg.recode_scans(&detail));
            let bytes = bytes.ok_or(EncodeError::Entropy)?;
            if let Some(alternate) = alternate {
                if alternate.len() < bytes.len() {
                    return Ok(alternate);
                }
            }
            return Ok(bytes);
        }
        jpeg.recode_scans(&plan).ok_or(EncodeError::Entropy)
    }
}

impl Jpeg<'_> {
    /// Match a standard tinyimg colour candidate with 4:2:0 sampling.
    pub fn color_search_quality(&self) -> Option<u8> {
        let [luma, cb, cr] = self.components.as_slice() else {
            return None;
        };
        if luma.sampling() != (2, 2) || cb.sampling() != (1, 1) || cr.sampling() != (1, 1) {
            return None;
        }
        (1..=99).find(|&quality| {
            let [luma_table, chroma_table] = progressive_tables(f32::from(quality), false);
            luma_table.map(u16::from) == *luma.quantization()
                && chroma_table.map(u16::from) == *cb.quantization()
                && cb.quantization() == cr.quantization()
        })
    }

    /// Match the table of a candidate produced by the encoder's normal gray search.
    pub fn grayscale_search_quality(&self) -> Option<u8> {
        let [component] = self.components.as_slice() else {
            return None;
        };
        (1..=99).find(|&quality| {
            progressive_tables(f32::from(quality), true)[0].map(u16::from)
                == *component.quantization()
        })
    }
}

fn detail_scan_plan() -> [Scan; 9] {
    let luma = Selector {
        component: 0,
        dc: 0,
        ac: 4,
    };
    let cb = Selector {
        component: 1,
        dc: 1,
        ac: 5,
    };
    let cr = Selector {
        component: 2,
        dc: 1,
        ac: 5,
    };
    let ac = |selector, first, last, high, low| Scan {
        selectors: vec![selector],
        first,
        last,
        high,
        low,
    };
    // Separate low luma frequencies on the first pass. Refine both bands
    // together so zero runs can cross the boundary on the later passes.
    [
        Scan {
            selectors: vec![luma, cb, cr],
            first: 0,
            last: 0,
            high: 0,
            low: 0,
        },
        ac(luma, 1, 5, 0, 2),
        ac(luma, 6, 63, 0, 2),
        ac(luma, 1, 63, 2, 1),
        ac(luma, 1, 63, 1, 0),
        ac(cb, 1, 63, 0, 1),
        ac(cb, 1, 63, 1, 0),
        ac(cr, 1, 63, 0, 1),
        ac(cr, 1, 63, 1, 0),
    ]
}

fn progressive_tables(quality: f32, chroma_detail: bool) -> [[u8; 64]; 2] {
    let scale = if quality < 50. {
        50. / quality
    } else {
        2. - 0.02 * quality
    };
    let mut tables = transform::tables(50);
    for (channel, table) in tables.iter_mut().enumerate() {
        let (anchor, strength) = if channel == 0 { (32., 1.) } else { (50., 0.75) };
        for (index, value) in table.iter_mut().enumerate() {
            let base = f32::from(*value);
            // Reduce the steep frequency weighting of the baseline tables.
            // Keep DC separate so the AC profile cannot move a flat tone.
            let step = if index == 0 {
                base
            } else {
                (base * anchor).sqrt()
            };
            let weight = if chroma_detail && index != 0 {
                let band = match index / 8 + index % 8 {
                    0..=2 => 0,
                    3..=5 => 1,
                    _ => 2,
                };
                [[0.9, 1.55, 1.7], [0.5, 1.0, 1.2]][channel][band]
            } else {
                1.
            };
            *value = (step * scale * strength * weight).round().clamp(1., 255.) as u8;
        }
    }
    tables
}

fn icc_segments(profile: &[u8]) -> Result<Vec<Vec<u8>>, EncodeError> {
    const HEADER: &[u8] = b"ICC_PROFILE\0";
    const DATA_BYTES: usize = 65533 - HEADER.len() - 2;
    let count =
        u8::try_from(profile.len().div_ceil(DATA_BYTES)).map_err(|_| EncodeError::ColorProfile)?;
    Ok(profile
        .chunks(DATA_BYTES)
        .enumerate()
        .map(|(index, bytes)| {
            let mut segment = Vec::with_capacity(HEADER.len() + 2 + bytes.len());
            segment.extend_from_slice(HEADER);
            segment.extend([index as u8 + 1, count]);
            segment.extend_from_slice(bytes);
            segment
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpeg_decoder::Decoder;
    use std::io::Cursor;

    #[test]
    fn prepared_encoder_keeps_odd_dimensions_sampling_and_profile() {
        let (width, height) = (35, 27);
        let rgb: Vec<_> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [(x * 7) as u8, (y * 9) as u8, (3 * x + 5 * y) as u8]
            })
            .collect();
        let profile = vec![42; 66_000];
        for (sampling, factors) in [(Sampling::Yuv420, (2, 2)), (Sampling::Yuv444, (1, 1))] {
            let prepared = ProgressiveEncoder::new(
                Raster {
                    width,
                    height,
                    pixels: super::super::Pixels::Rgb8(&rgb),
                },
                sampling,
            )
            .unwrap();
            let bytes = prepared.encode(86, Some(&profile)).unwrap();
            let jpeg = Jpeg::read(&bytes, ReadLimits::default()).unwrap();
            assert!(jpeg.is_progressive());
            assert_eq!(jpeg.dimensions(), (width as u16, height as u16));
            assert_eq!(jpeg.components()[0].sampling(), factors);
            let mut decoder = Decoder::new(Cursor::new(bytes));
            assert_eq!(decoder.decode().unwrap().len(), rgb.len());
            assert_eq!(decoder.icc_profile(), Some(profile.clone()));
        }
    }

    #[test]
    fn detail_scan_layout_preserves_coefficients_and_pixels() {
        let (width, height) = (35, 27);
        let rgb: Vec<_> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [(3 * x + 5 * y) as u8, (x * 11) as u8, (y * 13) as u8]
            })
            .collect();
        let encoder = ProgressiveEncoder::new(
            Raster {
                width,
                height,
                pixels: super::super::Pixels::Rgb8(&rgb),
            },
            Sampling::Yuv420,
        )
        .unwrap();
        let published = encoder.encode_with_chroma_detail(87, None).unwrap();
        let jpeg = Jpeg::read(&published, ReadLimits::default()).unwrap();
        let original = jpeg
            .recode_scans(&jpeg.progressive_plan().unwrap())
            .unwrap();
        let alternate = jpeg.recode_scans(&detail_scan_plan()).unwrap();
        assert_eq!(published.len(), original.len().min(alternate.len()));
        for bytes in [&original, &alternate] {
            let decoded = Jpeg::read(bytes, ReadLimits::default()).unwrap();
            assert!(jpeg.same_quantized_picture(&decoded));
        }
        let pixels = |bytes: &[u8]| Decoder::new(Cursor::new(bytes)).decode().unwrap();
        assert_eq!(pixels(&original), pixels(&alternate));
    }
}
