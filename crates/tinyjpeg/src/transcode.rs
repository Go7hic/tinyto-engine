//! Coefficient-preserving JPEG output with scan-specific Huffman tables.

use super::{
    entropy::{Bits, Table},
    file::{Quantization, Scan, Selector},
    marker,
    scan_bound::{prefix_cost, small_scan_lower_bound, MAX_CORRECTION_BITS, MAX_EOB_RUN},
    transform::{self, ZIGZAG},
    Block, Jpeg, ReadLimits,
};
mod chroma;

use chroma::{scan_key, share_chroma_tables, symbol_extra_width, ChromaScan};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};

enum ScanTables {
    Independent,
    Reused,
}

struct LumaTable {
    slot: usize,
    band: (usize, usize),
    low: u8,
    table: Table,
}

fn grayscale_scans(split: usize) -> [Scan; 3] {
    let selector = Selector { component: 0, dc: 0, ac: 4 };
    [(0, 0), (1, split), (split + 1, 63)].map(|(first, last)| Scan {
        selectors: vec![selector],
        first,
        last,
        high: 0,
        low: 0,
    })
}

fn luma_band_scans(split: usize, low: u8) -> Vec<Scan> {
    let band = |first, last, high, low| Scan {
        selectors: vec![Selector { component: 0, dc: 0, ac: 4 }],
        first,
        last,
        high,
        low,
    };
    let mut scans = vec![band(1, split, 0, 0), band(split + 1, 63, 0, low)];
    if low == 1 {
        scans.push(band(split + 1, 63, 1, 0));
    }
    scans
}

fn colour_scan_luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)
}

impl Jpeg<'_> {
    /// Try partitions of the luminance AC frequencies in a progressive colour frame.
    /// All quantized coefficients, frame parameters and metadata must survive the rewrite.
    pub fn recompress_luma_bands(&self) -> Option<Vec<u8>> {
        if !self.rewrite_safe || self.components.len() != 3 {
            return None;
        }
        let mut other_components = self.progressive_plan()?;
        other_components.retain(|scan| scan.first == 0 || scan.selectors[0].component != 0);
        let options: Vec<_> = [5, 9, 14, 20]
            .into_iter()
            .flat_map(|split| [luma_band_scans(split, 0), luma_band_scans(split, 1)])
            .collect();
        let limit = ReadLimits::default().max_scans.max(self.scans.len());
        let best = if self.scans.len() + other_components.len() + 3 <= limit {
            // The luma AC choice cannot exhaust the budget needed by the other scans.
            self.recode_progressive_with_luma(&other_components, &options, false)
        } else {
            // Try complete layouts if they compete for the remaining scan slots.
            #[cfg(not(target_arch = "wasm32"))]
            let best: Option<Vec<u8>> = options
                .into_par_iter()
                .enumerate()
                .filter_map(|(idx, luma)| {
                    let mut scans = other_components.clone();
                    scans.extend(luma);
                    let output = self.recode_progressive(&scans, false)?;
                    (output.len() < self.input.len()).then_some((idx, output))
                })
                .reduce_with(|a, b| {
                    if b.1.len() < a.1.len() || (b.1.len() == a.1.len() && b.0 < a.0) {
                        b
                    } else {
                        a
                    }
                })
                .map(|(_, output)| output);
            #[cfg(target_arch = "wasm32")]
            let best: Option<Vec<u8>> = {
                let mut best: Option<Vec<u8>> = None;
                for luma in options {
                    let mut scans = other_components.clone();
                    scans.extend(luma);
                    if let Some(output) = self.recode_progressive(&scans, false) {
                        if output.len() < best.as_ref().map_or(self.input.len(), Vec::len) {
                            best = Some(output);
                        }
                    }
                }
                best
            };
            best
        };
        best.filter(|output| {
            output.len() < self.input.len()
                && self.verify_recompression(output, ReadLimits::default()).is_ok()
        })
    }

    /// Try separate Huffman tables for the lower and higher AC frequencies of a
    /// progressive grayscale JPEG. The scan partition changes while the verified
    /// frame, quantizers, coefficients, and metadata stay exact.
    pub fn recompress_grayscale_bands(&self) -> Option<Vec<u8>> {
        if !self.rewrite_safe || !self.is_progressive() || self.components.len() != 1 {
            return None;
        }
        // The low bands of scanned text have a different distribution of zero runs
        // from the higher bands. Try the first two, then the first three AC diagonals.
        #[cfg(not(target_arch = "wasm32"))]
        let (first, second) = rayon::join(
            || self.recode_grayscale_bands(5).filter(|o| o.len() < self.input.len()),
            || self.recode_grayscale_bands(9).filter(|o| o.len() < self.input.len()),
        );
        #[cfg(target_arch = "wasm32")]
        let (first, second) = (
            self.recode_grayscale_bands(5).filter(|o| o.len() < self.input.len()),
            self.recode_grayscale_bands(9).filter(|o| o.len() < self.input.len()),
        );
        let best = match (first, second) {
            (Some(a), Some(b)) => Some(if b.len() < a.len() { b } else { a }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        best.filter(|output| {
            self.verify_recompression(output, ReadLimits::default())
                .is_ok()
        })
    }

    /// Suppress weak high-frequency coefficients in bright, low-contrast regions of a
    /// progressive grayscale frame. The source has twice the stored width and height.
    /// Keep the fitted dimensions, quantization tables and coefficients outside those regions.
    pub fn recompress_gray_paper(mut self, source: &[u8], fitted: &[u8]) -> Option<Vec<u8>> {
        let (width, height) = (usize::from(self.width), usize::from(self.height));
        let pixels = width.checked_mul(height)?;
        if !self.rewrite_safe
            || !self.is_progressive()
            || source.len() != pixels.checked_mul(4)?
            || fitted.len() != pixels
        {
            return None;
        }
        let [luma] = self.components.as_mut_slice() else {
            return None;
        };
        const FIRST_HIGH_AC: usize = 20;
        let table = *luma.quantization();
        let mut changed = false;
        for row in 0..luma.rows {
            for column in 0..luma.columns {
                let index = row * luma.stride + column;
                if luma.ac_masks[index] >> FIRST_HIGH_AC == 0 {
                    continue;
                }
                let position = |i: usize| {
                    let x = (column * 8 + i % 8).min(width - 1);
                    let y = (row * 8 + i / 8).min(height - 1);
                    (x, y)
                };
                // Use the source's pixel coverage so filter ringing across a text stroke
                // cannot be mistaken for detail within a patch of paper.
                let coverage: [u8; 64] = std::array::from_fn(|i| {
                    let (x, y) = position(i);
                    let offset = 4 * y * width + 2 * x;
                    let average =
                        |at| (u16::from(source[at]) + u16::from(source[at + 1])).div_ceil(2);
                    (average(offset) + average(offset + 2 * width)).div_ceil(2) as u8
                });
                let (low, high) = coverage.iter().copied().fold((255, 0), |(lo, hi), sample| {
                    (lo.min(sample), hi.max(sample))
                });
                if low < 170 || high - low > 15 {
                    continue;
                }
                let from_coverage =
                    transform::forward(coverage.map(|sample| f32::from(sample) - 128.));
                let mut from_fitted = None;
                let block = &mut luma.blocks[index];
                for (rank, &k) in ZIGZAG.iter().enumerate().skip(FIRST_HIGH_AC) {
                    let threshold = f32::from(table[k]) * 0.28;
                    if matches!(block[k], -1 | 1)
                        && (from_coverage[k].abs() < threshold
                            || from_fitted.get_or_insert_with(|| {
                                transform::forward(std::array::from_fn(|i| {
                                    let (x, y) = position(i);
                                    f32::from(fitted[y * width + x]) - 128.
                                }))
                            })[k].abs() < threshold)
                    {
                        block[k] = 0;
                        luma.ac_masks[index] &= !(1 << rank);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return None;
        }
        let best = self.recode_gray_paper_layouts(FIRST_HIGH_AC)?;
        self.verify_recompression(&best, ReadLimits::default())
            .ok()?;
        Some(best)
    }

    fn recode_gray_paper_layouts(&self, split: usize) -> Option<Vec<u8>> {
        let bands = grayscale_scans(split);
        let shared = self.scans.iter().zip(&bands).take_while(|(a, b)| a == b).count();
        let mut prefix = self.header();
        let mut events = Vec::new();
        for scan in &bands[..shared] {
            self.write_scan(scan, &mut prefix, &mut events, None, None, None)?;
        }
        let write_tail = |mut output: Vec<u8>, scans: &[Scan], limit: usize, events: &mut Vec<Event>| {
            for scan in scans {
                let remaining = limit.checked_sub(output.len() + 2)?;
                self.write_scan(scan, &mut output, events, Some(remaining), None, None)?;
            }
            output.extend_from_slice(&[0xff, 0xd9]);
            (output.len() < limit).then_some(output)
        };
        let banded = write_tail(prefix.clone(), &bands[shared..], self.input.len(), &mut events);
        let original = &self.scans[shared..];
        let limit = banded.as_ref().map_or(self.input.len(), |bytes| bytes.len() + 1);
        // An unstuffed prefix-code bound excludes a larger layout before we buffer and
        // write its scan events. Include an equal-size original layout in the search.
        let lower_bound = original.iter().try_fold(prefix.len() + 2, |bytes, scan|
            Some(bytes + small_scan_lower_bound(self, scan)?));
        if lower_bound.is_some_and(|bound| bound >= limit) {
            return banded;
        }
        write_tail(prefix, original, limit, &mut events).or(banded)
    }

    /// Requantize only luminance AC coefficients in light, low-contrast paper
    /// blocks on a fitted colour scan. Retain chroma, DC, and the frame layout.
    pub fn recompress_color_paper(
        mut self,
        source: &[u8],
        fitted: &[u8],
        limit: usize,
    ) -> Option<Vec<u8>> {
        let (width, height) = (usize::from(self.width), usize::from(self.height));
        let length = width.checked_mul(height)?.checked_mul(3)?;
        let jfif = self.metadata.iter().any(|segment| {
            segment.marker == 0xe0 && segment.data.starts_with(b"JFIF\0")
        });
        if !self.rewrite_safe
            || !self.is_progressive()
            || source.len() != length.checked_mul(4)?
            || fitted.len() != length
            || !jfif
        {
            return None;
        }
        let [luma, cb, cr] = self.components.as_mut_slice() else {
            return None;
        };
        if (luma.id, cb.id, cr.id) != (1, 2, 3)
            || (luma.h, luma.v, cb.h, cb.v, cr.h, cr.v) != (2, 2, 1, 1, 1, 1)
        {
            return None;
        }

        const PAPER_CONTRAST: u8 = 21;
        const DEAD_ZONE: f32 = 0.54;
        const COVERAGE_WEIGHT: f32 = 0.25;
        let table = *luma.quantization();
        let stride = width * 6;
        let mut changed = false;
        for row in 0..luma.rows {
            'block: for column in 0..luma.columns {
                let x = column * 8;
                let visible = (width - x).min(8);
                let source_bytes = visible * 6;
                let row_at = |dy: usize| (row * 8 + dy).min(height - 1);
                let mut box_samples = [0.; 64];
                let mut lightest = 0u8;
                let mut darkest = 255u8;
                let mut sum = 0u16;
                let mut chroma_low = [255u8; 2];
                let mut chroma_high = [0u8; 2];
                for (dy, samples) in box_samples.chunks_exact_mut(8).enumerate() {
                    let offset = 2 * row_at(dy) * stride + x * 6;
                    let top = source[offset..offset + source_bytes].as_chunks::<6>().0;
                    let bottom = source[offset + stride..offset + stride + source_bytes].as_chunks::<6>().0;
                    let mut edge_light = 0;
                    for ((top, bottom), sample) in top.iter().zip(bottom).zip(samples.iter_mut()) {
                        let [r, g, b] = std::array::from_fn(|channel| {
                            let top = (u16::from(top[channel]) + u16::from(top[channel + 3])).div_ceil(2);
                            let bottom = (u16::from(bottom[channel]) + u16::from(bottom[channel + 3])).div_ceil(2);
                            (top + bottom).div_ceil(2) as u8
                        });
                        let y = colour_scan_luma(r, g, b);
                        let light = y.round() as u8;
                        lightest = lightest.max(light);
                        darkest = darkest.min(light);
                        if lightest - darkest > PAPER_CONTRAST {
                            continue 'block;
                        }
                        edge_light = u16::from(light);
                        sum += edge_light;
                        let chroma = [
                            128. + (f32::from(b) - y) * 0.5643,
                            128. + (f32::from(r) - y) * 0.7133,
                        ];
                        for (band, value) in chroma.into_iter().enumerate() {
                            let value = value as u8;
                            chroma_low[band] = chroma_low[band].min(value);
                            chroma_high[band] = chroma_high[band].max(value);
                            if chroma_high[band] - chroma_low[band] > 32 {
                                continue 'block;
                            }
                        }
                        *sample = y.floor() - 128.;
                    }
                    // Right-edge padding repeats the final visible sample.
                    if visible < 8 {
                        let edge = samples[visible - 1];
                        samples[visible..].fill(edge);
                        sum += edge_light * (8 - visible) as u16;
                    }
                }
                if sum < 64 * 165 {
                    continue;
                }
                // Use image coverage to temper the fitted filter's response in paper regions.
                let box_dct = transform::forward(box_samples);
                let mut fitted_samples = [0.; 64];
                for (dy, samples) in fitted_samples.chunks_exact_mut(8).enumerate() {
                    let offset = (row_at(dy) * width + x) * 3;
                    let pixels = fitted[offset..offset + visible * 3].as_chunks::<3>().0;
                    for (&[r, g, b], sample) in pixels.iter().zip(samples.iter_mut()) {
                        *sample = colour_scan_luma(r, g, b).floor() - 128.;
                    }
                    if visible < 8 {
                        let edge = samples[visible - 1];
                        samples[visible..].fill(edge);
                    }
                }
                let fitted_dct = transform::forward(fitted_samples);
                let index = row * luma.stride + column;
                for (rank, &k) in ZIGZAG.iter().enumerate().skip(1) {
                    let signal =
                        fitted_dct[k] * (1. - COVERAGE_WEIGHT) + box_dct[k] * COVERAGE_WEIGHT;
                    let quantized = signal / f32::from(table[k]);
                    let value = if quantized.abs() < DEAD_ZONE {
                        0
                    } else {
                        quantized.round() as i16
                    };
                    if value != luma.blocks[index][k] {
                        luma.blocks[index][k] = value;
                        luma.ac_masks[index] =
                            (luma.ac_masks[index] & !(1 << rank)) | (u64::from(value != 0) << rank);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return None;
        }
        let mut plan = self.progressive_plan()?;
        plan.retain(|scan| scan.first == 0 || scan.selectors[0].component != 0);
        plan.extend(luma_band_scans(20, 0));
        let bytes = self.recode_scans(&plan)?;
        if bytes.len() >= limit {
            return None;
        }
        self.verify_recompression(&bytes, ReadLimits::default()).ok()?;
        Some(bytes)
    }

    /// Re-encodes the quantized coefficients and returns a smaller JPEG, when
    /// one exists. Preserves the frame coding mode, sampling, quantization,
    /// and APP/COM payloads. Files carrying offsets, signatures, or trailing
    /// data stay with the caller.
    pub fn recompress(&self) -> Option<Vec<u8>> {
        if !self.rewrite_safe {
            return None;
        }
        let output = if let Some(plan) = self.progressive_plan() {
            let small = self
                .components
                .iter()
                .map(|c| c.blocks.len())
                .sum::<usize>()
                <= 128;
            if small
                && self
                    .scans
                    .iter()
                    .filter(|s| s.first != 0 && s.high != 0)
                    .count()
                    >= 3
            {
                self.recode_shared(&plan)
                    .or_else(|| self.recode_progressive(&plan, small))?
            } else {
                self.recode_progressive(&plan, small)?
            }
        } else {
            self.recode_scans(&self.scans)?
        };
        (output.len() < self.input.len()).then_some(output)
    }

    pub(super) fn recode_scans(&self, scans: &[Scan]) -> Option<Vec<u8>> {
        let mut output = self.header();
        #[cfg(not(target_arch = "wasm32"))]
        if scans.len() > 1 {
            let parts: Option<Vec<Vec<u8>>> = scans
                .par_iter()
                .map(|scan| {
                    let mut buf = Vec::new();
                    let mut events = Vec::new();
                    self.write_scan(scan, &mut buf, &mut events, None, None, None)?;
                    Some(buf)
                })
                .collect();
            for part in parts? {
                output.extend_from_slice(&part);
            }
            output.extend_from_slice(&[0xff, 0xd9]);
            return Some(output);
        }
        let mut events = Vec::new();
        for scan in scans {
            self.write_scan(scan, &mut output, &mut events, None, None, None)?;
        }
        output.extend_from_slice(&[0xff, 0xd9]);
        Some(output)
    }

    pub(super) fn recode_grayscale_bands(&self, split: usize) -> Option<Vec<u8>> {
        self.recode_scans(&grayscale_scans(split))
    }

    /// Encode this progressive JPEG by searching optimal per-component scan scripts
    /// (spectral selection + successive approximation + chroma Huffman table sharing).
    /// Unique individual scans are encoded once in parallel and composed into candidate
    /// scripts for both faster execution and broader scan-script coverage.
    pub(super) fn encode_optimal_progressive(&self) -> Option<Vec<u8>> {
        if !self.is_progressive() || self.components.is_empty() || self.components.len() > 3 {
            return None;
        }
        let n_comp = self.components.len();
        let make_sel = |c: usize| {
            let slot = usize::from(c != 0);
            Selector {
                component: c,
                dc: slot,
                ac: 4 + slot,
            }
        };
        let ac_scan = |c: usize, first: usize, last: usize, high: u8, low: u8| Scan {
            selectors: vec![make_sel(c)],
            first,
            last,
            high,
            low,
        };

        type Key = (usize, usize, u8, u8);

        // Encode all unique AC scan keys for component `c` once in parallel, then pick
        // the script with minimum exact byte sum (and check luma refinement table reuse).
        let select_best_ac = |c: usize, scripts: &[Vec<Key>]| -> Option<(Vec<Key>, Vec<u8>)> {
            let mut unique: Vec<Key> = Vec::new();
            for script in scripts {
                for &k in script {
                    if !unique.contains(&k) {
                        unique.push(k);
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            let encoded: Option<Vec<Vec<u8>>> = unique
                .par_iter()
                .map(|&(first, last, high, low)| {
                    let scan = ac_scan(c, first, last, high, low);
                    let mut buf = Vec::new();
                    let mut events = Vec::new();
                    self.write_scan(&scan, &mut buf, &mut events, None, None, None)?;
                    Some(buf)
                })
                .collect();
            #[cfg(target_arch = "wasm32")]
            let encoded: Option<Vec<Vec<u8>>> = unique
                .iter()
                .map(|&(first, last, high, low)| {
                    let scan = ac_scan(c, first, last, high, low);
                    let mut buf = Vec::new();
                    let mut events = Vec::new();
                    self.write_scan(&scan, &mut buf, &mut events, None, None, None)?;
                    Some(buf)
                })
                .collect();
            let encoded = encoded?;
            let pos = |k: Key| unique.iter().position(|&u| u == k).unwrap();

            let best_script = scripts
                .iter()
                .min_by_key(|script| script.iter().map(|&k| encoded[pos(k)].len()).sum::<usize>())?;

            let mut bytes = Vec::new();
            for &k in best_script {
                bytes.extend_from_slice(&encoded[pos(k)]);
            }

            // If luma has >= 2 refinement passes, check whether reusing the previous
            // refinement DHT saves additional bytes.
            if c == 0 && best_script.iter().filter(|k| k.2 != 0).count() >= 2 {
                let mut reused = Vec::with_capacity(bytes.len());
                let mut events = Vec::new();
                let mut luma = None;
                let mut ok = true;
                for &(first, last, high, low) in best_script {
                    let scan = ac_scan(0, first, last, high, low);
                    if self
                        .write_scan(&scan, &mut reused, &mut events, None, None, Some(&mut luma))
                        .is_none()
                    {
                        ok = false;
                        break;
                    }
                }
                if ok && reused.len() < bytes.len() {
                    bytes = reused;
                }
            }
            Some((best_script.clone(), bytes))
        };

        // 1. DC scan candidates: separate per-component (Al=0), separate (Al=1->0), interleaved.
        let encode_dc = |scans: &[Scan]| -> Option<Vec<u8>> {
            let mut buf = Vec::new();
            let mut events = Vec::new();
            for scan in scans {
                self.write_scan(scan, &mut buf, &mut events, None, None, None)?;
            }
            Some(buf)
        };
        let sep_dc: Vec<Scan> = (0..n_comp)
            .map(|c| Scan {
                selectors: vec![make_sel(c)],
                first: 0,
                last: 0,
                high: 0,
                low: 0,
            })
            .collect();
        let mut dc_candidates: Vec<Vec<Scan>> = vec![sep_dc];
        let max_dc = self
            .components
            .iter()
            .flat_map(|c| c.blocks().map(|b| b[0].unsigned_abs()))
            .max()
            .unwrap_or(0);
        if max_dc >= 4 {
            let mut sa_dc = Vec::with_capacity(n_comp * 2);
            for c in 0..n_comp {
                sa_dc.push(Scan {
                    selectors: vec![make_sel(c)],
                    first: 0,
                    last: 0,
                    high: 0,
                    low: 1,
                });
            }
            for c in 0..n_comp {
                sa_dc.push(Scan {
                    selectors: vec![make_sel(c)],
                    first: 0,
                    last: 0,
                    high: 1,
                    low: 0,
                });
            }
            dc_candidates.push(sa_dc);
        }
        if n_comp == 3 && self.components.iter().map(|c| c.h * c.v).sum::<usize>() <= 10 {
            dc_candidates.push(vec![Scan {
                selectors: (0..n_comp).map(make_sel).collect(),
                first: 0,
                last: 0,
                high: 0,
                low: 0,
            }]);
        }

        #[cfg(not(target_arch = "wasm32"))]
        let (best_dc_scans, best_dc_bytes) = dc_candidates
            .into_par_iter()
            .enumerate()
            .filter_map(|(i, scans)| Some((i, scans.clone(), encode_dc(&scans)?)))
            .reduce_with(|a, b| {
                if b.2.len() < a.2.len() || (b.2.len() == a.2.len() && b.0 < a.0) {
                    b
                } else {
                    a
                }
            })
            .map(|(_, s, b)| (s, b))?;
        #[cfg(target_arch = "wasm32")]
        let (best_dc_scans, best_dc_bytes) = {
            let mut best: Option<(Vec<Scan>, Vec<u8>)> = None;
            for scans in dc_candidates {
                if let Some(bytes) = encode_dc(&scans) {
                    if best.as_ref().is_none_or(|b| bytes.len() < b.1.len()) {
                        best = Some((scans, bytes));
                    }
                }
            }
            best?
        };

        // 2. Luma AC scan scripts (2-band & 3-band spectral splits x Al=0,1,2,3).
        let max_luma_ac = self.components[0]
            .blocks()
            .flat_map(|b| ZIGZAG[1..].iter().map(|&k| b[k].unsigned_abs()))
            .max()
            .unwrap_or(0);
        let mut luma_scripts: Vec<Vec<Key>> = vec![
            vec![(1, 63, 0, 0)],
            vec![(1, 2, 0, 0), (3, 63, 0, 0)],
        ];
        if max_luma_ac >= 2 {
            luma_scripts.extend([
                vec![(1, 2, 0, 0), (3, 63, 0, 1), (3, 63, 1, 0)],
                vec![(1, 5, 0, 0), (6, 63, 0, 1), (6, 63, 1, 0)],
                vec![(1, 5, 0, 1), (6, 63, 0, 1), (1, 63, 1, 0)],
                vec![(1, 2, 0, 0), (3, 14, 0, 1), (15, 63, 0, 1), (3, 63, 1, 0)],
            ]);
        }
        if max_luma_ac >= 4 {
            luma_scripts.extend([
                vec![(1, 2, 0, 0), (3, 63, 0, 2), (3, 63, 2, 1), (3, 63, 1, 0)],
                vec![
                    (1, 5, 0, 2),
                    (6, 63, 0, 2),
                    (1, 63, 2, 1),
                    (1, 63, 1, 0),
                ],
                vec![
                    (1, 2, 0, 0),
                    (3, 14, 0, 2),
                    (15, 63, 0, 2),
                    (3, 63, 2, 1),
                    (3, 63, 1, 0),
                ],
            ]);
        }
        if max_luma_ac >= 8 {
            luma_scripts.extend([
                vec![
                    (1, 2, 0, 0),
                    (3, 63, 0, 3),
                    (3, 63, 3, 2),
                    (3, 63, 2, 1),
                    (3, 63, 1, 0),
                ],
                vec![
                    (1, 5, 0, 3),
                    (6, 63, 0, 3),
                    (1, 63, 3, 2),
                    (1, 63, 2, 1),
                    (1, 63, 1, 0),
                ],
            ]);
        }

        let (_best_y_keys, best_y_bytes) = select_best_ac(0, &luma_scripts)?;

        // 3. Chroma AC scan scripts.
        let chroma_scripts_for = |c: usize| -> Vec<Vec<Key>> {
            let max_ac = self.components[c]
                .blocks()
                .flat_map(|b| ZIGZAG[1..].iter().map(|&k| b[k].unsigned_abs()))
                .max()
                .unwrap_or(0);
            let mut scripts = vec![
                vec![(1, 63, 0, 0)],
                vec![(1, 2, 0, 0), (3, 63, 0, 0)],
            ];
            if max_ac >= 2 {
                scripts.extend([
                    vec![(1, 63, 0, 1), (1, 63, 1, 0)],
                    vec![(1, 2, 0, 0), (3, 63, 0, 1), (3, 63, 1, 0)],
                    vec![(1, 5, 0, 1), (6, 63, 0, 1), (1, 63, 1, 0)],
                ]);
            }
            if max_ac >= 4 {
                scripts.push(vec![
                    (1, 2, 0, 0),
                    (3, 63, 0, 2),
                    (3, 63, 2, 1),
                    (3, 63, 1, 0),
                ]);
            }
            scripts
        };

        let mut output = self.header();
        let mut chroma_captures = Vec::new();
        let dc_has_sep_chroma = best_dc_scans
            .iter()
            .any(|s| s.selectors.len() == 1 && s.selectors[0].component != 0 && s.high == 0);

        if n_comp == 3 {
            let (cb_keys, cb_bytes) = select_best_ac(1, &chroma_scripts_for(1))?;
            let (cr_keys, cr_bytes) = select_best_ac(2, &chroma_scripts_for(2))?;

            let mut events = Vec::new();
            if dc_has_sep_chroma {
                for scan in &best_dc_scans {
                    let cap = scan.selectors.len() == 1
                        && scan.selectors[0].component != 0
                        && scan.high == 0;
                    self.write_scan(
                        scan,
                        &mut output,
                        &mut events,
                        None,
                        cap.then_some(&mut chroma_captures),
                        None,
                    )?;
                }
            } else {
                output.extend_from_slice(&best_dc_bytes);
            }
            output.extend_from_slice(&best_y_bytes);

            if cb_keys == cr_keys {
                for &(first, last, high, low) in &cb_keys {
                    let scan = ac_scan(1, first, last, high, low);
                    self.write_scan(&scan, &mut output, &mut events, None, Some(&mut chroma_captures), None)?;
                }
                for &(first, last, high, low) in &cr_keys {
                    let scan = ac_scan(2, first, last, high, low);
                    self.write_scan(&scan, &mut output, &mut events, None, Some(&mut chroma_captures), None)?;
                }
            } else {
                output.extend_from_slice(&cb_bytes);
                output.extend_from_slice(&cr_bytes);
            }
            output.extend_from_slice(&[0xff, 0xd9]);

            if !chroma_captures.is_empty() {
                output = share_chroma_tables(output, &chroma_captures, 0b1100_1100);
            }
            Some(output)
        } else {
            output.extend_from_slice(&best_dc_bytes);
            output.extend_from_slice(&best_y_bytes);
            output.extend_from_slice(&[0xff, 0xd9]);
            Some(output)
        }
    }

    fn header(&self) -> Vec<u8> {
        let mut output = Vec::with_capacity(self.input.len());
        output.extend_from_slice(&[0xff, 0xd8]);
        for segment in &self.metadata {
            marker(&mut output, segment.marker, segment.data);
        }
        let mut quantization = Vec::<&Quantization>::new();
        let mut frame = vec![8];
        frame.extend(self.height.to_be_bytes());
        frame.extend(self.width.to_be_bytes());
        frame.push(self.components.len() as u8);
        for component in &self.components {
            let table = component.quantization();
            let id = quantization
                .iter()
                .position(|&q| q == table)
                .unwrap_or_else(|| {
                    quantization.push(table);
                    quantization.len() - 1
                });
            frame.extend([
                component.id,
                ((component.h as u8) << 4) | component.v as u8,
                id as u8,
            ]);
        }
        let mut dqt = Vec::new();
        for (id, table) in quantization.iter().enumerate() {
            let wide = table.iter().any(|&q| q > 255);
            dqt.push((u8::from(wide) << 4) | id as u8);
            for k in ZIGZAG {
                if wide {
                    dqt.extend(table[k].to_be_bytes());
                } else {
                    dqt.push(table[k] as u8);
                }
            }
        }
        marker(&mut output, 0xdb, &dqt);
        marker(&mut output, self.marker, &frame);
        output
    }

    fn recode_progressive(&self, alternate: &[Scan], small: bool) -> Option<Vec<u8>> {
        self.recode_progressive_with_luma(alternate, &[], small)
    }

    fn recode_progressive_with_luma(
        &self,
        alternate: &[Scan],
        luma_options: &[Vec<Scan>],
        small: bool,
    ) -> Option<Vec<u8>> {
        // Prepare the original scans and chroma candidates once for all luma layouts.
        let table_scans = || self.scans.iter().chain(alternate).chain(luma_options.iter().flatten());
        let mut original = self.header();
        let header_end = original.len();
        let mut lengths = [0; 4];
        let mut spans = Vec::with_capacity(self.scans.len());
        let mut scan_counts = [0; 4];
        let mut events = Vec::new();
        let free_tables = if !small && self.components.len() == 3 && self.scans.len() <= 24 {
            table_scans().fold(0xffu8, |free, scan| {
                    free & !scan.selectors.iter().fold(0, |used, sel| {
                        if scan.first != 0 {
                            used | (1 << sel.ac)
                        } else if scan.high == 0 {
                            used | (1 << sel.dc)
                        } else {
                            used
                        }
                    })
                })
        } else {
            0
        };
        let capture = |scan: &Scan| {
            let class = if scan.first == 0 { 0x0f } else { 0xf0 };
            free_tables & class != 0
                && scan.selectors.len() == 1
                && scan.selectors[0].component != 0
                && !(scan.first == 0 && scan.high != 0)
                && table_scans().any(|other| {
                    other.selectors.len() == 1
                        && other.selectors[0].component == 3 - scan.selectors[0].component
                        && scan_key(other) == scan_key(scan)
                })
        };
        let share_luma = !small
            && self.scans.len() <= 24
            && self
                .scans
                .iter()
                .filter(|scan| luma_refinement(scan))
                .count()
                >= 2;
        let mut source_captures = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let parallel_source = !share_luma && self.scans.len() > 1;
        #[cfg(target_arch = "wasm32")]
        let parallel_source = false;
        if parallel_source {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let encoded: Option<Vec<(Vec<u8>, ScanTables, Vec<ChromaScan>)>> = self
                    .scans
                    .par_iter()
                    .map(|scan| {
                        let mut buf = Vec::new();
                        let mut ev = Vec::new();
                        let mut cap = Vec::new();
                        let tables = self.write_scan(
                            scan,
                            &mut buf,
                            &mut ev,
                            None,
                            capture(scan).then_some(&mut cap),
                            None,
                        )?;
                        Some((buf, tables, cap))
                    })
                    .collect();
                for (scan, (buf, tables, cap)) in self.scans.iter().zip(encoded?) {
                    let start = original.len();
                    original.extend_from_slice(&buf);
                    let end = original.len();
                    for mut record in cap {
                        record.move_to(start + record.range.start);
                        source_captures.push(record);
                    }
                    lengths[scan_group(scan)] += end - start;
                    scan_counts[scan_group(scan)] += 1;
                    spans.push((start..end, tables));
                }
            }
        } else {
            let mut luma = None;
            for scan in &self.scans {
                let start = original.len();
                let tables = self.write_scan(
                    scan,
                    &mut original,
                    &mut events,
                    None,
                    capture(scan).then_some(&mut source_captures),
                    share_luma.then_some(&mut luma),
                )?;
                let end = original.len();
                lengths[scan_group(scan)] += end - start;
                scan_counts[scan_group(scan)] += 1;
                spans.push((start..end, tables));
            }
        }

        let mut replacements: [Option<Vec<u8>>; 4] = Default::default();
        let mut replacement_captures: [Vec<ChromaScan>; 4] = Default::default();
        let mut total_scans = self.scans.len();
        let scan_limit = total_scans.max(ReadLimits::default().max_scans);

        #[cfg(not(target_arch = "wasm32"))]
        let parallel_slots = {
            let max_extra: usize = (0..=self.components.len())
                .map(|slot| {
                    let max_for_slot = if slot == 1 && !luma_options.is_empty() {
                        luma_options
                            .iter()
                            .map(|seq| seq.iter().filter(|s| scan_group(s) == slot).count())
                            .max()
                            .unwrap_or(0)
                    } else {
                        alternate.iter().filter(|s| scan_group(s) == slot).count()
                    };
                    max_for_slot.saturating_sub(scan_counts[slot])
                })
                .sum();
            total_scans + max_extra <= scan_limit
        };
        #[cfg(target_arch = "wasm32")]
        let parallel_slots = false;

        if parallel_slots {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let find_copied = |scan: &Scan| -> Option<usize> {
                    self.scans
                        .iter()
                        .zip(&spans)
                        .position(|(source, (_, tables))| {
                            matches!(tables, ScanTables::Independent)
                                && (source == scan
                                    || (source.selectors.len() == 1
                                        && scan.selectors.len() == 1
                                        && source.selectors[0].component
                                            == scan.selectors[0].component
                                        && (source.first, source.last, source.high, source.low)
                                            == (scan.first, scan.last, scan.high, scan.low)))
                        })
                };

                let eval_slot = |slot: usize| -> (Option<Vec<u8>>, Vec<ChromaScan>) {
                    let choices = if slot == 1 { luma_options } else { &[] };
                    let sequences: Vec<&[Scan]> = if choices.is_empty() {
                        vec![alternate]
                    } else {
                        choices.iter().map(Vec::as_slice).collect()
                    };
                    let best_limit = AtomicUsize::new(lengths[slot]);

                    let eval_tail = |scans: &[(&Scan, usize)],
                                     mut bytes: Vec<u8>,
                                     mut captured: Vec<ChromaScan>,
                                     mut remaining: usize|
                     -> Option<(Vec<u8>, Vec<ChromaScan>)> {
                        let mut local_events = Vec::new();
                        for &(scan, bound) in scans {
                            let size_limit = best_limit.load(Ordering::Relaxed);
                            if bytes.len() + remaining >= size_limit {
                                return None;
                            }
                            remaining -= bound;
                            if let Some(at) = find_copied(scan) {
                                bytes.extend_from_slice(&original[spans[at].0.clone()]);
                            } else {
                                let limit = size_limit - bytes.len() - remaining;
                                self.write_scan(
                                    scan,
                                    &mut bytes,
                                    &mut local_events,
                                    Some(limit),
                                    capture(scan).then_some(&mut captured),
                                    None,
                                )?;
                            }
                        }
                        if bytes.len() < lengths[slot] {
                            // Keep +1 so an earlier equal-size option can still win ties.
                            best_limit.fetch_min(bytes.len() + 1, Ordering::Relaxed);
                            Some((bytes, captured))
                        } else {
                            None
                        }
                    };

                    // Group sequences sharing a common first scan (e.g. luma_band_scans(split, 0/1))
                    // so the shared prefix scan is encoded once per split, while all splits and tails run in parallel.
                    let prepared: Vec<(usize, Vec<(&Scan, usize)>)> = sequences
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, sequence)| {
                            let scans: Vec<_> = sequence
                                .iter()
                                .filter(|scan| scan_group(scan) == slot)
                                .map(|scan| {
                                    let bound = if small {
                                        small_scan_lower_bound(self, scan)
                                    } else {
                                        None
                                    };
                                    (scan, bound.unwrap_or_else(|| minimum_scan_bytes(scan)))
                                })
                                .collect();
                            (!scans.is_empty()).then_some((idx, scans))
                        })
                        .collect();

                    let mut groups: Vec<Vec<(usize, Vec<(&Scan, usize)>)>> = Vec::new();
                    for item in prepared {
                        if let Some(last_group) = groups.last_mut() {
                            if !choices.is_empty() && last_group[0].1[0].0 == item.1[0].0 {
                                last_group.push(item);
                                continue;
                            }
                        }
                        groups.push(vec![item]);
                    }

                    let winner = groups
                        .into_par_iter()
                        .filter_map(|group| {
                            if group.len() == 1 {
                                let (idx, scans) = group.into_iter().next().unwrap();
                                let rem: usize = scans.iter().map(|&(_, b)| b).sum();
                                let (bytes, cap) = eval_tail(&scans, Vec::new(), Vec::new(), rem)?;
                                return Some((idx, bytes, cap));
                            }
                            let (first_scan, first_bound) = group[0].1[0];
                            let mut prefix_bytes = Vec::new();
                            let mut local_events = Vec::new();
                            let min_tail: usize = group
                                .iter()
                                .map(|(_, s)| s[1..].iter().map(|&(_, b)| b).sum::<usize>())
                                .min()
                                .unwrap_or(0);
                            let size_limit = best_limit.load(Ordering::Relaxed);
                            if first_bound + min_tail >= size_limit {
                                return None;
                            }
                            if let Some(at) = find_copied(first_scan) {
                                prefix_bytes.extend_from_slice(&original[spans[at].0.clone()]);
                            } else {
                                let limit = size_limit - min_tail;
                                self.write_scan(
                                    first_scan,
                                    &mut prefix_bytes,
                                    &mut local_events,
                                    Some(limit),
                                    None,
                                    None,
                                )?;
                            }
                            group
                                .into_par_iter()
                                .filter_map(|(idx, scans)| {
                                    let tail_rem: usize =
                                        scans[1..].iter().map(|&(_, b)| b).sum();
                                    let (bytes, cap) = eval_tail(
                                        &scans[1..],
                                        prefix_bytes.clone(),
                                        Vec::new(),
                                        tail_rem,
                                    )?;
                                    Some((idx, bytes, cap))
                                })
                                .reduce_with(|a, b| {
                                    if b.1.len() < a.1.len()
                                        || (b.1.len() == a.1.len() && b.0 < a.0)
                                    {
                                        b
                                    } else {
                                        a
                                    }
                                })
                        })
                        .reduce_with(|a, b| {
                            if b.1.len() < a.1.len() || (b.1.len() == a.1.len() && b.0 < a.0) {
                                b
                            } else {
                                a
                            }
                        });

                    match winner {
                        Some((_, bytes, cap)) => (Some(bytes), cap),
                        None => (None, Vec::new()),
                    }
                };

                let results: Vec<_> = (0..=self.components.len())
                    .into_par_iter()
                    .map(eval_slot)
                    .collect();
                for (slot, (bytes, cap)) in results.into_iter().enumerate() {
                    replacements[slot] = bytes;
                    replacement_captures[slot] = cap;
                }
            }
        } else {
            // On small images the per-scan tables and headers are a substantial
            // part of the budget. Bound those candidates before creating events.
            for slot in 0..=self.components.len() {
                let choices = if slot == 1 { luma_options } else { &[] };
                let sequences = std::iter::once(alternate)
                    .take(usize::from(choices.is_empty()))
                    .chain(choices.iter().map(Vec::as_slice));
                let mut winning_count = total_scans;
                let mut luma_prefix: Option<(&Scan, Vec<u8>)> = None;
                for sequence in sequences {
                    let scans: Vec<_> = sequence
                        .iter()
                        .filter(|scan| scan_group(scan) == slot)
                        .map(|scan| {
                            let bound = if small {
                                small_scan_lower_bound(self, scan)
                            } else {
                                None
                            };
                            (scan, bound.unwrap_or_else(|| minimum_scan_bytes(scan)))
                        })
                        .collect();
                    let next_total = total_scans - scan_counts[slot] + scans.len();
                    if scans.is_empty() || next_total > scan_limit {
                        continue;
                    }
                    let size_limit = replacements[slot].as_ref().map_or(lengths[slot], Vec::len);
                    let mut bytes = Vec::new();
                    let mut captured = Vec::new();
                    let mut remaining: usize = scans.iter().map(|&(_, bound)| bound).sum();
                    let mut usable = true;
                    for (scan, bound) in scans {
                        let first_luma_scan = !choices.is_empty() && bytes.is_empty();
                        if bytes.len() + remaining >= size_limit {
                            usable = false;
                            break;
                        }
                        remaining -= bound;
                        if let Some((_, data)) = luma_prefix
                            .as_ref()
                            .filter(|(prefix, _)| first_luma_scan && *prefix == scan)
                        {
                            bytes.extend_from_slice(data);
                            continue;
                        }
                        // A copied alternate scan must carry its own table.
                        if let Some(at) = self
                            .scans
                            .iter()
                            .zip(&spans)
                            .position(|(source, (_, tables))| {
                                matches!(tables, ScanTables::Independent)
                                    && (source == scan
                                        || (source.selectors.len() == 1
                                            && scan.selectors.len() == 1
                                            && source.selectors[0].component
                                                == scan.selectors[0].component
                                            && (source.first, source.last, source.high, source.low)
                                                == (scan.first, scan.last, scan.high, scan.low)))
                            })
                        {
                            bytes.extend_from_slice(&original[spans[at].0.clone()]);
                        } else {
                            let limit = size_limit - bytes.len() - remaining;
                            if self
                                .write_scan(
                                    scan,
                                    &mut bytes,
                                    &mut events,
                                    Some(limit),
                                    capture(scan).then_some(&mut captured),
                                    None,
                                )
                                .is_none()
                            {
                                usable = false;
                                break;
                            }
                        }
                        if first_luma_scan {
                            luma_prefix = Some((scan, bytes.clone()));
                        }
                    }
                    if usable && bytes.len() < size_limit {
                        replacements[slot] = Some(bytes);
                        replacement_captures[slot] = captured;
                        winning_count = next_total;
                    }
                }
                total_scans = winning_count;
            }
        }
        if replacements.iter().any(Option::is_some) {
            let mut retained = Vec::new();
            let mut source = source_captures.into_iter().peekable();
            let mut output = original[..header_end].to_vec();
            if let Some(dc) = &replacements[0] {
                for mut record in std::mem::take(&mut replacement_captures[0]) {
                    record.move_to(output.len() + record.range.start);
                    retained.push(record);
                }
                output.extend_from_slice(dc);
            }
            for (scan, (span, _)) in self.scans.iter().zip(spans) {
                let keep = replacements[scan_group(scan)].is_none();
                if source
                    .peek()
                    .is_some_and(|record| record.range.start == span.start)
                {
                    let mut record = source.next().unwrap();
                    if keep {
                        record.move_to(output.len());
                        retained.push(record);
                    }
                }
                if keep {
                    output.extend_from_slice(&original[span]);
                }
            }
            for (ac, captures) in replacements.into_iter().zip(replacement_captures).skip(1) {
                if let Some(ac) = ac {
                    for mut record in captures {
                        record.move_to(output.len() + record.range.start);
                        retained.push(record);
                    }
                    output.extend_from_slice(&ac);
                }
            }
            original = output;
            source_captures = retained;
        }
        original.extend_from_slice(&[0xff, 0xd9]);
        Some(share_chroma_tables(original, &source_captures, free_tables))
    }

    fn recode_shared(&self, alternate: &[Scan]) -> Option<Vec<u8>> {
        // Keep the source scan order and pool the counts of scans with similar
        // symbol distributions. The same events supply the old size bound.
        let mut frequencies = [[0u32; 256]; 4];
        let mut records = Vec::with_capacity(self.scans.len());
        let mut source_bounds = [0; 4];
        for scan in &self.scans {
            let table_slot = shared_slot(scan);
            let mut events = Vec::new();
            let mut counts = [[0u32; 256]; 4];
            let mut extra = 0;
            self.symbols(scan, |event| {
                if let Some(slot) = event.slot() {
                    counts[slot % 4][event.symbol() as usize] += 1;
                }
                extra += u32::from(event.width());
                events.push(event);
            })?;
            let mut table_bytes = 0;
            let mut bits = extra;
            for slot_counts in &counts {
                let (symbols, cost) = prefix_cost(slot_counts);
                if symbols != 0 {
                    table_bytes += 17 + symbols;
                    bits += cost;
                    for (target, &count) in frequencies[table_slot].iter_mut().zip(slot_counts) {
                        *target += count;
                    }
                }
            }
            source_bounds[scan_group(scan)] += scan_header_bytes(scan)
                + if table_bytes != 0 { 4 + table_bytes } else { 0 }
                + bits.div_ceil(8) as usize;
            records.push((scan, events));
        }

        let tables: [Option<Table>; 4] = std::array::from_fn(|i| {
            frequencies[i]
                .iter()
                .any(|&n| n != 0)
                .then(|| Table::build(&frequencies[i]))
        });
        let mut dht = Vec::new();
        for (slot, table) in tables.iter().enumerate() {
            if let Some(table) = table {
                table.append(
                    &mut dht,
                    if slot == 0 {
                        0
                    } else {
                        0x10 | (slot as u8 - 1)
                    },
                );
            }
        }
        let mut output = self.header();
        let header_bytes = output.len();
        marker(&mut output, 0xc4, &dht);
        for (scan, events) in records {
            let slot = shared_slot(scan);
            let mut header = scan.clone();
            for selector in &mut header.selectors {
                if scan.first == 0 {
                    selector.dc = 0;
                } else {
                    selector.ac = slot + 3;
                }
            }
            self.write_scan_header(&header, &mut output);
            let mut bits = Bits::new(&mut output);
            let table = &tables[slot];
            for event in events {
                let extra = u32::from(event.extra());
                let width = event.width();
                if event.slot().is_some() {
                    let (code, length) = table.as_ref()?.codes[event.symbol() as usize];
                    bits.write_bits((u32::from(code) << width) | extra, length + width);
                } else {
                    bits.write_bits(extra, width);
                }
            }
            bits.finish();
        }
        output.extend_from_slice(&[0xff, 0xd9]);
        if output.len() > header_bytes + 2 + source_bounds.iter().sum::<usize>() {
            return None;
        }
        let mut alternate_bounds = [0; 4];
        for scan in alternate {
            alternate_bounds[scan_group(scan)] += small_scan_lower_bound(self, scan)?;
        }
        // The ordinary path may choose either plan independently per group.
        // Its smallest possible output still cannot beat this bound.
        let baseline_bound = header_bytes
            + 2
            + source_bounds
                .into_iter()
                .zip(alternate_bounds)
                .map(|(source, alternate)| {
                    if alternate == 0 {
                        source
                    } else {
                        source.min(alternate)
                    }
                })
                .sum::<usize>();
        (output.len() <= baseline_bound).then_some(output)
    }

    pub(super) fn progressive_plan(&self) -> Option<Vec<Scan>> {
        if !self.is_progressive() || self.components.len() > 3 {
            return None;
        }
        let selectors: Vec<_> = (0..self.components.len())
            .map(|component| {
                let table = usize::from(component != 0);
                Selector {
                    component,
                    dc: table,
                    ac: table + 4,
                }
            })
            .collect();
        let mut plan = Vec::new();
        let mut add = |selectors, first, last, high, low| {
            plan.push(Scan {
                selectors,
                first,
                last,
                high,
                low,
            });
        };
        // Component scans follow raster order, giving each DC predictor closer
        // neighbors. Keep interleaving if it is needed to store nonzero padding.
        let padded_dc = self.components.iter().any(|c| {
            c.blocks.chunks_exact(c.stride).enumerate().any(|(y, row)| {
                row[if y < c.rows { c.columns } else { 0 }..]
                    .iter()
                    .any(|b| b[0] != 0)
            })
        });
        if padded_dc {
            if self.components.iter().map(|c| c.h * c.v).sum::<usize>() > 10 {
                return None;
            }
            add(selectors.clone(), 0, 0, 0, 0);
        } else {
            for &sel in &selectors {
                add(vec![sel], 0, 0, 0, 0);
            }
        }
        // Encode the first two AC coefficients at full precision. Try at most
        // one refinement for the remaining band, where long runs are common.
        for &sel in &selectors {
            add(vec![sel], 1, 2, 0, 0);
            let refine = self.components[sel.component]
                .blocks()
                .any(|b| ZIGZAG[3..].iter().any(|&k| b[k].unsigned_abs() >= 2));
            add(vec![sel], 3, 63, 0, u8::from(refine));
            if refine {
                add(vec![sel], 3, 63, 1, 0);
            }
        }
        Some(plan)
    }

    fn write_scan(
        &self,
        scan: &Scan,
        output: &mut Vec<u8>,
        events: &mut Vec<Event>,
        size_limit: Option<usize>,
        capture: Option<&mut Vec<ChromaScan>>,
        luma: Option<&mut Option<LumaTable>>,
    ) -> Option<ScanTables> {
        if scan.first != 0 {
            return self.write_ac_scan(scan, output, events, size_limit, capture, luma);
        }
        let start = output.len();
        if scan.first == 0 && scan.high != 0 {
            // A progressive DC refinement scan has only literal bits.
            self.write_scan_header(scan, output);
            let mut bits = Bits::new(output);
            self.symbols(scan, |event| bits.write(event.extra(), event.width()))?;
            bits.finish();
            return Some(ScanTables::Independent);
        }
        let mut counts = [[0u32; 256]; 8];
        let buffered = self.buffer_events(scan, events, |event| {
            if let Some(slot) = event.slot() {
                counts[slot][event.symbol() as usize] += 1;
            }
        })?;
        let mut tables: [Option<Table>; 8] = std::array::from_fn(|i| {
            counts[i]
                .iter()
                .any(|&n| n != 0)
                .then(|| Table::build(&counts[i]))
        });
        let mut dht = Vec::new();
        for (slot, table) in tables.iter().enumerate() {
            if let Some(table) = table {
                table.append(&mut dht, ((slot as u8 / 4) << 4) | (slot as u8 % 4));
            }
        }
        if let Some(limit) = size_limit.filter(|_| buffered) {
            // Exact entropy length before byte stuffing. Raw refinement events
            // each carry one bit. Stuffing can only increase the byte count.
            let mut raw_bits = events.len();
            let mut coded_bits = 0;
            for (slot, table) in tables.iter().enumerate() {
                if let Some(table) = table {
                    let (count, bits) = table
                        .coded_bits(&counts[slot], |symbol| symbol_extra_width(slot < 4, symbol));
                    raw_bits -= count;
                    coded_bits += bits;
                }
            }
            let table_bytes = if dht.is_empty() { 0 } else { 4 + dht.len() };
            let scan_bytes = 8 + 2 * scan.selectors.len();
            if table_bytes + scan_bytes + (raw_bits + coded_bits).div_ceil(8) >= limit {
                return None;
            }
        }
        if !dht.is_empty() {
            marker(output, 0xc4, &dht);
        }
        let sos = output.len();
        self.write_scan_header(scan, output);
        let mut bits = Bits::new(output);
        let mut write = |event: Event| {
            let table = event.slot().map(|slot| tables[slot].as_ref().unwrap());
            event.write(&mut bits, table);
        };
        if buffered {
            events.iter().copied().for_each(&mut write);
        } else {
            self.symbols(scan, write)?;
        }
        bits.finish();
        if let Some(capture) = capture.filter(|_| buffered && events.len() <= 32_768) {
            let sel = scan.selectors[0];
            let slot = sel.dc;
            capture.push(ChromaScan {
                range: start..output.len(),
                sos_offset: sos - start,
                key: scan_key(scan),
                component: sel.component,
                counts: counts[slot],
                events: events.clone(),
                table: tables[slot].take()?,
            });
        }
        Some(ScanTables::Independent)
    }

    fn write_ac_scan(
        &self,
        scan: &Scan,
        output: &mut Vec<u8>,
        events: &mut Vec<Event>,
        size_limit: Option<usize>,
        capture: Option<&mut Vec<ChromaScan>>,
        mut luma: Option<&mut Option<LumaTable>>,
    ) -> Option<ScanTables> {
        let start = output.len();
        let mut counts = [0; 256];
        let buffered = self.buffer_events(scan, events, |event| {
            if event.slot().is_some() {
                counts[event.symbol() as usize] += 1;
            }
        })?;
        let slot = scan.selectors[0].ac;
        if let Some(active) = luma.as_deref_mut() {
            if let Some(previous) = active.as_mut().filter(|table| table.slot == slot) {
                if buffered
                    && luma_refinement(scan)
                    && previous.band == (scan.first, scan.last)
                    && previous.low == scan.high
                    && self.write_reused_luma(scan, output, events, &counts, &previous.table)
                {
                    previous.low = scan.low;
                    return Some(ScanTables::Reused);
                }
                // A new DHT for this slot replaces the previous definition.
                *active = None;
            }
        }
        let table = Table::build(&counts);
        let mut dht = Vec::new();
        table.append(&mut dht, 0x10 | (scan.selectors[0].ac as u8 - 4));
        if let Some(limit) = size_limit.filter(|_| buffered) {
            let (count, bits) =
                table.coded_bits(&counts, |symbol| symbol_extra_width(false, symbol));
            if 4 + dht.len() + scan_header_bytes(scan) + (bits + events.len() - count).div_ceil(8)
                >= limit
            {
                return None;
            }
        }
        marker(output, 0xc4, &dht);
        let sos_offset = output.len() - start;
        self.write_scan_header(scan, output);
        let mut bits = Bits::new(output);
        let mut write = |event: Event| event.write(&mut bits, event.slot().map(|_| &table));
        if buffered {
            events.iter().copied().for_each(&mut write);
        } else {
            self.symbols(scan, write)?;
        }
        bits.finish();
        if let Some(active) = luma.filter(|_| luma_refinement(scan)) {
            *active = Some(LumaTable {
                slot,
                band: (scan.first, scan.last),
                low: scan.low,
                table,
            });
        } else if let Some(capture) = capture.filter(|_| buffered && events.len() <= 32_768) {
            capture.push(ChromaScan {
                range: start..output.len(),
                sos_offset,
                key: scan_key(scan),
                component: scan.selectors[0].component,
                counts,
                events: events.clone(),
                table,
            });
        }
        Some(ScanTables::Independent)
    }

    fn write_reused_luma(
        &self,
        scan: &Scan,
        output: &mut Vec<u8>,
        events: &[Event],
        counts: &[u32; 256],
        table: &Table,
    ) -> bool {
        let mut payload_bits = events.len();
        let mut code_bits = 0;
        for (symbol, &count) in counts.iter().enumerate().filter(|(_, count)| **count != 0) {
            let width = table.codes[symbol].1;
            if width == 0 {
                return false;
            }
            let count = count as usize;
            payload_bits =
                payload_bits - count + count * usize::from(symbol_extra_width(false, symbol as u8));
            code_bits += count * usize::from(width);
        }
        let (symbols, shortest_codes) = prefix_cost(counts);
        // A standalone DHT plus the shortest unstuffed prefix stream is a
        // lower bound on the ordinary scan size.
        let old_min = scan_header_bytes(scan)
            + 21
            + symbols
            + (shortest_codes as usize + payload_bits).div_ceil(8);
        if scan_header_bytes(scan) + (code_bits + payload_bits).div_ceil(8) >= old_min {
            return false;
        }
        let start = output.len();
        self.write_scan_header(scan, output);
        let mut bits = Bits::new(output);
        for &event in events {
            event.write(&mut bits, event.slot().map(|_| table));
        }
        bits.finish();
        if output.len() - start < old_min {
            true
        } else {
            output.truncate(start);
            false
        }
    }

    fn buffer_events(
        &self,
        scan: &Scan,
        events: &mut Vec<Event>,
        mut count: impl FnMut(Event),
    ) -> Option<bool> {
        // Very large scans replay coefficient traversal after building tables.
        const EVENT_LIMIT: usize = 4 * 1024 * 1024;
        events.clear();
        let mut buffered = true;
        self.symbols(scan, |event| {
            count(event);
            if buffered {
                if events.len() < EVENT_LIMIT {
                    events.push(event);
                } else {
                    buffered = false;
                    events.clear();
                }
            }
        })?;
        Some(buffered)
    }

    fn write_scan_header(&self, scan: &Scan, output: &mut Vec<u8>) {
        let mut sos = vec![scan.selectors.len() as u8];
        for sel in &scan.selectors {
            let dc = if self.is_progressive() && (scan.first != 0 || scan.high != 0) {
                0
            } else {
                sel.dc
            };
            let ac = if self.is_progressive() && scan.first == 0 {
                0
            } else {
                sel.ac - 4
            };
            sos.extend([
                self.components[sel.component].id,
                (dc as u8) << 4 | ac as u8,
            ]);
        }
        sos.extend([scan.first as u8, scan.last as u8, scan.high << 4 | scan.low]);
        marker(output, 0xda, &sos);
    }

    fn symbols(&self, scan: &Scan, mut emit: impl FnMut(Event)) -> Option<()> {
        let progressive = self.is_progressive();
        if progressive && scan.first != 0 {
            let sel = scan.selectors[0];
            let component = &self.components[sel.component];
            let band = scan.ac_band();
            let mut ac = Ac::default();
            for (block, mask) in component.blocks_with_ac_masks() {
                if scan.high == 0 {
                    ac.first(block, mask & band, scan, sel.ac, &mut emit)?;
                } else {
                    ac.refine(block, mask & band, scan, sel.ac, &mut emit);
                }
            }
            ac.flush(sel.ac, &mut emit);
            return Some(());
        }
        if progressive && scan.selectors.len() == 1 {
            let sel = scan.selectors[0];
            let blocks = self.components[sel.component].blocks();
            if scan.high == 0 {
                let mut previous = 0;
                for block in blocks {
                    let current = i32::from(block[0]) >> scan.low;
                    emit(Event::amplitude(sel.dc, 0, current - previous, 11)?);
                    previous = current;
                }
            } else {
                for block in blocks {
                    emit(Event::raw((block[0] >> scan.low) as u16 & 1));
                }
            }
            return Some(());
        }
        let grid = self.grid(scan);
        let mut dc = [0i32; 4];
        for unit in 0..grid.columns * grid.rows {
            for sel in &scan.selectors {
                let component = &self.components[sel.component];
                for at in grid.blocks(component, unit) {
                    let block = &component.blocks[at];
                    if scan.high == 0 {
                        let current = i32::from(block[0]) >> scan.low;
                        emit(Event::amplitude(
                            sel.dc,
                            0,
                            current - dc[sel.component],
                            11,
                        )?);
                        dc[sel.component] = current;
                    } else {
                        emit(Event::raw((block[0] >> scan.low) as u16 & 1));
                    }
                    if !progressive {
                        sequential_ac(block, sel.ac, &mut emit)?;
                    }
                }
            }
        }
        Some(())
    }
}

fn minimum_scan_bytes(scan: &Scan) -> usize {
    // SOS, at least one byte of entropy, and a one-symbol DHT when needed.
    scan_header_bytes(scan) + 1 + 22 * usize::from(scan.first != 0 || scan.high == 0)
}

fn scan_header_bytes(scan: &Scan) -> usize {
    8 + 2 * scan.selectors.len()
}

fn scan_group(scan: &Scan) -> usize {
    if scan.first == 0 {
        0
    } else {
        scan.selectors[0].component + 1
    }
}

fn luma_refinement(scan: &Scan) -> bool {
    scan.first != 0 && scan.high != 0 && scan.selectors[0].component == 0
}

fn shared_slot(scan: &Scan) -> usize {
    if scan.first == 0 {
        0
    } else if scan.high != 0 {
        3
    } else if scan.last <= 5 {
        1
    } else {
        2
    }
}

#[derive(Clone, Copy)]
struct Event(u32);

impl Event {
    fn write(self, bits: &mut Bits<'_>, table: Option<&Table>) {
        let extra = u32::from(self.extra());
        let width = self.width();
        if let Some(table) = table {
            let (code, length) = table.codes[self.symbol() as usize];
            bits.write_bits((u32::from(code) << width) | extra, length + width);
        } else {
            bits.write_bits(extra, width);
        }
    }

    fn raw(bit: u16) -> Self {
        Self::code(8, 0, bit, 1)
    }
    fn code(slot: usize, symbol: u8, extra: u16, width: u8) -> Self {
        Self(
            (slot as u32) << 28
                | u32::from(width) << 24
                | u32::from(symbol) << 16
                | u32::from(extra),
        )
    }
    fn slot(self) -> Option<usize> {
        let slot = (self.0 >> 28) as usize;
        (slot < 8).then_some(slot)
    }
    fn symbol(self) -> u8 {
        (self.0 >> 16) as u8
    }
    fn extra(self) -> u16 {
        self.0 as u16
    }
    fn width(self) -> u8 {
        (self.0 >> 24) as u8 & 15
    }
    fn amplitude(slot: usize, run: u8, value: i32, max_width: u8) -> Option<Self> {
        let abs = value.unsigned_abs();
        let width = if abs == 0 { 0 } else { abs.ilog2() as u8 + 1 };
        if width > max_width {
            return None;
        }
        let extra = if value < 0 {
            (1 << width) - 1 - abs
        } else {
            abs
        };
        Some(Self::code(slot, run << 4 | width, extra as u16, width))
    }
}

fn sequential_ac(block: &Block, slot: usize, emit: &mut impl FnMut(Event)) -> Option<()> {
    let mut run = 0;
    for &at in &ZIGZAG[1..] {
        let value = block[at];
        if value == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            emit(Event::code(slot, 0xf0, 0, 0));
            run -= 16;
        }
        emit(Event::amplitude(slot, run, i32::from(value), 10)?);
        run = 0;
    }
    if run != 0 {
        emit(Event::code(slot, 0, 0, 0));
    }
    Some(())
}

#[derive(Default)]
struct Ac {
    eob_run: u16,
    correction: Vec<u16>,
}

impl Ac {
    fn flush(&mut self, slot: usize, emit: &mut impl FnMut(Event)) {
        if self.eob_run != 0 {
            let width = self.eob_run.ilog2() as u8;
            emit(Event::code(
                slot,
                width << 4,
                self.eob_run - (1 << width),
                width,
            ));
            for bit in self.correction.drain(..) {
                emit(Event::raw(bit));
            }
            self.eob_run = 0;
        }
    }

    fn first(
        &mut self,
        block: &Block,
        mut mask: u64,
        scan: &Scan,
        slot: usize,
        emit: &mut impl FnMut(Event),
    ) -> Option<()> {
        let mut next = scan.first;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let coefficient = i32::from(block[ZIGZAG[k]]);
            let abs = coefficient.abs() >> scan.low;
            if abs == 0 {
                continue;
            }
            if self.eob_run != 0 {
                self.flush(slot, emit);
            }
            let mut run = (k - next) as u8;
            while run >= 16 {
                emit(Event::code(slot, 0xf0, 0, 0));
                run -= 16;
            }
            let value = if coefficient < 0 { -abs } else { abs };
            emit(Event::amplitude(slot, run, value, 10)?);
            next = k + 1;
        }
        if next <= scan.last {
            self.eob_run += 1;
            if self.eob_run == MAX_EOB_RUN {
                self.flush(slot, emit);
            }
        }
        Some(())
    }

    fn refine(
        &mut self,
        block: &Block,
        mut mask: u64,
        scan: &Scan,
        slot: usize,
        emit: &mut impl FnMut(Event),
    ) {
        let shifted = |k: usize| block[ZIGZAG[k]].unsigned_abs() >> scan.low;
        let mut leading = mask;
        let mut end = scan.first;
        while leading != 0 {
            let k = (63 - leading.leading_zeros()) as usize;
            if shifted(k) == 1 {
                end = k + 1;
                break;
            }
            leading ^= 1 << k;
        }
        if end != scan.first {
            self.flush(slot, emit);
        }
        let mut next = scan.first;
        let mut run = 0;
        let mut corrections = [0; 64];
        let mut correction_count = 0;
        while leading != 0 {
            let k = leading.trailing_zeros() as usize;
            leading &= leading - 1;
            let value = shifted(k);
            if value == 0 {
                continue;
            }
            run += k - next;
            next = k + 1;
            while run >= 16 {
                emit(Event::code(slot, 0xf0, 0, 0));
                for &bit in &corrections[..correction_count] {
                    emit(Event::raw(bit));
                }
                correction_count = 0;
                run -= 16;
            }
            if value > 1 {
                corrections[correction_count] = value & 1;
                correction_count += 1;
                continue;
            }
            emit(Event::code(
                slot,
                ((run as u8) << 4) | 1,
                u16::from(block[ZIGZAG[k]] > 0),
                1,
            ));
            for &bit in &corrections[..correction_count] {
                emit(Event::raw(bit));
            }
            correction_count = 0;
            run = 0;
        }
        if end <= scan.last {
            self.eob_run += 1;
            mask &= u64::MAX.checked_shl(end as u32).unwrap_or(0);
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let value = shifted(k);
                if value > 1 {
                    self.correction.push(value & 1);
                }
            }
            if self.eob_run == MAX_EOB_RUN || self.correction.len() >= MAX_CORRECTION_BITS as usize
            {
                self.flush(slot, emit);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReadLimits;
    use jpeg_decoder::Decoder;
    use std::io::Cursor;

    // Synthetic RGB, libjpeg-turbo 3.2.0, with odd dimensions and restart markers.
    const PROGRESSIVE: &[u8] =
        include_bytes!("../tests/fixtures/jpeg/odd-progressive-restarts.jpg");
    const SEPARATE: &[u8] = include_bytes!("../tests/fixtures/jpeg/odd-separate-scans.jpg");

    #[test]
    fn reuses_luma_refinement_only_while_its_table_is_live() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let scans: Vec<_> = jpeg.scans.iter().filter(|s| luma_refinement(s)).collect();
        let [first, second] = scans.as_slice() else {
            panic!("fixture needs two luma refinement scans");
        };
        let mut events = Vec::new();
        let mut output = Vec::new();
        let mut luma = None;
        jpeg.write_scan(first, &mut output, &mut events, None, None, Some(&mut luma))
            .unwrap();
        assert!(matches!(
            jpeg.write_scan(
                second,
                &mut output,
                &mut events,
                None,
                None,
                Some(&mut luma)
            ),
            Some(ScanTables::Reused)
        ));

        jpeg.write_scan(first, &mut output, &mut events, None, None, Some(&mut luma))
            .unwrap();
        let mut other = jpeg
            .scans
            .iter()
            .find(|s| s.first != 0 && s.selectors[0].component != 0)
            .unwrap()
            .clone();
        other.selectors[0].ac = first.selectors[0].ac;
        jpeg.write_scan(
            &other,
            &mut output,
            &mut events,
            None,
            None,
            Some(&mut luma),
        )
        .unwrap();
        assert!(matches!(
            jpeg.write_scan(
                second,
                &mut output,
                &mut events,
                None,
                None,
                Some(&mut luma)
            ),
            Some(ScanTables::Independent)
        ));
    }

    #[test]
    fn shares_preparation_across_luma_candidates() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let mut other_components = jpeg.progressive_plan().unwrap();
        other_components.retain(|scan| scan.first == 0 || scan.selectors[0].component != 0);
        let layouts: Vec<_> = [5, 9, 14, 20]
            .into_iter()
            .flat_map(|split| [luma_band_scans(split, 0), luma_band_scans(split, 1)])
            .collect();
        let serial = layouts.iter().map(|layout| {
            let mut scans = other_components.clone();
            scans.extend_from_slice(layout);
            jpeg.recode_progressive(&scans, false).unwrap()
        }).min_by_key(Vec::len);
        let combined = jpeg.recode_progressive_with_luma(&other_components, &layouts, false);
        assert_eq!(serial, combined);
    }

    #[test]
    fn chroma_sharing_preserves_coefficients_and_pixels() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let plan = jpeg.progressive_plan().unwrap();
        let separate = jpeg.recode_progressive(&plan, true).unwrap();
        let shared = jpeg.recode_progressive(&plan, false).unwrap();
        assert!(shared.len() < separate.len());
        let decoded = Jpeg::read(&shared, ReadLimits::default()).unwrap();
        for (source, output) in jpeg.components().iter().zip(decoded.components()) {
            assert_eq!(source.quantization(), output.quantization());
            assert_eq!(source.blocks, output.blocks);
        }
        let pixels = |data| Decoder::new(Cursor::new(data)).decode().unwrap();
        assert_eq!(pixels(PROGRESSIVE), pixels(&shared));
    }

    #[test]
    fn shares_tables_on_small_progressive_jpeg_without_changing_scan_layout() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let plan = jpeg.progressive_plan().unwrap();
        let ordinary = jpeg.recode_progressive(&plan, true).unwrap();
        let shared = jpeg.recode_shared(&plan).unwrap();
        assert!(shared.len() < ordinary.len());
        assert_eq!(jpeg.recompress(), Some(shared.clone()));
        let decoded = Jpeg::read(&shared, ReadLimits::default()).unwrap();
        assert_eq!(decoded.scans.len(), jpeg.scans.len());
        for (source, output) in jpeg.scans.iter().zip(decoded.scans) {
            assert_eq!(
                (source.first, source.last, source.high, source.low),
                (output.first, output.last, output.high, output.low)
            );
            assert!(source
                .selectors
                .iter()
                .map(|s| s.component)
                .eq(output.selectors.iter().map(|s| s.component)));
        }
    }

    #[test]
    fn candidate_size_bound_keeps_every_scan_that_fits() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let alternate = jpeg.progressive_plan().unwrap();
        let mut events = Vec::new();
        for scan in jpeg.scans.iter().chain(&alternate) {
            if scan.first == 0 && scan.high != 0 {
                continue;
            }
            let mut full = Vec::new();
            jpeg.write_scan(scan, &mut full, &mut events, None, None, None)
                .unwrap();
            let mut bounded = Vec::new();
            jpeg.write_scan(
                scan,
                &mut bounded,
                &mut events,
                Some(full.len() + 1),
                None,
                None,
            )
            .unwrap();
            assert_eq!(bounded, full);
            bounded.clear();
            assert!(jpeg
                .write_scan(scan, &mut bounded, &mut events, Some(1), None, None)
                .is_none());
            assert!(bounded.is_empty());
        }
    }

    #[test]
    fn coefficient_bound_excludes_stuffing_and_never_exceeds_scan_size() {
        let jpeg = Jpeg::read(PROGRESSIVE, ReadLimits::default()).unwrap();
        let alternate = jpeg.progressive_plan().unwrap();
        let mut events = Vec::new();
        for scan in jpeg.scans.iter().chain(&alternate) {
            let Some(bound) = small_scan_lower_bound(&jpeg, scan) else {
                continue;
            };
            let mut bytes = Vec::new();
            jpeg.write_scan(scan, &mut bytes, &mut events, None, None, None)
                .unwrap();
            let mut at = 0;
            loop {
                let marker = bytes[at + 1];
                let length = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]);
                at += 2 + usize::from(length);
                if marker == 0xda {
                    break;
                }
            }
            let stuffing = bytes[at..]
                .windows(2)
                .filter(|window| *window == [0xff, 0])
                .count();
            assert!(bound <= bytes.len() - stuffing);
        }
    }

    #[test]
    fn sparse_refinement_keeps_corrections_on_their_side_of_zero_runs() {
        let mut block = [0; 64];
        let mut mask = 0;
        for (position, value) in [(1, -3), (18, 2), (35, -1), (37, 3), (63, 2)] {
            block[ZIGZAG[position]] = value;
            mask |= 1 << position;
        }
        let scan = Scan {
            selectors: Vec::new(),
            first: 1,
            last: 63,
            high: 1,
            low: 0,
        };
        let mut ac = Ac::default();
        let mut actual = Vec::new();
        let mut emit = |event: Event| actual.push(event.0);
        ac.refine(&block, mask, &scan, 4, &mut emit);
        ac.flush(4, &mut emit);
        let expected = [
            Event::code(4, 0xf0, 0, 0),
            Event::raw(1),
            Event::code(4, 0xf0, 0, 0),
            Event::raw(0),
            Event::code(4, 1, 0, 1),
            Event::code(4, 0, 0, 0),
            Event::raw(1),
            Event::raw(0),
        ];
        assert_eq!(actual, expected.map(|event| event.0));
    }

    #[test]
    fn recodes_successive_approximation_and_noninterleaved_scans_exactly() {
        for source in [PROGRESSIVE, SEPARATE] {
            let jpeg = Jpeg::read(source, ReadLimits::default()).unwrap();
            jpeg.verify_recompression(source, ReadLimits::default())
                .unwrap();
            let bytes = jpeg.recode_scans(&jpeg.scans).expect("recode supported");
            jpeg.verify_recompression(&bytes, ReadLimits::default())
                .unwrap();
            let output = Jpeg::read(&bytes, ReadLimits::default()).unwrap();
            assert_eq!(output.dimensions(), (73, 57));
            assert_eq!(jpeg.is_progressive(), output.is_progressive());
            assert_eq!(jpeg.scans.len(), output.scans.len());
            if jpeg.is_progressive() {
                assert!(jpeg
                    .scans
                    .iter()
                    .any(|scan| scan.first != 0 && scan.high != 0));
            } else {
                assert_eq!(jpeg.scans.len(), 3);
                assert!(jpeg.scans.iter().all(|scan| scan.selectors.len() == 1));
            }
            for (before, after) in jpeg.components().iter().zip(output.components()) {
                assert_eq!(before.sampling(), after.sampling());
                assert_eq!(before.quantization(), after.quantization());
                assert_eq!(before.blocks, after.blocks);
            }
            assert!(jpeg
                .metadata()
                .iter()
                .map(|s| (s.marker, s.data))
                .eq(output.metadata().iter().map(|s| (s.marker, s.data))));
            let pixels = |data| Decoder::new(Cursor::new(data)).decode().unwrap();
            assert_eq!(pixels(source), pixels(&bytes));
            if let Some(smaller) = jpeg.recompress() {
                jpeg.verify_recompression(&smaller, ReadLimits::default())
                    .unwrap();
                assert!(smaller.len() <= bytes.len() && smaller.len() < source.len());
                assert_eq!(pixels(source), pixels(&smaller));
                let optimized = Jpeg::read(&smaller, ReadLimits::default()).unwrap();
                for (before, after) in jpeg.components().iter().zip(optimized.components()) {
                    assert_eq!(before.blocks, after.blocks);
                }
            }
        }
    }

    #[test]
    fn gray_paper_recode_preserves_dark_and_high_contrast_blocks() {
        let (width, height) = (127, 23);
        let frame = [8, 0, height as u8, 0, width as u8, 1, 1, 0x11, 0];
        let limits = ReadLimits::default();
        let mut jpeg = Jpeg::frame(&[], 0xc2, &frame, limits, true, usize::MAX).unwrap();
        let luma = &mut jpeg.components[0];
        luma.table = Some([8; 64]);
        for (block, mask) in luma.blocks.iter_mut().zip(&mut luma.ac_masks) {
            block[ZIGZAG[1]] = 2;
            block[ZIGZAG[20]] = -1;
            *mask = (1 << 1) | (1 << 20);
        }
        let input = jpeg.recode_grayscale_bands(20).unwrap();
        let before = Jpeg::read(&input, limits).unwrap();
        let pixel = |x: usize| match (x / 8) % 3 {
            0 => 223,
            1 => 123,
            _ if x % 8 < 4 => 184,
            _ => 229,
        };
        let source: Vec<u8> = (0..height * 2)
            .flat_map(|_| (0..width * 2).map(|x| pixel(x / 2)))
            .collect();
        let fitted: Vec<u8> = (0..height).flat_map(|_| (0..width).map(pixel)).collect();
        let packed = Jpeg::read(&input, limits)
            .unwrap()
            .recompress_gray_paper(&source, &fitted)
            .expect("paper blocks save bytes");
        assert!(packed.len() < input.len());
        let after = Jpeg::read(&packed, limits).unwrap();
        assert_eq!(before.dimensions(), after.dimensions());
        let old = &before.components[0];
        let new = &after.components[0];
        assert_eq!(old.quantization(), new.quantization());
        for (index, (block, next)) in old.blocks().zip(new.blocks()).enumerate() {
            let mut expected = *block;
            if (index % old.columns) % 3 == 0 {
                expected[ZIGZAG[20]] = 0;
            }
            assert_eq!(&expected, next);
        }
    }

    #[test]
    fn coefficient_verifier_rejects_changed_and_missing_planes() {
        let limits = ReadLimits::default();
        let source = Jpeg::read(PROGRESSIVE, limits).unwrap();
        let plan = source.progressive_plan().unwrap();
        let mut edited = Jpeg::read(PROGRESSIVE, limits).unwrap();
        let component = &mut edited.components[0];
        let (block, mask) = component
            .blocks
            .iter_mut()
            .zip(&component.ac_masks)
            .find(|(_, mask)| **mask != 0)
            .unwrap();
        let k = ZIGZAG[mask.trailing_zeros() as usize];
        block[k] = -block[k];
        let candidate = edited.recode_scans(&plan).unwrap();
        assert!(Jpeg::read(&candidate, limits).is_ok());
        assert!(source.verify_recompression(&candidate, limits).is_err());

        let incomplete: Vec<_> = plan
            .into_iter()
            .filter(|scan| !(scan.high == 1 && scan.selectors[0].component == 0))
            .collect();
        let candidate = source.recode_scans(&incomplete).unwrap();
        assert!(Jpeg::read(&candidate, limits).is_ok());
        assert!(matches!(
            source.verify_recompression(&candidate, limits),
            Err(super::super::ReadError::Invalid(
                "recompressed scan omitted coefficient bits"
            ))
        ));
    }

    #[test]
    fn rejects_truncation_and_protects_metadata_with_external_offsets() {
        for end in [0, 1, 4, PROGRESSIVE.len() / 2, PROGRESSIVE.len() - 1] {
            assert!(Jpeg::read(&PROGRESSIVE[..end], ReadLimits::default()).is_err());
        }
        let mut protected = PROGRESSIVE[..2].to_vec();
        marker(&mut protected, 0xe2, b"MPF\0data with offsets");
        protected.extend_from_slice(&PROGRESSIVE[2..]);
        let jpeg = Jpeg::read(&protected, ReadLimits::default()).unwrap();
        assert!(jpeg.recompress().is_none());
        assert_eq!(jpeg.metadata()[0].data, b"MPF\0data with offsets");
        let mut trailing = PROGRESSIVE.to_vec();
        trailing.push(0);
        assert!(Jpeg::read(&trailing, ReadLimits::default())
            .unwrap()
            .recompress()
            .is_none());
        assert!(matches!(
            Jpeg::read(
                PROGRESSIVE,
                ReadLimits {
                    max_coefficient_bytes: 64,
                    ..ReadLimits::default()
                }
            ),
            Err(super::super::ReadError::ResourceLimit)
        ));
    }
}
