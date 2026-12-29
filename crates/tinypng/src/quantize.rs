//! Pure-Rust perceptual RGBA palette quantizer for indexed PNG.
//!
//! Features:
//! - Strict alpha stratification: fully transparent (`a == 0`), translucent (`1..=254`),
//!   and opaque (`a == 255`) pixels are clustered and remapped within their own alpha classes,
//!   preserving sharp transparency masks and smooth anti-aliased shadows.
//! - Translucent pixels receive 4× importance weighting so soft shadows and anti-aliased
//!   edges retain smooth gradients instead of banding.
//! - Weighted variance-minimizing median cut with adaptive quality-based stopping, followed
//!   by Lloyd k-means histogram refinement and optional serpentine Floyd-Steinberg dithering.
//! - Palette entries are ordered with transparent/translucent entries first to minimize
//!   PNG `tRNS` chunk size.

use std::ops::Range;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicBool, Ordering};

/// Perceptual channel weights (R, G, B, A): green weighted highest for luma sensitivity,
/// alpha weighted strongly to protect translucent boundaries and shadows.
const W_R: f64 = 2.0;
const W_G: f64 = 4.0;
const W_B: f64 = 1.0;
const W_A: f64 = 8.0;
const CHANNEL_WEIGHTS: [f64; 4] = [W_R, W_G, W_B, W_A];

const MAX_EXACT_BINS: usize = 16_384;

/// Configuration for perceptual RGBA palette quantization.
#[derive(Clone, Copy, Debug)]
pub struct QuantizeOptions {
    /// Maximum palette size (`2..=256`).
    pub max_colors: u16,
    /// Perceptual quality target (`0.0..=100.0`). Higher values allow more colors and tighter
    /// mean-squared perceptual error before stopping cluster splits.
    pub quality: f32,
    /// Dithering strength (`0.0` = undithered, `1.0` = full serpentine Floyd-Steinberg).
    pub dithering: f32,
    /// Speed/effort trade-off (`1..=10`, lower = more k-means refinement iterations).
    pub speed: u8,
    /// Relative importance multiplier for translucent pixels (`1 <= a <= 254`), default `4.0`.
    pub translucent_weight: f64,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        Self {
            max_colors: 256,
            quality: 85.0,
            dithering: 0.0,
            speed: 5,
            translucent_weight: 4.0,
        }
    }
}

/// Quantized indexed image result ready for PNG `PLTE` + `tRNS` + `IDAT` encoding.
#[derive(Clone, Debug)]
pub struct QuantizedImage {
    pub palette: Vec<[u8; 4]>,
    pub indices: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlphaClass {
    Transparent,
    Translucent,
    Opaque,
}

#[derive(Clone, Copy)]
struct HistBin {
    weight: f64,
    sum: [f64; 4],
    sum_sq: [f64; 4],
    mean: [f64; 4],
}

impl HistBin {
    fn from_accum(weight: f64, sum: [f64; 4], sum_sq: [f64; 4]) -> Self {
        let inv = if weight > 0.0 { 1.0 / weight } else { 0.0 };
        Self {
            weight,
            sum,
            sum_sq,
            mean: [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv],
        }
    }
}

struct Cluster {
    range: Range<usize>,
    class: AlphaClass,
    center: [f64; 4],
    sse: f64,
    split: Option<(usize, f64)>,
}

impl Cluster {
    fn fit(bins: &mut [HistBin], range: Range<usize>, class: AlphaClass) -> Self {
        let slice = &mut bins[range.clone()];
        let mut weight = 0.0f64;
        let mut sum = [0.0f64; 4];
        let mut sum_sq = [0.0f64; 4];
        let mut lo = [f64::INFINITY; 4];
        let mut hi = [f64::NEG_INFINITY; 4];

        for bin in slice.iter() {
            weight += bin.weight;
            for c in 0..4 {
                sum[c] += bin.sum[c];
                sum_sq[c] += bin.sum_sq[c];
                lo[c] = lo[c].min(bin.mean[c]);
                hi[c] = hi[c].max(bin.mean[c]);
            }
        }

        let inv = if weight > 0.0 { 1.0 / weight } else { 0.0 };
        let center = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];

        // Total weighted SSE inside this cluster.
        let mut sse = 0.0f64;
        for c in 0..4 {
            let var = (sum_sq[c] - sum[c] * center[c]).max(0.0);
            sse += CHANNEL_WEIGHTS[c] * var;
        }

        if class == AlphaClass::Transparent || slice.len() <= 1 || weight <= 0.0 {
            return Self {
                range,
                class,
                center,
                sse,
                split: None,
            };
        }

        // Choose principal axis with largest weighted variance (falls back to weighted spread).
        let channel_count = if class == AlphaClass::Opaque { 3 } else { 4 };
        let axis = (0..channel_count)
            .max_by(|&a, &b| {
                let va = CHANNEL_WEIGHTS[a] * (sum_sq[a] - sum[a] * center[a]).max(0.0);
                let vb = CHANNEL_WEIGHTS[b] * (sum_sq[b] - sum[b] * center[b]).max(0.0);
                va.total_cmp(&vb).then_with(|| {
                    let sa = CHANNEL_WEIGHTS[a] * (hi[a] - lo[a]).powi(2);
                    let sb = CHANNEL_WEIGHTS[b] * (hi[b] - lo[b]).powi(2);
                    sa.total_cmp(&sb)
                })
            })
            .unwrap_or(1);

        slice.sort_unstable_by(|a, b| a.mean[axis].total_cmp(&b.mean[axis]));

        let mut left_w = 0.0f64;
        let mut left_sum = [0.0f64; 4];
        let mut best_cut = 0usize;
        let mut best_gain = 0.0f64;

        for (i, bin) in slice.iter().take(slice.len() - 1).enumerate() {
            left_w += bin.weight;
            let right_w = weight - left_w;
            for c in 0..4 {
                left_sum[c] += bin.sum[c];
            }
            if left_w <= 0.0 || right_w <= 0.0 {
                continue;
            }
            let mut dist_sq = 0.0f64;
            for c in 0..channel_count {
                let l_mean = left_sum[c] / left_w;
                let r_mean = (sum[c] - left_sum[c]) / right_w;
                let d = l_mean - r_mean;
                dist_sq += CHANNEL_WEIGHTS[c] * d * d;
            }
            let gain = dist_sq * (left_w * right_w / weight);
            if gain > best_gain {
                best_gain = gain;
                best_cut = range.start + i + 1;
            }
        }

        Self {
            range,
            class,
            center,
            sse,
            split: (best_gain > 1e-6).then_some((best_cut, best_gain)),
        }
    }
}

/// Reusable stratified perceptual histogram precomputed once per source RGBA image so
/// multi-trial quality/dithering searches skip redundant full-image histogram passes.
#[derive(Clone)]
pub struct PreparedHistogram {
    width: u32,
    height: u32,
    has_transparent: bool,
    trans_bins: Vec<HistBin>,
    opaque_bins: Vec<HistBin>,
    total_weight: f64,
}

impl PreparedHistogram {
    /// Builds the stratified perceptual histogram for `rgba` (`width * height * 4` bytes).
    pub fn build(rgba: &[u8], width: u32, height: u32, translucent_weight: f64) -> Option<Self> {
        let pixel_count = (width as usize).checked_mul(height as usize)?;
        if pixel_count == 0 || rgba.len() != pixel_count.checked_mul(4)? {
            return None;
        }
        let (has_transparent, trans_bins, opaque_bins, total_weight) =
            build_histograms(rgba, translucent_weight.max(1.0));
        Some(Self {
            width,
            height,
            has_transparent,
            trans_bins,
            opaque_bins,
            total_weight,
        })
    }

    /// Quantizes `rgba` using this precomputed histogram into a fresh mutable partition buffer.
    pub fn quantize(&self, rgba: &[u8], options: QuantizeOptions) -> Option<QuantizedImage> {
        quantize_from_histogram(
            rgba,
            self.width,
            self.height,
            self.has_transparent,
            self.trans_bins.clone(),
            self.opaque_bins.clone(),
            self.total_weight,
            options,
        )
    }
}

/// Quantizes `rgba` (`width * height * 4` bytes, straight alpha) into a palette and index map.
pub fn quantize_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    options: QuantizeOptions,
) -> Option<QuantizedImage> {
    let pixel_count = (width as usize).checked_mul(height as usize)?;
    if pixel_count == 0 || rgba.len() != pixel_count.checked_mul(4)? {
        return None;
    }
    let translucent_weight = options.translucent_weight.max(1.0);
    // Step 1: Build exact or compact perceptual histogram stratified by alpha class.
    let (has_transparent, trans_bins, opaque_bins, total_weight) =
        build_histograms(rgba, translucent_weight);
    quantize_from_histogram(
        rgba,
        width,
        height,
        has_transparent,
        trans_bins,
        opaque_bins,
        total_weight,
        options,
    )
}

#[allow(clippy::too_many_arguments)]
fn quantize_from_histogram(
    rgba: &[u8],
    width: u32,
    height: u32,
    mut has_transparent: bool,
    mut trans_bins: Vec<HistBin>,
    mut opaque_bins: Vec<HistBin>,
    total_weight: f64,
    options: QuantizeOptions,
) -> Option<QuantizedImage> {
    let pixel_count = (width as usize).checked_mul(height as usize)?;
    let max_colors = options.max_colors.clamp(2, 256) as usize;
    let quality = options.quality.clamp(0.0, 100.0);
    let dithering = options.dithering.clamp(0.0, 1.0);

    // Quality -> perceptual weighted MSE threshold.
    // At quality=100, mse_cap=0.0 (splits up to max_colors / exact).
    // At quality=80, mse_cap≈20.8; at quality=50, mse_cap≈325; at quality=10, mse_cap≈1895.
    let q_inv = f64::from(100.0 - quality) / 100.0;
    let mse_cap = 2600.0 * q_inv * q_inv * q_inv;

    // Step 2: Build initial stratified clusters and split greedily by maximum variance reduction.
    let mut bins = Vec::with_capacity(
        usize::from(has_transparent) + trans_bins.len() + opaque_bins.len(),
    );
    let mut clusters = Vec::with_capacity(max_colors);

    if has_transparent {
        let start = bins.len();
        bins.push(HistBin::from_accum(1.0, [0.0; 4], [0.0; 4]));
        clusters.push(Cluster::fit(&mut bins, start..start + 1, AlphaClass::Transparent));
    }
    if !trans_bins.is_empty() {
        let start = bins.len();
        bins.append(&mut trans_bins);
        let end = bins.len();
        clusters.push(Cluster::fit(&mut bins, start..end, AlphaClass::Translucent));
    }
    if !opaque_bins.is_empty() {
        let start = bins.len();
        bins.append(&mut opaque_bins);
        let end = bins.len();
        clusters.push(Cluster::fit(&mut bins, start..end, AlphaClass::Opaque));
    }

    if clusters.is_empty() {
        has_transparent = true;
        clusters.push(Cluster {
            range: 0..0,
            class: AlphaClass::Transparent,
            center: [0.0; 4],
            sse: 0.0,
            split: None,
        });
    }

    let mut total_sse: f64 = clusters.iter().map(|c| c.sse).sum();

    while clusters.len() < max_colors {
        if mse_cap > 0.0 && total_weight > 0.0 && (total_sse / total_weight) <= mse_cap {
            break;
        }
        let Some((idx, cut)) = clusters
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.split.map(|(cut, gain)| (i, cut, gain)))
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(i, cut, _)| (i, cut))
        else {
            break;
        };

        let old = &clusters[idx];
        let range = old.range.clone();
        let class = old.class;
        let old_sse = old.sse;

        let left = Cluster::fit(&mut bins, range.start..cut, class);
        let right = Cluster::fit(&mut bins, cut..range.end, class);
        total_sse = (total_sse - old_sse + left.sse + right.sse).max(0.0);

        clusters[idx] = left;
        clusters.push(right);
    }

    // Step 3: Lloyd k-means refinement over histogram bins within each alpha class.
    let kmeans_iters = match options.speed {
        0..=2 => 6,
        3..=5 => 4,
        6..=8 => 2,
        _ => 1,
    };

    let mut trans_palette: Vec<[f64; 4]> = clusters
        .iter()
        .filter(|c| c.class == AlphaClass::Translucent)
        .map(|c| c.center)
        .collect();
    let mut opaque_palette: Vec<[f64; 4]> = clusters
        .iter()
        .filter(|c| c.class == AlphaClass::Opaque)
        .map(|c| c.center)
        .collect();

    let trans_start = usize::from(has_transparent);
    let opaque_start = bins
        .iter()
        .enumerate()
        .skip(trans_start)
        .find(|(_, b)| b.mean[3] >= 254.5)
        .map_or(bins.len(), |(i, _)| i);

    if trans_palette.len() > 1 && trans_start < opaque_start {
        refine_kmeans(
            &bins[trans_start..opaque_start],
            &mut trans_palette,
            kmeans_iters,
            AlphaClass::Translucent,
        );
    }
    if opaque_palette.len() > 1 && opaque_start < bins.len() {
        refine_kmeans(
            &bins[opaque_start..],
            &mut opaque_palette,
            kmeans_iters,
            AlphaClass::Opaque,
        );
    }

    // Step 4: Assemble final deduplicated palette:
    // [transparent (if any), translucent..., opaque...] -> minimizes PNG tRNS chunk length!
    let mut palette: Vec<[u8; 4]> = Vec::with_capacity(max_colors);
    let transparent_idx = if has_transparent {
        palette.push([0, 0, 0, 0]);
        Some(0u8)
    } else {
        None
    };

    let trans_pal_start = palette.len();
    let mut trans_rgba: Vec<[u8; 4]> = trans_palette
        .into_iter()
        .map(|c| {
            [
                c[0].round().clamp(0.0, 255.0) as u8,
                c[1].round().clamp(0.0, 255.0) as u8,
                c[2].round().clamp(0.0, 255.0) as u8,
                c[3].round().clamp(1.0, 254.0) as u8,
            ]
        })
        .collect();
    trans_rgba.sort_unstable();
    trans_rgba.dedup();
    for entry in trans_rgba {
        if palette.len() < 256 {
            palette.push(entry);
        }
    }
    let trans_pal_end = palette.len();

    let opaque_pal_start = palette.len();
    let mut opaque_rgba: Vec<[u8; 4]> = opaque_palette
        .into_iter()
        .map(|c| {
            [
                c[0].round().clamp(0.0, 255.0) as u8,
                c[1].round().clamp(0.0, 255.0) as u8,
                c[2].round().clamp(0.0, 255.0) as u8,
                255,
            ]
        })
        .collect();
    opaque_rgba.sort_unstable_by_key(|&[r, g, b, _]| {
        let luma = 299u32 * u32::from(r) + 587u32 * u32::from(g) + 114u32 * u32::from(b);
        (luma, r, g, b)
    });
    opaque_rgba.dedup();
    for entry in opaque_rgba {
        if palette.len() < 256 {
            palette.push(entry);
        }
    }
    let opaque_pal_end = palette.len();

    if palette.is_empty() {
        palette.push([0, 0, 0, 255]);
    }

    // Step 5: Remap pixels to palette indices (undithered or serpentine Floyd-Steinberg).
    let ranges = PaletteRanges {
        transparent_idx,
        translucent: trans_pal_start..trans_pal_end,
        opaque: opaque_pal_start..opaque_pal_end,
    };
    let indices = if dithering <= 0.001 {
        remap_nearest(rgba, pixel_count, &palette, &ranges)
    } else {
        remap_dithered(rgba, width as usize, height as usize, &palette, &ranges, dithering)
    };

    Some(QuantizedImage { palette, indices })
}

struct PaletteRanges {
    transparent_idx: Option<u8>,
    translucent: Range<usize>,
    opaque: Range<usize>,
}

#[inline(always)]
fn mix_u32(mut k: u32) -> usize {
    k = k.wrapping_mul(0x9E37_79B1);
    k ^= k >> 16;
    k as usize
}

/// Fast open-addressed hash table mapping non-zero packed RGBA `u32` keys to pixel counts.
/// Key `0` is the empty sentinel (valid keys always have `alpha != 0`).
struct ExactColorTable {
    slots: Vec<(u32, u32)>,
    mask: usize,
    len: usize,
}

impl ExactColorTable {
    fn with_capacity(initial_slots: usize) -> Self {
        let cap = initial_slots.next_power_of_two().max(64);
        Self {
            slots: vec![(0, 0); cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn insert_count(&mut self, key: u32, count: u32) -> bool {
        debug_assert_ne!(key, 0);
        let mut idx = mix_u32(key) & self.mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.0 == key {
                slot.1 += count;
                return true;
            }
            if slot.0 == 0 {
                if self.len >= MAX_EXACT_BINS {
                    return false;
                }
                *slot = (key, count);
                self.len += 1;
                if self.len * 2 >= self.slots.len() && self.slots.len() < 65_536 {
                    self.grow();
                }
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).min(65_536);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![(0u32, 0u32); new_cap];
        for &(k, v) in &self.slots {
            if k != 0 {
                let mut idx = mix_u32(k) & new_mask;
                while new_slots[idx].0 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = (k, v);
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

#[derive(Clone, Copy)]
struct OpaqueAccum32 {
    key: u16,
    count: u32,
    sum: [u32; 3],
    sq: [u32; 3],
}

#[derive(Clone, Copy)]
struct OpaqueAccum64 {
    key: u16,
    count: u64,
    sum: [u64; 3],
    sq: [u64; 3],
}

#[derive(Clone, Copy)]
struct TransAccum32 {
    key: u32,
    count: u32,
    sum: [u32; 4],
    sq: [u32; 4],
}

#[derive(Clone, Copy)]
struct TransAccum64 {
    key: u32,
    count: u64,
    sum: [u64; 4],
    sq: [u64; 4],
}

/// Fast open-addressed index map from 20-bit translucent key -> dense `Vec` index.
/// Stores `key + 1` so `0` is empty.
struct TransKeyMap {
    slots: Vec<(u32, u32)>,
    mask: usize,
    len: usize,
}

impl TransKeyMap {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn get_or_insert(&mut self, key: u32, next_idx: u32) -> (usize, bool) {
        if self.slots.is_empty() {
            self.slots = vec![(0, 0); 256];
            self.mask = 255;
        }
        let tagged = key + 1;
        let mut idx = mix_u32(tagged) & self.mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.0 == tagged {
                return (slot.1 as usize, false);
            }
            if slot.0 == 0 {
                *slot = (tagged, next_idx);
                self.len += 1;
                if self.len * 2 >= self.slots.len() {
                    self.grow();
                }
                return (next_idx as usize, true);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![(0u32, 0u32); new_cap];
        for &(k, v) in &self.slots {
            if k != 0 {
                let mut idx = mix_u32(k) & new_mask;
                while new_slots[idx].0 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = (k, v);
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

fn scan_exact_chunk(
    rgba: &[u8],
    #[cfg(feature = "parallel")] overflowed: Option<&AtomicBool>,
) -> Option<(bool, ExactColorTable)> {
    let mut table = ExactColorTable::with_capacity(1024);
    let mut has_transparent = false;
    let mut check_counter = 0u32;
    for px in rgba.chunks_exact(4) {
        let a = px[3];
        if a == 0 {
            has_transparent = true;
            continue;
        }
        let key = u32::from_le_bytes([px[0], px[1], px[2], a]);
        if !table.insert_count(key, 1) {
            #[cfg(feature = "parallel")]
            if let Some(flag) = overflowed {
                flag.store(true, Ordering::Relaxed);
            }
            return None;
        }
        #[cfg(feature = "parallel")]
        if let Some(flag) = overflowed {
            check_counter = check_counter.wrapping_add(1);
            if (check_counter & 4095) == 0 && flag.load(Ordering::Relaxed) {
                return None;
            }
        }
        #[cfg(not(feature = "parallel"))]
        let _ = &mut check_counter;
    }
    Some((has_transparent, table))
}

/// Chunk size <= 65,535 pixels guarantees `255 * 255 * count <= u32::MAX` (no u32 overflow).
const BIN_CHUNK_PIXELS: usize = 65_535;

fn scan_binned_chunk(rgba: &[u8]) -> (bool, Vec<OpaqueAccum32>, Vec<TransAccum32>) {
    debug_assert!(rgba.len() / 4 <= BIN_CHUNK_PIXELS);
    let mut has_transparent = false;
    let mut opaque_slots = vec![u16::MAX; 32_768];
    let mut opaque_bins: Vec<OpaqueAccum32> = Vec::with_capacity(1024);
    let mut trans_map = TransKeyMap::new();
    let mut trans_bins: Vec<TransAccum32> = Vec::new();

    for px in rgba.chunks_exact(4) {
        let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
        if a == 0 {
            has_transparent = true;
            continue;
        }
        let (ru, gu, bu) = (u32::from(r), u32::from(g), u32::from(b));
        if a == 255 {
            let key = (u16::from(r >> 3) << 10) | (u16::from(g >> 3) << 5) | u16::from(b >> 3);
            let slot = opaque_slots[usize::from(key)];
            let bin = if slot == u16::MAX {
                let idx = opaque_bins.len() as u16;
                opaque_slots[usize::from(key)] = idx;
                opaque_bins.push(OpaqueAccum32 {
                    key,
                    count: 0,
                    sum: [0; 3],
                    sq: [0; 3],
                });
                &mut opaque_bins[usize::from(idx)]
            } else {
                &mut opaque_bins[usize::from(slot)]
            };
            bin.count += 1;
            bin.sum[0] += ru;
            bin.sum[1] += gu;
            bin.sum[2] += bu;
            bin.sq[0] += ru * ru;
            bin.sq[1] += gu * gu;
            bin.sq[2] += bu * bu;
        } else {
            let au = u32::from(a);
            let key = (u32::from(a >> 3) << 15)
                | (u32::from(r >> 3) << 10)
                | (u32::from(g >> 3) << 5)
                | u32::from(b >> 3);
            let (idx, inserted) = trans_map.get_or_insert(key, trans_bins.len() as u32);
            if inserted {
                trans_bins.push(TransAccum32 {
                    key,
                    count: 0,
                    sum: [0; 4],
                    sq: [0; 4],
                });
            }
            let bin = &mut trans_bins[idx];
            bin.count += 1;
            bin.sum[0] += ru;
            bin.sum[1] += gu;
            bin.sum[2] += bu;
            bin.sum[3] += au;
            bin.sq[0] += ru * ru;
            bin.sq[1] += gu * gu;
            bin.sq[2] += bu * bu;
            bin.sq[3] += au * au;
        }
    }
    (has_transparent, opaque_bins, trans_bins)
}

fn build_histograms(
    rgba: &[u8],
    translucent_weight: f64,
) -> (bool, Vec<HistBin>, Vec<HistBin>, f64) {
    #[cfg(feature = "parallel")]
    let pixel_count = rgba.len() / 4;

    // Pass 1: Fast exact color histogram (fails fast as soon as >16,384 unique colors are seen).
    #[cfg(feature = "parallel")]
    let exact_result = if pixel_count >= 32_768 {
        use rayon::prelude::*;
        let overflowed = AtomicBool::new(false);
        let chunk_bytes = BIN_CHUNK_PIXELS * 4;
        let partials: Vec<Option<(bool, ExactColorTable)>> = rgba
            .par_chunks(chunk_bytes)
            .map(|chunk| {
                if overflowed.load(Ordering::Relaxed) {
                    return None;
                }
                scan_exact_chunk(chunk, Some(&overflowed))
            })
            .collect();
        if overflowed.load(Ordering::Relaxed) || partials.iter().any(Option::is_none) {
            None
        } else {
            let mut merged = ExactColorTable::with_capacity(2048);
            let mut has_transparent = false;
            let mut ok = true;
            for part in partials.into_iter().flatten() {
                has_transparent |= part.0;
                for &(k, c) in &part.1.slots {
                    if k != 0 && !merged.insert_count(k, c) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            ok.then_some((has_transparent, merged))
        }
    } else {
        scan_exact_chunk(rgba, None)
    };

    #[cfg(not(feature = "parallel"))]
    let exact_result = scan_exact_chunk(rgba);

    if let Some((has_transparent, table)) = exact_result {
        let mut total_weight = 0.0f64;
        let mut trans_bins = Vec::new();
        let mut opaque_bins = Vec::with_capacity(table.len);
        for &(key, count) in &table.slots {
            if key == 0 {
                continue;
            }
            let [r, g, b, a] = key.to_le_bytes();
            if a == 255 {
                let w = f64::from(count);
                total_weight += w;
                let f = [f64::from(r), f64::from(g), f64::from(b), 255.0];
                let sum = [f[0] * w, f[1] * w, f[2] * w, f[3] * w];
                let sq = [sum[0] * f[0], sum[1] * f[1], sum[2] * f[2], sum[3] * f[3]];
                opaque_bins.push(HistBin::from_accum(w, sum, sq));
            } else {
                let w = f64::from(count) * translucent_weight;
                total_weight += w;
                let f = [f64::from(r), f64::from(g), f64::from(b), f64::from(a)];
                let sum = [f[0] * w, f[1] * w, f[2] * w, f[3] * w];
                let sq = [sum[0] * f[0], sum[1] * f[1], sum[2] * f[2], sum[3] * f[3]];
                trans_bins.push(HistBin::from_accum(w, sum, sq));
            }
        }
        let sort_bins = |bins: &mut [HistBin]| {
            bins.sort_unstable_by(|a, b| {
                a.mean[0]
                    .total_cmp(&b.mean[0])
                    .then_with(|| a.mean[1].total_cmp(&b.mean[1]))
                    .then_with(|| a.mean[2].total_cmp(&b.mean[2]))
                    .then_with(|| a.mean[3].total_cmp(&b.mean[3]))
            });
        };
        sort_bins(&mut trans_bins);
        sort_bins(&mut opaque_bins);
        return (has_transparent, trans_bins, opaque_bins, total_weight);
    }

    // Pass 2: Compact 5-bit per channel histogram using O(1) sparse flat indexing + integer sums.
    let chunk_bytes = BIN_CHUNK_PIXELS * 4;
    #[cfg(feature = "parallel")]
    let partials: Vec<(bool, Vec<OpaqueAccum32>, Vec<TransAccum32>)> = if pixel_count >= 32_768 {
        use rayon::prelude::*;
        rgba.par_chunks(chunk_bytes).map(scan_binned_chunk).collect()
    } else {
        rgba.chunks(chunk_bytes).map(scan_binned_chunk).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let partials: Vec<(bool, Vec<OpaqueAccum32>, Vec<TransAccum32>)> =
        rgba.chunks(chunk_bytes).map(scan_binned_chunk).collect();

    let mut has_transparent = false;
    let mut opaque_slots = vec![u16::MAX; 32_768];
    let mut opaque_merged: Vec<OpaqueAccum64> = Vec::with_capacity(4096);
    let mut trans_map = TransKeyMap::new();
    let mut trans_merged: Vec<TransAccum64> = Vec::new();

    for (chunk_trans, chunk_opaque, chunk_translucent) in partials {
        has_transparent |= chunk_trans;
        for b in chunk_opaque {
            let slot = opaque_slots[usize::from(b.key)];
            let dst = if slot == u16::MAX {
                let idx = opaque_merged.len() as u16;
                opaque_slots[usize::from(b.key)] = idx;
                opaque_merged.push(OpaqueAccum64 {
                    key: b.key,
                    count: 0,
                    sum: [0; 3],
                    sq: [0; 3],
                });
                &mut opaque_merged[usize::from(idx)]
            } else {
                &mut opaque_merged[usize::from(slot)]
            };
            dst.count += u64::from(b.count);
            for c in 0..3 {
                dst.sum[c] += u64::from(b.sum[c]);
                dst.sq[c] += u64::from(b.sq[c]);
            }
        }
        for b in chunk_translucent {
            let (idx, inserted) = trans_map.get_or_insert(b.key, trans_merged.len() as u32);
            if inserted {
                trans_merged.push(TransAccum64 {
                    key: b.key,
                    count: 0,
                    sum: [0; 4],
                    sq: [0; 4],
                });
            }
            let dst = &mut trans_merged[idx];
            dst.count += u64::from(b.count);
            for c in 0..4 {
                dst.sum[c] += u64::from(b.sum[c]);
                dst.sq[c] += u64::from(b.sq[c]);
            }
        }
    }

    trans_merged.sort_unstable_by_key(|b| b.key);
    opaque_merged.sort_unstable_by_key(|b| b.key);

    let mut total_weight = 0.0f64;
    let trans_bins = trans_merged
        .into_iter()
        .map(|b| {
            let w = (b.count as f64) * translucent_weight;
            total_weight += w;
            let sum = [
                (b.sum[0] as f64) * translucent_weight,
                (b.sum[1] as f64) * translucent_weight,
                (b.sum[2] as f64) * translucent_weight,
                (b.sum[3] as f64) * translucent_weight,
            ];
            let sq = [
                (b.sq[0] as f64) * translucent_weight,
                (b.sq[1] as f64) * translucent_weight,
                (b.sq[2] as f64) * translucent_weight,
                (b.sq[3] as f64) * translucent_weight,
            ];
            HistBin::from_accum(w, sum, sq)
        })
        .collect();

    let opaque_bins = opaque_merged
        .into_iter()
        .map(|b| {
            let w = b.count as f64;
            total_weight += w;
            let sum = [b.sum[0] as f64, b.sum[1] as f64, b.sum[2] as f64, 255.0 * w];
            let sq = [
                b.sq[0] as f64,
                b.sq[1] as f64,
                b.sq[2] as f64,
                255.0 * 255.0 * w,
            ];
            HistBin::from_accum(w, sum, sq)
        })
        .collect();

    (has_transparent, trans_bins, opaque_bins, total_weight)
}

#[inline(always)]
fn weighted_dist_f64(a: &[f64; 4], b: &[f64; 4], opaque: bool) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    let mut d = W_R * dr * dr + W_G * dg * dg + W_B * db * db;
    if !opaque {
        let da = a[3] - b[3];
        d += W_A * da * da;
    }
    d
}

/// Finds the exact nearest centroid using Elkan / triangle-inequality pruning.
#[inline]
fn nearest_centroid_elkan(
    mean: &[f64; 4],
    centroids: &[[f64; 4]],
    pair_dist: &[f64],
    min_pair_dist: &[f64],
    neighbors: &[(f64, u16)],
    seed: usize,
    opaque: bool,
) -> usize {
    let k = centroids.len();
    let d_seed = weighted_dist_f64(mean, &centroids[seed], opaque);
    // Exact Elkan O(1) acceptance: if 4 * d(x, c_seed) < min_{j!=seed} d(c_seed, c_j),
    // no other centroid can be closer or even tie.
    if 4.000_000_1 * d_seed < min_pair_dist[seed] {
        return seed;
    }
    let mut best_idx = seed;
    let mut best_dist = d_seed;
    let mut r_seed = -1.0f64;
    let mut limit = 4.000_000_1 * d_seed;
    let stride = k - 1;
    let row = &neighbors[seed * stride..(seed + 1) * stride];
    for &(pdist, j_u16) in row {
        if pdist > limit {
            break;
        }
        let j = usize::from(j_u16);
        if best_idx != seed && pair_dist[best_idx * k + j] > 4.000_000_1 * best_dist {
            continue;
        }
        let d = weighted_dist_f64(mean, &centroids[j], opaque);
        if d < best_dist || (d == best_dist && j < best_idx) {
            best_dist = d;
            best_idx = j;
            if r_seed < 0.0 {
                r_seed = d_seed.sqrt();
            }
            let bound = r_seed + best_dist.sqrt();
            limit = bound * bound * 1.000_000_1;
        }
    }
    best_idx
}

fn refine_kmeans(
    bins: &[HistBin],
    centroids: &mut [[f64; 4]],
    iterations: usize,
    class: AlphaClass,
) {
    let k = centroids.len();
    if k <= 1 || bins.is_empty() || iterations == 0 {
        return;
    }
    let opaque = class == AlphaClass::Opaque;
    let mut sum_w = vec![0.0f64; k];
    let mut sum_c = vec![[0.0f64; 4]; k];
    let mut prev_assign = vec![0u16; bins.len()];
    let mut pair_dist = vec![0.0f64; k * k];
    let mut min_pair_dist = vec![f64::INFINITY; k];
    let mut neighbors = vec![(0.0f64, 0u16); k * (k - 1)];

    for iter in 0..iterations {
        // Precompute exact symmetric pairwise squared distances and sorted neighbor lists.
        for i in 0..k {
            pair_dist[i * k + i] = 0.0;
            for j in (i + 1)..k {
                let d = weighted_dist_f64(&centroids[i], &centroids[j], opaque);
                pair_dist[i * k + j] = d;
                pair_dist[j * k + i] = d;
            }
        }
        let stride = k - 1;
        for i in 0..k {
            let row = &mut neighbors[i * stride..(i + 1) * stride];
            let mut pos = 0usize;
            let mut min_d = f64::INFINITY;
            for j in 0..k {
                if i == j {
                    continue;
                }
                let d = pair_dist[i * k + j];
                if d < min_d {
                    min_d = d;
                }
                row[pos] = (d, j as u16);
                pos += 1;
            }
            min_pair_dist[i] = min_d;
            row.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        sum_w.fill(0.0);
        for s in &mut sum_c {
            *s = [0.0; 4];
        }

        #[cfg(feature = "parallel")]
        let use_parallel = bins.len() >= 1024;
        #[cfg(not(feature = "parallel"))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                const CHUNK: usize = 512;
                let partials: Vec<(Vec<f64>, Vec<[f64; 4]>)> = bins
                    .par_chunks(CHUNK)
                    .zip(prev_assign.par_chunks_mut(CHUNK))
                    .map(|(bin_chunk, assign_chunk)| {
                        let mut lw = vec![0.0f64; k];
                        let mut lc = vec![[0.0f64; 4]; k];
                        let mut hint = 0usize;
                        for (bin, prev) in bin_chunk.iter().zip(assign_chunk.iter_mut()) {
                            let seed = if iter == 0 { hint } else { usize::from(*prev) };
                            let best = nearest_centroid_elkan(
                                &bin.mean,
                                centroids,
                                &pair_dist,
                                &min_pair_dist,
                                &neighbors,
                                seed,
                                opaque,
                            );
                            *prev = best as u16;
                            hint = best;
                            lw[best] += bin.weight;
                            for ch in 0..4 {
                                lc[best][ch] += bin.sum[ch];
                            }
                        }
                        (lw, lc)
                    })
                    .collect();
                // Deterministic chunk-order reduction.
                for (lw, lc) in partials {
                    for i in 0..k {
                        sum_w[i] += lw[i];
                        for ch in 0..4 {
                            sum_c[i][ch] += lc[i][ch];
                        }
                    }
                }
            }
        } else {
            let mut hint = 0usize;
            for (bin, prev) in bins.iter().zip(prev_assign.iter_mut()) {
                let seed = if iter == 0 { hint } else { usize::from(*prev) };
                let best = nearest_centroid_elkan(
                    &bin.mean,
                    centroids,
                    &pair_dist,
                    &min_pair_dist,
                    &neighbors,
                    seed,
                    opaque,
                );
                *prev = best as u16;
                hint = best;
                sum_w[best] += bin.weight;
                for ch in 0..4 {
                    sum_c[best][ch] += bin.sum[ch];
                }
            }
        }

        let mut moved = false;
        for i in 0..k {
            if sum_w[i] > 0.0 {
                let inv = 1.0 / sum_w[i];
                let next = [
                    sum_c[i][0] * inv,
                    sum_c[i][1] * inv,
                    sum_c[i][2] * inv,
                    if opaque {
                        255.0
                    } else {
                        (sum_c[i][3] * inv).clamp(1.0, 254.0)
                    },
                ];
                if (next[0] - centroids[i][0]).abs() > 0.25
                    || (next[1] - centroids[i][1]).abs() > 0.25
                    || (next[2] - centroids[i][2]).abs() > 0.25
                    || (!opaque && (next[3] - centroids[i][3]).abs() > 0.25)
                {
                    moved = true;
                }
                centroids[i] = next;
            }
        }
        if !moved {
            break;
        }
    }
}

/// Exact spatial acceleration index over a contiguous palette slice.
/// Guarantees bit-for-bit identical nearest palette index (including smallest-index tie-breaking)
/// to brute-force weighted squared distance `2*dr^2 + 4*dg^2 + db^2 (+ 8*da^2)`.
struct PaletteIndex {
    r: [u8; 256],
    g: [u8; 256],
    b: [u8; 256],
    a: [u8; 256],
    start: u8,
    len: usize,
    check_alpha: bool,
    min_pair_dist: [u32; 256],
    /// Packed `(pair_dist << 8) | local_j` sorted ascending per `i in 0..len`.
    neighbors: Vec<u32>,
    /// Optional 8x8x8 3D seed LUT for opaque palettes.
    lut: Option<Box<[u8; 512]>>,
}

const LINEAR_CUTOFF: usize = if cfg!(target_arch = "aarch64") { 32 } else { 16 };

impl PaletteIndex {
    fn new(palette: &[[u8; 4]], range: Range<usize>, check_alpha: bool, build_lut: bool) -> Self {
        let len = range.len();
        let mut r = [0u8; 256];
        let mut g = [0u8; 256];
        let mut b = [0u8; 256];
        let mut a = [0u8; 256];
        for (i, &entry) in palette[range.clone()].iter().enumerate() {
            r[i] = entry[0];
            g[i] = entry[1];
            b[i] = entry[2];
            a[i] = entry[3];
        }
        let mut idx = Self {
            r,
            g,
            b,
            a,
            start: range.start as u8,
            len,
            check_alpha,
            min_pair_dist: [u32::MAX; 256],
            neighbors: Vec::new(),
            lut: None,
        };
        if len <= LINEAR_CUTOFF {
            return idx;
        }

        // Precompute exact pairwise distances and sorted neighbor lists.
        let stride = len - 1;
        let mut pair = vec![0u32; len * len];
        for i in 0..len {
            let px = [
                i32::from(idx.r[i]),
                i32::from(idx.g[i]),
                i32::from(idx.b[i]),
                i32::from(idx.a[i]),
            ];
            for j in (i + 1)..len {
                let d = idx.dist_one(px, j);
                pair[i * len + j] = d;
                pair[j * len + i] = d;
            }
        }
        let mut neighbors = vec![0u32; len * stride];
        for i in 0..len {
            let row = &mut neighbors[i * stride..(i + 1) * stride];
            let mut pos = 0usize;
            let mut min_d = u32::MAX;
            for j in 0..len {
                if i == j {
                    continue;
                }
                let d = pair[i * len + j];
                if d < min_d {
                    min_d = d;
                }
                row[pos] = (d << 8) | (j as u32);
                pos += 1;
            }
            idx.min_pair_dist[i] = min_d;
            row.sort_unstable();
        }
        idx.neighbors = neighbors;

        if !check_alpha && build_lut {
            let mut lut = Box::new([0u8; 512]);
            let mut hint = 0usize;
            for cr in 0..8usize {
                for cg in 0..8usize {
                    for cb in 0..8usize {
                        let px = [
                            (cr * 32 + 16) as i32,
                            (cg * 32 + 16) as i32,
                            (cb * 32 + 16) as i32,
                            255,
                        ];
                        let local = idx.nearest_indexed_local(px, hint);
                        hint = local;
                        lut[(cr << 6) | (cg << 3) | cb] = local as u8;
                    }
                }
            }
            idx.lut = Some(lut);
        }
        idx
    }

    #[inline(always)]
    fn dist_one(&self, px: [i32; 4], local: usize) -> u32 {
        let dr = px[0] - i32::from(self.r[local]);
        let dg = px[1] - i32::from(self.g[local]);
        let db = px[2] - i32::from(self.b[local]);
        let mut d = 2 * dr * dr + 4 * dg * dg + db * db;
        if self.check_alpha {
            let da = px[3] - i32::from(self.a[local]);
            d += 8 * da * da;
        }
        d as u32
    }

    #[inline(always)]
    fn nearest(&self, px: [i32; 4], hint_local: &mut usize) -> u8 {
        if self.len <= 1 {
            return self.start;
        }
        if self.len <= LINEAR_CUTOFF {
            let local = self.nearest_linear_local(px);
            *hint_local = local;
            return self.start + local as u8;
        }
        let mut seed = (*hint_local).min(self.len - 1);
        if let Some(lut) = &self.lut {
            let cell = (((px[0] as usize) >> 5) << 6)
                | (((px[1] as usize) >> 5) << 3)
                | ((px[2] as usize) >> 5);
            let lut_seed = usize::from(lut[cell]);
            if lut_seed != seed {
                let d_hint = self.dist_one(px, seed);
                if d_hint == 0 {
                    return self.start + seed as u8;
                }
                let d_lut = self.dist_one(px, lut_seed);
                if d_lut < d_hint || (d_lut == d_hint && lut_seed < seed) {
                    seed = lut_seed;
                    if d_lut == 0 {
                        *hint_local = seed;
                        return self.start + seed as u8;
                    }
                }
            }
        }
        let local = self.nearest_indexed_local(px, seed);
        *hint_local = local;
        self.start + local as u8
    }

    #[inline]
    fn nearest_indexed_local(&self, px: [i32; 4], seed: usize) -> usize {
        let d_seed = self.dist_one(px, seed);
        if d_seed == 0 || 4 * d_seed < self.min_pair_dist[seed] {
            return seed;
        }
        let mut best_local = seed;
        let mut best_dist = d_seed;
        let mut r_seed = -1.0f64;
        let mut limit_packed = ((4 * d_seed) << 8) | 0xff;
        let stride = self.len - 1;
        let row = &self.neighbors[seed * stride..(seed + 1) * stride];

        if self.check_alpha {
            for &packed in row {
                if packed > limit_packed {
                    break;
                }
                let j = (packed & 0xff) as usize;
                let dr = px[0] - i32::from(self.r[j]);
                let dg = px[1] - i32::from(self.g[j]);
                let db = px[2] - i32::from(self.b[j]);
                let da = px[3] - i32::from(self.a[j]);
                let d = (2 * dr * dr + 4 * dg * dg + db * db + 8 * da * da) as u32;
                if d < best_dist || (d == best_dist && j < best_local) {
                    best_dist = d;
                    best_local = j;
                    if d == 0 {
                        break;
                    }
                    if r_seed < 0.0 {
                        r_seed = f64::from(d_seed).sqrt();
                    }
                    let bound = r_seed + f64::from(best_dist).sqrt();
                    let lim = (bound * bound).ceil() as u32 + 1;
                    limit_packed = (lim << 8) | 0xff;
                }
            }
        } else {
            for &packed in row {
                if packed > limit_packed {
                    break;
                }
                let j = (packed & 0xff) as usize;
                let dr = px[0] - i32::from(self.r[j]);
                let dg = px[1] - i32::from(self.g[j]);
                let db = px[2] - i32::from(self.b[j]);
                let d = (2 * dr * dr + 4 * dg * dg + db * db) as u32;
                if d < best_dist || (d == best_dist && j < best_local) {
                    best_dist = d;
                    best_local = j;
                    if d == 0 {
                        break;
                    }
                    if r_seed < 0.0 {
                        r_seed = f64::from(d_seed).sqrt();
                    }
                    let bound = r_seed + f64::from(best_dist).sqrt();
                    let lim = (bound * bound).ceil() as u32 + 1;
                    limit_packed = (lim << 8) | 0xff;
                }
            }
        }
        best_local
    }

    #[inline]
    fn nearest_linear_local(&self, px: [i32; 4]) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            if self.len >= 8 {
                return if self.check_alpha {
                    nearest_linear_neon::<true>(px, &self.r, &self.g, &self.b, &self.a, self.len)
                } else {
                    nearest_linear_neon::<false>(px, &self.r, &self.g, &self.b, &self.a, self.len)
                };
            }
        }
        let mut best_local = 0usize;
        let mut best_dist = u32::MAX;
        for i in 0..self.len {
            let d = self.dist_one(px, i);
            if d < best_dist {
                best_dist = d;
                best_local = i;
                if d == 0 {
                    break;
                }
            }
        }
        best_local
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[inline]
fn nearest_linear_neon<const CHECK_ALPHA: bool>(
    px: [i32; 4],
    r: &[u8; 256],
    g: &[u8; 256],
    b: &[u8; 256],
    a: &[u8; 256],
    len: usize,
) -> usize {
    use std::arch::aarch64::*;
    debug_assert!(len <= 256);

    // SAFETY: NEON is mandatory on all aarch64 targets; r/g/b/a are fixed 256-byte arrays
    // and loop index `i + 8 <= len <= 256` guarantees every 8-byte load is strictly in bounds.
    let (mut best_dist, mut best_local) = unsafe {
        let px_r = vdupq_n_s16(px[0] as i16);
        let px_g = vdupq_n_s16(px[1] as i16);
        let px_b = vdupq_n_s16(px[2] as i16);
        let px_a = vdupq_n_s16(px[3] as i16);

        let mut best_vec = vdupq_n_u32(u32::MAX);
        let init_lo: [u32; 4] = [0, 1, 2, 3];
        let init_hi: [u32; 4] = [4, 5, 6, 7];
        let mut idx_lo = vld1q_u32(init_lo.as_ptr());
        let mut idx_hi = vld1q_u32(init_hi.as_ptr());
        let step8 = vdupq_n_u32(8);

        let mut i = 0usize;
        while i + 8 <= len {
            let rv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r.as_ptr().add(i))));
            let gv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(g.as_ptr().add(i))));
            let bv = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(b.as_ptr().add(i))));

            let dr = vsubq_s16(px_r, rv);
            let dg = vsubq_s16(px_g, gv);
            let db = vsubq_s16(px_b, bv);

            let dr_lo = vget_low_s16(dr);
            let dg_lo = vget_low_s16(dg);
            let db_lo = vget_low_s16(db);
            let mut d_lo = vmull_s16(db_lo, db_lo);
            d_lo = vmlal_s16(d_lo, vshl_n_s16::<1>(dr_lo), dr_lo);
            d_lo = vmlal_s16(d_lo, vshl_n_s16::<2>(dg_lo), dg_lo);

            let dr_hi = vget_high_s16(dr);
            let dg_hi = vget_high_s16(dg);
            let db_hi = vget_high_s16(db);
            let mut d_hi = vmull_s16(db_hi, db_hi);
            d_hi = vmlal_s16(d_hi, vshl_n_s16::<1>(dr_hi), dr_hi);
            d_hi = vmlal_s16(d_hi, vshl_n_s16::<2>(dg_hi), dg_hi);

            if CHECK_ALPHA {
                let av = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(a.as_ptr().add(i))));
                let da = vsubq_s16(px_a, av);
                let da_lo = vget_low_s16(da);
                let da_hi = vget_high_s16(da);
                d_lo = vmlal_s16(d_lo, vshl_n_s16::<3>(da_lo), da_lo);
                d_hi = vmlal_s16(d_hi, vshl_n_s16::<3>(da_hi), da_hi);
            }

            let packed_lo = vorrq_u32(vshlq_n_u32::<8>(vreinterpretq_u32_s32(d_lo)), idx_lo);
            let packed_hi = vorrq_u32(vshlq_n_u32::<8>(vreinterpretq_u32_s32(d_hi)), idx_hi);
            best_vec = vminq_u32(best_vec, vminq_u32(packed_lo, packed_hi));

            idx_lo = vaddq_u32(idx_lo, step8);
            idx_hi = vaddq_u32(idx_hi, step8);
            i += 8;
        }
        let best_packed = vminvq_u32(best_vec);
        (best_packed >> 8, (best_packed & 0xff) as usize)
    };

    let tail_start = len & !7;
    for i in tail_start..len {
        let dr = px[0] - i32::from(r[i]);
        let dg = px[1] - i32::from(g[i]);
        let db = px[2] - i32::from(b[i]);
        let mut d = 2 * dr * dr + 4 * dg * dg + db * db;
        if CHECK_ALPHA {
            let da = px[3] - i32::from(a[i]);
            d += 8 * da * da;
        }
        let d = d as u32;
        if d < best_dist {
            best_dist = d;
            best_local = i;
        }
    }
    best_local
}

const CACHE_SIZE: usize = 4096;
const CACHE_MASK: usize = CACHE_SIZE - 1;

#[inline(always)]
fn cache_slot(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B1) >> 20) as usize & CACHE_MASK
}

#[inline]
fn nearest_fallback(px: [i32; 4], palette: &[[u8; 4]], check_alpha: bool) -> u8 {
    let mut best_idx = 0usize;
    let mut best_dist = u32::MAX;
    for (i, entry) in palette.iter().enumerate() {
        let dr = px[0] - i32::from(entry[0]);
        let dg = px[1] - i32::from(entry[1]);
        let db = px[2] - i32::from(entry[2]);
        let mut d = 2 * dr * dr + 4 * dg * dg + db * db;
        if check_alpha {
            let da = px[3] - i32::from(entry[3]);
            d += 8 * da * da;
        }
        let d = d as u32;
        if d < best_dist {
            best_dist = d;
            best_idx = i;
            if d == 0 {
                break;
            }
        }
    }
    best_idx as u8
}

fn remap_nearest(
    rgba: &[u8],
    pixel_count: usize,
    palette: &[[u8; 4]],
    ranges: &PaletteRanges,
) -> Vec<u8> {
    let full = 0..palette.len();
    let opaque_range = if !ranges.opaque.is_empty() {
        ranges.opaque.clone()
    } else {
        full
    };
    let build_lut = pixel_count >= 2048;
    let opaque_index = PaletteIndex::new(palette, opaque_range, false, build_lut);
    let trans_index = (!ranges.translucent.is_empty())
        .then(|| PaletteIndex::new(palette, ranges.translucent.clone(), true, false));
    let transparent_idx = ranges.transparent_idx.unwrap_or(0);

    let remap_chunk = |rgba_chunk: &[u8], out_chunk: &mut [u8]| {
        let mut cache = vec![(0u32, 0u8); CACHE_SIZE];
        let mut opaque_hint = 0usize;
        let mut trans_hint = 0usize;
        for (px, dst) in rgba_chunk.chunks_exact(4).zip(out_chunk.iter_mut()) {
            let a = px[3];
            if a == 0 {
                *dst = transparent_idx;
                continue;
            }
            let key = u32::from_le_bytes([px[0], px[1], px[2], a]);
            let slot = cache_slot(key);
            let entry = cache[slot];
            if entry.0 == key {
                *dst = entry.1;
                continue;
            }
            let p = [i32::from(px[0]), i32::from(px[1]), i32::from(px[2]), i32::from(a)];
            let idx = if a == 255 {
                opaque_index.nearest(p, &mut opaque_hint)
            } else if let Some(ti) = &trans_index {
                ti.nearest(p, &mut trans_hint)
            } else {
                nearest_fallback(p, palette, true)
            };
            cache[slot] = (key, idx);
            *dst = idx;
        }
    };

    let mut indices = vec![0u8; pixel_count];
    #[cfg(feature = "parallel")]
    if pixel_count >= 16_384 {
        use rayon::prelude::*;
        const CHUNK_PIXELS: usize = 16_384;
        rgba.par_chunks(CHUNK_PIXELS * 4)
            .zip(indices.par_chunks_mut(CHUNK_PIXELS))
            .for_each(|(r_chunk, i_chunk)| remap_chunk(r_chunk, i_chunk));
        return indices;
    }
    remap_chunk(rgba, &mut indices);
    indices
}

fn remap_dithered(
    rgba: &[u8],
    width: usize,
    height: usize,
    palette: &[[u8; 4]],
    ranges: &PaletteRanges,
    dithering: f32,
) -> Vec<u8> {
    let pixel_count = width * height;
    let full = 0..palette.len();
    let opaque_range = if !ranges.opaque.is_empty() {
        ranges.opaque.clone()
    } else {
        full
    };
    let build_lut = pixel_count >= 2048;
    let opaque_index = PaletteIndex::new(palette, opaque_range, false, build_lut);
    let trans_index = (!ranges.translucent.is_empty())
        .then(|| PaletteIndex::new(palette, ranges.translucent.clone(), true, false));
    let transparent_idx = ranges.transparent_idx.unwrap_or(0);

    let mut indices = vec![0u8; pixel_count];
    let mut curr_err = vec![[0.0f32; 4]; width + 2];
    let mut next_err = vec![[0.0f32; 4]; width + 2];
    let mut cache = vec![(0u32, 0u8); CACHE_SIZE];
    let mut opaque_hint = 0usize;
    let mut trans_hint = 0usize;

    for y in 0..height {
        next_err.fill([0.0; 4]);
        let reverse = (y & 1) == 1;
        let row_base = y * width;
        for step in 0..width {
            let x = if reverse { width - 1 - step } else { step };
            let off = (row_base + x) * 4;
            let (sr, sg, sb, sa) = (rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]);

            // Fully transparent pixels stay strictly transparent with zero error diffusion.
            if sa == 0 {
                indices[row_base + x] = transparent_idx;
                continue;
            }

            let e = curr_err[x + 1];
            let tr = (f32::from(sr) + e[0]).round().clamp(0.0, 255.0) as i32;
            let tg = (f32::from(sg) + e[1]).round().clamp(0.0, 255.0) as i32;
            let tb = (f32::from(sb) + e[2]).round().clamp(0.0, 255.0) as i32;
            let ta = if sa == 255 {
                255i32
            } else {
                (f32::from(sa) + e[3]).round().clamp(1.0, 254.0) as i32
            };

            let key = u32::from_le_bytes([tr as u8, tg as u8, tb as u8, ta as u8]);
            let slot = cache_slot(key);
            let cached = cache[slot];
            let idx = if cached.0 == key {
                cached.1
            } else {
                let found = if sa == 255 {
                    opaque_index.nearest([tr, tg, tb, 255], &mut opaque_hint)
                } else if let Some(ti) = &trans_index {
                    ti.nearest([tr, tg, tb, ta], &mut trans_hint)
                } else {
                    nearest_fallback([tr, tg, tb, ta], palette, true)
                };
                cache[slot] = (key, found);
                found
            };

            indices[row_base + x] = idx;
            let chosen = palette[usize::from(idx)];

            // Clamped perceptual error diffusion prevents runaway speckle on sharp edges.
            let er = ((tr - i32::from(chosen[0])) as f32 * dithering).clamp(-48.0, 48.0);
            let eg = ((tg - i32::from(chosen[1])) as f32 * dithering).clamp(-48.0, 48.0);
            let eb = ((tb - i32::from(chosen[2])) as f32 * dithering).clamp(-48.0, 48.0);
            let ea = if sa == 255 {
                0.0
            } else {
                ((ta - i32::from(chosen[3])) as f32 * dithering).clamp(-32.0, 32.0)
            };

            let dir: isize = if reverse { -1 } else { 1 };
            let cx = (x + 1) as isize;
            let add_err = |buf: &mut [[f32; 4]], ix: isize, w: f32| {
                let u = ix as usize;
                buf[u][0] += er * w;
                buf[u][1] += eg * w;
                buf[u][2] += eb * w;
                buf[u][3] += ea * w;
            };
            add_err(&mut curr_err, cx + dir, 7.0 / 16.0);
            add_err(&mut next_err, cx - dir, 3.0 / 16.0);
            add_err(&mut next_err, cx, 5.0 / 16.0);
            add_err(&mut next_err, cx + dir, 1.0 / 16.0);
        }
        std::mem::swap(&mut curr_err, &mut next_err);
    }
    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_transparent_and_opaque_boundaries_strictly() {
        let (w, h) = (64u32, 64u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                if x < 16 {
                    rgba.extend_from_slice(&[255, 0, 0, 0]); // fully transparent
                } else if x < 32 {
                    rgba.extend_from_slice(&[(x * 4) as u8, (y * 4) as u8, 180, (16 + y * 3) as u8]);
                } else {
                    rgba.extend_from_slice(&[(x * 3) as u8, (y * 4) as u8, ((x + y) * 2) as u8, 255]);
                }
            }
        }
        for dithering in [0.0f32, 1.0] {
            let res = quantize_rgba(
                &rgba,
                w,
                h,
                QuantizeOptions {
                    max_colors: 64,
                    quality: 85.0,
                    dithering,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(res.palette.len() <= 64);
            // Transparent entries precede opaque entries to keep tRNS minimal.
            assert_eq!(res.palette[0][3], 0);
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                let mapped = res.palette[usize::from(res.indices[i])];
                if px[3] == 0 {
                    assert_eq!(mapped[3], 0, "transparent pixel became non-transparent");
                } else if px[3] == 255 {
                    assert_eq!(mapped[3], 255, "opaque pixel became translucent");
                } else {
                    assert!(mapped[3] > 0 && mapped[3] < 255, "translucent pixel lost class");
                }
            }
        }
    }

    #[test]
    fn lower_quality_produces_smaller_palette_monotonically() {
        let (w, h) = (64u32, 64u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&[(x * 4) as u8, (y * 4) as u8, ((x ^ y) * 4) as u8, 255]);
            }
        }
        let low = quantize_rgba(
            &rgba,
            w,
            h,
            QuantizeOptions { quality: 20.0, ..Default::default() },
        )
        .unwrap();
        let high = quantize_rgba(
            &rgba,
            w,
            h,
            QuantizeOptions { quality: 95.0, ..Default::default() },
        )
        .unwrap();
        assert!(low.palette.len() < high.palette.len());
    }

    #[test]
    fn prepared_histogram_matches_direct_quantize_exactly() {
        let (w, h) = (32u32, 32u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = if (x + y) % 7 == 0 { 0 } else if (x + y) % 3 == 0 { 128 } else { 255 };
                rgba.extend_from_slice(&[(x * 8) as u8, (y * 8) as u8, ((x ^ y) * 8) as u8, a]);
            }
        }
        let hist = PreparedHistogram::build(&rgba, w, h, 4.0).unwrap();
        for (q, d) in [(30.0, 0.0), (75.0, 0.5), (95.0, 1.0)] {
            let opts = QuantizeOptions {
                max_colors: 256,
                quality: q,
                dithering: d,
                speed: 5,
                translucent_weight: 4.0,
            };
            let direct = quantize_rgba(&rgba, w, h, opts).unwrap();
            let reused = hist.quantize(&rgba, opts).unwrap();
            assert_eq!(direct.palette, reused.palette);
            assert_eq!(direct.indices, reused.indices);
        }
    }

    #[test]
    fn palette_index_matches_bruteforce_exactly() {
        let mut state = 0x9e37_79b9u32;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        for check_alpha in [false, true] {
            for size in [1usize, 2, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128, 256] {
                let mut palette = Vec::with_capacity(size);
                for _ in 0..size {
                    let a = if check_alpha { next_u8().clamp(1, 254) } else { 255 };
                    palette.push([next_u8(), next_u8(), next_u8(), a]);
                }
                let index = PaletteIndex::new(&palette, 0..size, check_alpha, true);
                let mut hint = 0usize;
                for _ in 0..500 {
                    let px = [
                        i32::from(next_u8()),
                        i32::from(next_u8()),
                        i32::from(next_u8()),
                        if check_alpha { i32::from(next_u8().clamp(1, 254)) } else { 255 },
                    ];
                    let fast = index.nearest(px, &mut hint);
                    let expected = nearest_fallback(px, &palette, check_alpha);
                    assert_eq!(
                        fast, expected,
                        "mismatch for size={size}, check_alpha={check_alpha}, px={px:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn high_color_binned_histogram_quantizes_cleanly() {
        // >16,384 unique colors triggers the 5-bit binned histogram path + parallel chunk merge.
        let (w, h) = (256u32, 160u32);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        let mut state = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let a = if (x + y) % 50 == 0 {
                    0
                } else if (x + y) % 19 == 0 {
                    ((state >> 24) as u8).clamp(1, 254)
                } else {
                    255
                };
                rgba.extend_from_slice(&[
                    (state & 0xff) as u8,
                    ((state >> 8) & 0xff) as u8,
                    ((state >> 16) & 0xff) as u8,
                    a,
                ]);
            }
        }
        let res = quantize_rgba(
            &rgba,
            w,
            h,
            QuantizeOptions {
                max_colors: 256,
                quality: 85.0,
                dithering: 0.75,
                speed: 4,
                translucent_weight: 4.0,
            },
        )
        .unwrap();
        assert!(res.palette.len() <= 256);
        assert_eq!(res.indices.len(), (w * h) as usize);
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let mapped = res.palette[usize::from(res.indices[i])];
            if px[3] == 0 {
                assert_eq!(mapped[3], 0);
            } else if px[3] == 255 {
                assert_eq!(mapped[3], 255);
            } else {
                assert!(mapped[3] > 0 && mapped[3] < 255);
            }
        }
    }
}
