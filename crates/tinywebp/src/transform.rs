use std::collections::HashMap;
use std::sync::OnceLock;

pub(super) const TILE_BITS: u8 = 4;
const BLACK: u32 = 0xff00_0000;

fn neg_log_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..1u32 << 16).map(|v| -(v as f32).log2()).collect())
}

fn slog_f32_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=4096u32)
            .map(|v| {
                if v == 0 {
                    0.0
                } else {
                    v as f32 * (v as f32).log2()
                }
            })
            .collect()
    })
}

fn entropy_bonus_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let weights = small_weights(1.0, 0.94);
        std::array::from_fn(|symbol| -0.1 * weights[symbol] as f32)
    })
}

fn palette_cache_slot(pixel: u32) -> usize {
    let mixed = pixel ^ (pixel >> 16);
    (mixed.wrapping_mul(0x9e37_79b1) >> 24) as usize
}

pub(super) fn indexed(pixels: &[u32], width: usize) -> Option<(Vec<u32>, Vec<u32>, usize)> {
    let mut palette = HashMap::new();
    let mut recent = [None; 256];
    for &pixel in pixels {
        let slot = &mut recent[palette_cache_slot(pixel)];
        if *slot == Some(pixel) {
            continue;
        }
        *slot = Some(pixel);
        palette.entry(pixel).or_insert(0u8);
        if palette.len() > 256 {
            return None;
        }
    }
    let mut colors: Vec<_> = palette.keys().copied().collect();
    colors.sort_unstable();
    for (index, &color) in colors.iter().enumerate() {
        palette.insert(color, index as u8);
    }
    let per_pixel = match colors.len() {
        1..=2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    };
    let pack = 8 / per_pixel;
    let stride = width.div_ceil(pack);
    let mut packed = Vec::with_capacity(pixels.len() / width * stride);
    // Reuse exact indices for recently seen colors. Check the full color
    // before accepting a hit so collisions only add a map lookup.
    let mut recent_indices = [None; 256];
    let mut index_of = |pixel| {
        let slot = &mut recent_indices[palette_cache_slot(pixel)];
        if let Some((color, index)) = *slot {
            if color == pixel {
                return index;
            }
        }
        let index = palette[&pixel];
        *slot = Some((pixel, index));
        index
    };
    for row in pixels.chunks_exact(width) {
        for group in row.chunks(pack) {
            let index = group
                .iter()
                .enumerate()
                .fold(0u8, |value, (offset, pixel)| {
                    value | (index_of(*pixel) << (offset * per_pixel))
                });
            packed.push(BLACK | (u32::from(index) << 8));
        }
    }
    let mut previous = 0;
    for color in &mut colors {
        let delta = subtract(*color, previous);
        previous = *color;
        *color = delta;
    }
    Some((colors, packed, stride))
}

pub(super) fn subtract_green(pixel: u32) -> u32 {
    let [blue, green, red, alpha] = pixel.to_le_bytes();
    u32::from_le_bytes([
        blue.wrapping_sub(green),
        green,
        red.wrapping_sub(green),
        alpha,
    ])
}

#[inline(always)]
fn subtract(pixel: u32, predictor: u32) -> u32 {
    ((pixel | 0x8080_8080).wrapping_sub(predictor & 0x7f7f_7f7f))
        ^ ((pixel ^ !predictor) & 0x8080_8080)
}

#[inline(always)]
fn neighbors(pixels: &[u32], width: usize, x: usize, y: usize) -> (u32, u32, u32) {
    let position = y * width + x;
    (
        pixels[position - 1],
        pixels[position - width],
        pixels[position - width - 1],
    )
}

#[inline(always)]
fn average(left: u32, right: u32) -> u32 {
    (((left ^ right) & 0xfefe_fefe) >> 1) + (left & right)
}

#[inline(always)]
fn prediction(mode: u8, left: u32, top: u32, corner: u32) -> u32 {
    predict_pixel(mode, left, top, corner, 0)
}

pub(super) fn predict_pixel(mode: u8, left: u32, top: u32, corner: u32, top_right: u32) -> u32 {
    match mode {
        0 => BLACK,
        1 => left,
        2 => top,
        3 => top_right,
        4 => corner,
        5 => average(average(left, top_right), top),
        6 => average(left, corner),
        7 => average(left, top),
        8 => average(corner, top),
        9 => average(top, top_right),
        10 => average(average(left, corner), average(top, top_right)),
        11 => {
            let corner = corner.to_le_bytes();
            let distance = |pixel: u32| {
                pixel
                    .to_le_bytes()
                    .into_iter()
                    .zip(corner)
                    .map(|(channel, corner)| u32::from(channel.abs_diff(corner)))
                    .sum::<u32>()
            };
            if distance(top) < distance(left) {
                left
            } else {
                top
            }
        }
        12 => {
            let left = left.to_le_bytes();
            let top = top.to_le_bytes();
            let corner = corner.to_le_bytes();
            u32::from_le_bytes(std::array::from_fn(|i| {
                (i16::from(left[i]) + i16::from(top[i]) - i16::from(corner[i])).clamp(0, 255) as u8
            }))
        }
        13 => {
            let mean = average(left, top).to_le_bytes();
            let corner = corner.to_le_bytes();
            u32::from_le_bytes(std::array::from_fn(|i| {
                let mean = i16::from(mean[i]);
                (mean + (mean - i16::from(corner[i])) / 2).clamp(0, 255) as u8
            }))
        }
        _ => unreachable!(),
    }
}

pub(super) fn predict<const PHOTO: bool, const TILE: usize>(
    pixels: &[u32],
    width: usize,
    height: usize,
) -> (Vec<u32>, Vec<u32>) {
    predict_inner::<PHOTO, TILE, false>(pixels, width, height)
}

pub(super) fn predict_uniform(pixels: &[u32], width: usize, mode: u8) -> Vec<u32> {
    let mut residuals = Vec::with_capacity(pixels.len());
    let mut rows = pixels.chunks_exact(width);
    if let Some(first_row) = rows.next() {
        residuals.push(subtract(first_row[0], BLACK));
        for x in 1..width {
            residuals.push(subtract(first_row[x], first_row[x - 1]));
        }
    }
    for (prev_row, row) in pixels.chunks_exact(width).zip(rows) {
        residuals.push(subtract(row[0], prev_row[0]));
        let mut left = row[0];
        let mut corner = prev_row[0];
        for x in 1..width {
            let pixel = row[x];
            let top = prev_row[x];
            residuals.push(subtract(pixel, prediction(mode, left, top, corner)));
            left = pixel;
            corner = top;
        }
    }
    residuals
}

// RGB is constant, so the basic predictors only need to compute alpha.
pub(super) fn predict_alpha(pixels: &[u32], width: usize, height: usize) -> (Vec<u32>, Vec<u32>) {
    predict_inner::<false, 32, true>(pixels, width, height)
}

fn predict_inner<const PHOTO: bool, const TILE: usize, const ALPHA_ONLY: bool>(
    pixels: &[u32],
    width: usize,
    height: usize,
) -> (Vec<u32>, Vec<u32>) {
    const MODES: [u8; 6] = [1, 2, 7, 11, 12, 13];
    const BASIC_MODES: [u8; 4] = [1, 2, 7, 12];
    let predictors: &[u8] = if PHOTO { &MODES } else { &BASIC_MODES };
    // A small residual usually needs fewer bits. Weight its approximate
    // code length as well as its magnitude when comparing photo predictors.
    const PHOTO_COSTS: [u8; 256] = {
        let mut costs = [0; 256];
        let mut i = 0;
        while i < costs.len() {
            let magnitude = (i as i8).unsigned_abs() as u32;
            costs[i] = (magnitude + 8 * (magnitude + 1).ilog2()) as u8;
            i += 1;
        }
        costs
    };
    let predict_pixel = |mode, left, top, corner| {
        if ALPHA_ONLY {
            let l = (left >> 24) as i16;
            let t = (top >> 24) as i16;
            let c = (corner >> 24) as i16;
            let a = match mode {
                1 => l,
                2 => t,
                7 => (l + t) / 2,
                12 => (l + t - c).clamp(0, 255),
                _ => unreachable!(),
            };
            (left & 0x00ff_ffff) | (a as u32) << 24
        } else {
            prediction(mode, left, top, corner)
        }
    };
    let columns = width.div_ceil(TILE);
    let mut modes = Vec::with_capacity(columns * height.div_ceil(TILE));
    let mut residuals = vec![0; pixels.len()];
    for y0 in (0..height).step_by(TILE) {
        for x0 in (0..width).step_by(TILE) {
            let y1 = (y0 + TILE).min(height);
            let x1 = (x0 + TILE).min(width);
            let mut costs = [0u32; MODES.len()];
            for y in (y0.max(1)..y1).step_by(2) {
                for x in (x0.max(1)..x1).step_by(2) {
                    let (left, top, corner) = neighbors(pixels, width, x, y);
                    let pixel = pixels[y * width + x];
                    for (&mode, cost) in predictors.iter().zip(&mut costs) {
                        let delta = subtract(pixel, predict_pixel(mode, left, top, corner));
                        *cost += delta
                            .to_le_bytes()
                            .iter()
                            .map(|&v| {
                                if PHOTO {
                                    u32::from(PHOTO_COSTS[v as usize])
                                } else {
                                    u32::from((v as i8).unsigned_abs())
                                }
                            })
                            .sum::<u32>();
                    }
                }
            }
            if PHOTO {
                // A small penalty for changing modes favors a more compact
                // map and avoids changing the residual pattern for a tie.
                let left = (x0 > 0).then(|| (modes[modes.len() - 1] >> 8) as u8);
                let top = (y0 > 0).then(|| (modes[modes.len() - columns] >> 8) as u8);
                let penalty = ((x1 - x0).div_ceil(2) * (y1 - y0).div_ceil(2)) as u32;
                for (&mode, cost) in predictors.iter().zip(&mut costs) {
                    *cost += penalty
                        * (u32::from(left.is_some_and(|left| left != mode))
                            + u32::from(top.is_some_and(|top| top != mode)));
                }
            }
            let mode = predictors[(0..predictors.len()).min_by_key(|&i| costs[i]).unwrap()];
            modes.push(BLACK | (u32::from(mode) << 8));
            for y in y0..y1 {
                for x in x0..x1 {
                    let position = y * width + x;
                    let predictor = match (x, y) {
                        (0, 0) => BLACK,
                        (_, 0) => pixels[position - 1],
                        (0, _) => pixels[position - width],
                        _ => {
                            let (left, top, corner) = neighbors(pixels, width, x, y);
                            predict_pixel(mode, left, top, corner)
                        }
                    };
                    residuals[position] = subtract(pixels[position], predictor);
                }
            }
        }
    }
    (modes, residuals)
}

const SPATIAL_DECAY: [f64; 16] = {
    let mut values = [0.0; 16];
    let mut value = 1.0;
    let mut i = 1;
    while i < 16 {
        values[i] = value;
        value *= 0.6;
        i += 1;
    }
    values
};

/// Bonus weights for small residuals, symmetric around zero.
fn small_weights(weight_zero: f64, scale: f64) -> [f64; 256] {
    let mut weights = [0.0; 256];
    weights[0] = weight_zero;
    for i in 1..16 {
        weights[i] = scale * SPATIAL_DECAY[i];
        weights[256 - i] = weights[i];
    }
    weights
}

#[inline(always)]
fn all_predictions<const OPAQUE: bool>(
    left: u32,
    top: u32,
    corner: u32,
    top_right: u32,
) -> [u32; 14] {
    let avg_lc = average(left, corner);
    let avg_lt = average(left, top);
    let avg_ttr = average(top, top_right);
    let [lb, lg, lr, la] = left.to_le_bytes();
    let [tb, tg, tr, ta] = top.to_le_bytes();
    let [cb, cg, cr, ca] = corner.to_le_bytes();
    let mut dist_top = u32::from(tb.abs_diff(cb))
        + u32::from(tg.abs_diff(cg))
        + u32::from(tr.abs_diff(cr));
    let mut dist_left = u32::from(lb.abs_diff(cb))
        + u32::from(lg.abs_diff(cg))
        + u32::from(lr.abs_diff(cr));
    if !OPAQUE {
        dist_top += u32::from(ta.abs_diff(ca));
        dist_left += u32::from(la.abs_diff(ca));
    }
    let p11 = if dist_top < dist_left { left } else { top };
    let p12_a = if OPAQUE {
        255
    } else {
        (i16::from(la) + i16::from(ta) - i16::from(ca)).clamp(0, 255) as u8
    };
    let p12 = u32::from_le_bytes([
        (i16::from(lb) + i16::from(tb) - i16::from(cb)).clamp(0, 255) as u8,
        (i16::from(lg) + i16::from(tg) - i16::from(cg)).clamp(0, 255) as u8,
        (i16::from(lr) + i16::from(tr) - i16::from(cr)).clamp(0, 255) as u8,
        p12_a,
    ]);
    let [mb, mg, mr, ma] = avg_lt.to_le_bytes();
    let p13_a = if OPAQUE {
        255
    } else {
        (i16::from(ma) + (i16::from(ma) - i16::from(ca)) / 2).clamp(0, 255) as u8
    };
    let p13 = u32::from_le_bytes([
        (i16::from(mb) + (i16::from(mb) - i16::from(cb)) / 2).clamp(0, 255) as u8,
        (i16::from(mg) + (i16::from(mg) - i16::from(cg)) / 2).clamp(0, 255) as u8,
        (i16::from(mr) + (i16::from(mr) - i16::from(cr)) / 2).clamp(0, 255) as u8,
        p13_a,
    ]);
    [
        BLACK,
        left,
        top,
        top_right,
        corner,
        average(average(left, top_right), top),
        avg_lc,
        avg_lt,
        average(corner, top),
        avg_ttr,
        average(avg_lc, avg_ttr),
        p11,
        p12,
        p13,
    ]
}

/// Chooses one of the 14 predictors per tile. Residuals are priced with code
/// lengths from the histogram of the residuals chosen so far, less a bonus for
/// small values. The cheapest few modes are rescored with the tile's own
/// entropy. Without alpha, every alpha residual is zero and is not priced.
fn predict_entropy_inner<const OPAQUE: bool>(
    pixels: &[u32],
    width: usize,
    height: usize,
    tile_bits: u8,
) -> (Vec<u32>, Vec<u32>) {
    match tile_bits {
        3 => predict_entropy_fixed::<OPAQUE, 8, 64>(pixels, width, height),
        4 => predict_entropy_fixed::<OPAQUE, 16, 256>(pixels, width, height),
        5 => predict_entropy_fixed::<OPAQUE, 32, 1024>(pixels, width, height),
        _ => predict_entropy_dynamic::<OPAQUE>(pixels, width, height, tile_bits),
    }
}

fn predict_entropy_fixed<const OPAQUE: bool, const TILE: usize, const AREA: usize>(
    pixels: &[u32],
    width: usize,
    height: usize,
) -> (Vec<u32>, Vec<u32>) {
    const NEIGHBOR_BONUS: f32 = 15.0;
    const RESCORED: usize = 8;
    let channels = if OPAQUE { 3 } else { 4 };
    let columns = width.div_ceil(TILE);
    let rows = height.div_ceil(TILE);
    let bonus = *entropy_bonus_table();
    let slog = crate::slog_f64_table();
    let neg_log = neg_log_table();
    let mut counts = [[0u32; 256]; 4];
    let mut prices = [bonus; 4];
    let mut counts_tile = [[0u32; 256]; 4];
    let mut modes: Vec<u32> = vec![0; columns * rows];
    let mut residuals = vec![0u32; pixels.len()];
    let mut scratch = vec![[0u32; AREA]; 14];

    // Pass 1 builds the global residual histogram; Pass 2 re-optimizes every
    // tile (especially early rows) against the full-image histogram and 4 neighbors.
    for pass in 0..2 {
        if pass == 1 {
            for channel in 0..channels {
                for sym in 0..256 {
                    let c = counts[channel][sym] as usize;
                    let price = if c == 0 {
                        0.0
                    } else if let Some(&v) = neg_log.get(c) {
                        v
                    } else {
                        -(c as f32).log2()
                    };
                    prices[channel][sym] = price + bonus[sym];
                }
            }
        }
        for ty in 0..rows {
            let y0 = ty * TILE;
            let y1 = (y0 + TILE).min(height);
            for tx in 0..columns {
                let x0 = tx * TILE;
                let x1 = (x0 + TILE).min(width);
                let tile_idx = ty * columns + tx;
                if pass == 1 {
                    for y in y0..y1 {
                        for &res in &residuals[y * width + x0..y * width + x1] {
                            let bytes = res.to_le_bytes();
                            for channel in 0..channels {
                                let s = usize::from(bytes[channel]);
                                counts[channel][s] = counts[channel][s].saturating_sub(1);
                            }
                        }
                    }
                }
                let p0 = &prices[0];
                let p1 = &prices[1];
                let p2 = &prices[2];
                let p3 = &prices[3];
                let mut linear = [0f32; 14];
                let mut size = 0usize;

                for y in y0..y1 {
                    let row_off = y * width;
                    let cur_row = &pixels[row_off..row_off + x1];
                    if y == 0 {
                        for x in x0..x1 {
                            let pixel = cur_row[x];
                            let predictor = if x == 0 { BLACK } else { cur_row[x - 1] };
                            let residual = subtract(pixel, predictor);
                            let b = (residual & 0xff) as usize;
                            let g = ((residual >> 8) & 0xff) as usize;
                            let r = ((residual >> 16) & 0xff) as usize;
                            let cost = if OPAQUE {
                                p0[b] + p1[g] + p2[r]
                            } else {
                                p0[b] + p1[g] + p2[r] + p3[(residual >> 24) as usize]
                            };
                            for mode in 0..14 {
                                scratch[mode][size] = residual;
                                linear[mode] += cost;
                            }
                            size += 1;
                        }
                    } else {
                        let prev_off = (y - 1) * width;
                        let mut x_start = x0;
                        if x0 == 0 {
                            let residual = subtract(cur_row[0], pixels[prev_off]);
                            let b = (residual & 0xff) as usize;
                            let g = ((residual >> 8) & 0xff) as usize;
                            let r = ((residual >> 16) & 0xff) as usize;
                            let cost = if OPAQUE {
                                p0[b] + p1[g] + p2[r]
                            } else {
                                p0[b] + p1[g] + p2[r] + p3[(residual >> 24) as usize]
                            };
                            for mode in 0..14 {
                                scratch[mode][size] = residual;
                                linear[mode] += cost;
                            }
                            size += 1;
                            x_start = 1;
                        }
                        if x_start < x1 {
                            // prev_row has length width + 1 so prev_row[x + 1] at x = width - 1
                            // wraps cleanly to pixels[y * width], matching the VP8L spec.
                            let prev_row = &pixels[prev_off..row_off + 1];
                            let mut left = cur_row[x_start - 1];
                            let mut corner = prev_row[x_start - 1];
                            let mut top = prev_row[x_start];
                            for x in x_start..x1 {
                                let pixel = cur_row[x];
                                let top_right = prev_row[x + 1];
                                let predictions =
                                    all_predictions::<OPAQUE>(left, top, corner, top_right);
                                let slot = size & (AREA - 1);
                                for mode in 0..14 {
                                    let residual = subtract(pixel, predictions[mode]);
                                    scratch[mode][slot] = residual;
                                    let b = (residual & 0xff) as usize;
                                    let g = ((residual >> 8) & 0xff) as usize;
                                    let r = ((residual >> 16) & 0xff) as usize;
                                    linear[mode] += if OPAQUE {
                                        p0[b] + p1[g] + p2[r]
                                    } else {
                                        p0[b] + p1[g] + p2[r] + p3[(residual >> 24) as usize]
                                    };
                                }
                                size += 1;
                                left = pixel;
                                corner = top;
                                top = top_right;
                            }
                        }
                    }
                }

                let left_mode = (tx > 0).then(|| (modes[tile_idx - 1] >> 8) as u8);
                let top_mode = (ty > 0).then(|| (modes[tile_idx - columns] >> 8) as u8);
                let right_mode =
                    (pass == 1 && tx + 1 < columns).then(|| (modes[tile_idx + 1] >> 8) as u8);
                let bottom_mode = (pass == 1 && ty + 1 < rows)
                    .then(|| (modes[tile_idx + columns] >> 8) as u8);
                let mut ranked: [(f32, u8); 14] = std::array::from_fn(|mode| {
                    let mode = mode as u8;
                    let mut cost = linear[usize::from(mode)];
                    if left_mode == Some(mode) {
                        cost -= NEIGHBOR_BONUS;
                    }
                    if top_mode == Some(mode) {
                        cost -= NEIGHBOR_BONUS;
                    }
                    if right_mode == Some(mode) {
                        cost -= NEIGHBOR_BONUS * 0.5;
                    }
                    if bottom_mode == Some(mode) {
                        cost -= NEIGHBOR_BONUS * 0.5;
                    }
                    (cost, mode)
                });
                ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut best = (f64::INFINITY, 0u8);
                for &(_, mode) in &ranked[..RESCORED] {
                    let tile_residuals = &scratch[usize::from(mode)][..size];
                    let mut bonus_sum = 0.0f64;
                    for &residual in tile_residuals {
                        let [b, g, r, a] = residual.to_le_bytes();
                        counts_tile[0][usize::from(b)] += 1;
                        counts_tile[1][usize::from(g)] += 1;
                        counts_tile[2][usize::from(r)] += 1;
                        bonus_sum += f64::from(bonus[usize::from(b)])
                            + f64::from(bonus[usize::from(g)])
                            + f64::from(bonus[usize::from(r)]);
                        if !OPAQUE {
                            counts_tile[3][usize::from(a)] += 1;
                            bonus_sum += f64::from(bonus[usize::from(a)]);
                        }
                    }
                    let mut cost = bonus_sum;
                    if left_mode == Some(mode) {
                        cost -= f64::from(NEIGHBOR_BONUS);
                    }
                    if top_mode == Some(mode) {
                        cost -= f64::from(NEIGHBOR_BONUS);
                    }
                    if right_mode == Some(mode) {
                        cost -= f64::from(NEIGHBOR_BONUS) * 0.5;
                    }
                    if bottom_mode == Some(mode) {
                        cost -= f64::from(NEIGHBOR_BONUS) * 0.5;
                    }
                    // Exact marginal Shannon entropy delta: -sum(slog(G + T) - slog(G)).
                    for &residual in tile_residuals {
                        let bytes = residual.to_le_bytes();
                        for channel in 0..channels {
                            let sym = usize::from(bytes[channel]);
                            let count = &mut counts_tile[channel][sym];
                            if *count != 0 {
                                let g = counts[channel][sym];
                                cost -= crate::slog_f64(slog, g + *count)
                                    - crate::slog_f64(slog, g);
                                *count = 0;
                            }
                        }
                    }
                    if cost < best.0 {
                        best = (cost, mode);
                    }
                }
                let mode = best.1;
                modes[tile_idx] = BLACK | (u32::from(mode) << 8);
                let chosen = &scratch[usize::from(mode)][..size];
                let tile_w = x1 - x0;
                let mut offset = 0;
                for y in y0..y1 {
                    let dst = &mut residuals[y * width + x0..y * width + x1];
                    let src = &chosen[offset..offset + tile_w];
                    dst.copy_from_slice(src);
                    offset += tile_w;
                }
                for &residual in chosen {
                    let bytes = residual.to_le_bytes();
                    for channel in 0..channels {
                        let symbol = usize::from(bytes[channel]);
                        let count = &mut counts[channel][symbol];
                        *count += 1;
                        if pass == 0 {
                            let c = *count as usize;
                            let price = if let Some(&v) = neg_log.get(c) {
                                v
                            } else {
                                -(c as f32).log2()
                            };
                            prices[channel][symbol] = price + bonus[symbol];
                        }
                    }
                }
            }
        }
    }
    (modes, residuals)
}

fn predict_entropy_dynamic<const OPAQUE: bool>(
    pixels: &[u32],
    width: usize,
    height: usize,
    tile_bits: u8,
) -> (Vec<u32>, Vec<u32>) {
    const NEIGHBOR_BONUS: f32 = 15.0;
    const RESCORED: usize = 4;
    let channels = if OPAQUE { 3 } else { 4 };
    let tile = 1usize << tile_bits;
    let area = tile * tile;
    let columns = width.div_ceil(tile);
    let rows = height.div_ceil(tile);
    let bonus = *entropy_bonus_table();
    let slog_small = slog_f32_table();
    let neg_log = neg_log_table();
    let mut counts = [[0u32; 256]; 4];
    let mut prices = [bonus; 4];
    let mut counts_tile = [[0u32; 256]; 4];
    let mut modes: Vec<u32> = Vec::with_capacity(columns * rows);
    let mut residuals = vec![0u32; pixels.len()];
    let mut scratch = vec![0u32; 14 * area];
    for ty in 0..rows {
        for tx in 0..columns {
            let (x0, y0) = (tx * tile, ty * tile);
            let (x1, y1) = ((x0 + tile).min(width), (y0 + tile).min(height));
            let price = |residual: u32| {
                let [b, g, r, a] = residual.to_le_bytes();
                let rgb = prices[0][usize::from(b)]
                    + prices[1][usize::from(g)]
                    + prices[2][usize::from(r)];
                if OPAQUE {
                    rgb
                } else {
                    rgb + prices[3][usize::from(a)]
                }
            };
            let mut linear = [0f32; 14];
            let mut size = 0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let position = y * width + x;
                    let pixel = pixels[position];
                    if x == 0 || y == 0 {
                        let predictor = match (x, y) {
                            (0, 0) => BLACK,
                            (_, 0) => pixels[position - 1],
                            _ => pixels[position - width],
                        };
                        let residual = subtract(pixel, predictor);
                        let cost = price(residual);
                        for (mode, linear) in linear.iter_mut().enumerate() {
                            scratch[mode * area + size] = residual;
                            *linear += cost;
                        }
                    } else {
                        let predictions = all_predictions::<OPAQUE>(
                            pixels[position - 1],
                            pixels[position - width],
                            pixels[position - width - 1],
                            pixels[position - width + 1],
                        );
                        for (mode, (prediction, linear)) in
                            predictions.into_iter().zip(&mut linear).enumerate()
                        {
                            let residual = subtract(pixel, prediction);
                            scratch[mode * area + size] = residual;
                            *linear += price(residual);
                        }
                    }
                    size += 1;
                }
            }
            let left_mode = (tx > 0).then(|| (modes[modes.len() - 1] >> 8) as u8);
            let top_mode = (ty > 0).then(|| (modes[modes.len() - columns] >> 8) as u8);
            let mut ranked: [(f32, u8); 14] = std::array::from_fn(|mode| {
                let mode = mode as u8;
                let mut cost = linear[usize::from(mode)];
                if left_mode == Some(mode) {
                    cost -= NEIGHBOR_BONUS;
                }
                if top_mode == Some(mode) {
                    cost -= NEIGHBOR_BONUS;
                }
                (cost, mode)
            });
            ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut best = (f32::INFINITY, 0u8);
            for &(mut cost, mode) in &ranked[..RESCORED] {
                let tile_residuals = &scratch[usize::from(mode) * area..][..size];
                for &residual in tile_residuals {
                    let bytes = residual.to_le_bytes();
                    for channel in 0..channels {
                        counts_tile[channel][usize::from(bytes[channel])] += 1;
                    }
                }
                for &residual in tile_residuals {
                    let bytes = residual.to_le_bytes();
                    for channel in 0..channels {
                        let count = &mut counts_tile[channel][usize::from(bytes[channel])];
                        if *count != 0 {
                            let c = *count as usize;
                            cost -= slog_small
                                .get(c)
                                .copied()
                                .unwrap_or_else(|| c as f32 * (c as f32).log2());
                            *count = 0;
                        }
                    }
                }
                if cost < best.0 {
                    best = (cost, mode);
                }
            }
            let mode = best.1;
            modes.push(BLACK | (u32::from(mode) << 8));
            let mut chosen = scratch[usize::from(mode) * area..][..size].iter();
            for y in y0..y1 {
                for x in x0..x1 {
                    let residual = *chosen.next().unwrap();
                    residuals[y * width + x] = residual;
                    let bytes = residual.to_le_bytes();
                    for channel in 0..channels {
                        let symbol = usize::from(bytes[channel]);
                        let count = &mut counts[channel][symbol];
                        *count += 1;
                        let price = neg_log
                            .get(*count as usize)
                            .copied()
                            .unwrap_or_else(|| -(*count as f32).log2());
                        prices[channel][symbol] = price + bonus[symbol];
                    }
                }
            }
        }
    }
    (modes, residuals)
}
pub(super) fn predict_entropy(
    pixels: &[u32],
    width: usize,
    height: usize,
    tile_bits: u8,
    alpha: bool,
) -> (Vec<u32>, Vec<u32>) {
    if alpha {
        predict_entropy_inner::<false>(pixels, width, height, tile_bits)
    } else {
        predict_entropy_inner::<true>(pixels, width, height, tile_bits)
    }
}

/// Approximate literal cost of a residual image: Shannon entropy of the
/// channels over pixels that a short backward reference would not cover.
pub(super) fn literal_estimate(residuals: &[u32], width: usize) -> f64 {
    let mut counts = [[0u32; 256]; 4];
    let mut total = 0u32;
    for (index, &pixel) in residuals.iter().enumerate() {
        if index >= 2 && pixel == residuals[index - 1] && pixel == residuals[index - 2] {
            continue;
        }
        if index >= width + 2
            && residuals[index - 2] == residuals[index - width - 2]
            && residuals[index - 1] == residuals[index - width - 1]
            && pixel == residuals[index - width]
        {
            continue;
        }
        total += 1;
        let [b, g, r, a] = pixel.to_le_bytes();
        counts[0][usize::from(b)] += 1;
        counts[1][usize::from(g)] += 1;
        counts[2][usize::from(r)] += 1;
        counts[3][usize::from(a)] += 1;
    }
    let slog = crate::slog_f64_table();
    let total_slog = crate::slog_f64(slog, total);
    counts
        .iter()
        .map(|channel| {
            total_slog
                - channel
                    .iter()
                    .filter(|&&c| c != 0)
                    .map(|&c| crate::slog_f64(slog, c))
                    .sum::<f64>()
        })
        .sum::<f64>()
        / 8.0
}

#[inline(always)]
fn color_delta(coefficient: i8, channel: u8) -> u8 {
    ((i16::from(coefficient) * i16::from(channel as i8)) >> 5) as u8
}

/// VP8L Cross-Color Transform (Transform Type 1, RFC 9649 section 3.3).
/// Per tile, optimizes `(green_to_red, green_to_blue, red_to_blue)` in `-128..=127`
/// to minimize the marginal Shannon entropy of the transformed red and blue channels.
pub(super) fn cross_color(
    pixels: &[u32],
    width: usize,
    height: usize,
    tile_bits: u8,
) -> (Vec<u32>, Vec<u32>) {
    const NEIGHBOR_BONUS_R: f64 = 10.0;
    const NEIGHBOR_BONUS_B: f64 = 14.0;
    const ZERO_BONUS_R: f64 = 3.0;
    const ZERO_BONUS_B: f64 = 4.0;

    let tile = 1usize << tile_bits;
    let columns = width.div_ceil(tile);
    let rows = height.div_ceil(tile);
    let slog = crate::slog_f64_table();
    let bonus = *entropy_bonus_table();

    let mut acc_r = [0u32; 256];
    let mut acc_b = [0u32; 256];
    let mut tile_hist = [0u32; 256];
    let mut touched = Vec::with_capacity(256);
    let mut tile_bgr = Vec::with_capacity(tile * tile);
    let mut modes: Vec<u32> = Vec::with_capacity(columns * rows);
    let mut transformed = vec![0u32; pixels.len()];

    let eval_red = |tile_bgr: &[(u8, u8, u8)],
                    g2r: i8,
                    acc_r: &[u32; 256],
                    left_g2r: Option<i8>,
                    top_g2r: Option<i8>,
                    tile_hist: &mut [u32; 256],
                    touched: &mut Vec<u8>|
     -> f64 {
        touched.clear();
        let mut bonus_sum = 0.0f64;
        for &(_, g, r) in tile_bgr {
            let nr = r.wrapping_sub(color_delta(g2r, g));
            let c = &mut tile_hist[usize::from(nr)];
            if *c == 0 {
                touched.push(nr);
            }
            *c += 1;
            bonus_sum += f64::from(bonus[usize::from(nr)]);
        }
        let mut cost = bonus_sum;
        for &sym in touched.iter() {
            let idx = usize::from(sym);
            let t = tile_hist[idx];
            tile_hist[idx] = 0;
            let g = acc_r[idx];
            cost -= crate::slog_f64(slog, g + t) - crate::slog_f64(slog, g);
        }
        if g2r == 0 {
            cost -= ZERO_BONUS_R;
        }
        if left_g2r == Some(g2r) {
            cost -= NEIGHBOR_BONUS_R;
        }
        if top_g2r == Some(g2r) {
            cost -= NEIGHBOR_BONUS_R;
        }
        cost
    };

    let eval_blue = |tile_bgr: &[(u8, u8, u8)],
                     g2b: i8,
                     r2b: i8,
                     acc_b: &[u32; 256],
                     left_b: Option<(i8, i8)>,
                     top_b: Option<(i8, i8)>,
                     tile_hist: &mut [u32; 256],
                     touched: &mut Vec<u8>|
     -> f64 {
        touched.clear();
        let mut bonus_sum = 0.0f64;
        for &(b, g, r) in tile_bgr {
            let nb = b
                .wrapping_sub(color_delta(g2b, g))
                .wrapping_sub(color_delta(r2b, r));
            let c = &mut tile_hist[usize::from(nb)];
            if *c == 0 {
                touched.push(nb);
            }
            *c += 1;
            bonus_sum += f64::from(bonus[usize::from(nb)]);
        }
        let mut cost = bonus_sum;
        for &sym in touched.iter() {
            let idx = usize::from(sym);
            let t = tile_hist[idx];
            tile_hist[idx] = 0;
            let g = acc_b[idx];
            cost -= crate::slog_f64(slog, g + t) - crate::slog_f64(slog, g);
        }
        if g2b == 0 && r2b == 0 {
            cost -= ZERO_BONUS_B;
        }
        if left_b == Some((g2b, r2b)) {
            cost -= NEIGHBOR_BONUS_B;
        }
        if top_b == Some((g2b, r2b)) {
            cost -= NEIGHBOR_BONUS_B;
        }
        cost
    };

    // Pass 1 builds the global transformed histogram; Pass 2 re-optimizes every
    // tile (especially top rows) against the full-image histogram.
    for pass in 0..2 {
        modes.clear();
        let global_r = acc_r;
        let global_b = acc_b;
        let mut cur_r = if pass == 0 { [0u32; 256] } else { global_r };
        let mut cur_b = if pass == 0 { [0u32; 256] } else { global_b };
        let mut next_r = [0u32; 256];
        let mut next_b = [0u32; 256];

        for ty in 0..rows {
            let y0 = ty * tile;
            let y1 = (y0 + tile).min(height);
            for tx in 0..columns {
                let x0 = tx * tile;
                let x1 = (x0 + tile).min(width);
                tile_bgr.clear();
                for y in y0..y1 {
                    let row = &pixels[y * width + x0..y * width + x1];
                    for &pixel in row {
                        let [b, g, r, _] = pixel.to_le_bytes();
                        tile_bgr.push((b, g, r));
                    }
                }
                if pass == 1 {
                    // Remove this tile's pass-0 contribution before rescoring.
                    for y in y0..y1 {
                        let row = &transformed[y * width + x0..y * width + x1];
                        for &pixel in row {
                            let [nb, _, nr, _] = pixel.to_le_bytes();
                            cur_r[usize::from(nr)] = cur_r[usize::from(nr)].saturating_sub(1);
                            cur_b[usize::from(nb)] = cur_b[usize::from(nb)].saturating_sub(1);
                        }
                    }
                }
                let left_mode = (tx > 0).then(|| modes[modes.len() - 1].to_le_bytes());
                let top_mode = (ty > 0).then(|| modes[modes.len() - columns].to_le_bytes());
                let left_g2r = left_mode.map(|m| m[0] as i8);
                let top_g2r = top_mode.map(|m| m[0] as i8);
                let left_b = left_mode.map(|m| (m[1] as i8, m[2] as i8));
                let top_b = top_mode.map(|m| (m[1] as i8, m[2] as i8));

                // 1. Optimize green_to_red (affects red only).
                let mut best_g2r = 0i8;
                let mut best_r_cost = eval_red(
                    &tile_bgr,
                    0,
                    &cur_r,
                    left_g2r,
                    top_g2r,
                    &mut tile_hist,
                    &mut touched,
                );
                let mut try_g2r = |cand: i32, best_g2r: &mut i8, best_cost: &mut f64| {
                    let c = cand.clamp(-128, 127) as i8;
                    if c == *best_g2r {
                        return;
                    }
                    let cost = eval_red(
                        &tile_bgr,
                        c,
                        &cur_r,
                        left_g2r,
                        top_g2r,
                        &mut tile_hist,
                        &mut touched,
                    );
                    if cost < *best_cost {
                        *best_cost = cost;
                        *best_g2r = c;
                    }
                };
                for &seed in &[32i32, -32, 16, -16, 48, -48, 64, -64, 96, -96] {
                    try_g2r(seed, &mut best_g2r, &mut best_r_cost);
                }
                if let Some(l) = left_g2r {
                    try_g2r(i32::from(l), &mut best_g2r, &mut best_r_cost);
                }
                if let Some(t) = top_g2r {
                    try_g2r(i32::from(t), &mut best_g2r, &mut best_r_cost);
                }
                for step in [8i32, 4, 2, 1] {
                    let center = i32::from(best_g2r);
                    try_g2r(center - step, &mut best_g2r, &mut best_r_cost);
                    try_g2r(center + step, &mut best_g2r, &mut best_r_cost);
                }

                // 2. Optimize (green_to_blue, red_to_blue) jointly (affects blue only).
                let mut best_g2b = 0i8;
                let mut best_r2b = 0i8;
                let mut best_b_cost = eval_blue(
                    &tile_bgr,
                    0,
                    0,
                    &cur_b,
                    left_b,
                    top_b,
                    &mut tile_hist,
                    &mut touched,
                );
                let mut try_b =
                    |cg: i32, cr: i32, best_g: &mut i8, best_r: &mut i8, best_cost: &mut f64| {
                        let g = cg.clamp(-128, 127) as i8;
                        let r = cr.clamp(-128, 127) as i8;
                        if g == *best_g && r == *best_r {
                            return;
                        }
                        let cost = eval_blue(
                            &tile_bgr,
                            g,
                            r,
                            &cur_b,
                            left_b,
                            top_b,
                            &mut tile_hist,
                            &mut touched,
                        );
                        if cost < *best_cost {
                            *best_cost = cost;
                            *best_g = g;
                            *best_r = r;
                        }
                    };
                for &g_seed in &[-64i32, -32, 0, 32, 64] {
                    for &r_seed in &[-64i32, -32, 0, 32, 64] {
                        try_b(g_seed, r_seed, &mut best_g2b, &mut best_r2b, &mut best_b_cost);
                    }
                }
                if let Some((lg, lr)) = left_b {
                    try_b(
                        i32::from(lg),
                        i32::from(lr),
                        &mut best_g2b,
                        &mut best_r2b,
                        &mut best_b_cost,
                    );
                }
                if let Some((tg, tr)) = top_b {
                    try_b(
                        i32::from(tg),
                        i32::from(tr),
                        &mut best_g2b,
                        &mut best_r2b,
                        &mut best_b_cost,
                    );
                }
                for step in [16i32, 8, 4, 2, 1] {
                    let cg = i32::from(best_g2b);
                    let cr = i32::from(best_r2b);
                    for dg in [-step, 0, step] {
                        for dr in [-step, 0, step] {
                            if dg != 0 || dr != 0 {
                                try_b(
                                    cg + dg,
                                    cr + dr,
                                    &mut best_g2b,
                                    &mut best_r2b,
                                    &mut best_b_cost,
                                );
                            }
                        }
                    }
                }

                modes.push(u32::from_le_bytes([
                    best_g2r as u8,
                    best_g2b as u8,
                    best_r2b as u8,
                    255,
                ]));
                for y in y0..y1 {
                    let row_off = y * width;
                    for x in x0..x1 {
                        let pixel = pixels[row_off + x];
                        let [b, g, r, a] = pixel.to_le_bytes();
                        let nr = r.wrapping_sub(color_delta(best_g2r, g));
                        let nb = b
                            .wrapping_sub(color_delta(best_g2b, g))
                            .wrapping_sub(color_delta(best_r2b, r));
                        cur_r[usize::from(nr)] += 1;
                        cur_b[usize::from(nb)] += 1;
                        next_r[usize::from(nr)] += 1;
                        next_b[usize::from(nb)] += 1;
                        transformed[row_off + x] = u32::from_le_bytes([nb, g, nr, a]);
                    }
                }
            }
        }
        acc_r = next_r;
        acc_b = next_b;
    }

    (modes, transformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_subtract_matches_bytewise_wrapping_sub() {
        let mut state = 0xdead_beefu32;
        for _ in 0..10_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let a = state;
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let b = state;
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            let expected = u32::from_le_bytes(std::array::from_fn(|i| ab[i].wrapping_sub(bb[i])));
            assert_eq!(subtract(a, b), expected);
        }
        for &a in &[0u32, 0x8080_8080, 0x7f7f_7f7f, 0xffff_ffff, 0x0100_ff80] {
            for &b in &[0u32, 0x8080_8080, 0x7f7f_7f7f, 0xffff_ffff, 0x0100_ff80] {
                let ab = a.to_le_bytes();
                let bb = b.to_le_bytes();
                let expected =
                    u32::from_le_bytes(std::array::from_fn(|i| ab[i].wrapping_sub(bb[i])));
                assert_eq!(subtract(a, b), expected);
            }
        }
    }

    #[test]
    fn cross_color_roundtrips_bit_exact() {
        let (width, height) = (73, 59);
        let mut pixels = Vec::with_capacity(width * height);
        let mut state = 0x1357_9bdfu32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let g = ((x * 3 + y * 2) as i32 + ((state >> 26) as i32 - 32)) as u8;
                let r = g.wrapping_mul(2).wrapping_add(((state >> 18) & 7) as u8);
                let b = g
                    .wrapping_add(r >> 1)
                    .wrapping_add(((state >> 10) & 15) as u8);
                let a = if (x + y) % 5 == 0 { 200 } else { 255 };
                pixels.push(u32::from_le_bytes([b, g, r, a]));
            }
        }
        for tile_bits in [4u8, 5u8] {
            let (modes, transformed) = cross_color(&pixels, width, height, tile_bits);
            let cols = width.div_ceil(1usize << tile_bits);
            for (idx, (&orig, &enc)) in pixels.iter().zip(&transformed).enumerate() {
                let (x, y) = (idx % width, idx / width);
                let [g2r, g2b, r2b, a_tile] =
                    modes[(y >> tile_bits) * cols + (x >> tile_bits)].to_le_bytes();
                assert_eq!(a_tile, 255);
                let [b, g, r, a] = enc.to_le_bytes();
                let red = r.wrapping_add(color_delta(g2r as i8, g));
                let blue = b
                    .wrapping_add(color_delta(g2b as i8, g))
                    .wrapping_add(color_delta(r2b as i8, red));
                let restored = u32::from_le_bytes([blue, g, red, a]);
                assert_eq!(restored, orig, "mismatch at ({x},{y}) tile_bits={tile_bits}");
            }
        }
    }
}
