use super::{
    BitWriter, ColorCache, Groups, ImageKind, ImageStream, NO_HIT, Token, candidate, channels,
    frequencies_for_groups, prefix, tile_positions, write_image,
};

const MAX_GROUPS: usize = 48;
const ITERATIONS: usize = 10;
const NEW_SYMBOL_BITS: f32 = 6.0;
/// Bits charged per neighbor (left, top) with a different group.
const NEIGHBOR_PENALTY: f32 = 4.0;
const COLD_TILE_BITS: [u8; 4] = [3, 4, 5, 6];
/// Images at most this large get extra clustering passes.
pub(super) const SMALL_PIXELS: usize = 512 * 1024;

/// Symbols of one token in a flat alphabet: green (with cache), red, blue,
/// alpha, distance.
fn token_symbols(token: Token, hit: u16, green: usize, out: &mut Vec<u32>) {
    match token {
        Token::Literal(pixel) => {
            if hit != NO_HIT {
                out.push((280 + usize::from(hit)) as u32);
            } else {
                let [g, r, b, a] = channels(pixel);
                out.push(g as u32);
                out.push((green + r) as u32);
                out.push((green + 256 + b) as u32);
                out.push((green + 512 + a) as u32);
            }
        }
        Token::Copy { length, distance } => {
            let (length, _, _) = prefix(u32::from(length));
            let (distance, _, _) = prefix(distance);
            out.push((256 + length) as u32);
            out.push((green + 768 + distance) as u32);
        }
    }
}

fn has_copy(tile: &[(u32, u32)]) -> bool {
    tile.iter().any(|&(symbol, _)| (256..280).contains(&symbol))
}

/// Sparse per-tile histograms.
fn tile_histograms(
    tokens: &[Token],
    cache: Option<&ColorCache>,
    width: usize,
    tile_bits: u8,
    tiles: usize,
    green: usize,
) -> Vec<Vec<(u32, u32)>> {
    let alphabet = green + 808;
    let columns = width.div_ceil(1 << tile_bits);
    // Tokens arrive in raster order, so one row of tiles is complete before
    // the next starts.
    let mut dense = vec![0u32; columns * alphabet];
    let mut touched: Vec<Vec<u32>> = vec![Vec::new(); columns];
    let mut histograms = vec![Vec::new(); tiles];
    let mut row = 0;
    let mut symbols = Vec::with_capacity(4);
    let mut flush = |row: usize, dense: &mut [u32], touched: &mut [Vec<u32>]| {
        for (column, touched) in touched.iter_mut().enumerate() {
            let histogram = &mut histograms[row * columns + column];
            for &symbol in touched.iter() {
                let count = &mut dense[column * alphabet + symbol as usize];
                histogram.push((symbol, *count));
                *count = 0;
            }
            touched.clear();
        }
    };
    for (index, (&token, tile)) in tokens
        .iter()
        .zip(tile_positions(tokens, width, tile_bits))
        .enumerate()
    {
        let tile_row = tile / columns;
        if tile_row != row {
            flush(row, &mut dense, &mut touched);
            row = tile_row;
        }
        let column = tile % columns;
        symbols.clear();
        let hit = cache.map_or(NO_HIT, |cache| cache.hits[index]);
        token_symbols(token, hit, green, &mut symbols);
        for &symbol in &symbols {
            let count = &mut dense[column * alphabet + symbol as usize];
            if *count == 0 {
                touched[column].push(symbol);
            }
            *count += 1;
        }
    }
    flush(row, &mut dense, &mut touched);
    histograms
}

fn histogram_cost(counts: &[u32], green: usize, slog: &[f64], sym_overhead: f64) -> f64 {
    let ranges = [
        0..green,
        green..green + 256,
        green + 256..green + 512,
        green + 512..green + 768,
        green + 768..green + 808,
    ];
    let mut bits = 0.0;
    for range in ranges {
        let (mut total, mut used, mut symbols) = (0u32, 0u32, 0.0f64);
        for &count in &counts[range] {
            if count != 0 {
                total += count;
                used += 1;
                symbols += crate::slog_f64(slog, count);
            }
        }
        if total != 0 {
            bits += if used > 1 {
                crate::slog_f64(slog, total) - symbols + 20.0 + sym_overhead * f64::from(used)
            } else {
                12.0
            };
        }
    }
    bits
}

fn histogram_pair_cost(
    a: &[u32],
    b: &[u32],
    green: usize,
    slog: &[f64],
    sym_overhead: f64,
) -> f64 {
    let ranges = [
        0..green,
        green..green + 256,
        green + 256..green + 512,
        green + 512..green + 768,
        green + 768..green + 808,
    ];
    let mut bits = 0.0;
    for range in ranges {
        let (mut total, mut used, mut symbols) = (0u32, 0u32, 0.0f64);
        for (&ca, &cb) in a[range.clone()].iter().zip(&b[range]) {
            let count = ca + cb;
            if count != 0 {
                total += count;
                used += 1;
                symbols += crate::slog_f64(slog, count);
            }
        }
        if total != 0 {
            bits += if used > 1 {
                crate::slog_f64(slog, total) - symbols + 20.0 + sym_overhead * f64::from(used)
            } else {
                12.0
            };
        }
    }
    bits
}

fn seed_labels(
    tiles: &[Vec<(u32, u32)>],
    alphabet: usize,
    green: usize,
    initial_groups: usize,
    split: bool,
) -> (Vec<u8>, usize) {
    // Seed groups by bits per symbol under a single code.
    let log2 = crate::log2_f32_table();
    let mut counts = vec![0u32; alphabet];
    for tile in tiles {
        for &(symbol, count) in tile {
            counts[symbol as usize] += count;
        }
    }
    let mut single_prices = vec![0f32; alphabet];
    let ranges = [
        0..green,
        green..green + 256,
        green + 256..green + 512,
        green + 512..green + 768,
        green + 768..green + 808,
    ];
    for range in ranges {
        let total: u32 = counts[range.clone()].iter().sum();
        let log_total = crate::log2_f32(log2, total + 1);
        let new_price = log_total + NEW_SYMBOL_BITS;
        for (dst, &count) in single_prices[range.clone()]
            .iter_mut()
            .zip(&counts[range])
        {
            *dst = if count == 0 {
                new_price
            } else {
                log_total - crate::log2_f32(log2, count)
            };
        }
    }
    let mut order: Vec<(f32, usize)> = tiles
        .iter()
        .enumerate()
        .map(|(index, tile)| {
            let (mut bits, mut symbols) = (0.0f32, 0u32);
            for &(symbol, count) in tile {
                bits += count as f32 * single_prices[symbol as usize];
                symbols += count;
            }
            (
                if symbols == 0 {
                    0.0
                } else {
                    bits / symbols as f32
                },
                index,
            )
        })
        .collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let groups = initial_groups.min(tiles.len()).max(1);
    let mut labels = vec![0u8; tiles.len()];
    let split = split && groups >= 2;
    let copy_tiles = order.iter().filter(|&&(_, i)| has_copy(&tiles[i])).count();
    if split && copy_tiles > 0 && copy_tiles < tiles.len() {
        let half = groups / 2;
        let (mut plain_rank, mut copy_rank) = (0, 0);
        let plain_tiles = tiles.len() - copy_tiles;
        for &(_, index) in &order {
            if has_copy(&tiles[index]) {
                labels[index] = (half + copy_rank * (groups - half) / copy_tiles) as u8;
                copy_rank += 1;
            } else {
                labels[index] = (plain_rank * half / plain_tiles) as u8;
                plain_rank += 1;
            }
        }
    } else {
        for (rank, &(_, index)) in order.iter().enumerate() {
            labels[index] = (rank * groups / tiles.len()) as u8;
        }
    }
    (labels, groups)
}

/// Farthest-point seeding over compact per-tile channel/token feature vectors
/// so tiles with distinct color or copy distributions start in separate clusters.
fn seed_diverse(
    tiles: &[Vec<(u32, u32)>],
    green: usize,
    initial_groups: usize,
) -> (Vec<u8>, usize) {
    const FEAT: usize = 10;
    let groups = initial_groups.min(tiles.len()).max(1);
    if groups <= 1 {
        return (vec![0u8; tiles.len()], 1);
    }
    let features: Vec<[f32; FEAT]> = tiles
        .iter()
        .map(|tile| {
            let mut f = [0.0f32; FEAT];
            let mut total = 0.0f32;
            for &(symbol, count) in tile {
                let c = count as f32;
                total += c;
                let s = symbol as usize;
                if s < 256 {
                    let m = (s as u8 as i8).unsigned_abs();
                    f[if m == 0 { 0 } else if m <= 4 { 1 } else { 2 }] += c;
                } else if s < 280 {
                    f[3] += c;
                } else if s < green {
                    f[4] += c;
                } else if s < green + 256 {
                    let m = ((s - green) as u8 as i8).unsigned_abs();
                    f[if m <= 2 { 5 } else { 6 }] += c;
                } else if s < green + 512 {
                    let m = ((s - green - 256) as u8 as i8).unsigned_abs();
                    f[if m <= 2 { 7 } else { 8 }] += c;
                } else {
                    f[9] += c;
                }
            }
            if total > 0.0 {
                let inv = 1.0 / total;
                for v in &mut f {
                    *v *= inv;
                }
            }
            f
        })
        .collect();

    let dist = |a: &[f32; FEAT], b: &[f32; FEAT]| -> f32 {
        let mut s = 0.0f32;
        for i in 0..FEAT {
            let d = a[i] - b[i];
            s += d * d;
        }
        s
    };

    let mut centers = Vec::with_capacity(groups);
    let mut min_dist = vec![f32::INFINITY; tiles.len()];
    let mut labels = vec![0u8; tiles.len()];
    let mut next_center = 0usize;
    for g in 0..groups {
        centers.push(features[next_center]);
        let mut farthest = 0usize;
        let mut farthest_d = -1.0f32;
        for (i, feat) in features.iter().enumerate() {
            let d = dist(feat, &centers[g]);
            if d < min_dist[i] {
                min_dist[i] = d;
                labels[i] = g as u8;
            }
            if min_dist[i] > farthest_d {
                farthest_d = min_dist[i];
                farthest = i;
            }
        }
        next_center = farthest;
        if farthest_d <= 1e-6 {
            return (labels, g + 1);
        }
    }
    (labels, groups)
}

fn assign_pass<const G: usize>(
    tiles: &[Vec<(u32, u32)>],
    columns: usize,
    table: &[[f32; MAX_GROUPS]],
    labels: &mut [u8],
    groups: usize,
) -> bool {
    let mut changed = false;
    let mut col = 0;
    for index in 0..tiles.len() {
        let mut costs = [0f32; G];
        for &(symbol, count) in &tiles[index] {
            let count = count as f32;
            let row = &table[symbol as usize];
            for g in 0..G {
                costs[g] += count * row[g];
            }
        }
        if col != 0 {
            costs[usize::from(labels[index - 1])] -= NEIGHBOR_PENALTY;
        }
        if col + 1 < columns && index + 1 < tiles.len() {
            costs[usize::from(labels[index + 1])] -= NEIGHBOR_PENALTY * 0.5;
        }
        if index >= columns {
            costs[usize::from(labels[index - columns])] -= NEIGHBOR_PENALTY;
        }
        if index + columns < tiles.len() {
            costs[usize::from(labels[index + columns])] -= NEIGHBOR_PENALTY * 0.5;
        }
        let mut best_cost = f32::INFINITY;
        let mut best_group = labels[index];
        for (group, &cost) in costs[..groups].iter().enumerate() {
            if cost < best_cost {
                best_cost = cost;
                best_group = group as u8;
            }
        }
        changed |= best_group != labels[index];
        labels[index] = best_group;
        col += 1;
        if col == columns {
            col = 0;
        }
    }
    changed
}

fn cluster_tiles(
    tiles: &[Vec<(u32, u32)>],
    columns: usize,
    alphabet: usize,
    green: usize,
    mut labels: Vec<u8>,
    mut groups: usize,
    sym_overhead: f64,
) -> Vec<u8> {
    if groups <= 1 {
        return labels;
    }
    let log2 = crate::log2_f32_table();
    let slog = crate::slog_f64_table();
    let mut flat_counts = vec![0u32; MAX_GROUPS * alphabet];
    let mut table = vec![[0f32; MAX_GROUPS]; alphabet];
    let ranges = [
        0..green,
        green..green + 256,
        green + 256..green + 512,
        green + 512..green + 768,
        green + 768..green + 808,
    ];
    let mut counts_up_to_date = false;

    for _ in 0..ITERATIONS {
        if groups <= 1 {
            return labels;
        }
        flat_counts[..groups * alphabet].fill(0);
        for (tile, &label) in tiles.iter().zip(&labels) {
            let base = usize::from(label) * alphabet;
            let dst = &mut flat_counts[base..base + alphabet];
            for &(symbol, count) in tile {
                dst[symbol as usize] += count;
            }
        }
        for group in 0..groups {
            let g_counts = &flat_counts[group * alphabet..(group + 1) * alphabet];
            for range in &ranges {
                let total: u32 = g_counts[range.clone()].iter().sum();
                let log_total = crate::log2_f32(log2, total + 1);
                let new_price = log_total + NEW_SYMBOL_BITS;
                for (symbol, &count) in (range.start..range.end).zip(&g_counts[range.clone()]) {
                    table[symbol][group] = if count == 0 {
                        new_price
                    } else {
                        log_total - crate::log2_f32(log2, count)
                    };
                }
            }
        }
        let changed = if groups <= 4 {
            assign_pass::<4>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 8 {
            assign_pass::<8>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 16 {
            assign_pass::<16>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 32 {
            assign_pass::<32>(tiles, columns, &table, &mut labels, groups)
        } else {
            assign_pass::<MAX_GROUPS>(tiles, columns, &table, &mut labels, groups)
        };
        // Drop empty groups.
        let mut used = [false; MAX_GROUPS];
        for &label in &labels {
            used[usize::from(label)] = true;
        }
        let mut remap = [0u8; MAX_GROUPS];
        let mut next = 0u8;
        for group in 0..groups {
            if used[group] {
                remap[group] = next;
                next += 1;
            }
        }
        let dropped = usize::from(next) != groups;
        if dropped {
            for label in &mut labels {
                *label = remap[usize::from(*label)];
            }
            groups = usize::from(next);
        }
        if !changed {
            counts_up_to_date = !dropped;
            break;
        }
    }
    if groups <= 1 {
        return labels;
    }
    // Greedily merge groups while the estimated size shrinks.
    if !counts_up_to_date {
        flat_counts[..groups * alphabet].fill(0);
        for (tile, &label) in tiles.iter().zip(&labels) {
            let base = usize::from(label) * alphabet;
            let dst = &mut flat_counts[base..base + alphabet];
            for &(symbol, count) in tile {
                dst[symbol as usize] += count;
            }
        }
    }
    let mut costs = [0.0f64; MAX_GROUPS];
    for g in 0..groups {
        costs[g] = histogram_cost(
            &flat_counts[g * alphabet..(g + 1) * alphabet],
            green,
            slog,
            sym_overhead,
        );
    }
    let mut deltas = [[f64::INFINITY; MAX_GROUPS]; MAX_GROUPS];
    for a in 0..groups {
        let ca = &flat_counts[a * alphabet..(a + 1) * alphabet];
        for b in a + 1..groups {
            let cb = &flat_counts[b * alphabet..(b + 1) * alphabet];
            deltas[a][b] =
                histogram_pair_cost(ca, cb, green, slog, sym_overhead) - costs[a] - costs[b];
        }
    }
    let mut alive = [true; MAX_GROUPS];
    let mut remap = [0usize; MAX_GROUPS];
    for g in 0..groups {
        remap[g] = g;
    }
    loop {
        let mut best = (0.0, 0, 0);
        for a in 0..groups {
            for b in a + 1..groups {
                let delta = deltas[a][b];
                if delta < best.0 {
                    best = (delta, a, b);
                }
            }
        }
        if best.0 >= 0.0 {
            break;
        }
        let (_, a, b) = best;
        let (left, right) = flat_counts.split_at_mut(b * alphabet);
        let ca = &mut left[a * alphabet..(a + 1) * alphabet];
        let cb = &right[..alphabet];
        for (target, &source) in ca.iter_mut().zip(cb) {
            *target += source;
        }
        costs[a] = histogram_cost(
            &flat_counts[a * alphabet..(a + 1) * alphabet],
            green,
            slog,
            sym_overhead,
        );
        alive[b] = false;
        for id in &mut remap[..groups] {
            if *id == b {
                *id = a;
            }
        }
        let ca = &flat_counts[a * alphabet..(a + 1) * alphabet];
        for i in 0..groups {
            deltas[i.min(b)][i.max(b)] = f64::INFINITY;
            if i != a && alive[i] {
                let ci = &flat_counts[i * alphabet..(i + 1) * alphabet];
                deltas[i.min(a)][i.max(a)] =
                    histogram_pair_cost(ca, ci, green, slog, sym_overhead) - costs[a] - costs[i];
            }
        }
    }
    let mut rank = [0u8; MAX_GROUPS];
    let mut next = 0;
    for group in 0..groups {
        if alive[group] {
            rank[group] = next;
            next += 1;
        }
    }
    for label in &mut labels {
        *label = rank[remap[usize::from(*label)]];
    }
    groups = usize::from(next);
    // Final refinement passes after merging so boundary tiles snap to merged clusters.
    for _ in 0..2 {
        if groups <= 1 {
            break;
        }
        flat_counts[..groups * alphabet].fill(0);
        for (tile, &label) in tiles.iter().zip(&labels) {
            let base = usize::from(label) * alphabet;
            let dst = &mut flat_counts[base..base + alphabet];
            for &(symbol, count) in tile {
                dst[symbol as usize] += count;
            }
        }
        for group in 0..groups {
            let g_counts = &flat_counts[group * alphabet..(group + 1) * alphabet];
            for range in &ranges {
                let total: u32 = g_counts[range.clone()].iter().sum();
                let log_total = crate::log2_f32(log2, total + 1);
                let new_price = log_total + NEW_SYMBOL_BITS;
                for (symbol, &count) in (range.start..range.end).zip(&g_counts[range.clone()]) {
                    table[symbol][group] = if count == 0 {
                        new_price
                    } else {
                        log_total - crate::log2_f32(log2, count)
                    };
                }
            }
        }
        let changed = if groups <= 4 {
            assign_pass::<4>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 8 {
            assign_pass::<8>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 16 {
            assign_pass::<16>(tiles, columns, &table, &mut labels, groups)
        } else if groups <= 32 {
            assign_pass::<32>(tiles, columns, &table, &mut labels, groups)
        } else {
            assign_pass::<MAX_GROUPS>(tiles, columns, &table, &mut labels, groups)
        };
        if !changed {
            break;
        }
        let mut used = [false; MAX_GROUPS];
        for &label in &labels {
            used[usize::from(label)] = true;
        }
        let mut remap = [0u8; MAX_GROUPS];
        let mut next = 0u8;
        for group in 0..groups {
            if used[group] {
                remap[group] = next;
                next += 1;
            }
        }
        if usize::from(next) != groups {
            for label in &mut labels {
                *label = remap[usize::from(*label)];
            }
            groups = usize::from(next);
        }
    }
    labels
}

/// Rebuilds the Huffman group map for fixed tokens by clustering tile
/// histograms. Keeps the smaller stream. A warm start refines the current
/// map at its tile size.
pub(super) fn regroup(
    header: &BitWriter,
    width: usize,
    height: usize,
    stream: ImageStream,
    warm: bool,
) -> ImageStream {
    let green = 280 + stream.cache.as_ref().map_or(0, |cache| 1usize << cache.bits);
    let alphabet = green + 808;
    let bits_list: &[u8] = if warm {
        match &stream.groups {
            Some(groups) => &[groups.tile_bits],
            None => return stream,
        }
    } else {
        &COLD_TILE_BITS
    };
    let mut valid_bits = Vec::new();
    for &tile_bits in bits_list {
        let tile = 1usize << tile_bits;
        let columns = width.div_ceil(tile);
        let tiles = columns * height.div_ceil(tile);
        if !(4..=8192).contains(&tiles) {
            continue;
        }
        valid_bits.push((tile_bits, columns, tiles));
    }
    if valid_bits.is_empty() {
        return stream;
    }

    let tokens = &stream.tokens;
    let cache = stream.cache.as_ref();
    let warm_groups = warm.then_some(stream.groups.as_ref()).flatten();
    let all_trials: Vec<Vec<(super::Candidate, Option<Groups>)>> =
        crate::par_map(valid_bits, |(tile_bits, columns, tiles)| {
            let histograms = tile_histograms(tokens, cache, width, tile_bits, tiles, green);
            let seeds: Vec<(Vec<u8>, usize, f64)> = match warm_groups {
                Some(groups) => {
                    let labels: Vec<u8> = groups
                        .labels
                        .iter()
                        .map(|&label| (label >> 8) as u8)
                        .collect();
                    vec![
                        (labels.clone(), groups.count, 5.0),
                        (labels, groups.count, 9.0),
                    ]
                }
                None => {
                    // Try both moderate (16) and fine (48) initial cluster counts with
                    // calibrated Huffman header overheads, plus diverse feature seeding.
                    let copy_tiles = histograms.iter().filter(|tile| has_copy(tile)).count();
                    let balanced = copy_tiles * 4 >= tiles && (tiles - copy_tiles) * 4 >= tiles;
                    let mut list = Vec::with_capacity(5);
                    let (q16, g16) = seed_labels(&histograms, alphabet, green, 16, balanced);
                    list.push((q16, g16, 9.0));
                    let (q48, g48) =
                        seed_labels(&histograms, alphabet, green, MAX_GROUPS, balanced);
                    list.push((q48.clone(), g48, 5.0));
                    list.push((q48, g48, 9.0));
                    if width * height <= SMALL_PIXELS {
                        let (alt_l, alt_g) =
                            seed_labels(&histograms, alphabet, green, 24, !balanced);
                        list.push((alt_l, alt_g, 6.0));
                    }
                    let (d_labels, d_groups) = seed_diverse(&histograms, green, 32);
                    list.push((d_labels, d_groups, 5.0));
                    list
                }
            };
            crate::par_map(seeds, |(labels, groups, sym_overhead)| {
                let labels = cluster_tiles(
                    &histograms,
                    columns,
                    alphabet,
                    green,
                    labels,
                    groups,
                    sym_overhead,
                );
                let count = usize::from(labels.iter().copied().max().unwrap_or(0)) + 1;
                if count == 1 {
                    let (counts, extra) =
                        frequencies_for_groups(tokens, 1, std::iter::repeat(0), cache);
                    (
                        candidate(header.clone(), &counts, extra, true, None, cache),
                        None,
                    )
                } else {
                    let labels: Vec<u32> = labels
                        .iter()
                        .map(|&id| u32::from_le_bytes([0, id, 0, 255]))
                        .collect();
                    let mut map = BitWriter::default();
                    write_image(&mut map, &labels, columns, ImageKind::Subimage);
                    let mut groups = Groups {
                        map,
                        tile_bits,
                        count,
                        labels,
                        token_groups: Vec::new(),
                    };
                    groups.assign_tokens(tokens, width);
                    let ids = groups.token_groups.iter().copied();
                    let (counts, extra) = frequencies_for_groups(tokens, count, ids, cache);
                    (
                        candidate(header.clone(), &counts, extra, true, Some(&groups), cache),
                        Some(groups),
                    )
                }
            })
        });

    let mut best = stream;
    for trials in all_trials {
        for (trial_candidate, trial_groups) in trials {
            if trial_candidate.total_bits < best.candidate.total_bits {
                best.candidate = trial_candidate;
                best.groups = trial_groups;
            }
        }
    }
    best
}
