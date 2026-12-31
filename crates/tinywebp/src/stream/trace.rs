use super::reparse::rebuild;
use super::{
    ABSENT, BitWriter, ColorCache, Frequencies, ImageStream, NO_HIT, Token, candidate,
    frequencies_with_cache, plane_codes, prefix,
};

const HASH_BITS: u32 = 18;
const LENGTH_BITS: u32 = 12;
const MAX_LENGTH: usize = (1 << LENGTH_BITS) - 1;
// Plane codes add 120 to a distance and must fit the 20-bit step field.
const WINDOW: usize = (1 << 20) - 121;
const CLOSE_WINDOW: usize = 4096;
const PROBES: usize = 256;
const CACHE_CANDIDATES: usize = 4;
const MAX_CACHE_BITS: u8 = 11;
const GOOD_LENGTH: usize = 256;
const SCALE: f64 = 16.0;
const STEP_BITS: u32 = 20;
const STEP_MASK: u32 = (1 << STEP_BITS) - 1;

fn pair_hash(first: u32, second: u32) -> usize {
    let key = second
        .wrapping_mul(0xc6a4_a793)
        .wrapping_add(first.wrapping_mul(0x5bd1_e996));
    (key >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn match_length(pixels: &[u32], earlier: usize, position: usize, limit: usize) -> usize {
    if limit == 0 || pixels[earlier] != pixels[position] {
        return 0;
    }
    1 + super::match_len(
        &pixels[earlier + 1..earlier + limit],
        &pixels[position + 1..position + limit],
    )
}

/// Returns `(longest_overall, longest_close)` packed as `distance << 12 | length`.
fn longest_matches(pixels: &[u32], width: usize) -> (Vec<u32>, Vec<u32>) {
    let size = pixels.len();
    let mut matches = vec![0u32; size];
    let mut close_matches = vec![0u32; size];
    if size < 3 {
        return (matches, close_matches);
    }
    let mut chain = vec![ABSENT; size];
    let mut heads = vec![ABSENT; 1 << HASH_BITS];
    let mut position = 0;
    let mut same = pixels[0] == pixels[1];
    while position < size - 2 {
        let next_same = pixels[position + 1] == pixels[position + 2];
        if same && next_same {
            // Pixels inside a run share every pair hash. Key them by the
            // remaining run length so the chain reaches runs of equal extent.
            let mut length = 1;
            while position + length + 2 < size && pixels[position + length + 2] == pixels[position]
            {
                length += 1;
            }
            if length > MAX_LENGTH {
                position += length - MAX_LENGTH;
                length = MAX_LENGTH;
            }
            while length > 0 {
                let key = pair_hash(pixels[position], length as u32);
                chain[position] = heads[key];
                heads[key] = position as u32;
                position += 1;
                length -= 1;
            }
            same = false;
        } else {
            let key = pair_hash(pixels[position], pixels[position + 1]);
            chain[position] = heads[key];
            heads[key] = position as u32;
            position += 1;
            same = next_same;
        }
    }
    chain[position] = heads[pair_hash(pixels[position], pixels[position + 1])];
    drop(heads);

    let mut base = size - 2;
    while base > 0 {
        let limit = (size - 1 - base).min(MAX_LENGTH);
        let good = limit.min(GOOD_LENGTH);
        let min_position = base.saturating_sub(WINDOW);
        let mut probes = PROBES;
        let (mut best_length, mut best_distance) = (0, 0);
        let (mut close_length, mut close_distance) = (0, 0);
        if base >= width {
            let length = match_length(pixels, base - width, base, limit);
            if length > best_length {
                (best_length, best_distance) = (length, width);
            }
            if width <= CLOSE_WINDOW && length > close_length {
                (close_length, close_distance) = (length, width);
            }
            probes -= 1;
        }
        let length = match_length(pixels, base - 1, base, limit);
        if length > best_length {
            (best_length, best_distance) = (length, 1);
        }
        if length > close_length {
            (close_length, close_distance) = (length, 1);
        }
        probes -= 1;
        let mut prior = if best_length == MAX_LENGTH && best_distance <= CLOSE_WINDOW {
            ABSENT
        } else {
            chain[base]
        };
        let mut best_pixel = pixels[base + best_length];
        let base_pixel = pixels[base];
        loop {
            probes -= 1;
            if probes == 0 || prior == ABSENT || (prior as usize) < min_position {
                break;
            }
            let start = prior as usize;
            prior = chain[start];
            let distance = base - start;
            let is_close = distance <= CLOSE_WINDOW;
            if pixels[start] != base_pixel {
                continue;
            }
            if !is_close && pixels[start + best_length] != best_pixel {
                continue;
            }
            if is_close
                && pixels[start + best_length] != best_pixel
                && pixels[start + close_length] != pixels[base + close_length]
            {
                continue;
            }
            let length = 1 + super::match_len(
                &pixels[start + 1..start + limit],
                &pixels[base + 1..base + limit],
            );
            if is_close && length > close_length {
                (close_length, close_distance) = (length, distance);
            }
            if length > best_length {
                (best_length, best_distance) = (length, distance);
                best_pixel = pixels[base + best_length];
                if best_length >= good && close_length >= good {
                    break;
                }
            }
        }
        // A match that also extends to the left is the best match for the
        // earlier positions as well, one pixel longer each.
        let mut max_base = base;
        loop {
            matches[base] = ((best_distance as u32) << LENGTH_BITS) | best_length as u32;
            if close_length > 0 && close_distance != best_distance {
                close_matches[base] =
                    ((close_distance as u32) << LENGTH_BITS) | close_length as u32;
            }
            base -= 1;
            if best_distance == 0 || base == 0 {
                break;
            }
            if base < best_distance || pixels[base - best_distance] != pixels[base] {
                break;
            }
            if best_length == MAX_LENGTH && best_distance != 1 && base + MAX_LENGTH < max_base {
                break;
            }
            if best_length < MAX_LENGTH {
                best_length += 1;
                max_base = base;
            }
            if close_distance != 0
                && base >= close_distance
                && pixels[base - close_distance] == pixels[base]
            {
                if close_length < MAX_LENGTH {
                    close_length += 1;
                }
            } else {
                close_length = 0;
                close_distance = 0;
            }
        }
    }
    (matches, close_matches)
}

fn bit_costs(counts: &[u32], tree: Option<&super::Tree>) -> Vec<u32> {
    let nonzero = counts.iter().filter(|&&count| count != 0).count();
    if nonzero <= 1 {
        return vec![0; counts.len()];
    }
    let total = counts
        .iter()
        .map(|&count| f64::from(count))
        .sum::<f64>()
        .log2();
    counts
        .iter()
        .enumerate()
        .map(|(sym, &count)| {
            let shannon = (total - f64::from(count.max(1)).log2()) * SCALE;
            if let Some(tree) = tree {
                let huff = tree.huffman.lengths.get(sym).copied().unwrap_or(0);
                if huff != 0 {
                    let h = if tree.symbols <= 1 {
                        0.0
                    } else {
                        f64::from(huff) * SCALE
                    };
                    return ((shannon + h) * 0.5).round() as u32;
                }
            }
            shannon.round() as u32
        })
        .collect()
}

struct Prices {
    green_lit: [u32; 256],
    red: [u32; 256],
    blue: [u32; 256],
    alpha: [u32; 256],
    distance: [u32; 40],
    green: Vec<u32>,
    length: Vec<u32>,
}

impl Prices {
    fn new(counts: &[Vec<u32>; 5], trees: Option<&[super::Tree; 5]>) -> Self {
        let green = bit_costs(&counts[0], trees.map(|t| &t[0]));
        let length = (0..=MAX_LENGTH)
            .map(|length| {
                let (symbol, extra, _) = prefix(length.max(1) as u32);
                green[256 + symbol] + u32::from(extra) * SCALE as u32
            })
            .collect();
        let green_lit: [u32; 256] = green[..256].try_into().unwrap();
        let red: [u32; 256] = bit_costs(&counts[1], trees.map(|t| &t[1]))
            .try_into()
            .unwrap();
        let blue: [u32; 256] = bit_costs(&counts[2], trees.map(|t| &t[2]))
            .try_into()
            .unwrap();
        let alpha: [u32; 256] = bit_costs(&counts[3], trees.map(|t| &t[3]))
            .try_into()
            .unwrap();
        let distance: [u32; 40] = bit_costs(&counts[4], trees.map(|t| &t[4]))
            .try_into()
            .unwrap();
        Self {
            green_lit,
            red,
            blue,
            alpha,
            distance,
            green,
            length,
        }
    }

    #[inline(always)]
    fn literal(&self, pixel: u32) -> u32 {
        let b = (pixel & 0xff) as usize;
        let g = ((pixel >> 8) & 0xff) as usize;
        let r = ((pixel >> 16) & 0xff) as usize;
        let a = (pixel >> 24) as usize;
        self.green_lit[g] + self.red[r] + self.blue[b] + self.alpha[a]
    }

    #[inline(always)]
    fn distance(&self, code: u32) -> u32 {
        let (symbol, extra, _) = prefix(code);
        self.distance[symbol] + u32::from(extra) * SCALE as u32
    }
}

fn cache_slot(pixel: u32, bits: u8) -> usize {
    (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - bits)) as usize
}

fn distance_code(plane: &[u8], distance: usize) -> u32 {
    match plane.get(distance) {
        Some(&code) if code != 0 => u32::from(code),
        _ => distance as u32 + 120,
    }
}

fn trace(
    pixels: &[u32],
    width: usize,
    matches: &[u32],
    close_matches: &[u32],
    near_count: usize,
    stream: &ImageStream,
    counts: &Frequencies,
    use_huff_blend: bool,
) -> (Vec<Token>, Option<ColorCache>) {
    let size = pixels.len();
    let plane = plane_codes(width);
    let price_table: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(g, c)| {
            let trees = use_huff_blend
                .then(|| stream.candidate.trees.get(g))
                .flatten();
            Prices::new(c, trees)
        })
        .collect();
    let cache_bits = stream.cache.as_ref().map_or(0, |cache| cache.bits);
    let mut slots = vec![0u32; 1 << cache_bits];
    let group_map = stream.groups.as_ref().map(|groups| {
        let columns = width.div_ceil(1 << groups.tile_bits);
        (groups, columns)
    });
    let mut costs = vec![u64::MAX; size + 1];
    costs[0] = 0;
    let mut steps = vec![STEP_MASK; size + 1];
    // Besides the longest match, try the closest two-dimensional distances.
    // Their codes are cheap even when a farther match is longer.
    let mut distances = Vec::new();
    for &(x, y) in &super::NEIGHBORS[..near_count] {
        let distance = y * width as isize + x;
        if distance >= 1 && !distances.contains(&(distance as usize)) {
            distances.push(distance as usize);
        }
    }
    // Each fixed distance keeps the end of its current match, so the length
    // at later positions needs no new comparison.
    let mut ends = vec![0usize; distances.len()];
    let mut pushed = vec![(0usize, 0usize); distances.len() + 2];
    let codes: Vec<u32> = distances
        .iter()
        .map(|&distance| distance_code(&plane, distance))
        .collect();
    let near_order: Vec<Vec<(u32, usize)>> = price_table
        .iter()
        .map(|prices| {
            let mut order: Vec<_> = codes
                .iter()
                .enumerate()
                .map(|(track, &code)| (prices.distance(code), track))
                .collect();
            order.sort_unstable();
            order
        })
        .collect();
    let (mut row, mut row_start, mut group_row) = (0, 0, 0);
    let mut group = group_map.map_or(0, |(groups, _)| (groups.labels[0] >> 8) as usize & 255);
    let mut next_group_i = group_map.map_or(size, |(groups, _)| (1usize << groups.tile_bits).min(width));
    for (i, &pixel) in pixels.iter().enumerate() {
        if i == row_start + width {
            row += 1;
            row_start = i;
            if let Some((groups, columns)) = group_map {
                group_row = (row >> groups.tile_bits) * columns;
                group = (groups.labels[group_row] >> 8) as usize & 255;
                next_group_i = i + (1usize << groups.tile_bits).min(width);
            }
        } else if i == next_group_i {
            if let Some((groups, _)) = group_map {
                let col = i - row_start;
                let block = group_row + (col >> groups.tile_bits);
                group = (groups.labels[block] >> 8) as usize & 255;
                next_group_i = i + (1usize << groups.tile_bits).min(width - col);
            }
        }
        let prices = &price_table[group];
        let here = costs[i];
        let mut literal = prices.literal(pixel);
        let mut symbol = STEP_MASK;
        if cache_bits != 0 {
            // The cache follows decoded pixels, so its state does not depend
            // on the path.
            let slot = cache_slot(pixel, cache_bits);
            if slots[slot] == pixel && prices.green[280 + slot] <= literal {
                literal = prices.green[280 + slot];
                symbol = slot as u32;
            }
            slots[slot] = pixel;
        }
        let lit_cost = here + u64::from(literal);
        if lit_cost < costs[i + 1] {
            costs[i + 1] = lit_cost;
            steps[i + 1] = symbol;
        }
        let chain = matches[i];
        let chain_distance = (chain >> LENGTH_BITS) as usize;
        let chain_length = (chain as usize) & MAX_LENGTH;
        let mut active = false;
        for (track, &distance) in distances.iter().enumerate() {
            if i < ends[track] {
                active = true;
                continue;
            }
            if distance > i || pixels[i - distance] != pixel {
                continue;
            }
            ends[track] = i
                + 1
                + super::match_len(
                    &pixels[i - distance + 1..size - distance],
                    &pixels[i + 1..size],
                );
            active = true;
        }
        let mut longest = 0;
        let mut visit =
            |track: usize, distance: usize, code: u32, distance_cost: u32, length: usize| {
                // A copy that is no longer than a cheaper one from the same start
                // is dominated.
                if length <= longest {
                    return;
                }
                longest = length;
                // A later start inside the same match ends at the same pixel.
                // Matches capped at the maximum length push again only when the
                // previous coverage runs out.
                let (pushed_distance, reach) = pushed[track];
                if pushed_distance == distance && (i + length <= reach || i + 1 < reach) {
                    return;
                }
                pushed[track] = (distance, i + length);
                let base = here + u64::from(distance_cost);
                let cost_slice = &mut costs[i + 1..=i + length];
                let step_slice = &mut steps[i + 1..=i + length];
                let len_prices = &prices.length[1..=length];
                let mut step = (1u32 << STEP_BITS) | code;
                const STEP_INC: u32 = 1u32 << STEP_BITS;
                for ((dst_cost, dst_step), &lp) in cost_slice
                    .iter_mut()
                    .zip(step_slice.iter_mut())
                    .zip(len_prices.iter())
                {
                    let cost = base + u64::from(lp);
                    if cost < *dst_cost {
                        *dst_cost = cost;
                        *dst_step = step;
                    }
                    step = step.wrapping_add(STEP_INC);
                }
            };
        let (chain_code, chain_cost) = if chain_length > 0 && chain_distance != 0 {
            let code = distance_code(&plane, chain_distance);
            (code, prices.distance(code))
        } else {
            (0, u32::MAX)
        };
        let close = close_matches[i];
        let close_distance = (close >> LENGTH_BITS) as usize;
        let close_length = (close as usize) & MAX_LENGTH;
        let (close_code, close_cost) = if close_length > 0 && close_distance != 0 {
            let code = distance_code(&plane, close_distance);
            (code, prices.distance(code))
        } else {
            (0, u32::MAX)
        };
        let mut chain_pending = chain_cost != u32::MAX;
        let mut close_pending = close_cost != u32::MAX;
        if active {
            // Visit distances from cheapest to most expensive.
            for &(cost, track) in &near_order[group] {
                if close_pending && close_cost <= cost && (!chain_pending || close_cost <= chain_cost)
                {
                    visit(1, close_distance, close_code, close_cost, close_length);
                    close_pending = false;
                }
                if chain_pending && chain_cost <= cost {
                    visit(0, chain_distance, chain_code, chain_cost, chain_length);
                    chain_pending = false;
                }
                if close_pending && close_cost <= cost {
                    visit(1, close_distance, close_code, close_cost, close_length);
                    close_pending = false;
                }
                let end = ends[track];
                if i >= end {
                    continue;
                }
                let distance = distances[track];
                let length = (end - i).min(MAX_LENGTH);
                if distance == chain_distance && chain_length >= length {
                    continue;
                }
                visit(track + 2, distance, codes[track], cost, length);
            }
        }
        if close_pending && (!chain_pending || close_cost <= chain_cost) {
            visit(1, close_distance, close_code, close_cost, close_length);
            close_pending = false;
        }
        if chain_pending {
            visit(0, chain_distance, chain_code, chain_cost, chain_length);
        }
        if close_pending {
            visit(1, close_distance, close_code, close_cost, close_length);
        }
    }
    let mut tokens = Vec::new();
    let mut hits = Vec::new();
    let mut position = size;
    while position != 0 {
        let step = steps[position];
        let length = (step >> STEP_BITS) as usize;
        let code = step & STEP_MASK;
        if length == 0 {
            position -= 1;
            tokens.push(Token::Literal(pixels[position]));
            hits.push(if code == STEP_MASK {
                NO_HIT
            } else {
                code as u16
            });
        } else {
            position -= length;
            tokens.push(Token::Copy {
                length: length as u16,
                distance: code,
            });
            hits.push(NO_HIT);
        }
    }
    tokens.reverse();
    hits.reverse();
    let hit_count = hits.iter().filter(|&&hit| hit != NO_HIT).count();
    let cache = (cache_bits != 0).then_some(ColorCache {
        bits: cache_bits,
        hits,
        hit_count,
    });
    (tokens, cache)
}

fn cache_hits(tokens: &[Token], pixels: &[u32], bits: u8) -> ColorCache {
    let mut slots = vec![0u32; 1 << bits];
    let mut hits = Vec::with_capacity(tokens.len());
    let mut hit_count = 0;
    let mut position = 0;
    for &token in tokens {
        let length = super::token_len(token);
        let slot = cache_slot(pixels[position], bits);
        let literal = matches!(token, Token::Literal(_));
        hits.push(if literal && slots[slot] == pixels[position] {
            hit_count += 1;
            slot as u16
        } else {
            NO_HIT
        });
        for &pixel in &pixels[position..position + length] {
            slots[cache_slot(pixel, bits)] = pixel;
        }
        position += length;
    }
    ColorCache {
        bits,
        hits,
        hit_count,
    }
}

fn entropy(counts: &Frequencies, slog: &[f64]) -> f64 {
    counts
        .iter()
        .flatten()
        .map(|counts| {
            let (mut total, mut sum, mut nonzero) = (0u32, 0.0, 0u32);
            for &count in counts {
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            if nonzero <= 1 {
                0.0
            } else {
                crate::slog_f64(slog, total) - sum
            }
        })
        .sum()
}

fn entropy_for_cache(
    counts: &Frequencies,
    removed: &[u32],
    slot_hits: &[u32],
    bits: u8,
    distance_entropy: f64,
    slog: &[f64],
) -> f64 {
    const SLOTS: usize = (2 << MAX_CACHE_BITS) - 2;
    let group_count = counts.len();
    let cache_size = 1usize << bits;
    let slot_base_offset = cache_size - 2;
    let mut total_bits = distance_entropy;
    for (group, histograms) in counts.iter().enumerate() {
        let rem_base = (usize::from(bits - 1) * group_count + group) * 1024;
        // Channel 0: green literals (0..256), copy lengths (256..280), and cache hits.
        {
            let (mut total, mut sum, mut nonzero) = (0u32, 0.0, 0u32);
            let green = &histograms[0];
            let rem = &removed[rem_base..rem_base + 256];
            for (&c, &r) in green[..256].iter().zip(rem) {
                let count = c - r;
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            for &count in &green[256..280] {
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            let hit_off = group * SLOTS + slot_base_offset;
            for &count in &slot_hits[hit_off..hit_off + cache_size] {
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            if nonzero > 1 {
                total_bits += crate::slog_f64(slog, total) - sum;
            }
        }
        // Channels 1..4: red, blue, alpha.
        for channel in 1..4 {
            let (mut total, mut sum, mut nonzero) = (0u32, 0.0, 0u32);
            let rem = &removed[rem_base + channel * 256..rem_base + channel * 256 + 256];
            for (&c, &r) in histograms[channel].iter().zip(rem) {
                let count = c - r;
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            if nonzero > 1 {
                total_bits += crate::slog_f64(slog, total) - sum;
            }
        }
    }
    total_bits
}

fn materialize_cache_frequencies(
    counts: &Frequencies,
    removed: &[u32],
    slot_hits: &[u32],
    bits: u8,
) -> Frequencies {
    const SLOTS: usize = (2 << MAX_CACHE_BITS) - 2;
    let group_count = counts.len();
    let mut out = counts.clone();
    let cache_size = 1usize << bits;
    let slot_base_offset = cache_size - 2;
    for (group, histograms) in out.iter_mut().enumerate() {
        let base = (usize::from(bits - 1) * group_count + group) * 1024;
        for (channel, histogram) in histograms.iter_mut().take(4).enumerate() {
            for (count, &rem) in histogram
                .iter_mut()
                .zip(&removed[base + channel * 256..base + channel * 256 + 256])
            {
                *count -= rem;
            }
        }
        let offset = group * SLOTS + slot_base_offset;
        histograms[0].extend_from_slice(&slot_hits[offset..offset + cache_size]);
    }
    out
}

/// Selects the color cache size for fixed tokens.
fn best_cache(
    header: &BitWriter,
    pixels: &[u32],
    stream: ImageStream,
) -> (ImageStream, Frequencies) {
    let groups = stream.groups.as_ref();
    let (counts, extra) = frequencies_with_cache(&stream.tokens, groups, None);
    // Count hits for every cache size in one pass. The slots of all sizes
    // share one table; size `bits` starts at offset `2^bits - 2`. Hits
    // move a literal's channel values to a cache symbol.
    const SLOTS: usize = (2 << MAX_CACHE_BITS) - 2;
    let group_count = counts.len();
    let mut removed = vec![0u32; usize::from(MAX_CACHE_BITS) * group_count * 1024];
    let mut slot_hits = vec![0u32; group_count * SLOTS];
    let mut hit_counts = [0usize; MAX_CACHE_BITS as usize];
    let mut slots = vec![0u32; SLOTS];
    let mut position = 0;
    let mut last_inserted = 0u32;
    for (index, &token) in stream.tokens.iter().enumerate() {
        let length = super::token_len(token);
        if let Token::Literal(pixel) = token {
            let hash = pixel.wrapping_mul(0x1e35_a7bd);
            let idx10 = (hash >> (32 - MAX_CACHE_BITS)) as usize;
            // A miss at size `bits` guarantees a miss at all smaller cache sizes
            // because smaller caches use a strict prefix of the same hash bits.
            if slots[(1 << MAX_CACHE_BITS) - 2 + idx10] == pixel {
                let group = groups.map_or(0, |groups| usize::from(groups.token_groups[index]));
                let values = super::channels(pixel);
                let group_slot_base = group * SLOTS;
                let mut idx = idx10;
                for bits in (1..=MAX_CACHE_BITS).rev() {
                    let slot = (1usize << bits) - 2 + idx;
                    if slots[slot] != pixel {
                        break;
                    }
                    let base = (usize::from(bits - 1) * group_count + group) * 1024;
                    removed[base + values[0]] += 1;
                    removed[base + 256 + values[1]] += 1;
                    removed[base + 512 + values[2]] += 1;
                    removed[base + 768 + values[3]] += 1;
                    slot_hits[group_slot_base + slot] += 1;
                    hit_counts[usize::from(bits) - 1] += 1;
                    idx >>= 1;
                }
            }
        }
        for &pixel in &pixels[position..position + length] {
            if pixel == last_inserted {
                continue;
            }
            last_inserted = pixel;
            let mut idx = (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - MAX_CACHE_BITS)) as usize;
            for bits in (1..=MAX_CACHE_BITS).rev() {
                slots[(1usize << bits) - 2 + idx] = pixel;
                idx >>= 1;
            }
        }
        position += length;
    }
    let slog = crate::slog_f64_table();
    let distance_entropy: f64 = counts
        .iter()
        .map(|histograms| {
            let (mut total, mut sum, mut nonzero) = (0u32, 0.0, 0u32);
            for &count in &histograms[4] {
                if count != 0 {
                    total += count;
                    sum += crate::slog_f64(slog, count);
                    nonzero += 1;
                }
            }
            if nonzero <= 1 {
                0.0
            } else {
                crate::slog_f64(slog, total) - sum
            }
        })
        .sum();
    let mut options = Vec::with_capacity(usize::from(MAX_CACHE_BITS) + 1);
    options.push((entropy(&counts, slog), 0u8));
    for bits in 1..=MAX_CACHE_BITS {
        if hit_counts[usize::from(bits) - 1] != 0 {
            let e = entropy_for_cache(&counts, &removed, &slot_hits, bits, distance_entropy, slog);
            options.push((e, bits));
        }
    }
    // Huffman headers and code lengths differ from the estimate. Build only
    // the most promising sizes.
    options.sort_by(|a, b| a.0.total_cmp(&b.0));
    options.truncate(CACHE_CANDIDATES);
    let tokens_ref = &stream.tokens;
    let built: Vec<(super::Candidate, Frequencies, Option<ColorCache>)> =
        crate::par_map(options, |(_, bits)| {
            let option_counts = if bits == 0 {
                counts.clone()
            } else {
                materialize_cache_frequencies(&counts, &removed, &slot_hits, bits)
            };
            let cache = (bits != 0).then(|| cache_hits(tokens_ref, pixels, bits));
            let option = candidate(
                header.clone(),
                &option_counts,
                extra,
                true,
                groups,
                cache.as_ref(),
            );
            (option, option_counts, cache)
        });
    let mut best = None::<(super::Candidate, Frequencies, Option<ColorCache>)>;
    for item in built {
        if best
            .as_ref()
            .is_none_or(|(chosen, _, _)| item.0.total_bits < chosen.total_bits)
        {
            best = Some(item);
        }
    }
    let (best, best_counts, best_cache) = best.unwrap();
    (
        ImageStream {
            candidate: best,
            tokens: stream.tokens,
            groups: stream.groups,
            cache: best_cache,
        },
        best_counts,
    )
}

/// Reparses the selected stream with a full-cost parse over the longest
/// matches and `near_count` fixed nearby distances. Keeps the smaller stream.
pub(super) fn refine(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    initial: ImageStream,
    near_count: usize,
) -> ImageStream {
    let (matches, close_matches) = longest_matches(pixels, width);
    let height = pixels.len() / width;
    let (mut counts, _) = frequencies_with_cache(
        &initial.tokens,
        initial.groups.as_ref(),
        initial.cache.as_ref(),
    );
    let mut best = initial;
    let mut last = None::<ImageStream>;
    // Iterative full-cost DP rounds: price symbols from previous pass, regroup,
    // optimize color cache, and blend exact Huffman lengths on the final rounds.
    for round in 0..4 {
        let source = last.as_ref().unwrap_or(&best);
        let (tokens, cache) = trace(
            pixels,
            width,
            &matches,
            &close_matches,
            near_count,
            source,
            &counts,
            round >= 2,
        );
        let (stream, _, _) = rebuild(header.clone(), width, source, tokens, cache);
        // The first pass clusters from scratch. Later passes refine that map
        // and, for smaller images, also try a cold start.
        let stream = if round == 0 {
            super::cluster::regroup(&header, width, height, stream, false)
        } else {
            let stream = super::cluster::regroup(&header, width, height, stream, true);
            if round == 1 && pixels.len() <= super::cluster::SMALL_PIXELS {
                super::cluster::regroup(&header, width, height, stream, false)
            } else {
                stream
            }
        };
        let (stream, stream_counts) = best_cache(&header, pixels, stream);
        counts = stream_counts;
        if stream.byte_len() < best.byte_len() {
            best = stream;
            last = None;
        } else if round >= 2 {
            break;
        } else {
            last = Some(stream);
        }
    }
    best
}
