use tinyimg_entropy::{BitWriter, Huffman};

mod cluster;
mod merge;
mod reparse;
mod trace;

pub(super) use reparse::has_sparse_residuals;

const ABSENT: u32 = u32::MAX;
const WINDOW: usize = 1 << 19;
const MAX_MATCH: usize = 4096;
const HASH_BITS: u32 = 16;
const RESIDUAL_WINDOW: usize = 1 << 16;
const RESIDUAL_FAR_DISTANCE: usize = 1 << 13;
const RESIDUAL_FAR_MIN_LENGTH: usize = 6;
// The final parse keeps about 24 bytes of state per pixel.
const TRACE_MAX_PIXELS: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(super) enum ImageKind {
    Subimage,
    Pixels,
    SubtractGreen,
    Indexed,
    IndexedRuns,
    OpaqueResiduals,
    PhotoResiduals,
    AlphaResiduals,
    MixedResiduals,
    SmoothResiduals,
    SmoothRunResiduals,
    RunResiduals,
}

#[derive(Clone, Copy)]
enum Token {
    Literal(u32),
    Copy { length: u16, distance: u32 },
}

#[inline(always)]
pub(super) fn match_len(a: &[u32], b: &[u32]) -> usize {
    let mut n = 0;
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (x, y) in (&mut ac).zip(&mut bc) {
        let d0 = (x[0] ^ y[0]) | (x[1] ^ y[1]) | (x[2] ^ y[2]) | (x[3] ^ y[3]);
        let d1 = (x[4] ^ y[4]) | (x[5] ^ y[5]) | (x[6] ^ y[6]) | (x[7] ^ y[7]);
        if (d0 | d1) != 0 {
            if d0 != 0 {
                if x[0] != y[0] {
                    return n;
                }
                if x[1] != y[1] {
                    return n + 1;
                }
                if x[2] != y[2] {
                    return n + 2;
                }
                return n + 3;
            }
            if x[4] != y[4] {
                return n + 4;
            }
            if x[5] != y[5] {
                return n + 5;
            }
            if x[6] != y[6] {
                return n + 6;
            }
            return n + 7;
        }
        n += 8;
    }
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        if x != y {
            return n;
        }
        n += 1;
    }
    n
}

#[inline(always)]
fn matching_run(pixels: &[u32], start: usize, position: usize, limit: usize) -> usize {
    3 + match_len(
        &pixels[start + 3..start + limit],
        &pixels[position + 3..position + limit],
    )
}

fn residual_literal_cost(pixel: u32) -> isize {
    const COSTS: [u8; 256] = {
        let mut costs = [0; 256];
        let mut value = 1;
        while value < costs.len() {
            let magnitude = (value as i8).unsigned_abs() as u32;
            costs[value] = 1 + (magnitude + 1).ilog2() as u8;
            value += 1;
        }
        costs
    };
    pixel
        .to_le_bytes()
        .into_iter()
        .map(|value| isize::from(COSTS[value as usize]))
        .sum()
}

fn photo_match_score(length: usize, distance: u32, literal_bits: isize) -> isize {
    // Approximate the value of a longer copy after paying its extra bits.
    // Huffman symbol costs depend on the final token distribution.
    let extra_bits = |value: u32| 30u32.saturating_sub(value.saturating_sub(1).leading_zeros());
    let bits = extra_bits(length as u32) + extra_bits(distance);
    literal_bits - 3 * bits as isize
}

fn tokens<
    const INDEXED: bool,
    const OPAQUE_RESIDUALS: bool,
    const MATCH_PIXELS: usize,
    const WINDOW_BITS: usize,
    const RUN_KEY: bool,
>(
    pixels: &[u32],
    width: usize,
) -> Vec<Token> {
    let photo = MATCH_PIXELS >= 4;
    let price_literals = photo && !RUN_KEY && pixels.len() >= super::PHOTO_MIN_PIXELS;
    let mut heads =
        vec![ABSENT; (1usize << HASH_BITS).min(pixels.len().max(1).next_power_of_two())];
    let window = if photo {
        1 << WINDOW_BITS
    } else if OPAQUE_RESIDUALS {
        RESIDUAL_WINDOW
    } else {
        WINDOW
    };
    let mut links = vec![ABSENT; window.min(pixels.len().max(1).next_power_of_two())];
    let link_mask = links.len() - 1;
    let hash_mask = heads.len() - 1;
    let runs = if RUN_KEY {
        let mut runs = vec![1u16; pixels.len()];
        for i in (0..pixels.len().saturating_sub(1)).rev() {
            if pixels[i] == pixels[i + 1] {
                runs[i] = (runs[i + 1] + 1).min(MAX_MATCH as u16);
            }
        }
        runs
    } else {
        Vec::new()
    };
    let hash = |i: usize| {
        if RUN_KEY {
            // A short pixel prefix cannot distinguish stretches of zeros.
            // Include the lengths and values of three consecutive runs.
            let mut position = i;
            let mut mixed = 0u32;
            for _ in 0..3 {
                let length = usize::from(runs[position]);
                mixed = mixed.rotate_left(11)
                    ^ pixels[position].wrapping_mul(0x9e37_79b1)
                    ^ (length as u32).wrapping_mul(0x85eb_ca6b);
                position = (position + length).min(pixels.len() - 1);
            }
            return ((mixed ^ (mixed >> 16)) as usize) & hash_mask;
        }
        let mut mixed = pixels[i].wrapping_mul(0x9e37_79b1) ^ pixels[i + 1].rotate_left(13);
        // Index streams share many short prefixes. A two-pixel key groups
        // those prefixes while the matcher still verifies three pixels.
        if !INDEXED {
            mixed ^= pixels[i + 2].wrapping_mul(0x85eb_ca6b).rotate_left(19);
            if photo {
                // A longer key lets the wider window spend its probes
                // on positions with longer common prefixes.
                let last = pixels.len() - 1;
                let fourth = pixels[(i + 3).min(last)];
                mixed ^= fourth.wrapping_mul(0xc2b2_ae35).rotate_left(11);
                if MATCH_PIXELS == 8 {
                    let fifth = pixels[(i + 4).min(last)];
                    let sixth = pixels[(i + 5).min(last)];
                    let seventh = pixels[(i + 6).min(last)];
                    let eighth = pixels[(i + 7).min(last)];
                    mixed ^= fifth.wrapping_mul(0x27d4_eb2d).rotate_left(7);
                    mixed ^= sixth.wrapping_mul(0x1656_67b1).rotate_left(5);
                    mixed ^= seventh.wrapping_mul(0x1656_67b1).rotate_left(30);
                    mixed ^= eighth.wrapping_mul(0x1656_67b1).rotate_left(3);
                }
            }
        }
        ((mixed ^ (mixed >> 16)) as usize) & hash_mask
    };
    let plane = plane_codes(width);
    let mut result = Vec::new();
    let mut position = 0;
    let mut next_sample = 0;
    let mut deep_until = 0;
    while position + 2 < pixels.len() {
        let key = hash(position);
        let mut prior = heads[key];
        let limit = (pixels.len() - position).min(MAX_MATCH);
        let (mut best, mut best_code) = (2, 0);
        // Adjacent pixels and the previous row can sit behind many same-hash
        // entries on flat backgrounds. Check both before following the chain.
        for distance in [1, width] {
            if distance > position {
                continue;
            }
            let start = position - distance;
            if pixels[start..start + 3] == pixels[position..position + 3] {
                let length = matching_run(pixels, start, position, limit);
                let code = u32::from(plane[distance]);
                if length > best || (length == best && code < best_code) {
                    (best, best_code) = (length, code);
                }
            }
        }

        // A sampled position can enable the longer search locally when it
        // actually finds a longer run past the initial probes.
        let sample = position >= next_sample;
        if sample {
            next_sample = position + 31;
        }
        let probe_limit = if best == limit {
            // Both cheapest distance codes have already been checked.
            0
        } else if sample || position < deep_until {
            24
        } else {
            12
        };
        let sample_len = limit.min(8);
        let mut costs = [0isize; 9];
        if price_literals && probe_limit != 0 {
            // Reuse a short prefix estimate across all probes at this
            // position. Near-zero residuals are cheap to encode literally.
            for (i, &pixel) in pixels[position..position + sample_len].iter().enumerate() {
                costs[i + 1] = costs[i] + 2 + 2 * residual_literal_cost(pixel);
            }
        }
        let score_match = |length: usize, distance: u32| {
            let literal_bits = if price_literals {
                let n = length.min(sample_len);
                costs[n] * length as isize / n as isize
            } else {
                length as isize * 8
            };
            photo_match_score(length, distance, literal_bits)
        };
        let mut best_score = if photo {
            score_match(best, best_code)
        } else {
            best as isize
        };
        let mut shallow = None;
        for probe in 0..probe_limit {
            if prior == ABSENT || position - prior as usize >= links.len() {
                break;
            }
            if sample && probe == 12 {
                shallow = Some(best);
            }
            let start = prior as usize;
            prior = links[start & link_mask];
            // A slightly shorter photo copy can win on its distance cost.
            let check = if photo {
                best.saturating_sub(2).max(2)
            } else {
                best - 1
            };
            if pixels[start..start + 3] != pixels[position..position + 3]
                || pixels[start + check] != pixels[position + check]
            {
                continue;
            }
            let length = matching_run(pixels, start, position, limit);
            let distance = position - start;
            // On opaque prediction residuals, distant short copies often
            // cost more than local matches or entropy-coded literals.
            if OPAQUE_RESIDUALS
                && !photo
                && distance >= RESIDUAL_FAR_DISTANCE
                && length < RESIDUAL_FAR_MIN_LENGTH
            {
                continue;
            }
            let code = match plane.get(distance) {
                Some(&code) if code != 0 => u32::from(code),
                _ => distance as u32 + 120,
            };
            // A three-pixel copy seldom pays outside the two closest
            // neighbors. References beyond the local plane need extra bits.
            if photo && ((code > 2 && length < 4) || (code > 120 && length < 6)) {
                continue;
            }
            let score = if photo {
                score_match(length, code)
            } else {
                length as isize
            };
            if score > best_score || (score == best_score && code < best_code) {
                (best, best_code) = (length, code);
                best_score = score;
            }
            if length == limit && (!photo || code <= 2) {
                break;
            }
        }
        if shallow.is_some_and(|length| best > length + 1) {
            deep_until = position + 512;
        }
        let advance = if best_code == 0 {
            result.push(Token::Literal(pixels[position]));
            1
        } else {
            result.push(Token::Copy {
                length: best as u16,
                distance: best_code,
            });
            best
        };
        links[position & link_mask] = heads[key];
        heads[key] = position as u32;
        for i in position + 1..(position + advance).min(pixels.len() - 2) {
            let key = hash(i);
            links[i & link_mask] = heads[key];
            heads[key] = i as u32;
        }
        position += advance;
    }
    result.extend(pixels[position..].iter().copied().map(Token::Literal));
    result
}

fn run_tokens(pixels: &[u32], width: usize) -> Vec<Token> {
    let mut result = Vec::new();
    let mut position = 0;
    while position + 2 < pixels.len() {
        let limit = (pixels.len() - position).min(MAX_MATCH);
        let (mut best, mut code) = (2, 0);
        for (distance, distance_code) in [(width, 1), (1, if width == 1 { 1 } else { 2 })] {
            if distance <= position {
                let start = position - distance;
                if pixels[start..start + 3] == pixels[position..position + 3] {
                    let length = matching_run(pixels, start, position, limit);
                    if length > best {
                        (best, code) = (length, distance_code);
                    }
                }
            }
        }
        if code == 0 {
            result.push(Token::Literal(pixels[position]));
            position += 1;
        } else {
            result.push(Token::Copy {
                length: best as u16,
                distance: code,
            });
            position += best;
        }
    }
    result.extend(pixels[position..].iter().copied().map(Token::Literal));
    result
}

// Two-dimensional distance order from the VP8L bitstream specification.
pub(super) use tinyimg_entropy::SPATIAL_DISTANCES as NEIGHBORS;

fn plane_codes(width: usize) -> Vec<u8> {
    let mut codes = vec![0u8; width * 7 + 9];
    for (index, &(x, y)) in NEIGHBORS.iter().enumerate().rev() {
        let distance = (width as isize * y + x).max(1) as usize;
        codes[distance] = index as u8 + 1;
    }
    codes
}

fn prefix(value: u32) -> (usize, u8, u32) {
    let value = value - 1;
    if value < 4 {
        return (value as usize, 0, 0);
    }
    let width = value.ilog2() - 1;
    let lead = value >> width;
    (
        (width * 2 + lead) as usize,
        width as u8,
        value & ((1 << width) - 1),
    )
}

fn put_extra(bits: &mut BitWriter, value: u32, width: u8) {
    if width == 0 {
        return;
    }
    bits.put(value as u16, width.min(16));
    if width > 16 {
        bits.put((value >> 16) as u16, width - 16);
    }
}

struct Tree {
    huffman: Huffman,
    symbols: usize,
}

impl Tree {
    fn new(counts: &[u32], limit: u8) -> Self {
        let huffman = Huffman::from_counts(counts, limit).unwrap_or_else(|| {
            let mut adjusted = counts.to_vec();
            loop {
                for count in &mut adjusted {
                    *count = count.div_ceil(2);
                }
                if let Some(tree) = Huffman::from_counts(&adjusted, limit) {
                    break tree;
                }
            }
        });
        let symbols = huffman
            .lengths
            .iter()
            .filter(|&&length| length != 0)
            .count();
        Self { huffman, symbols }
    }

    fn write(&self, bits: &mut BitWriter, symbol: usize) {
        if self.symbols > 1 {
            self.huffman.write(bits, symbol);
        }
    }

    fn header(&self, bits: &mut BitWriter) {
        let lengths = &self.huffman.lengths;
        if self.symbols <= 2 {
            let mut symbols = lengths
                .iter()
                .enumerate()
                .filter_map(|(symbol, &length)| (length != 0).then_some(symbol));
            let first = symbols.next().unwrap();
            let second = symbols.next();
            if first <= 255 && second.is_none_or(|symbol| symbol <= 255) {
                bits.put(1, 1);
                bits.put(u16::from(second.is_some()), 1);
                let wide = first > 1;
                bits.put(u16::from(wide), 1);
                bits.put(first as u16, if wide { 8 } else { 1 });
                if let Some(second) = second {
                    bits.put(second as u16, 8);
                }
                return;
            }
        }

        let mut codes = Vec::new();
        let mut at = 0;
        let mut previous = 8;
        let mut repeat = Vec::new();
        let mut repeated = false;
        let mut full_prefix = 0;
        let mut repeat_prefix = 0;
        while at < lengths.len() {
            let length = lengths[at];
            let count = lengths[at..]
                .iter()
                .take(if length == 0 { 138 } else { lengths.len() })
                .take_while(|&&v| v == length)
                .count();
            if length == 0 && count >= 3 {
                let code = if count >= 11 {
                    (18, (count - 11) as u16, 7)
                } else {
                    (17, (count - 3) as u16, 3)
                };
                codes.push(code);
                repeat.push(code);
            } else if length == 0 {
                codes.extend(std::iter::repeat_n((0, 0, 0), count));
                repeat.extend(std::iter::repeat_n((0, 0, 0), count));
            } else {
                let code = (usize::from(length), 0, 0);
                codes.extend(std::iter::repeat_n(code, count));
                let mut left = count;
                if length != previous {
                    repeat.push(code);
                    previous = length;
                    left -= 1;
                }
                while left >= 3 {
                    let take = left.min(6);
                    repeat.push((16, (take - 3) as u16, 2));
                    repeated = true;
                    left -= take;
                }
                repeat.extend(std::iter::repeat_n(code, left));
                full_prefix = codes.len();
                repeat_prefix = repeat.len();
            }
            at += count;
        }

        let mut best = LengthHeader::new(&codes, false);
        let mut selected = &codes[..];
        let candidates = [
            Some((&codes[..], full_prefix)),
            repeated.then_some((&repeat[..], repeat_prefix)),
        ];
        for (index, (run, prefix_len)) in candidates.into_iter().flatten().enumerate() {
            if index != 0 {
                let header = LengthHeader::new(run, false);
                if header.bit_len < best.bit_len {
                    best = header;
                    selected = run;
                }
            }
            // Truncation counts RLE symbols. Trailing zero lengths are
            // implicit, and the smallest explicit symbol count is two.
            if prefix_len >= 2 && prefix_len + 1 < run.len() {
                let prefix = &run[..prefix_len];
                let header = LengthHeader::new(prefix, true);
                if header.bit_len < best.bit_len {
                    best = header;
                    selected = prefix;
                }
            }
        }
        best.write(bits, selected);
    }
}

type LengthCode = (usize, u16, u8);
pub(super) const LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

struct LengthHeader {
    tree: Tree,
    stored: usize,
    limit_width: u8,
    bit_len: usize,
}

impl LengthHeader {
    fn new(codes: &[LengthCode], truncated: bool) -> Self {
        let mut counts = [0u32; LENGTH_ORDER.len()];
        let mut extra = 0;
        for &(symbol, _, width) in codes {
            counts[symbol] += 1;
            extra += usize::from(width);
        }
        let tree = Tree::new(&counts, 7);
        let stored = (LENGTH_ORDER
            .iter()
            .rposition(|&symbol| tree.huffman.lengths[symbol] != 0)
            .unwrap()
            + 1)
        .max(4);
        let limit_width = if truncated {
            let limit = codes.len() - 2;
            ((usize::BITS - limit.leading_zeros()).max(1).div_ceil(2) * 2) as u8
        } else {
            0
        };
        let payload = if tree.symbols == 1 {
            0
        } else {
            tree.huffman.encoded_bits(&counts)
        };
        let limit_bits = if truncated {
            3 + usize::from(limit_width)
        } else {
            0
        };
        let bit_len = 6 + stored * 3 + limit_bits + payload + extra;
        Self {
            tree,
            stored,
            limit_width,
            bit_len,
        }
    }

    fn write(self, bits: &mut BitWriter, codes: &[LengthCode]) {
        bits.put(0, 1);
        bits.put((self.stored - 4) as u16, 4);
        for &symbol in &LENGTH_ORDER[..self.stored] {
            bits.put(u16::from(self.tree.huffman.lengths[symbol]), 3);
        }
        bits.put(u16::from(self.limit_width != 0), 1);
        if self.limit_width != 0 {
            bits.put(u16::from(self.limit_width / 2 - 1), 3);
            bits.put((codes.len() - 2) as u16, self.limit_width);
        }
        for &(symbol, extra, width) in codes {
            self.tree.write(bits, symbol);
            bits.put(extra, width);
        }
    }
}

fn channels(pixel: u32) -> [usize; 4] {
    let [blue, green, red, alpha] = pixel.to_le_bytes().map(usize::from);
    [green, red, blue, alpha]
}

const NO_HIT: u16 = u16::MAX;

#[derive(Clone)]
struct Groups {
    map: BitWriter,
    tile_bits: u8,
    count: usize,
    labels: Vec<u32>,
    token_groups: Vec<u8>,
}

impl Groups {
    fn new<const MIXED: bool>(tokens: &[Token], width: usize, height: usize) -> Option<Self> {
        let tile_bits = if MIXED { 3 } else { 4 };
        let tile = 1usize << tile_bits;
        let columns = width.div_ceil(tile);
        let rows = height.div_ceil(tile);
        if columns * rows < 4 {
            return None;
        }
        let mut activity = vec![0u32; columns * rows];
        let mut alpha_activity = if MIXED {
            vec![0u32; activity.len()]
        } else {
            Vec::new()
        };
        let mut position = 0;
        for &token in tokens {
            match token {
                Token::Literal(pixel) => {
                    let block = (position / width / tile) * columns + position % width / tile;
                    let [b, g, r, a] = pixel
                        .to_le_bytes()
                        .map(|value| u32::from((value as i8).unsigned_abs()));
                    activity[block] += b + g + r;
                    if MIXED {
                        alpha_activity[block] += a;
                    } else {
                        activity[block] += a;
                    }
                    position += 1;
                }
                Token::Copy { length, .. } => position += usize::from(length),
            }
        }

        let mut used = [false; 32];
        let mut labels = Vec::with_capacity(activity.len());
        for (i, sum) in activity.into_iter().enumerate() {
            let tile_width = (width - (i % columns) * tile).min(tile);
            let tile_height = (height - (i / columns) * tile).min(tile);
            let area = (tile_width * tile_height) as u32;
            let bucket = if MIXED {
                // Keep RGB texture and alpha edges in separate bands. A
                // transparent edge and an opaque textured tile can have the
                // same total activity while favoring different symbols.
                let color = (2 * sum / area + 1).ilog2().min(7);
                let alpha = (64 * alpha_activity[i] / area + 1).ilog2().min(3);
                (4 * color + alpha) as usize
            } else {
                (sum / area + 1).ilog2() as usize
            };
            labels.push(bucket as u32);
            used[bucket] = true;
        }
        let count = used.iter().filter(|&&used| used).count();
        if count == 1 {
            return None;
        }
        let mut compact = [0; 32];
        let mut next = 0;
        for (id, used) in used.into_iter().enumerate() {
            if used {
                compact[id] = next;
                next += 1;
            }
        }
        for label in &mut labels {
            *label = u32::from_le_bytes([0, compact[*label as usize], 0, 255]);
        }
        // All cache candidates use the same group map.
        let mut map = BitWriter::default();
        write_image(&mut map, &labels, columns, ImageKind::Subimage);
        let mut groups = Self {
            map,
            tile_bits,
            count,
            labels,
            token_groups: Vec::new(),
        };
        groups.assign_tokens(tokens, width);
        Some(groups)
    }

    fn assign_tokens(&mut self, tokens: &[Token], width: usize) {
        self.token_groups.clear();
        self.token_groups.extend(
            tile_positions(tokens, width, self.tile_bits)
                .map(|block| (self.labels[block] >> 8) as u8),
        );
    }
}

// A copy can skip several rows. Recompute the row only when it changes.
fn tile_positions(
    tokens: &[Token],
    width: usize,
    tile_bits: u8,
) -> impl Iterator<Item = usize> + '_ {
    let columns = width.div_ceil(1 << tile_bits);
    let mut position = 0;
    let mut row_end = width;
    let mut row_tile = 0;
    tokens.iter().map(move |&token| {
        if position >= row_end {
            let row = position / width;
            row_end = (row + 1) * width;
            row_tile = (row >> tile_bits) * columns;
        }
        let tile = row_tile + ((position + width - row_end) >> tile_bits);
        position += token_len(token);
        tile
    })
}

fn token_len(token: Token) -> usize {
    match token {
        Token::Literal(_) => 1,
        Token::Copy { length, .. } => usize::from(length),
    }
}

struct ColorCache {
    bits: u8,
    hits: Vec<u16>,
    hit_count: usize,
}

fn cache_options<const LARGE_BITS: u8>(tokens: &[Token], pixels: &[u32]) -> [ColorCache; 2] {
    let mut small = [0; 128];
    let mut large = [0; 512];
    let mut small_hits = Vec::with_capacity(tokens.len());
    let mut large_hits = Vec::with_capacity(tokens.len());
    let mut small_count = 0;
    let mut large_count = 0;
    let hash = |pixel: u32| (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - LARGE_BITS)) as usize;
    let mut position = 0;
    for &token in tokens {
        let length = token_len(token);
        let pixel = pixels[position];
        let index = hash(pixel);
        let small_index = index >> (LARGE_BITS - 7);
        small_hits.push(if length == 1 && small[small_index] == pixel {
            small_count += 1;
            small_index as u16
        } else {
            NO_HIT
        });
        large_hits.push(if length == 1 && large[index] == pixel {
            large_count += 1;
            index as u16
        } else {
            NO_HIT
        });
        small[small_index] = pixel;
        large[index] = pixel;
        for &pixel in &pixels[position + 1..position + length] {
            let index = hash(pixel);
            small[index >> (LARGE_BITS - 7)] = pixel;
            large[index] = pixel;
        }
        position += length;
    }
    [
        ColorCache {
            bits: 7,
            hits: small_hits,
            hit_count: small_count,
        },
        ColorCache {
            bits: LARGE_BITS,
            hits: large_hits,
            hit_count: large_count,
        },
    ]
}

struct Candidate {
    header: BitWriter,
    trees: Vec<[Tree; 5]>,
    total_bits: usize,
}

type Frequencies = Vec<[Vec<u32>; 5]>;

fn frequencies(tokens: &[Token], groups: Option<&Groups>) -> (Frequencies, usize) {
    frequencies_with_cache(tokens, groups, None)
}

fn frequencies_with_cache(
    tokens: &[Token],
    groups: Option<&Groups>,
    cache: Option<&ColorCache>,
) -> (Frequencies, usize) {
    let group_ids =
        (0..tokens.len()).map(|index| groups.map_or(0, |groups| groups.token_groups[index]));
    frequencies_for_groups(
        tokens,
        groups.map_or(1, |groups| groups.count),
        group_ids,
        cache,
    )
}

fn frequencies_for_groups(
    tokens: &[Token],
    group_count: usize,
    group_ids: impl Iterator<Item = u8>,
    cache: Option<&ColorCache>,
) -> (Frequencies, usize) {
    let alphabet = 280 + cache.map_or(0, |cache| 1 << cache.bits);
    let mut counts: Frequencies = (0..group_count)
        .map(|_| {
            [
                vec![0; alphabet],
                vec![0; 256],
                vec![0; 256],
                vec![0; 256],
                vec![0; 40],
            ]
        })
        .collect();
    let mut extra_bits = 0;
    for (index, (&token, group)) in tokens.iter().zip(group_ids).enumerate() {
        let counts = &mut counts[usize::from(group)];
        match token {
            Token::Literal(pixel) => {
                let hit = cache.map_or(NO_HIT, |cache| cache.hits[index]);
                if hit == NO_HIT {
                    for (channel, value) in channels(pixel).into_iter().enumerate() {
                        counts[channel][value] += 1;
                    }
                } else {
                    counts[0][280 + usize::from(hit)] += 1;
                }
            }
            Token::Copy { length, distance } => {
                let (length, length_bits, _) = prefix(u32::from(length));
                let (distance, distance_bits, _) = prefix(distance);
                counts[0][256 + length] += 1;
                counts[4][distance] += 1;
                extra_bits += usize::from(length_bits + distance_bits);
            }
        }
    }
    (counts, extra_bits)
}

fn cached_frequencies(
    counts: &Frequencies,
    tokens: &[Token],
    groups: Option<&Groups>,
    caches: [Option<&ColorCache>; 2],
) -> [Option<Frequencies>; 2] {
    let mut outputs = caches.map(|cache| {
        cache.map(|cache| {
            let mut counts = counts.clone();
            for group in &mut counts {
                group[0].resize(280 + (1 << cache.bits), 0);
            }
            counts
        })
    });
    let [small, large] = &mut outputs;
    let group_at = |i| groups.map_or(0, |group| usize::from(group.token_groups[i]));
    let replace_literal = |counts: &mut [Vec<u32>; 5], values: [usize; 4], hit: u16| {
        for (channel, value) in values.into_iter().enumerate() {
            counts[channel][value] -= 1;
        }
        counts[0][280 + usize::from(hit)] += 1;
    };
    match caches {
        [Some(a), Some(b)] => {
            let (small, large) = (small.as_mut().unwrap(), large.as_mut().unwrap());
            for (i, (&small_hit, &large_hit)) in a.hits.iter().zip(&b.hits).enumerate() {
                if large_hit == NO_HIT {
                    continue;
                }
                let Token::Literal(pixel) = tokens[i] else {
                    unreachable!("only literals can use the color cache");
                };
                let group = group_at(i);
                let values = channels(pixel);
                replace_literal(&mut large[group], values, large_hit);
                // A large-cache slot belongs to exactly one small-cache slot.
                if small_hit != NO_HIT {
                    replace_literal(&mut small[group], values, small_hit);
                }
            }
        }
        [Some(cache), None] | [None, Some(cache)] => {
            let output = small.as_mut().or(large.as_mut()).unwrap();
            for (i, &hit) in cache.hits.iter().enumerate() {
                if hit == NO_HIT {
                    continue;
                }
                let Token::Literal(pixel) = tokens[i] else {
                    unreachable!("only literals can use the color cache");
                };
                replace_literal(&mut output[group_at(i)], channels(pixel), hit);
            }
        }
        [None, None] => {}
    }
    outputs
}

fn candidate(
    mut bits: BitWriter,
    counts: &Frequencies,
    extra_bits: usize,
    main: bool,
    groups: Option<&Groups>,
    cache: Option<&ColorCache>,
) -> Candidate {
    bits.put(u16::from(cache.is_some()), 1);
    if let Some(cache) = cache {
        bits.put(u16::from(cache.bits), 4);
    }
    if main {
        bits.put(u16::from(groups.is_some()), 1);
        if let Some(groups) = groups {
            bits.put(u16::from(groups.tile_bits - 2), 3);
            for &byte in &groups.map.output {
                bits.put(u16::from(byte), 8);
            }
            bits.put(groups.map.pending as u16, groups.map.bits);
        }
    }
    let mut payload_bits = extra_bits;
    let trees = counts
        .iter()
        .map(|counts| {
            std::array::from_fn(|index| {
                let counts = &counts[index];
                let tree = Tree::new(counts, 15);
                tree.header(&mut bits);
                if tree.symbols > 1 {
                    payload_bits += tree.huffman.encoded_bits(counts);
                }
                tree
            })
        })
        .collect();
    let total_bits = bits.output.len() * 8 + usize::from(bits.bits) + payload_bits;
    Candidate {
        header: bits,
        trees,
        total_bits,
    }
}

fn write_tokens(
    bits: &mut BitWriter,
    tokens: &[Token],
    trees: &[[Tree; 5]],
    groups: Option<&Groups>,
    cache: Option<&ColorCache>,
) {
    for (index, &token) in tokens.iter().enumerate() {
        let group = groups.map_or(0, |groups| usize::from(groups.token_groups[index]));
        let trees = &trees[group];
        let hit = cache.map_or(NO_HIT, |cache| cache.hits[index]);
        if hit != NO_HIT {
            trees[0].write(bits, 280 + usize::from(hit));
            continue;
        }
        match token {
            Token::Literal(pixel) => {
                for (channel, value) in channels(pixel).into_iter().enumerate() {
                    trees[channel].write(bits, value);
                }
            }
            Token::Copy { length, distance } => {
                let (symbol, width, extra) = prefix(u32::from(length));
                trees[0].write(bits, 256 + symbol);
                put_extra(bits, extra, width);
                let (symbol, width, extra) = prefix(distance);
                trees[4].write(bits, symbol);
                put_extra(bits, extra, width);
            }
        }
    }
}

pub(super) struct ImageStream {
    candidate: Candidate,
    tokens: Vec<Token>,
    groups: Option<Groups>,
    cache: Option<ColorCache>,
}

impl ImageStream {
    pub(super) fn byte_len(&self) -> usize {
        self.candidate.total_bits.div_ceil(8)
    }

    pub(super) fn smaller(self, other: Self) -> Self {
        if other.byte_len().div_ceil(2) < self.byte_len().div_ceil(2) {
            other
        } else {
            self
        }
    }

    pub(super) fn write(self) -> BitWriter {
        let Candidate {
            mut header,
            trees,
            total_bits,
        } = self.candidate;
        write_tokens(
            &mut header,
            &self.tokens,
            &trees,
            self.groups.as_ref(),
            self.cache.as_ref(),
        );
        debug_assert_eq!(
            header.output.len() * 8 + usize::from(header.bits),
            total_bits
        );
        header
    }
}

pub(super) fn prepare_image(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    kind: ImageKind,
) -> ImageStream {
    let main = !matches!(kind, ImageKind::Subimage);
    let mixed = matches!(kind, ImageKind::MixedResiduals) && pixels.len() <= 1024 * 1024;
    let tokens = match kind {
        ImageKind::PhotoResiduals | ImageKind::AlphaResiduals => {
            tokens::<false, true, 8, 15, false>(pixels, width)
        }
        ImageKind::SmoothResiduals => tokens::<false, true, 8, 18, false>(pixels, width),
        ImageKind::RunResiduals | ImageKind::SmoothRunResiduals => {
            tokens::<false, true, 8, 18, true>(pixels, width)
        }
        ImageKind::MixedResiduals => tokens::<false, true, 4, 14, false>(pixels, width),
        ImageKind::OpaqueResiduals => tokens::<false, true, 3, 0, false>(pixels, width),
        ImageKind::Indexed => tokens::<true, false, 2, 0, false>(pixels, width),
        ImageKind::IndexedRuns => run_tokens(pixels, width),
        ImageKind::Subimage | ImageKind::Pixels | ImageKind::SubtractGreen => {
            tokens::<false, false, 3, 0, false>(pixels, width)
        }
    };
    let (mut counts, extra_bits) = frequencies(&tokens, None);
    let mut chosen = candidate(header.clone(), &counts, extra_bits, main, None, None);
    let mut use_groups = false;
    let mut chosen_cache = None;
    let mut groups = None;
    if main && pixels.len() >= 4096 {
        let height = pixels.len() / width;
        groups = if matches!(kind, ImageKind::MixedResiduals) {
            Groups::new::<true>(&tokens, width, height)
        } else {
            Groups::new::<false>(&tokens, width, height)
        };
        if let Some(groups) = groups.as_ref() {
            let (group_counts, extra_bits) = frequencies(&tokens, Some(groups));
            let grouped = candidate(
                header.clone(),
                &group_counts,
                extra_bits,
                true,
                Some(groups),
                None,
            );
            if grouped.total_bits < chosen.total_bits {
                chosen = grouped;
                counts = group_counts;
                use_groups = true;
            }
        }
        let photo = matches!(
            kind,
            ImageKind::PhotoResiduals
                | ImageKind::AlphaResiduals
                | ImageKind::MixedResiduals
                | ImageKind::SmoothResiduals
                | ImageKind::SmoothRunResiduals
        );
        let [small, large] = if photo {
            cache_options::<8>(&tokens, pixels)
        } else {
            cache_options::<9>(&tokens, pixels)
        };
        // Skip building the larger Huffman alphabet when its extra hits
        // are sparse. Each large-cache bucket is part of a small-cache bucket.
        let min_extra_hits = tokens.len() / if photo { 32 } else { 16 };
        let try_large = large.hit_count - small.hit_count > min_extra_hits;
        let caches = [
            (small.hit_count >= 16).then_some(small),
            (try_large && large.hit_count >= 16).then_some(large),
        ];
        let chosen_groups = if use_groups { groups.as_ref() } else { None };
        let cache_counts = cached_frequencies(
            &counts,
            &tokens,
            chosen_groups,
            caches.each_ref().map(Option::as_ref),
        );
        for (cache, cache_counts) in caches
            .into_iter()
            .flatten()
            .zip(cache_counts.into_iter().flatten())
        {
            let cached = candidate(
                header.clone(),
                &cache_counts,
                extra_bits,
                true,
                chosen_groups,
                Some(&cache),
            );
            if cached.total_bits < chosen.total_bits {
                chosen = cached;
                chosen_cache = Some((cache, cache_counts));
            }
        }
    }
    let (cache, counts) = match chosen_cache {
        Some((cache, cache_counts)) => (Some(cache), cache_counts),
        None => (None, counts),
    };
    let initial = ImageStream {
        candidate: chosen,
        tokens,
        groups: if use_groups { groups } else { None },
        cache,
    };
    if mixed {
        reparse::refine_mixed(header, pixels, width, initial, counts, extra_bits)
    } else if pixels.len() <= 1024 * 1024
        && (matches!(kind, ImageKind::AlphaResiduals)
            || (matches!(kind, ImageKind::PhotoResiduals)
                && initial.tokens.len() <= pixels.len() / 4
                && reparse::has_sparse_residuals(pixels))
            || (matches!(kind, ImageKind::SubtractGreen)
                && initial.groups.is_none()
                && initial.cache.is_some()
                && initial.tokens.len() >= 1024
                && initial.tokens.len() <= pixels.len() / 16))
    {
        reparse::refine_short_copies(header, pixels, width, initial)
    } else if matches!(
        kind,
        ImageKind::SmoothResiduals | ImageKind::SmoothRunResiduals
    ) && pixels.len() <= 1024 * 1024
        && reparse::has_sparse_residuals(pixels)
    {
        reparse::refine_photo(header, pixels, width, initial)
    } else {
        initial
    }
}

/// Runs the full-cost parse on the selected main image.
pub(super) fn refine_final(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    kind: ImageKind,
    stream: ImageStream,
) -> ImageStream {
    if pixels.len() > TRACE_MAX_PIXELS {
        return stream;
    }
    // Photographs gain little from fixed nearby distances. Small rasters
    // can afford more of them.
    let near_count = if matches!(
        kind,
        ImageKind::PhotoResiduals | ImageKind::SmoothResiduals | ImageKind::SmoothRunResiduals
    ) {
        24
    } else if pixels.len() <= 160 * 1024 {
        32
    } else {
        24
    };
    trace::refine(header, pixels, width, stream, near_count)
}

pub(super) fn write_image(bits: &mut BitWriter, pixels: &[u32], width: usize, kind: ImageKind) {
    *bits = prepare_image(std::mem::take(bits), pixels, width, kind).write();
}
