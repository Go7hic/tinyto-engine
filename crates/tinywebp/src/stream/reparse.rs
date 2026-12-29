use super::{
    ABSENT, BitWriter, ColorCache, Frequencies, ImageStream, MAX_MATCH, NO_HIT, Token, Tree,
    candidate, frequencies_with_cache, plane_codes, prefix, token_len,
};

const MIXED_WINDOW: usize = 1 << 16;
const PHOTO_WINDOW: usize = 1 << 18;
const SMALL_CACHE_BITS: u8 = 2;
const MAX_PROBES: usize = 6;
const SEARCH_LENGTH: usize = 512;

pub(crate) fn has_sparse_residuals(pixels: &[u32]) -> bool {
    let samples = pixels.iter().step_by(257);
    let count = samples.len();
    samples.filter(|&&pixel| pixel == 0).count() * 4 >= count * 3
}

fn try_small_cache(pixels: &[u32], initial: &ImageStream) -> bool {
    if initial.cache.is_none() {
        return false;
    }
    let samples = pixels.iter().step_by(257);
    let count = samples.len();
    samples.filter(|&&pixel| pixel == 0).count() * 100 >= count * 78
}

fn symbol_cost(tree: &Tree, symbol: usize) -> u32 {
    match tree.huffman.lengths.get(symbol).copied().unwrap_or(0) {
        0 => 14, // Allow symbols absent from the first pass at a conservative cost.
        _ if tree.symbols == 1 => 0,
        length => u32::from(length),
    }
}

struct Prices {
    green: Vec<u8>,
    rgb_alpha: [[u8; 256]; 3],
    distance: [u8; 40],
    length: [u8; MAX_MATCH + 1],
    zero: u32,
}
impl Prices {
    fn new(trees: &[Tree; 5]) -> Self {
        let mut prices = Self {
            zero: 0,
            green: (0..trees[0].huffman.lengths.len())
                .map(|s| symbol_cost(&trees[0], s) as u8)
                .collect(),
            rgb_alpha: std::array::from_fn(|ch| {
                std::array::from_fn(|s| symbol_cost(&trees[ch + 1], s) as u8)
            }),
            length: std::array::from_fn(|i| {
                let (s, n, _) = prefix(i.max(1) as u32);
                symbol_cost(&trees[0], 256 + s) as u8 + n
            }),
            distance: std::array::from_fn(|s| symbol_cost(&trees[4], s) as u8),
        };
        prices.zero = prices.literal(0);
        prices
    }
    fn literal(&self, pixel: u32) -> u32 {
        let [b, g, r, a] = pixel.to_le_bytes().map(usize::from);
        u32::from(self.green[g])
            + u32::from(self.rgb_alpha[0][r])
            + u32::from(self.rgb_alpha[1][b])
            + u32::from(self.rgb_alpha[2][a])
    }
}
// A copy step uses 20 bits for its distance. A literal stores its cache slot.
const STEP_BITS: u32 = 20;
const STEP_MASK: u32 = (1 << STEP_BITS) - 1;
struct CacheState {
    slots: Vec<u32>,
    cache_bits: u8,
}

impl CacheState {
    fn new(cache_bits: u8) -> Self {
        Self {
            slots: vec![0; 1 << cache_bits],
            cache_bits,
        }
    }

    fn cache_hit(&mut self, pixel: u32) -> Option<usize> {
        if self.cache_bits == 0 {
            return None;
        }
        let slot = (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - self.cache_bits)) as usize;
        let hit = self.slots[slot] == pixel;
        self.slots[slot] = pixel;
        hit.then_some(slot)
    }

    fn finish<const N: usize>(
        self,
        pixels: &[u32],
        steps: &[[u32; N]],
        index: usize,
    ) -> (Vec<Token>, Option<ColorCache>) {
        let mut tokens = Vec::new();
        let mut cache = ColorCache {
            bits: self.cache_bits,
            hits: Vec::new(),
            hit_count: 0,
        };
        let mut position = pixels.len();
        while position != 0 {
            let step = steps[position][index];
            let length = (step >> STEP_BITS) as u16 + 1;
            let symbol = step & STEP_MASK;
            position -= usize::from(length);
            let (token, hit) = if length == 1 {
                (Token::Literal(pixels[position]), symbol as u16)
            } else {
                (
                    Token::Copy {
                        length,
                        distance: symbol,
                    },
                    NO_HIT,
                )
            };
            tokens.push(token);
            cache.hits.push(hit);
            cache.hit_count += usize::from(hit != NO_HIT);
        }
        tokens.reverse();
        cache.hits.reverse();
        (tokens, (cache.hit_count != 0).then_some(cache))
    }
}

fn parse<const N: usize, const WIDE: bool, const SHORT_COPIES: bool>(
    pixels: &[u32],
    width: usize,
    initial: &ImageStream,
) -> [(Vec<Token>, Option<ColorCache>); N] {
    let window = if WIDE { PHOTO_WINDOW } else { MIXED_WINDOW };
    // The wide photo search probes sparsely and can measure neighbors on demand.
    let mut neighbors = if WIDE {
        Vec::new()
    } else {
        vec![[0u16; 2]; pixels.len() + 1]
    };
    if !WIDE {
        for i in (width..pixels.len()).rev() {
            let [left, top] = neighbors[i + 1];
            neighbors[i] = [
                if pixels[i] == pixels[i - 1] {
                    (left + 1).min(SEARCH_LENGTH as u16)
                } else {
                    0
                },
                if pixels[i] == pixels[i - width] {
                    (top + 1).min(SEARCH_LENGTH as u16)
                } else {
                    0
                },
            ];
        }
        for i in (1..width.min(pixels.len())).rev() {
            if pixels[i] == pixels[i - 1] {
                neighbors[i][0] = (neighbors[i + 1][0] + 1).min(SEARCH_LENGTH as u16);
            }
        }
    }
    let plane = plane_codes(width);
    let group_map = initial.groups.as_ref().map(|groups| {
        let columns = width.div_ceil(1 << groups.tile_bits);
        (groups, columns)
    });
    let prices: Vec<_> = initial.candidate.trees.iter().map(Prices::new).collect();
    let original_bits = initial.cache.as_ref().map_or(0, |cache| cache.bits);
    let mut caches: [CacheState; N] = std::array::from_fn(|index| {
        let bits = if index == 0 {
            original_bits
        } else {
            SMALL_CACHE_BITS
        };
        CacheState::new(bits)
    });
    // The cache variants share the same copy edges and update the same positions.
    let mut costs = vec![[u32::MAX; N]; pixels.len() + 1];
    costs[0] = [0; N];
    let mut steps = vec![[u32::from(NO_HIT); N]; pixels.len() + 1];
    let mut heads = vec![ABSENT; 1 << 16];
    let mut matched_until = vec![0u32; window];
    // The photo pass considers only the latest entry for each hash.
    let mut links = if WIDE {
        Vec::new()
    } else {
        vec![ABSENT; window]
    };
    let mut baseline = initial.tokens.iter().copied();
    let mut initial_end = 0;
    let mut row = 0;
    let mut row_start = 0;
    let mut group_row = 0;
    for (i, &pixel) in pixels.iter().enumerate() {
        if i == row_start + width {
            row += 1;
            row_start = i;
            if let Some((groups, columns)) = group_map {
                group_row = (row >> groups.tile_bits) * columns;
            }
        }
        let id = group_map.map_or(0, |(groups, _)| {
            let block = group_row + ((i - row_start) >> groups.tile_bits);
            (groups.labels[block] >> 8) as usize & 255
        });
        let prices = &prices[id];
        let literal = if pixel == 0 {
            prices.zero
        } else {
            prices.literal(pixel)
        };
        let here = costs[i];
        for (index, cache) in caches.iter_mut().enumerate() {
            // Cache state follows decoded pixels and is independent of the path.
            let hit = cache.cache_hit(pixel).and_then(|slot| {
                let cost = if index == 0 {
                    u32::from(prices.green[280 + slot])
                } else {
                    4
                };
                (cost <= literal).then_some((slot as u32, cost))
            });
            let (symbol, cost) = hit.unwrap_or((u32::from(NO_HIT), literal));
            let cost = here[index] + cost;
            if cost < costs[i + 1][index] {
                costs[i + 1][index] = cost;
                steps[i + 1][index] = symbol;
            }
        }
        let mut copy = |length: usize, distance: u32, distance_cost: u32| {
            let cost = u32::from(prices.length[length]) + distance_cost;
            let ends = &mut costs[i + length];
            let cost = here.map(|c| c + cost);
            debug_assert!(distance <= STEP_MASK && length <= MAX_MATCH);
            let step = ((length as u32 - 1) << STEP_BITS) | distance;
            for index in 0..N {
                if cost[index] < ends[index] {
                    ends[index] = cost[index];
                    steps[i + length][index] = step;
                }
            }
        };
        let at_boundary = i == initial_end;
        if at_boundary {
            let token = baseline.next().unwrap();
            initial_end += token_len(token);
            if let Token::Copy { length, distance } = token {
                let (symbol, extra, _) = prefix(distance);
                copy(
                    usize::from(length),
                    distance,
                    u32::from(prices.distance[symbol] + extra),
                );
            }
        }
        if i + 3 > pixels.len() {
            continue;
        }
        let hash = pixels[i].wrapping_mul(0x9e37_79b1)
            ^ pixels[i + 1].rotate_left(13)
            ^ pixels[i + 2].wrapping_mul(0x85eb_ca6b).rotate_left(19);
        let key = ((hash ^ (hash >> 16)) as usize) & (heads.len() - 1);
        let mut prior = heads[key];
        // Search at first-pass boundaries and near the end of their copies.
        // A sparse sample inside long copies exposes alternative split points.
        let search = if WIDE {
            at_boundary || i % 256 == 0
        } else {
            at_boundary || initial_end - i <= 8 || i % 32 == 0
        };
        if search || (SHORT_COPIES && i % 8 == 0) {
            let limit = (pixels.len() - i).min(SEARCH_LENGTH);
            let mut longest = 2;
            let mut cheapest = u32::MAX;
            let mut consider = |distance: usize, known_length: Option<usize>| {
                let start = i - distance;
                if known_length.is_none() && pixels[start..start + 3] != pixels[i..i + 3] {
                    return;
                }
                let code = match plane.get(distance) {
                    Some(&code) if code != 0 => u32::from(code),
                    _ => distance as u32 + 120,
                };
                let (ds, de, _) = prefix(code);
                let cost = u32::from(prices.distance[ds]) + u32::from(de);
                if cost >= cheapest
                    && (longest == limit || pixels[start + longest] != pixels[i + longest])
                {
                    return;
                }
                let length = known_length.map_or_else(
                    || {
                        // At this distance, any still-overlapping suffix
                        // from a previous probe is already verified.
                        let from = (matched_until[distance] as usize)
                            .saturating_sub(i)
                            .clamp(3, limit);
                        let n = from
                            + super::match_len(
                                &pixels[start + from..start + limit],
                                &pixels[i + from..i + limit],
                            );
                        matched_until[distance] = (i + n) as u32;
                        n
                    },
                    |length| length.min(limit),
                );
                if length <= longest && cost >= cheapest {
                    return;
                }
                if length > longest {
                    longest = length;
                    cheapest = cost;
                } else if length == longest {
                    cheapest = cheapest.min(cost);
                }
                copy(length, code, cost);
                if length >= 6 {
                    copy(length - 1, code, cost);
                }
                if SHORT_COPIES {
                    // Short copies expose useful split points without
                    // visiting every endpoint of a long match.
                    for short in 3..=(length - 1).min(8) {
                        if length < 6 || short != length - 1 {
                            copy(short, code, cost);
                        }
                    }
                }
            };
            if WIDE {
                if i >= 1 {
                    consider(1, None);
                }
                if i >= width {
                    consider(width, None);
                }
            } else {
                if neighbors[i][0] >= 3 {
                    consider(1, Some(usize::from(neighbors[i][0])));
                }
                if neighbors[i][1] >= 3 {
                    consider(width, Some(usize::from(neighbors[i][1])));
                }
            }
            for _ in 0..if WIDE { 1 } else { MAX_PROBES } {
                if prior == ABSENT || i - prior as usize >= window {
                    break;
                }
                let distance = i - prior as usize;
                if !WIDE {
                    prior = links[prior as usize & (window - 1)];
                }
                if distance != 1 && distance != width {
                    consider(distance, None);
                }
            }
        }
        if !WIDE {
            links[i & (window - 1)] = heads[key];
        }
        heads[key] = i as u32;
    }

    let mut caches = caches.into_iter();
    std::array::from_fn(|index| caches.next().unwrap().finish(pixels, &steps, index))
}

pub(super) fn rebuild(
    header: BitWriter,
    width: usize,
    initial: &ImageStream,
    tokens: Vec<Token>,
    cache: Option<ColorCache>,
) -> (ImageStream, Frequencies, usize) {
    let mut groups = initial.groups.clone();
    if let Some(groups) = &mut groups {
        groups.assign_tokens(&tokens, width);
    }
    let groups_ref = groups.as_ref();
    let (counts, extra_bits) = frequencies_with_cache(&tokens, groups_ref, cache.as_ref());
    let candidate = candidate(
        header,
        &counts,
        extra_bits,
        true,
        groups_ref,
        cache.as_ref(),
    );
    (
        ImageStream {
            candidate,
            tokens,
            groups,
            cache,
        },
        counts,
        extra_bits,
    )
}

pub(super) fn refine_mixed(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    initial: ImageStream,
    initial_counts: Frequencies,
    initial_extra: usize,
) -> ImageStream {
    let (normal, small) = if try_small_cache(pixels, &initial) {
        let [normal, small] = parse::<2, false, true>(pixels, width, &initial);
        (normal, Some(small))
    } else {
        let [normal] = parse::<1, false, true>(pixels, width, &initial);
        (normal, None)
    };
    let small =
        small.map(|(tokens, cache)| rebuild(header.clone(), width, &initial, tokens, cache));
    let (tokens, cache) = normal;
    let (refined, counts, extra) = rebuild(header.clone(), width, &initial, tokens, cache);
    let (selected, counts, extra) =
        if refined.byte_len().div_ceil(2) < initial.byte_len().div_ceil(2) {
            (refined, counts, extra)
        } else {
            (initial, initial_counts, initial_extra)
        };
    let selected = super::merge::refine(header.clone(), width, selected, counts, extra);
    if let Some((stream, counts, extra)) = small {
        selected.smaller(super::merge::refine(header, width, stream, counts, extra))
    } else {
        selected
    }
}

pub(super) fn refine_photo(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    initial: ImageStream,
) -> ImageStream {
    let [(tokens, cache)] = parse::<1, true, false>(pixels, width, &initial);
    let (refined, _, _) = rebuild(header, width, &initial, tokens, cache);
    initial.smaller(refined)
}

pub(super) fn refine_short_copies(
    header: BitWriter,
    pixels: &[u32],
    width: usize,
    initial: ImageStream,
) -> ImageStream {
    let [(tokens, cache)] = parse::<1, false, true>(pixels, width, &initial);
    let (refined, _, _) = rebuild(header, width, &initial, tokens, cache);
    initial.smaller(refined)
}
