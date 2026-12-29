//! Cost-based LZ77 parsing for byte archives.

use super::*;

const GROUP_BYTES: usize = 3 * BLOCK_SIZE;
const HASH_BITS: u32 = 16;
const NONE: u32 = u32::MAX;
const LOOKAHEAD: usize = 512;
const LOOKAHEAD_MASK: usize = LOOKAHEAD - 1;
const LOOKAHEAD_BITS: u32 = LOOKAHEAD.ilog2();
// A DEFLATE length symbol covers at most 32 lengths, so spans of 1 through 32 suffice.
const LENGTH_RANGE_LEVELS: usize = 6;
const LENGTH_LIMITS: [usize; 29] = {
    let mut limits = [MAX_MATCH; 29];
    let mut code = 0;
    while code + 1 < LENGTH_BASE.len() {
        limits[code] = LENGTH_BASE[code + 1] as usize - 1;
        code += 1;
    }
    limits
};
// Starts of the two overlapping spans and their level for each complete length symbol.
const LENGTH_RANGES: [(usize, usize, usize); 29] = {
    let mut ranges = [(0, 0, 0); 29];
    let mut code = 0;
    while code < ranges.len() {
        let first = LENGTH_BASE[code] as usize;
        let last = LENGTH_LIMITS[code];
        let level = (last - first + 1).ilog2() as usize;
        ranges[code] = (first, last + 1 - (1 << level), level);
        code += 1;
    }
    ranges
};
static DISTANCE_CODES: [u8; WINDOW + 1] = {
    let mut codes = [0; WINDOW + 1];
    let mut distance = 1;
    while distance <= WINDOW {
        codes[distance] = distance_symbol(distance).code as u8;
        distance += 1;
    }
    codes
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Smart,
    Archive,
    /// Tuned fast profile for standalone ZIP entries (8-probe search, fast cuts).
    ZipFast,
    /// Tuned archive profile for standalone ZIP entries (192-probe, 8-pass damped DP).
    ZipArchive,
}

impl Effort {
    fn search(self) -> (usize, usize) {
        match self {
            Self::Fast => (16, 2),
            Self::Smart => (32, 3),
            Self::Archive => (128, 4),
            Self::ZipFast => (8, 2),
            Self::ZipArchive => (192, 8),
        }
    }

    fn is_fast(self) -> bool {
        matches!(self, Self::Fast | Self::ZipFast)
    }

    fn is_archive(self) -> bool {
        matches!(self, Self::Archive | Self::ZipArchive)
    }
}

/// Encodes raw DEFLATE. An input whose existing stream is nearly as large
/// as its decoded bytes can use larger blocks to amortize Huffman tables.
pub fn compress(input: &[u8], effort: Effort, mostly_literal: bool) -> Vec<u8> {
    compress_groups(input, effort, mostly_literal, FinalPass::None)
}

#[derive(Clone, Copy)]
enum FinalPass {
    None,
    Huffman,
    FinerCuts,
    IndexedRows(usize),
    JoinGroups,
}

struct MatchedGroup {
    blocks: Vec<Segment>,
    tokens: Vec<Token>,
}

struct PackedGroup {
    stream: BitWriter,
    stored: bool,
    matches: Option<MatchedGroup>,
}

impl From<(BitWriter, bool)> for PackedGroup {
    fn from((stream, stored): (BitWriter, bool)) -> Self {
        Self {
            stream,
            stored,
            matches: None,
        }
    }
}

fn compress_groups(
    input: &[u8],
    effort: Effort,
    mostly_literal: bool,
    final_pass: FinalPass,
) -> Vec<u8> {
    if input.is_empty() {
        return compress_raw(input);
    }
    let tar_splits = tar_boundaries(input);
    let mut writer = BitWriter::default();
    let quick = !effort.is_archive();
    let group_size = if mostly_literal { 300_000 } else { GROUP_BYTES };
    let groups = input.len().div_ceil(group_size);
    let join_cap = if effort == Effort::ZipArchive {
        1024 * 1024
    } else {
        512 * 1024
    };
    let final_pass =
        if matches!(final_pass, FinalPass::FinerCuts) && groups > 1 && input.len() <= join_cap {
            FinalPass::JoinGroups
        } else {
            final_pass
        };
    let prepare = |group: usize| {
        let start = group * group_size;
        let end = (start + group_size).min(input.len());
        let packed = if mostly_literal {
            let cache = MatchCache::new(input, start, end, 64);
            let base = &input[start..end];
            let mut literal = [8 * PRICE_SCALE as u16; 286];
            literal[257..].fill(9 * PRICE_SCALE as u16);
            let distance = [4 * PRICE_SCALE as u16; 30];
            let mut decisions = Vec::with_capacity(base.len());
            let tokens = shortest_with_scratch(
                base,
                &cache,
                0,
                &literal,
                &distance,
                false,
                &mut decisions,
            );
            let (best, counts) =
                refine(base, &cache, 0, &tokens, 4, InitialPrices::Adaptive, quick);
            let tokens = best.unwrap_or(tokens);
            let segment = Segment {
                end,
                token_end: tokens.len(),
                counts,
            };
            PackedGroup::from(write_plan(input, start, &[segment], &tokens, false))
        } else {
            let stride = if effort.is_fast() {
                8 << 10
            } else {
                4 << 10
            };
            let near = tar_splits.partition_point(|&pos| pos < start + 512);
            let far = tar_splits.partition_point(|&pos| pos < end - (end - start).min(512));
            let anchors = &tar_splits[near.min(far)..far];
            prepare_group(input, start, end, effort, anchors, stride, final_pass)
        };
        packed
    };
    #[cfg(feature = "parallel")]
    let parts: Vec<PackedGroup> = {
        use rayon::prelude::*;
        if groups > 1 && rayon::current_num_threads() > 1 {
            (0..groups).into_par_iter().map(prepare).collect()
        } else {
            (0..groups).map(prepare).collect()
        }
    };
    #[cfg(not(feature = "parallel"))]
    let parts: Vec<PackedGroup> = (0..groups).map(prepare).collect();
    // Stored DEFLATE blocks align to bytes. Groups made entirely of Huffman
    // blocks can be spliced without adding an alignment block.
    let mut group_matches = Vec::new();
    for part in parts {
        let chunk = part.stream;
        group_matches.extend(part.matches);
        if part.stored && writer.bits != 0 {
            BlockEncoding::Stored.write(&mut writer, &[], &[], false);
        }
        writer.put_bytes(&chunk.output);
        if chunk.bits != 0 {
            writer.put(chunk.pending as u16, chunk.bits);
        }
    }
    writer.align();
    if group_matches.len() == groups {
        let alternative = join_groups(input, group_matches.into_iter());
        if alternative.len() < writer.output.len() {
            return alternative;
        }
    }
    if input.len() + 5 * input.len().div_ceil(BLOCK_SIZE) < writer.output.len() {
        let mut stored = BitWriter::default();
        let mut chunks = input.chunks(BLOCK_SIZE).peekable();
        while let Some(chunk) = chunks.next() {
            BlockEncoding::Stored.write(&mut stored, chunk, &[], chunks.peek().is_none());
        }
        return stored.output;
    }
    writer.output
}

/// Encodes an archive entry. Smart can refit the chosen blocks using their
/// Huffman model. Short Fast entries use one block, while short Archive
/// entries can give extra attention to the edges.
pub fn compress_entry(input: &[u8], effort: Effort, fine_edges: bool) -> Vec<u8> {
    if effort == Effort::Smart {
        return compress_groups(input, effort, false, FinalPass::Huffman);
    }
    if input.is_empty() || input.len() > WINDOW || (effort.is_archive() && !fine_edges) {
        let final_pass = if effort.is_archive() {
            FinalPass::FinerCuts
        } else {
            FinalPass::None
        };
        return compress_groups(input, effort, false, final_pass);
    }
    let mut writer = if effort.is_archive() {
        // Short file headers and trailers can benefit from a separate Huffman table.
        let mut anchors = [16, 32, 64, 128, 256]
            .into_iter()
            .flat_map(|size| [size, input.len().saturating_sub(size)])
            .filter(|&size| (1..input.len()).contains(&size))
            .collect::<Vec<_>>();
        anchors.sort_unstable();
        anchors.dedup();
        prepare_group(
            input,
            0,
            input.len(),
            effort,
            &anchors,
            256,
            FinalPass::FinerCuts,
        )
        .stream
    } else {
        let (probes, passes) = effort.search();
        let cache = MatchCache::new(input, 0, input.len(), probes);
        let seed = greedy_weighted(input, &cache);
        let (best, counts) = refine(
            input,
            &cache,
            0,
            &seed,
            passes,
            InitialPrices::Adaptive,
            true,
        );
        let tokens = best.unwrap_or(seed);
        let segment = Segment {
            end: input.len(),
            token_end: tokens.len(),
            counts,
        };
        write_plan(input, 0, &[segment], &tokens, false).0
    };
    writer.align();
    writer.output
}

pub(crate) fn compress_indexed_rows(input: &[u8], line: usize) -> Vec<u8> {
    let mut writer = prepare_group(
        input,
        0,
        input.len(),
        Effort::Smart,
        &[],
        4096,
        FinalPass::IndexedRows(line),
    )
    .stream;
    writer.align();
    writer.output
}

fn write_plan(
    input: &[u8],
    mut start: usize,
    segments: &[Segment],
    tokens: &[Token],
    compact_headers: bool,
) -> (BitWriter, bool) {
    let mut writer = BitWriter::default();
    let mut stored = false;
    let mut first_token = 0;
    for segment in segments {
        let size = segment.end - start;
        let before = usize::from(writer.bits);
        let (bits, mut block) = BlockEncoding::choose_bounded(&segment.counts, size, before);
        match &mut block {
            BlockEncoding::Dynamic(dynamic) => dynamic.refine_header(),
            _ => {
                if let Some(mut dynamic) = DynamicBlock::new(&segment.counts, true)
                    .filter(|d| d.bits + before <= bits + 128)
                {
                    dynamic.refine_header();
                    if dynamic.bits + before < bits {
                        block = BlockEncoding::Dynamic(dynamic);
                    }
                }
            }
        }
        if compact_headers {
            let normal_bits = match &block {
                BlockEncoding::Dynamic(tree) => before + tree.bits,
                _ => bits,
            };
            if let Some(tree) = compact_tree(&segment.counts, normal_bits - before) {
                block = BlockEncoding::Dynamic(tree);
            }
        }
        stored |= matches!(block, BlockEncoding::Stored);
        block.write(
            &mut writer,
            &input[start..segment.end],
            &tokens[first_token..segment.token_end],
            segment.end == input.len(),
        );
        start = segment.end;
        first_token = segment.token_end;
    }
    (writer, stored)
}

fn compact_tree(counts: &Counts, limit: usize) -> Option<DynamicBlock> {
    let mut weights = counts.clone();
    let mut changed = false;
    for symbols in [&mut weights.literals[..], &mut weights.distances[..]] {
        let mut end = 0;
        while end < symbols.len() {
            let start = end;
            let first = symbols[start];
            end += 1;
            if first == 0 {
                continue;
            }
            let tolerance = (first / 8).max(1);
            while end < symbols.len()
                && symbols[end] != 0
                && symbols[end].abs_diff(first) <= tolerance
            {
                end += 1;
            }
            let run = &mut symbols[start..end];
            if run.len() >= 3 {
                let length = run.len() as u32;
                let mean = (run.iter().sum::<u32>() + length / 2) / length;
                changed |= run.iter().any(|&weight| weight != mean);
                run.fill(mean);
            }
        }
    }
    if !changed {
        return None;
    }
    // Similar neighboring frequencies can give runs of equal code lengths.
    // Evaluate the resulting tree against the real token histogram.
    let mut tree = DynamicBlock::new(&weights, true)?;
    tree.bits -= weights.encoded_bits(&tree.literals, &tree.distances);
    tree.bits += counts.encoded_bits(&tree.literals, &tree.distances);
    tree.refine_header();
    (tree.bits < limit).then_some(tree)
}

#[derive(Clone, Copy)]
struct Copy {
    length_and_code: u16,
    distance: u16,
}

impl Copy {
    // DEFLATE uses nine bits for a length, leaving room for its distance symbol
    // in this entry. Price refinements can reuse the symbol without another lookup.
    const LENGTH_BITS: u32 = 9;
    const LENGTH_MASK: u16 = (1 << Self::LENGTH_BITS) - 1;

    fn new(length: u16, distance: u16) -> Self {
        let code = u16::from(DISTANCE_CODES[usize::from(distance)]);
        Self {
            length_and_code: length | (code << Self::LENGTH_BITS),
            distance,
        }
    }

    fn length(self) -> u16 {
        self.length_and_code & Self::LENGTH_MASK
    }

    fn code(self) -> usize {
        usize::from(self.length_and_code >> Self::LENGTH_BITS)
    }
}

struct MatchCache {
    matches: Vec<Copy>,
    // A group has at most 300,000 positions and at most 129 matches per position.
    ends: Vec<u32>,
}

impl MatchCache {
    fn new(input: &[u8], start: usize, end: usize, probes: usize) -> Self {
        Self::with_matches::<false>(input, start, end, probes, 0)
    }

    fn with_matches<const SCANLINES: bool>(
        input: &[u8],
        start: usize,
        end: usize,
        probes: usize,
        line: usize,
    ) -> Self {
        let first = start.saturating_sub(WINDOW);
        let input = &input[first..end];
        let start = start - first;
        let end = input.len();
        let hash = |prefix: u32| (prefix.wrapping_mul(0x9e37_79b1) >> (32 - HASH_BITS)) as usize;
        let mut cache = Self {
            matches: Vec::with_capacity(end - start),
            ends: Vec::with_capacity(end - start + 1),
        };
        cache.ends.push(0);
        let mut three = vec![[NONE; 2]; 1 << HASH_BITS];
        let mut tree = MatchTree {
            roots: vec![NONE; 1 << HASH_BITS],
            nodes: vec![[NONE; 2]; end.min(WINDOW)],
        };
        for position in 0..end {
            let remaining = end - position;
            if remaining >= 3 {
                let word = if remaining >= 4 {
                    u32::from_le_bytes(input[position..position + 4].try_into().unwrap())
                } else {
                    u32::from_le_bytes([
                        input[position],
                        input[position + 1],
                        input[position + 2],
                        0,
                    ])
                };
                let prefix = word & 0x00ff_ffff;
                let slot = &mut three[hash(prefix)];
                let priors = *slot;
                *slot = [position as u32, priors[0]];
                let oldest = position.saturating_sub(WINDOW);
                if position >= start {
                    for prior in priors {
                        let prior = prior as usize;
                        if (oldest..position).contains(&prior)
                            && input[prior..prior + 3] == input[position..position + 3]
                        {
                            cache.matches.push(Copy::new(3, (position - prior) as u16));
                            break;
                        }
                    }
                }
                if remaining >= 4 {
                    let key = hash(word);
                    let previous_codes = *cache.ends.last().unwrap() as usize;
                    tree.insert(input, position, key, probes, |length, distance| {
                        if position >= start {
                            cache.record(previous_codes, length, distance);
                        }
                    });
                    if SCANLINES && position >= start {
                        let limit = remaining.min(MAX_MATCH);
                        for distance in [line, 2 * line, 3 * line] {
                            if distance > WINDOW || distance > position {
                                break;
                            }
                            let prior = position - distance;
                            if input[prior..prior + 4] != input[position..position + 4] {
                                continue;
                            }
                            let code = distance_symbol(distance).code;
                            let longest = cache.matches[previous_codes..]
                                .iter()
                                .filter(|item| item.code() == code)
                                .map(|item| usize::from(item.length()))
                                .max()
                                .unwrap_or(3);
                            // The extra match cannot improve this distance code unless it
                            // also matches the byte immediately after its current best length.
                            if longest >= limit
                                || input[prior + longest] != input[position + longest]
                            {
                                continue;
                            }
                            let length = matching(input, prior, position, 4, limit);
                            if length > longest {
                                cache.record(previous_codes, length, distance);
                            }
                        }
                    }
                }
            }
            if position >= start {
                cache.ends.push(cache.matches.len() as u32);
            }
        }
        cache
    }

    fn at(&self, at: usize) -> &[Copy] {
        &self.matches[self.ends[at] as usize..self.ends[at + 1] as usize]
    }

    fn record(&mut self, start: usize, len: usize, distance: usize) {
        let found = Copy::new(len as u16, distance as u16);
        if let Some(last) = self.matches[start..]
            .last_mut()
            .filter(|last| last.code() == found.code())
        {
            if last.length() < found.length() {
                *last = found;
            }
        } else {
            self.matches.push(found);
        }
    }
}

struct MatchTree {
    roots: Vec<u32>,
    nodes: Vec<[u32; 2]>,
}

impl MatchTree {
    fn insert(
        &mut self,
        input: &[u8],
        position: usize,
        key: usize,
        probes: usize,
        mut record: impl FnMut(usize, usize),
    ) {
        let limit = (input.len() - position).min(MAX_MATCH);
        let mut pointer = std::mem::replace(&mut self.roots[key], position as u32);
        let root = position % WINDOW;
        let mut lower = (root, 0);
        let mut upper = (root, 1);
        let mut shared_lower = 0;
        let mut shared_upper = 0;
        for _ in 0..probes {
            if pointer == NONE {
                break;
            }
            let prior = pointer as usize;
            let distance = position - prior;
            if distance > WINDOW {
                break;
            }
            let shared = shared_lower.min(shared_upper);
            let length = matching(input, prior, position, shared, limit);
            if length >= 4 {
                record(length, distance);
            }
            // The overwritten ring entry cannot have children in the window.
            if distance == WINDOW {
                break;
            }
            let node = prior % WINDOW;
            if length == limit {
                let [left, right] = self.nodes[node];
                self.nodes[lower.0][lower.1] = left;
                self.nodes[upper.0][upper.1] = right;
                return;
            }
            if input[prior + length] < input[position + length] {
                self.nodes[lower.0][lower.1] = pointer;
                lower = (node, 1);
                pointer = self.nodes[node][1];
                shared_lower = length;
            } else {
                self.nodes[upper.0][upper.1] = pointer;
                upper = (node, 0);
                pointer = self.nodes[node][0];
                shared_upper = length;
            }
        }
        self.nodes[lower.0][lower.1] = NONE;
        self.nodes[upper.0][upper.1] = NONE;
    }
}

#[inline(always)]
fn matching(input: &[u8], prior: usize, position: usize, from: usize, limit: usize) -> usize {
    let left = &input[prior + from..prior + limit];
    let right = &input[position + from..position + limit];
    let mut length = from;
    let left_chunks = left.chunks_exact(8);
    let right_chunks = right.chunks_exact(8);
    let left_rem = left_chunks.remainder();
    let right_rem = right_chunks.remainder();
    for (a, b) in left_chunks.zip(right_chunks) {
        let different = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]])
            ^ u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        if different != 0 {
            return length + (different.trailing_zeros() as usize >> 3);
        }
        length += 8;
    }
    length
        + left_rem
            .iter()
            .zip(right_rem)
            .take_while(|(left, right)| left == right)
            .count()
}

fn prepare_group(
    input: &[u8],
    start: usize,
    end: usize,
    effort: Effort,
    anchors: &[usize],
    stride: usize,
    final_pass: FinalPass,
) -> PackedGroup {
    let (probes, passes) = effort.search();
    let fast = effort.is_fast();
    let quick = !effort.is_archive();
    let small = input.len() <= 256 << 10;
    let passes = if !quick && small && input.len() > 128 << 10 {
        passes.max(5)
    } else {
        passes
    };
    let cache = match final_pass {
        FinalPass::IndexedRows(line) => {
            MatchCache::with_matches::<true>(input, start, end, 96, line)
        }
        _ => MatchCache::new(input, start, end, probes),
    };
    let samples = &input[start..end];
    let seed = if quick {
        greedy_weighted(samples, &cache)
    } else {
        greedy(samples, &cache)
    };
    let shape = |tokens: &[Token], stride: usize| {
        if anchors.is_empty() && end - start <= stride {
            return vec![(end, tokens.len())];
        }
        let estimate = segments(start, end, tokens, stride, anchors);
        let route = split_blocks(start, &estimate);
        if route.len() == 1 {
            return vec![(end, tokens.len())];
        }
        if fast {
            return route
                .into_iter()
                .map(|block| {
                    let seg = &estimate[block - 1];
                    (seg.end, seg.token_end)
                })
                .collect();
        }
        let indices: Vec<_> = route
            .into_iter()
            .map(|block| estimate[block - 1].token_end)
            .collect();
        adjust_splits(tokens, &indices, start, stride)
    };
    let scanlines = matches!(final_pass, FinalPass::IndexedRows(_));
    let refine_fixed = !fast && !scanlines;
    let first = shape(&seed, stride);
    let bits = |blocks: &[Segment]| {
        let mut before = 0;
        let mut offset = start;
        for block in blocks {
            before = BlockEncoding::choose_bounded(&block.counts, block.end - offset, before).0;
            offset = block.end;
        }
        before
    };

    let split_path = || {
        let (mut blocks, mut tokens) = fit_blocks(
            input,
            &cache,
            start,
            &seed,
            &first,
            usize::from(refine_fixed),
            InitialPrices::Fixed,
            quick,
        );
        let second = if refine_fixed {
            shape(&tokens, stride)
        } else {
            first.clone()
        };
        let mut best_bits = bits(&blocks);
        let (fitted, solution) = fit_blocks(
            input,
            &cache,
            start,
            &tokens,
            &second,
            passes - 1,
            InitialPrices::Adaptive,
            quick,
        );
        let fitted_bits = bits(&fitted);
        let same_tokens = fitted_bits >= best_bits;
        if !same_tokens {
            best_bits = fitted_bits;
            (blocks, tokens) = (fitted, solution);
        }
        (blocks, tokens, second, best_bits, same_tokens)
    };

    let quality = match effort {
        Effort::Smart => 4,
        _ if input.len() <= 128 << 10 => 6,
        _ => 7,
    };
    let run_single = small && !fast && !scanlines;

    let ((mut blocks, mut tokens, second, mut best_bits, mut same_tokens), single_candidate) = {
        #[cfg(feature = "parallel")]
        if run_single {
            rayon::join(split_path, || {
                Some(fit_blocks(
                    input,
                    &cache,
                    start,
                    &seed,
                    &[(end, seed.len())],
                    passes.max(quality),
                    InitialPrices::Fixed,
                    quick,
                ))
            })
        } else {
            (split_path(), None)
        }
        #[cfg(not(feature = "parallel"))]
        {
            let sp = split_path();
            let sc = if run_single {
                Some(fit_blocks(
                    input,
                    &cache,
                    start,
                    &seed,
                    &[(end, seed.len())],
                    passes.max(quality),
                    InitialPrices::Fixed,
                    quick,
                ))
            } else {
                None
            };
            (sp, sc)
        }
    };
    if let Some((single, solution)) = single_candidate {
        let single_bits = bits(&single);
        if single_bits < best_bits {
            best_bits = single_bits;
            same_tokens = false;
            (blocks, tokens) = (single, solution);
        }
    }
    if small && !fast {
        let cuts = if same_tokens {
            second.clone()
        } else {
            shape(&tokens, stride)
        };
        let skip_alt = same_tokens && cuts == second && passes - 1 >= passes.max(quality);
        if !skip_alt {
            let (alt, alt_tokens) = fit_blocks(
                input,
                &cache,
                start,
                &tokens,
                &cuts,
                passes.max(quality),
                InitialPrices::Adaptive,
                quick,
            );
            if bits(&alt) < best_bits {
                (blocks, tokens) = (alt, alt_tokens);
            }
        }
    }
    let single_group = start == 0 && end == input.len();
    let compact_headers =
        single_group && matches!(final_pass, FinalPass::FinerCuts | FinalPass::IndexedRows(_));
    let mut chosen = write_plan(input, start, &blocks, &tokens, compact_headers);
    // Keep retries within a single group so their serialized sizes include
    // the same alignment and end-of-stream costs.
    if !single_group {
        let mut packed = PackedGroup::from(chosen);
        if matches!(final_pass, FinalPass::JoinGroups)
            && !packed.stored
            && packed.stream.output.len() * 5 <= end - start
            && tokens.len() <= WINDOW
        {
            packed.matches = Some(MatchedGroup { blocks, tokens });
        }
        return packed;
    }
    let boundaries = match final_pass {
        FinalPass::None | FinalPass::JoinGroups => return chosen.into(),
        FinalPass::Huffman => blocks
            .iter()
            .map(|block| (block.end, block.token_end))
            .collect(),
        FinalPass::FinerCuts | FinalPass::IndexedRows(_) => shape(&tokens, stride / 2),
    };
    let coded_bits = |writer: &BitWriter| writer.output.len() * 8 + usize::from(writer.bits);
    if !compact_headers
        || !blocks
            .iter()
            .map(|b| b.end)
            .eq(boundaries.iter().map(|b| b.0))
    {
        // Refit the chosen plan using its Huffman code lengths and the
        // matches already collected for this group.
        let (fitted, solution) = fit_blocks(
            input,
            &cache,
            start,
            &tokens,
            &boundaries,
            1,
            InitialPrices::Huffman,
            false,
        );
        let candidate = write_plan(input, start, &fitted, &solution, compact_headers);
        if coded_bits(&candidate.0) < coded_bits(&chosen.0) {
            chosen = candidate;
            blocks = fitted;
            tokens = solution;
        }
    }
    if compact_headers {
        if let Some(blocks) = repartition_blocks(input.len(), &blocks, &tokens) {
            let candidate = write_plan(input, start, &blocks, &tokens, true);
            if coded_bits(&candidate.0) < coded_bits(&chosen.0) {
                return candidate.into();
            }
        }
    }
    chosen.into()
}

fn join_groups(input: &[u8], plans: impl Iterator<Item = MatchedGroup>) -> Vec<u8> {
    let mut blocks = Vec::new();
    let mut tokens = Vec::new();
    for mut plan in plans {
        let offset = tokens.len();
        for block in &mut plan.blocks {
            block.token_end += offset;
        }
        blocks.append(&mut plan.blocks);
        tokens.append(&mut plan.tokens);
    }
    let whole = [Segment {
        end: input.len(),
        token_end: tokens.len(),
        counts: count(&tokens),
    }];
    let coded_bits = |writer: &BitWriter| writer.output.len() * 8 + usize::from(writer.bits);
    let (mut best, _) = write_plan(input, 0, &blocks, &tokens, true);
    let (candidate, _) = write_plan(input, 0, &whole, &tokens, true);
    if coded_bits(&candidate) < coded_bits(&best) {
        best = candidate;
    }
    if let Some(blocks) = repartition_blocks(input.len(), &blocks, &tokens) {
        let (candidate, _) = write_plan(input, 0, &blocks, &tokens, true);
        if coded_bits(&candidate) < coded_bits(&best) {
            best = candidate;
        }
    }
    best.align();
    best.output
}

/// Scores alternate cuts and merges with the same match path. Edge cuts give
/// short headers and trailers a chance to use their own codebook.
fn repartition_blocks(len: usize, blocks: &[Segment], tokens: &[Token]) -> Option<Vec<Segment>> {
    if len < 768 || blocks.len() > 8 {
        return None;
    }
    let mut targets = [
        16,
        64,
        80,
        128,
        256,
        512,
        768,
        1024,
        2048,
        4096,
        len - 512,
        len - 128,
    ];
    targets.sort_unstable();
    let mut cuts: Vec<_> = blocks.iter().map(|b| (b.end, b.token_end)).collect();
    // Before the first copy, decoded offsets and token offsets are equal.
    if let Some(first_copy) = tokens
        .iter()
        .take(4096)
        .position(|token| matches!(token, Token::Match(_)))
        .filter(|&offset| offset != 0)
    {
        cuts.push((first_copy, first_copy));
    }
    let mut end = 0;
    let mut token_end = 0;
    for target in targets.into_iter().take_while(|&target| target < len) {
        while end < target {
            end += tokens[token_end].sample_count();
            token_end += 1;
        }
        cuts.push((end, token_end));
    }
    cuts.sort_unstable();
    cuts.dedup();

    let mut pieces = Vec::with_capacity(cuts.len());
    let mut first = 0;
    for (end, token_end) in cuts {
        pieces.push(Segment {
            end,
            token_end,
            counts: count(&tokens[first..token_end]),
        });
        first = token_end;
    }
    let mut plan = vec![(0, 0); pieces.len() + 1];
    for last in 1..=pieces.len() {
        let mut counts = Counts::new();
        let mut best = (usize::MAX, 0);
        for first in (0..last).rev() {
            counts.add(&pieces[first].counts);
            let start = if first == 0 { 0 } else { pieces[first - 1].end };
            let size = pieces[last - 1].end - start;
            let bits = BlockEncoding::choose_bounded(&counts, size, plan[first].0).0;
            if bits < best.0 {
                best = (bits, first);
            }
        }
        plan[last] = best;
    }
    let mut cuts = Vec::new();
    let mut last = pieces.len();
    while last > 0 {
        cuts.push(last);
        last = plan[last].1;
    }
    cuts.reverse();
    if blocks
        .iter()
        .map(|b| b.end)
        .eq(cuts.iter().map(|&i| pieces[i - 1].end))
    {
        return None;
    }
    let mut first = 0;
    Some(
        cuts.into_iter()
            .map(|last| {
                let mut counts = Counts::new();
                for piece in &pieces[first..last] {
                    counts.add(&piece.counts);
                }
                first = last;
                let piece = &pieces[last - 1];
                Segment {
                    end: piece.end,
                    token_end: piece.token_end,
                    counts,
                }
            })
            .collect(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InitialPrices {
    Fixed,
    Adaptive,
    Huffman,
}

fn fit_blocks(
    input: &[u8],
    cache: &MatchCache,
    start: usize,
    seed: &[Token],
    boundaries: &[(usize, usize)],
    passes: usize,
    initial_prices: InitialPrices,
    quick: bool,
) -> (Vec<Segment>, Vec<Token>) {
    #[cfg(feature = "parallel")]
    if boundaries.len() > 1 && passes > 0 {
        use rayon::prelude::*;
        let mut spans = Vec::with_capacity(boundaries.len());
        let mut from = start;
        let mut from_token = 0;
        for &(block_end, token_end) in boundaries {
            spans.push((from, block_end, from_token, token_end));
            from = block_end;
            from_token = token_end;
        }
        let refined: Vec<_> = spans
            .into_par_iter()
            .map(|(from, block_end, from_token, token_end)| {
                let slice = &input[from..block_end];
                let seed_slice = &seed[from_token..token_end];
                let (best, counts) = refine(
                    slice,
                    cache,
                    from - start,
                    seed_slice,
                    passes,
                    initial_prices,
                    quick,
                );
                (block_end, from_token, token_end, best, counts)
            })
            .collect();
        let mut blocks = Vec::with_capacity(boundaries.len());
        let mut tokens = Vec::with_capacity(seed.len());
        for (block_end, from_token, token_end, best, counts) in refined {
            if let Some(best) = best {
                tokens.extend(best);
            } else {
                tokens.extend_from_slice(&seed[from_token..token_end]);
            }
            blocks.push(Segment {
                end: block_end,
                token_end: tokens.len(),
                counts,
            });
        }
        return (blocks, tokens);
    }

    let mut blocks = Vec::with_capacity(boundaries.len());
    let mut tokens = Vec::with_capacity(seed.len());
    let mut from_token = 0;
    let mut from = start;
    for &(block_end, token_end) in boundaries {
        let input = &input[from..block_end];
        let seed = &seed[from_token..token_end];
        let (best, counts) = refine(
            input,
            cache,
            from - start,
            seed,
            passes,
            initial_prices,
            quick,
        );
        if let Some(best) = best {
            tokens.extend(best);
        } else {
            tokens.extend_from_slice(seed);
        }
        blocks.push(Segment {
            end: block_end,
            token_end: tokens.len(),
            counts,
        });
        from = block_end;
        from_token = token_end;
    }
    (blocks, tokens)
}

fn refine(
    input: &[u8],
    cache: &MatchCache,
    offset: usize,
    seed: &[Token],
    passes: usize,
    initial_prices: InitialPrices,
    quick: bool,
) -> (Option<Vec<Token>>, Counts) {
    let mut counts = count(seed);
    let mut best_counts = counts.clone();
    let mut best_bits = BlockEncoding::choose_bounded(&counts, input.len(), 0).0;
    let mut best = None;
    let mut stale = 0usize;
    let mut decisions = if passes > 0 {
        Vec::with_capacity(input.len())
    } else {
        Vec::new()
    };
    for round in 0..passes {
        let fixed = initial_prices == InitialPrices::Fixed && round == 0;
        let pricing_round = if initial_prices == InitialPrices::Huffman {
            round + 2
        } else {
            round
        };
        let use_huffman = if quick {
            pricing_round % 3 == 2
        } else {
            pricing_round % 2 == 1 || initial_prices == InitialPrices::Huffman
        };
        let literals = if fixed {
            std::array::from_fn(|i| u16::from(fixed_tables().0.lengths[i]) * PRICE_SCALE as u16)
        } else {
            prices(&counts.literals, use_huffman)
        };
        let distances = if fixed {
            [5 * PRICE_SCALE as u16; 30]
        } else {
            prices(&counts.distances, use_huffman)
        };
        let refined = shortest_with_scratch(
            input,
            cache,
            offset,
            &literals,
            &distances,
            quick,
            &mut decisions,
        );
        let next = count(&refined);
        let stable = counts.literals == next.literals && counts.distances == next.distances;
        // Both initial adaptive rounds use the same prices when counts agree.
        if stable && !fixed {
            break;
        }
        let bits = BlockEncoding::choose_bounded(&next, input.len(), 0).0;
        if bits < best_bits {
            best_bits = bits;
            best_counts = next.clone();
            best = Some(refined);
            stale = 0;
        } else if !fixed {
            stale += 1;
            if stale >= 2 && round >= 3 {
                break;
            }
        }
        // Damped statistics on Archive iterations smooth oscillation between local optima.
        if !quick && !fixed && round >= 2 {
            for (c, &n) in counts.literals.iter_mut().zip(&next.literals) {
                *c = (*c + n).div_ceil(2);
            }
            for (c, &n) in counts.distances.iter_mut().zip(&next.distances) {
                *c = (*c + n).div_ceil(2);
            }
            counts.extra_bits = next.extra_bits;
        } else {
            counts = next;
        }
    }
    (best, best_counts)
}

const PRICE_SCALE: u32 = 8;

fn prices<const N: usize>(counts: &[u32; N], use_huffman: bool) -> [u16; N] {
    let mass = counts.iter().sum::<u32>() + N as u32;
    let total = (mass as f32).log2();
    let tree = use_huffman
        .then(|| Huffman::from_counts_bounded(counts, 15))
        .flatten();
    std::array::from_fn(
        |symbol| match tree.as_ref().map(|tree| tree.lengths[symbol]) {
            Some(length @ 1..) => u16::from(length) * PRICE_SCALE as u16,
            _ => {
                let cost = (total - ((counts[symbol] + 1) as f32).log2()).max(0.5);
                (cost * PRICE_SCALE as f32).round() as u16
            }
        },
    )
}

fn count(tokens: &[Token]) -> Counts {
    let mut counts = Counts::new();
    for token in tokens {
        counts.add_token(token);
    }
    counts
}

fn segments(
    start: usize,
    end: usize,
    tokens: &[Token],
    stride: usize,
    anchors: &[usize],
) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut counts = Counts::new();
    let mut position = start;
    let mut split = start + stride;
    let mut anchors = anchors.iter().copied().peekable();
    for (index, token) in tokens.iter().enumerate() {
        position += token.sample_count();
        counts.add_token(token);
        if position >= split || position == end || anchors.peek().is_some_and(|&p| position >= p) {
            segments.push(Segment {
                end: position,
                token_end: index + 1,
                counts,
            });
            counts = Counts::new();
            while position >= split {
                split += stride;
            }
            while anchors.peek().is_some_and(|&p| position >= p) {
                anchors.next();
            }
        }
    }
    segments
}

fn split_blocks(start: usize, segments: &[Segment]) -> Vec<usize> {
    let logs = log_costs();
    let (fixed_lit, fixed_dist) = fixed_tables();
    let end_fixed_bits = usize::from(fixed_lit.lengths[END]);
    // Precompute sparse non-zero symbol lists and linear fixed-code costs per segment so the
    // O(S^2) DP updates histograms and entropy incrementally instead of scanning 316 buckets.
    struct SegSummary {
        lit_nz: Vec<(u16, u32)>,
        dist_nz: Vec<(u8, u32)>,
        fixed_bits: usize,
        extra_bits: usize,
    }
    let summaries: Vec<SegSummary> = segments
        .iter()
        .map(|seg| {
            let mut lit_nz = Vec::with_capacity(64);
            for (sym, &cnt) in seg.counts.literals.iter().enumerate() {
                if cnt != 0 && sym != END {
                    lit_nz.push((sym as u16, cnt));
                }
            }
            let mut dist_nz = Vec::with_capacity(16);
            for (sym, &cnt) in seg.counts.distances.iter().enumerate() {
                if cnt != 0 {
                    dist_nz.push((sym as u8, cnt));
                }
            }
            let fixed_bits = seg.counts.encoded_bits(fixed_lit, fixed_dist) - end_fixed_bits;
            SegSummary {
                lit_nz,
                dist_nz,
                fixed_bits,
                extra_bits: seg.counts.extra_bits,
            }
        })
        .collect();

    let mut plans = vec![(0, 0.0); segments.len() + 1];
    let mut lit_counts = [0u32; 286];
    let mut dist_counts = [0u32; 30];
    for end in 1..=segments.len() {
        lit_counts.fill(0);
        dist_counts.fill(0);
        let mut lit_mass = 1u32; // END symbol always has count 1.
        let mut lit_assigned = 0.0f32;
        let mut lit_syms = 1usize;
        let mut dist_mass = 0u32;
        let mut dist_assigned = 0.0f32;
        let mut dist_syms = 0usize;
        let mut fixed_bits = end_fixed_bits;
        let mut extra_bits = 0usize;
        let mut best = (0, f32::INFINITY);
        for from in (0..end).rev() {
            let summary = &summaries[from];
            for &(sym, add) in &summary.lit_nz {
                let slot = &mut lit_counts[usize::from(sym)];
                let old = *slot;
                let new = old + add;
                *slot = new;
                lit_mass += add;
                lit_assigned += logs[new as usize] - logs[old as usize];
                lit_syms += usize::from(old == 0);
            }
            for &(sym, add) in &summary.dist_nz {
                let slot = &mut dist_counts[usize::from(sym)];
                let old = *slot;
                let new = old + add;
                *slot = new;
                dist_mass += add;
                dist_assigned += logs[new as usize] - logs[old as usize];
                dist_syms += usize::from(old == 0);
            }
            fixed_bits += summary.fixed_bits;
            extra_bits += summary.extra_bits;

            let raw_start = if from == 0 {
                start
            } else {
                segments[from - 1].end
            };
            let bytes = segments[end - 1].end - raw_start;
            let fixed = 3.0 + fixed_bits as f32;
            let stored = if bytes <= BLOCK_SIZE {
                40.0 + 8.0 * bytes as f32
            } else {
                f32::INFINITY
            };
            let lit_ent = if lit_syms <= 1 {
                lit_mass as f32
            } else {
                logs[lit_mass as usize] - lit_assigned + lit_syms as f32 * 1.7
            };
            let dist_ent = if dist_syms <= 1 {
                dist_mass as f32
            } else {
                logs[dist_mass as usize] - dist_assigned + dist_syms as f32 * 1.7
            };
            let block = (128.0 + lit_ent + dist_ent + extra_bits as f32)
                .min(fixed)
                .min(stored);
            let bits = plans[from].1 + block;
            if bits < best.1 {
                best = (from, bits);
            }
        }
        plans[end] = best;
    }
    let mut end = segments.len();
    let mut route = Vec::new();
    while end != 0 {
        route.push(end);
        end = plans[end].0;
    }
    route.reverse();
    route
}

fn log_costs() -> &'static [f32] {
    static LOG_COST: OnceLock<Vec<f32>> = OnceLock::new();
    LOG_COST.get_or_init(|| {
        std::iter::once(0.0)
            .chain((1..=GROUP_BYTES + 1).map(|n| n as f32 * (n as f32).log2()))
            .collect()
    })
}

fn tar_boundaries(input: &[u8]) -> Vec<usize> {
    if input.get(257..262) != Some(b"ustar") {
        return Vec::new();
    }
    let mut at = 0;
    let mut points = Vec::new();
    while let Some(header) = input.get(at..at + 512) {
        if &header[257..262] != b"ustar" {
            break;
        }
        let field = &header[124..136];
        let Some(size) = field
            .iter()
            .copied()
            .filter(|&b| b != b' ' && b != 0)
            .try_fold(0usize, |num, b| {
                if !(b'0'..=b'7').contains(&b) {
                    return None;
                }
                num.checked_mul(8)?.checked_add(usize::from(b - b'0'))
            })
        else {
            break;
        };
        if size > input.len() {
            break;
        }
        if size >= 2048 {
            points.push(at);
            points.push(at + 512);
        }
        at += 512 + size.next_multiple_of(512);
    }
    points
}

#[derive(Clone)]
struct Mass<const N: usize> {
    counts: [usize; N],
    total: usize,
    used: usize,
    log_sum: f32,
}

impl<const N: usize> Mass<N> {
    fn new(counts: &[u32; N], logs: &[f32]) -> Self {
        let counts = counts.map(|n| n as usize);
        Self {
            total: counts.iter().sum(),
            used: counts.iter().filter(|&&n| n > 0).count(),
            log_sum: counts.iter().map(|&n| logs[n]).sum(),
            counts,
        }
    }

    fn move_to(&mut self, target: &mut Self, code: usize, logs: &[f32]) {
        let left = target.counts[code];
        let right = self.counts[code];
        target.log_sum += logs[left + 1] - logs[left];
        target.counts[code] += 1;
        target.total += 1;
        target.used += usize::from(left == 0);
        self.log_sum += logs[right - 1] - logs[right];
        self.counts[code] -= 1;
        self.total -= 1;
        self.used -= usize::from(right == 1);
    }

    fn estimate(&self, logs: &[f32]) -> f32 {
        if self.used <= 1 {
            self.total as f32
        } else {
            logs[self.total] - self.log_sum + self.used as f32 * 1.7
        }
    }
}

fn adjust_splits(
    tokens: &[Token],
    boundaries: &[usize],
    start: usize,
    stride: usize,
) -> Vec<(usize, usize)> {
    let logs = log_costs();
    let mut sites = Vec::with_capacity(tokens.len() + 1);
    sites.push(start);
    for token in tokens {
        sites.push(sites.last().unwrap() + token.sample_count());
    }
    let mut cuts = boundaries.to_vec();
    for index in 0..cuts.len() - 1 {
        let pivot = cuts[index];
        let left = if index > 0 { cuts[index - 1] } else { 0 };
        let right = cuts[index + 1];
        let radius = stride / 2;
        let lower = sites
            .partition_point(|&at| at + radius < sites[pivot])
            .max(left + 1);
        let upper = sites
            .partition_point(|&at| at <= sites[pivot] + radius)
            .min(right);
        let left_counts = count(&tokens[left..lower]);
        let right_counts = count(&tokens[lower..right]);
        let mut lit_l = Mass::new(&left_counts.literals, logs);
        let mut lit_r = Mass::new(&right_counts.literals, logs);
        let mut dist_l = Mass::new(&left_counts.distances, logs);
        let mut dist_r = Mass::new(&right_counts.distances, logs);
        let mut best = (f32::INFINITY, pivot);
        for cut in lower..upper {
            let bits = lit_l.estimate(logs)
                + lit_r.estimate(logs)
                + dist_l.estimate(logs)
                + dist_r.estimate(logs);
            if bits < best.0 {
                best = (bits, cut);
            }
            match tokens[cut] {
                Token::Literal(byte) => lit_r.move_to(&mut lit_l, usize::from(byte), logs),
                Token::Match(found) => {
                    lit_r.move_to(&mut lit_l, LENGTHS[usize::from(found.length)].code, logs);
                    dist_r.move_to(
                        &mut dist_l,
                        distance_symbol(usize::from(found.distance)).code,
                        logs,
                    );
                }
            }
        }
        cuts[index] = best.1;
    }
    cuts.into_iter().map(|at| (sites[at], at)).collect()
}

fn token(found: Copy) -> Token {
    Token::Match(Match {
        length: found.length(),
        distance: found.distance,
    })
}

fn greedy_weighted(input: &[u8], cache: &MatchCache) -> Vec<Token> {
    let price = |back: Copy| {
        let distance = back.code() as u8;
        let distance_width = (distance / 2).saturating_sub(1);
        let length = LENGTHS[usize::from(back.length())];
        i32::from(back.length()) * 8 - i32::from(13 + length.width + distance_width)
    };
    let best_at = |at| {
        cache
            .at(at)
            .iter()
            .copied()
            .max_by_key(|&found| price(found))
    };
    let mut at = 0;
    let mut tokens = Vec::new();
    let mut current = best_at(0);
    while at < input.len() {
        let mut after = None;
        if let Some(best) = current.filter(|&copy| price(copy) > 0) {
            if usize::from(best.length()) < MAX_MATCH && at + 1 < input.len() {
                after = best_at(at + 1);
            }
            if after.is_none_or(|next| price(next) <= price(best) + 1) {
                tokens.push(token(best));
                at += usize::from(best.length());
                current = if at < input.len() { best_at(at) } else { None };
                continue;
            }
        }
        tokens.push(Token::Literal(input[at]));
        at += 1;
        current = after.or_else(|| (at < input.len()).then(|| best_at(at)).flatten());
    }
    tokens
}

fn greedy(input: &[u8], cache: &MatchCache) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < input.len() {
        let longest = |at| {
            cache
                .at(at)
                .iter()
                .copied()
                .max_by_key(|found| (found.length(), std::cmp::Reverse(found.distance)))
        };
        let current = longest(at).filter(|found| {
            usize::from(found.length()) == MAX_MATCH
                || !longest(at + 1).is_some_and(|next| next.length() > found.length() + 1)
        });
        if let Some(found) = current {
            tokens.push(token(found));
            at += usize::from(found.length());
        } else {
            tokens.push(Token::Literal(input[at]));
            at += 1;
        }
    }
    tokens
}

fn shortest_with_scratch(
    input: &[u8],
    cache: &MatchCache,
    offset: usize,
    literals: &[u16; 286],
    distances: &[u16; 30],
    quick: bool,
    decisions: &mut Vec<Match>,
) -> Vec<Token> {
    let len_price: [u32; 29] = std::array::from_fn(|code| {
        u32::from(literals[257 + code]) + u32::from(LENGTH_EXTRA[code]) * PRICE_SCALE
    });
    let dist_price: [u32; 30] = std::array::from_fn(|code| {
        let extra = (code / 2).saturating_sub(1) as u32;
        u32::from(distances[code]) + extra * PRICE_SCALE
    });
    let mut costs = SuffixCosts::new();
    costs.set(input.len(), 0);
    decisions.clear();
    if decisions.capacity() < input.len() {
        decisions.reserve(input.len() - decisions.capacity());
    }
    let ends = cache.ends[offset..=offset + input.len()].windows(2);
    for (at, (&byte, bounds)) in input.iter().zip(ends).enumerate().rev() {
        let mut cheapest = costs.at(at + 1) + u32::from(literals[usize::from(byte)]);
        let mut decision = Match {
            length: 1,
            distance: 0,
        };
        let matches = &cache.matches[bounds[0] as usize..bounds[1] as usize];
        if !matches.is_empty() {
            let mut longest = 2;
            let mut price_at_longest = 0;
            for (index, &found) in matches.iter().enumerate() {
                let distance_cost = dist_price[found.code()];
                let length = usize::from(found.length());
                let limit = length.min(input.len() - at);
                let mut minimum = 3;
                // When a cheapest copy of the longest earlier length is affordable,
                // it covers every shorter length from the earlier candidates too.
                if distance_cost >= price_at_longest {
                    if length <= longest {
                        continue;
                    }
                    minimum = longest + 1;
                } else {
                    for &earlier in &matches[..index] {
                        if dist_price[earlier.code()] <= distance_cost {
                            minimum = minimum.max(usize::from(earlier.length()) + 1);
                            if minimum > limit {
                                break;
                            }
                        }
                    }
                }
                if length > longest {
                    longest = length;
                    price_at_longest = distance_cost;
                } else if length == longest {
                    price_at_longest = price_at_longest.min(distance_cost);
                }
                if minimum > limit {
                    continue;
                }
                if quick && limit > minimum + 12 {
                    let code = LENGTHS[limit].code - 257;
                    minimum = minimum.max(usize::from(LENGTH_BASE[code]));
                }
                // Lengths 3 through 10 each have their own symbol. A single suffix
                // lookup suffices for each one.
                let short_end = limit.min(10);
                while minimum <= short_end {
                    let price = len_price[minimum - 3] + distance_cost + costs.at(at + minimum);
                    if price < cheapest {
                        cheapest = price;
                        decision = Match {
                            length: minimum as u16,
                            distance: found.distance,
                        };
                    }
                    minimum += 1;
                }
                if minimum > limit {
                    continue;
                }
                let first = LENGTHS[minimum].code - 257;
                let last = LENGTHS[limit].code - 257;
                let mut consider = |code: usize, value: u64| {
                    let suffix = (value >> LOOKAHEAD_BITS) as u32;
                    let cost = len_price[code] + distance_cost + suffix;
                    if cost < cheapest {
                        cheapest = cost;
                        let len = (value as usize).wrapping_sub(at) & LOOKAHEAD_MASK;
                        decision = Match {
                            length: len as u16,
                            distance: found.distance,
                        };
                    }
                };
                // The first and last symbol ranges can be clipped by the copy.
                if first == last {
                    consider(first, costs.minimum(at + minimum, at + limit));
                } else {
                    consider(
                        first,
                        costs.minimum(at + minimum, at + LENGTH_LIMITS[first]),
                    );
                    for code in first + 1..last {
                        let (left, right, level) = LENGTH_RANGES[code];
                        consider(code, costs.minimum_at_level(at + left, at + right, level));
                    }
                    consider(
                        last,
                        costs.minimum(at + usize::from(LENGTH_BASE[last]), at + limit),
                    );
                }
            }
        }
        costs.set(at, cheapest);
        decisions.push(decision);
    }
    let mut at = 0;
    let mut tokens = Vec::with_capacity(input.len() / 2);
    while at < input.len() {
        let current = decisions[input.len() - 1 - at];
        tokens.push(if current.distance == 0 {
            Token::Literal(input[at])
        } else {
            Token::Match(current)
        });
        at += usize::from(current.length);
    }
    tokens
}

/// Each level stores the minimum over twice as many adjacent suffixes as the previous one.
/// The packed ring position breaks equal-price ties the same way across wraparound.
struct SuffixCosts {
    levels: [[u64; LOOKAHEAD]; LENGTH_RANGE_LEVELS],
}

impl SuffixCosts {
    fn new() -> Self {
        Self {
            levels: [[u64::MAX; LOOKAHEAD]; LENGTH_RANGE_LEVELS],
        }
    }

    fn at(&self, at: usize) -> u32 {
        (self.levels[0][at & LOOKAHEAD_MASK] >> LOOKAHEAD_BITS) as u32
    }

    fn set(&mut self, at: usize, price: u32) {
        let at = at & LOOKAHEAD_MASK;
        self.levels[0][at] = (u64::from(price) << LOOKAHEAD_BITS) | at as u64;
        for level in 1..LENGTH_RANGE_LEVELS {
            let second = (at + (1 << (level - 1))) & LOOKAHEAD_MASK;
            self.levels[level][at] = self.levels[level - 1][at].min(self.levels[level - 1][second]);
        }
    }

    fn minimum(&self, first: usize, last: usize) -> u64 {
        let level = (last - first + 1).ilog2() as usize;
        self.minimum_at_level(first, last + 1 - (1 << level), level)
    }

    fn minimum_at_level(&self, first: usize, second: usize, level: usize) -> u64 {
        let table = &self.levels[level];
        table[first & LOOKAHEAD_MASK].min(table[second & LOOKAHEAD_MASK])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_length_ranges_keep_the_minimum_and_ring_tie_order() {
        let mut costs = SuffixCosts::new();
        let price = |at| ((at * 37 + at / 11) % 19) as u32;
        let end = LOOKAHEAD * 3;
        for at in (0..end).rev() {
            costs.set(at, price(at));
            if at + MAX_MATCH >= end {
                continue;
            }
            let expected = |first: usize, last: usize| {
                (first..=last)
                    .map(|suffix| {
                        (u64::from(price(suffix)) << LOOKAHEAD_BITS)
                            | (suffix & LOOKAHEAD_MASK) as u64
                    })
                    .min()
                    .unwrap()
            };
            for (code, &(left, right, level)) in LENGTH_RANGES.iter().enumerate() {
                let first = at + usize::from(LENGTH_BASE[code]);
                let last = at + LENGTH_LIMITS[code];
                let mid = first + (last - first) / 2;
                assert_eq!(
                    costs.minimum_at_level(at + left, at + right, level),
                    expected(first, last)
                );
                assert_eq!(costs.minimum(first, mid), expected(first, mid));
                assert_eq!(costs.minimum(mid, last), expected(mid, last));
            }
        }
    }
}
