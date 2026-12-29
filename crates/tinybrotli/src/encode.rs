//! LZ77 parsing followed by canonical coding of Brotli meta-blocks.

use super::{
    bits::Writer,
    decode::{byte_before, context},
    format::{self, COPY_BASE, COPY_BITS, INSERT_BASE, INSERT_BITS},
    matches::{fixup_recent, Command, Finder, Search},
    prefix_write::{exact_byte_tree_cost, exact_tree_cost, Codebook},
    Effort,
};
use std::sync::OnceLock;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const XLOG2X_LEN: usize = 32769;

fn xlog2x_table() -> &'static [f64] {
    static TABLE: OnceLock<Box<[f64]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(XLOG2X_LEN);
        table.push(0.0);
        for n in 1..XLOG2X_LEN {
            let f = n as f64;
            table.push(f * f.log2());
        }
        table.into_boxed_slice()
    })
}

#[inline(always)]
fn xlog2x(n: usize, table: &[f64]) -> f64 {
    if n < table.len() {
        table[n]
    } else {
        let f = n as f64;
        f * f.log2()
    }
}

const INSERT_LUT: [u8; 128] = build_len_lut(&INSERT_BASE);
const COPY_LUT: [u8; 128] = build_len_lut(&COPY_BASE);

const fn build_len_lut<const N: usize>(bases: &[usize; N]) -> [u8; 128] {
    let mut lut = [0u8; 128];
    let mut v = 0usize;
    while v < 128 {
        let mut i = 0usize;
        while i + 1 < N && bases[i + 1] <= v {
            i += 1;
        }
        lut[v] = i as u8;
        v += 1;
    }
    lut
}

#[inline(always)]
fn insert_code(length: usize) -> usize {
    if length < INSERT_LUT.len() {
        usize::from(INSERT_LUT[length])
    } else {
        INSERT_BASE.partition_point(|&base| base <= length) - 1
    }
}

#[inline(always)]
fn copy_code(length: usize) -> usize {
    if length < COPY_LUT.len() {
        usize::from(COPY_LUT[length])
    } else {
        COPY_BASE.partition_point(|&base| base <= length) - 1
    }
}

struct Plan {
    block: usize,
    depth: usize,
    lazy: bool,
    context_models: usize,
}

impl Effort {
    fn plan(self) -> Plan {
        match self {
            Self::Fast => Plan {
                block: 512 << 10,
                depth: 4,
                lazy: false,
                context_models: 3,
            },
            Self::Smart => Plan {
                block: 1 << 20,
                depth: 12,
                lazy: true,
                context_models: 7,
            },
            Self::Archive => Plan {
                block: 2 << 20,
                depth: 32,
                lazy: true,
                context_models: 10,
            },
        }
    }
}

pub(super) fn write(
    input: &[u8],
    window: u8,
    byte_limit: usize,
    effort: Effort,
) -> Option<Vec<u8>> {
    let mut plan = effort.plan();
    let text = input.len() >= 64 << 10 && is_text_like(input);
    let reblock = text && !matches!(effort, Effort::Fast);
    if text {
        plan.block = match effort {
            Effort::Fast => 128 << 10,
            Effort::Smart => 160 << 10,
            Effort::Archive => 192 << 10,
        };
    }
    let search = Search {
        literal_bits: if text { 4 } else { 5 },
        short_matches: text,
        use_dict: text && !matches!(effort, Effort::Fast),
    };
    if let Some((alt_plan, alt_search)) = mixed_plan(input, byte_limit, effort) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (best, alt) = rayon::join(
                || write_plan(input, window, byte_limit, &plan, search, reblock),
                || write_plan(input, window, byte_limit, &alt_plan, alt_search, false),
            );
            return match (best, alt) {
                (Some(a), Some(b)) => Some(if b.len() < a.len() { b } else { a }),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
        }
        #[cfg(target_arch = "wasm32")]
        {
            let best = write_plan(input, window, byte_limit, &plan, search, reblock);
            let ceiling = best.as_ref().map_or(byte_limit, Vec::len);
            return write_plan(input, window, ceiling, &alt_plan, alt_search, false).or(best);
        }
    }
    write_plan(input, window, byte_limit, &plan, search, reblock)
}

fn mixed_plan(input: &[u8], source_size: usize, effort: Effort) -> Option<(Plan, Search)> {
    const KIB: usize = 1024;
    if !(8 * KIB..=1024 * KIB).contains(&input.len())
        || source_size >= (input.len() * 3).div_ceil(5)
    {
        return None;
    }
    let sample = input.iter().step_by(97);
    let sample_len = sample.len();
    let zero_padded = sample.filter(|&&byte| byte == 0).count() * 4 >= sample_len;
    let mut plan = effort.plan();
    let literal_bits = if zero_padded && input.len() < 64 * KIB {
        4
    } else if zero_padded && matches!(effort, Effort::Fast) {
        plan.block = 128 * KIB;
        6
    } else if zero_padded {
        plan.block = 32 * KIB;
        8
    } else {
        if input.len() < 128 * KIB || matches!(effort, Effort::Fast) || is_text(input) {
            return None;
        }
        plan.block = 64 * KIB;
        plan.depth *= 2;
        6
    };
    Some((
        plan,
        Search {
            literal_bits,
            short_matches: true,
            use_dict: false,
        },
    ))
}

fn write_plan(
    input: &[u8],
    window: u8,
    byte_limit: usize,
    plan: &Plan,
    search: Search,
    reblock: bool,
) -> Option<Vec<u8>> {
    let mut stream = Writer::with_capacity(byte_limit.min(input.len() + 64));
    format::write_window(&mut stream, window);
    if input.is_empty() {
        format::write_meta(&mut stream, 0, true, false);
        let output = stream.finish();
        return (output.len() < byte_limit).then_some(output);
    }

    let window_limit = ((1 << window) - 16).min(input.len());
    let starts: Vec<usize> = (0..input.len()).step_by(plan.block).collect();

    #[cfg(not(target_arch = "wasm32"))]
    if starts.len() > 1 {
        let mut all_blocks: Vec<(usize, usize, bool, Vec<Command>, [usize; 4], [usize; 4])> =
            Vec::with_capacity(starts.len());

        // Parallelize parsing across up to 4 groups on multi-block inputs >= 512 KiB.
        if starts.len() >= 4 && input.len() >= 512 << 10 {
            let num_groups = starts.len().min(4).min(rayon::current_num_threads().max(1));
            let group_size = starts.len().div_ceil(num_groups);
            let group_ranges: Vec<(usize, usize)> = (0..starts.len())
                .step_by(group_size)
                .map(|g| (g, (g + group_size).min(starts.len())))
                .collect();

            let parsed_groups: Vec<Vec<(usize, usize, bool, Vec<Command>)>> = group_ranges
                .par_iter()
                .map(|&(g_start, g_end)| {
                    let first_start = starts[g_start];
                    let mut local_finder = Finder::new(window_limit, plan.depth, plan.lazy, search);
                    let mut local_recent = format::LAST_DISTANCES;
                    let warmup_from = first_start.saturating_sub(window_limit);
                    if warmup_from < first_start {
                        // Warm up match history, then prime `local_recent` on the final 256 bytes.
                        let prime_from = first_start.saturating_sub(256).max(warmup_from);
                        if warmup_from < prime_from {
                            local_finder.warmup(input, warmup_from, prime_from);
                        }
                        let _ = local_finder.parse(input, prime_from, first_start, &mut local_recent);
                    }
                    let mut out = Vec::with_capacity(g_end - g_start);
                    for &start in &starts[g_start..g_end] {
                        let end = (start + plan.block).min(input.len());
                        let last = end == input.len();
                        let commands = local_finder.parse(input, start, end, &mut local_recent);
                        out.push((start, end, last, commands));
                    }
                    out
                })
                .collect();

            let mut spec_recent = format::LAST_DISTANCES;
            for (g_idx, group) in parsed_groups.into_iter().enumerate() {
                for (start, end, last, mut commands) in group {
                    let before = spec_recent;
                    if g_idx > 0 {
                        fixup_recent(&mut commands, window_limit, &mut spec_recent);
                    } else {
                        fixup_recent(&mut commands, window_limit, &mut spec_recent);
                    }
                    all_blocks.push((start, end, last, commands, before, spec_recent));
                }
            }
        } else {
            let mut finder = Finder::new(window_limit, plan.depth, plan.lazy, search);
            let mut spec_recent = format::LAST_DISTANCES;
            for &start in &starts {
                let end = (start + plan.block).min(input.len());
                let last = end == input.len();
                let before = spec_recent;
                let commands = finder.parse(input, start, end, &mut spec_recent);
                all_blocks.push((start, end, last, commands, before, spec_recent));
            }
        }

        let encoded: Vec<Writer> = all_blocks
            .par_iter()
            .map(|(start, end, last, commands, _, _)| {
                let size = end - start;
                if reblock && size >= 32 << 10 {
                    write_text_blocks(commands, input, *start..*end, *last, plan)
                } else {
                    write_block(commands, input, size, *last, plan)
                }
            })
            .collect();

        let mut recent = format::LAST_DISTANCES;
        for (j, ((start, end, last, _, before, after), block)) in
            all_blocks.iter().zip(encoded).enumerate()
        {
            let size = end - start;
            if *before != recent {
                // Rare case: an earlier raw block left `recent` unchanged relative to the
                // speculative chain. Recompute `short` codes and re-encode this block cleanly.
                let mut cmds = all_blocks[j].3.clone();
                let mut trial = recent;
                fixup_recent(&mut cmds, window_limit, &mut trial);
                let reencoded = if reblock && size >= 32 << 10 {
                    write_text_blocks(&cmds, input, *start..*end, *last, plan)
                } else {
                    write_block(&cmds, input, size, *last, plan)
                };
                if reencoded.bits() <= size * 8 {
                    stream.append(reencoded);
                    recent = trial;
                } else {
                    format::write_meta(&mut stream, size, false, true);
                    stream.append_raw(&input[*start..*end]);
                    if *last {
                        format::write_meta(&mut stream, 0, true, false);
                    }
                }
            } else if block.bits() <= size * 8 {
                stream.append(block);
                recent = *after;
            } else {
                format::write_meta(&mut stream, size, false, true);
                stream.append_raw(&input[*start..*end]);
                if *last {
                    format::write_meta(&mut stream, 0, true, false);
                }
            }
            if stream.bits().div_ceil(8) >= byte_limit {
                return None;
            }
        }
        let output = stream.finish();
        return (output.len() < byte_limit).then_some(output);
    }

    let mut recent = format::LAST_DISTANCES;
    let mut finder = Finder::new(window_limit, plan.depth, plan.lazy, search);

    for &start in &starts {
        let end = (start + plan.block).min(input.len());
        let last = end == input.len();
        let size = end - start;
        let mut trial_recent = recent;
        let commands = finder.parse(input, start, end, &mut trial_recent);
        let block = if reblock && size >= 32 << 10 {
            write_text_blocks(&commands, input, start..end, last, plan)
        } else {
            write_block(&commands, input, size, last, plan)
        };
        if block.bits() <= size * 8 {
            stream.append(block);
            recent = trial_recent;
        } else {
            format::write_meta(&mut stream, size, false, true);
            stream.append_raw(&input[start..end]);
            if last {
                format::write_meta(&mut stream, 0, true, false);
            }
        }
        if stream.bits().div_ceil(8) >= byte_limit {
            return None;
        }
    }
    let output = stream.finish();
    (output.len() < byte_limit).then_some(output)
}

// Split at command boundaries so history matches and repeat distances remain valid.
fn text_partitions(
    commands: &[Command],
    range: std::ops::Range<usize>,
    parts: usize,
) -> impl Iterator<Item = (&[Command], usize, bool)> {
    let mut from = 0;
    (1..=parts).filter_map(move |part| {
        let boundary = range.start + range.len() * part / parts;
        let to = commands.partition_point(|command| command.start < boundary);
        if to == from {
            return None;
        }
        let end = commands.get(to).map_or(range.end, |cmd| cmd.start);
        let length = end - commands[from].start;
        let slice = &commands[from..to];
        from = to;
        Some((slice, length, to == commands.len()))
    })
}

struct ChunkHist {
    lengths: [u32; 704],
    literals: [[u32; 256]; 4],
    distances: [u32; 16 + usize::BITS as usize],
}

impl ChunkHist {
    fn new() -> Self {
        Self {
            lengths: [0; 704],
            literals: [[0; 256]; 4],
            distances: [0; 16 + usize::BITS as usize],
        }
    }

    fn from_commands(commands: &[Command], input: &[u8]) -> Self {
        let mut h = Self::new();
        for cmd in commands {
            let insert = insert_code(cmd.insert);
            let copy = copy_code(cmd.length);
            let symbol = format::command_symbol(insert, copy, cmd.short == Some(0));
            h.lengths[symbol] += 1;
            if cmd.distance != 0 && symbol >= 128 {
                let distance = cmd
                    .short
                    .unwrap_or_else(|| 16 + cmd.distance.ilog2() as usize);
                h.distances[distance] += 1;
            }
            if cmd.insert != 0 {
                let mut prev = byte_before(input, cmd.start, 1);
                let mut earlier = byte_before(input, cmd.start, 2);
                for &b in &input[cmd.start..cmd.start + cmd.insert] {
                    let class = context(2, prev, earlier) >> 4;
                    h.literals[class][usize::from(b)] += 1;
                    earlier = prev;
                    prev = b;
                }
            }
        }
        h
    }

    fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.lengths.iter_mut().zip(&other.lengths) {
            *a += b;
        }
        for (ar, br) in self.literals.iter_mut().zip(&other.literals) {
            for (a, &b) in ar.iter_mut().zip(br) {
                *a += b;
            }
        }
        for (a, &b) in self.distances.iter_mut().zip(&other.distances) {
            *a += b;
        }
    }

    fn cost(&self, table: &[f64]) -> f64 {
        40.0 + rate(&self.lengths, table)
            + rate(&self.distances, table)
            + self
                .literals
                .iter()
                .map(|row| rate(row, table))
                .sum::<f64>()
    }
}

fn write_text_blocks(
    commands: &[Command],
    input: &[u8],
    range: std::ops::Range<usize>,
    last: bool,
    plan: &Plan,
) -> Writer {
    // Compute elementary segment histograms once across the union of split points
    // for 1..=max_parts, then combine them to score every split layout.
    let max_parts = if plan.depth >= 32 { 4 } else { 3 };
    let mut cuts = Vec::with_capacity(12);
    cuts.push(0usize);
    cuts.push(commands.len());
    for candidate in 2..=max_parts {
        for part in 1..candidate {
            let boundary = range.start + range.len() * part / candidate;
            cuts.push(commands.partition_point(|command| command.start < boundary));
        }
    }
    cuts.sort_unstable();
    cuts.dedup();

    let segs: Vec<ChunkHist> = cuts
        .windows(2)
        .map(|w| ChunkHist::from_commands(&commands[w[0]..w[1]], input))
        .collect();

    let table = xlog2x_table();
    let mut parts = 1;
    let mut lowest_cost = f64::INFINITY;
    let mut combined = ChunkHist::new();
    for candidate in 1..=max_parts {
        let mut from = 0usize;
        let mut cost = 0.0f64;
        for part in 1..=candidate {
            let boundary = range.start + range.len() * part / candidate;
            let to = commands.partition_point(|command| command.start < boundary);
            if to == from {
                continue;
            }
            let seg_from = cuts.binary_search(&from).unwrap();
            let seg_to = cuts.binary_search(&to).unwrap();
            if seg_to == seg_from + 1 {
                cost += segs[seg_from].cost(table);
            } else {
                combined.lengths.fill(0);
                for row in &mut combined.literals {
                    row.fill(0);
                }
                combined.distances.fill(0);
                for seg in &segs[seg_from..seg_to] {
                    combined.add_assign(seg);
                }
                cost += combined.cost(table);
            }
            from = to;
        }
        if cost < lowest_cost {
            lowest_cost = cost;
            parts = candidate;
        }
    }

    let chunks: Vec<_> = text_partitions(commands, range, parts).collect();
    #[cfg(not(target_arch = "wasm32"))]
    if chunks.len() > 1 {
        let writers: Vec<Writer> = chunks
            .par_iter()
            .map(|&(chunk, length, final_chunk)| {
                write_block(chunk, input, length, last && final_chunk, plan)
            })
            .collect();
        let mut bits = Writer::default();
        for w in writers {
            bits.append(w);
        }
        return bits;
    }

    let mut bits = Writer::default();
    for (chunk, length, final_chunk) in chunks {
        bits.append(write_block(chunk, input, length, last && final_chunk, plan));
    }
    bits
}

#[inline]
fn rate(counts: &[u32], table: &[f64]) -> f64 {
    let mut total = 0usize;
    let mut bits = 0.0;
    for &frequency in counts {
        if frequency > 0 {
            let f = frequency as usize;
            total += f;
            // Account for prefix-tree description overhead when comparing splits.
            bits += xlog2x(f, table) - 8.0;
        }
    }
    if total == 0 {
        0.0
    } else {
        xlog2x(total, table) - bits
    }
}

fn is_text(data: &[u8]) -> bool {
    let sample = data.iter().step_by(97);
    let size = sample.len();
    sample
        .filter(|byte| byte.is_ascii_graphic() || byte.is_ascii_whitespace())
        .count()
        * 5
        >= size * 4
}

fn is_text_like(data: &[u8]) -> bool {
    let mut non_zero = 0usize;
    let mut ascii_text = 0usize;
    let mut total = 0usize;
    for &byte in data.iter().step_by(97) {
        total += 1;
        if byte != 0 {
            non_zero += 1;
            if byte.is_ascii_graphic() || byte.is_ascii_whitespace() {
                ascii_text += 1;
            }
        }
    }
    non_zero * 2 >= total && ascii_text * 5 >= non_zero * 4
}

fn write_block(commands: &[Command], input: &[u8], size: usize, last: bool, plan: &Plan) -> Writer {
    let mut command_stats = [0u32; 704];
    let mut writes = Vec::with_capacity(commands.len());
    for command in commands {
        let insert = insert_code(command.insert);
        let copy = copy_code(command.length);
        let symbol = format::command_symbol(insert, copy, command.short == Some(0));
        command_stats[symbol] += 1;
        writes.push((symbol, insert, copy));
    }

    #[cfg(not(target_arch = "wasm32"))]
    let (literal, (command_tree, distance)) = rayon::join(
        || LiteralModel::select(commands, input, plan.context_models),
        || {
            (
                Codebook::new(&command_stats, 15),
                DistanceModel::select(commands, &writes, plan.context_models),
            )
        },
    );
    #[cfg(target_arch = "wasm32")]
    let (literal, (command_tree, distance)) = (
        LiteralModel::select(commands, input, plan.context_models),
        (
            Codebook::new(&command_stats, 15),
            DistanceModel::select(commands, &writes, plan.context_models),
        ),
    );

    let est_bytes = (literal.cost + distance.model.cost + distance.extra_bits) / 8 + 64;
    let mut bits = Writer::with_capacity(est_bytes);
    format::write_meta(&mut bits, size, last, false);
    bits.put(0, 3); // One block type per symbol category.
    bits.put(u32::from(distance.postfix), 2);
    bits.put(distance.direct as u32, 4);
    bits.put(u32::from(literal.mode), 2);
    bits.append(literal.map_bits);
    bits.append(distance.model.map_bits);
    bits.append(literal.tree_bits);
    command_tree.write(&mut bits);
    bits.append(distance.model.tree_bits);

    let single_lit = literal.trees.len() == 1;
    for (i, (command, &(symbol, insert, copy))) in commands.iter().zip(&writes).enumerate() {
        command_tree.put(&mut bits, symbol);
        bits.put(
            (command.insert - INSERT_BASE[insert]) as u32,
            INSERT_BITS[insert],
        );
        bits.put((command.length - COPY_BASE[copy]) as u32, COPY_BITS[copy]);
        if command.insert != 0 {
            if single_lit {
                let tree = &literal.trees[0];
                for &b in &input[command.start..command.start + command.insert] {
                    tree.put(&mut bits, usize::from(b));
                }
            } else {
                let mut prev = byte_before(input, command.start, 1);
                let mut earlier = byte_before(input, command.start, 2);
                for &b in &input[command.start..command.start + command.insert] {
                    let id = context(literal.mode, prev, earlier);
                    literal.trees[usize::from(literal.map[id])].put(&mut bits, usize::from(b));
                    earlier = prev;
                    prev = b;
                }
            }
        }
        if let Some((code, extra, width)) = distance.codes[i] {
            let group = usize::from(distance.model.map[format::distance_context(command.length)]);
            distance.model.trees[group].put(&mut bits, code);
            bits.put(extra, width);
        }
    }
    bits
}

struct LiteralModel {
    mode: u8,
    map: [u8; 64],
    map_bits: Writer,
    tree_bits: Writer,
    trees: Vec<Codebook>,
    cost: usize,
}

enum LiteralCandidate<'a> {
    Borrowed {
        counts: &'a [Histogram],
        mode: u8,
        layout: [usize; 64],
    },
    Owned {
        counts: Vec<Histogram>,
        mode: u8,
        layout: [usize; 64],
    },
}

impl LiteralCandidate<'_> {
    fn counts(&self) -> &[Histogram] {
        match self {
            Self::Borrowed { counts, .. } => counts,
            Self::Owned { counts, .. } => counts,
        }
    }

    fn mode(&self) -> u8 {
        match self {
            Self::Borrowed { mode, .. } | Self::Owned { mode, .. } => *mode,
        }
    }

    fn layout(&self) -> [usize; 64] {
        match self {
            Self::Borrowed { layout, .. } | Self::Owned { layout, .. } => *layout,
        }
    }
}

fn estimate_literal_candidate(counts: &[Histogram], layout: &[usize; 64], table: &[f64]) -> f64 {
    let mut est = 0.0f64;
    let mut active_trees = 0usize;
    let mut remap = [0u8; 64];
    for (group, tally) in counts.iter().enumerate() {
        let mut total = 0usize;
        let mut nonzero = 0usize;
        let mut sum_xlogx = 0.0f64;
        for &c in tally {
            if c != 0 {
                let f = c as usize;
                total += f;
                nonzero += 1;
                sum_xlogx += xlog2x(f, table);
            }
        }
        if total == 0 {
            continue;
        }
        remap[group] = active_trees as u8;
        active_trees += 1;
        if nonzero == 1 {
            est += 12.0;
        } else {
            let entropy = xlog2x(total, table) - sum_xlogx;
            let header = if nonzero <= 4 {
                (4 + nonzero * 8 + usize::from(nonzero == 4)) as f64
            } else {
                32.0 + 4.0 * (nonzero as f64)
            };
            est += entropy + header;
        }
    }
    if active_trees <= 1 {
        return est + 1.0;
    }
    // Estimate context map cost.
    let mut map_counts = [0u32; 64];
    for &g in layout {
        map_counts[usize::from(remap[g])] += 1;
    }
    let mut map_xlogx = 0.0f64;
    let mut map_nonzero = 0usize;
    for &c in &map_counts[..active_trees] {
        if c != 0 {
            map_nonzero += 1;
            map_xlogx += xlog2x(c as usize, table);
        }
    }
    let map_entropy = xlog2x(64, table) - map_xlogx;
    let map_header = if map_nonzero <= 4 {
        (4 + map_nonzero * 6 + 1) as f64
    } else {
        24.0 + 3.5 * (map_nonzero as f64)
    };
    est + 6.0 + map_header + map_entropy
}

fn exact_literal_cost(counts: &[Histogram], layout: [usize; 64]) -> usize {
    let mut remap = [0u8; 64];
    let mut active = 0usize;
    let mut total_bits = 0usize;
    for (group, tally) in counts.iter().enumerate() {
        if tally.iter().all(|&count| count == 0) {
            continue;
        }
        remap[group] = active as u8;
        active += 1;
        total_bits += exact_byte_tree_cost(tally, 15);
    }
    if active == 0 {
        return 13; // 1-symbol empty tree (12 bits) + 1-bit map
    }
    let map = layout.map(|group| remap[group]);
    let map_bits = exact_map_bits(&map, active);
    map_bits + total_bits
}

impl LiteralModel {
    fn select(commands: &[Command], input: &[u8], trials: usize) -> Self {
        let (totals, models) = literal_histograms(commands, input, trials > 3);
        let single_slice = [totals];
        let mut candidates: Vec<LiteralCandidate<'_>> = Vec::with_capacity(8);
        candidates.push(LiteralCandidate::Borrowed {
            counts: &single_slice,
            mode: 0,
            layout: [0; 64],
        });
        for &(mode, groups) in [(2, 16), (1, 8), (2, 64), (1, 64), (0, 64), (3, 64)]
            .iter()
            .take(trials - 1)
        {
            let counts = &models[usize::from(mode)];
            let layout = std::array::from_fn(|id| id * groups / 64);
            if groups == counts.len() {
                candidates.push(LiteralCandidate::Borrowed {
                    counts,
                    mode,
                    layout,
                });
            } else {
                candidates.push(LiteralCandidate::Owned {
                    counts: coarsen(counts, groups),
                    mode,
                    layout,
                });
            }
        }
        if let Some((counts, layout)) = cluster_contexts(&models[2]) {
            candidates.push(LiteralCandidate::Owned {
                counts,
                mode: 2,
                layout,
            });
        }

        // Stage 1: zero-allocation entropy screening across all candidates.
        let table = xlog2x_table();
        let mut scored: Vec<(f64, usize)> = candidates
            .iter()
            .enumerate()
            .map(|(idx, cand)| {
                let layout = cand.layout();
                (estimate_literal_candidate(cand.counts(), &layout, table), idx)
            })
            .collect();
        scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        // Stage 2: exact Huffman + header cost for the top finalists (and baseline 0 + clustered).
        let best_est = scored[0].0;
        let threshold = best_est + (best_est * 0.08).max(1024.0);
        let mut best_idx = 0usize;
        let mut best_cost = exact_literal_cost(candidates[0].counts(), candidates[0].layout());
        let mut checked = 0usize;
        let mut checked_mask = 1u16; // bit 0 already checked
        for &(est, idx) in &scored {
            if idx == 0 {
                continue;
            }
            if checked >= 4 || (checked >= 2 && est > threshold) {
                break;
            }
            let cost = exact_literal_cost(candidates[idx].counts(), candidates[idx].layout());
            checked_mask |= 1u16 << idx;
            if cost < best_cost {
                best_cost = cost;
                best_idx = idx;
            }
            checked += 1;
        }
        // Always exact-check the clustered context model if present (it is compact and often wins).
        let last_idx = candidates.len() - 1;
        if last_idx > 0 && (checked_mask & (1u16 << last_idx)) == 0 {
            let cost = exact_literal_cost(candidates[last_idx].counts(), candidates[last_idx].layout());
            if cost < best_cost {
                best_idx = last_idx;
            }
        }

        // Stage 3: materialize Codebooks & bitstreams ONCE for the winner.
        let winner = &candidates[best_idx];
        Self::with_layout(winner.counts(), winner.mode(), winner.layout())
    }

    fn with_layout(counts: &[Histogram], mode: u8, layout: [usize; 64]) -> Self {
        let mut remap = [0u8; 64];
        let mut trees = Vec::with_capacity(counts.len());
        let mut tree_bits = Writer::default();
        let mut data_length = 0;
        for (group, tally) in counts.iter().enumerate() {
            if tally.iter().all(|&count| count == 0) {
                continue;
            }
            let tree = Codebook::from_byte_counts(tally, 15);
            remap[group] = trees.len() as u8;
            data_length += tree.data_size(tally);
            tree.write(&mut tree_bits);
            trees.push(tree);
        }
        if trees.is_empty() {
            let tree = Codebook::from_byte_counts(&[0u32; 256], 15);
            tree.write(&mut tree_bits);
            trees.push(tree);
        }
        let map = layout.map(|group| remap[group]);
        let map_bits = write_map(&map, trees.len());
        let cost = map_bits.bits() + tree_bits.bits() + data_length;
        Self {
            mode,
            map,
            map_bits,
            tree_bits,
            trees,
            cost,
        }
    }
}

type Histogram = [u32; 256];

fn literal_histograms(
    commands: &[Command],
    input: &[u8],
    full: bool,
) -> (Histogram, [Vec<Histogram>; 4]) {
    let mut totals = [0u32; 256];
    let groups = if full { [64; 4] } else { [0, 8, 64, 0] };
    let mut models = groups.map(|count| vec![[0u32; 256]; count]);
    let [lsb, msb, utf8, signed] = &mut models;
    let msb_shift = if full { 0 } else { 3 };
    for command in commands {
        if command.insert == 0 {
            continue;
        }
        let mut previous = byte_before(input, command.start, 1);
        let mut earlier = byte_before(input, command.start, 2);
        let slice = &input[command.start..command.start + command.insert];
        if full {
            for &byte in slice {
                let symbol = usize::from(byte);
                totals[symbol] += 1;
                lsb[context(0, previous, earlier)][symbol] += 1;
                msb[context(1, previous, earlier)][symbol] += 1;
                utf8[context(2, previous, earlier)][symbol] += 1;
                signed[context(3, previous, earlier)][symbol] += 1;
                earlier = previous;
                previous = byte;
            }
        } else {
            for &byte in slice {
                let symbol = usize::from(byte);
                totals[symbol] += 1;
                msb[context(1, previous, earlier) >> msb_shift][symbol] += 1;
                utf8[context(2, previous, earlier)][symbol] += 1;
                earlier = previous;
                previous = byte;
            }
        }
    }
    (totals, models)
}

struct ContextGroup {
    counts: Histogram,
    mask: [u64; 4],
    total: usize,
    contexts: u64,
}

// The entropy estimate includes a per-symbol description cost. The caller
// still compares the exact trees and map before using this partition.
fn cluster_contexts(tallies: &[Histogram]) -> Option<(Vec<Histogram>, [usize; 64])> {
    const SYMBOL_COST: f64 = 8.0;
    let mut groups = Vec::with_capacity(tallies.len());
    for (ctx, counts) in tallies.iter().enumerate() {
        let mut total = 0usize;
        let mut mask = [0u64; 4];
        for (sym, &count) in counts.iter().enumerate() {
            if count != 0 {
                total += count as usize;
                mask[sym >> 6] |= 1u64 << (sym & 63);
            }
        }
        if total != 0 {
            groups.push(ContextGroup {
                counts: *counts,
                mask,
                total,
                contexts: 1u64 << ctx,
            });
        }
    }
    let size = groups.len();
    let total: usize = groups.iter().map(|group| group.total).sum();
    if size < 3 || !(256..=512 << 10).contains(&total) {
        return None;
    }

    let table = xlog2x_table();
    let merge_cost = |a: &ContextGroup, b: &ContextGroup| -> f64 {
        let mut delta =
            xlog2x(a.total + b.total, table) - xlog2x(a.total, table) - xlog2x(b.total, table);
        for w in 0..4 {
            let mut overlap = a.mask[w] & b.mask[w];
            let base = w << 6;
            while overlap != 0 {
                let bit = overlap.trailing_zeros() as usize;
                overlap &= overlap - 1;
                let sym = base | bit;
                let ca = a.counts[sym] as usize;
                let cb = b.counts[sym] as usize;
                delta -= xlog2x(ca + cb, table) - xlog2x(ca, table) - xlog2x(cb, table) + SYMBOL_COST;
            }
        }
        delta
    };

    let mut pairs = vec![f64::INFINITY; size * size];
    let mut row_min = [(f64::INFINITY, 0usize); 64];
    for a in 0..size {
        let mut best_c = f64::INFINITY;
        let mut best_b = 0;
        let row = a * size;
        for b in a + 1..size {
            let c = merge_cost(&groups[a], &groups[b]);
            pairs[row + b] = c;
            if c < best_c {
                best_c = c;
                best_b = b;
            }
        }
        row_min[a] = (best_c, best_b);
    }

    loop {
        let mut best_a = 0;
        let mut best_b = 0;
        let mut best_cost = f64::INFINITY;
        for a in 0..size {
            if groups[a].total != 0 && row_min[a].0 < best_cost {
                best_cost = row_min[a].0;
                best_a = a;
                best_b = row_min[a].1;
            }
        }
        if best_cost >= 0.0 {
            break;
        }
        let (a, b) = (best_a, best_b);
        let (previous, losing) = groups.split_at_mut(b);
        let (kept, removed) = (&mut previous[a], &mut losing[0]);
        for w in 0..4 {
            let mut m = removed.mask[w];
            kept.mask[w] |= m;
            let base = w << 6;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let sym = base | bit;
                kept.counts[sym] += removed.counts[sym];
            }
        }
        kept.total += removed.total;
        kept.contexts |= removed.contexts;
        removed.total = 0;
        row_min[b] = (f64::INFINITY, 0);

        // Invalidate column b and recompute pairs involving a.
        for other in 0..b {
            pairs[other * size + b] = f64::INFINITY;
        }
        // Recompute row a for all active partners > a.
        let mut new_a_min = f64::INFINITY;
        let mut new_a_partner = 0;
        let row_a = a * size;
        for other in a + 1..size {
            if groups[other].total != 0 {
                let c = merge_cost(&groups[a], &groups[other]);
                pairs[row_a + other] = c;
                if c < new_a_min {
                    new_a_min = c;
                    new_a_partner = other;
                }
            } else {
                pairs[row_a + other] = f64::INFINITY;
            }
        }
        row_min[a] = (new_a_min, new_a_partner);

        // Update rows < a (partner a changed, partner b removed) and rows a+1..b (partner b removed).
        for other in 0..b {
            if other == a || groups[other].total == 0 {
                continue;
            }
            let row_o = other * size;
            if other < a {
                let c = merge_cost(&groups[other], &groups[a]);
                pairs[row_o + a] = c;
                let (cur_min, cur_partner) = row_min[other];
                if cur_partner == a || cur_partner == b {
                    let mut m = f64::INFINITY;
                    let mut p = 0;
                    for col in other + 1..size {
                        let v = pairs[row_o + col];
                        if v < m {
                            m = v;
                            p = col;
                        }
                    }
                    row_min[other] = (m, p);
                } else if c < cur_min {
                    row_min[other] = (c, a);
                }
            } else if row_min[other].1 == b {
                let mut m = f64::INFINITY;
                let mut p = 0;
                for col in other + 1..size {
                    let v = pairs[row_o + col];
                    if v < m {
                        m = v;
                        p = col;
                    }
                }
                row_min[other] = (m, p);
            }
        }
    }

    let mut counts = Vec::new();
    let mut layout = [0; 64];
    for group in groups.into_iter().filter(|group| group.total != 0) {
        for (id, model) in layout.iter_mut().enumerate() {
            if group.contexts & (1 << id) != 0 {
                *model = counts.len();
            }
        }
        counts.push(group.counts);
    }
    Some((counts, layout))
}

fn coarsen(fine: &[Histogram], group_count: usize) -> Vec<Histogram> {
    let mut coarse = vec![[0; 256]; group_count];
    for (target, contexts) in coarse
        .iter_mut()
        .zip(fine.chunks_exact(fine.len() / group_count))
    {
        for source in contexts {
            for (total, &count) in target.iter_mut().zip(source) {
                *total += count;
            }
        }
    }
    coarse
}

fn exact_map_bits(map: &[u8], count: usize) -> usize {
    if count == 1 {
        return 1;
    }
    let count_bits = 4 + (count - 1).ilog2() as usize;
    let mut tally = [0u32; 64];
    for &item in map {
        tally[usize::from(item)] += 1;
    }
    count_bits + 1 + exact_tree_cost(&tally[..count], 15) + 1
}

fn write_map(map: &[u8], count: usize) -> Writer {
    let mut bits = Writer::default();
    format::write_count(&mut bits, count);
    if count > 1 {
        let mut tally = vec![0; count];
        for &item in map {
            tally[usize::from(item)] += 1;
        }
        let model = Codebook::new(&tally, 15);
        bits.put(0, 1);
        model.write(&mut bits);
        for &item in map {
            model.put(&mut bits, usize::from(item));
        }
        bits.put(0, 1);
    }
    bits
}

type DistanceCode = (usize, u32, u8);

struct DistanceModel {
    direct: usize,
    postfix: u8,
    codes: Vec<Option<DistanceCode>>,
    model: DistanceTrees,
    extra_bits: usize,
}

struct DistanceTrees {
    map: [u8; 4],
    map_bits: Writer,
    tree_bits: Writer,
    trees: Vec<Codebook>,
    cost: usize,
}

#[inline(always)]
fn encode_distance_sym(distance: usize, direct_count: usize, postfix: u8) -> (usize, u32, u8) {
    if distance <= direct_count {
        (15 + distance, 0, 0)
    } else {
        let shifted = distance - direct_count - 1;
        let low = shifted & ((1 << postfix) - 1);
        let normalized = (shifted >> postfix) + 4;
        let width = normalized.ilog2() as u8 - 1;
        let side = (normalized >> width) & 1;
        let upper = 2 * (usize::from(width) - 1) + side;
        let code = 16 + direct_count + (upper << postfix) + low;
        (code, (normalized - ((2 + side) << width)) as u32, width)
    }
}

impl DistanceModel {
    fn select(commands: &[Command], writes: &[(usize, usize, usize)], effort: usize) -> Self {
        // Aggregate compact distance summary in ONE pass instead of scanning all commands 10x.
        const MAX_DIRECT: usize = 60; // max direct (15) << max postfix (2)
        let mut short_counts = [0u32; 16];
        let mut small_dists = [0u32; MAX_DIRECT + 1];
        let mut large_dists: Vec<u32> = Vec::new();
        for (command, &(symbol, _, _)) in commands.iter().zip(writes) {
            if command.distance == 0 || symbol < 128 {
                continue;
            }
            if let Some(short) = command.short {
                short_counts[short] += 1;
            } else if command.distance <= MAX_DIRECT {
                small_dists[command.distance] += 1;
            } else {
                large_dists.push(command.distance as u32);
            }
        }

        let candidates = [
            (0usize, 0u8),
            (4, 0),
            (12, 0),
            (0, 1),
            (4, 1),
            (12, 1),
            (0, 2),
            (8, 2),
            (12, 2),
            (15, 2),
        ];

        let mut best_direct = 0usize;
        let mut best_postfix = 0u8;
        let mut best_cost = usize::MAX;
        let mut tally = [0u32; 16 + MAX_DIRECT + (48 << 2)];

        for &(direct, postfix) in candidates.iter().take(effort) {
            let direct_count = direct << postfix;
            let alphabet = 16 + direct_count + (48 << postfix);
            tally[..alphabet].fill(0);
            tally[..16].copy_from_slice(&short_counts);
            let mut extra_bits = 0usize;
            for d in 1..=MAX_DIRECT {
                let freq = small_dists[d];
                if freq != 0 {
                    let (code, _, width) = encode_distance_sym(d, direct_count, postfix);
                    tally[code] += freq;
                    extra_bits += usize::from(width) * freq as usize;
                }
            }
            let pf_mask = (1usize << postfix) - 1;
            let code_base = 16 + direct_count;
            for &d32 in &large_dists {
                let shifted = d32 as usize - direct_count - 1;
                let low = shifted & pf_mask;
                let normalized = (shifted >> postfix) + 4;
                let width = normalized.ilog2() as u8 - 1;
                let side = (normalized >> width) & 1;
                let upper = 2 * (usize::from(width) - 1) + side;
                let code = code_base + (upper << postfix) + low;
                tally[code] += 1;
                extra_bits += usize::from(width);
            }
            let cost = 1 + exact_tree_cost(&tally[..alphabet], 15) + extra_bits;
            if cost < best_cost {
                best_cost = cost;
                best_direct = direct;
                best_postfix = postfix;
            }
        }

        // Materialize `codes` ONCE for the winning `(direct, postfix)`.
        let direct_count = best_direct << best_postfix;
        let alphabet = 16 + direct_count + (48 << best_postfix);
        let mut ctx_counts: [Vec<u32>; 4] = std::array::from_fn(|_| vec![0u32; alphabet]);
        let mut extra_bits = 0usize;
        let mut codes = Vec::with_capacity(commands.len());
        for (command, &(symbol, _, _)) in commands.iter().zip(writes) {
            if command.distance == 0 || symbol < 128 {
                codes.push(None);
                continue;
            }
            let (code, extra, width) = if let Some(short) = command.short {
                (short, 0, 0)
            } else {
                encode_distance_sym(command.distance, direct_count, best_postfix)
            };
            ctx_counts[format::distance_context(command.length)][code] += 1;
            extra_bits += usize::from(width);
            codes.push(Some((code, extra, width)));
        }

        // Choose optimal distance context layout using exact cost before serializing once.
        let mut best_layout = [0usize; 4];
        let mut single_tally = vec![0u32; alphabet];
        for row in &ctx_counts {
            for (sum, &c) in single_tally.iter_mut().zip(row) {
                *sum += c;
            }
        }
        let mut best_tree_cost = 1 + exact_tree_cost(&single_tally, 15);
        let populated = ctx_counts
            .iter()
            .filter(|row| row.iter().any(|&c| c != 0))
            .count();
        if effort > 3 && populated >= 2 {
            let mut group_buf = vec![0u32; alphabet];
            for layout in [[0, 0, 0, 1], [0, 0, 1, 1], [0, 0, 1, 2], [0, 1, 2, 3]] {
                let num_groups = layout[3] + 1;
                let mut active = 0usize;
                let mut remap = [0u8; 4];
                let mut cost = 0usize;
                for g in 0..num_groups {
                    group_buf.fill(0);
                    let mut any = false;
                    for (row, &lg) in ctx_counts.iter().zip(&layout) {
                        if lg == g {
                            for (s, &c) in group_buf.iter_mut().zip(row) {
                                *s += c;
                                any |= c != 0;
                            }
                        }
                    }
                    if any {
                        remap[g] = active as u8;
                        active += 1;
                        cost += exact_tree_cost(&group_buf, 15);
                    }
                }
                let map = layout.map(|g| remap[g]);
                cost += exact_map_bits(&map, active);
                if cost < best_tree_cost {
                    best_tree_cost = cost;
                    best_layout = layout;
                }
            }
        }

        let model = if best_layout == [0; 4] {
            DistanceTrees::build(&[single_tally], [0; 4])
        } else {
            let mut groups = vec![vec![0u32; alphabet]; best_layout[3] + 1];
            for (row, group) in ctx_counts.iter().zip(best_layout) {
                for (sum, &count) in groups[group].iter_mut().zip(row) {
                    *sum += count;
                }
            }
            DistanceTrees::build(&groups, best_layout)
        };

        Self {
            direct: best_direct,
            postfix: best_postfix,
            codes,
            model,
            extra_bits,
        }
    }
}

impl DistanceTrees {
    fn build(counts: &[Vec<u32>], layout: [usize; 4]) -> Self {
        let mut tree_bits = Writer::default();
        let mut trees = Vec::with_capacity(counts.len());
        let mut remap = [0; 4];
        let mut payload = 0;
        for (group, tally) in counts.iter().enumerate() {
            if counts.len() != 1 && tally.iter().all(|&count| count == 0) {
                continue;
            }
            let tree = Codebook::new(tally, 15);
            payload += tree.data_size(tally);
            tree.write(&mut tree_bits);
            remap[group] = trees.len() as u8;
            trees.push(tree);
        }
        let map = layout.map(|group| remap[group]);
        let map_bits = write_map(&map, trees.len());
        let cost = map_bits.bits() + tree_bits.bits() + payload;
        Self {
            map,
            map_bits,
            tree_bits,
            trees,
            cost,
        }
    }
}
