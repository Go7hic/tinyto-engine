use super::{
    BitWriter, Candidate, ColorCache, Frequencies, Groups, ImageKind, ImageStream, candidate,
    write_image,
};

const MAX_MERGES: usize = 6;

fn histogram_cost(histogram: &[Vec<u32>; 5], other: Option<&[Vec<u32>; 5]>, lookup: &[f64]) -> f64 {
    let mut bits = 0.0;
    for (channel, counts) in histogram.iter().enumerate() {
        let mut total = 0;
        let mut used = 0;
        let mut symbols = 0.0;
        if let Some(other) = other {
            for (&a, &b) in counts.iter().zip(&other[channel]) {
                let count = a + b;
                if count != 0 {
                    total += count;
                    used += 1;
                    symbols += crate::slog_f64(lookup, count);
                }
            }
        } else {
            for &count in counts {
                if count != 0 {
                    total += count;
                    used += 1;
                    symbols += crate::slog_f64(lookup, count);
                }
            }
        }
        if total != 0 {
            // Use Shannon entropy plus an estimate of the code-length header.
            bits += crate::slog_f64(lookup, total) - symbols + f64::from(16 + 9 * used);
        }
    }
    bits
}

pub(super) fn refine(
    header: BitWriter,
    width: usize,
    mut stream: ImageStream,
    mut counts: Frequencies,
    extra_bits: usize,
) -> ImageStream {
    let Some(groups) = &stream.groups else {
        return stream;
    };
    let lookup = crate::slog_f64_table();
    let count = groups.count;
    let mut group_costs: Vec<_> = counts
        .iter()
        .map(|group| histogram_cost(group, None, lookup))
        .collect();
    let mut deltas = vec![vec![f64::INFINITY; count]; count];
    for (a, row) in deltas.iter_mut().enumerate() {
        for (b, delta) in row.iter_mut().enumerate().skip(a + 1) {
            *delta = histogram_cost(&counts[a], Some(&counts[b]), lookup)
                - group_costs[a]
                - group_costs[b];
        }
    }

    let mut active = vec![true; count];
    let mut remap: Vec<_> = (0..count).collect();
    let mut checkpoint = None;
    let mut merges = 0;
    for _ in 0..MAX_MERGES {
        let mut best_delta = 0.0;
        let mut pair = None;
        for (a, row) in deltas.iter().enumerate() {
            for (b, &delta) in row.iter().enumerate().skip(a + 1) {
                if delta < best_delta {
                    best_delta = delta;
                    pair = Some((a, b));
                }
            }
        }
        let Some((a, b)) = pair else { break };
        let (left, right) = counts.split_at_mut(b);
        for (target, source) in left[a].iter_mut().zip(&right[0]) {
            for (target, source) in target.iter_mut().zip(source) {
                *target += source;
            }
        }
        group_costs[a] = histogram_cost(&counts[a], None, lookup);
        active[b] = false;
        for id in &mut remap {
            if *id == b {
                *id = a;
            }
        }
        merges += 1;
        if merges == 3 {
            checkpoint = Some(encode_merged(
                header.clone(),
                width,
                groups,
                &counts,
                &remap,
                extra_bits,
                stream.cache.as_ref(),
            ));
        }
        if merges == MAX_MERGES {
            break;
        }
        // Only costs involving a changed histogram need to be recomputed.
        for (i, &active) in active.iter().enumerate() {
            deltas[i.min(b)][i.max(b)] = f64::INFINITY;
            if i != a && active {
                deltas[i.min(a)][i.max(a)] = histogram_cost(&counts[a], Some(&counts[i]), lookup)
                    - group_costs[a]
                    - group_costs[i];
            }
        }
    }
    if merges == 0 {
        return stream;
    }
    let last = if merges == 3 {
        checkpoint.take().unwrap()
    } else {
        encode_merged(
            header.clone(),
            width,
            groups,
            &counts,
            &remap,
            extra_bits,
            stream.cache.as_ref(),
        )
    };
    // The estimated merge cost does not include the exact cost of the group map.
    // Keep the intermediate result only when the final bit count is smaller.
    for (trial, merged_groups) in std::iter::once(last).chain(checkpoint) {
        if trial.total_bits.div_ceil(16) < stream.candidate.total_bits.div_ceil(16) {
            stream.candidate = trial;
            stream.groups = merged_groups;
        }
    }
    reassign(header, width, stream)
}

fn encode_merged(
    header: BitWriter,
    width: usize,
    groups: &Groups,
    counts: &Frequencies,
    remap: &[usize],
    extra_bits: usize,
    cache: Option<&ColorCache>,
) -> (Candidate, Option<Groups>) {
    let mut rank = vec![0u8; groups.count];
    let mut reduced = Frequencies::new();
    for (i, histogram) in counts.iter().enumerate() {
        if remap[i] == i {
            rank[i] = reduced.len() as u8;
            reduced.push(histogram.clone());
        }
    }
    let merged_groups = if reduced.len() == 1 {
        None
    } else {
        let mut merged = groups.clone();
        merged.count = reduced.len();
        let new_id = |id: u8| rank[remap[usize::from(id)]];
        for id in &mut merged.token_groups {
            *id = new_id(*id);
        }
        for label in &mut merged.labels {
            *label = u32::from_le_bytes([0, new_id((*label >> 8) as u8), 0, 255]);
        }
        merged.map = BitWriter::default();
        write_image(
            &mut merged.map,
            &merged.labels,
            width.div_ceil(1 << merged.tile_bits),
            ImageKind::Subimage,
        );
        Some(merged)
    };
    let trial = candidate(
        header,
        &reduced,
        extra_bits,
        true,
        merged_groups.as_ref(),
        cache,
    );
    (trial, merged_groups)
}

fn reassign(header: BitWriter, width: usize, mut stream: ImageStream) -> ImageStream {
    use super::{NO_HIT, Token, channels, frequencies_for_groups, prefix, tile_positions};

    let (Some(groups), Some(cache)) = (&stream.groups, &stream.cache) else {
        return stream;
    };
    if cache.bits < 7 {
        return stream;
    }
    let columns = width.div_ceil(1 << groups.tile_bits);
    let id = |i| (groups.labels[i] >> 8) as u8;
    let mut options = Vec::with_capacity(groups.labels.len());
    for i in 0..groups.labels.len() {
        let mut candidates = [id(i); 5];
        let mut count = 1;
        for neighbor in [
            (i % columns != 0).then(|| i - 1),
            (i % columns + 1 != columns && i + 1 < groups.labels.len()).then(|| i + 1),
            (i >= columns).then(|| i - columns),
            (i + columns < groups.labels.len()).then(|| i + columns),
        ]
        .into_iter()
        .flatten()
        {
            let group = id(neighbor);
            if !candidates[..count].contains(&group) {
                candidates[count] = group;
                count += 1;
            }
        }
        options.push((candidates, count));
    }

    // Price the existing tokens against adjacent groups' tables. A final
    // candidate rebuild accounts for the cost of both the map and the tables.
    let prices: Vec<_> = stream
        .candidate
        .trees
        .iter()
        .map(|trees| {
            trees.each_ref().map(|tree| {
                tree.huffman
                    .lengths
                    .iter()
                    .map(|&length| match length {
                        0 => 15,
                        _ if tree.symbols == 1 => 0,
                        _ => length,
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut costs = vec![[0u32; 5]; groups.labels.len()];
    let positions = tile_positions(&stream.tokens, width, groups.tile_bits);
    for (index, (&token, tile)) in stream.tokens.iter().zip(positions).enumerate() {
        let (candidates, count) = options[tile];
        if count == 1 {
            continue;
        }
        let candidates = candidates[..count]
            .iter()
            .map(|&id| &prices[usize::from(id)]);
        let costs = costs[tile].iter_mut();
        let hit = cache.hits[index];
        if hit != NO_HIT {
            for (cost, price) in costs.zip(candidates) {
                *cost += u32::from(price[0][280 + usize::from(hit)]);
            }
        } else {
            match token {
                Token::Literal(pixel) => {
                    let [g, r, b, a] = channels(pixel);
                    for (cost, price) in costs.zip(candidates) {
                        *cost += u32::from(price[0][g])
                            + u32::from(price[1][r])
                            + u32::from(price[2][b])
                            + u32::from(price[3][a]);
                    }
                }
                Token::Copy { length, distance } => {
                    let (length, _, _) = prefix(u32::from(length));
                    let (distance, _, _) = prefix(distance);
                    for (cost, price) in costs.zip(candidates) {
                        *cost += u32::from(price[0][256 + length]) + u32::from(price[4][distance]);
                    }
                }
            }
        }
    }

    let mut updated = Groups {
        map: BitWriter::default(),
        tile_bits: groups.tile_bits,
        count: groups.count,
        labels: groups.labels.clone(),
        token_groups: Vec::with_capacity(stream.tokens.len()),
    };
    let mut changed = false;
    let mut used = [false; 32];
    for ((label, (candidates, count)), cost) in updated.labels.iter_mut().zip(options).zip(costs) {
        let best = (0..count).min_by_key(|&i| cost[i]).unwrap();
        let chosen = if cost[best] < cost[0] { best } else { 0 };
        let group = candidates[chosen];
        used[usize::from(group)] = true;
        changed |= chosen != 0;
        *label = u32::from_le_bytes([0, group, 0, 255]);
    }
    if !changed {
        return stream;
    }
    let mut remap = [0u8; 32];
    let mut count = 0;
    for (id, used) in used.into_iter().enumerate() {
        if used {
            remap[id] = count;
            count += 1;
        }
    }
    let (updated, counts, extra_bits) = if count == 1 {
        let (counts, extra_bits) =
            frequencies_for_groups(&stream.tokens, 1, std::iter::repeat(0), Some(cache));
        (None, counts, extra_bits)
    } else {
        for label in &mut updated.labels {
            let group = remap[usize::from((*label >> 8) as u8)];
            *label = u32::from_le_bytes([0, group, 0, 255]);
        }
        updated.count = usize::from(count);
        let positions = tile_positions(&stream.tokens, width, updated.tile_bits);
        let labels = &updated.labels;
        let token_groups = &mut updated.token_groups;
        let ids = positions
            .map(|tile| (labels[tile] >> 8) as u8)
            .inspect(|&id| token_groups.push(id));
        let (counts, extra_bits) =
            frequencies_for_groups(&stream.tokens, updated.count, ids, Some(cache));
        write_image(
            &mut updated.map,
            &updated.labels,
            columns,
            ImageKind::Subimage,
        );
        (Some(updated), counts, extra_bits)
    };
    let trial = candidate(
        header,
        &counts,
        extra_bits,
        true,
        updated.as_ref(),
        Some(cache),
    );
    if trial.total_bits.div_ceil(16) < stream.candidate.total_bits.div_ceil(16) {
        stream.candidate = trial;
        stream.groups = updated;
    }
    stream
}
