use super::{ans, photo, Tokens, COPY, SYMBOLS};

const BINS: usize = 36;
const MAX_MODELS: usize = 64;
const MODEL_COST: f64 = 36.0;
const MERGE_MAP_SAVING: f64 = 5.0;

#[derive(Clone, Copy)]
struct Population {
    bins: [u32; BINS],
    total: u32,
}

impl Population {
    const EMPTY: Self = Self {
        bins: [0; BINS],
        total: 0,
    };

    fn add(&mut self, value: u16) {
        // Keep small coefficient magnitudes exact and combine the sparse tail by
        // magnitude, preserving its negative/positive split.
        let value = usize::from(value);
        let bin = match value {
            0..=15 => value,
            16..=31 => 16 + (value - 16) / 4 * 2 + (value & 1),
            _ => 24 + 2 * (value.ilog2() as usize - 5) + (value & 1),
        };
        self.bins[bin] += 1;
        self.total += 1;
    }

    fn plus(self, other: Self) -> Self {
        Self {
            bins: std::array::from_fn(|i| self.bins[i] + other.bins[i]),
            total: self.total + other.total,
        }
    }

    fn cost(self, log: &[f64]) -> f64 {
        let bits = |n: u32| {
            log.get(n as usize)
                .copied()
                .unwrap_or_else(|| f64::from(n) * f64::from(n).log2())
        };
        bits(self.total) - self.bins.into_iter().map(bits).sum::<f64>()
    }
}

pub(super) struct BitCosts {
    map: Vec<usize>,
    uints: Vec<photo::Uint>,
    sym_bits: Vec<[f32; 128]>,
}

impl BitCosts {
    pub(super) fn from_models(map: &[usize], models: &[photo::Histogram]) -> Self {
        let uints = models.iter().map(|m| m.uint).collect();
        let sym_bits = models
            .iter()
            .map(|m| {
                let mut table = [12.5f32; 128];
                for (sym, slot) in table.iter_mut().enumerate() {
                    let freq = m.ans.frequency(sym);
                    if freq > 0 {
                        *slot = (ans::TOTAL as f32 / freq as f32).log2();
                    }
                }
                table
            })
            .collect();
        Self {
            map: map.to_vec(),
            uints,
            sym_bits,
        }
    }

    #[inline]
    pub(super) fn token_bits(&self, context: usize, value: u16) -> f32 {
        let cluster = self.map[context];
        let (sym, _, width) = self.uints[cluster].token(usize::from(value));
        let base = if sym < 128 {
            self.sym_bits[cluster][sym]
        } else {
            12.5
        };
        base + f32::from(width)
    }
}

pub(super) fn ac_models(
    groups: &[Tokens],
    num_contexts: usize,
) -> (Vec<usize>, Vec<photo::Histogram>) {
    let mut populations = vec![Population::EMPTY; num_contexts];
    for &(context, value) in groups.iter().flatten() {
        populations[context].add(value);
    }
    let mut active = (0..num_contexts)
        .filter(|&context| populations[context].total != 0)
        .collect::<Vec<_>>();
    active.sort_by_key(|&context| std::cmp::Reverse(populations[context].total));
    let log: Vec<f64> = (0..16_384)
        .map(|n| {
            if n == 0 {
                0.0
            } else {
                f64::from(n) * f64::from(n).log2()
            }
        })
        .collect();
    let mut map = vec![0; num_contexts];
    let mut clusters: Vec<(Population, f64)> = Vec::new();
    for context in active {
        let population = populations[context];
        let cost = population.cost(&log);
        let best = clusters
            .iter()
            .enumerate()
            .map(|(index, &(cluster, current))| {
                let combined = cluster.plus(population);
                (index, combined, combined.cost(&log), current)
            })
            .min_by(|a, b| (a.2 - a.3).total_cmp(&(b.2 - b.3)));
        if let Some((index, combined, new, old)) = best {
            if new - old - cost <= MODEL_COST || clusters.len() == MAX_MODELS {
                map[context] = index;
                clusters[index] = (combined, new);
                continue;
            }
        }
        map[context] = clusters.len();
        clusters.push((population, cost));
    }

    if clusters.is_empty() {
        return (
            map,
            vec![photo::Histogram::from_residuals(
                &[1],
                &[0; SYMBOLS - COPY],
                0,
            )],
        );
    }

    // Build full value counts per cluster (supports arbitrary u16 AC magnitudes up to i16::MAX).
    let mut counts: Vec<Vec<u32>> = vec![Vec::new(); clusters.len()];
    for &(context, value) in groups.iter().flatten() {
        let c = &mut counts[map[context]];
        let v = usize::from(value);
        if v >= c.len() {
            c.resize(v + 1, 0);
        }
        c[v] += 1;
    }

    let k = clusters.len();
    if k > 1 {
        let uint = photo::Uint(4, 1, 0);
        let mut sym_hists: Vec<[u32; 48]> = counts
            .iter()
            .map(|c| {
                let mut h = [0u32; 48];
                for (val, &cnt) in c.iter().enumerate() {
                    if cnt != 0 {
                        h[uint.token(val).0] += cnt;
                    }
                }
                h
            })
            .collect();
        let mut bits: Vec<f64> = sym_hists
            .iter()
            .map(|h| ans::Model::population_cost(h))
            .collect();
        let mut alive = vec![true; k];
        let mut parent: Vec<usize> = (0..k).collect();
        let find_root = |mut id: usize, parent: &[usize]| {
            while parent[id] != id {
                id = parent[id];
            }
            id
        };
        let mut merged = [0u32; 48];
        loop {
            let mut best = (0.0f64, usize::MAX, usize::MAX, 0.0f64);
            for i in 0..k {
                if !alive[i] {
                    continue;
                }
                for j in i + 1..k {
                    if !alive[j] {
                        continue;
                    }
                    for ((m, &a), &b) in merged.iter_mut().zip(&sym_hists[i]).zip(&sym_hists[j]) {
                        *m = a + b;
                    }
                    let lb = photo::entropy(&merged) - bits[i] - bits[j];
                    if lb - MERGE_MAP_SAVING >= best.0 {
                        continue;
                    }
                    let cost = ans::Model::population_cost(&merged);
                    let delta = cost - bits[i] - bits[j] - MERGE_MAP_SAVING;
                    if delta < best.0 {
                        best = (delta, i, j, cost);
                    }
                }
            }
            let (_, keep, drop_idx, merged_cost) = best;
            if keep == usize::MAX {
                break;
            }
            alive[drop_idx] = false;
            parent[drop_idx] = keep;
            let [dst_c, src_c] = counts.get_disjoint_mut([keep, drop_idx]).unwrap();
            if src_c.len() > dst_c.len() {
                dst_c.resize(src_c.len(), 0);
            }
            for (a, &b) in dst_c.iter_mut().zip(src_c.iter()) {
                *a += b;
            }
            let src_h = sym_hists[drop_idx];
            for (a, b) in sym_hists[keep].iter_mut().zip(src_h) {
                *a += b;
            }
            bits[keep] = merged_cost;
        }
        let mut dense = vec![0usize; k];
        let mut kept_counts = Vec::with_capacity(k);
        for (old, c) in counts.into_iter().enumerate() {
            if alive[old] {
                dense[old] = kept_counts.len();
                kept_counts.push(c);
            }
        }
        for entry in &mut map {
            *entry = dense[find_root(*entry, &parent)];
        }
        counts = kept_counts;
    }

    // One K-means-style cross-entropy reassignment pass over active contexts to refine
    // cluster membership after agglomerative merging.
    let k_final = counts.len();
    if k_final > 1 {
        let mut cluster_pops = vec![Population::EMPTY; k_final];
        for (ctx, &pop) in populations.iter().enumerate() {
            if pop.total != 0 {
                cluster_pops[map[ctx]] = cluster_pops[map[ctx]].plus(pop);
            }
        }
        let log_probs: Vec<[f64; BINS]> = cluster_pops
            .iter()
            .map(|pop| {
                let denom = f64::from(pop.total) + 0.5 * BINS as f64;
                std::array::from_fn(|b| (denom / (f64::from(pop.bins[b]) + 0.5)).log2())
            })
            .collect();
        let mut changed = false;
        for (ctx, &pop) in populations.iter().enumerate() {
            if pop.total == 0 {
                continue;
            }
            let cur = map[ctx];
            let mut best_c = cur;
            let mut best_score = f64::INFINITY;
            for (c, lp) in log_probs.iter().enumerate() {
                let mut score = 0.0f64;
                for b in 0..BINS {
                    let n = pop.bins[b];
                    if n != 0 {
                        score += f64::from(n) * lp[b];
                    }
                }
                if score < best_score {
                    best_score = score;
                    best_c = c;
                }
            }
            if best_c != cur {
                map[ctx] = best_c;
                changed = true;
            }
        }
        if changed {
            let mut new_counts: Vec<Vec<u32>> = vec![Vec::new(); k_final];
            for &(context, value) in groups.iter().flatten() {
                let c = &mut new_counts[map[context]];
                let v = usize::from(value);
                if v >= c.len() {
                    c.resize(v + 1, 0);
                }
                c[v] += 1;
            }
            let mut dense = vec![0usize; k_final];
            let mut kept = Vec::with_capacity(k_final);
            for (old, c) in new_counts.into_iter().enumerate() {
                if !c.is_empty() {
                    dense[old] = kept.len();
                    kept.push(c);
                }
            }
            for (ctx, entry) in map.iter_mut().enumerate() {
                if populations[ctx].total != 0 {
                    *entry = dense[*entry];
                }
            }
            counts = kept;
        }
    }

    // Fill unused contexts with the previous active context's cluster so MTF + RLE
    // encodes long empty spans as zero-delta runs.
    let first_active = populations
        .iter()
        .enumerate()
        .find_map(|(ctx, pop)| (pop.total != 0).then_some(map[ctx]))
        .unwrap_or(0);
    let mut prev = first_active;
    for (ctx, entry) in map.iter_mut().enumerate() {
        if populations[ctx].total != 0 {
            prev = *entry;
        } else {
            *entry = prev;
        }
    }

    // Canonicalize cluster IDs in order of first appearance in map for compact MTF coding.
    let mut order = vec![usize::MAX; counts.len()];
    let mut next_id = 0usize;
    for &id in &map {
        if order[id] == usize::MAX {
            order[id] = next_id;
            next_id += 1;
        }
    }
    if next_id == counts.len() {
        let mut reordered: Vec<Vec<u32>> = vec![Vec::new(); counts.len()];
        for (old, c) in counts.into_iter().enumerate() {
            reordered[order[old]] = c;
        }
        counts = reordered;
        for id in &mut map {
            *id = order[*id];
        }
    }

    #[cfg(feature = "parallel")]
    let models = if counts.len() > 1 {
        use rayon::prelude::*;
        counts
            .par_iter()
            .map(|counts| photo::Histogram::from_residuals(counts, &[0; SYMBOLS - COPY], 0))
            .collect()
    } else {
        counts
            .iter()
            .map(|counts| photo::Histogram::from_residuals(counts, &[0; SYMBOLS - COPY], 0))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let models = counts
        .iter()
        .map(|counts| photo::Histogram::from_residuals(counts, &[0; SYMBOLS - COPY], 0))
        .collect();
    (map, models)
}
