use super::{photo, Tokens, CONTEXTS, COPY, SYMBOLS};

const BINS: usize = 36;
const MAX_MODELS: usize = 64;
const MODEL_COST: f64 = 72.0;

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

pub(super) fn ac_models(groups: &[Tokens]) -> (Vec<usize>, Vec<photo::Histogram>) {
    let mut populations = vec![Population::EMPTY; CONTEXTS];
    for &(context, value) in groups.iter().flatten() {
        populations[context].add(value);
    }
    let mut contexts = (0..CONTEXTS)
        .filter(|&context| populations[context].total != 0)
        .collect::<Vec<_>>();
    contexts.sort_by_key(|&context| std::cmp::Reverse(populations[context].total));
    let log: Vec<f64> = (0..16_384)
        .map(|n| {
            if n == 0 {
                0.0
            } else {
                f64::from(n) * f64::from(n).log2()
            }
        })
        .collect();
    let mut map = vec![0; CONTEXTS];
    let mut clusters: Vec<(Population, f64)> = Vec::new();
    for context in contexts {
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

    // Fit the transmitted models with full precision after choosing the map.
    let mut counts = vec![[0; photo::RESIDUAL_VALUES]; clusters.len()];
    for &(context, value) in groups.iter().flatten() {
        counts[map[context]][usize::from(value)] += 1;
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
