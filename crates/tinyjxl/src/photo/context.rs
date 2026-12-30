//! Train Modular contexts from small raster patches.
use super::*;

mod deep;
mod palette;
mod separable;
#[cfg(test)]
pub(crate) use palette::candidates as palette_candidates;
pub(crate) use palette::encode as encode_palette;
pub(crate) use separable::encode as encode_separable;

const PROPERTIES: [u16; 14] = [1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 19, 6, 7, 15];
const LUMA_ERROR: usize = 10;

fn luma_property(channel: usize) -> Option<u16> {
    match channel {
        // The two chroma channels reference luma one or two positions back.
        1 => Some(19),
        2 => Some(23),
        _ => None,
    }
}
const BUCKETS: usize = 16;
const TOKENS: usize = 32;
const UINT: Uint = Uint(4, 1, 0);

fn thresholds(
    property: usize,
    size: usize,
    first_stream: i16,
    groups: usize,
) -> [i16; BUCKETS - 1] {
    match PROPERTIES[property] {
        1 => std::array::from_fn(|i| {
            let stride = groups.div_ceil(BUCKETS);
            first_stream + (i * stride) as i16 - 1
        }),
        2 | 3 => std::array::from_fn(|i| ((i + 1) * size / BUCKETS - 1) as i16),
        6 | 7 => [0, 1, 2, 3, 4, 7, 11, 15, 21, 28, 63, 127, 191, 253, 254],
        9 => [-64, -32, -16, -8, -4, -2, -1, 0, 1, 3, 7, 31, 79, 151, 223],
        15 => [
            -129, -65, -33, -17, -9, -5, -1, 0, 3, 7, 15, 31, 63, 127, 255,
        ],
        _ => [-33, -17, -9, -5, -3, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64],
    }
}

fn features(
    n: Neighbors,
    x: usize,
    y: usize,
    stream: i16,
    previous_gradient: i16,
    error: i16,
    luma_error: i16,
) -> [i16; PROPERTIES.len()] {
    [
        stream,
        y as i16,
        x as i16,
        n.left - previous_gradient,
        n.left + n.top - n.diagonal,
        n.left - n.diagonal,
        n.diagonal - n.top,
        n.top - n.top_right,
        n.top - n.top_top,
        n.left - n.left_left,
        luma_error,
        n.top,
        n.left,
        error,
    ]
}

// The reference property uses the previous channel's clamped gradient
// with a zero left neighbor at the start of each row.
fn fill_reference_residuals(plane: &[i16], width: usize, residuals: &mut Vec<i16>) {
    residuals.clear();
    for (y, row) in plane.chunks_exact(width).enumerate() {
        if y == 0 {
            let mut left = 0;
            residuals.extend(row.iter().map(|&value| {
                let delta = value - left;
                left = value;
                delta
            }));
            continue;
        }
        let previous = &plane[(y - 1) * width..][..width];
        let (mut left, mut diagonal) = (0, 0);
        residuals.extend(row.iter().zip(previous).map(|(&value, &top)| {
            let delta = value - (left + top - diagonal).clamp(left.min(top), left.max(top));
            left = value;
            diagonal = top;
            delta
        }));
    }
}

#[derive(Clone, Copy)]
struct Sample {
    buckets: [u8; PROPERTIES.len()],
    symbols: [u8; 2],
    extra: [u8; 2],
}

#[derive(Clone, Copy, PartialEq)]
enum Branch {
    Leaf {
        predictor: Predictor,
        context: usize,
    },
    Split {
        property: usize,
        threshold: i16,
        high: usize,
        low: usize,
    },
}

struct Trainer<'a, const N: usize> {
    samples: Vec<Sample>,
    thresholds: [[i16; N]; PROPERTIES.len()],
    n_log_n: &'a [f64],
    tree: Vec<Branch>,
    contexts: usize,
    allow_weighted: bool,
    secondary: Predictor,
    use_pixel_values: bool,
    limits: TreeLimits,
}

#[derive(Clone, Copy)]
struct TreeLimits {
    depth: usize,
    min_samples: usize,
    min_leaf_samples: usize,
    split_cost: f64,
    balance_by_cost: bool,
    weighted_penalty: f64,
}

impl TreeLimits {
    const DEFAULT: Self = Self {
        depth: 10,
        min_samples: 112,
        min_leaf_samples: 40,
        split_cost: 18.0,
        balance_by_cost: false,
        weighted_penalty: 0.08,
    };
    const WIDE: Self = Self {
        depth: 12,
        balance_by_cost: true,
        ..Self::DEFAULT
    };
}

#[derive(Clone, Copy, Default)]
struct Counts {
    symbols: [u32; TOKENS],
    extra: u32,
    total: u32,
}

impl Counts {
    fn add(&mut self, sample: &Sample, predictor: usize) {
        self.symbols[sample.symbols[predictor] as usize] += 1;
        self.extra += u32::from(sample.extra[predictor]);
        self.total += 1;
    }

    fn merge(&mut self, other: &Self, symbols: usize) {
        for (a, &b) in self.symbols[..symbols].iter_mut().zip(&other.symbols) {
            *a += b;
        }
        self.extra += other.extra;
        self.total += other.total;
    }

    fn subtract(&mut self, other: &Self, symbols: usize) {
        for (a, &b) in self.symbols[..symbols].iter_mut().zip(&other.symbols) {
            *a -= b;
        }
        self.extra -= other.extra;
        self.total -= other.total;
    }
}

fn weighted_residual(
    weighted: &mut super::super::weighted::Predictor,
    x: usize,
    n: Neighbors,
) -> (usize, i16) {
    let (prediction, error) = weighted.predict(x, n.value, n.left, n.top, n.top_right);
    let delta = n.value - prediction;
    (((delta << 1) ^ (delta >> 15)) as usize, error)
}

impl<const N: usize> Trainer<'_, N> {
    fn grow(&mut self, start: usize, end: usize, depth: usize, rest: usize) -> usize {
        if self.allow_weighted {
            self.grow_with::<2>(start, end, depth, rest, None, &mut Vec::new())
        } else {
            self.grow_with::<1>(start, end, depth, rest, None, &mut Vec::new())
        }
    }

    fn histogram<const P: usize>(
        &self,
        samples: &[Sample],
        pool: &mut Vec<Vec<[Counts; P]>>,
    ) -> Vec<[Counts; P]> {
        let buckets = N + 1;
        let properties = PROPERTIES.len() - usize::from(P == 1);
        let mut histogram = pool
            .pop()
            .unwrap_or_else(|| vec![[Counts::default(); P]; properties * buckets]);
        histogram.fill([Counts::default(); P]);
        for sample in samples {
            for (property, &bucket) in sample.buckets[..properties].iter().enumerate() {
                for predictor in 0..P {
                    histogram[property * buckets + bucket as usize][predictor]
                        .add(sample, predictor);
                }
            }
        }
        histogram
    }

    fn grow_with<const P: usize>(
        &mut self,
        start: usize,
        end: usize,
        depth: usize,
        rest: usize,
        prepared: Option<Vec<[Counts; P]>>,
        pool: &mut Vec<Vec<[Counts; P]>>,
    ) -> usize {
        let node = self.tree.len();
        let predictor_count = P;
        let buckets = N + 1;
        let properties = PROPERTIES.len() - usize::from(P == 1);
        let mut counts = [Counts::default(); P];
        let mut histogram = prepared.or_else(|| {
            (depth < self.limits.depth && rest > 1 && end - start >= self.limits.min_samples)
                .then(|| self.histogram(&self.samples[start..end], pool))
        });
        if let Some(hist) = &histogram {
            for bucket in &hist[..buckets] {
                for (total, count) in counts.iter_mut().zip(bucket) {
                    total.merge(count, TOKENS);
                }
            }
        } else {
            for sample in &self.samples[start..end] {
                for (index, count) in counts.iter_mut().enumerate() {
                    count.add(sample, index);
                }
            }
        }
        // No descendant histogram can use symbols absent at this node.
        let symbols = counts
            .iter()
            .filter_map(|count| count.symbols.iter().rposition(|&n| n != 0))
            .max()
            .map_or(1, |last| last + 1);
        let n_log_n = &self.n_log_n;
        let cost = |count: &Counts, total: usize, predictor: usize| {
            n_log_n[total]
                - count.symbols[..symbols]
                    .iter()
                    .map(|&n| n_log_n[n as usize])
                    .sum::<f64>()
                + f64::from(count.extra)
                + if predictor == 1 {
                    total as f64 * self.limits.weighted_penalty
                } else {
                    0.0
                }
        };
        let (predictor, leaf_cost) = (0..predictor_count)
            .map(|pred| (pred, cost(&counts[pred], end - start, pred)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let mut best = (leaf_cost - self.limits.split_cost, None);
        if let Some(histograms) = &histogram {
            for property in 0..properties {
                if matches!(property, 11 | 12) && !self.use_pixel_values {
                    continue;
                }
                let mut low = [Counts::default(); P];
                let mut high = counts;
                let mut lower = 0;
                for cutoff in 0..N {
                    let bucket = &histograms[property * buckets + cutoff];
                    if bucket[0].total == 0 {
                        continue;
                    }
                    lower += bucket[0].total as usize;
                    let upper = end - start - lower;
                    for pred in 0..predictor_count {
                        low[pred].merge(&bucket[pred], symbols);
                        high[pred].subtract(&bucket[pred], symbols);
                    }
                    if lower < self.limits.min_leaf_samples || upper < self.limits.min_leaf_samples
                    {
                        continue;
                    }
                    let side_cost = |counts: &[Counts], len| {
                        (0..predictor_count)
                            .map(|pred| cost(&counts[pred], len, pred))
                            .fold(f64::INFINITY, f64::min)
                    };
                    let low_bits = side_cost(&low, lower);
                    let high_bits = side_cost(&high, upper);
                    let bits = low_bits + high_bits;
                    if bits < best.0 {
                        best = (bits, Some((property, cutoff, low_bits, high_bits)));
                    }
                }
            }
        }
        let leaf = Branch::Leaf {
            predictor: if predictor == 0 {
                Predictor::Gradient
            } else {
                self.secondary
            },
            context: self.contexts,
        };
        self.tree.push(leaf);
        if let Some((property, cutoff, low_bits, high_bits)) = best.1 {
            let mut mid = start;
            for index in start..end {
                if self.samples[index].buckets[property] as usize <= cutoff {
                    self.samples.swap(index, mid);
                    mid += 1;
                }
            }
            // Flat regions can hold most of the samples and need few contexts.
            // Give the child regions budget for both coverage and coding cost.
            let share = if self.limits.balance_by_cost && low_bits + high_bits > 0.0 {
                let by_count = (mid - start) as f64 / (end - start) as f64;
                let by_cost = low_bits / (low_bits + high_bits);
                (rest as f64 * ((by_count + by_cost) * 0.5)) as usize
            } else {
                rest * (mid - start) / (end - start)
            }
            .clamp(1, rest - 1);
            let mut children = [None, None];
            if let Some(mut hist) = histogram.take() {
                let left_len = mid - start;
                let right_len = end - mid;
                if depth + 1 < self.limits.depth
                    && share > 1
                    && rest - share > 1
                    && left_len.min(right_len) >= self.limits.min_samples
                    && left_len.max(right_len) >= 2 * buckets * symbols
                {
                    let (smaller, larger, range) = if left_len <= right_len {
                        (0, 1, start..mid)
                    } else {
                        (1, 0, mid..end)
                    };
                    // Child counts add to the parent, so scan only the smaller partition.
                    let small = self.histogram(&self.samples[range], pool);
                    for (total, removed) in hist.iter_mut().zip(&small) {
                        for (total, removed) in total.iter_mut().zip(removed) {
                            total.subtract(removed, symbols);
                        }
                    }
                    children[smaller] = Some(small);
                    children[larger] = Some(hist);
                } else {
                    pool.push(hist);
                }
            }
            let [left_hist, right_hist] = children;
            let low = self.grow_with::<P>(start, mid, depth + 1, share, left_hist, pool);
            let high = self.grow_with::<P>(mid, end, depth + 1, rest - share, right_hist, pool);
            self.tree[node] = Branch::Split {
                property,
                threshold: self.thresholds[property][cutoff],
                low,
                high,
            };
        } else {
            if let Some(hist) = histogram {
                pool.push(hist);
            }
            self.contexts += 1;
        }
        node
    }
}

fn first_stream(image: &Image<'_>, size: usize) -> i16 {
    if image.width <= size && image.height <= size {
        0
    } else {
        first_ac_stream(image, size)
    }
}

struct Candidate {
    trees: Vec<Vec<Branch>>,
    contexts: usize,
}

impl Candidate {
    fn new(mut trees: Vec<Vec<Branch>>, _weighted: bool) -> Self {
        let mut contexts = 0;
        for tree in &mut trees {
            let offset = contexts;
            for branch in tree {
                if let Branch::Leaf { context, .. } = branch {
                    *context += offset;
                    contexts += 1;
                }
            }
        }
        Self { trees, contexts }
    }
}

// Specialize each channel's lookup for the stream ID before scanning its samples.
#[derive(Clone, Copy)]
struct Lookup {
    threshold: i16,
    property: u8,
    child: u8,
    leaf: u32,
}

const LEAF: u8 = u8::MAX;
const PREDICTOR_MASK: u32 = 15;

fn compile(
    tree: &[Branch],
    index: usize,
    stream: Option<i16>,
    lookup: &mut Vec<Lookup>,
    at: usize,
) -> bool {
    match tree[index] {
        Branch::Leaf { predictor, context } => {
            let weighted = matches!(predictor, Predictor::Weighted);
            lookup[at] = Lookup {
                threshold: 0,
                property: LEAF,
                child: 0,
                leaf: ((context as u32) << CONTEXT_SHIFT) | predictor as u32,
            };
            weighted
        }
        Branch::Split {
            property,
            threshold,
            high,
            low,
        } => {
            if let Some(stream) = stream.filter(|_| PROPERTIES[property] == 1) {
                let chosen = if stream > threshold { high } else { low };
                return compile(tree, chosen, Some(stream), lookup, at);
            }
            let child = lookup.len();
            lookup.resize(child + 2, lookup[at]);
            lookup[at] = Lookup {
                threshold,
                property: property as u8,
                child: child as u8,
                leaf: 0,
            };
            let low_weighted = compile(tree, low, stream, lookup, child);
            let high_weighted = compile(tree, high, stream, lookup, child + 1);
            PROPERTIES[property] == 15 || low_weighted || high_weighted
        }
    }
}

#[derive(Default)]
struct ScanBuffers {
    lookup: Vec<Lookup>,
    residuals: Vec<u32>,
    luma_errors: Vec<i16>,
}

fn scan_patch(
    tree: &[Branch],
    plane: &[i16],
    width: usize,
    stream: i16,
    origin: (usize, usize),
    luma: Option<&[i16]>,
    buffers: &mut ScanBuffers,
) {
    let ScanBuffers {
        lookup,
        residuals,
        luma_errors,
    } = buffers;
    residuals.clear();
    if plane.len() >= (2 * GROUP).pow(2) {
        residuals.reserve_exact(plane.len());
    }
    lookup.clear();
    lookup.push(Lookup {
        threshold: 0,
        property: LEAF,
        child: 0,
        leaf: 0,
    });
    let weighted = compile(tree, 0, Some(stream), lookup, 0);
    let mut used_mask = 0u16;
    for node in lookup.iter() {
        if node.property != LEAF {
            used_mask |= 1u16 << node.property;
        }
    }
    let luma_errors = ((used_mask & (1u16 << LUMA_ERROR)) != 0).then(|| {
        if luma_errors.is_empty() {
            let plane = luma.expect("luma residual split requires a chroma channel");
            fill_reference_residuals(plane, width, luma_errors);
        }
        luma_errors.as_slice()
    });
    if weighted {
        scan_rows::<true>(
            lookup,
            used_mask,
            plane,
            width,
            origin,
            luma_errors,
            residuals,
        );
    } else {
        scan_rows::<false>(
            lookup,
            used_mask,
            plane,
            width,
            origin,
            luma_errors,
            residuals,
        );
    }
}

fn scan_rows<const WEIGHTED: bool>(
    lookup: &[Lookup],
    used_mask: u16,
    plane: &[i16],
    width: usize,
    (origin_x, origin_y): (usize, usize),
    luma_errors: Option<&[i16]>,
    residuals: &mut Vec<u32>,
) {
    let mut weighted = WEIGHTED.then(|| super::super::weighted::Predictor::new(width));
    if used_mask == 0 {
        let leaf = lookup[0].leaf;
        let context_bits = leaf & !PREDICTOR_MASK;
        let predictor = leaf & PREDICTOR_MASK;
        for (y, row) in plane.chunks_exact(width).enumerate() {
            let prior = &plane[y.saturating_sub(1) * width..][..width];
            let mut left = if y == 0 { 0 } else { prior[0] };
            let mut diagonal = left;
            for (x, &value) in row.iter().enumerate() {
                let top = if y == 0 { left } else { prior[x] };
                let residual = match predictor {
                    6 => {
                        let top_right = if y == 0 {
                            top
                        } else if x + 1 < width {
                            prior[x + 1]
                        } else {
                            top
                        };
                        let (prediction, _) =
                            weighted.as_mut().unwrap().predict(x, value, left, top, top_right);
                        let delta = value - prediction;
                        ((delta << 1) ^ (delta >> 15)) as u32
                    }
                    5 => u32::from(super::super::gradient_residual(value, left, top, diagonal)),
                    _ => {
                        let d = value - top;
                        ((d << 1) ^ (d >> 15)) as u32
                    }
                };
                residuals.push(residual | context_bits);
                left = value;
                diagonal = if y == 0 { left } else { top };
            }
            if let Some(wp) = &mut weighted {
                wp.end_row();
            }
        }
        return;
    }

    let need_top_right = WEIGHTED || (used_mask & (1 << 7)) != 0;
    let need_prev = (used_mask & (1 << 3)) != 0;
    let need_grad = (used_mask & ((1 << 3) | (1 << 4))) != 0;
    let need_left_left = (used_mask & (1 << 9)) != 0;

    for (y, row) in plane.chunks_exact(width).enumerate() {
        let prior = &plane[y.saturating_sub(1) * width..][..width];
        let prior2 = &plane[y.saturating_sub(2) * width..][..width];
        let luma_row = luma_errors.map(|errors| &errors[y * width..][..width]);
        let row_y = (origin_y + y) as i16;
        let has_prior2 = y > 1;
        let mut left = if y == 0 { 0 } else { prior[0] };
        let mut left_left = left;
        let mut diagonal = left;
        let mut prev = 0;
        for (x, &value) in row.iter().enumerate() {
            let top = if y == 0 { left } else { prior[x] };
            let top_right = if need_top_right {
                if y == 0 {
                    top
                } else if x + 1 < width {
                    prior[x + 1]
                } else {
                    top
                }
            } else {
                0
            };
            let (wp, error) = if let Some(wp) = &mut weighted {
                let (prediction, error) = wp.predict(x, value, left, top, top_right);
                let delta = value - prediction;
                (((delta << 1) ^ (delta >> 15)) as u32, error)
            } else {
                (0, 0)
            };
            let gradient = if need_grad { left + top - diagonal } else { 0 };
            let mut node = lookup[0];
            while node.property != LEAF {
                let prop = match node.property {
                    1 => row_y,
                    2 => (origin_x + x) as i16,
                    3 => left - prev,
                    4 => gradient,
                    5 => left - diagonal,
                    6 => diagonal - top,
                    7 => top - top_right,
                    8 => {
                        if has_prior2 {
                            top - prior2[x]
                        } else {
                            0
                        }
                    }
                    9 => {
                        if x > 1 {
                            left - left_left
                        } else {
                            0
                        }
                    }
                    10 => luma_row.map_or(0, |row| row[x]),
                    11 => top,
                    12 => left,
                    13 => error,
                    _ => 0,
                };
                node = lookup[node.child as usize + usize::from(prop > node.threshold)];
            }
            let predictor = node.leaf & PREDICTOR_MASK;
            let residual = match predictor {
                6 => wp,
                5 => u32::from(super::super::gradient_residual(value, left, top, diagonal)),
                _ => {
                    let predicted = match predictor {
                        2 => top,
                        _ => unreachable!(),
                    };
                    let d = value - predicted;
                    ((d << 1) ^ (d >> 15)) as u32
                }
            };
            residuals.push(residual | (node.leaf & !PREDICTOR_MASK));
            if need_prev {
                prev = gradient;
            }
            if need_left_left {
                left_left = left;
            }
            left = value;
            diagonal = if y == 0 { left } else { top };
        }
        if let Some(wp) = &mut weighted {
            wp.end_row();
        }
    }
}

pub(super) struct NumericTree {
    branches: Vec<Branch>,
    pub(super) count: usize,
}

impl NumericTree {
    pub(super) fn fit(
        groups: &[NumericPlanes],
        channel: usize,
        first: i16,
        leaves: usize,
        predictor: Option<Predictor>,
    ) -> Self {
        let max_width = groups.iter().map(|g| g[channel].0).max().unwrap();
        let max_height = groups
            .iter()
            .map(|g| g[channel].1.len() / g[channel].0)
            .max()
            .unwrap();
        let thresholds = [[0; BUCKETS - 1]; PROPERTIES.len()];
        let mut thresholds = thresholds;
        for (i, t) in thresholds.iter_mut().enumerate() {
            *t = self::thresholds(
                i,
                if i == 1 { max_height } else { max_width },
                first,
                groups.len(),
            );
        }
        let step = groups
            .iter()
            .map(|g| g[channel].1.len())
            .sum::<usize>()
            .div_ceil(32_768)
            .max(1);
        let mut samples = Vec::new();
        for (group, planes) in groups.iter().enumerate() {
            let (width, plane) = &planes[channel];
            let mut wp = (predictor == Some(Predictor::Weighted))
                .then(|| super::super::weighted::Predictor::new(*width));
            for y in 0..plane.len() / width {
                let mut previous = 0;
                for x in 0..*width {
                    let n = neighbors(plane, *width, x, y);
                    let residual = n.residual(Predictor::Gradient);
                    let (weighted, error) = if let Some(wp) = &mut wp {
                        weighted_residual(wp, x, n)
                    } else {
                        (predictor.map_or(residual, |p| n.residual(p)), 0)
                    };
                    let f = features(n, x, y, first + group as i16, previous, error, 0);
                    previous = n.left + n.top - n.diagonal;
                    if (y * width + x + group) % step != 0 {
                        continue;
                    }
                    let (a, _, a_width) = UINT.token(residual);
                    let (b, _, b_width) = UINT.token(weighted);
                    samples.push(Sample {
                        buckets: std::array::from_fn(|p| {
                            thresholds[p].partition_point(|&cutoff| f[p] > cutoff) as u8
                        }),
                        symbols: [a as u8, b as u8],
                        extra: [a_width, b_width],
                    });
                }
                if let Some(wp) = &mut wp {
                    wp.end_row();
                }
            }
        }
        let size = samples.len();
        let n_log_n: Vec<_> = (0..=size)
            .map(|n| n as f64 * (n.max(1) as f64).log2())
            .collect();
        let mut trainer = Trainer {
            samples,
            thresholds,
            n_log_n: &n_log_n,
            tree: Vec::new(),
            contexts: 0,
            allow_weighted: predictor.is_some(),
            secondary: predictor.unwrap_or(Predictor::Weighted),
            use_pixel_values: true,
            limits: TreeLimits {
                min_samples: 64,
                min_leaf_samples: 32,
                weighted_penalty: 0.0,
                split_cost: 10.0,
                ..TreeLimits::WIDE
            },
        };
        trainer.grow(0, size, 0, leaves);
        Self {
            branches: trainer.tree,
            count: trainer.contexts,
        }
    }

    pub(super) fn node(&self, index: usize, fields: &mut Vec<u16>) -> Result<[usize; 2], usize> {
        match self.branches[index] {
            Branch::Leaf { predictor, context } => {
                fields.extend([0, predictor as u16, 0, 0, 0]);
                Err(context)
            }
            Branch::Split {
                property,
                threshold,
                low,
                high,
            } => {
                fields.extend([
                    PROPERTIES[property] + 1,
                    ((threshold << 1) ^ (threshold >> 15)) as u16,
                ]);
                Ok([high, low])
            }
        }
    }

    pub(super) fn scan(
        &self,
        plane: &[i16],
        width: usize,
        stream: i16,
        offset: usize,
        out: &mut Vec<u32>,
    ) {
        let mut buffers = ScanBuffers::default();
        scan_patch(
            &self.branches,
            plane,
            width,
            stream,
            (0, 0),
            None,
            &mut buffers,
        );
        out.clear();
        out.extend(
            buffers
                .residuals
                .into_iter()
                .map(|token| token + ((offset as u32) << CONTEXT_SHIFT)),
        );
    }
}

fn write_contexts(trees: &[Vec<Branch>], out: &mut BitWriter) -> Vec<usize> {
    write_contexts_with(trees, out, |channel, property| {
        if property == LUMA_ERROR {
            luma_property(channel).expect("luma residual split requires a chroma channel")
        } else {
            PROPERTIES[property]
        }
    })
}

fn write_contexts_with(
    trees: &[Vec<Branch>],
    out: &mut BitWriter,
    property_code: impl Fn(usize, usize) -> u16,
) -> Vec<usize> {
    enum Node {
        Channels(usize, usize),
        Context(usize, usize),
    }
    let mut nodes = vec![Node::Channels(0, trees.len())];
    let mut fields = Vec::new();
    let mut map = Vec::new();
    let mut i = 0;
    while i < nodes.len() {
        let (channel, index) = match nodes[i] {
            Node::Channels(lo, hi) if hi - lo > 1 => {
                let mid = (lo + hi) / 2;
                fields.extend([1, (2 * (mid - 1)) as u16]);
                nodes.extend([Node::Channels(mid, hi), Node::Channels(lo, mid)]);
                i += 1;
                continue;
            }
            Node::Channels(channel, _) => (channel, 0),
            Node::Context(channel, index) => (channel, index),
        };
        match trees[channel][index] {
            Branch::Leaf { predictor, context } => {
                fields.extend([0, predictor as u16, 0, 0, 0]);
                map.push(context);
            }
            Branch::Split {
                property,
                threshold,
                high,
                low,
            } => {
                fields.extend([
                    1 + property_code(channel, property),
                    ((threshold << 1) ^ (threshold >> 15)) as u16,
                ]);
                nodes.extend([Node::Context(channel, high), Node::Context(channel, low)]);
            }
        }
        i += 1;
    }
    write_tree(&fields, out);
    map
}

const CLUSTER_SYMBOLS: usize = SYMBOLS;
const MAX_HISTOGRAMS: usize = 255;

struct Cluster {
    leaf: usize,
    tokens: [u32; CLUSTER_SYMBOLS],
    bits: f64,
}

impl Cluster {
    fn new(population: &Population, leaf: usize) -> Self {
        let mut tokens = [0; CLUSTER_SYMBOLS];
        for (value, &count) in population.literals.iter().enumerate() {
            if count != 0 {
                tokens[UINT.token(value).0] += count;
            }
        }
        for (total, &count) in tokens[COPY..].iter_mut().zip(&population.copies) {
            *total += count;
        }
        let bits = ans::Model::population_cost(&tokens);
        Self { leaf, tokens, bits }
    }

    fn merge(&mut self, other: Self, bits: f64, populations: &mut [Population]) {
        let [total, source] = populations
            .get_disjoint_mut([self.leaf, other.leaf])
            .unwrap();
        total.add(source);
        for (a, b) in self.tokens.iter_mut().zip(other.tokens) {
            *a += b;
        }
        self.bits = bits;
    }
}

fn cluster(mut populations: Vec<Population>) -> (Vec<Histogram>, Vec<usize>) {
    let mut map = vec![0; populations.len()];
    let mut clusters: Vec<Cluster> = Vec::new();
    let has_copies = populations.iter().any(|p| p.copies.iter().any(|&n| n != 0));
    let mut combined = [0; CLUSTER_SYMBOLS];
    let combined = &mut combined[..if has_copies { CLUSTER_SYMBOLS } else { TOKENS }];
    // Sort the coding costs and leaf IDs while keeping the full histograms in place.
    let mut candidates: Vec<_> = populations
        .iter()
        .enumerate()
        .map(|(index, pop)| Cluster::new(pop, index))
        .collect();
    // Start with the distributions that have enough samples to be stable.
    candidates.sort_by(|a, b| b.bits.total_cmp(&a.bits));
    for candidate in candidates {
        let mut best = None;
        // The distance histogram also occupies one of the 256 entropy codes.
        let mut best_delta = if clusters.len() == MAX_HISTOGRAMS {
            f64::INFINITY
        } else {
            0.0
        };
        for (index, other) in clusters.iter().enumerate() {
            for ((total, &a), &b) in combined
                .iter_mut()
                .zip(&other.tokens)
                .zip(&candidate.tokens)
            {
                *total = a + b;
            }
            if entropy(combined) - other.bits - candidate.bits >= best_delta {
                continue;
            }
            let bits = ans::Model::population_cost(combined);
            let delta = bits - other.bits - candidate.bits;
            if delta < best_delta {
                best = Some((index, bits));
                best_delta = delta;
            }
        }
        if let Some((index, bits)) = best {
            map[candidate.leaf] = index;
            clusters[index].merge(candidate, bits, &mut populations);
        } else {
            map[candidate.leaf] = clusters.len();
            clusters.push(candidate);
        }
    }
    // Stage 2: agglomerative pairwise merging to combine similar clusters
    // missed by the initial greedy order.
    let n_clusters = clusters.len();
    if n_clusters > 1 {
        let mut alive = vec![true; n_clusters];
        let mut parent: Vec<usize> = (0..n_clusters).collect();
        let find_root = |mut id: usize, parent: &[usize]| -> usize {
            while parent[id] != id {
                id = parent[id];
            }
            id
        };
        let mut best_partner = vec![(f64::INFINITY, usize::MAX, 0.0f64); n_clusters];
        let compute_best = |i: usize,
                            clusters: &[Cluster],
                            alive: &[bool],
                            combined: &mut [u32]|
         -> (f64, usize, f64) {
            let mut best = (f64::INFINITY, usize::MAX, 0.0);
            for j in 0..clusters.len() {
                if j == i || !alive[j] {
                    continue;
                }
                for ((total, &a), &b) in combined
                    .iter_mut()
                    .zip(&clusters[i].tokens)
                    .zip(&clusters[j].tokens)
                {
                    *total = a + b;
                }
                let lb = entropy(combined) - clusters[i].bits - clusters[j].bits;
                if lb >= best.0 || lb >= 16.0 {
                    continue;
                }
                let bits = ans::Model::population_cost(combined);
                let delta = bits - clusters[i].bits - clusters[j].bits;
                if delta < best.0 {
                    best = (delta, j, bits);
                }
            }
            best
        };
        for i in 0..n_clusters {
            best_partner[i] = compute_best(i, &clusters, &alive, combined);
        }
        loop {
            let mut chosen = (0.0f64, usize::MAX, usize::MAX, 0.0f64);
            for i in 0..n_clusters {
                if !alive[i] {
                    continue;
                }
                let (delta, j, bits) = best_partner[i];
                if j != usize::MAX && alive[j] && delta - 4.0 < chosen.0 {
                    chosen = (delta - 4.0, i, j, bits);
                }
            }
            let (_, keep, drop_idx, merged_bits) = chosen;
            if keep == usize::MAX {
                break;
            }
            alive[drop_idx] = false;
            parent[drop_idx] = keep;
            let [dst_pop, src_pop] = populations
                .get_disjoint_mut([clusters[keep].leaf, clusters[drop_idx].leaf])
                .unwrap();
            dst_pop.add(src_pop);
            let src_tokens = clusters[drop_idx].tokens;
            for (a, b) in clusters[keep].tokens.iter_mut().zip(src_tokens) {
                *a += b;
            }
            clusters[keep].bits = merged_bits;
            best_partner[keep] = compute_best(keep, &clusters, &alive, combined);
            for i in 0..n_clusters {
                if !alive[i] || i == keep {
                    continue;
                }
                if best_partner[i].1 == drop_idx || best_partner[i].1 == keep {
                    best_partner[i] = compute_best(i, &clusters, &alive, combined);
                } else {
                    for ((total, &a), &b) in combined
                        .iter_mut()
                        .zip(&clusters[i].tokens)
                        .zip(&clusters[keep].tokens)
                    {
                        *total = a + b;
                    }
                    let lb = entropy(combined) - clusters[i].bits - clusters[keep].bits;
                    if lb < best_partner[i].0 && lb < 16.0 {
                        let bits = ans::Model::population_cost(combined);
                        let delta = bits - clusters[i].bits - clusters[keep].bits;
                        if delta < best_partner[i].0 {
                            best_partner[i] = (delta, keep, bits);
                        }
                    }
                }
            }
        }
        let mut dense_id = vec![0usize; n_clusters];
        let mut kept = Vec::with_capacity(n_clusters);
        for (old_id, c) in clusters.into_iter().enumerate() {
            if alive[old_id] {
                dense_id[old_id] = kept.len();
                kept.push(c);
            }
        }
        for entry in &mut map {
            *entry = dense_id[find_root(*entry, &parent)];
        }
        clusters = kept;
    }
    #[cfg(feature = "parallel")]
    let histograms = if clusters.len() > 1 {
        use rayon::prelude::*;
        clusters
            .into_par_iter()
            .map(|cluster| {
                let p = &populations[cluster.leaf];
                Histogram::from_residuals(&p.literals, &p.copies, p.extra)
            })
            .collect()
    } else {
        clusters
            .into_iter()
            .map(|cluster| {
                let p = &populations[cluster.leaf];
                Histogram::from_residuals(&p.literals, &p.copies, p.extra)
            })
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let histograms = clusters
        .into_iter()
        .map(|cluster| {
            let p = &populations[cluster.leaf];
            Histogram::from_residuals(&p.literals, &p.copies, p.extra)
        })
        .collect();
    (histograms, map)
}

const RUN_FLOORS: [usize; 6] = [DEFAULT_RUN_FLOOR, 24, 48, 96, 128, LITERALS_ONLY];

// The sampled estimates use a fixed HybridUint configuration. Keep symbol
// counts and extra bits directly, without a full residual histogram per leaf.
#[derive(Clone)]
struct SampledPopulation {
    symbols: [u32; TOKENS + SYMBOLS - COPY],
    extra: usize,
}

impl Default for SampledPopulation {
    fn default() -> Self {
        Self {
            symbols: [0; TOKENS + SYMBOLS - COPY],
            extra: 0,
        }
    }
}

impl SampledPopulation {
    fn count(&mut self, symbol: usize, width: u8, weight: u32) {
        self.symbols[symbol] += weight;
        self.extra += usize::from(width) * weight as usize;
    }

    fn add(&mut self, other: &Self) {
        for (total, count) in self.symbols.iter_mut().zip(&other.symbols) {
            *total += count;
        }
        self.extra += other.extra;
    }

    fn estimate(&self) -> f64 {
        entropy(&self.symbols) + self.extra as f64
    }
}

#[cfg(test)]
fn count_sample(
    residuals: &[u32],
    floor: usize,
    populations: &mut [SampledPopulation],
    weight: u32,
) {
    parse_runs(residuals, floor, |token| {
        let context = ((token & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
        let value = token as u16;
        let (symbol, width) = if token & COPY_FLAG == 0 {
            let (symbol, _, width) = UINT.token(usize::from(value));
            (symbol, width)
        } else {
            let (symbol, _, width) = hybrid(value);
            (TOKENS + symbol, width)
        };
        populations[context].count(symbol, width, weight);
    });
}

struct PlanCounts {
    common: Vec<SampledPopulation>,
    variants: [Vec<SampledPopulation>; RUN_FLOORS.len()],
}

impl PlanCounts {
    fn new(contexts: usize) -> Self {
        Self {
            common: vec![SampledPopulation::default(); contexts],
            variants: std::array::from_fn(|_| vec![SampledPopulation::default(); contexts]),
        }
    }

    fn add(&mut self, residuals: &[u32], weight: u32) {
        for run in residual_runs(residuals) {
            let (literal_symbol, _, literal_width) = UINT.token(usize::from(run[0] as u16));
            let plain = |token: u32, populations: &mut [SampledPopulation]| {
                populations[(token >> CONTEXT_SHIFT) as usize].count(
                    literal_symbol,
                    literal_width,
                    weight,
                );
            };
            let repeats = run.len() - 1;
            if repeats < DEFAULT_RUN_FLOOR {
                for &token in run {
                    plain(token, &mut self.common);
                }
                continue;
            }
            plain(run[0], &mut self.common);
            let copy = copy_token(run);
            let context = ((copy & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
            let (symbol, _, width) = hybrid(copy as u16);
            for (&floor, populations) in RUN_FLOORS.iter().zip(&mut self.variants) {
                if repeats >= floor {
                    populations[context].count(TOKENS + symbol, width, weight);
                } else {
                    for &token in &run[1..] {
                        plain(token, populations);
                    }
                }
            }
        }
    }

    fn costs(self) -> [Vec<f64>; RUN_FLOORS.len()] {
        self.variants.map(|mut populations| {
            populations
                .iter_mut()
                .zip(&self.common)
                .map(|(population, common)| {
                    population.add(common);
                    population.estimate()
                })
                .collect()
        })
    }
}

pub(crate) fn group_workers(pixels: usize) -> usize {
    #[cfg(feature = "parallel")]
    {
        if pixels < 64_000 {
            1
        } else {
            rayon::current_num_threads().min((pixels / 32_768).max(2))
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = pixels;
        1
    }
}

pub(crate) fn ordered_batches<T: Send, U: Send>(
    batches: Vec<T>,
    process: impl Fn(T) -> U + Sync + Send,
) -> Vec<U> {
    #[cfg(feature = "parallel")]
    if batches.len() > 1 {
        use rayon::prelude::*;
        return batches.into_par_iter().map(process).collect();
    }
    batches.into_iter().map(process).collect()
}

pub(super) fn try_encode<'a>(
    image: &Image<'_>,
    transform: Transform,
    size: usize,
    _training_patch: Option<(usize, usize)>,
    _reference: impl Fn(usize) -> (usize, &'a ModelSet),
    try_rgb: bool,
    _bits_per_pixel: f64,
) -> Option<Vec<u8>> {
    if !try_rgb {
        return Some(deep::encode(image, transform, size));
    }
    #[cfg(feature = "parallel")]
    let (mut output, rgb) = rayon::join(
        || deep::encode(image, transform, size),
        || deep::encode(image, Transform::Rgb, size),
    );
    #[cfg(not(feature = "parallel"))]
    let (mut output, rgb) = (
        deep::encode(image, transform, size),
        deep::encode(image, Transform::Rgb, size),
    );
    super::super::keep_smaller(&mut output, rgb);
    Some(output)
}

#[cfg(test)]
pub(crate) fn encode_rgb(image: &Image<'_>) -> Vec<u8> {
    deep::encode(image, Transform::Rgb, GROUP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_costs_match_full_residual_histograms() {
        let residuals: Vec<_> = (0..67_000)
            .map(|i| {
                let value = if i < 66_000 {
                    RESIDUAL_VALUES - 1
                } else {
                    (i * 37) % RESIDUAL_VALUES
                };
                ((i % 3) as u32) << CONTEXT_SHIFT | value as u32
            })
            .collect();
        let mut plans = PlanCounts::new(3);
        plans.add(&residuals, 2);
        for (floor, costs) in RUN_FLOORS.into_iter().zip(plans.costs()) {
            let mut full = vec![Population::default(); 3];
            count_runs(&residuals, floor, &mut full, 2, |_| {});
            let mut sampled = vec![SampledPopulation::default(); 3];
            count_sample(&residuals, floor, &mut sampled, 2);
            let expected: Vec<_> = full.iter().map(Population::estimate).collect();
            assert!(sampled
                .iter()
                .map(SampledPopulation::estimate)
                .eq(expected.iter().copied()));
            assert_eq!(costs, expected);
        }
    }

    #[test]
    fn maximum_tree_fits_byte_lookup() {
        fn grow(tree: &mut Vec<Branch>, low: usize, high: usize) -> usize {
            let at = tree.len();
            tree.push(Branch::Leaf {
                predictor: Predictor::Gradient,
                context: low,
            });
            if high - low > 1 {
                let mid = (low + high) / 2;
                let left = grow(tree, low, mid);
                let right = grow(tree, mid, high);
                tree[at] = Branch::Split {
                    property: 2,
                    threshold: mid as i16 - 1,
                    low: left,
                    high: right,
                };
            }
            at
        }
        let mut tree = Vec::new();
        grow(&mut tree, 0, 128);
        let mut lookup = vec![Lookup {
            threshold: 0,
            property: LEAF,
            child: 0,
            leaf: 0,
        }];
        assert!(!compile(&tree, 0, Some(0), &mut lookup, 0));
        assert_eq!(lookup.len(), 255);
        for x in 0..128 {
            let mut node = lookup[0];
            while node.property != LEAF {
                node = lookup[usize::from(node.child) + usize::from(x > node.threshold)];
            }
            assert_eq!(node.leaf >> CONTEXT_SHIFT, x as u32);
        }
    }

    #[test]
    fn reserves_entropy_code_for_distances() {
        let values: Vec<_> = (0..RESIDUAL_VALUES)
            .filter(|&v| v == 0 || UINT.token(v).0 != UINT.token(v - 1).0)
            .collect();
        let mut populations = Vec::new();
        for (i, &a) in values.iter().enumerate() {
            for &b in &values[i + 1..] {
                let mut population = Population::default();
                population.literals[a] = 10_000;
                population.literals[b] = 10_000;
                populations.push(population);
            }
        }
        assert!(populations.len() > MAX_HISTOGRAMS);
        let count = populations.len();
        let (histograms, map) = cluster(populations);
        assert_eq!(histograms.len(), MAX_HISTOGRAMS);
        assert_eq!(map.len(), count);
        assert!(map.iter().all(|&index| index < MAX_HISTOGRAMS));
    }
}
