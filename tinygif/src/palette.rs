//! The palette of the lossy layer: a best-first split hierarchy of the animation's colours
//! (`PaletteTree`), a cut of it with a few Lloyd steps, and the per-colour tables the parse
//! reads (the palette's k nearest entries to every colour of the book, and the distortion of the
//! nearest one).
//!
//! Everything is integer arithmetic over the fixed-point Labs of `percept`, in a fixed order, so
//! the palette is the same on every platform. The tree records the order of its splits, so a cut
//! at any K is a prefix of that order (rung 2 uses one cut; later rungs choose K by cost).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::analysis::{map_indexed, Analysis};
use crate::percept::{self, Lab};

/// One distinct colour of the book, weighted by its pixels.
struct Point {
    lab: [i64; 3],
    weight: u64,
    linear: [u64; 3],
}

#[derive(Clone)]
struct Node {
    start: usize,
    end: usize,
    weight: u64,
    sum: [i128; 3],
    sum2: [i128; 3],
}

impl Node {
    /// Weighted squared error of the node's points around their mean.
    fn sse(&self) -> i128 {
        if self.weight == 0 {
            return 0;
        }
        let w = i128::from(self.weight);
        (0..3)
            .map(|c| (self.sum2[c] * w - self.sum[c] * self.sum[c]) / w)
            .sum()
    }

    fn axis(&self) -> usize {
        let w = i128::from(self.weight);
        let var = |c: usize| self.sum2[c] * w - self.sum[c] * self.sum[c];
        let mut best = 0;
        for c in 1..3 {
            if var(c) > var(best) {
                best = c;
            }
        }
        best
    }

    fn mean(&self, axis: usize) -> i64 {
        (self.sum[axis].div_euclid(i128::from(self.weight.max(1)))) as i64
    }
}

pub(crate) struct PaletteTree {
    points: Vec<Point>,
    order: Vec<u32>,
    nodes: Vec<Node>,
    /// Splits in the order they were made: (parent, first child, second child).
    splits: Vec<(u32, u32, u32)>,
}

impl PaletteTree {
    /// Splits the colours of `analysis` (weighted by pixels) best first until no node can be
    /// split further, or `limit` leaves exist.
    pub(crate) fn new(analysis: &Analysis, limit: usize) -> PaletteTree {
        let ids: Vec<(u32, u64)> = (1..analysis.rgb.len() as u32)
            .map(|id| (id, analysis.counts[id as usize]))
            .collect();
        PaletteTree::of_ids(analysis, &ids, limit)
    }

    /// Splits the colours `ids` (id of the book, weight) best first until no node can be split
    /// further, or `limit` leaves exist.
    pub(crate) fn of_ids(analysis: &Analysis, ids: &[(u32, u64)], limit: usize) -> PaletteTree {
        let mut points = Vec::new();
        for &(id, weight) in ids {
            if weight == 0 || id == 0 {
                continue;
            }
            let id = id as usize;
            let lab = analysis.lab[id];
            let rgb = analysis.rgb[id];
            points.push(Point {
                lab: [i64::from(lab[0]), i64::from(lab[1]), i64::from(lab[2])],
                weight,
                linear: [
                    u64::from(percept::linear_q16(rgb[0])),
                    u64::from(percept::linear_q16(rgb[1])),
                    u64::from(percept::linear_q16(rgb[2])),
                ],
            });
        }
        let mut tree = PaletteTree {
            order: (0..points.len() as u32).collect(),
            points,
            nodes: Vec::new(),
            splits: Vec::new(),
        };
        if tree.points.is_empty() {
            return tree;
        }
        let root = tree.make_node(0, tree.points.len());
        tree.nodes.push(root);
        let mut heap: BinaryHeap<(i128, Reverse<u32>)> = BinaryHeap::new();
        heap.push((tree.nodes[0].sse(), Reverse(0)));
        let mut leaves = 1;
        while leaves < limit {
            let Some((sse, Reverse(index))) = heap.pop() else {
                break;
            };
            if sse <= 0 {
                break;
            }
            let (a, b) = tree.split(index as usize);
            tree.splits.push((index, a as u32, b as u32));
            for child in [a, b] {
                let node = &tree.nodes[child];
                if node.end - node.start > 1 {
                    heap.push((node.sse(), Reverse(child as u32)));
                }
            }
            leaves += 1;
        }
        tree
    }

    fn make_node(&self, start: usize, end: usize) -> Node {
        let mut node = Node {
            start,
            end,
            weight: 0,
            sum: [0; 3],
            sum2: [0; 3],
        };
        for &i in &self.order[start..end] {
            let p = &self.points[i as usize];
            node.weight += p.weight;
            for c in 0..3 {
                node.sum[c] += i128::from(p.weight) * i128::from(p.lab[c]);
                node.sum2[c] += i128::from(p.weight) * i128::from(p.lab[c]) * i128::from(p.lab[c]);
            }
        }
        node
    }

    /// Splits a node at the mean of its widest axis (at the weighted median when that leaves one
    /// side empty) and returns the two new nodes.
    fn split(&mut self, index: usize) -> (usize, usize) {
        let node = self.nodes[index].clone();
        let axis = node.axis();
        let mean = node.mean(axis);
        let points = &self.points;
        let slice = &mut self.order[node.start..node.end];
        // Stable partition: the order inside each side stays by id, so the tree is
        // deterministic.
        let mut low: Vec<u32> = Vec::with_capacity(slice.len());
        let mut high: Vec<u32> = Vec::new();
        for &i in slice.iter() {
            if points[i as usize].lab[axis] <= mean {
                low.push(i);
            } else {
                high.push(i);
            }
        }
        if low.is_empty() || high.is_empty() {
            let mut all: Vec<u32> = slice.to_vec();
            all.sort_by_key(|&i| (points[i as usize].lab[axis], i));
            let half = node.weight / 2;
            let mut seen = 0u64;
            let mut cut = 1;
            for (k, &i) in all.iter().enumerate() {
                seen += points[i as usize].weight;
                if seen >= half {
                    cut = (k + 1).clamp(1, all.len() - 1);
                    break;
                }
            }
            high = all.split_off(cut);
            low = all;
        }
        let mid = node.start + low.len();
        slice[..low.len()].copy_from_slice(&low);
        slice[low.len()..].copy_from_slice(&high);
        let a = self.make_node(node.start, mid);
        let b = self.make_node(mid, node.end);
        self.nodes.push(a);
        self.nodes.push(b);
        (self.nodes.len() - 2, self.nodes.len() - 1)
    }

    /// The most leaves the tree has (every leaf one distinct colour, or the requested limit).
    pub(crate) fn max_cut(&self) -> usize {
        if self.points.is_empty() {
            0
        } else {
            self.splits.len() + 1
        }
    }

    fn leaves(&self, count: usize) -> Vec<usize> {
        if self.points.is_empty() {
            return Vec::new();
        }
        let mut is_leaf = vec![false; self.nodes.len()];
        is_leaf[0] = true;
        for &(parent, a, b) in self.splits.iter().take(count.saturating_sub(1)) {
            is_leaf[parent as usize] = false;
            is_leaf[a as usize] = true;
            is_leaf[b as usize] = true;
        }
        (0..self.nodes.len()).filter(|&i| is_leaf[i]).collect()
    }

    /// The palette of the cut with (at most) `count` entries: each leaf's mean in linear light,
    /// refined by a few Lloyd steps in Lab, sorted, duplicates removed.
    pub(crate) fn palette(&self, count: usize) -> Vec<[u8; 3]> {
        let leaves = self.leaves(count);
        if leaves.is_empty() {
            return Vec::new();
        }
        let mean_rgb = |points: &mut dyn Iterator<Item = &Point>| -> Option<[u8; 3]> {
            let mut weight = 0u64;
            let mut linear = [0u128; 3];
            for p in points {
                weight += p.weight;
                for (sum, &value) in linear.iter_mut().zip(&p.linear) {
                    *sum += u128::from(p.weight) * u128::from(value);
                }
            }
            (weight > 0).then(|| {
                let w = u128::from(weight);
                linear.map(|sum| percept::srgb_of_linear(((sum + w / 2) / w) as u32))
            })
        };
        let mut colours: Vec<[u8; 3]> = leaves
            .iter()
            .filter_map(|&n| {
                let node = &self.nodes[n];
                mean_rgb(
                    &mut self.order[node.start..node.end]
                        .iter()
                        .map(|&i| &self.points[i as usize]),
                )
            })
            .collect();

        // Lloyd steps, bounded in work: points x colours per step.
        let work = (self.points.len() as u64).max(1) * colours.len() as u64;
        let steps = (80_000_000 / work).min(4);
        for _ in 0..steps {
            let labs: Vec<Lab> = colours.iter().map(|&c| percept::lab_of_rgb(c)).collect();
            let mut members: Vec<Vec<u32>> = vec![Vec::new(); colours.len()];
            for (i, p) in self.points.iter().enumerate() {
                let lab = [p.lab[0] as i16, p.lab[1] as i16, p.lab[2] as i16];
                let mut best = (u32::MAX, 0usize);
                for (j, &c) in labs.iter().enumerate() {
                    let d = percept::distance2(lab, c);
                    if d < best.0 {
                        best = (d, j);
                    }
                }
                members[best.1].push(i as u32);
            }
            for (colour, list) in colours.iter_mut().zip(&members) {
                if let Some(rgb) = mean_rgb(&mut list.iter().map(|&i| &self.points[i as usize])) {
                    *colour = rgb;
                }
            }
        }

        let mut keyed: Vec<(Lab, [u8; 3])> = colours
            .into_iter()
            .map(|c| (percept::lab_of_rgb(c), c))
            .collect();
        keyed.sort();
        keyed.dedup_by(|a, b| a.1 == b.1);
        keyed.into_iter().map(|(_, c)| c).collect()
    }
}

/// The palette a probe codes with. The transparent index is a real slot after the colours, so
/// the table written holds `colours.len() + 1` entries; there is no phantom index.
pub(crate) struct Palette {
    pub colours: Vec<[u8; 3]>,
}

impl Palette {
    #[cfg(test)]
    /// Symbols the code has to tell apart: the colours and T.
    pub(crate) fn symbols(&self) -> usize {
        self.colours.len() + 1
    }

    #[cfg(test)]
    pub(crate) fn min_code_size(&self) -> u8 {
        crate::lzw::min_code_size(self.symbols())
    }

    #[cfg(test)]
    /// The table as written: the colours, then black for T.
    pub(crate) fn table(&self) -> Vec<[u8; 3]> {
        let mut table = self.colours.clone();
        table.push([0, 0, 0]);
        table
    }
}

/// What a probe reads that does not depend on λ: the palette, and for every colour of the book
/// its nearest palette entries (nearest first) and the distortion of the nearest one.
pub(crate) struct Prepared {
    pub palette: Palette,
    /// Entries per shortlist.
    pub k: usize,
    pub shortlist: Vec<u8>,
    /// Per colour id: squared distance (x100 Oklab scale) to the nearest palette entry.
    pub nearest_d2: Vec<f32>,
    /// Per colour id: Lab as f32 on the x100 scale.
    pub lab_f: Vec<[f32; 3]>,
    /// Per palette symbol (T last, at zero): Lab as f32.
    pub palette_f: Vec<[f32; 3]>,
}

/// Opaque colours a palette may hold: 255, so that T is the 256th symbol.
pub(crate) const MAX_PALETTE: usize = 255;

/// Peak workspace for the bounded, 256-level grayscale interval fit.
pub(crate) const GRAY_FIT_BYTES: u64 = 2 << 20;

/// An alternative seed for an achromatic book. Its nonempty gray intervals minimize
/// pixel-weighted squared fixed-point Oklab lightness error. The byte judge decides
/// whether this seed is preferable to the ordinary split-tree palette.
pub(crate) fn gray_palette(analysis: &Analysis, count: usize) -> Option<Vec<[u8; 3]>> {
    if !(1..=63).contains(&count) {
        return None;
    }
    let mut histogram = [0u64; 256];
    for (id, &[r, g, b]) in analysis.rgb.iter().enumerate().skip(1) {
        if r != g || g != b {
            return None;
        }
        histogram[usize::from(r)] += analysis.counts[id];
    }
    gray_intervals(&histogram, count)
}

fn gray_intervals(histogram: &[u64; 256], count: usize) -> Option<Vec<[u8; 3]>> {
    let levels: Vec<usize> = (0..256).filter(|&v| histogram[v] != 0).collect();
    let n = levels.len();
    if n == 0 || count == 0 {
        return None;
    }
    let count = count.min(n);
    let light: Vec<i128> = (0..256)
        .map(|v| i128::from(percept::lab_of_rgb([v as u8; 3])[0]))
        .collect();
    let mut weights = vec![0i128; n + 1];
    let mut sums = weights.clone();
    let mut squares = weights.clone();
    for (i, &v) in levels.iter().enumerate() {
        let weight = i128::from(histogram[v]);
        weights[i + 1] = weights[i] + weight;
        sums[i + 1] = sums[i] + weight * light[v];
        squares[i + 1] = squares[i] + weight * light[v] * light[v];
    }

    // Price each interval with its best representable center, including 8-bit rounding.
    let stride = n + 1;
    let mut costs = vec![0i128; stride * stride];
    let mut centers = vec![0u8; stride * stride];
    for from in 0..n {
        for to in from + 1..=n {
            let weight = weights[to] - weights[from];
            let sum = sums[to] - sums[from];
            let square = squares[to] - squares[from];
            let at = light.partition_point(|&v| v * weight < sum).min(255);
            let error = |v: usize| square - 2 * light[v] * sum + light[v] * light[v] * weight;
            let center = if at > 0 && error(at - 1) <= error(at) {
                at - 1
            } else {
                at
            };
            costs[from * stride + to] = error(center);
            centers[from * stride + to] = center as u8;
        }
    }

    let unavailable = i128::MAX / 4;
    let mut previous = vec![unavailable; stride];
    previous[0] = 0;
    let mut back = vec![0u8; (count + 1) * stride];
    for parts in 1..=count {
        let mut current = vec![unavailable; stride];
        for end in parts..=n {
            for start in parts - 1..end {
                let error = previous[start] + costs[start * stride + end];
                if error < current[end] {
                    current[end] = error;
                    back[parts * stride + end] = start as u8;
                }
            }
        }
        previous = current;
    }
    let mut end = n;
    let mut palette = Vec::with_capacity(count);
    for parts in (1..=count).rev() {
        let start = usize::from(back[parts * stride + end]);
        palette.push([centers[start * stride + end]; 3]);
        end = start;
    }
    palette.reverse();
    palette.dedup();
    Some(palette)
}

impl Prepared {
    pub(crate) fn guard_exact_rgb(&mut self, analysis: &Analysis) -> bool {
        if !analysis.quiet
            || analysis.width * analysis.height < 500_000
            || self.palette.colours.len() + 1 != analysis.rgb.len()
        {
            return false;
        }
        // Coherent colour runs can concentrate RGB error in one 8×8 block.
        // Texture rarely has that constraint and still needs the original search prior.
        let first = &analysis.ids[0];
        let step = analysis.width.max(analysis.height).div_ceil(64).max(8);
        let mut samples = 0;
        let mut flat = 0;
        for y in (0..analysis.height.saturating_sub(7)).step_by(step) {
            for x in (0..analysis.width.saturating_sub(7)).step_by(step) {
                let p = y * analysis.width + x;
                samples += 1;
                if first[p..p + 8].iter().all(|&id| id == first[p])
                    || (1..8).all(|dy| first[p + dy * analysis.width] == first[p])
                {
                    flat += 1;
                }
            }
        }
        if samples == 0 || flat * 2 < samples {
            return false;
        }
        let mut changed = false;
        // 64 pixels with squared RGB error at most 4900 fit the 16 dB block floor.
        for (id, row) in self.shortlist.chunks_exact_mut(self.k).enumerate().skip(1) {
            let exact = row[0];
            let source_rgb = analysis.rgb[id];
            if self.palette.colours[usize::from(exact)] == source_rgb {
                for symbol in row.iter_mut().skip(1) {
                    if percept::rgb_error2(source_rgb, self.palette.colours[usize::from(*symbol)])
                        > 4900
                    {
                        *symbol = exact;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    pub(crate) fn new(
        analysis: &Analysis,
        tree: &PaletteTree,
        k_wanted: usize,
    ) -> Option<Prepared> {
        Prepared::with_cut(analysis, tree, k_wanted, MAX_PALETTE)
    }

    /// The same with the palette cut at (at most) `cut` colours.
    pub(crate) fn with_cut(
        analysis: &Analysis,
        tree: &PaletteTree,
        k_wanted: usize,
        cut: usize,
    ) -> Option<Prepared> {
        let colours = tree.palette(cut);
        if colours.is_empty() {
            return None;
        }
        let lab: Vec<Lab> = colours.iter().map(|&c| percept::lab_of_rgb(c)).collect();
        let k = k_wanted.min(colours.len()).max(1);
        let ids = analysis.rgb.len();
        const CHUNK: usize = 512;
        let chunks = map_indexed(ids.div_ceil(CHUNK), |chunk| {
            let (from, to) = (chunk * CHUNK, ((chunk + 1) * CHUNK).min(ids));
            let mut list = vec![0u8; (to - from) * k];
            let mut nearest = vec![0f32; to - from];
            let mut best: Vec<(u32, u8)> = Vec::with_capacity(k + 1);
            for id in from..to {
                if id == 0 {
                    continue;
                }
                let target = analysis.lab[id];
                nearest_entries(&lab, target, k, &mut best);
                for (slot, &(_, j)) in list[(id - from) * k..][..k].iter_mut().zip(&best) {
                    *slot = j;
                }
                nearest[id - from] = best[0].0 as f32 * (1.0 / 256.0);
            }
            (list, nearest)
        });
        let mut shortlist = Vec::with_capacity(ids * k);
        let mut nearest_d2 = Vec::with_capacity(ids);
        for (list, nearest) in chunks {
            shortlist.extend(list);
            nearest_d2.extend(nearest);
        }
        let mut palette_f: Vec<[f32; 3]> = lab.iter().map(|&l| percept::lab_f32(l)).collect();
        palette_f.push([0.0; 3]);
        Some(Prepared {
            lab_f: analysis.lab.iter().map(|&l| percept::lab_f32(l)).collect(),
            palette: Palette { colours },
            k,
            shortlist,
            nearest_d2,
            palette_f,
        })
    }
}

/// The `k` entries of `labs` nearest to `target`, nearest first (squared distance, index).
pub(crate) fn nearest_entries(labs: &[Lab], target: Lab, k: usize, best: &mut Vec<(u32, u8)>) {
    best.clear();
    for (j, &c) in labs.iter().enumerate() {
        let d = percept::distance2(target, c);
        let mut at = if best.len() < k {
            best.push((d, j as u8));
            best.len() - 1
        } else if d < best[k - 1].0 {
            best[k - 1] = (d, j as u8);
            k - 1
        } else {
            continue;
        };
        while at > 0 && best[at - 1].0 > d {
            best.swap(at - 1, at);
            at -= 1;
        }
    }
}

/// The squared distance (x100 Oklab scale) of each of `counted`'s colours to its nearest entry
/// of `colours`, times its pixel count.
pub(crate) fn fit_error(analysis: &Analysis, colours: &[[u8; 3]], counted: &[(u32, u64)]) -> f32 {
    let lab: Vec<Lab> = colours.iter().map(|&c| percept::lab_of_rgb(c)).collect();
    let mut total = 0f32;
    for &(id, n) in counted {
        let target = analysis.lab[id as usize];
        let nearest = lab
            .iter()
            .map(|&c| percept::distance2(target, c))
            .min()
            .unwrap_or(0);
        total += n as f32 * nearest as f32 * (1.0 / 256.0);
    }
    total
}

/// A table fitted to the pixels one frame draws: the colours (T is the symbol after them),
/// and for the colours of the book the frame uses, the nearest entries.
pub(crate) struct LocalTable {
    pub palette: Palette,
    pub k: usize,
    /// Lab of each symbol, T last at zero.
    pub palette_f: Vec<[f32; 3]>,
}

/// Work areas for the per-colour tables of local palettes: indexed by colour id like
/// `Prepared`'s, but only the ids a frame uses are filled.
#[derive(Default)]
pub(crate) struct LocalWork {
    pub shortlist: Vec<u8>,
    pub nearest_d2: Vec<f32>,
    best: Vec<(u32, u8)>,
}

impl LocalWork {
    /// Fits `colours` to the colours `ids` of the book and fills the tables for them.
    pub(crate) fn fit(
        &mut self,
        analysis: &Analysis,
        colours: Vec<[u8; 3]>,
        ids: &[(u32, u64)],
        k_wanted: usize,
    ) -> LocalTable {
        let k = k_wanted.min(colours.len()).max(1);
        let book = analysis.rgb.len();
        if self.shortlist.len() < book * k {
            self.shortlist.resize(book * k, 0);
        }
        if self.nearest_d2.len() < book {
            self.nearest_d2.resize(book, 0.0);
        }
        let lab: Vec<Lab> = colours.iter().map(|&c| percept::lab_of_rgb(c)).collect();
        for &(id, _) in ids {
            let id = id as usize;
            nearest_entries(&lab, analysis.lab[id], k, &mut self.best);
            for (slot, &(_, j)) in self.shortlist[id * k..][..k].iter_mut().zip(&self.best) {
                *slot = j;
            }
            self.nearest_d2[id] = self.best[0].0 as f32 * (1.0 / 256.0);
        }
        let mut palette_f: Vec<[f32; 3]> = lab.iter().map(|&l| percept::lab_f32(l)).collect();
        palette_f.push([0.0; 3]);
        LocalTable {
            palette: Palette { colours },
            k,
            palette_f,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{Animation, PlayedDelay, Px};

    fn rgb_guard_source(width: u16, height: u16) -> Animation {
        let colours = [
            Px::opaque(0, 255, 1),
            Px::opaque(0, 255, 85),
            Px::opaque(106, 255, 0),
            Px::opaque(106, 255, 40),
            Px::opaque(255, 0, 254),
        ];
        let mut pixels: Vec<_> = (0..usize::from(width) * usize::from(height))
            .map(|p| {
                let q = p % usize::from(width) + p / usize::from(width) / 8 * usize::from(width);
                colours[(q.wrapping_mul(37) ^ (q >> 4)) % colours.len()]
            })
            .collect();
        let mut builder = Animation::builder(width, height);
        builder
            .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(5))
            .unwrap();
        pixels[0] = colours[1];
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
        builder.finish().unwrap()
    }

    #[test]
    fn rgb_guard_leaves_textured_exact_palettes_unchanged() {
        let colours = [
            Px::opaque(0, 255, 1),
            Px::opaque(0, 255, 85),
            Px::opaque(106, 255, 0),
            Px::opaque(106, 255, 40),
            Px::opaque(255, 0, 254),
        ];
        let mut state = 0x1234_5678u32;
        let mut pixels: Vec<_> = (0..1000 * 512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                colours[state as usize % colours.len()]
            })
            .collect();
        let mut builder = Animation::builder(1000, 512);
        builder
            .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(5))
            .unwrap();
        pixels[0] = colours[1];
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, MAX_PALETTE);
        let mut prepared = Prepared::new(&analysis, &tree, 4).unwrap();
        let before = prepared.shortlist.clone();
        assert!(!prepared.guard_exact_rgb(&analysis));
        assert_eq!(prepared.shortlist, before);
    }

    #[test]
    fn exact_rgb_guard_keeps_all_feasible_choices_and_preserves_coarse_palettes() {
        for (width, height, active) in [(1000, 512, true), (32, 16, false)] {
            let source = rgb_guard_source(width, height);
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, MAX_PALETTE);
            let mut prepared = Prepared::new(&analysis, &tree, 4).unwrap();
            let before = prepared.shortlist.clone();
            assert_eq!(prepared.guard_exact_rgb(&analysis), active);
            if active {
                for (id, (old, new)) in before
                    .chunks_exact(prepared.k)
                    .zip(prepared.shortlist.chunks_exact(prepared.k))
                    .enumerate()
                    .skip(1)
                {
                    assert_eq!(new[0], old[0]);
                    let feasible: std::collections::BTreeSet<_> = old
                        .iter()
                        .copied()
                        .filter(|&symbol| {
                            percept::rgb_error2(
                                analysis.rgb[id],
                                prepared.palette.colours[usize::from(symbol)],
                            ) <= 4900
                        })
                        .collect();
                    assert_eq!(
                        new.iter()
                            .copied()
                            .collect::<std::collections::BTreeSet<_>>(),
                        feasible
                    );
                }
            } else {
                assert_eq!(prepared.shortlist, before);
            }
            let mut coarse = Prepared::with_cut(&analysis, &tree, 4, 2).unwrap();
            let before = coarse.shortlist.clone();
            assert!(!coarse.guard_exact_rgb(&analysis));
            assert_eq!(coarse.shortlist, before);
        }
    }

    #[test]
    fn an_infeasible_rgb_boundary_still_searches_for_a_passing_file() {
        use crate::{Effort, Fidelity, FloorFailure, Judge, JudgeError, Options, Verdict};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RejectBoundary {
            bytes: Vec<u8>,
            seen: AtomicUsize,
        }
        impl Judge for RejectBoundary {
            fn target_hint(&self) -> Option<f64> {
                Some(75.0)
            }

            fn assess(&self, bytes: &[u8]) -> Result<Verdict, JudgeError> {
                Ok(if bytes == self.bytes {
                    self.seen.fetch_add(1, Ordering::Relaxed);
                    Verdict::Fail(FloorFailure::WorstBlock)
                } else {
                    Verdict::Scored {
                        mean: 75.0,
                        worst: 75.0,
                        target: 75.0,
                        worst_allowance: 10.0,
                    }
                })
            }
        }

        let source = rgb_guard_source(1000, 512);
        let hint = RejectBoundary {
            bytes: Vec::new(),
            seen: AtomicUsize::new(0),
        };
        let options = Options::new(Fidelity::Judged(&hint)).effort(Effort::Fast);
        let session = crate::tooling::Session::new(&source, &options).unwrap();
        let low = session.encode_at(0).unwrap();
        assert_ne!(low, session.encode_at(160).unwrap());
        let decoded = Animation::decode(&low, crate::DecodeLimits::default()).unwrap();
        for (&a, &b) in source
            .frame(0)
            .unwrap()
            .0
            .iter()
            .zip(decoded.frame(0).unwrap().0)
        {
            assert!(percept::rgb_error2(a.to_rgb(), b.to_rgb()) <= 4900);
        }
        let judge = RejectBoundary {
            bytes: low,
            seen: AtomicUsize::new(0),
        };
        let result = crate::encode(
            &source,
            &Options::new(Fidelity::Judged(&judge))
                .effort(Effort::Fast)
                .lossy_only(true),
        )
        .unwrap();
        assert!(judge.seen.load(Ordering::Relaxed) > 0);
        assert_ne!(result.bytes, judge.bytes);
        assert!(result.verdict.is_some_and(|verdict| verdict.passes()));
    }

    #[test]
    fn gray_interval_fit_matches_an_exhaustive_two_center_search() {
        let mut histogram = [0u64; 256];
        for (level, count) in [(2, 9), (17, 40), (63, 3), (129, 17), (201, 6), (250, 23)] {
            histogram[level] = count;
        }
        let light: Vec<i128> = (0..256)
            .map(|v| i128::from(percept::lab_of_rgb([v as u8; 3])[0]))
            .collect();
        let error = |a: usize, b: usize| -> i128 {
            histogram
                .iter()
                .enumerate()
                .filter(|(_, &n)| n != 0)
                .map(|(v, &n)| {
                    (light[v] - light[a])
                        .pow(2)
                        .min((light[v] - light[b]).pow(2))
                        * i128::from(n)
                })
                .sum()
        };
        let fitted = gray_intervals(&histogram, 2).unwrap();
        let actual = error(usize::from(fitted[0][0]), usize::from(fitted[1][0]));
        let mut exhaustive = i128::MAX;
        for a in 0..256 {
            for b in a..256 {
                exhaustive = exhaustive.min(error(a, b));
            }
        }
        assert_eq!(actual, exhaustive);
        assert_eq!(gray_intervals(&histogram, 2).unwrap(), fitted);
        assert_eq!(
            gray_intervals(&histogram, 63).unwrap(),
            vec![[2; 3], [17; 3], [63; 3], [129; 3], [201; 3], [250; 3]]
        );
    }

    #[test]
    fn gray_interval_fit_handles_large_weights_and_rejects_chromatic_books() {
        let mut histogram = [0u64; 256];
        assert!(gray_intervals(&histogram, 2).is_none());
        histogram[0] = 1 << 62;
        histogram[255] = 1 << 62;
        assert_eq!(
            gray_intervals(&histogram, 2).unwrap(),
            vec![[0; 3], [255; 3]]
        );
        let colour = analysis_of(vec![Px::opaque(90, 91, 90)], 1);
        assert!(gray_palette(&colour, 2).is_none());
        let gray = analysis_of(vec![Px::opaque(90, 90, 90)], 1);
        assert!(gray_palette(&gray, 64).is_none());
        assert_eq!(gray_palette(&gray, 2).unwrap(), vec![[90; 3]]);
    }

    fn analysis_of(pixels: Vec<Px>, width: u16) -> Analysis {
        let height = (pixels.len() / usize::from(width)) as u16;
        let mut builder = Animation::builder(width, height);
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
        Analysis::new(&builder.finish().unwrap())
    }

    #[test]
    fn few_colours_are_kept_exactly() {
        let colours = [[10, 20, 30], [200, 100, 50], [0, 255, 0], [255, 255, 255]];
        let pixels: Vec<Px> = (0..64).map(|i| Px::rgb(colours[i % 4])).collect();
        let analysis = analysis_of(pixels, 8);
        let tree = PaletteTree::new(&analysis, 255);
        assert_eq!(tree.max_cut(), 4);
        let mut palette = tree.palette(255);
        palette.sort();
        let mut want = colours.to_vec();
        want.sort();
        assert_eq!(palette, want);
        // Every colour's nearest entry is itself.
        let prepared = Prepared::new(&analysis, &tree, 4).unwrap();
        assert!(prepared.nearest_d2.iter().all(|&d| d == 0.0));
        assert_eq!(prepared.palette.symbols(), 5);
        assert_eq!(prepared.palette.min_code_size(), 3);
        assert_eq!(prepared.palette.table().len(), 5);
    }

    #[test]
    fn a_local_table_fits_the_colours_of_a_subset() {
        let colours = [[10, 20, 30], [200, 100, 50], [0, 255, 0], [255, 255, 255]];
        let pixels: Vec<Px> = (0..64).map(|i| Px::rgb(colours[i % 4])).collect();
        let analysis = analysis_of(pixels, 8);
        // Ids are numbered in order of appearance: 1..=4. Take the first two, the second twice
        // as heavy.
        let subset = [(1u32, 10u64), (2, 20)];
        let tree = PaletteTree::of_ids(&analysis, &subset, 255);
        assert_eq!(tree.max_cut(), 2);
        let mut work = LocalWork::default();
        let table = work.fit(&analysis, tree.palette(255), &subset, 8);
        assert_eq!(table.palette.colours.len(), 2);
        assert_eq!(table.k, 2);
        assert_eq!(table.palette.symbols(), 3);
        assert_eq!(table.palette_f.len(), 3);
        assert_eq!(work.nearest_d2[1], 0.0);
        assert_eq!(work.nearest_d2[2], 0.0);
        assert_eq!(fit_error(&analysis, &table.palette.colours, &subset), 0.0);
        // A single colour for both leaves an error.
        let one = vec![table.palette.colours[0]];
        assert!(fit_error(&analysis, &one, &subset) > 0.0);
    }

    #[test]
    fn many_colours_are_cut_and_cuts_nest() {
        let pixels: Vec<Px> = (0..4096u32)
            .map(|i| Px::opaque((i % 64) as u8 * 4, (i / 64) as u8 * 4, (i * 7 % 251) as u8))
            .collect();
        let analysis = analysis_of(pixels, 64);
        let tree = PaletteTree::new(&analysis, 255);
        assert_eq!(tree.max_cut(), 255);
        let small = tree.palette(16);
        let big = tree.palette(255);
        assert!(small.len() <= 16 && big.len() <= 255 && big.len() > 200);
        // Deterministic.
        assert_eq!(PaletteTree::new(&analysis, 255).palette(255), big);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        assert_eq!(prepared.k, 8);
        // The shortlist is ordered nearest first.
        for id in 1..analysis.rgb.len() {
            let target = analysis.lab[id];
            let list = &prepared.shortlist[id * 8..id * 8 + 8];
            let d: Vec<u32> = list
                .iter()
                .map(|&j| {
                    percept::distance2(
                        target,
                        percept::lab_of_rgb(prepared.palette.colours[usize::from(j)]),
                    )
                })
                .collect();
            assert!(d.windows(2).all(|w| w[0] <= w[1]));
        }
    }
}
