//! Modular prediction and entropy contexts for continuous-tone stills.

use super::{alphabet, ans, hybrid, BitWriter, Codes, Image, COPY, GROUP, MIN_COPY, SYMBOLS};

mod context;
mod layout;
mod tokens;
pub(super) use context::{encode_palette, encode_separable, group_workers, ordered_batches};
#[cfg(test)]
pub(super) use context::{encode_rgb, palette_candidates};
use tokens::PackedTokens;

pub(super) const RESIDUAL_VALUES: usize = 2048;
const ALPHABET: usize = 64;
const MIN_TRAINED_PIXELS: usize = 16_384;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Transform {
    YCoCg,
    Green,
    Rgb,
    Rct(u8),
}

const CANDIDATE_RCTS: [Transform; 14] = [
    Transform::YCoCg,
    Transform::Green,       // RCT 10: G, B-G, R-G
    Transform::Rct(31),     // G, R-G, B-G
    Transform::Rct(12),     // G, B-(R+G)/2, R-G (GreenAverage)
    Transform::Rct(33),     // G, R-(G+B)/2, B-G
    Transform::Rct(26),     // R, B-(R+G)/2, G-R (RedAverage)
    Transform::Rct(5),      // R, G-(R+B)/2, B-R
    Transform::Rct(19),     // B, R-(B+G)/2, G-B
    Transform::Rct(40),     // B, G-(B+R)/2, R-B
    Transform::Rct(3),      // R, G-R, B-R
    Transform::Rct(24),     // R, B-R, G-R
    Transform::Rct(17),     // B, R-B, G-B
    Transform::Rct(38),     // B, G-B, R-B
    Transform::Rgb,         // RCT 0: R, G, B
];

impl Transform {
    pub(super) fn rct_code(self) -> u8 {
        match self {
            Self::YCoCg => 6,
            Self::Green => 10,
            Self::Rgb => 0,
            Self::Rct(code) => code,
        }
    }

    pub(super) fn samples(self, pixel: &[u8]) -> [i16; 4] {
        let (r, g, b) = (
            i16::from(pixel[0]),
            i16::from(pixel[1]),
            i16::from(pixel[2]),
        );
        let alpha = i16::from(*pixel.get(3).unwrap_or(&0));
        match self {
            Self::YCoCg => {
                let co = r - b;
                let mid = b + (co >> 1);
                let cg = g - mid;
                [mid + (cg >> 1), co, cg, alpha]
            }
            Self::Green => [g, b - g, r - g, alpha],
            Self::Rgb => [r, g, b, alpha],
            Self::Rct(kind) => {
                const PERMUTATIONS: [[usize; 3]; 6] = [
                    [0, 1, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [0, 2, 1],
                    [1, 0, 2],
                    [2, 1, 0],
                ];
                let rgb = [r, g, b];
                let perm = PERMUTATIONS[(kind / 7) as usize];
                let [p0, p1, p2] = [rgb[perm[0]], rgb[perm[1]], rgb[perm[2]]];
                let lifting = kind % 7;
                let [a, b, c] = if lifting == 6 {
                    let co = p0 - p2;
                    let mid = p2 + (co >> 1);
                    let cg = p1 - mid;
                    [mid + (cg >> 1), co, cg]
                } else {
                    let c = p2 - p0 * i16::from(lifting & 1);
                    let b = p1
                        - match lifting / 2 {
                            1 => p0,
                            2 => (p0 + p2) >> 1,
                            _ => 0,
                        };
                    [p0, b, c]
                };
                [a, b, c, alpha]
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Predictor {
    Left = 1,
    Top = 2,
    Average = 3,
    Select = 4,
    Gradient = 5,
    Weighted = 6,
    TopRight = 7,
    Average4 = 13,
}

#[derive(Clone, Copy)]
enum Property {
    LeftSlope = 10,
    TopSlope = 11,
    RightSlope = 12,
    WeightedError = 15,
}

#[derive(Clone, Copy)]
struct Neighbors {
    value: i16,
    left: i16,
    top: i16,
    diagonal: i16,
    top_right: i16,
    top_far_right: i16,
    left_left: i16,
    top_top: i16,
}

impl Neighbors {
    fn predict(self, predictor: Predictor) -> i16 {
        match predictor {
            Predictor::Weighted => unreachable!("weighted prediction needs row state"),
            Predictor::Left => self.left,
            Predictor::Top => self.top,
            Predictor::Average => (self.left + self.top) / 2,
            Predictor::Select => {
                if self.top.abs_diff(self.diagonal) < self.left.abs_diff(self.diagonal) {
                    self.left
                } else {
                    self.top
                }
            }
            Predictor::Gradient => (self.left + self.top - self.diagonal)
                .clamp(self.left.min(self.top), self.left.max(self.top)),
            Predictor::TopRight => self.top_right,
            Predictor::Average4 => {
                ((6 * i32::from(self.top) - 2 * i32::from(self.top_top)
                    + 7 * i32::from(self.left)
                    + i32::from(self.left_left)
                    + i32::from(self.top_far_right)
                    + 3 * i32::from(self.top_right)
                    + 8)
                    / 16) as i16
            }
        }
    }

    fn residual(self, predictor: Predictor) -> usize {
        let delta = self.value - self.predict(predictor);
        ((delta << 1) ^ (delta >> 15)) as usize
    }

    fn slope(self, property: Property) -> i16 {
        match property {
            Property::LeftSlope => self.left - self.diagonal,
            Property::TopSlope => self.diagonal - self.top,
            Property::RightSlope => self.top - self.top_right,
            Property::WeightedError => unreachable!("weighted error needs row state"),
        }
    }
}

const THRESHOLDS: [i16; 8] = [0, 1, 2, 3, 5, 8, 13, 21];
const MAX_CUTOFFS: usize = 3;

#[derive(Clone, Copy)]
struct Split {
    property: Property,
    cutoffs: [i16; MAX_CUTOFFS],
    len: usize,
}

impl Split {
    fn context(self, nearby: Neighbors) -> usize {
        let slope = nearby.slope(self.property).abs();
        self.cutoffs[..self.len].partition_point(|&cutoff| slope > cutoff)
    }

    fn threshold(self, index: usize) -> i16 {
        if index < self.len {
            -self.cutoffs[self.len - 1 - index] - 1
        } else {
            self.cutoffs[index - self.len]
        }
    }
}

#[derive(Clone, Copy)]
struct Model {
    predictor: Predictor,
    split: Option<Split>,
}

impl Model {
    fn contexts(self) -> usize {
        self.split.map_or(1, |split| split.len + 1)
    }

    fn estimate(samples: &[Neighbors]) -> (Self, f64) {
        let mut best = (
            Self {
                predictor: Predictor::Gradient,
                split: None,
            },
            f64::INFINITY,
        );
        let properties = [
            Property::LeftSlope,
            Property::TopSlope,
            Property::RightSlope,
        ];
        for predictor in [Predictor::Gradient, Predictor::Average4, Predictor::Average] {
            let mut plain = [0; ALPHABET];
            let mut populations = [[[0; ALPHABET]; THRESHOLDS.len() + 1]; 3];
            let mut extra = 0;
            for &neighbors in samples {
                let (symbol, _, width) = Uint(4, 1, 0).token(neighbors.residual(predictor));
                plain[symbol] += 1;
                extra += usize::from(width);
                for (&property, buckets) in properties.iter().zip(&mut populations) {
                    let slope = neighbors.slope(property).abs();
                    let bucket = THRESHOLDS.partition_point(|&threshold| slope > threshold);
                    buckets[bucket][symbol] += 1;
                }
            }
            let cost = extra as f64 + entropy(&plain);
            if cost < best.1 {
                best = (
                    Self {
                        predictor,
                        split: None,
                    },
                    cost,
                );
            }
            for (property, buckets) in properties.into_iter().zip(populations) {
                let (split, cost) = select_split(property, &buckets);
                let cost = extra as f64 + cost;
                if cost < best.1 {
                    best = (
                        Self {
                            predictor,
                            split: Some(split),
                        },
                        cost,
                    );
                }
            }
        }
        best
    }
}

fn select_split(
    property: Property,
    buckets: &[[u32; ALPHABET]; THRESHOLDS.len() + 1],
) -> (Split, f64) {
    const N: usize = THRESHOLDS.len() + 1;
    let mut interval = [[0.0; N + 1]; N];
    for i in 0..N {
        let mut counts = [0; ALPHABET];
        for j in i..N {
            for (total, count) in counts.iter_mut().zip(buckets[j]) {
                *total += count;
            }
            interval[i][j + 1] = entropy(&counts);
        }
    }
    let mut best = (
        Split {
            property,
            cutoffs: [0; MAX_CUTOFFS],
            len: 0,
        },
        f64::INFINITY,
    );
    let mut costs = [[f64::INFINITY; N + 1]; MAX_CUTOFFS + 1];
    let mut starts = [[0; N + 1]; MAX_CUTOFFS + 1];
    costs[0] = interval[0];
    for split_count in 1..=MAX_CUTOFFS {
        for end in split_count + 1..=N {
            for start in split_count..end {
                // Additional histograms need a clear gain on the sampled pixels.
                let cost = costs[split_count - 1][start] + interval[start][end] + 45.0;
                if cost < costs[split_count][end] {
                    costs[split_count][end] = cost;
                    starts[split_count][end] = start;
                }
            }
        }
        if costs[split_count][N] < best.1 {
            let mut end = N;
            let mut cutoffs = [0; MAX_CUTOFFS];
            for i in (1..=split_count).rev() {
                end = starts[i][end];
                cutoffs[i - 1] = THRESHOLDS[end - 1];
            }
            best = (
                Split {
                    property,
                    cutoffs,
                    len: split_count,
                },
                costs[split_count][N],
            );
        }
    }
    best
}

pub(super) fn entropy(counts: &[u32]) -> f64 {
    let total = counts.iter().sum::<u32>().max(1) as f64;
    counts
        .iter()
        .filter(|&&n| n != 0)
        .map(|&n| {
            let n = f64::from(n);
            n * (total / n).log2()
        })
        .sum()
}

// The Modular HybridUint split exponent, leading bits and trailing bits.
#[derive(Clone, Copy)]
pub(super) struct Uint(pub(super) u8, pub(super) u8, pub(super) u8);

impl Uint {
    pub(super) fn token(self, value: usize) -> (usize, u16, u8) {
        let split = 1 << self.0;
        if value < split {
            return (value, 0, 0);
        }
        let log = value.ilog2() as u8;
        let width = log - self.1 - self.2;
        let payload = value - (1 << log);
        let symbol = split
            + ((usize::from(log - self.0)) << (self.1 + self.2))
            + ((payload >> (log - self.1)) << self.2)
            + (value & ((1 << self.2) - 1));
        (
            symbol,
            ((payload >> self.2) & ((1 << width) - 1)) as u16,
            width,
        )
    }

    pub(super) fn header(self, out: &mut BitWriter) {
        out.put(u16::from(self.0), 4);
        if self.0 == 0 {
            return;
        }
        out.put(
            u16::from(self.1),
            self.0.next_power_of_two().ilog2() as u8 + u8::from(self.0.is_power_of_two()),
        );
        let remaining = self.0 - self.1;
        let bits = if remaining == 0 {
            0
        } else {
            remaining.ilog2() as u8 + 1
        };
        out.put(u16::from(self.2), bits);
    }
}

const COPY_FLAG: u32 = 1 << 31;
const CONTEXT_SHIFT: u32 = 16;

pub(super) struct Histogram {
    pub(super) uint: Uint,
    pub(super) ans: ans::Model,
}

impl Histogram {
    pub(super) fn from_values(values: &[u16]) -> Self {
        let mut counts = vec![
            0;
            values
                .iter()
                .copied()
                .max()
                .map_or(0, |v| usize::from(v) + 1)
        ];
        for &value in values {
            counts[usize::from(value)] += 1;
        }
        Self::from_residuals(&counts, &[0; SYMBOLS - COPY], 0)
    }

    pub(super) fn from_residuals(counts: &[u32], copies: &[u32], copy_extra: usize) -> Self {
        let mut best = None;
        for uint in [
            Uint(0, 0, 0),
            Uint(1, 0, 0),
            Uint(2, 0, 0),
            Uint(2, 0, 1),
            Uint(3, 0, 0),
            Uint(3, 1, 0),
            Uint(3, 2, 0),
            Uint(4, 0, 0),
            Uint(4, 1, 0),
            Uint(4, 2, 0),
            Uint(4, 1, 2),
            Uint(5, 0, 0),
            Uint(5, 1, 0),
            Uint(5, 2, 0),
            Uint(6, 0, 0),
            Uint(6, 1, 0),
        ] {
            let mut coded = [0; SYMBOLS];
            coded[COPY..].copy_from_slice(copies);
            let mut extra = copy_extra;
            for (value, &count) in counts.iter().enumerate().filter(|&(_, &n)| n != 0) {
                let (symbol, _, width) = uint.token(value);
                coded[symbol] += count;
                extra += count as usize * usize::from(width);
            }
            if extra == 0 && coded.iter().all(|&count| count == 0) {
                coded[0] = 1;
            }
            let mut header = BitWriter::default();
            uint.header(&mut header);
            let parameter_bits = (header.output.len() * 8 + usize::from(header.bits)) as f64;
            if best.as_ref().is_some_and(|&(_, _, cost)| {
                entropy(&coded) + extra as f64 + parameter_bits >= cost
            }) {
                continue;
            }
            let bits = ans::Model::population_cost(&coded) + extra as f64 + parameter_bits;
            if best.as_ref().is_none_or(|&(_, _, cost)| bits < cost) {
                best = Some((uint, coded, bits));
            }
        }
        let (uint, coded, _) = best.unwrap();
        Self {
            uint,
            ans: ans::Model::new(&coded),
        }
    }
}

#[derive(Clone, Copy)]
enum Node {
    Regions(usize, usize),
    Channels {
        region: usize,
        lo: usize,
        hi: usize,
    },
    Adaptive(usize),
    Slopes {
        region: usize,
        channel: usize,
        lo: usize,
        hi: usize,
    },
}

fn tree(regions: &[&ModelSet], stream_cutoffs: &[i16], out: &mut BitWriter) -> Vec<usize> {
    numeric_tree(regions, stream_cutoffs, out, None)
}

fn numeric_tree(
    regions: &[&ModelSet],
    stream_cutoffs: &[i16],
    out: &mut BitWriter,
    adaptive: Option<(usize, &context::NumericTree)>,
) -> Vec<usize> {
    let channels = |region| Node::Channels {
        region,
        lo: 0,
        hi: regions[region].models.len(),
    };
    let mut nodes = vec![Node::Regions(0, regions.len())];
    let mut contexts = 0;
    let offsets: Vec<_> = regions
        .iter()
        .map(|region| {
            let base = contexts;
            contexts += region.contexts;
            base
        })
        .collect();
    let mut map = Vec::new();
    let mut fields = Vec::new();
    let mut i = 0;
    while let Some(&node) = nodes.get(i) {
        let node = match node {
            Node::Regions(lo, hi) if hi - lo > 1 => {
                // Property 1 is the Modular stream ID, shared across channels in a group.
                let split = (lo + hi) / 2;
                fields.extend([2, 2 * stream_cutoffs[split - 1] as u16]);
                nodes.extend([Node::Regions(split, hi), Node::Regions(lo, split)]);
                i += 1;
                continue;
            }
            Node::Regions(lo, _) => channels(lo),
            node => node,
        };
        let node = match node {
            Node::Channels { region, lo, hi } if hi - lo > 1 => {
                let split = (lo + hi) / 2;
                fields.extend([1, (2 * (split - 1)) as u16]);
                nodes.extend([
                    Node::Channels {
                        region,
                        lo: split,
                        hi,
                    },
                    Node::Channels {
                        region,
                        lo,
                        hi: split,
                    },
                ]);
                i += 1;
                continue;
            }
            Node::Channels { region, .. } if adaptive.is_some_and(|(index, _)| region == index) => {
                Node::Adaptive(0)
            }
            Node::Channels { region, lo, .. } => Node::Slopes {
                region,
                channel: lo,
                lo: 0,
                hi: regions[region].models[lo]
                    .split
                    .map_or(1, |split| 2 * split.len + 1),
            },
            slopes => slopes,
        };
        if let Node::Adaptive(index) = node {
            let (region, tree) = adaptive.unwrap();
            match tree.node(index, &mut fields) {
                Ok(children) => nodes.extend(children.map(Node::Adaptive)),
                Err(context) => map.push(offsets[region] + context),
            }
            i += 1;
            continue;
        }
        let Node::Slopes {
            region,
            channel,
            lo,
            hi,
        } = node
        else {
            unreachable!()
        };
        let model = regions[region].models[channel];
        if hi - lo > 1 {
            let split = model.split.unwrap();
            let boundary = (lo + hi) / 2;
            let value = split.threshold(boundary - 1);
            fields.extend([
                split.property as u16 + 1,
                ((value << 1) ^ (value >> 15)) as u16,
            ]);
            nodes.extend([
                Node::Slopes {
                    region,
                    channel,
                    lo: boundary,
                    hi,
                },
                Node::Slopes {
                    region,
                    channel,
                    lo,
                    hi: boundary,
                },
            ]);
        } else {
            fields.extend([0, model.predictor as u16, 0, 0, 0]);
            map.push(
                offsets[region]
                    + regions[region].offsets[channel]
                    + model.split.map_or(0, |split| lo.abs_diff(split.len)),
            );
        }
        i += 1;
    }
    write_tree(&fields, out);
    map
}

pub(super) fn write_tree(fields: &[u16], out: &mut BitWriter) {
    if fields.len() < 64 {
        write_tree_shared(fields, out);
        return;
    }
    let mut tokens = Vec::with_capacity(fields.len());
    let mut nodes = fields;
    while let Some((&property, rest)) = nodes.split_first() {
        tokens.push((1, property));
        if property == 0 {
            tokens.push((2, rest[0]));
            tokens.extend(rest[1..4].iter().map(|&value| (3, value)));
            nodes = &rest[4..];
        } else {
            tokens.push((0, rest[0]));
            nodes = &rest[1..];
        }
    }
    let mut separated = out.clone();
    separated.put(0, 1); // No LZ77.
    separated.put(1, 1); // Simple context map.
    separated.put(2, 2);
    // Split value, property, predictor, offset, multiplier exponent and mantissa.
    for context in [0, 1, 2, 3, 3, 3] {
        separated.put(context, 2);
    }
    separated.put(1, 1); // Prefix codes.
    let codes: [(Uint, Codes); 4] = std::array::from_fn(|context| {
        let mut best = None;
        let has_nonzero = context != 3
            || tokens
                .iter()
                .any(|&(kind, value)| kind == 3 && value != 0);
        for uint in [
            Uint(0, 0, 0),
            Uint(2, 0, 1),
            Uint(4, 0, 0),
            Uint(4, 1, 0),
            Uint(4, 2, 0),
        ] {
            let mut counts = [0; ALPHABET];
            let mut extra = 0;
            for &(_, value) in tokens.iter().filter(|&&(kind, _)| kind == context) {
                let (symbol, _, width) = uint.token(usize::from(value));
                counts[symbol] += 1;
                extra += usize::from(width);
            }
            let code = Codes::new(&counts);
            let mut header = BitWriter::default();
            uint.header(&mut header);
            alphabet(&mut header, code.alphabet());
            code.header(&mut header);
            let bits =
                header.output.len() * 8 + usize::from(header.bits) + code.bits(&counts) + extra;
            if best.as_ref().is_none_or(|(cost, _, _)| bits < *cost) {
                best = Some((bits, uint, code));
            }
            if !has_nonzero {
                break;
            }
        }
        let (_, uint, code) = best.unwrap();
        (uint, code)
    });
    for (uint, _) in &codes {
        uint.header(&mut separated);
    }
    for (_, code) in &codes {
        alphabet(&mut separated, code.alphabet());
    }
    for (_, code) in &codes {
        code.header(&mut separated);
    }
    for &(context, value) in &tokens {
        let (uint, code) = &codes[context];
        let (symbol, extra, width) = uint.token(usize::from(value));
        code.write(&mut separated, symbol);
        separated.put(extra, width);
    }
    // Also try ANS coding for larger trees where skewed contexts save bits.
    let ans_separated = if fields.len() >= 192
        && tokens.iter().all(|&(_, v)| usize::from(v) < RESIDUAL_VALUES)
    {
        let mut ans_writer = out.clone();
        ans_writer.put(0, 1); // No LZ77.
        ans_writer.put(1, 1); // Simple context map.
        ans_writer.put(2, 2);
        for context in [0, 1, 2, 3, 3, 3] {
            ans_writer.put(context, 2);
        }
        ans_writer.put(0, 1); // ANS coding.
        ans_writer.put(3, 2); // 256-symbol ANS alphabets.
        let mut per_ctx = vec![Vec::<u16>::new(); 4];
        for &(context, value) in &tokens {
            per_ctx[context].push(value);
        }
        let models: Vec<_> = per_ctx
            .iter()
            .map(|vals| {
                if vals.is_empty() {
                    Histogram::from_values(&[0])
                } else {
                    Histogram::from_values(vals)
                }
            })
            .collect();
        for model in &models {
            model.uint.header(&mut ans_writer);
        }
        for model in &models {
            model.ans.header(&mut ans_writer);
        }
        let mut encoder = ans::Encoder::new();
        for &(context, value) in tokens.iter().rev() {
            let model = &models[context];
            let (symbol, extra, width) = model.uint.token(usize::from(value));
            encoder.push(&model.ans, symbol, extra, width);
        }
        encoder.finish(&mut ans_writer);
        Some(ans_writer)
    } else {
        None
    };
    write_tree_shared(fields, out);
    let bits = |writer: &BitWriter| writer.output.len() * 8 + usize::from(writer.bits);
    if bits(&separated) < bits(out) {
        *out = separated;
    }
    if let Some(ans_writer) = ans_separated {
        if bits(&ans_writer) < bits(out) {
            *out = ans_writer;
        }
    }
}

fn write_tree_shared(fields: &[u16], out: &mut BitWriter) {
    let mut counts = [0; ALPHABET];
    for &value in fields {
        counts[hybrid(value).0] += 1;
    }
    let code = Codes::new(&counts);
    out.put(0, 1); // No LZ77 in the MA tree.
    out.put(1, 1); // Simple context map.
    out.put(0, 2); // One shared tree histogram.
    out.put(1, 1); // Prefix codes.
    out.put(0, 4); // HybridUint(0, 0, 0).
    alphabet(out, code.alphabet());
    code.header(out);
    for &value in fields {
        let (symbol, extra, width) = hybrid(value);
        code.write(out, symbol);
        out.put(extra, width);
    }
}

pub(super) fn config(out: &mut BitWriter, map: &[usize], histograms: &[Histogram], copies: bool) {
    let offset = usize::from(copies);
    out.put(u16::from(copies), 1);
    if copies {
        out.put(0, 2); // Copy symbols start at 224.
        out.put(0, 2); // Minimum copy length is three.
        out.put(0, 4); // HybridUint(0, 0, 0) copy lengths.
    }
    let num = histograms.len() + offset;
    if map.len() + offset > 1 {
        let simple = num <= 8;
        out.put(u16::from(simple), 1);
        if simple {
            let bits = (num - 1).checked_ilog2().map_or(0, |n| n as u8 + 1);
            out.put(u16::from(bits), 2);
            for &index in map {
                out.put((index + offset) as u16, bits);
            }
            if copies {
                out.put(0, bits);
            }
        } else {
            let mut entries = Vec::with_capacity(map.len() + offset);
            for &index in map {
                entries.push(index + offset);
            }
            if copies {
                entries.push(0);
            }
            let mut mtf_entries = Vec::with_capacity(entries.len());
            let mut recent: [usize; 256] = std::array::from_fn(|i| i);
            for &entry in &entries {
                let pos = recent.iter().position(|&v| v == entry).unwrap();
                recent.copy_within(..pos, 1);
                recent[0] = entry;
                mtf_entries.push(pos);
            }
            let encode_map = |use_mtf: bool, vals: &[usize], uint: Uint| {
                let mut w = BitWriter::default();
                w.put(u16::from(use_mtf), 1);
                w.put(0, 1); // No LZ77 in the context map.
                w.put(1, 1); // Prefix code for map entries.
                uint.header(&mut w);
                let mut counts = vec![0u32; num.next_power_of_two().max(64)];
                for &v in vals {
                    counts[uint.token(v).0] += 1;
                }
                let code = Codes::new(&counts);
                alphabet(&mut w, code.alphabet());
                code.header(&mut w);
                for &v in vals {
                    let (symbol, extra, width) = uint.token(v);
                    code.write(&mut w, symbol);
                    w.put(extra, width);
                }
                w
            };
            let encode_map_ans = |use_mtf: bool, vals: &[usize], uint: Uint| {
                let mut w = BitWriter::default();
                w.put(u16::from(use_mtf), 1);
                w.put(0, 1); // No LZ77.
                w.put(0, 1); // ANS coding for map entries.
                w.put(3, 2); // 256-symbol ANS alphabet (log = 8).
                uint.header(&mut w);
                let mut counts = [0u32; 256];
                for &v in vals {
                    counts[uint.token(v).0] += 1;
                }
                let model = ans::Model::new(&counts);
                model.header(&mut w);
                let mut coder = ans::Encoder::new();
                for &v in vals.iter().rev() {
                    let (symbol, extra, width) = uint.token(v);
                    coder.push(&model, symbol, extra, width);
                }
                coder.finish(&mut w);
                w
            };
            let encode_map_rle_ans = |use_mtf: bool, vals: &[usize], uint: Uint| -> Option<BitWriter> {
                if vals.len() <= 2 {
                    return None;
                }
                // Parse runs of length >= 4 (repeat of previous entry, distance = 1) into LZ77 copy tokens.
                let mut seq: Vec<(bool, usize)> = Vec::with_capacity(vals.len());
                let mut i = 0usize;
                while i < vals.len() {
                    let v = vals[i];
                    if i > 0 && v == vals[i - 1] {
                        let mut run = 1usize;
                        while i + run < vals.len() && vals[i + run] == v && run < 4096 {
                            run += 1;
                        }
                        if run >= 3 {
                            seq.push((true, run - 3));
                            i += run;
                            continue;
                        }
                    }
                    seq.push((false, v));
                    i += 1;
                }
                if !seq.iter().any(|&(is_copy, _)| is_copy) {
                    return None;
                }
                let len_uint = Uint(0, 0, 0);
                let mut lit_counts = [0u32; 256];
                for &(is_copy, v) in &seq {
                    if is_copy {
                        let sym = COPY + len_uint.token(v).0;
                        if sym >= 256 {
                            return None;
                        }
                        lit_counts[sym] += 1;
                    } else {
                        let sym = uint.token(v).0;
                        if sym >= COPY {
                            return None;
                        }
                        lit_counts[sym] += 1;
                    }
                }
                let lit_model = ans::Model::new(&lit_counts);
                let dist_model = ans::Model::new(&[1]); // Always code 0 -> distance 1.
                let mut w = BitWriter::default();
                w.put(u16::from(use_mtf), 1);
                w.put(1, 1); // LZ77 enabled for context map.
                w.put(0, 2); // threshold = 224 (COPY).
                w.put(0, 2); // min_length = 3.
                len_uint.header(&mut w);
                // Context map for 2 contexts (0 = lit/copy -> hist 0, 1 = dist -> hist 1).
                w.put(1, 1); // Simple map.
                w.put(1, 2); // 1 bit per entry.
                w.put(0, 1);
                w.put(1, 1);
                w.put(0, 1); // ANS coding.
                w.put(3, 2); // log = 8 (256-symbol alphabet).
                uint.header(&mut w);
                len_uint.header(&mut w); // Distance uint.
                lit_model.header(&mut w);
                dist_model.header(&mut w);
                let mut coder = ans::Encoder::new();
                for &(is_copy, v) in seq.iter().rev() {
                    if is_copy {
                        // Reverse order: decoder reads copy length token first, then distance.
                        coder.push(&dist_model, 0, 0, 0);
                        let (lsym, lextra, lwidth) = len_uint.token(v);
                        coder.push(&lit_model, COPY + lsym, lextra, lwidth);
                    } else {
                        let (sym, extra, width) = uint.token(v);
                        coder.push(&lit_model, sym, extra, width);
                    }
                }
                coder.finish(&mut w);
                Some(w)
            };
            let direct_exp = 5.max(num.next_power_of_two().ilog2()) as u8;
            let raw = encode_map(false, &entries, Uint(direct_exp, 0, 0));
            let mtf_direct = encode_map(true, &mtf_entries, Uint(direct_exp, 0, 0));
            let mtf_hybrid = encode_map(true, &mtf_entries, Uint(4, 1, 0));
            let mtf_ans = encode_map_ans(true, &mtf_entries, Uint(4, 1, 0));
            let bit_len = |w: &BitWriter| w.output.len() * 8 + usize::from(w.bits);
            let mut best = [raw, mtf_direct, mtf_hybrid, mtf_ans]
                .into_iter()
                .min_by_key(bit_len)
                .unwrap();
            if let Some(rle_ans) = encode_map_rle_ans(true, &mtf_entries, Uint(4, 1, 0)) {
                if bit_len(&rle_ans) < bit_len(&best) {
                    best = rle_ans;
                }
            }
            for byte in best.output {
                out.put(u16::from(byte), 8);
            }
            if best.bits != 0 {
                out.put(best.pending as u16, best.bits);
            }
        }
    }
    out.put(0, 1); // ANS coding.
    out.put(3, 2); // 256-symbol ANS alphabets.
    if copies {
        out.put(0, 4); // HybridUint(0, 0, 0) distances.
    }
    for histogram in histograms {
        histogram.uint.header(out);
    }
    if copies {
        ans::Model::new(&[0, 1]).header(out);
    }
    for histogram in histograms {
        histogram.ans.header(out);
    }
}

fn has_copies(populations: &[Population]) -> bool {
    populations.iter().any(|p| p.copies.iter().any(|&n| n != 0))
}

pub(super) fn encode_zero(image: &Image<'_>) -> Vec<u8> {
    let size = 4 * GROUP;
    let mut header = BitWriter::default();
    header.put(1, 1); // Default LF dequantization.
    header.put(1, 1); // Global tree.
    write_tree(&[0, 0, 0, 0, 0], &mut header);
    header.put(0, 1); // No LZ77, one implied histogram.
    header.put(1, 1); // Prefix coding.
    header.put(0, 4); // HybridUint(0, 0, 0).
    alphabet(&mut header, 1);
    write_header(&mut header, Transform::Rgb);
    let count = image.groups(size).count();
    let groups = if count == 1 {
        header.align();
        vec![std::mem::take(&mut header).output]
    } else {
        let mut header = BitWriter::default();
        write_header(&mut header, Transform::Rgb);
        header.align();
        vec![header.output; count]
    };
    image.assemble(size, header, groups)
}

fn neighbors(plane: &[i16], width: usize, x: usize, y: usize) -> Neighbors {
    let at = y * width + x;
    let value = plane[at];
    let left = if x > 0 {
        plane[at - 1]
    } else if y > 0 {
        plane[at - width]
    } else {
        0
    };
    let top = if y > 0 { plane[at - width] } else { left };
    let diagonal = if x > 0 && y > 0 {
        plane[at - width - 1]
    } else {
        left
    };
    let top_right = if y > 0 && x + 1 < width {
        plane[at - width + 1]
    } else {
        top
    };
    let top_far_right = if y > 0 && x + 2 < width {
        plane[at - width + 2]
    } else {
        top_right
    };
    let left_left = if x > 1 { plane[at - 2] } else { left };
    let top_top = if y > 1 { plane[at - 2 * width] } else { top };
    Neighbors {
        value,
        left,
        top,
        diagonal,
        top_right,
        top_far_right,
        left_left,
        top_top,
    }
}

fn scan_gradient(
    plane: &[i16],
    width: usize,
    split: Option<Split>,
    base: usize,
    residuals: &mut Vec<u32>,
) {
    let mut cutoffs = [i16::MAX; MAX_CUTOFFS];
    let property = split.map_or(Property::LeftSlope, |split| {
        cutoffs[..split.len].copy_from_slice(&split.cutoffs[..split.len]);
        split.property
    });
    match property {
        Property::LeftSlope => scan_gradient_rows::<{ Property::LeftSlope as u8 }>(
            plane, width, cutoffs, base, residuals,
        ),
        Property::TopSlope => scan_gradient_rows::<{ Property::TopSlope as u8 }>(
            plane, width, cutoffs, base, residuals,
        ),
        Property::RightSlope => scan_gradient_rows::<{ Property::RightSlope as u8 }>(
            plane, width, cutoffs, base, residuals,
        ),
        Property::WeightedError => unreachable!("weighted error needs row state"),
    }
}

fn scan_gradient_rows<const PROPERTY: u8>(
    plane: &[i16],
    width: usize,
    cutoffs: [i16; MAX_CUTOFFS],
    base: usize,
    residuals: &mut Vec<u32>,
) {
    for (y, row) in plane.chunks_exact(width).enumerate() {
        let previous = &plane[y.saturating_sub(1) * width..][..width];
        let mut left = if y == 0 { 0 } else { previous[0] };
        let mut diagonal = left;
        for (x, &value) in row.iter().enumerate() {
            let top = if y == 0 { left } else { previous[x] };
            let slope = if PROPERTY == Property::LeftSlope as u8 {
                left - diagonal
            } else if PROPERTY == Property::TopSlope as u8 {
                diagonal - top
            } else if y != 0 && x + 1 < width {
                top - previous[x + 1]
            } else {
                0
            }
            .abs();
            let context = base
                + usize::from(slope > cutoffs[0])
                + usize::from(slope > cutoffs[1])
                + usize::from(slope > cutoffs[2]);
            let residual = super::gradient_residual(value, left, top, diagonal);
            residuals.push(u32::from(residual) | ((context as u32) << CONTEXT_SHIFT));
            left = value;
            diagonal = if y == 0 { left } else { top };
        }
    }
}

fn train(image: &Image<'_>, transform: Transform) -> (Vec<Model>, f64) {
    let mut samples = vec![Vec::new(); image.channels];
    let sample = |x, y| {
        let at = (y * image.width + x) * image.channels;
        transform.samples(&image.samples[at..][..image.channels])
    };
    let step_x = (image.width / 65).max(1);
    let step_y = (image.height / 48).max(1);
    for y in (2..image.height).step_by(step_y) {
        for x in (2..image.width.saturating_sub(2)).step_by(step_x) {
            let value = sample(x, y);
            let left = sample(x - 1, y);
            let top = sample(x, y - 1);
            let diagonal = sample(x - 1, y - 1);
            let top_right = sample(x + 1, y - 1);
            let top_far_right = sample(x + 2, y - 1);
            let left_left = sample(x - 2, y);
            let top_top = sample(x, y - 2);
            let neighborhood = |c: usize| Neighbors {
                value: value[c],
                left: left[c],
                top: top[c],
                diagonal: diagonal[c],
                top_right: top_right[c],
                top_far_right: top_far_right[c],
                left_left: left_left[c],
                top_top: top_top[c],
            };
            for (c, samples) in samples.iter_mut().enumerate() {
                samples.push(neighborhood(c));
            }
        }
    }
    let mut total = 0.0;
    let models = samples
        .iter()
        .enumerate()
        .map(|(channel, samples)| {
            if channel == 3 {
                return Model {
                    predictor: Predictor::Gradient,
                    split: None,
                };
            }
            let (model, bits) = Model::estimate(samples);
            total += bits;
            model
        })
        .collect();
    (models, total / samples[0].len().max(1) as f64)
}

#[derive(Clone)]
struct Population {
    literals: [u32; RESIDUAL_VALUES],
    copies: [u32; SYMBOLS - COPY],
    extra: usize,
}

impl Default for Population {
    fn default() -> Self {
        Self {
            literals: [0; RESIDUAL_VALUES],
            copies: [0; SYMBOLS - COPY],
            extra: 0,
        }
    }
}

impl Population {
    fn add(&mut self, other: &Self) {
        for (total, count) in self.literals.iter_mut().zip(other.literals) {
            *total += count;
        }
        for (total, count) in self.copies.iter_mut().zip(other.copies) {
            *total += count;
        }
        self.extra += other.extra;
    }

    fn estimate(&self) -> f64 {
        let mut counts = [0; SYMBOLS];
        counts[COPY..].copy_from_slice(&self.copies);
        let mut extra = self.extra;
        for (value, &count) in self.literals.iter().enumerate().filter(|&(_, &n)| n != 0) {
            let (symbol, _, width) = Uint(4, 1, 0).token(value);
            counts[symbol] += count;
            extra += count as usize * usize::from(width);
        }
        entropy(&counts) + extra as f64
    }
}

fn select_band_split(bands: &[Vec<Population>], contexts: usize) -> Option<usize> {
    if bands.len() < 2 {
        return None;
    }
    let combine = |slice: &[Vec<Population>]| {
        let mut accum = vec![Population::default(); contexts];
        for band in slice {
            for (total, population) in accum.iter_mut().zip(band) {
                total.add(population);
            }
        }
        accum
    };
    let mut best = combine(bands).iter().map(Population::estimate).sum::<f64>();
    let mut cutoff = None;
    for index in 1..bands.len() {
        // Allow for an extra set of histograms and decision nodes.
        let bits = combine(&bands[..index])
            .iter()
            .chain(combine(&bands[index..]).iter())
            .map(Population::estimate)
            .sum::<f64>()
            + (contexts * 800) as f64;
        if bits < best {
            best = bits;
            cutoff = Some(index);
        }
    }
    cutoff
}

struct ModelSet {
    models: Vec<Model>,
    offsets: Vec<usize>,
    contexts: usize,
}

impl ModelSet {
    fn new(models: Vec<Model>) -> Self {
        let mut contexts = 0;
        let offsets = models
            .iter()
            .map(|model| {
                let offset = contexts;
                contexts += model.contexts();
                offset
            })
            .collect();
        Self {
            models,
            offsets,
            contexts,
        }
    }
}

pub(super) type NumericPlanes = Vec<(usize, Vec<i16>)>;

/// Modular coding shared by the DC, metadata and alpha streams of a VarDCT frame.
pub(super) struct NumericCoding {
    sets: Vec<ModelSet>,
    cutoffs: Vec<i16>,
    models: Vec<Histogram>,
    streams: Vec<Vec<Vec<u32>>>,
    has_copies: bool,
    alpha_tree: Option<(usize, context::NumericTree)>,
}

fn alpha_runs(residuals: &[u32], total_ctx: usize, select: u8, mut emit: impl FnMut(u32)) {
    let mut counts = vec![[0u32; 32]; total_ctx];
    let mut totals = vec![0u32; total_ctx];
    for &v in residuals {
        let c = (v >> CONTEXT_SHIFT) as usize;
        counts[c][Uint(4, 1, 0).token(v as u16 as usize).0] += 1;
        totals[c] += 1;
    }
    let rates: Vec<[f32; 32]> = counts
        .iter()
        .zip(totals)
        .map(|(hist, sum)| {
            std::array::from_fn(|n| (sum.max(1) as f32 / hist[n].max(1) as f32).log2())
        })
        .collect();
    for run in residual_runs(residuals) {
        let repeats = run.len() - 1;
        let (symbol, _, width) = Uint(4, 1, 0).token(run[0] as u16 as usize);
        let gain = run[1..]
            .iter()
            .map(|&v| rates[(v >> CONTEXT_SHIFT) as usize][symbol] + f32::from(width))
            .sum::<f32>();
        if repeats >= MIN_COPY
            && gain > f32::from(select) + ((repeats - MIN_COPY + 1) as f32).log2()
        {
            emit(run[0]);
            emit(copy_token(run));
        } else {
            for &p in run {
                emit(p);
            }
        }
    }
}

impl NumericCoding {
    pub(super) fn fit(regions: &[&[NumericPlanes]], cutoffs: &[i16], alpha: Option<usize>) -> Self {
        let stream_start = |region| {
            if region == 0 {
                0
            } else {
                cutoffs[region - 1] + 1
            }
        };
        let alpha_tree = alpha.map(|region| {
            let tree = context::NumericTree::fit(
                regions[region],
                0,
                stream_start(region),
                48,
                Some(Predictor::Top),
            );
            (region, tree)
        });
        let mut sets: Vec<_> = regions
            .iter()
            .map(|groups| {
                let models = (0..groups[0].len())
                    .map(|channel| {
                        let count = groups
                            .iter()
                            .map(|planes| planes[channel].1.len())
                            .sum::<usize>();
                        let step = (count / 4096).max(1);
                        let mut samples = Vec::new();
                        for group in *groups {
                            let (width, plane) = &group[channel];
                            samples.extend(
                                (0..plane.len())
                                    .step_by(step)
                                    .map(|i| neighbors(plane, *width, i % *width, i / *width)),
                            );
                        }
                        Model::estimate(&samples).0
                    })
                    .collect();
                ModelSet::new(models)
            })
            .collect();
        if let Some((region, tree)) = &alpha_tree {
            sets[*region].contexts = tree.count;
        }
        let contexts = sets.iter().map(|set| set.contexts).sum();
        let mut populations = vec![Vec::<u32>::new(); contexts];
        let mut copies = vec![[0; SYMBOLS - COPY]; contexts];
        let mut extras = vec![0usize; contexts];
        let mut scratch = Vec::new();
        let mut base = 0;
        let mut streams = Vec::with_capacity(sets.len());
        for (region, (&groups, set)) in regions.iter().zip(&sets).enumerate() {
            let mut section = Vec::with_capacity(groups.len());
            for (index, group) in groups.iter().enumerate() {
                let mut stream = Vec::new();
                for (((width, plane), &model), &offset) in
                    group.iter().zip(&set.models).zip(&set.offsets)
                {
                    let alpha_plan = alpha_tree.as_ref().filter(|(index, _)| *index == region);
                    if let Some((_, tree)) = alpha_plan {
                        tree.scan(
                            plane,
                            *width,
                            stream_start(region) + index as i16,
                            base,
                            &mut scratch,
                        );
                    } else {
                        scan_plane(plane, *width, model, base + offset, &mut scratch);
                    }
                    let emit = |token| {
                        stream.push(token);
                        let context = ((token & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
                        let value = token as u16;
                        if token & COPY_FLAG == 0 {
                            let counts = &mut populations[context];
                            if usize::from(value) >= counts.len() {
                                counts.resize(usize::from(value) + 1, 0);
                            }
                            counts[usize::from(value)] += 1;
                        } else {
                            let (symbol, _, width) = hybrid(value);
                            copies[context][symbol] += 1;
                            extras[context] += usize::from(width);
                        }
                    };
                    if alpha_plan.is_some() {
                        alpha_runs(&scratch, contexts, 3, emit);
                    } else {
                        parse_runs(&scratch, DEFAULT_RUN_FLOOR, emit);
                    }
                }
                section.push(stream);
            }
            base += set.contexts;
            streams.push(section);
        }
        let has_copies = copies.iter().flatten().any(|&n| n != 0);
        let models = (0..contexts)
            .map(|i| Histogram::from_residuals(&populations[i], &copies[i], extras[i]))
            .collect();
        Self {
            sets,
            cutoffs: cutoffs.to_vec(),
            models,
            streams,
            has_copies,
            alpha_tree,
        }
    }

    pub(super) fn header(&self, out: &mut BitWriter) {
        let sets: Vec<_> = self.sets.iter().collect();
        let map = numeric_tree(
            &sets,
            &self.cutoffs,
            out,
            self.alpha_tree
                .as_ref()
                .map(|(region, tree)| (*region, tree)),
        );
        config(out, &map, &self.models, self.has_copies);
    }

    pub(super) fn write(&self, out: &mut BitWriter, region: usize, group: usize) {
        super::write_modular_header(out, false, None);
        write_ans(
            self.streams[region][group].iter().rev().copied(),
            &self.models,
            &[],
            out,
            &mut ans::Encoder::new(),
        );
    }
}

fn scan_plane(plane: &[i16], width: usize, model: Model, base: usize, residuals: &mut Vec<u32>) {
    residuals.clear();
    if matches!(model.predictor, Predictor::Gradient) {
        scan_gradient(plane, width, model.split, base, residuals);
        return;
    }
    let mut weighted = matches!(model.predictor, Predictor::Weighted)
        .then(|| super::weighted::Predictor::new(width));
    for y in 0..plane.len() / width {
        for x in 0..width {
            let near = neighbors(plane, width, x, y);
            let (value, error) = if let Some(weighted) = &mut weighted {
                let (prediction, error) =
                    weighted.predict(x, near.value, near.left, near.top, near.top_right);
                let delta = near.value - prediction;
                (((delta << 1) ^ (delta >> 15)) as usize, error)
            } else {
                (near.residual(model.predictor), 0)
            };
            let context = base
                + model.split.map_or(0, |split| {
                    if matches!(split.property, Property::WeightedError) {
                        split.cutoffs[..split.len].partition_point(|&cutoff| error.abs() > cutoff)
                    } else {
                        split.context(near)
                    }
                });
            residuals.push((value | (context << CONTEXT_SHIFT)) as u32);
        }
        if let Some(weighted) = &mut weighted {
            weighted.end_row();
        }
    }
}

const DEFAULT_RUN_FLOOR: usize = 6;
const LITERALS_ONLY: usize = usize::MAX;

fn count_runs(
    residuals: &[u32],
    floor: usize,
    populations: &mut [Population],
    weight: u32,
    mut emit: impl FnMut(u32),
) {
    parse_runs(residuals, floor, |packed| {
        let context = ((packed & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
        let value = packed as u16;
        let population = &mut populations[context];
        if packed & COPY_FLAG == 0 {
            population.literals[usize::from(value)] += weight;
        } else {
            let (symbol, _, width) = hybrid(value);
            population.copies[symbol] += weight;
            population.extra += usize::from(width) * weight as usize;
        }
        emit(packed);
    });
}

fn residual_runs(mut remaining: &[u32]) -> impl Iterator<Item = &[u32]> {
    std::iter::from_fn(move || {
        let (&first, tail) = remaining.split_first()?;
        let value = first as u16;
        let repeats = tail
            .iter()
            .take(usize::from(u16::MAX) + MIN_COPY)
            .take_while(|&&next| next as u16 == value)
            .count();
        let (run, rest) = remaining.split_at(repeats + 1);
        remaining = rest;
        Some(run)
    })
}

fn copy_token(run: &[u32]) -> u32 {
    let context = run[1] & !u32::from(u16::MAX);
    COPY_FLAG | context | (run.len() - 1 - MIN_COPY) as u32
}

fn parse_runs(residuals: &[u32], floor: usize, mut emit: impl FnMut(u32)) {
    if floor == LITERALS_ONLY {
        residuals.iter().copied().for_each(emit);
        return;
    }
    for run in residual_runs(residuals) {
        let repeats = run.len() - 1;
        if repeats >= floor {
            emit(run[0]);
            emit(copy_token(run));
        } else {
            for &token in run {
                emit(token);
            }
        }
    }
}

const WEIGHTED_LUMA: Model = Model {
    predictor: Predictor::Weighted,
    split: Some(Split {
        property: Property::WeightedError,
        cutoffs: [8, 24, 64],
        len: 3,
    }),
};

#[derive(Clone, Copy)]
struct WeightedBand {
    cutoff: usize,
    region: usize,
}

fn weighted_band(
    image: &Image<'_>,
    transform: Transform,
    luma: Model,
    bands: usize,
    band_height: usize,
) -> Option<WeightedBand> {
    // Reserve the weighted trial for images large enough to repay its sampling cost.
    if bands < 2 || image.width * image.height < 300_000 {
        return None;
    }
    let width = image.width.min(40);
    let height = band_height.min(20);
    let mut plane = Vec::new();
    let mut residuals = Vec::new();
    let mut gains = Vec::new();
    for band in 0..bands {
        let start = band * band_height;
        let end = (start + band_height).min(image.height);
        let height = height.min(end - start);
        let mut populations = [
            vec![Population::default(); luma.contexts()],
            vec![Population::default(); WEIGHTED_LUMA.contexts()],
        ];
        for row_offset in [1, 3] {
            let y = start + (end - start - height) * row_offset / 4;
            for column in [1, 2, 3] {
                let x = (image.width - width) * column / 4;
                plane.clear();
                for row in y..y + height {
                    let start = (row * image.width + x) * image.channels;
                    for pixel in image.samples[start..][..width * image.channels]
                        .chunks_exact(image.channels)
                    {
                        plane.push(transform.samples(pixel)[0]);
                    }
                }
                for (population, model) in populations.iter_mut().zip([luma, WEIGHTED_LUMA]) {
                    scan_plane(&plane, width, model, 0, &mut residuals);
                    count_runs(&residuals, DEFAULT_RUN_FLOOR, population, 1, |_| {});
                }
            }
        }
        let bits = populations.map(|p| p.iter().map(Population::estimate).sum::<f64>());
        let per_pixel = (bits[0] - bits[1]) / (6 * width * height) as f64;
        let pixels = (end - start) * image.width;
        gains.push((per_pixel, pixels));
    }
    let mut best = (0.0, None);
    for cutoff in 1..bands {
        for (region, bands) in [&gains[..cutoff], &gains[cutoff..]].into_iter().enumerate() {
            let pixels = bands.iter().map(|&(_, count)| count).sum::<usize>();
            if pixels * 3 > image.width * image.height * 2 {
                continue;
            }
            // Discount the saved bits by the pixels that need the slower predictor.
            let gain = bands
                .iter()
                .map(|&(rate, count)| (rate - 0.12) * count as f64)
                .sum::<f64>();
            if gain > best.0 && gain > 8_000.0 {
                best = (gain, Some(WeightedBand { cutoff, region }));
            }
        }
    }
    best.1
}

fn group_size(image: &Image<'_>, transform: Transform) -> usize {
    if !larger_groups_save_bits(image, transform, GROUP) {
        return GROUP;
    }
    let size = 2 * GROUP;
    if image.width * image.height >= MIN_TRAINED_PIXELS
        && larger_groups_save_bits(image, transform, size)
    {
        2 * size
    } else {
        size
    }
}

fn local_residuals_save_bits(image: &Image<'_>, transform: Transform) -> bool {
    let mut global = [[0; ALPHABET]; 4];
    let mut local_bits = 0.0;
    let mut samples = 0;
    let pixel = |x, y| {
        let offset = (y * image.width + x) * image.channels;
        transform.samples(&image.samples[offset..][..image.channels])
    };
    for (x, y) in image.groups(GROUP) {
        let mut local = [[0; ALPHABET]; 4];
        for py in (y + 2..(y + GROUP).min(image.height)).step_by(8) {
            for px in (x + 2..(x + GROUP).min(image.width)).step_by(8) {
                let value = pixel(px, py);
                let left = pixel(px - 1, py);
                let top = pixel(px, py - 1);
                let diagonal = pixel(px - 1, py - 1);
                for (channel, counts) in local[..image.channels].iter_mut().enumerate() {
                    let residual = super::gradient_residual(
                        value[channel],
                        left[channel],
                        top[channel],
                        diagonal[channel],
                    );
                    counts[Uint(4, 1, 0).token(usize::from(residual)).0] += 1;
                }
                samples += 1;
            }
        }
        for (total, counts) in global.iter_mut().zip(local) {
            local_bits += entropy(&counts);
            for (total, count) in total.iter_mut().zip(counts) {
                *total += count;
            }
        }
    }
    let global_bits: f64 = global.iter().map(|counts| entropy(counts)).sum();
    // Smaller groups add headers and reset prediction at every boundary. Require
    // a margin because the learned global tree already captures some local variation.
    global_bits - local_bits > samples as f64 * 0.32
}

fn larger_groups_save_bits(image: &Image<'_>, transform: Transform, size: usize) -> bool {
    let large = 2 * size;
    let small_groups = image.width.div_ceil(size) * image.height.div_ceil(size);
    let large_groups = image.width.div_ceil(large) * image.height.div_ceil(large);
    if small_groups == large_groups {
        return false;
    }

    let sample = |x: usize, y: usize| {
        let at = (y * image.width + x) * image.channels;
        transform.samples(&image.samples[at..][..image.channels])
    };
    let cost = |a: i16, b: i16| (u32::from(a.abs_diff(b)) + 1).ilog2() as i32;
    let boundary_gain = |x, y, vertical: bool| {
        let pixel = sample(x, y);
        let left = sample(x - 1, y);
        let top = sample(x, y - 1);
        let diagonal = sample(x - 1, y - 1);
        (0..image.channels)
            .map(|c| {
                let reset_prediction = if vertical { top[c] } else { left[c] };
                let gradient = (left[c] + top[c] - diagonal[c])
                    .clamp(left[c].min(top[c]), left[c].max(top[c]));
                cost(pixel[c], reset_prediction) - cost(pixel[c], gradient)
            })
            .sum::<i32>()
    };
    let mut gain = 0;
    for x in (size..image.width).step_by(large) {
        for y in (1..image.height).step_by(8) {
            gain += boundary_gain(x, y, true);
        }
    }
    for y in (size..image.height).step_by(large) {
        for x in (1..image.width).step_by(8) {
            gain += boundary_gain(x, y, false);
        }
    }
    // Scale the group header/state savings to the one-in-eight boundary sample.
    let saved_headers = (small_groups - large_groups) as i32 * 6;
    gain + saved_headers >= 64
}

fn fill_planes(
    image: &Image<'_>,
    transform: Transform,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    planes: &mut [Vec<i16>],
) {
    for plane in planes.iter_mut() {
        plane.clear();
        if width * height >= (2 * GROUP).pow(2) {
            plane.reserve_exact(width * height);
        }
    }
    for row in y..y + height {
        let start = (row * image.width + x) * image.channels;
        for pixel in image.samples[start..][..width * image.channels].chunks_exact(image.channels) {
            for (plane, value) in planes.iter_mut().zip(transform.samples(pixel)) {
                plane.push(value);
            }
        }
    }
}

fn write_header(out: &mut BitWriter, transform: Transform) {
    out.put(1, 1); // Global tree.
    out.put(1, 1); // Default weighted predictor parameters.
    let code = transform.rct_code();
    if code == 0 {
        out.put(0, 2); // No color transform.
        return;
    }
    let (selector, offset, extra_bits) = match code {
        6 => (0, 0, 0),
        1..=3 => (1, u16::from(code), 2),
        2..=17 => (2, u16::from(code - 2), 4),
        10..=41 => (3, u16::from(code - 10), 6),
        _ => unreachable!(),
    };
    out.put(1, 2); // One transform.
    out.put(0, 2); // Reversible color transform.
    out.put(0, 5); // Starts at channel zero.
    out.put(selector, 2);
    out.put(offset, extra_bits);
}

fn encode_group(
    reversed_tokens: impl Iterator<Item = u32>,
    histograms: &[Histogram],
    remap: &[usize],
    writer: &mut BitWriter,
    encoder: &mut ans::Encoder,
) {
    write_ans(reversed_tokens, histograms, remap, writer, encoder);
    writer.align();
}

fn write_ans(
    reversed_tokens: impl Iterator<Item = u32>,
    histograms: &[Histogram],
    remap: &[usize],
    writer: &mut BitWriter,
    encoder: &mut ans::Encoder,
) {
    for packed in reversed_tokens {
        let context = ((packed & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
        let histogram = &histograms[remap.get(context).copied().unwrap_or(context)];
        let (symbol, extra, width) = if packed & COPY_FLAG != 0 {
            let (symbol, extra, width) = hybrid(packed as u16);
            (COPY + symbol, extra, width)
        } else {
            histogram.uint.token(usize::from(packed as u16))
        };
        encoder.push(&histogram.ans, symbol, extra, width);
    }
    encoder.finish(writer);
}

// Cap the retained tokens independently of the image dimensions. Groups that
// exceed the budget are scanned again after all histograms have been built.
const TOKEN_BUDGET: usize = 64 * 1024 * 1024;

enum CachedTokens {
    Wide(Box<[u32]>),
    Compact(Box<[[u8; 3]]>),
    Packed(PackedTokens),
}

impl CachedTokens {
    fn compact(group: &[u32]) -> Option<Box<[[u8; 3]]>> {
        let mut tokens = Vec::with_capacity(group.len());
        for &token in group {
            let context = (token & !COPY_FLAG) >> CONTEXT_SHIFT;
            if context >= 512 {
                return None;
            }
            let value = token as u16;
            // Long copies that do not fit above the literal range stay full-width.
            let code = value.checked_add(if token & COPY_FLAG != 0 {
                RESIDUAL_VALUES as u16
            } else {
                0
            })?;
            if code >= 1 << 15 {
                return None;
            }
            let [lo, mid, hi, _] = (u32::from(code) | (context << 15)).to_le_bytes();
            tokens.push([lo, mid, hi]);
        }
        Some(tokens.into_boxed_slice())
    }

    fn unpack([lo, mid, hi]: [u8; 3]) -> u32 {
        let packed = u32::from_le_bytes([lo, mid, hi, 0]);
        let code = packed & 0x7fff;
        let value = if code < RESIDUAL_VALUES as u32 {
            code
        } else {
            COPY_FLAG | (code - RESIDUAL_VALUES as u32)
        };
        value | ((packed >> 15) << CONTEXT_SHIFT)
    }

    fn encode(
        &self,
        histograms: &[Histogram],
        remap: &[usize],
        writer: &mut BitWriter,
        encoder: &mut ans::Encoder,
    ) {
        match self {
            Self::Packed(tokens) => {
                encode_group(tokens.reversed(), histograms, remap, writer, encoder);
            }
            Self::Wide(tokens) => {
                encode_group(
                    tokens.iter().rev().copied(),
                    histograms,
                    remap,
                    writer,
                    encoder,
                );
            }
            Self::Compact(tokens) => {
                let tokens = tokens.iter().rev().copied().map(Self::unpack);
                encode_group(tokens, histograms, remap, writer, encoder);
            }
        }
    }
}

struct TokenCache {
    groups: Vec<Option<CachedTokens>>,
    retained: usize,
    limit: usize,
    compact: bool,
}

impl Default for TokenCache {
    fn default() -> Self {
        Self::new(TOKEN_BUDGET, false)
    }
}

impl TokenCache {
    fn new(limit: usize, compact: bool) -> Self {
        Self {
            groups: Vec::new(),
            retained: 0,
            limit,
            compact,
        }
    }

    fn push(&mut self, group: &[u32]) {
        let remaining = self.limit - self.retained;
        if self.compact {
            if let Some(tokens) = PackedTokens::new(group, remaining) {
                self.retained += tokens.len();
                self.groups.push(Some(CachedTokens::Packed(tokens)));
                return;
            }
        }
        if self.compact && group.len() * 3 <= remaining {
            if let Some(tokens) = CachedTokens::compact(group) {
                self.retained += tokens.len() * 3;
                self.groups.push(Some(CachedTokens::Compact(tokens)));
                return;
            }
        }
        self.push_wide(group);
    }

    fn push_wide(&mut self, group: impl AsRef<[u32]> + Into<Box<[u32]>>) {
        let bytes = std::mem::size_of_val(group.as_ref());
        let remaining = self.limit - self.retained;
        let saved = (bytes <= remaining).then(|| CachedTokens::Wide(group.into()));
        self.retained += bytes * usize::from(saved.is_some());
        self.groups.push(saved);
    }
}

fn pack_runs(
    residuals: &[u32],
    floor: usize,
    populations: Option<&mut [Population]>,
    group: &mut Vec<u32>,
) {
    if let Some(populations) = populations {
        count_runs(residuals, floor, populations, 1, |token| group.push(token));
    } else {
        parse_runs(residuals, floor, |token| group.push(token));
    }
}

fn first_ac_stream(image: &Image<'_>, group_size: usize) -> i16 {
    let lf_size = 8 * group_size;
    let lf_groups = image.width.div_ceil(lf_size) * image.height.div_ceil(lf_size);
    // AC stream IDs follow the global stream, three LF stream sets and 17 quantization tables.
    (3 * lf_groups + 18) as i16
}

pub(super) fn encode(image: &Image<'_>) -> Vec<u8> {
    #[cfg(feature = "parallel")]
    let mut ranked: Vec<_> = {
        use rayon::prelude::*;
        CANDIDATE_RCTS
            .par_iter()
            .map(|&t| {
                let (m, c) = train(image, t);
                (t, m, c)
            })
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let mut ranked: Vec<_> = CANDIDATE_RCTS
        .iter()
        .map(|&t| {
            let (m, c) = train(image, t);
            (t, m, c)
        })
        .collect();
    ranked.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (mut transform, mut models, mut cost) = ranked[0].clone();
    let runner_up = ranked
        .iter()
        .skip(1)
        .find(|(t, _, c)| *t != transform && *c <= cost + 0.18)
        .map(|(t, _, c)| (*t, *c));
    let mut size = group_size(image, transform);
    let mut training_patch = None;
    if size == 2 * GROUP {
        if let Some(small_group_transform) = layout::small_group_transform(image) {
            size = GROUP;
            training_patch = Some(layout::SMALL_PATCH);
            if small_group_transform != transform {
                if let Some((_, m, c)) = ranked.iter().find(|(t, _, _)| *t == small_group_transform)
                {
                    transform = small_group_transform;
                    models = m.clone();
                    cost = *c;
                }
            }
        }
    }
    if size == 4 * GROUP
        && (2 * GROUP + 1..=size).contains(&image.width)
        && (2 * GROUP + 1..=size).contains(&image.height)
        && local_residuals_save_bits(image, transform)
    {
        size = GROUP;
        let groups = image.width.div_ceil(size) * image.height.div_ceil(size);
        // Keep the denser grid near the original single-group training budget.
        let width = 32;
        let height = 16_384 / (4 * groups * width);
        training_patch = Some((width, height));
    }
    let base_models = ModelSet::new(models);
    let rows = image.height.div_ceil(size);
    let rows_per_band = rows.div_ceil(8);
    let bands_len = rows.div_ceil(rows_per_band);
    let weighted = weighted_band(
        image,
        transform,
        base_models.models[0],
        bands_len,
        size * rows_per_band,
    );
    let weighted_models = weighted.map(|_| {
        let mut models = base_models.models.clone();
        models[0] = WEIGHTED_LUMA;
        ModelSet::new(models)
    });
    let models_for_band = |band| match (weighted, &weighted_models) {
        (Some(WeightedBand { cutoff, region }), Some(models))
            if usize::from(band >= cutoff) == region =>
        {
            models
        }
        _ => &base_models,
    };
    if image.width * image.height >= MIN_TRAINED_PIXELS {
        let reference = |y| {
            let band = y / (size * rows_per_band);
            let region = usize::from(weighted.is_some_and(|w| band >= w.cutoff));
            (region, models_for_band(band))
        };
        let wider_image = image.width.max(image.height) > 2 * GROUP;
        let try_rgb = transform != Transform::Rgb
            && (size == GROUP || (size == 2 * GROUP && wider_image))
            && layout::rgb_candidate(image, transform);
        let second = runner_up.filter(|&(t, _)| !(try_rgb && t == Transform::Rgb));
        let best_trained = if let Some((second_t, second_cost)) = second {
            let second_size = group_size(image, second_t);
            #[cfg(feature = "parallel")]
            let (first_out, second_out) = rayon::join(
                || {
                    context::try_encode(
                        image,
                        transform,
                        size,
                        training_patch,
                        &reference,
                        try_rgb,
                        cost,
                    )
                },
                || {
                    context::try_encode(
                        image,
                        second_t,
                        second_size,
                        None,
                        &reference,
                        false,
                        second_cost,
                    )
                },
            );
            #[cfg(not(feature = "parallel"))]
            let (first_out, second_out) = (
                context::try_encode(
                    image,
                    transform,
                    size,
                    training_patch,
                    &reference,
                    try_rgb,
                    cost,
                ),
                context::try_encode(
                    image,
                    second_t,
                    second_size,
                    None,
                    &reference,
                    false,
                    second_cost,
                ),
            );
            match (first_out, second_out) {
                (Some(mut a), Some(b)) => {
                    super::keep_smaller(&mut a, b);
                    Some(a)
                }
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        } else {
            context::try_encode(
                image,
                transform,
                size,
                training_patch,
                reference,
                try_rgb,
                cost,
            )
        };
        if let Some(output) = best_trained {
            return output;
        }
    }
    let mut bands: Vec<_> = (0..bands_len)
        .map(|band| vec![Population::default(); models_for_band(band).contexts])
        .collect();
    let mut cache = TokenCache::default();
    let mut planes = vec![Vec::new(); image.channels];
    let mut residuals = Vec::new();
    let mut collect_group = |x: usize,
                             y: usize,
                             band,
                             mut populations: Option<&mut [Population]>,
                             group: &mut Vec<u32>| {
        let width = (image.width - x).min(size);
        let height = (image.height - y).min(size);
        fill_planes(image, transform, x, y, width, height, &mut planes);
        group.clear();
        let models = models_for_band(band);
        for ((plane, model), &base) in planes.iter().zip(&models.models).zip(&models.offsets) {
            scan_plane(plane, width, *model, base, &mut residuals);
            pack_runs(
                &residuals,
                DEFAULT_RUN_FLOOR,
                populations.as_deref_mut(),
                group,
            );
        }
    };
    let mut scratch = Vec::new();
    for (x, y) in image.groups(size) {
        let band = y / (size * rows_per_band);
        collect_group(x, y, band, Some(&mut bands[band]), &mut scratch);
        cache.push(&scratch);
    }
    let cutoff = weighted
        .map(|band| band.cutoff)
        .or_else(|| select_band_split(&bands, base_models.contexts));
    let regions = if let Some(cutoff) = cutoff {
        vec![models_for_band(0), models_for_band(cutoff)]
    } else {
        vec![&base_models]
    };
    let mut populations = vec![Population::default(); regions.iter().map(|m| m.contexts).sum()];
    for (index, band) in bands.iter().enumerate() {
        let offset = if cutoff.is_some_and(|cutoff| index >= cutoff) {
            regions[0].contexts
        } else {
            0
        };
        for (total, population) in populations[offset..].iter_mut().zip(band) {
            total.add(population);
        }
    }
    #[cfg(feature = "parallel")]
    let histograms: Vec<_> = if populations.len() > 1 {
        use rayon::prelude::*;
        populations
            .par_iter()
            .map(|p| Histogram::from_residuals(&p.literals, &p.copies, p.extra))
            .collect()
    } else {
        populations
            .iter()
            .map(|p| Histogram::from_residuals(&p.literals, &p.copies, p.extra))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let histograms: Vec<_> = populations
        .iter()
        .map(|p| Histogram::from_residuals(&p.literals, &p.copies, p.extra))
        .collect();
    let stream_cutoff = cutoff.map(|band| {
        first_ac_stream(image, size) - 1
            + (band * rows_per_band * image.width.div_ceil(size)) as i16
    });
    let mut global = BitWriter::default();
    global.put(1, 1); // Default LF dequantization.
    global.put(1, 1); // A global MA tree.
    let map = tree(&regions, stream_cutoff.as_slice(), &mut global);
    config(&mut global, &map, &histograms, has_copies(&populations));
    write_header(&mut global, transform);
    let single_group = cache.groups.len() == 1;
    let mut encoded = Vec::with_capacity(cache.groups.len());
    let mut encoder = ans::Encoder::new();
    for ((x, y), group) in image.groups(size).zip(cache.groups) {
        let band = y / (size * rows_per_band);
        let offset = if cutoff.is_some_and(|cutoff| band >= cutoff) {
            regions[0].contexts
        } else {
            0
        };
        let mut writer = if single_group {
            std::mem::take(&mut global)
        } else {
            let mut writer = BitWriter::default();
            super::write_modular_header(&mut writer, false, None);
            writer
        };
        let histograms = &histograms[offset..];
        if let Some(tokens) = group {
            tokens.encode(histograms, &[], &mut writer, &mut encoder);
        } else {
            collect_group(x, y, band, None, &mut scratch);
            encode_group(
                scratch.iter().rev().copied(),
                histograms,
                &[],
                &mut writer,
                &mut encoder,
            );
        }
        encoded.push(writer.output);
    }
    image.assemble(size, global, encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_uint_preserves_low_bits_and_round_trips_every_residual() {
        for uint in [
            Uint(0, 0, 0),
            Uint(2, 0, 0),
            Uint(3, 1, 0),
            Uint(4, 1, 0),
            Uint(4, 2, 0),
            Uint(4, 1, 2),
            Uint(2, 0, 1),
        ] {
            for value in 0..RESIDUAL_VALUES {
                let (symbol, extra, width) = uint.token(value);
                assert!(symbol < COPY);
                assert!((extra as usize) < 1usize << width);
                let decoded = if symbol < 1 << uint.0 {
                    assert_eq!((extra, width), (0, 0));
                    symbol
                } else {
                    let token = symbol - (1 << uint.0);
                    let log = uint.0 + (token >> (uint.1 + uint.2)) as u8;
                    assert_eq!(width, log - uint.1 - uint.2);
                    let high = (1 << uint.1) | ((token >> uint.2) & ((1 << uint.1) - 1));
                    let low = token & ((1 << uint.2) - 1);
                    (((high << width) | extra as usize) << uint.2) | low
                };
                assert_eq!(decoded, value);
            }
            let mut header = BitWriter::default();
            uint.header(&mut header);
            header.align();
            let raw = u16::from_le_bytes([header.output[0], *header.output.get(1).unwrap_or(&0)]);
            assert_eq!(raw & 15, uint.0 as u16);
            if uint.0 != 0 {
                let msb_width = (uint.0 as u32 + 1).next_power_of_two().ilog2();
                let lsb_width = (uint.0 as u32 - uint.1 as u32 + 1)
                    .next_power_of_two()
                    .ilog2();
                assert_eq!((raw >> 4) & ((1 << msb_width) - 1), uint.1 as u16);
                assert_eq!(
                    (raw >> (4 + msb_width)) & ((1 << lsb_width) - 1),
                    uint.2 as u16
                );
            }
        }
    }

    #[test]
    fn histogram_selection_uses_low_bits_for_quantized_residuals() {
        let mut counts = [0; RESIDUAL_VALUES];
        for value in (16..RESIDUAL_VALUES).step_by(4) {
            counts[value] = 1000;
        }
        let histogram = Histogram::from_residuals(&counts, &[0; SYMBOLS - COPY], 0);
        assert!(histogram.uint.2 > 0);
    }

    #[test]
    fn compact_tokens_keep_nine_context_bits_and_copy_flag() {
        let mut expected = Vec::new();
        for context in [0, 255, 256, 383, 511] {
            for value in [0, 2047, COPY_FLAG, COPY_FLAG | 30_719] {
                expected.push(value | (context << CONTEXT_SHIFT));
            }
        }
        let compact = CachedTokens::compact(&expected).unwrap();
        assert_eq!(
            compact
                .iter()
                .copied()
                .map(CachedTokens::unpack)
                .collect::<Vec<_>>(),
            expected,
        );
        for token in [512 << CONTEXT_SHIFT, COPY_FLAG | 30_720, COPY_FLAG | 65_535] {
            assert!(CachedTokens::compact(&[token]).is_none());
        }
    }

    #[test]
    fn splits_runs_longer_than_the_copy_field() {
        let residuals = vec![7; 512 * 512];
        let mut decoded = Vec::new();
        parse_runs(&residuals, DEFAULT_RUN_FLOOR, |packed| {
            if packed & COPY_FLAG == 0 {
                decoded.push(packed);
            } else {
                let count = usize::from(packed as u16) + MIN_COPY;
                decoded.resize(decoded.len() + count, *decoded.last().unwrap());
            }
        });
        assert_eq!(decoded, residuals);
    }
}
