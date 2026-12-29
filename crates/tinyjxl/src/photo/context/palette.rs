//! A learned single-group stream for palette indices and separate alpha.
use super::*;
use crate::{Palette, PALETTE_GROUP};

const PALETTE_PROPERTIES: [u16; PROPERTIES.len()] =
    [6, 2, 3, 8, 9, 10, 11, 12, 13, 14, 7, 6, 7, 15];

fn visit_plane<const WEIGHTED: bool>(
    plane: &[i16],
    width: usize,
    (ox, oy): (usize, usize),
    mut visit: impl FnMut(usize, usize, [i16; PROPERTIES.len()], [usize; 2]),
) {
    let mut weighted = WEIGHTED.then(|| crate::weighted::Predictor::new(width));
    for y in 0..plane.len() / width {
        let mut previous = 0;
        for x in 0..width {
            let near = neighbors(plane, width, x, y);
            let gradient = near.residual(Predictor::Gradient);
            let (wp, error) = weighted
                .as_mut()
                .map_or((gradient, 0), |wp| weighted_residual(wp, x, near));
            let mut properties = features(near, ox + x, oy + y, 0, previous, error, 0);
            previous = properties[4];
            properties[0] = near.top;
            properties[10] = near.left;
            visit(x, y, properties, [gradient, wp]);
        }
        if let Some(weighted) = &mut weighted {
            weighted.end_row();
        }
    }
}

type TrainingPixel = ([i16; PROPERTIES.len()], [usize; 2]);

fn train_plane(plane: &[i16], width: usize, height: usize, wide: bool) -> [Vec<Branch>; 2] {
    if plane.iter().all(|&n| n == plane[0]) {
        return std::array::from_fn(|_| {
            vec![Branch::Leaf {
                predictor: Predictor::Gradient,
                context: 0,
            }]
        });
    }
    let mut raw = Vec::new();
    let (pw, ph) = if wide {
        (width.min(160), height.min(80))
    } else {
        (width.min(128), height.min(64))
    };
    let start = |span: usize, patch: usize, quarter: usize| {
        if wide {
            (span * quarter / 4)
                .saturating_sub(patch / 2)
                .min(span - patch)
        } else {
            (span - patch) * quarter / 4
        }
    };
    for row in [1, 3] {
        for col in [1, 3] {
            let dx = start(width, pw, col);
            let dy = start(height, ph, row);
            let patch: Vec<_> = (dy..dy + ph)
                .flat_map(|y| plane[y * width + dx..][..pw].iter().copied())
                .collect();
            visit_plane::<true>(&patch, pw, (dx, dy), |x, y, properties, residuals| {
                if x >= 2 && y >= 2 && x + 2 < pw && (!wide || (x + dx + dy) % 2 == 0) {
                    raw.push((properties, residuals));
                }
            });
        }
    }
    if raw.is_empty() {
        return std::array::from_fn(|_| {
            vec![Branch::Leaf {
                predictor: Predictor::Gradient,
                context: 0,
            }]
        });
    }
    let mut fixed = std::array::from_fn(|p| thresholds(p, PALETTE_GROUP, 0, 1));
    fixed[0] = [-64, -32, -16, -8, -4, -2, -1, 0, 1, 3, 7, 31, 79, 151, 223];
    fixed[10] = fixed[0];
    let adaptive: [[i16; 63]; PROPERTIES.len()] = std::array::from_fn(|p| {
        let mut values: Vec<_> = raw.iter().map(|(properties, _)| properties[p]).collect();
        values.sort_unstable();
        let mut cutoffs = fixed[p].to_vec();
        for i in 1..=48 {
            cutoffs.push(values[(i * values.len() / 49).min(values.len() - 1)]);
        }
        cutoffs.sort_unstable();
        cutoffs.dedup();
        cutoffs.resize(63, i16::MAX);
        cutoffs.try_into().unwrap()
    });
    let n_log_n: Vec<_> = (0..=raw.len())
        .map(|n| n as f64 * (n as f64).max(1.0).log2())
        .collect();
    #[cfg(feature = "parallel")]
    let (a, b) = rayon::join(
        || train_samples(&raw, fixed, &n_log_n),
        || train_samples(&raw, adaptive, &n_log_n),
    );
    #[cfg(not(feature = "parallel"))]
    let (a, b) = (
        train_samples(&raw, fixed, &n_log_n),
        train_samples(&raw, adaptive, &n_log_n),
    );
    [a, b]
}

enum PropBucketLut {
    Table { lo: i16, hi: i16, table: Vec<u8> },
    Search,
}

fn train_samples<const N: usize>(
    raw: &[TrainingPixel],
    thresholds: [[i16; N]; PROPERTIES.len()],
    n_log_n: &[f64],
) -> Vec<Branch> {
    let luts: [PropBucketLut; PROPERTIES.len()] = std::array::from_fn(|p| {
        let lo = thresholds[p][0].saturating_sub(1);
        let hi = thresholds[p]
            .iter()
            .copied()
            .rfind(|&t| t != i16::MAX)
            .unwrap_or(lo)
            .saturating_add(1);
        let span = i32::from(hi) - i32::from(lo);
        if (0..=1024).contains(&span) {
            let table = (0..=span as usize)
                .map(|i| {
                    let v = (i32::from(lo) + i as i32) as i16;
                    thresholds[p].partition_point(|&t| v > t) as u8
                })
                .collect();
            PropBucketLut::Table { lo, hi, table }
        } else {
            PropBucketLut::Search
        }
    });
    let samples: Vec<_> = raw
        .iter()
        .map(|(properties, residuals)| {
            let tokens = residuals.map(|r| UINT.token(r));
            Sample {
                buckets: std::array::from_fn(|p| match &luts[p] {
                    PropBucketLut::Table { lo, hi, table } => {
                        let clamped = properties[p].clamp(*lo, *hi);
                        table[(i32::from(clamped) - i32::from(*lo)) as usize]
                    }
                    PropBucketLut::Search => {
                        thresholds[p].partition_point(|&t| properties[p] > t) as u8
                    }
                }),
                symbols: tokens.map(|(symbol, _, _)| symbol as u8),
                extra: tokens.map(|(_, _, extra)| extra),
            }
        })
        .collect();
    let len = samples.len();
    let mut trainer = Trainer {
        samples,
        thresholds,
        n_log_n,
        tree: Vec::new(),
        contexts: 0,
        allow_weighted: true,
        secondary: Predictor::Weighted,
        use_pixel_values: false,
        limits: TreeLimits::DEFAULT,
    };
    trainer.grow(0, len, 0, 128);
    trainer.tree
}

fn pack_adaptive_runs(residuals: &[u32], populations: &mut [Population], group: &mut Vec<u32>) {
    let mut counts = vec![[0u32; TOKENS]; populations.len()];
    let mut totals = vec![0u32; populations.len()];
    for &packed in residuals {
        let context = (packed >> CONTEXT_SHIFT) as usize;
        counts[context][UINT.token(packed as u16 as usize).0] += 1;
        totals[context] += 1;
    }
    let costs: Vec<[f32; TOKENS]> = counts
        .iter()
        .zip(totals)
        .map(|(counts, total)| {
            std::array::from_fn(|i| (total.max(1) as f32 / counts[i].max(1) as f32).log2())
        })
        .collect();
    let mut emit = |packed: u32| {
        let context = ((packed & !COPY_FLAG) >> CONTEXT_SHIFT) as usize;
        let value = packed as u16;
        if packed & COPY_FLAG == 0 {
            populations[context].literals[usize::from(value)] += 1;
        } else {
            let (symbol, _, width) = hybrid(value);
            populations[context].copies[symbol] += 1;
            populations[context].extra += usize::from(width);
        }
        group.push(packed);
    };
    for run in residual_runs(residuals) {
        let repeats = run.len() - 1;
        let (symbol, _, width) = UINT.token(run[0] as u16 as usize);
        let literal_bits: f32 = run[1..]
            .iter()
            .map(|&packed| costs[(packed >> CONTEXT_SHIFT) as usize][symbol] + f32::from(width))
            .sum();
        let use_copy = repeats >= MIN_COPY
            && literal_bits > ((repeats - MIN_COPY + 1).next_power_of_two().ilog2() + 1) as f32;
        if use_copy {
            emit(run[0]);
            emit(copy_token(run));
        } else {
            for &packed in run {
                emit(packed);
            }
        }
    }
}

fn pack_plans(residuals: &[u32], plans: &mut [(Vec<Population>, Vec<u32>); 2], literal: bool) {
    pack_runs(
        residuals,
        DEFAULT_RUN_FLOOR,
        Some(&mut plans[0].0),
        &mut plans[0].1,
    );
    if literal {
        pack_runs(
            residuals,
            LITERALS_ONLY,
            Some(&mut plans[1].0),
            &mut plans[1].1,
        );
    } else {
        pack_adaptive_runs(residuals, &mut plans[1].0, &mut plans[1].1);
    }
}

pub(crate) fn encode(image: &Image<'_>, palette: &Palette) -> Vec<u8> {
    candidates(image, palette)
        .into_iter()
        .min_by_key(Vec::len)
        .unwrap()
}

pub(crate) fn candidates(image: &Image<'_>, palette: &Palette) -> Vec<Vec<u8>> {
    debug_assert!(image.width <= PALETTE_GROUP && image.height <= PALETTE_GROUP);
    let mut planes = vec![palette
        .indices
        .iter()
        .map(|&n| n as i16)
        .collect::<Vec<_>>()];
    if palette.channels < image.channels {
        planes.push(
            image
                .samples
                .chunks_exact(image.channels)
                .map(|p| i16::from(p[3]))
                .collect(),
        );
    }
    let literal = image.compact_alpha_palette(palette);
    let wide = literal
        && (palette.colors.len() > 64
            || palette.channels < image.channels && palette.colors.len() == 1);
    #[cfg(feature = "parallel")]
    let mut trained: Vec<_> = if planes.len() > 1 {
        use rayon::prelude::*;
        planes
            .par_iter()
            .map(|p| train_plane(p, image.width, image.height, wide))
            .collect()
    } else {
        planes
            .iter()
            .map(|p| train_plane(p, image.width, image.height, wide))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let mut trained: Vec<_> = planes
        .iter()
        .map(|p| train_plane(p, image.width, image.height, wide))
        .collect();
    let count = if trained.iter().any(|t| t[0] != t[1]) {
        2
    } else {
        1
    };
    let candidates: Vec<_> = (0..count)
        .map(|index| {
            let mut trees = vec![vec![Branch::Leaf {
                predictor: Predictor::Gradient,
                context: 0,
            }]];
            trees.extend(trained.iter_mut().map(|t| std::mem::take(&mut t[index])));
            Candidate::new(trees, true)
        })
        .collect();
    encode_candidates(image, palette, &planes, &candidates, literal)
}

#[cfg(test)]
fn requires_weighted(tree: &[Branch]) -> bool {
    tree.iter().any(|node| match node {
        Branch::Leaf { predictor, .. } => matches!(predictor, Predictor::Weighted),
        Branch::Split { property, .. } => PALETTE_PROPERTIES[*property] == 15,
    })
}

#[cfg(test)]
fn residual(tree: &[Branch], properties: &[i16; PROPERTIES.len()], values: [usize; 2]) -> u32 {
    let mut at = 0;
    loop {
        match tree[at] {
            Branch::Split {
                property,
                threshold,
                high,
                low,
            } => {
                at = if properties[property] > threshold {
                    high
                } else {
                    low
                };
            }
            Branch::Leaf { context, predictor } => {
                let value = values[usize::from(matches!(predictor, Predictor::Weighted))];
                return value as u32 | ((context as u32) << CONTEXT_SHIFT);
            }
        }
    }
}

fn scan_candidates(plane: &[i16], width: usize, trees: &[&[Branch]], residuals: &mut [Vec<u32>]) {
    let mut weighted = false;
    let lookups: Vec<_> = trees
        .iter()
        .map(|tree| {
            let mut lookup = vec![Lookup {
                threshold: 0,
                property: LEAF,
                child: 0,
                leaf: 0,
            }];
            weighted |= compile(tree, 0, None, &mut lookup, 0);
            lookup
        })
        .collect();
    for residuals in residuals.iter_mut() {
        residuals.clear();
    }
    let mut visit = |_, _, properties: [i16; PROPERTIES.len()], values: [usize; 2]| {
        for (lookup, residuals) in lookups.iter().zip(residuals.iter_mut()) {
            let mut node = lookup[0];
            while node.property != LEAF {
                let high = properties[node.property as usize] > node.threshold;
                node = lookup[node.child as usize + usize::from(high)];
            }
            let value = values[usize::from(node.leaf & PREDICTOR_MASK == 6)];
            residuals.push(value as u32 | (node.leaf & !PREDICTOR_MASK));
        }
    };
    if weighted {
        visit_plane::<true>(plane, width, (0, 0), &mut visit);
    } else {
        visit_plane::<false>(plane, width, (0, 0), &mut visit);
    }
}

fn encode_candidates(
    image: &Image<'_>,
    palette: &Palette,
    planes: &[Vec<i16>],
    candidates: &[Candidate],
    literal: bool,
) -> Vec<Vec<u8>> {
    // The palette table is meta channel zero; indices and optional alpha follow.
    let mut plans: Vec<[_; 2]> = candidates
        .iter()
        .map(|c| std::array::from_fn(|_| (vec![Population::default(); c.contexts], Vec::new())))
        .collect();
    let table: Vec<_> = palette.residuals().into_iter().map(u32::from).collect();
    for plans in &mut plans {
        pack_plans(&table, plans, literal);
    }
    let mut residuals = vec![Vec::new(); candidates.len()];
    for (index, plane) in planes.iter().enumerate() {
        let trees: Vec<_> = candidates
            .iter()
            .map(|c| c.trees[index + 1].as_slice())
            .collect();
        scan_candidates(plane, image.width, &trees, &mut residuals);
        for (residuals, plans) in residuals.iter().zip(&mut plans) {
            pack_plans(residuals, plans, literal);
        }
    }
    let jobs: Vec<_> = plans
        .into_iter()
        .zip(candidates)
        .flat_map(|(plans, candidate)| {
            let count = if plans[0].1 == plans[1].1 { 1 } else { 2 };
            plans
                .into_iter()
                .take(count)
                .map(move |(populations, group)| (candidate, populations, group))
        })
        .collect();
    ordered_batches(jobs, |(candidate, populations, group)| {
        encode_plan(image, palette, candidate, populations, group)
    })
}

fn encode_plan(
    image: &Image<'_>,
    palette: &Palette,
    candidate: &Candidate,
    populations: Vec<Population>,
    group: Vec<u32>,
) -> Vec<u8> {
    let copies = has_copies(&populations);
    let (histograms, remap) = cluster(populations);
    let mut writer = BitWriter::default();
    writer.put(1, 1);
    writer.put(1, 1);
    let mut map = write_contexts_with(&candidate.trees, &mut writer, |_, p| PALETTE_PROPERTIES[p]);
    for index in &mut map {
        *index = remap[*index];
    }
    config(&mut writer, &map, &histograms, copies);
    crate::write_modular_header(
        &mut writer,
        true,
        Some((palette.colors.len(), palette.channels)),
    );
    encode_group(
        group.into_iter().rev(),
        &histograms,
        &remap,
        &mut writer,
        &mut ans::Encoder::new(),
    );
    image.assemble(PALETTE_GROUP, BitWriter::default(), vec![writer.output])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_lookup_scan_matches_independent_branch_walks() {
        for (width, height) in [(1, 47), (47, 1), (17, 23), (128, 64)] {
            let plane: Vec<_> = (0..width * height)
                .map(|i| ((i * 37 + i / width * 19) % 512) as i16)
                .collect();
            let mut trees = train_plane(&plane, width, height, false).to_vec();
            trees.extend([
                vec![Branch::Leaf {
                    predictor: Predictor::Gradient,
                    context: 7,
                }],
                vec![Branch::Leaf {
                    predictor: Predictor::Weighted,
                    context: 31,
                }],
                vec![
                    Branch::Split {
                        property: 0,
                        threshold: 127,
                        high: 1,
                        low: 2,
                    },
                    Branch::Leaf {
                        predictor: Predictor::Weighted,
                        context: 91,
                    },
                    Branch::Leaf {
                        predictor: Predictor::Gradient,
                        context: 192,
                    },
                ],
            ]);
            let references: Vec<_> = trees.iter().map(Vec::as_slice).collect();
            let mut combined = vec![Vec::new(); trees.len()];
            scan_candidates(&plane, width, &references, &mut combined);
            for (tree, combined) in trees.iter().zip(combined) {
                let mut expected = Vec::new();
                let mut visit =
                    |_, _, properties, values| expected.push(residual(tree, &properties, values));
                if requires_weighted(tree) {
                    visit_plane::<true>(&plane, width, (0, 0), &mut visit);
                } else {
                    visit_plane::<false>(&plane, width, (0, 0), &mut visit);
                }
                assert_eq!(combined, expected);
            }
        }
    }

    #[test]
    fn thin_planes_have_valid_fallback_trees() {
        for (w, h) in [(1, 47), (47, 1), (4, 64), (64, 2)] {
            let plane: Vec<_> = (0..w * h).map(|i| (i % 251) as i16).collect();
            let trees = train_plane(&plane, w, h, false);
            assert!(trees
                .iter()
                .all(|tree| matches!(tree.as_slice(), [Branch::Leaf { .. }])));
        }
    }

    #[test]
    fn adaptive_runs_keep_free_literals_and_decode_bounded_copies() {
        for residuals in [
            vec![0; 70_000],
            (0..70_000)
                .map(|i| {
                    let value = if i < 66_000 { 511 } else { (i * 37) % 512 };
                    value as u32 | ((i % 3) as u32) << CONTEXT_SHIFT
                })
                .collect(),
            vec![511; 4],
        ] {
            let mut populations = vec![Population::default(); 3];
            let mut group = Vec::new();
            pack_adaptive_runs(&residuals, &mut populations, &mut group);
            let mut decoded = Vec::new();
            for &packed in &group {
                if packed & COPY_FLAG == 0 {
                    decoded.push(packed as u16);
                } else {
                    let count = packed as u16 as usize + MIN_COPY;
                    assert!(count <= u16::MAX as usize + MIN_COPY);
                    decoded.resize(decoded.len() + count, *decoded.last().unwrap());
                }
            }
            assert_eq!(
                decoded,
                residuals.iter().map(|&p| p as u16).collect::<Vec<_>>()
            );
            if residuals[0] == 0 {
                assert!(group.iter().all(|&p| p & COPY_FLAG == 0));
            } else {
                assert!(group.iter().any(|&p| p & COPY_FLAG != 0));
            }
            let mut expected = vec![Population::default(); populations.len()];
            for &packed in &group {
                let p = &mut expected[((packed & !COPY_FLAG) >> CONTEXT_SHIFT) as usize];
                if packed & COPY_FLAG == 0 {
                    p.literals[packed as u16 as usize] += 1;
                } else {
                    let (symbol, _, width) = hybrid(packed as u16);
                    p.copies[symbol] += 1;
                    p.extra += width as usize;
                }
            }
            for (actual, expected) in populations.iter().zip(expected) {
                assert_eq!(actual.literals, expected.literals);
                assert_eq!(actual.copies, expected.copies);
                assert_eq!(actual.extra, expected.extra);
            }
        }
    }
}
