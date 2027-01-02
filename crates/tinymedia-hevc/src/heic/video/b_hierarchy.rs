use super::*;

#[derive(Clone, Copy)]
pub(super) struct BHierarchyPolicy {
    pub(super) spacing: usize,
    pub(super) extra_depth: u8,
    pub(super) reference_price: u64,
    pub(super) min_gain_per_mille: u64,
    pub(super) max_span: usize,
    pub(super) min_branch_share_percent: usize,
    pub(super) preserve_quantizers: bool,
    pub(super) preserve_lookahead: bool,
}

impl BHierarchyPolicy {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<BHierarchyPolicy>, || {
            let raw = crate::preset::tuning_var("R155_HIERARCHY").ok()?;
            let mut fields = raw.split(',');
            Some(Self {
                spacing: fields.next()?.parse::<usize>().ok()?.clamp(6, 32),
                extra_depth: fields.next()?.parse::<u8>().ok()?.min(1),
                reference_price: fields.next()?.parse::<u64>().ok()?.clamp(80, 200),
                min_gain_per_mille: fields.next()?.parse::<u64>().ok()?.min(100),
                max_span: fields
                    .next()
                    .and_then(|span| span.parse().ok())
                    .unwrap_or(32),
                min_branch_share_percent: fields
                    .next()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0usize)
                    .min(50),
                preserve_quantizers: fields.next() == Some("same-qp"),
                preserve_lookahead: fields.next() == Some("nominal-lookahead"),
            })
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct AsymmetricBTree {
    pub(super) spans: [usize; 2],
    pub(super) minimum_share: usize,
    pub(super) minimum_gain: u64,
    pub(super) satd_mix: u32,
}

impl AsymmetricBTree {
    pub(super) fn for_span(span: usize) -> Option<Self> {
        let policy = (crate::scoped_once!(Option<AsymmetricBTree>, || {
            let value = crate::preset::tuning_var("R185_B_TREE").ok()?;
            let mut fields = value.split(',');
            let first = fields.next()?.parse().ok()?;
            let last = fields.next()?.parse().ok()?;
            let minimum_share = fields.next()?.parse::<usize>().ok()?.min(50);
            let minimum_gain = fields.next()?.parse::<u64>().ok()?.min(100);
            let satd_mix = fields.next()?.parse::<u32>().ok()?.min(100);
            (fields.next().is_none() && 3 <= first && first <= last && last <= 32)
                .then_some(Self { spans: [first, last], minimum_share, minimum_gain, satd_mix })
        }))?;
        (policy.spans[0]..=policy.spans[1]).contains(&span).then_some(policy)
    }
}

pub(super) struct BHierarchyPlan {
    pub(super) pictures: usize,
    pub(super) splits: Vec<u8>,
    pub(super) nominal_spans: Option<Vec<u8>>,
    pub(super) forward: bool,
    pub(super) flat_branches: [bool; 2],
}

pub(super) fn shallow_b_layout(span: usize) -> Option<([bool; 2], bool)> {
    type Settings = ([usize; 2], [bool; 2], bool);
    let (range, flat, preserve_quantizers) = (crate::scoped_once!(Option<Settings>, || {
        let raw = crate::preset::tuning_var("R238_SHALLOW_B").ok()?;
        let mut fields = raw.split(',');
        let first = fields.next()?.parse().ok()?;
        let last = fields.next()?.parse().ok()?;
        let flat = match fields.next()? {
            "left" => [true, false],
            "right" => [false, true],
            "both" => [true, true],
            _ => return None,
        };
        (3 <= first && first <= last && last <= 32).then_some(([first, last], flat, fields.next() == Some("nominal")))
    }))?;
    (range[0]..=range[1]).contains(&span).then_some((flat, preserve_quantizers))
}

pub(super) fn forward_b_minimum() -> Option<u8> {
    crate::scoped_once!(Option<u8>, || {
        let value = crate::preset::tuning_var("R173_FORWARD_B").ok()?.parse::<u8>().ok()?;
        (3..=32).contains(&value).then_some(value)
    })
}

pub(super) fn forward_b_plan(pictures: usize, fallback: Option<&BHierarchyPlan>) -> BHierarchyPlan {
    let mut splits = vec![0; pictures * pictures];
    let end = pictures - 1;
    for from in 0..end - 1 {
        splits[from * pictures + end] = (from + 1) as u8;
    }
    let nominal_spans = fallback.and_then(|plan| plan.nominal_spans.clone())
        .unwrap_or_else(|| nominal_b_spans(pictures));
    BHierarchyPlan { pictures, splits, nominal_spans: Some(nominal_spans), forward: true, flat_branches: [false; 2] }
}

pub(super) fn nominal_b_spans(pictures: usize) -> Vec<u8> {
    let mut spans = vec![0; pictures];
    let mut pending = vec![(0, pictures - 1)];
    while let Some((from, to)) = pending.pop() {
        if to - from > 1 {
            let middle = from + hierarchy_midpoint(to - from);
            spans[middle] = (to - from) as u8;
            pending.push((from, middle));
            pending.push((middle, to));
        }
    }
    spans
}

pub(super) fn experimental_b_splits(
    pictures: usize, depth: u8, start: u8, preserve_quantizers: bool,
    fallback: Option<&BHierarchyPlan>,
) -> Option<BHierarchyPlan> {
    let requested = (&crate::scoped_once!(Vec<[usize; 3]>, || {
        let Ok(raw) = crate::preset::tuning_var("R161_B_SPLITS") else { return Vec::new(); };
        raw.split(',').map(|entry| {
            let values = entry.split(':').map(|v| v.parse::<usize>().expect("B split position"))
                .collect::<Vec<_>>();
            let [from, middle, to] = values.try_into().expect("B split endpoints and midpoint");
            assert!(from < middle && middle < to && to <= 255);
            [from, middle, to]
        }).collect()
    }));
    let start = usize::from(start);
    let end = start + pictures - 1;
    let targets = requested.iter().copied()
        .filter(|&[lo, _, hi]| lo >= start && hi <= end)
        .map(|positions| positions.map(|p| p - start)).collect::<Vec<_>>();
    if targets.is_empty() {
        return None;
    }
    Some(rebuild_b_tree(pictures, depth, preserve_quantizers, fallback, targets))
}

pub(super) fn rebuild_b_tree(
    pictures: usize, depth: u8, preserve_quantizers: bool, fallback: Option<&BHierarchyPlan>,
    mut targets: Vec<[usize; 3]>,
) -> BHierarchyPlan {
    let mut splits = vec![0; pictures * pictures];
    let mut pending = vec![(0, pictures - 1, depth)];
    while let Some((from, to, remaining)) = pending.pop() {
        let span = to - from;
        if span <= 1 {
            continue;
        }
        assert!(remaining > 0, "B split exceeds the decoder buffer depth");
        let limit = 1usize << (remaining - 1);
        let low = (from + 1).max(to.saturating_sub(limit));
        let high = (to - 1).min(from + limit);
        let slot = from * pictures + to;
        let middle = if let Some(index) = targets.iter().position(|target| target[0] == from && target[2] == to) {
            let [_, middle, _] = targets.swap_remove(index);
            assert!((low..=high).contains(&middle), "requested B split violates the decoder buffer depth");
            middle
        } else {
            fallback.map(|plan| usize::from(plan.splits[slot])).filter(|split| (low..=high).contains(split))
                .unwrap_or_else(|| (from + hierarchy_midpoint(span)).clamp(low, high))
        };
        splits[slot] = middle as u8;
        pending.push((from, middle, remaining - 1));
        pending.push((middle, to, remaining - 1));
    }
    assert!(targets.is_empty(), "requested B split is unreachable from the chosen root");
    BHierarchyPlan { pictures, splits,
        nominal_spans: preserve_quantizers.then(|| nominal_b_spans(pictures)), forward: false, flat_branches: [false; 2] }
}

pub(super) fn selected_b_midpoint(from: usize, to: usize, plan: Option<&BHierarchyPlan>) -> usize {
    plan.map_or_else(
        || hierarchy_midpoint(to - from),
        |p| usize::from(p.splits[from * p.pictures + to]) - from,
    )
}

pub(super) fn final_decoded_b_leaf(mut from: usize, mut to: usize, plan: Option<&BHierarchyPlan>) -> Option<usize> {
    if to - from < 2 {
        return None;
    }
    while to - from > 2 {
        let middle = from + selected_b_midpoint(from, to, plan);
        if to - middle > 1 {
            from = middle;
        } else {
            to = middle;
        }
    }
    Some(from + 1)
}

pub(super) fn trailing_b_reference(mut from: usize, to: usize, plan: Option<&BHierarchyPlan>) -> Option<usize> {
    while to - from > 2 {
        let midpoint = from + selected_b_midpoint(from, to, plan);
        if to - midpoint <= 2 {
            // The remaining right interval has at most one leaf. That
            // leaf keeps this midpoint, or the left interval keeps it
            // as its final future reference when the right is empty.
            return Some(midpoint);
        }
        from = midpoint;
    }
    None
}

#[derive(Clone, Copy, Default)]
pub(super) struct HierarchyTrial {
    pub(super) score: u64,
    pub(super) split: usize,
}

pub(super) struct HierarchySearch<F> {
    pub(super) pictures: usize,
    pub(super) minimum_share: usize,
    pub(super) trials: Vec<HierarchyTrial>,
    pub(super) prices: Vec<Option<u64>>,
    pub(super) price: F,
}

impl<F: FnMut(usize, usize, usize) -> u64> HierarchySearch<F> {
    pub(super) fn trial_index(&self, depth: u8, from: usize, to: usize) -> usize {
        (usize::from(depth) * self.pictures + from) * self.pictures + to
    }

    pub(super) fn midpoint_cost(&mut self, from: usize, middle: usize, to: usize) -> u64 {
        let index = (from * self.pictures + to) * self.pictures + middle;
        *self.prices[index].get_or_insert_with(|| (self.price)(from, middle, to))
    }

    pub(super) fn nominal_cost(&mut self, from: usize, to: usize) -> u64 {
        if to - from <= 1 {
            return 0;
        }
        let middle = from + hierarchy_midpoint(to - from);
        self.midpoint_cost(from, middle, to)
            + self.nominal_cost(from, middle) + self.nominal_cost(middle, to)
    }

    pub(super) fn solve(&mut self, depth: u8, from: usize, to: usize) -> HierarchyTrial {
        let span = to - from;
        if span <= 1 {
            return HierarchyTrial::default();
        }
        let index = self.trial_index(depth, from, to);
        if self.trials[index].split != 0 {
            return self.trials[index];
        }
        let bound = 1usize << (depth - 1);
        let minimum = (span * self.minimum_share / 100).max(1);
        let low = (from + minimum).max(to.saturating_sub(bound));
        let high = (to - minimum).min(from + bound);
        let median = from + hierarchy_midpoint(span);
        let winner = (low..=high).map(|middle| HierarchyTrial {
            score: self.midpoint_cost(from, middle, to)
                + self.solve(depth - 1, from, middle).score
                + self.solve(depth - 1, middle, to).score,
            split: middle,
        }).min_by_key(|trial| (trial.score, trial.split.abs_diff(median))).unwrap();
        self.trials[index] = winner;
        winner
    }
}

pub(super) fn plan_b_hierarchy(
    pictures: usize,
    depth: u8,
    min_gain: u64,
    min_branch_share_percent: usize,
    price: impl FnMut(usize, usize, usize) -> u64,
) -> Option<(BHierarchyPlan, [u64; 2])> {
    if pictures < 3 || depth == 0 || pictures - 1 > 1usize << depth {
        return None;
    }
    let mut search = HierarchySearch {
        pictures, minimum_share: min_branch_share_percent,
        trials: vec![HierarchyTrial::default(); (usize::from(depth) + 1) * pictures * pictures],
        prices: vec![None; pictures.pow(3)], price,
    };
    let base = search.nominal_cost(0, pictures - 1);
    let best = search.solve(depth, 0, pictures - 1);
    if crate::preset::tuning_var_os("R161_HIERARCHY_STATS").is_some() {
        let evaluated = search.prices.iter().filter(|p| p.is_some()).count();
        eprintln!("R161_HIERARCHY\t{}\t{depth}\t{evaluated}", pictures - 1);
    }
    if best.score * 1000 >= base * (1000 - min_gain) {
        return None;
    }
    let mut splits = vec![0; pictures * pictures];
    let mut pending = vec![(depth, 0, pictures - 1)];
    while let Some((d, from, to)) = pending.pop() {
        if to - from <= 1 {
            continue;
        }
        let split = search.trials[search.trial_index(d, from, to)].split;
        splits[from * pictures + to] = split as u8;
        pending.push((d - 1, from, split));
        pending.push((d - 1, split, to));
    }
    Some((
        BHierarchyPlan {
            pictures,
            splits,
            nominal_spans: None,
            forward: false,
            flat_branches: [false; 2],
        },
        [base, best.score],
    ))
}

#[derive(Clone, Copy)]
pub(super) struct ProxyMatchCost {
    pub(super) prediction: [u8; 16],
    pub(super) score: u32,
    pub(super) motion_price: u32,
    pub(super) vector: [i32; 2],
}

pub(super) struct HierarchyLookahead<'a> {
    pub(super) pictures: &'a [ProxyPicture],
    pub(super) coordinates: Vec<[i32; 2]>,
    pub(super) patches: Vec<Vec<[u8; 16]>>,
    pub(super) matches: Vec<Option<Vec<ProxyMatchCost>>>,
}

impl<'a> HierarchyLookahead<'a> {
    pub(super) fn new(pictures: &'a [ProxyPicture], spacing: usize) -> Self {
        let width = pictures[0].width.saturating_sub(PROXY_SIDE);
        let height = pictures[0].height.saturating_sub(PROXY_SIDE);
        let spacing = spacing.max(width.max(height).div_ceil(28));
        let coordinates = (0..=height)
            .step_by(spacing)
            .flat_map(|y| {
                (0..=width).step_by(spacing).map(move |x| {
                    [
                        (x + spacing / 2).min(width) as i32,
                        (y + spacing / 2).min(height) as i32,
                    ]
                })
            })
            .collect::<Vec<_>>();
        let patches = pictures
            .iter()
            .map(|p| coordinates.iter().map(|&[x, y]| p.block(x, y)).collect())
            .collect();
        Self { pictures, coordinates, patches, matches: vec![None; pictures.len().pow(2)] }
    }

    pub(super) fn prepare(&mut self, current: usize, reference: usize) -> usize {
        let slot = current * self.pictures.len() + reference;
        let picture = &self.pictures[reference];
        self.matches[slot].get_or_insert_with(|| {
            self.coordinates
                .iter()
                .zip(&self.patches[current])
                .map(|(&[x, y], source)| {
                    let probe = proxy_match(picture, source, [x, y], current.abs_diff(reference), reference);
                    let pixels = picture.block(x + probe.vector[0], y + probe.vector[1]);
                    ProxyMatchCost {
                        prediction: pixels,
                        score: probe.score,
                        motion_price: probe.score - probe.error,
                        vector: probe.vector,
                    }
                })
                .collect()
        });
        slot
    }

    pub(super) fn bidirectional(&mut self, from: usize, current: usize, to: usize, weight: u64) -> u64 {
        self.bidirectional_cost(from, current, to, weight, 0)
    }

    pub(super) fn bidirectional_cost(&mut self, from: usize, current: usize, to: usize, weight: u64, satd_mix: u32) -> u64 {
        let left = self.prepare(current, from);
        let right = self.prepare(current, to);
        let first = self.matches[left].as_ref().unwrap();
        let second = self.matches[right].as_ref().unwrap();
        let total = self.patches[current]
            .iter()
            .zip(first)
            .zip(second)
            .map(|((source, a), b)| {
                let merged = average_proxy_blocks(a.prediction, b.prediction);
                let [rate_a, rate_b] = [a.motion_price, b.motion_price];
                if satd_mix == 0 {
                    let bi = proxy_sad(source, merged) + rate_a + rate_b + 2;
                    return u64::from(a.score.min(b.score).min(bi) + 4);
                }
                let residual_cost = |reference: [u8; 16]| {
                    let rows = std::array::from_fn(|y| std::array::from_fn(|x| {
                        let i = y * 4 + x;
                        i32::from(source[i]) - i32::from(reference[i])
                    }));
                    let spectral = adaptive::satd4_local(rows);
                    (proxy_sad(source, reference) * (100 - satd_mix) + spectral * satd_mix + 50) / 100
                };
                let left = residual_cost(a.prediction) + rate_a;
                let right = residual_cost(b.prediction) + rate_b;
                let bi = residual_cost(merged) + rate_a + rate_b + 2;
                u64::from(left.min(right).min(bi) + 4)
            })
            .sum::<u64>();
        if to - from > 2 {
            total * weight / 100
        } else {
            total
        }
    }
}

pub(super) fn score_b_plan(
    from: usize, to: usize, plan: Option<&BHierarchyPlan>,
    price: &mut impl FnMut(usize, usize, usize) -> u64,
) -> u64 {
    if to - from <= 1 {
        return 0;
    }
    let mid = from + selected_b_midpoint(from, to, plan);
    price(from, mid, to)
        + score_b_plan(from, mid, plan, price)
        + score_b_plan(mid, to, plan, price)
}

pub(super) fn choose_b_root(
    pictures: usize, depth: u8, ordinary: BHierarchyPolicy, model: AsymmetricBTree,
    fallback: Option<&BHierarchyPlan>, costs: &mut HierarchyLookahead<'_>, start: u8,
) -> Option<(BHierarchyPlan, [u64; 2])> {
    let end = pictures - 1;
    if depth == 0 || end > 1usize << depth {
        return None;
    }
    let original = selected_b_midpoint(0, end, fallback);
    let minimum = (end * model.minimum_share / 100).max(1);
    let bound = 1usize << (depth - 1);
    let low = minimum.max(end.saturating_sub(bound));
    let high = (end - minimum).min(bound);
    let weight = ordinary.reference_price;
    let mut price = |from, mid, to| costs.bidirectional_cost(from, mid, to, weight, model.satd_mix);
    let base = score_b_plan(0, end, fallback, &mut price);
    let trace = crate::preset::tuning_var_os("R155_HIERARCHY_TRACE").is_some();
    let winner = (low..=high).filter(|&mid| mid != original).map(|mid| {
        let candidate = rebuild_b_tree(
            pictures, depth, ordinary.preserve_quantizers, fallback, vec![[0, mid, end]],
        );
        let cost = score_b_plan(0, end, Some(&candidate), &mut price);
        if trace {
            eprintln!("R185_ROOT\t{start}\t{end}\t{mid}\t{base}\t{cost}");
        }
        (cost, mid, candidate)
    }).min_by_key(|&(cost, mid, _)| (cost, mid.abs_diff(original)))?;
    (winner.0 * 1000 < base * (1000 - model.minimum_gain)).then_some((winner.2, [base, winner.0]))
}

pub(super) fn estimate_b_hierarchy(
    images: &[ProxyPicture],
    policy: BHierarchyPolicy,
    depth: u8,
    start: u8,
    spectral: Option<(&SpectralHierarchyCost, &[[ProxyPicture; 2]])>,
) -> Option<BHierarchyPlan> {
    let n = images.len();
    if n - 1 == 1usize << depth {
        return None;
    }
    let mut costs = HierarchyLookahead::new(images, policy.spacing);
    let price = |from, current, to| costs.bidirectional(from, current, to, policy.reference_price);
    let baseline = plan_b_hierarchy(n, depth, policy.min_gain_per_mille, policy.min_branch_share_percent, price);
    let mut selected = AsymmetricBTree::for_span(n - 1)
        .and_then(|model| choose_b_root(n, depth, policy, model, baseline.as_ref().map(|(plan, _)| plan), &mut costs, start))
        .or(baseline);
    if let Some((model, chroma)) = spectral {
        let mut price = |from, mid, to| costs.spectral_cost(from, mid, to, policy.reference_price, model, chroma);
        let old = score_b_plan(0, n - 1, selected.as_ref().map(|(plan, _)| plan), &mut price);
        if let Some((plan, [_, score])) = plan_b_hierarchy(n, depth, 0, policy.min_branch_share_percent, price)
            && score * 1000 < old * (1000 - policy.min_gain_per_mille)
        {
            selected = Some((plan, [old, score]));
        }
    }
    if crate::preset::tuning_var_os("R155_HIERARCHY_TRACE").is_some() {
        let nodes = selected.as_ref().map(|(plan, cost)| {
            let splits = plan
                .splits
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0)
                .map(|(i, &mid)| [i / n, usize::from(mid), i % n])
                .collect::<Vec<_>>();
            (cost, splits)
        });
        eprintln!("R155_HIERARCHY\t{start}\t{}\t{nodes:?}", n - 1);
    }
    selected.map(|(mut plan, _)| {
        if policy.preserve_quantizers {
            plan.nominal_spans = Some(nominal_b_spans(n));
        }
        plan
    })
}


pub(super) fn experimental_b_qp(poc: u8) -> i8 {
    (&crate::scoped_once!(Vec<(u8, i8)>, || {
        let Ok(raw) = crate::preset::tuning_var("R161_B_QP") else { return Vec::new(); };
        raw.split(',').map(|entry| {
            let (poc, delta) = entry.split_once(':').expect("B picture and QP offset");
            (poc.parse().expect("B position"),
             delta.parse::<i8>().expect("B QP delta").clamp(-4, 4))
        }).collect()
    })).iter().find_map(|&(position, delta)| (position == poc).then_some(delta)).unwrap_or(0)
}

#[cfg(test)]
#[test]
fn hierarchy_minimizes_the_branch_cost_under_the_reference_depth() {
    let price = |from: usize, mid: usize, to: usize| {
        if [from, mid, to] == [0, 1, 4] { 1 } else { 10 }
    };
    assert!(plan_b_hierarchy(5, 2, 0, 0, price).is_none());
    assert!(plan_b_hierarchy(5, 3, 0, 50, price).is_none());
    let (plan, scores) = plan_b_hierarchy(5, 3, 0, 0, price).unwrap();
    assert_eq!(scores, [30, 21]);
    assert_eq!(selected_b_midpoint(0, 4, Some(&plan)), 1);
    assert_eq!(selected_b_midpoint(1, 4, Some(&plan)), 1);
}

#[cfg(test)]
#[test]
fn hierarchy_costs_are_computed_once_and_unreachable_splits_are_skipped() {
    let mut called = std::collections::HashSet::new();
    let result = plan_b_hierarchy(14, 5, 0, 43, |left, middle, right| {
        assert!(called.insert([left, middle, right]));
        if [left, middle, right] == [0, 1, 13] {
            panic!("root split cannot meet the minimum branch share");
        }
        100
    });
    assert!(result.is_none());
    assert!(called.len() < 100);
}
