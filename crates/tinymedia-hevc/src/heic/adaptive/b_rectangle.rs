use super::*;

#[derive(Clone, Copy)]
pub(super) struct BRectanglePolicy {
    pub(super) roles: u8,
    pub(super) maximum_span: u32,
    pub(super) loss_milli: i64,
    pub(super) structure: i64,
    pub(super) minimum_bits: i64,
    pub(super) radius: i16,
    pub(super) residual: bool,
    pub(super) trace: bool,
    pub(super) asymmetric_finalists: usize,
    pub(super) intra_area: usize,
    pub(super) whole_transform: bool,
}

impl BRectanglePolicy {
    #[cfg(r291_intra_rectangles)]
    pub(super) fn for_intra(poc: u8, bidirectional: bool) -> Option<Self> {
        static POLICIES: [OnceLock<Option<(BRectanglePolicy, Vec<u8>)>>; 2] = [const { OnceLock::new() }; 2];
        let (policy, pictures) = POLICIES[usize::from(bidirectional)].get_or_init(|| {
            if split_settings().inter_depth() == 0 { return None; }
            let value = crate::preset::tuning_var(if bidirectional { "R291_INTRA_RECT" } else { "R299_P_INTRA_RECT" }).ok()?;
            let (scope, limits) = value.split_once(';')?;
            let pictures = if scope == "*" { Vec::new() }
                else { scope.split(',').map(str::parse).collect::<Result<_, _>>().ok()? };
            let mut fields = limits.split(',');
            let mut number = |lo, hi| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(lo, hi));
            Some((Self {
                roles: 2, maximum_span: number(2, 32)? as u32, loss_milli: number(0, 4000)?,
                structure: number(0, 4000)?, minimum_bits: number(1, 512)?,
                radius: number(0, 32)? as i16, asymmetric_finalists: number(1, 6)? as usize,
                intra_area: (CTU * CTU * number(1, 100)? as usize).div_ceil(100),
                residual: true,
                trace: crate::preset::tuning_var_os(if bidirectional { "R291_INTRA_RECT_TRACE" } else { "R299_P_INTRA_RECT_TRACE" }).is_some(),
                whole_transform: !bidirectional || crate::preset::tuning_var_os("R291_RECTANGLE_WHOLE").is_some(),
            }, pictures))
        }).as_ref()?;
        (pictures.is_empty() || pictures.contains(&poc)).then_some(*policy)
    }

    pub(super) fn for_p(poc: u8) -> Option<Self> {
        let (policy, pictures) = crate::scoped_once!(Option<(BRectanglePolicy, Vec<u8>)>, || {
            if split_settings().inter_depth() == 0 {
                return None;
            }
            let raw = crate::preset::tuning_var("R273_P_RECT").ok()?;
            let mut policy = Self::parse(&raw, true)?;
            policy.trace = crate::preset::tuning_var_os("R273_P_RECT_TRACE").is_some();
            let pictures = crate::preset::tuning_var("R273_P_RECT_PICTURES").ok().map_or_else(Vec::new, |values| {
                values.split(',').map(|value| value.parse().expect("P rectangle picture number")).collect()
            });
            Some((policy, pictures))
        })?;
        (policy.roles & 2 != 0 && (pictures.is_empty() || pictures.contains(&poc))).then_some(policy)
    }

    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        if let Some((policy, pictures)) = (&crate::scoped_once!(Option<(BRectanglePolicy, Vec<u8>)>, || {
            if split_settings().inter_depth() == 0 {
                return None;
            }
            let value = crate::preset::tuning_var("R269_AMP").ok()?;
            let (ordinary, finalists) = value.rsplit_once(',')?;
            let mut policy = Self::parse(ordinary, true)?;
            policy.asymmetric_finalists = finalists.parse::<usize>().ok()?.clamp(1, 4);
            let pictures = crate::preset::tuning_var("R269_AMP_PICTURES").ok().map_or_else(Vec::new, |values| {
                values.split(',').map(|value| value.parse().expect("AMP picture number")).collect()
            });
            Some((policy, pictures))
        })).as_ref().filter(|(policy, pictures)| policy.roles & role != 0 && (pictures.is_empty() || pictures.contains(&poc))) {
            return Some(*policy);
        }
        if role == 8 && let Some(policy) = (&crate::scoped_once!([Option<BRectanglePolicy>; 256], || {
            let mut pictures = [None; 256];
            if let Ok(input) = crate::preset::tuning_var("R260_B_RECT_PICTURES") {
                for entry in input.split(';').filter(|entry| !entry.is_empty()) {
                    let (picture, policy) = entry.split_once('=').expect("rectangle picture and policy");
                    let picture = picture.parse::<u8>().expect("rectangle picture number");
                    pictures[usize::from(picture)] = Self::parse(policy, split_settings().inter_depth() != 0);
                }
            }
            pictures
        }))[usize::from(poc)]
        {
            return Some(policy);
        }
        (&crate::scoped_once!(Option<BRectanglePolicy>, || {
            let candidate = crate::preset::tuning_var("R260_B_RECT_RESIDUAL").ok();
            let residual = candidate.is_some() && split_settings().inter_depth() != 0;
            let raw = candidate.or_else(|| crate::preset::tuning_var("R248_B_RECTANGLES").ok())?;
            Self::parse(&raw, residual)
        })).filter(|policy| policy.roles & role != 0)
    }

    pub(super) fn parse(raw: &str, residual: bool) -> Option<Self> {
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & if residual { 14 } else { 12 };
        let maximum_span = fields.next()?.parse::<u32>().ok()?.clamp(2, 32);
        let mut number = |min, max| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(min, max));
        Some(Self {
            roles,
            maximum_span,
            loss_milli: number(0, 4000)?,
            structure: number(0, 4000)?,
            minimum_bits: number(1, 512)?,
            radius: number(0, 8)? as i16,
            residual,
            trace: crate::preset::tuning_var_os("R248_B_RECT_TRACE").is_some(),
            asymmetric_finalists: 0,
            intra_area: 0,
            whole_transform: false,
        })
    }
}

pub(super) fn rectangle_intra_area(tree: &Tree, side: usize) -> usize {
    match tree {
        Tree::Leaf(_) => side * side,
        Tree::Split(children) => children.iter().flatten().map(|child| rectangle_intra_area(child, side / 2)).sum(),
        _ => 0,
    }
}

pub(super) fn rectangle_squares([x, y]: [usize; 2], horizontal: bool) -> [[usize; 2]; 2] {
    let half = CTU / 2;
    [[x, y], if horizontal { [x + half, y] } else { [x, y + half] }]
}

pub(super) struct RectangleIncumbent {
    pub(super) motions: [BMotion; 4],
    pub(super) errors: [i64; 3],
    pub(super) luma: [u8; CTU * CTU],
}

pub(super) struct RectangleGroupRate<'a> {
    pub(super) targets: QpGroups<u8>,
    pub(super) local_qp: u8,
    pub(super) last_qp: u8,
    pub(super) wide: Option<&'a WideQuantizers>,
}

impl RectangleIncumbent {
    pub(super) fn from_tree(tree: &Tree, allow_split: bool, bidirectional: bool) -> Option<Self> {
        let motion = |unit: &TemporalUnit| {
            if bidirectional {
                unit.b_motion()
            } else {
                BMotion::from_past(PastMotion { vector: unit.vector, older: unit.older })
            }
        };
        if let Tree::Temporal(unit) = tree {
            return unit.coded().then(|| Self {
                motions: [motion(unit); 4],
                errors: unit.errors,
                luma: unit.samples[0].as_slice().try_into().expect("full CU samples"),
            });
        }
        let Tree::Split(children) = tree else { return None; };
        if !allow_split {
            return None;
        }
        let mut out = Self {
            motions: [BMotion::COLOCATED; 4], errors: [0; 3], luma: [0; CTU * CTU],
        };
        let half = CTU / 2;
        for (i, ((dx, dy), child)) in CHILDREN.into_iter().zip(children).enumerate() {
            let Tree::Temporal(unit) = child.as_deref()? else { return None; };
            out.motions[i] = motion(unit);
            for (error, part) in out.errors.iter_mut().zip(unit.errors) {
                *error += part;
            }
            for (row, pixels) in unit.samples[0].chunks_exact(half).enumerate() {
                let offset = (dy * half + row) * CTU + dx * half;
                out.luma[offset..offset + half].copy_from_slice(pixels);
            }
        }
        Some(out)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn intra_rectangle_incumbent(&self, [x, y]: [usize; 2]) -> Option<RectangleIncumbent> {
        let merges = if self.bidirectional {
            self.b_spatial_merge([x, y], CTU).map_or([BMotion::COLOCATED; 2], |m| [m[0], m[1]])
        } else {
            let [first, second, ..] = self.past_merges([x, y], CTU);
            [first, second].map(BMotion::from_past)
        };
        let motions = std::array::from_fn(|index| {
            let (dx, dy) = CHILDREN[index];
            let position = self.index(x + dx * (CTU / 2), y + dy * (CTU / 2));
            let motion = if self.bidirectional {
                self.b_spatial.get(position).copied().flatten()
            } else {
                self.p_spatial.get(position).copied().flatten().map(|pair| BMotion::from_past(pair[0]))
            };
            motion.unwrap_or(merges[index % 2])
        });
        let mut incumbent = RectangleIncumbent { motions, errors: [0; 3], luma: [0; CTU * CTU] };
        for (component, plane) in self.planes.iter().enumerate() {
            let shift = usize::from(component != 0);
            let side = CTU >> shift;
            let [left, top] = [x >> shift, y >> shift];
            for row in 0..side {
                let start = (top + row) * plane.stride + left;
                for (column, &sample) in plane.reconstructed[start..start + side].iter().enumerate() {
                    let byte = u8::try_from(sample).ok()?;
                    if component == 0 { incumbent.luma[row * side + column] = byte; }
                    let error = plane.original(left + column, top + row) - i32::from(byte);
                    incumbent.errors[component] += i64::from(error * error);
                }
            }
        }
        Some(incumbent)
    }

    pub(super) fn refit_inter_rectangles(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, groups: Option<RectangleGroupRate<'_>>,
        policy: BRectanglePolicy, poc: u8,
    ) {
        let [x, y] = xy;
        let span = if let Some([[past, _], [future, _]]) = self.bi_distance {
            if past <= 0 || future == 0 || future > 0 && !policy.residual || self.b_weight != 8 {
                return;
            }
            if future > 0 { past.max(future) as u32 } else { past.abs_diff(future) }
        } else if self.p_distances[0] > 0 {
            self.p_distances[0] as u32
        } else {
            return;
        };
        if span > policy.maximum_span
            || x + CTU > self.planes[0].width || y + CTU > self.planes[0].height {
            return;
        }
        let count = |tree: &mut Tree| {
            if let Some(groups) = &groups {
                let mut snapshot = contexts.snapshot_inter_tree(xy, CTU);
                let mut counter = Cabac::counter(range);
                let mut last = groups.last_qp;
                let mut wide = groups.wide.map(|map| WideQuantizers(map.0));
                snapshot.quantized_ctu(
                    &mut counter, self, tree, xy, groups.targets, groups.local_qp, &mut last, None, wide.as_mut(),
                );
                counter.rounded_bits(range)
            } else {
                contexts.count_inter_tree(range, self, xy, CTU, tree, delta)
            }
        };
        if policy.intra_area != 0 && rectangle_intra_area(tree, CTU) < policy.intra_area { return; }
        let classic = (policy.intra_area == 0).then(|| {
            RectangleIncumbent::from_tree(tree, policy.residual, self.bidirectional)
        }).flatten();
        if classic.is_none() && policy.intra_area == 0 { return; }
        let before = count(tree);
        if before < policy.minimum_bits + 8 {
            return;
        }
        let Some(old) = classic.or_else(|| self.intra_rectangle_incumbent(xy)) else { return; };
        let allowance = (CTU * CTU) as i64 * policy.loss_milli / 1000;
        let limits = [old.errors[0] + allowance, old.errors[1] + allowance / 4, old.errors[2] + allowance / 4];
        let mut best = None;
        let mut best_cost = i64::MAX;
        let mut asymmetric = Vec::new();
        let mut symmetric = [None; 2];
        if policy.asymmetric_finalists > 0 {
            asymmetric = self.find_ranked_rectangles(xy, &old, q, policy);
        } else {
            symmetric = [true, false].map(|horizontal| {
                let mut rectangles = BRectangles {
                    horizontal, split: RectangleSplit::Equal, motion: [old.motions[0]; 2],
                };
                let origins = rectangles.areas(xy, CTU).map(|(origin, _)| origin);
                let indices = if horizontal { [[0, 1], [2, 3]] } else { [[0, 2], [1, 3]] };
                rectangles.motion = std::array::from_fn(|i| {
                    let [first, second] = indices[i].map(|child| old.motions[child]);
                    self.search_rectangle_motion(
                        rectangle_squares(origins[i], horizontal), first,
                        (first != second).then_some(second), q, policy.radius,
                    )
                });
                Some(rectangles)
            });
        }
        for rectangles in symmetric.into_iter().flatten().chain(asymmetric) {
            if rectangles.motion[0] == rectangles.motion[1] {
                continue;
            }
            let split = self.render_rectangles(xy, rectangles, policy.residual.then_some(q), limits);
            let whole = policy.whole_transform.then(|| self.render_whole_rectangle(xy, rectangles, q, limits)).flatten();
            for trial in [split, whole].into_iter().flatten() {
                let loss = std::array::from_fn::<_, 3, _>(|i| trial.errors[i] - old.errors[i]);
                let [sum, peak] = luma_structure_loss(&self.planes[0].source_block::<CTU>(x, y),
                    &old.luma, &trial.samples[0]);
                if sum > policy.structure * (CTU as i64 / 8).pow(2) || peak > 3 * policy.structure {
                    continue;
                }
                let mut candidate = Tree::Temporal(Box::new(trial));
                let bits = count(&mut candidate);
                let extra_error = 2 * loss[0] + loss[1] + loss[2];
                if before - bits < policy.minimum_bits || extra_error >= (before - bits) * q.lambda {
                    continue;
                }
                let cost = bits * q.lambda + extra_error;
                if cost < best_cost {
                    best_cost = cost;
                    best = Some((candidate, rectangles, bits, loss));
                }
            }
        }
        if let Some((candidate, rectangles, bits, loss)) = best {
            let Tree::Temporal(unit) = &candidate else { unreachable!() };
            if policy.trace {
                let label = if policy.intra_area != 0 {
                    if self.bidirectional { "R291_INTRA_RECT" } else { "R299_P_INTRA_RECT" }
                }
                    else if self.bidirectional { "R248_B_RECT" } else { "R273_P_RECT" };
                eprintln!("{label}\t{poc}\t{x}\t{y}\t{}\t{before}\t{bits}\t{loss:?}",
                    u8::from(rectangles.horizontal));
                if policy.asymmetric_finalists != 0 {
                    let size = rectangles.areas(xy, CTU)[0].1;
                    eprintln!("R269_AMP\t{poc}\t{x}\t{y}\t{}\t{}\t{before}\t{bits}", size[0], size[1]);
                }
                if policy.whole_transform && unit.coded() && unit.transform.is_none() {
                    eprintln!("R291_RECTANGLE_WHOLE\t{poc}\t{x}\t{y}\t{before}\t{bits}");
                }
            }
            self.write_inter_neighbours(xy, CTU, Some(unit));
            if !matches!(tree, Tree::Temporal(_)) {
                self.mark(x, y, CTU, [1; 4], 0);
            }
            if !self.b_spatial.is_empty() {
                for (([x, y], [width, height]), motion) in rectangles.areas(xy, CTU).into_iter().zip(rectangles.motion) {
                    for row in (y..y + height).step_by(MIN_CU) {
                        let at = self.index(x, row);
                        self.b_spatial[at..at + width / MIN_CU].fill(Some(motion));
                    }
                }
            }
            if !self.bidirectional && !self.p_spatial.is_empty() {
                for (([x, y], [width, height]), motion) in rectangles.areas(xy, CTU).into_iter().zip(rectangles.motion) {
                    let past = motion.as_past();
                    for row in (y..y + height).step_by(MIN_CU) {
                        let at = self.index(x, row);
                        self.p_spatial[at..at + width / MIN_CU].fill(Some([past; 2]));
                    }
                }
            }
            *tree = candidate;
        }
    }

    pub(super) fn find_ranked_rectangles(
        &self, xy: [usize; 2], incumbent: &RectangleIncumbent,
        q: Quantization, policy: BRectanglePolicy,
    ) -> Vec<BRectangles> {
        let mut choices = Vec::with_capacity(6);
        for horizontal in [true, false] {
            for split in [RectangleSplit::Equal, RectangleSplit::SmallFirst, RectangleSplit::SmallLast] {
                let equal = matches!(split, RectangleSplit::Equal);
                if equal && policy.intra_area == 0 { continue; }
                if !equal && !self.bidirectional { continue; }
                if !equal && policy.intra_area != 0 && !asymmetric_partitions() { continue; }
                let mut rectangles = BRectangles { horizontal, split, motion: [incumbent.motions[0]; 2] };
                let [a, b] = rectangles.areas(xy, CTU).map(|(origin, size)| {
                    self.rank_rectangle_motion(xy, origin, size, incumbent.motions, q, policy.radius)
                });
                if let (Some((a, first)), Some((b, second))) = (a, b)
                    && first != second
                {
                    rectangles.motion = [first, second];
                    choices.push((a + b, rectangles));
                }
            }
        }
        choices.sort_by_key(|&(score, _)| score);
        choices.into_iter().take(policy.asymmetric_finalists).map(|(_, rectangles)| rectangles).collect()
    }

    pub(super) fn rank_rectangle_motion(
        &self, [x, y]: [usize; 2], origin: [usize; 2], [width, height]: [usize; 2],
        seeds: [BMotion; 4], q: Quantization, radius: i16,
    ) -> Option<(i64, BMotion)> {
        const TILE: usize = CTU / 4;
        const STRIDE: usize = TILE / 2;
        let plane = &self.planes[0];
        let mut samples = Vec::with_capacity(width * height / (TILE * TILE));
        for dy in (0..height).step_by(TILE) {
            for dx in (0..width).step_by(TILE) {
                let tile = [origin[0] + dx, origin[1] + dy];
                let pixels: [[i32; 2]; 2] = std::array::from_fn(|r| std::array::from_fn(|c| {
                    plane.original(tile[0] + c * STRIDE + STRIDE / 2, tile[1] + r * STRIDE + STRIDE / 2)
                }));
                samples.push((tile, pixels));
            }
        }
        let index = 2 * ((origin[1] - y) / (CTU / 2)) + (origin[0] - x) / (CTU / 2);
        let base = seeds[index];
        let score = |motion: BMotion| -> Option<i64> {
            let references = if let Some(primary) = self.bi {
                self.selected_b_references(primary, motion.indices)
            } else {
                let reference = if motion.as_past().older { self.older_reference? } else { self.reference? };
                [reference; 2]
            };
            let mut error = 0;
            for &(tile, source) in &samples {
                let filters = motion.vectors.map(|vector| self.reference_filter(tile, TILE, vector, false));
                if (0..2).any(|i| motion.uses(i) && filters[i].is_none()) {
                    return None;
                }
                let prediction = predict_b_samples::<2>(|i| {
                    filters[i].unwrap().predict_sparse_internal::<2>(self.motion_reference(references[i]).luma(), plane.stride, STRIDE)
                }, motion.lists, 8);
                error += source.iter().flatten().zip(prediction.iter().flatten())
                    .map(|(a, b)| i64::from((a - b).pow(2))).sum::<i64>();
            }
            Some(error + b_vector_bits(motion, Some(base)) * q.lambda / 48)
        };
        let mut best = (i64::MAX, base);
        let mut tested = Vec::with_capacity(24);
        let mut offer = |best: &mut (i64, BMotion), motion| {
            if tested.contains(&motion) {
                return;
            }
            tested.push(motion);
            if let Some(cost) = score(motion).filter(|&cost| cost < best.0) {
                *best = (cost, motion);
            }
        };
        offer(&mut best, base);
        for motion in seeds {
            offer(&mut best, motion);
        }
        if let Some(motions) = self.b_spatial_merge(origin, TILE) {
            for motion in motions.into_iter().take(self.b_merge_count.max(2)) {
                offer(&mut best, motion);
            }
        }
        if !self.bidirectional {
            for motion in self.past_merges(origin, TILE).into_iter().take(self.p_merge_count) {
                offer(&mut best, BMotion::from_past(motion));
            }
        }
        let initial = best.1;
        for list in 0..2 {
            if !initial.uses(list) {
                continue;
            }
            let mut single = initial;
            single.lists = 1 << list;
            single.vectors[list ^ 1] = Vector::ZERO;
            single.indices[list ^ 1] = 0;
            offer(&mut best, single);
        }
        if radius != 0 {
            for list in 0..2 {
                let center = best.1;
                if !center.uses(list) {
                    continue;
                }
                for [dx, dy] in [[radius, 0], [-radius, 0], [0, radius], [0, -radius]] {
                    let mut candidate = center;
                    candidate.vectors[list].x += dx;
                    candidate.vectors[list].y += dy;
                    offer(&mut best, candidate);
                }
            }
        }
        (best.0 < i64::MAX).then_some(best)
    }

    pub(super) fn search_rectangle_motion(
        &self, squares: [[usize; 2]; 2], base: BMotion, alternate: Option<BMotion>,
        q: Quantization, radius: i16,
    ) -> BMotion {
        const HALF: usize = CTU / 2;
        const STEP: usize = HALF / 4;
        let plane = &self.planes[0];
        let source = squares.map(|[x, y]| std::array::from_fn::<_, 4, _>(|row|
            std::array::from_fn::<_, 4, _>(|column|
                plane.original(x + column * STEP + STEP / 2, y + row * STEP + STEP / 2))));
        let score = |motion: BMotion| -> Option<i64> {
            let refs = if let Some(primary) = self.bi {
                self.selected_b_references(primary, motion.indices)
            } else {
                let reference = if motion.as_past().older { self.older_reference? } else { self.reference? };
                [reference; 2]
            };
            let mut error = 0;
            for (xy, source) in squares.into_iter().zip(&source) {
                let filters = motion.vectors.map(|vector| self.reference_filter(xy, HALF, vector, false));
                if (0..2).any(|i| motion.uses(i) && filters[i].is_none()) { return None; }
                let prediction = predict_b_samples::<4>(|i| {
                    filters[i].unwrap().predict_sparse_internal::<4>(self.motion_reference(refs[i]).luma(), plane.stride, STEP)
                }, motion.lists, 8);
                error += source.iter().flatten().zip(prediction.iter().flatten())
                    .map(|(a, b)| i64::from((a - b).pow(2))).sum::<i64>();
            }
            Some(error + b_vector_bits(motion, Some(base)) * q.lambda / 48)
        };
        let mut best = (score(base).unwrap_or(i64::MAX), base);
        let offer = |best: &mut (i64, BMotion), motion| {
            if let Some(cost) = score(motion).filter(|&cost| cost < best.0) {
                *best = (cost, motion);
            }
        };
        if let Some(alternate) = alternate {
            offer(&mut best, alternate);
        }
        for xy in squares {
            if self.bidirectional {
                if let Some(motions) = self.b_spatial_merge(xy, HALF) {
                    for motion in motions.into_iter().take(self.b_merge_count.max(2)) { offer(&mut best, motion); }
                }
            } else {
                for past in self.past_merges(xy, HALF).into_iter().take(self.p_merge_count) {
                    offer(&mut best, BMotion::from_past(past));
                }
            }
            if let Some(replay) = &self.b_replay && let Some(distances) = self.bi_distance {
                let [x, y] = xy.map(|v| v + HALF / 2);
                let cell = replay.cells[y / 4 * replay.width.div_ceil(4) + x / 4];
                if let Some(motion) = replay.motion(cell, distances) {
                    offer(&mut best, motion);
                }
            }
        }
        if self.bidirectional {
            for list in 0..2 {
                let mut single = base;
                single.lists = 1 << list;
                single.vectors[list ^ 1] = Vector::ZERO;
                single.indices[list ^ 1] = 0;
                offer(&mut best, single);
            }
        } else if self.older_reference.is_some() {
            let past = base.as_past();
            let [distance, other] = if past.older {
                [self.p_distances[1], self.p_distances[0]]
            } else {
                self.p_distances
            };
            if distance != 0 && other != 0 {
                let alternate = PastMotion {
                    vector: past.vector.scale_distance(distance, other),
                    older: !past.older,
                };
                offer(&mut best, BMotion::from_past(alternate));
            }
        }
        for step in [radius, 1].into_iter().filter(|_| radius != 0) {
            for list in 0..2 {
                if !best.1.uses(list) { continue; }
                let center = best.1;
                for [dx, dy] in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                    let mut candidate = center;
                    let vector = &mut candidate.vectors[list];
                    vector.x += dx;
                    vector.y += dy;
                    offer(&mut best, candidate);
                }
            }
        }
        best.1
    }

    pub(super) fn render_rectangles(
        &self, xy: [usize; 2], rectangles: BRectangles, q: Option<Quantization>, limits: [i64; 3],
    ) -> Option<TemporalUnit> {
        const HALF: usize = CTU / 2;
        let mut samples = [vec![0; CTU * CTU], vec![0; HALF * HALF], vec![0; HALF * HALF]];
        let mut errors = [0; 3];
        let mut children = [None, None, None, None];
        let mut coded = false;
        for (child, (dx, dy)) in CHILDREN.into_iter().enumerate() {
            let offset = [dx * HALF, dy * HALF];
            let square = [xy[0] + offset[0], xy[1] + offset[1]];
            let between = rectangles.motion_at(offset, CTU);
            let past = if self.bidirectional {
                PastMotion { vector: between.vectors[0], older: false }
            } else {
                between.as_past()
            };
            let motion = BudgetMotion { past, between };
            let planes = self.rectangle_quadrant(xy, square, rectangles, motion)?;
            if let Some(q) = q {
                let part = planes.solve(q, self.options, motion, Coefficients::N16, Coefficients::N8);
                for (component, error) in errors.iter_mut().enumerate() {
                    *error += part.errors[component];
                    let shift = usize::from(component != 0);
                    let width = HALF >> shift;
                    let stride = 2 * width;
                    let [x, y] = offset.map(|d| d >> shift);
                    for (row, pixels) in part.samples[component].chunks_exact(width).enumerate() {
                        let index = (y + row) * stride + x;
                        samples[component][index..index + width].copy_from_slice(pixels);
                    }
                }
                coded |= part.coded();
                children[child] = Some(TransformTree::Leaf(part.blocks.map(Some)));
            } else {
                place_rectangle_square(&mut samples[0], CTU, offset, planes.y, &mut errors[0]);
                place_rectangle_square(&mut samples[1], HALF, offset.map(|i| i / 2), planes.cb, &mut errors[1]);
                place_rectangle_square(&mut samples[2], HALF, offset.map(|i| i / 2), planes.cr, &mut errors[2]);
            }
            if errors.into_iter().zip(limits).any(|(error, limit)| error > limit) {
                return None;
            }
        }
        let first = rectangles.motion[0];
        Some(TemporalUnit {
            vector: first.vectors[0], future: first.vectors[1], lists: first.lists,
            b_indices: first.indices, b_rectangles: Some(Box::new(rectangles)),
            older: !self.bidirectional && first.as_past().older,
            blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
            partition: None, transform: coded.then(|| Box::new(TransformTree::Split {
                children: Box::new(children.map(Option::unwrap)), chroma: [None, None],
            })), cost: errors.into_iter().sum(), samples, errors,
        })
    }

    pub(super) fn render_whole_rectangle(
        &self, xy: [usize; 2], rectangles: BRectangles, q: Quantization, limits: [i64; 3],
    ) -> Option<TemporalUnit> {
        const HALF: usize = CTU / 2;
        let mut planes = InterBudgetPlanes {
            y: BudgetPlane::new([[0; CTU]; CTU], [[0; CTU]; CTU]),
            cb: BudgetPlane::new([[0; HALF]; HALF], [[0; HALF]; HALF]),
            cr: BudgetPlane::new([[0; HALF]; HALF], [[0; HALF]; HALF]),
        };
        for (dx, dy) in CHILDREN {
            let offset = [dx * HALF, dy * HALF];
            let square = [xy[0] + offset[0], xy[1] + offset[1]];
            let between = rectangles.motion_at(offset, CTU);
            let past = if self.bidirectional { PastMotion { vector: between.vectors[0], older: false } }
                else { between.as_past() };
            let motion = BudgetMotion { past, between };
            let quad = self.rectangle_quadrant(xy, square, rectangles, motion)?;
            copy_prediction_tile(&mut planes.y, offset, quad.y);
            let chroma = offset.map(|v| v / 2);
            copy_prediction_tile(&mut planes.cb, chroma, quad.cb);
            copy_prediction_tile(&mut planes.cr, chroma, quad.cr);
        }
        let between = rectangles.motion[0];
        let past = if self.bidirectional { PastMotion { vector: between.vectors[0], older: false } }
            else { between.as_past() };
        let motion = BudgetMotion { past, between };
        let luma = planes.y.solve(q, 0, self.options, Coefficients::N32);
        if luma.2 > limits[0] {
            return None;
        }
        let mut unit = planes.solve_from_luma(q, self.options, motion, luma, Coefficients::N16);
        if unit.errors.into_iter().zip(limits).any(|(error, limit)| error > limit) {
            return None;
        }
        unit.b_rectangles = Some(Box::new(rectangles));
        Some(unit)
    }

    pub(super) fn rectangle_quadrant(
        &self, xy: [usize; 2], square: [usize; 2], rectangles: BRectangles, motion: BudgetMotion,
    ) -> Option<InterBudgetPlanes<{ CTU / 2 }, { CTU / 4 }>> {
        if matches!(rectangles.split, RectangleSplit::Equal) {
            self.budget_planes(square, motion)
        } else {
            self.assemble_asymmetric_prediction(xy, square, rectangles)
        }
    }

    pub(super) fn assemble_asymmetric_prediction(
        &self, [x, y]: [usize; 2], square: [usize; 2], rectangles: BRectangles,
    ) -> Option<InterBudgetPlanes<{ CTU / 2 }, { CTU / 4 }>> {
        const TILE: usize = CTU / 4;
        let mut planes = InterBudgetPlanes {
            y: BudgetPlane::new([[0; CTU / 2]; CTU / 2], [[0; CTU / 2]; CTU / 2]),
            cb: BudgetPlane::new([[0; CTU / 4]; CTU / 4], [[0; CTU / 4]; CTU / 4]),
            cr: BudgetPlane::new([[0; CTU / 4]; CTU / 4], [[0; CTU / 4]; CTU / 4]),
        };
        for (dx, dy) in CHILDREN {
            let tile = [square[0] + dx * TILE, square[1] + dy * TILE];
            let between = rectangles.motion_at([tile[0] - x, tile[1] - y], CTU);
            let motion = BudgetMotion { past: PastMotion { vector: between.vectors[0], older: false }, between };
            let sub = self.budget_planes::<TILE, { TILE / 2 }>(tile, motion)?;
            copy_prediction_tile(&mut planes.y, [dx * TILE, dy * TILE], sub.y);
            copy_prediction_tile(&mut planes.cb, [dx * TILE / 2, dy * TILE / 2], sub.cb);
            copy_prediction_tile(&mut planes.cr, [dx * TILE / 2, dy * TILE / 2], sub.cr);
        }
        Some(planes)
    }
}

#[test]
fn rectangle_motion_covers_each_sample_once() {
    let first = BMotion::COLOCATED;
    let second = BMotion { vectors: [Vector { x: 4, y: 0 }, Vector::ZERO], ..first };
    for horizontal in [true, false] {
        for (split, first_size) in [
            (RectangleSplit::Equal, CTU / 2),
            (RectangleSplit::SmallFirst, CTU / 4),
            (RectangleSplit::SmallLast, 3 * CTU / 4),
        ] {
            let rectangles = BRectangles { horizontal, split, motion: [first, second] };
            let mut covered = [[false; CTU]; CTU];
            for (([x, y], [width, height]), expected) in rectangles.areas([0, 0], CTU).into_iter().zip(rectangles.motion) {
                for (r, row) in covered.iter_mut().enumerate().skip(y).take(height) {
                    for (c, pixel) in row.iter_mut().enumerate().skip(x).take(width) {
                        let coordinate = if horizontal { r } else { c };
                        assert!(!*pixel && rectangles.motion_at([c, r], CTU) == expected);
                        assert!((coordinate < first_size) == (expected == first));
                        *pixel = true;
                    }
                }
            }
            assert!(covered.into_iter().flatten().all(|pixel| pixel));
        }
    }
}

pub(super) fn copy_prediction_tile<const P: usize, const N: usize>(
    plane: &mut BudgetPlane<P>, [x, y]: [usize; 2], tile: BudgetPlane<N>,
) {
    for (row, (source, predicted)) in tile.source.into_iter().zip(tile.predicted).enumerate() {
        plane.source[y + row][x..x + N].copy_from_slice(&source);
        plane.predicted[y + row][x..x + N].copy_from_slice(&predicted);
    }
}

pub(super) fn place_rectangle_square<const N: usize>(output: &mut [u8], stride: usize, [x, y]: [usize; 2],
                                           block: BudgetPlane<N>, error: &mut i64) {
    for (row, (source, prediction)) in block.source.into_iter().zip(block.predicted).enumerate() {
        let at = (y + row) * stride + x;
        for ((a, b), dest) in source.into_iter().zip(prediction).zip(&mut output[at..at + N]) {
            *error += i64::from((a - b).pow(2));
            *dest = b as u8;
        }
    }
}
