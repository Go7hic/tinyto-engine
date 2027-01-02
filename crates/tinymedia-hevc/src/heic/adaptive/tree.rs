use super::*;

#[derive(Clone, Copy)]
pub(super) struct IntraMode {
    pub(super) value: u8,
    pub(super) predicted: [u8; 3],
}

impl IntraMode {
    pub(super) fn index(self) -> Option<usize> {
        self.predicted.iter().position(|&mode| mode == self.value)
    }

    pub(super) fn bits(self) -> i64 {
        self.index().map_or(6, |i| if i == 0 { 2 } else { 3 })
    }

    pub(super) fn write<const COUNT: bool>(self, cabac: &mut Cabac<'_, COUNT>) {
        if let Some(index) = self.index() {
            cabac.bypass(index != 0);
            if index != 0 {
                cabac.bypass(index == 2);
            }
        } else {
            let lower = self
                .predicted
                .iter()
                .filter(|&&mode| mode < self.value)
                .count();
            bypass_bits(cabac, usize::from(self.value) - lower, 5);
        }
    }
}

#[derive(Clone)]
pub(super) enum LumaModes {
    Whole(IntraMode),
    Parts([IntraMode; 4]),
}

impl LumaModes {
    pub(super) fn entries(&self) -> &[IntraMode] {
        match self {
            Self::Whole(mode) => std::slice::from_ref(mode),
            Self::Parts(modes) => modes,
        }
    }

    pub(super) fn first(&self) -> u8 {
        self.entries()[0].value
    }

    pub(super) fn corners(&self) -> [u8; 4] {
        match self {
            Self::Whole(mode) => [mode.value; 4],
            Self::Parts(modes) => modes.map(|mode| mode.value),
        }
    }
}

#[derive(Clone)]
pub(super) struct CodingUnit {
    pub(super) luma: LumaModes,
    pub(super) explicit_chroma: Option<u8>,
    pub(super) transform: TransformTree,
    pub(super) cost: i64,
    pub(super) errors: [i64; 3],
}

pub(super) struct TransformCandidate {
    pub(super) cost: i64,
    pub(super) errors: [i64; 3],
    pub(super) tree: TransformTree,
}

#[derive(Clone)]
pub(super) enum TransformTree {
    Leaf([Option<Block>; 3]),
    Split {
        children: Box<[TransformTree; 4]>,
        chroma: [Option<Block>; 2],
    },
}

#[derive(Clone)]
pub(super) struct Block {
    pub(super) coefficients: Option<Coefficients>,
    pub(super) scan: Scan,
    pub(super) skip: bool,
}

#[derive(Clone)]
pub(super) enum Coefficients {
    N4(CoeffBuf<4>),
    N8(CoeffBuf<8>),
    N16(CoeffBuf<16>),
    N32(CoeffBuf<32>),
}

impl Block {
    pub(super) fn coded(&self) -> bool {
        self.coefficients.is_some()
    }

    pub(super) fn write<const COUNT: bool>(
        &self,
        coder: &mut Cabac<'_, COUNT>,
        ctx: &mut ResidualContexts,
        luma: bool,
        transform_skip: bool,
    ) {
        let Some(coefficients) = &self.coefficients else {
            return;
        };
        macro_rules! write {
            ($levels:expr, $skip:expr) => {{
                let skip = $skip;
                if !COUNT && trace_residual_rates() {
                    trace_residual_written(ctx, coder.range(), $levels, luma, self.scan, skip);
                }
                ctx.write_block(coder, $levels, luma, self.scan, skip, false);
            }};
        }
        match coefficients {
            Coefficients::N4(values) => write!(values, transform_skip.then_some(self.skip)),
            Coefficients::N8(values) => write!(values, None),
            Coefficients::N16(values) => write!(values, None),
            Coefficients::N32(values) => write!(values, None),
        }
    }
}

impl TransformTree {
    pub(super) fn mark_edges(&self, edges: &mut DeblockEdges, x: usize, y: usize, side: usize) {
        if let Self::Split { children, .. } = self {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                child.mark_edges(edges, x + dx * half, y + dy * half, half);
            }
        } else {
            edges.mark(x, y, side);
        }
    }

    pub(super) fn coded(&self, component: usize) -> bool {
        match self {
            Self::Leaf(blocks) => blocks[component].as_ref().is_some_and(Block::coded),
            Self::Split { children, chroma } => {
                (component != 0 && chroma[component - 1].as_ref().is_some_and(Block::coded))
                    || children.iter().any(|child| child.coded(component))
            }
        }
    }

    pub(super) fn mark_inter_edges(&self, edges: &mut DeblockEdges, x: usize, y: usize, side: usize,
                        unit: &TemporalUnit, bidirectional: bool) {
        if let Self::Split { children, .. } = self {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                child.mark_inter_edges(edges, x + dx * half, y + dy * half, half, unit, bidirectional);
            }
        } else {
            edges.mark(x, y, side);
            edges.record_prediction(x, y, side, Some(unit.vector), self.coded(0), unit.older);
            if bidirectional { edges.record_b(x, y, side, unit.b_motion()); }
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn index(&self, x: usize, y: usize) -> usize {
        (y / MIN_CU) * (self.planes[0].stride / MIN_CU) + x / MIN_CU
    }

    pub(super) fn intra_mode_at(&self, x: usize, y: usize) -> u8 {
        // Each 8×8 cell keeps the luma modes of its four 4×4 corners.
        let corner = ((y & 4) >> 1) | ((x & 4) >> 2);
        self.modes[self.index(x, y)][corner]
    }

    pub(super) fn block_copies(&self, x: usize, y: usize) -> BlockCopies {
        self.copies.map_or_else(BlockCopies::default, |map| {
            map[ctu_index(x, y, self.planes[0].stride)]
        })
    }

    pub(super) fn repeats_block(&self, x: usize, y: usize) -> bool {
        self.block_copies(x, y).still & (1 << cell_shift(x, y)) != 0
    }

    pub(super) fn scroll_copy(&self, [x, y]: [usize; 2], side: usize, original: i8, merge: Vector) -> i8 {
        if !self.neutral_chroma || self.search != ReferenceSearch::TrackedScroll {
            return original;
        }
        let Some(reference) = self.reference else {
            return original;
        };
        let luma = &self.planes[0];
        let area = region_mask(x, y, side);
        if x + side > luma.width
            || y + side > luma.height
            || reference.known[ctu_index(x, y, luma.stride)] & area != area
            || reference.shifted_mask(x, y, side, self.shift, [luma.stride, luma.rows]) != area
        {
            return original;
        }
        let shifted_y = y.wrapping_add_signed(isize::from(self.shift));
        let mut loss_delta = 0;
        let mut identical = true;
        for dy in 0..side {
            let still_start = (y + dy) * luma.stride + x;
            let shifted_start = (shifted_y + dy) * luma.stride + x;
            let still = &reference.planes[0][still_start..still_start + side];
            let shifted = &reference.planes[0][shifted_start..shifted_start + side];
            if still == shifted {
                continue;
            }
            identical = false;
            let source_start = (y + dy) * luma.width + x;
            let source = &luma.source[source_start..source_start + side];
            // Squared error of the still predictor minus the shifted predictor.
            loss_delta += source
                .iter()
                .zip(still)
                .zip(shifted)
                .map(|((&source, &still), &shifted)| {
                    let [a, b, c] = [source.into(), i32::from(still), i32::from(shifted)];
                    (c - b) * (2 * a - b - c)
                })
                .sum::<i32>();
        }
        // The original copy is exact before compression. Compare decoded
        // samples instead. A matching merge vector costs less to signal
        // when both alternatives reconstruct exactly the same samples.
        if identical && merge == Vector::ZERO {
            0
        } else if identical && merge == Vector::vertical(self.shift) || loss_delta > 0 {
            self.shift
        } else if loss_delta < 0 {
            0
        } else {
            original
        }
    }

    pub(super) fn tree(&mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>) -> Tree {
        self.tree_with_mode_comparison(x, y, side, q, parent, None, None)
    }

    pub(super) fn tree_with_mode_comparison(
        &mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>,
        comparison: Option<AnchorModeComparison<'_>>,
        tree_rate: Option<TreeRateComparison<'_>>,
    ) -> Tree {
        let mut tree = self.choose_tree(x, y, side, q, parent, comparison, tree_rate);
        if self.qp_groups.is_some() {
            self.refit_quantization_group([x,y],side,q,&mut tree);
        }
        if !self.b_spatial.is_empty() && !matches!(tree, Tree::Split(_)) {
            let motion = match &tree {
                Tree::Copy(_) => Some(BMotion::COLOCATED),
                Tree::Temporal(unit) => Some(unit.b_motion()),
                _ => None,
            };
            // A rejected split may have written trial child decisions. The
            // chosen leaf replaces the whole area before the next search.
            for row in (y..y + side).step_by(MIN_CU) {
                let start = self.index(x, row);
                self.b_spatial[start..start + side / MIN_CU].fill(motion);
            }
        }
        if !self.p_spatial.is_empty() && !matches!(tree, Tree::Split(_)) {
            let motion = match &tree {
                Tree::Copy(shift) => Some([PastMotion { vector: Vector::vertical(*shift), older: false }; 2]),
                Tree::Temporal(unit) => {
                    let vectors = unit.partition.as_ref().filter(|partition| partition.motion_partition)
                        .map_or([unit.vector; 2], |partition| partition.vectors);
                    Some(vectors.map(|vector| PastMotion { vector, older: unit.older }))
                }
                _ => None,
            };
            for row in (y..y + side).step_by(MIN_CU) {
                let start = self.index(x, row);
                self.p_spatial[start..start + side / MIN_CU].fill(motion);
            }
        }
        tree
    }

    pub(super) fn choose_tree(
        &mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>,
        comparison: Option<AnchorModeComparison<'_>>,
        tree_rate: Option<TreeRateComparison<'_>>,
    ) -> Tree {
        let area = region_mask(x, y, side);
        let copies = self.block_copies(x, y);
        let still = copies.still & area;
        let shifted = copies.shifted & area;
        let split_for_reuse = (still | shifted) != 0 && still != area && shifted != area;
        if x + side > self.planes[0].stride || y + side > self.planes[0].rows || split_for_reuse {
            let half = side / 2;
            return Tree::Split(CHILDREN.map(|(dx, dy)| {
                let (x, y) = (x + dx * half, y + dy * half);
                (x < self.planes[0].stride && y < self.planes[0].rows)
                    .then(|| Box::new(self.tree(x, y, half, self.child_quantization([x, y], side, q), parent)))
            }));
        }
        let depth = (CTU / side).ilog2() as u8;
        if still == area || shifted == area {
            // Constrained intra prediction excludes these inter samples.
            self.mark(x, y, side, [1; 4], depth);
            let shift = if still == area { 0 } else { self.shift };
            if let Some(unit) = self
                .reference
                .filter(|_| self.search == ReferenceSearch::ScrollStart)
                .and_then(|reference| {
                    self.make_temporal(reference, [x, y], side, Vector::vertical(shift), q)
                })
            {
                return Tree::Temporal(Box::new(unit));
            }
            if self.use_inter_neighbours {
                debug_assert_eq!(shift, 0);
                self.write_inter_neighbours([x, y], side, None);
            }
            return Tree::Copy(shift);
        }
        if self.use_inter_neighbours && self.reference.is_some()
            && let Some(_errors) = self.copy_error_budget(x, y, side, q)
        {
            self.mark(x, y, side, [1; 4], depth);
            #[cfg(r386_merge_rate)]
            if let Some(fit) = self.merge_rate.filter(|fit| fit.mode & 1 != 0)
                && let Some(unit) = self.fit_zero_copy([x, y], side, q, _errors, fit)
            {
                self.write_inter_neighbours([x, y], side, Some(&unit));
                return Tree::Temporal(Box::new(unit));
            }
            self.write_inter_neighbours([x, y], side, None);
            return Tree::Copy(0);
        }
        let early_skip = if self.bidirectional && b_early_skip_percent() != 0 {
            self.try_b_merge_skip([x, y], side, q)
        } else if !self.p_spatial.is_empty() && past_search().mode & 4 != 0 {
            self.try_early_p_skip([x, y], side, q)
        } else {
            None
        };
        if let Some(unit) = early_skip {
            self.mark(x, y, side, [1; 4], depth);
            self.write_inter_neighbours([x, y], side, Some(&unit));
            return Tree::Temporal(Box::new(unit));
        }
        let mut temporal = self.temporal_unit(x, y, side, q, parent).map(|unit| {
            let unit = if let Some(older) = self.older_reference {
                self.consider_older_reference(older, [x, y], side, q, unit)
            } else {
                unit
            };
            let unit = if !self.p_spatial.is_empty() {
                self.consider_p_merge([x, y], side, q, unit)
            } else {
                unit
            };
            let unit = if cfg!(r304_p_hints) && self.p_motion_hints.is_some() {
                self.try_p_motion_hints([x, y], side, q, unit)
            } else {
                unit
            };
            let mut unit = self.same_motion_skip([x, y], side, q, &unit).unwrap_or(unit);
            #[cfg(r345_b_skip_pool)]
            if let Some(skip) = self.try_b_skip_against_coded([x, y], side, q, &unit) {
                unit = skip;
            }
            #[cfg(r346_b_merge_dc)]
            if let Some(simpler) = self.try_dc_merge([x, y], side, q, &unit) {
                unit = simpler;
            }
            #[cfg(r386_merge_rate)]
            if let Some(fit) = self.merge_rate.filter(|fit| fit.mode & 2 != 0)
                && let Some(simpler) = self.fit_zero_motion([x, y], side, q, &unit, fit)
            {
                unit = simpler;
            }
            if !self.bidirectional && self.p_distances[0] > 0 && defer_p_transform() {
                let reference = if unit.older { self.older_reference } else { self.reference };
                if let Some(reference) = reference {
                    self.try_p_inter_split(&mut unit, reference, [x, y], side, q);
                }
            }
            self.refit_short_chroma([x, y], side, q, &mut unit);
            unit
        });
        let inexpensive_temporal = temporal.as_ref().is_some_and(|unit| unit.low_error_and_rate(side, q));
        let check_coded = comparison.is_some_and(|c| c.policy.check_coded)
            && temporal.as_ref().is_some_and(TemporalUnit::coded);
        if inexpensive_temporal && !check_coded {
            self.mark(x, y, side, [1; 4], depth);
            let unit = temporal.unwrap();
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(&unit));
            }
            return Tree::Temporal(Box::new(unit));
        }
        let left = if x == 0 {
            1
        } else {
            self.intra_mode_at(x - 1, y)
        };
        let top = if y % self.coding_side == 0 {
            1
        } else {
            self.intra_mode_at(x, y - 1)
        };
        let mpm = most_probable(left, top);
        let inter_only = self.bidirectional && b_inter_only();
        #[cfg(r386_merge_rate)]
        let inter_only = inter_only || self.prefer_b_inter.is_some_and(|policy| {
            temporal.as_ref().is_some_and(|unit| policy.admits(side, unit.errors))
        });
        let mut intra = (!(inter_only && temporal.is_some())).then(|| self.unit(x, y, side, mpm, q));
        let prefer_temporal = inexpensive_temporal || temporal.as_ref().is_some_and(|candidate| {
            let Some(intra) = intra.as_ref() else { return true; };
            if candidate.cost >= intra.cost {
                return false;
            }
            let no_extra_error = if self.search == ReferenceSearch::FineMotion {
                // All errors are sums, so chroma already contributes fewer
                // samples in 4:2:0. Give luma extra weight for camera motion.
                let distortion = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
                distortion(candidate.errors) <= distortion(intra.errors)
            } else {
                candidate
                    .errors
                    .into_iter()
                    .zip(intra.errors)
                    .all(|(inter, intra)| inter <= intra)
            };
            no_extra_error
                || self.use_inter_neighbours && (
                    candidate.within_inter_budget(intra, side, q)
                        || self.admit_anchor_inter([x, y], side, q, candidate, intra)
                )
        });
        let prefer_temporal = comparison.map_or(prefer_temporal, |comparison| {
            self.compare_anchor_mode([x, y], side, q, &mut temporal, &mut intra, prefer_temporal, comparison)
        });
        let temporal = temporal.filter(|_| prefer_temporal);
        let (unsplit_cost, mode) = if let Some(unit) = &temporal {
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(unit));
            } else {
                self.clear(x, y, side);
            }
            (unit.cost, [1; 4])
        } else {
            let intra = intra.as_ref().unwrap();
            (intra.cost, intra.luma.corners())
        };
        let area = (side * side) as i64;
        let previous_cutoff = q.lambda * area / 3;
        let below_old_cutoff = unsplit_cost < previous_cutoff;
        let p_split = (self.p_distances[0] > 0).then(p_child_split).flatten();
        let split_rate = if below_old_cutoff && self.bidirectional {
            b_cu_split_rate(side, temporal.as_ref())
        } else if below_old_cutoff && !self.p_spatial.is_empty() {
            p_split.filter(|_| temporal.as_ref().is_some_and(|unit| {
                unit.transform.as_ref().map_or(unit.blocks[0].coded(), |tree| tree.coded(0))
            })).map_or_else(|| if side == CTU { p_root_split_rate() } else { 3 },
                |policy| if side == CTU { policy.root } else { policy.child })
        } else { 3 };
        let child_parent = if p_split.is_some() {
            temporal.as_ref().filter(|unit| !unit.older).map(TemporalUnit::b_motion).or(parent)
        } else {
            parent.or_else(|| {
                (self.bidirectional && below_old_cutoff && split_rate != 3 && b_child_search_radius() != 0)
                    .then(|| temporal.as_ref().map(TemporalUnit::b_motion)).flatten()
            })
        };
        self.mark(x, y, side, mode, depth);
        let below_split_cutoff = !self.options.still_exact_rate && unsplit_cost < q.lambda * area / split_rate;
        let expanded = tree_rate.and_then(|trial| trial.policy.expanded).is_some_and(|setting| {
            side == CTU && below_split_cutoff && setting.bidirectional == self.bidirectional
                && (self.bidirectional || self.p_distances[0] > 0)
                && temporal.as_ref().is_some_and(TemporalUnit::coded)
                && unsplit_cost >= q.lambda * area / setting.rate_divisor
        });
        let can_reuse_temporal = temporal.is_some() && !expanded;
        let has_temporal = temporal.is_some();
        let temporal_uncoded = temporal.as_ref().is_some_and(|unit| !unit.coded());
        let leaf = |penalty| match temporal {
            Some(mut unit) => {
                unit.cost += penalty;
                Tree::Temporal(Box::new(unit))
            }
            None => {
                let mut intra = intra.take().unwrap();
                intra.cost += penalty;
                Tree::Leaf(Box::new(intra))
            }
        };
        let min_cu = if self.min_cu16 { 16 } else { MIN_CU };
        if side <= min_cu || below_split_cutoff && !expanded {
            return leaf(0);
        }
        // Wave 1 (recursive early-skip): skip recursive CU splits on
        // zero-residual (CBF == 0) or low-edge-density inter blocks.
        if !expanded
            && has_temporal
            && let Some(policy) = self.rskip
        {
            if side == 16 {
                let cbf_skip = temporal_uncoded
                    && policy.cbf_divisor > 0
                    && unsplit_cost < q.lambda * area * i64::from(policy.cbf_divisor);
                let edge_skip = !cbf_skip
                    && policy.edge_threshold > 0
                    && unsplit_cost < q.lambda * area / 2
                    && self.block_edge_density(x, y, side) < policy.edge_threshold;
                if cbf_skip || edge_skip {
                    return leaf(0);
                }
            } else if side == 32
                && temporal_uncoded
                && policy.edge_threshold > 0
                && self.block_edge_density(x, y, side) * 2 < policy.edge_threshold
            {
                return leaf(0);
            }
        }
        let tree_rate = tree_rate.filter(|trial| trial.policy.expanded.is_none() || expanded);
        let reuse = split_inter_reconstruction_reuse().filter(|_| can_reuse_temporal);
        let mut unsplit = if reuse.is_some() {
            std::array::from_fn(|_| Vec::new())
        } else {
            self.take_saved()
        };
        if let Some(trace) = reuse {
            if trace {
                eprintln!("R381_INTER_RECON\t{side}\t{x}\t{y}");
            }
        } else {
            self.save(x, y, side, &mut unsplit);
        }
        self.clear(x, y, side);
        let half = side / 2;
        let small_cu_price = self.key_layout.filter(|_| half == MIN_CU)
            .map_or(0, |policy| policy.small_cu_price);
        let maximum_split_cost = tree_rate.map_or(unsplit_cost, |trial| {
            unsplit_cost + unsplit_cost * trial.policy.search_slack_percent / 100
        });
        let mut split_cost = q.lambda * (3 + small_cu_price);
        let children = CHILDREN.map(|(dx, dy)| {
            if split_cost >= maximum_split_cost {
                return None;
            }
            let xy = [x + dx * half, y + dy * half];
            let child_q = self.child_quantization(xy, side, q);
            let tree = self.tree(xy[0], xy[1], half, child_q, child_parent);
            let cost = tree.cost();
            split_cost += if child_q.lambda == q.lambda { cost } else {
                let distortion=tree.distortion();
                distortion+(cost-distortion)*q.lambda/child_q.lambda
            };
            Some(Box::new(tree))
        });
        let split_preferred = split_cost < unsplit_cost;
        let parent = if let Some(trial) = tree_rate.filter(|_| children.iter().all(Option::is_some)) {
            let mut parent = leaf(if expanded { 0 } else { q.lambda });
            let mut split = Tree::Split(children);
            let keep_split = if expanded {
                self.compare_expanded_split([x, y], q, &mut parent, &mut split, trial, &unsplit[0])
            } else {
                self.compare_tree_rate([x, y], q, &mut parent, &mut split, split_preferred, trial)
            };
            if keep_split {
                if reuse.is_none() {
                    self.recycle_saved(unsplit);
                }
                return split;
            }
            parent
        } else {
            if split_preferred {
                if reuse.is_none() {
                    self.recycle_saved(unsplit);
                }
                return Tree::Split(children);
            }
            leaf(if expanded { 0 } else { q.lambda })
        };
        if reuse.is_some() {
            // A temporal candidate owns the samples that were already in
            // the picture before split search. Restore them from the winner.
            let Tree::Temporal(unit) = &parent else { unreachable!() };
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(unit));
            } else {
                self.clear(x, y, side);
            }
        } else {
            self.restore(x, y, side, &unsplit);
            self.recycle_saved(unsplit);
        }
        self.mark(x, y, side, mode, depth);
        parent
    }

    /// Mean central-difference luma edge magnitude (`|dx| + |dy|`) over the inner
    /// `(side - 2) x (side - 2)` samples of a `side x side` CU.
    pub(super) fn block_edge_density(&self, x: usize, y: usize, side: usize) -> u32 {
        let plane = &self.planes[0];
        if side < 4 || x + side > plane.width || y + side > plane.height {
            return u32::MAX;
        }
        let w = plane.width;
        let src = plane.source;
        let mut sum = 0u32;
        for row in (y + 1)..(y + side - 1) {
            let above = (row - 1) * w;
            let mid = row * w;
            let below = (row + 1) * w;
            for col in (x + 1)..(x + side - 1) {
                let dx = src[mid + col + 1].into().abs_diff(src[mid + col - 1].into());
                let dy = src[below + col].into().abs_diff(src[above + col].into());
                sum += dx + dy;
            }
        }
        let count = ((side - 2) * (side - 2)) as u32;
        sum / count.max(1)
    }

    pub(super) fn write_inter_neighbours(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        unit: Option<&TemporalUnit>,
    ) {
        let previous = &self.reference.unwrap().planes;
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, plane) in self.planes[..channels].iter_mut().enumerate() {
            let sub = usize::from(component != 0);
            let [x, y, side] = [x, y, side].map(|v| v >> sub);
            for row in 0..side {
                let offset = (y + row) * plane.stride + x;
                let from = match unit {
                    Some(unit) => &unit.samples[component][row * side..(row + 1) * side],
                    None => &previous[component][offset..offset + side],
                };
                for (sample, &recon) in plane.reconstructed[offset..offset + side]
                    .iter_mut()
                    .zip(from)
                {
                    *sample = i16::from(recon);
                }
            }
        }
    }

    pub(super) fn mark(&mut self, x: usize, y: usize, side: usize, modes: [u8; 4], depth: u8) {
        for row in (y..y + side).step_by(MIN_CU) {
            let start = self.index(x, row);
            self.modes[start..start + side / MIN_CU].fill(modes);
            self.depths[start..start + side / MIN_CU].fill(depth + u8::from(self.coding_side == WIDE_CTU && side <= CTU));
        }
    }

    pub(super) fn copy_error_budget(
        &self, x: usize, y: usize, side: usize, q: Quantization,
    ) -> Option<[i64; 3]> {
        let [luma, color, bias] = self.skip_error_budget;
        if luma == 0 { return None; }
        let previous = &self.reference.unwrap().planes;
        let mut errors = [0; 3];
        for (component, output) in errors.iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let plane = &self.planes[component];
            let x = x >> shift;
            let y = y >> shift;
            let side = side >> shift;
            let n = (side * side) as i64;
            let scale = i64::from(q.scale[component]);
            let budget = if shift == 0 { luma } else { color };
            let limit = (n * scale * scale) / (4096 * budget.max(1));
            let limit = self.b_skip_plane_limit(limit, side, component);
            let guard = self.skip_distortion;
            let limit = guard.map_or(limit, |policy| policy.limit(limit, side, shift != 0));
            let difference = |dx, dy| plane.original(x + dx, y + dy)
                - i32::from(previous[component][(y + dy) * plane.stride + x + dx]);
            let (error, dc_error) = if let Some(policy) = guard {
                policy.measure(side, shift != 0, limit, difference)?
            } else {
                let mut error = 0;
                let mut dc = 0;
                for dy in 0..side {
                    for dx in 0..side {
                        let delta = i64::from(difference(dx, dy));
                        error += delta * delta;
                        if error > limit { return None; }
                        dc += delta;
                    }
                }
                (error, dc)
            };
            if bias > 0 && dc_error * dc_error > limit * n / bias { return None; }
            *output = error;
        }
        Some(errors)
    }

    pub(super) fn temporal_unit(
        &self,
        x: usize,
        y: usize,
        side: usize,
        q: Quantization,
        parent: Option<BMotion>,
    ) -> Option<TemporalUnit> {
        let reference = self.reference?;
        let luma = &self.planes[0];
        if self.search == ReferenceSearch::TrackedScroll {
            // Exact copies have already been selected. Try the same shift
            // for small blocks changed by antialiasing or redraws.
            if side > 16 {
                return None;
            }
            let source_y = y as isize + isize::from(self.shift);
            if source_y < 0 || source_y as usize + side > luma.rows {
                return self.scroll_edge(reference, x, y, side, q);
            }
            let ry = source_y as usize;
            if !reference.contains([[x, ry], [x + side, ry + side]], luma.stride) {
                return None;
            }
            let mut sad = 0;
            for row in (0..side).step_by(2) {
                for col in (0..side).step_by(2) {
                    let predicted = reference.planes[0][(ry + row) * luma.stride + x + col];
                    sad += luma
                        .original(x + col, y + row)
                        .abs_diff(i32::from(predicted));
                }
            }
            return (sad <= 9 * (side * side / 4) as u32)
                .then(|| {
                    self.make_temporal(reference, [x, y], side, Vector::vertical(self.shift), q)
                })
                .flatten();
        }
        let area = region_mask(x, y, side);
        if reference.known[ctu_index(x, y, luma.stride)] & area != area {
            return None;
        }
        let mut sad = 0;
        for row in (y..y + side).step_by(2) {
            for col in (x..x + side).step_by(2) {
                let predicted = reference.planes[0][row * luma.stride + col];
                sad += luma.original(col, row).abs_diff(i32::from(predicted));
            }
        }
        let mut stationary = if self.use_inter_neighbours || sad <= (side * side * 2) as u32 {
            self.make_temporal(reference, [x, y], side, Vector::ZERO, q)
        } else {
            None
        };
        if let (Some(references), Some(old)) = (self.bi, stationary.as_mut()) {
            let preflight = if old.coded() && !old.low_error_and_rate(side,q)
                && self.flow_finalist.is_some_and(|policy| policy.preflight)
            {
                self.independent_b_flow(references,[x,y],side,q,old,None)
                    .filter(|unit| unit.low_error_and_rate(side,q))
            } else { None };
            let early_flow = preflight.is_some();
            if let Some(unit) = preflight {
                *old = unit;
            }
            let searched = bm_features()!=0 && !old.low_error_and_rate(side,q);
            let audit = self.b_replay.as_ref().and_then(|replay| {
                replay.candidates([x,y],side,self.bi_distance.unwrap(),searched)
            });
            if searched {
                if let Some(unit)=self.motion_b(references,[x,y],side,q,old,parent,audit.as_ref()) {
                    *old = unit;
                }
            }
            let gradient = self.b_gradient.filter(|policy| side >= policy.minimum_side);
            if old.coded() {
                if !gradient.is_some_and(|policy| policy.replace) {
                    if let Some(unit) = self.refine_b_exact(references, [x, y], side, q, old, audit.as_ref()) {
                        *old = unit;
                    }
                }
                #[cfg(r323_b_local_mean)]
                if let Some(unit) = self.refine_local_b_mean(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_centered_b(references, [x, y], side, q, old, audit.as_ref()) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_anchor_motion(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_anchor_pair(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = gradient.filter(|p| !p.inside_shortlist)
                    .and_then(|policy| self.gradient_b_motion(references,[x,y],side,q,old,policy)) {
                    *old = unit;
                }
                if let Some(unit) = self.b_temporal.and_then(|p| {
                    self.temporal_b_finalist(references, [x,y], side, q, old, p, audit.as_ref())
                }) {
                    *old = unit;
                }
                if self.flow_finalist.is_some() && !early_flow {
                    if let Some(unit) = self.independent_b_flow(references,[x,y],side,q,old,audit.as_ref()) {
                        *old = unit;
                    }
                }
                let selected = self.selected_b_references(references, old.b_indices);
                self.split_b_transform(selected, [x,y], side, q, old);
            }
            if let Some(trial) = audit.as_ref().and_then(|audit| {
                self.test_b_replay(references,[x,y],side,q,old,searched,audit)
            }) {
                *old = trial;
            }
            #[cfg(r356_single_reference)]
            if old.coded() && old.lists == 3
                && let Some(price) = self.existing_single_reference_price
                && let Some(motion) = self.exact_b_single_candidate::<8>(
                    references, [x, y], side, q, old.b_motion(), [[None; 2]; 2], 0, price)
            {
                let selected = self.selected_b_references(references, motion.indices);
                let trial = self.solve_b_motion(selected, [x, y], side, q, old, motion, true, old.cost);
                #[cfg(r357_compound_refit)]
                if early_reference_trace() {
                    eprintln!("R357_EARLY_SOLVE\t{x}\t{y}\t{side}\t{}\t{}\t{:?}", motion.lists, old.cost,
                        trial.as_ref().map(|unit| unit.cost));
                }
                if let Some(trial) = trial {
                    *old = trial;
                }
            }
        }
        let quiet_motion = if !self.bidirectional && self.p_distances[0] > 0 {
            let (min_side, depth) = quiet_anchor_search();
            if side >= min_side && stationary.as_ref().is_some_and(|unit| {
                unit.transform.as_deref().map_or(unit.blocks[0].coded(), |tree| tree.coded(0))
            }) {
                depth
            } else {
                0
            }
        } else {
            0
        };
        if self.bidirectional || !matches!(
            self.search,
            ReferenceSearch::LocalMotion | ReferenceSearch::FineMotion
        ) || (quiet_motion == 0 && sad < (side * side / 3) as u32)
            || (quiet_motion < 2 && stationary.as_ref()
                .is_some_and(|unit| unit.low_error_and_rate(side, q)))
        {
            return stationary;
        }
        let [budget, bias, radius, metric, gate] = p_motion_config();
        if budget > 0 && self.use_inter_neighbours && !self.bidirectional {
            let ranked = if wide_model() {
                self.dense_motion_candidates(reference, [x,y], side, budget as usize, radius as i16, parent)
            } else {
                self.rank_p_motion(reference, x, y, side, [budget, bias, radius, metric, gate])
            };
            let weighted = |[y,cb,cr]: [i64;3]| 2*y+cb+cr;
            let mut best = stationary;
            for v in ranked {
                let Some(shifted) = self.make_temporal(reference, [x,y], side, v, q) else {continue};
                if best.as_ref().is_none_or(|current| shifted.cost < current.cost)
                    && best.as_ref().is_none_or(|current| {
                        shifted.errors[0]*100 <= current.errors[0]*(100+gate)
                            && weighted(shifted.errors)*100 <= weighted(current.errors)*(100+gate)
                    })
                {
                    best = Some(shifted);
                }
            }
            return best;
        }
        let displaced = if self.search == ReferenceSearch::FineMotion || self.use_inter_neighbours {
            self.search_motion::<true>(reference, x, y, side)
        } else {
            self.search_motion::<false>(reference, x, y, side)
        };
        let shifted =
            displaced.and_then(|vector| self.make_temporal(reference, [x, y], side, vector, q));
        if let Some(candidate) = shifted {
            if stationary.as_ref().is_none_or(|co| {
                candidate.cost < co.cost
                    && if self.use_inter_neighbours {
                        let total = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
                        candidate.errors[0] <= co.errors[0]
                            && total(candidate.errors) <= total(co.errors)
                    } else {
                        candidate
                            .errors
                            .into_iter()
                            .zip(co.errors)
                            .all(|(a, b)| a <= b)
                    }
            }) {
                return Some(candidate);
            }
        }
        stationary
    }
}
