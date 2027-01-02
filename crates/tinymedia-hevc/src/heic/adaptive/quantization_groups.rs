use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum QpGroups<T> {
    Blocks16([T; 4]),
    Blocks8([T; 16]),
}

impl<T: Copy> QpGroups<T> {
    pub(super) fn side(&self) -> usize {
        match self {
            Self::Blocks16(_) => CTU / 2,
            Self::Blocks8(_) => MIN_CU,
        }
    }

    pub(super) fn index(&self, [x, y]: [usize; 2]) -> usize {
        let side = self.side();
        (y % CTU / side) * (CTU / side) + x % CTU / side
    }

    pub(super) fn at(&self, xy: [usize; 2]) -> T {
        self.values()[self.index(xy)]
    }

    pub(super) fn values(&self) -> &[T] {
        match self {
            Self::Blocks16(values) => values,
            Self::Blocks8(values) => values,
        }
    }

    pub(super) fn values_mut(&mut self) -> &mut [T] {
        match self {
            Self::Blocks16(values) => values,
            Self::Blocks8(values) => values,
        }
    }

    pub(super) fn set(&mut self, xy: [usize; 2], target: T) {
        let index = self.index(xy);
        self.values_mut()[index] = target;
    }

    pub(super) fn map<U>(self, convert: impl FnMut(T) -> U) -> QpGroups<U> {
        match self {
            Self::Blocks16(values) => QpGroups::Blocks16(values.map(convert)),
            Self::Blocks8(values) => QpGroups::Blocks8(values.map(convert)),
        }
    }

    pub(super) fn with_guarded_refits(mut self, refits: u16, base: T) -> Self {
        if guarded_quantization_group().is_some() {
            for (i, value) in self.values_mut().iter_mut().enumerate() {
                if refits & (1 << i) == 0 {
                    *value = base;
                }
            }
        }
        self
    }
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct QuantizationGroups {
    pub(super) roles: u8,
    pub(super) step: i8,
    pub(super) contrast: i64,
    pub(super) preserve: i8,
    pub(super) all_detail_percent: Option<i64>,
    pub(super) depth: u32,
}

pub(in crate::heic) fn quantization_groups() -> Option<QuantizationGroups> {
    if crate::heic::adaptive::constant_trace_qp().is_some() { return None; }
    crate::scoped_once!(Option<QuantizationGroups>, || {
        let raw = crate::preset::tuning_var("R136_QGROUPS").ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 15;
        let step = fields.next()?.parse::<i8>().ok()?.clamp(-2,3);
        let contrast = fields.next()?.parse::<i64>().ok()?.clamp(1,16384);
        let preserve = fields.next().and_then(|n| n.parse::<i8>().ok()).unwrap_or(0).clamp(0,2);
        let depth = match fields.next() {
            None | Some("16") => 1,
            Some("8") => 2,
            _ => return None,
        };
        let all_detail_percent = crate::preset::tuning_var("R178_QGROUP_ALL_DETAIL").ok()
            .and_then(|value| match value.parse::<i64>().ok()? {
                1 => Some(100),
                percent @ 100..=400 => Some(percent),
                _ => None,
            });
        Some(QuantizationGroups { roles, step, contrast, preserve, all_detail_percent, depth })
    })
}

pub(in crate::heic) fn b_parameter_set(retained: bool) -> u32 {
    if !retained && quantization_groups().is_some_and(QuantizationGroups::uses_leaf_parameter_set) { 3 } else { 2 }
}

impl QuantizationGroups {
    pub(in crate::heic) fn depth(self) -> u32 {
        self.depth
    }

    pub(in crate::heic) fn uses_leaf_parameter_set(self) -> bool {
        self.roles & 12 == 8
    }

    pub(in crate::heic) fn applies(self, parameter_set: u32) -> bool {
        let mask = match parameter_set {
            0 => 1,
            1 => 2,
            2 if self.uses_leaf_parameter_set() => 4,
            2 => 12,
            3 => 8,
            _ => 0,
        };
        self.roles & mask != 0
    }

    pub(super) fn targets<T: Copy + Into<i32>>(
        self, plane: &Plane<'_, T>, xy: [usize; 2], role: u8, qp: u8, depth: u8,
    ) -> QpGroups<u8> {
        if (self.step==0 && self.preserve==0) || self.roles & role==0 {
            return if self.depth == 2 { QpGroups::Blocks8([qp; 16]) } else { QpGroups::Blocks16([qp; 4]) };
        }
        let threshold = self.contrast * (1 << (2 * (depth-8)));
        let scores = if self.depth == 2 {
            QpGroups::Blocks8(std::array::from_fn(|i| {
                plane.sampled_contrast::<MIN_CU>(xy[0] + i % 4 * MIN_CU, xy[1] + i / 4 * MIN_CU)
            }))
        } else {
            let half = CTU / 2;
            QpGroups::Blocks16(CHILDREN.map(|(dx, dy)| {
                plane.sampled_contrast::<{ CTU / 2 }>(xy[0] + dx * half, xy[1] + dy * half)
            }))
        };
        let detail = scores.values()[0] >= threshold;
        let coarsen_all = detail && self.all_detail_percent.is_some_and(|percent| {
            scores.values().iter().all(|score| *score >= threshold * percent / 100)
        });
        let mixed = scores.values().iter().any(|&score| (score >= threshold) != detail);
        scores.map(|score| {
            if mixed || coarsen_all {
                qp.saturating_add_signed(if score >= threshold { self.step } else { -self.preserve }).min(51)
            } else {
                qp
            }
        })
    }
}

pub(super) fn guarded_quantization_group() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R136_QG_REFIT").ok()
        .and_then(|value| value.parse::<i64>().ok()).map(|v| v.clamp(0,5)))
}

impl<T: Copy+Into<i32>> Picture<'_, T> {
    pub(super) fn child_quantization(&self, xy: [usize; 2], parent_side: usize, inherited: Quantization) -> Quantization {
        self.qp_groups.as_ref()
            .filter(|group| parent_side > group.side() && guarded_quantization_group().is_none())
            .map_or(inherited, |group| group.at(xy))
    }

    pub(super) fn refit_quantization_group(
        &mut self, xy: [usize;2], side: usize, q: Quantization, tree: &mut Tree,
    ) {
        if !self.bidirectional { return; }
        let Some(allowance) = guarded_quantization_group() else { return; };
        let Some(group) = self.qp_groups.as_ref() else { return; };
        if side > group.side() && !matches!(tree, Tree::Split(_)) {
            // A selected larger leaf replaces any speculative child refits.
            for y in (xy[1]..xy[1] + side).step_by(group.side()) {
                for x in (xy[0]..xy[0] + side).step_by(group.side()) {
                    self.qp_group_refits &= !(1 << group.index([x, y]));
                }
            }
        }
        if side != group.side() { return; }
        let index = group.index(xy);
        let alternate = group.at(xy);
        if alternate.scale[0] <= q.scale[0] { return; }
        let Tree::Temporal(unit) = tree else { return; };
        if !unit.coded() || unit.transform.is_some() || unit.partition.is_some() { return; }
        let motion=unit.b_motion();
        let references=self.selected_b_references(self.bi.unwrap(),motion.indices);
        let estimated_bits = |unit: &TemporalUnit, lambda: i64| {
            (unit.cost-unit.errors.iter().sum::<i64>())/lambda
        };
        let Some(mut candidate) = self.solve_b_motion(references,xy,side,alternate,unit,motion,false,i64::MAX) else {
            return;
        };
        let cap = (side*side) as i64 * allowance / 100;
        let weighted = |[y,cb,cr]:[i64;3]| 2*y+cb+cr;
        let bits=estimated_bits(&candidate,alternate.lambda);
        if candidate.errors[0] > unit.errors[0]+cap
            || weighted(candidate.errors)>weighted(unit.errors)+cap
            || bits+2>=estimated_bits(unit,q.lambda)
        {
            return;
        }
        // Both split and unsplit branches must be compared at the same
        // lambda even though the selected child used a different QP.
        candidate.cost=candidate.errors.iter().sum::<i64>()+q.lambda*bits;
        self.write_inter_neighbours(xy,side,Some(&candidate));
        **unit=candidate;
        self.qp_group_refits |= 1<<index;
    }
}

impl Tree {
    pub(super) fn distortion(&self) -> i64 {
        match self {
            Self::Copy(_) => 0,
            Self::Temporal(unit) => unit.errors.iter().sum(),
            Self::Leaf(unit) => unit.errors.iter().sum(),
            Self::Split(children) => children.iter().flatten().map(|child|child.distortion()).sum(),
        }
    }

    pub(super) fn update_group_qps(&self, [x,y]: [usize;2], side: usize, target: u8, current: &mut u8, map: &mut [u8;16]) {
        if let Tree::Split(children)=self {
            let half = side/2;
            for ((dx,dy), child) in CHILDREN.into_iter().zip(children) {
                if let Some(child) = child {
                    child.update_group_qps([x+dx*half,y+dy*half],half,target,current,map);
                }
            }
            return;
        }
        let coded = match self {
            Self::Leaf(unit) => (0..3).any(|c|unit.transform.coded(c)),
            Self::Temporal(unit) => unit.coded(),
            _ => false,
        };
        if coded { *current=target; }
        let left = (x%CTU)/MIN_CU;
        let width = CTU/MIN_CU;
        for row in (y%CTU)/MIN_CU..(y%CTU+side)/MIN_CU {
            map[row*width+left..row*width+left+side/MIN_CU].fill(*current);
        }
    }
}

impl Contexts {
    pub(super) fn quantized_ctu<T: Copy + Into<i32>, const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, picture: &Picture<'_,T>, tree: &mut Tree,
        xy: [usize; 2], targets: QpGroups<u8>, root_qp: u8, prior: &mut u8,
        mut edges: Option<&mut DeblockEdges>,
        wide: Option<&mut WideQuantizers>,
    ) {
        let mut picture_qps = [*prior; 16];
        self.quantized_tree(
            cabac, picture, tree, xy, CTU, &targets, root_qp, prior, &mut edges,
            wide.as_deref(), &mut picture_qps,
        );
        if let Some(wide) = wide {
            wide.record(xy, picture_qps);
        }
    }

    pub(super) fn quantized_tree<T: Copy + Into<i32>, const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, picture: &Picture<'_, T>, tree: &mut Tree,
        [x, y]: [usize; 2], side: usize, targets: &QpGroups<u8>, root_qp: u8, prior: &mut u8,
        edges: &mut Option<&mut DeblockEdges>, wide: Option<&WideQuantizers>, picture_qps: &mut [u8; 16],
    ) {
        if side > targets.side() && let Tree::Split(children) = tree {
            self.cu_split(cabac, picture, x, y, side, true);
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter_mut()) {
                if let Some(child) = child {
                    self.quantized_tree(
                        cabac, picture, child, [x + dx * half, y + dy * half], half,
                        targets, root_qp, prior, edges, wide, picture_qps,
                    );
                }
            }
            return;
        }
        let [cx, cy] = [x, y].map(|coordinate| coordinate % CTU / MIN_CU);
        let width = CTU / MIN_CU;
        // QP predictors within an enclosing CTU use the decoded neighbors.
        // A missing neighbor uses the QP from the previous coding group.
        let external = wide.map_or([*prior; 2], |map| map.adjacent([x, y], *prior));
        let left = if cx == 0 { external[0] } else { picture_qps[cy * width + cx - 1] };
        let above = if cy == 0 { external[1] } else { picture_qps[(cy - 1) * width + cx] };
        let predicted = (left + above).div_ceil(2);
        let target = if side == CTU { root_qp } else { targets.at([x, y]) };
        let mut delta = Some(i32::from(target) - i32::from(predicted));
        if let Some(edges) = edges.as_deref_mut() {
            let mut filter_qp = predicted;
            tree.mark_edges(edges, x, y, side, &mut filter_qp, target, picture.bidirectional);
        }
        self.tree(cabac, picture, x, y, side, tree, &mut delta);
        *prior = predicted;
        tree.update_group_qps([x, y], side, target, prior, picture_qps);
        debug_assert_eq!(*prior, if delta.is_none() { target } else { predicted });
    }
}
