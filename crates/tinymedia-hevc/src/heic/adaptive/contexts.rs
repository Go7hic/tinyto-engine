use super::*;

#[derive(Clone, Copy)]
pub(super) struct PredictedCabacState {
    pub(super) skip: [Context; 3],
    pub(super) mode: Context,
    pub(super) horizontal_partition: Context,
    pub(super) equal_partition: Context,
    pub(super) motion: Option<MotionCabacState>,
}

#[derive(Clone, Copy)]
pub(super) struct ContextsCabacState {
    pub(super) split_cu: [Context; 3],
    pub(super) split_transform: [Context; 3],
    pub(super) part: Context,
    pub(super) luma_mode: Context,
    pub(super) chroma_mode: Context,
    pub(super) cbf_y: [Context; 2],
    pub(super) cbf_c: [Context; 3],
    pub(super) delta_qp: [Context; 2],
    pub(super) sao_merge: Context,
    pub(super) sao_type: Context,
    pub(super) residuals: [ResidualContexts; 2],
    pub(super) predicted: Option<PredictedCabacState>,
}

pub(super) struct Contexts {
    pub(super) split_cu: [Context; 3],
    pub(super) split_transform: [Context; 3],
    pub(super) part: Context,
    pub(super) luma_mode: Context,
    pub(super) chroma_mode: Context,
    pub(super) cbf_y: [Context; 2],
    pub(super) cbf_c: [Context; 3],
    pub(super) delta_qp: [Context; 2],
    pub(super) sao_merge: Context,
    pub(super) sao_type: Context,
    pub(super) residuals: [ResidualContexts; 2],
    pub(super) predicted: Option<PredictedContexts>,
}

#[derive(Clone)]
pub(super) struct PredictedContexts {
    pub(super) skip: [Context; 3],
    pub(super) mode: Context,
    pub(super) horizontal_partition: Context,
    pub(super) equal_partition: Context,
    pub(super) motion: Option<MotionContexts>,
}

impl Contexts {
    pub(super) fn new(qp: u8, hide_signs: bool, predicted: bool, b_init: bool, motion: Option<MotionContexts>) -> Self {
        let init = |value| Context::new(value, qp);
        let index = usize::from(predicted && b_init) + usize::from(predicted);
        Self {
            split_cu: if predicted { P_SPLIT_CU } else { [139, 141, 157] }.map(init),
            split_transform: [[153, 138, 138], [124, 138, 94], [224, 167, 122]][index].map(init),
            part: init(if predicted { 154 } else { 184 }),
            luma_mode: init([184, 154, 183][index]),
            chroma_mode: init(if predicted { 152 } else { 63 }),
            cbf_y: if predicted { [111, 153] } else { [141, 111] }.map(init),
            cbf_c: [[94, 138, 182], [149, 107, 167], [149, 92, 167]][index].map(init),
            delta_qp: [init(154); 2],
            sao_merge: init(153),
            sao_type: init([200, 185, 160][index]),
            residuals: std::array::from_fn(|_| ResidualContexts::with_init_type(qp, hide_signs, index)),
            predicted: predicted.then(|| PredictedContexts {
                skip: P_CU_SKIP.map(init),
                mode: init(if b_init { 134 } else { 149 }),
                horizontal_partition: init(139),
                equal_partition: init(154),
                motion,
            }),
        }
    }

    pub(super) fn cabac_state(&self) -> ContextsCabacState {
        ContextsCabacState {
            split_cu: self.split_cu,
            split_transform: self.split_transform,
            part: self.part,
            luma_mode: self.luma_mode,
            chroma_mode: self.chroma_mode,
            cbf_y: self.cbf_y,
            cbf_c: self.cbf_c,
            delta_qp: self.delta_qp,
            sao_merge: self.sao_merge,
            sao_type: self.sao_type,
            residuals: self.residuals,
            predicted: self.predicted.as_ref().map(|p| PredictedCabacState {
                skip: p.skip,
                mode: p.mode,
                horizontal_partition: p.horizontal_partition,
                equal_partition: p.equal_partition,
                motion: p.motion.as_ref().map(MotionContexts::cabac_state),
            }),
        }
    }

    pub(super) fn restore_cabac_state(&mut self, state: ContextsCabacState) {
        self.split_cu = state.split_cu;
        self.split_transform = state.split_transform;
        self.part = state.part;
        self.luma_mode = state.luma_mode;
        self.chroma_mode = state.chroma_mode;
        self.cbf_y = state.cbf_y;
        self.cbf_c = state.cbf_c;
        self.delta_qp = state.delta_qp;
        self.sao_merge = state.sao_merge;
        self.sao_type = state.sao_type;
        self.residuals = state.residuals;
        if let (Some(p), Some(saved)) = (&mut self.predicted, state.predicted) {
            p.skip = saved.skip;
            p.mode = saved.mode;
            p.horizontal_partition = saved.horizontal_partition;
            p.equal_partition = saved.equal_partition;
            if let (Some(m), Some(ms)) = (&mut p.motion, saved.motion) {
                m.restore_cabac_state(ms);
            }
        }
    }

    pub(super) unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            split_cu: self.split_cu,
            split_transform: self.split_transform,
            part: self.part,
            luma_mode: self.luma_mode,
            chroma_mode: self.chroma_mode,
            cbf_y: self.cbf_y,
            cbf_c: self.cbf_c,
            delta_qp: self.delta_qp,
            sao_merge: self.sao_merge,
            sao_type: self.sao_type,
            residuals: self.residuals,
            predicted: self.predicted.as_ref().map(|p| PredictedContexts {
                skip: p.skip,
                mode: p.mode,
                horizontal_partition: p.horizontal_partition,
                equal_partition: p.equal_partition,
                motion: p.motion.as_ref().map(|m| unsafe { m.borrow_wpp_view() }),
            }),
        }
    }

    pub(super) fn sao<const COUNT: bool>(&mut self, cabac: &mut Cabac<'_, COUNT>, x: usize, y: usize, offset: SampleOffset,
           depth: u8, merge: Option<SaoSource>) {
        write_sample_offsets(cabac,[&mut self.sao_merge,&mut self.sao_type],
            x,y,offset,depth,merge);
    }

    pub(super) fn cu_split<T: Copy+Into<i32>, const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, picture: &Picture<'_,T>,
        x: usize, y: usize, side: usize, split: bool,
    ) {
        if side > MIN_CU
            && x + side <= picture.planes[0].stride
            && y + side <= picture.planes[0].rows
        {
            let depth = (picture.coding_side / side).ilog2() as u8;
            let left = x > 0 && picture.depths[picture.index(x - 1, y)] > depth;
            let top = y > 0 && picture.depths[picture.index(x, y - 1)] > depth;
            cabac.bin(
                &mut self.split_cu[usize::from(left) + usize::from(top)],
                split,
            );
        }
    }

    pub(super) fn tree<T: Copy + Into<i32>, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        picture: &Picture<'_, T>,
        x: usize,
        y: usize,
        side: usize,
        tree: &mut Tree,
        delta: &mut Option<i32>,
    ) {
        self.cu_split(cabac,picture,x,y,side,matches!(tree,Tree::Split(_)));
        if !matches!(tree, Tree::Split(_)) {
            if let Some(contexts) = &mut self.predicted {
                if let Some(motion) = &mut contexts.motion {
                    if let Tree::Temporal(unit) = tree
                        && let Some(rectangles) = unit.b_rectangles.as_deref()
                    {
                        cabac.bin(&mut contexts.skip[motion.skip_neighbours(x, y)], false);
                        cabac.bin(&mut contexts.mode, false);
                        cabac.bin(&mut self.part, false);
                        cabac.bin(&mut contexts.horizontal_partition, rectangles.horizontal);
                        if side > MIN_CU && asymmetric_partitions() {
                            let equal = matches!(rectangles.split, RectangleSplit::Equal);
                            cabac.bin(&mut contexts.equal_partition, equal);
                            if !equal {
                                cabac.bypass(matches!(rectangles.split, RectangleSplit::SmallLast));
                            }
                        }
                        if picture.bidirectional {
                            motion.encode_b_rectangles(cabac, [x, y], side, picture.bi_distance.unwrap(),
                                *rectangles, unit.coded(), picture.colocated_motion);
                        } else {
                            motion.encode_p_rectangles(cabac, [x, y], side, *rectangles, unit.coded());
                        }
                    } else if picture.bidirectional {
                        let inter=match tree {
                            Tree::Copy(_) => Some((BMotion::COLOCATED, false)),
                            Tree::Temporal(unit) => Some((unit.b_motion(), unit.coded())),
                            _=>None,
                        };
                        let limit = picture.b_merge_count;
                        let distances = picture.bi_distance.unwrap();
                        let temporal = picture.colocated_motion.and_then(|source| source.block([x, y], [side; 2]));
                        let merge = inter.and_then(|(pair, _)| {
                            let candidate = temporal.and_then(|block| block.merge(distances));
                            motion.merge_b(x, y, side, limit, distances, candidate)[..limit].iter()
                                .position(|&candidate| candidate == pair)
                        });
                        let skip=merge.is_some() && inter.is_some_and(|(_,coded)|!coded);
                        cabac.bin(&mut contexts.skip[motion.skip_neighbours(x,y)],skip);
                        if !skip {
                            cabac.bin(&mut contexts.mode,inter.is_none());
                            if let Some((pair,coded))=inter {
                                cabac.bin(&mut self.part,true);
                                motion.encode_b(cabac, [x,y], side, distances, pair, merge.is_some(), coded, temporal);
                            }
                        }
                        if let Some(index) = merge { motion.write_merge_index(cabac, index, limit); }
                        if let Some((pair,_))=inter {motion.record_b(x,y,side,pair,skip);}
                    } else {
                    let mut inter = match tree {
                        Tree::Copy(shift) => Some((PastMotion { vector: Vector::vertical(*shift), older: false }, false)),
                        Tree::Temporal(unit) => Some((PastMotion { vector: unit.vector, older: unit.older }, unit.coded())),
                        _ => None,
                    };
                    let split_vectors = match tree {
                        Tree::Temporal(unit) => unit.partition.as_ref().filter(|edge| edge.motion_partition).map(|edge| edge.vectors),
                        _ => None,
                    };
                    let split = split_vectors.is_some();
                    let merge = if let Some((prediction, _)) = inter.as_mut().filter(|_| !split) {
                        let candidates = motion.merge_past(x, y, side, picture.p_merge_count);
                        let candidate = candidates[0];
                        if let Tree::Copy(shift) = tree {
                            if !candidate.older {
                                *shift = picture.scroll_copy([x, y], side, *shift, candidate.vector);
                            }
                            prediction.vector = Vector::vertical(*shift);
                        }
                        candidates[..picture.p_merge_count].iter().position(|item| item == prediction)
                    } else {
                        None
                    };
                    let skip = merge.is_some() && inter.is_some_and(|(_, coded)| !coded);
                    cabac.bin(&mut contexts.skip[motion.skip_neighbours(x, y)], skip);
                    if !skip {
                        cabac.bin(&mut contexts.mode, inter.is_none());
                        if let Some((prediction, coded)) = inter {
                            cabac.bin(&mut self.part, !split);
                            if let Some(vectors) = split_vectors {
                                debug_assert_eq!(side, MIN_CU);
                                cabac.bin(&mut contexts.horizontal_partition, true); // PART_2NxN.
                                motion.encode_horizontal_partition(cabac, [x, y], vectors, prediction.older);
                            } else {
                                motion.encode(cabac, [x, y], side, prediction, merge.is_some(), coded);
                            }
                        }
                    }
                    if let Some(index) = merge { motion.write_merge_index(cabac, index, picture.p_merge_count); }
                    if let Some((prediction, _)) = inter {
                        let pair = split_vectors.unwrap_or([prediction.vector; 2]);
                        motion.record(x, y, side, pair, prediction.older, skip);
                    }
                    }
                } else {
                    let left = x > 0 && picture.repeats_block(x - 1, y);
                    let top = y > 0 && picture.repeats_block(x, y - 1);
                    let skip = matches!(tree, Tree::Copy(_));
                    cabac.bin(
                        &mut contexts.skip[usize::from(left) + usize::from(top)],
                        skip,
                    );
                    if !skip {
                        cabac.bin(&mut contexts.mode, true);
                    }
                }
            }
        }
        match tree {
            Tree::Copy(_) => {}
            Tree::Temporal(unit) => {
                if let Some(probe) = picture.p_transform_probe.filter(|_| !COUNT) {
                    if p_transform_trace() {
                        picture.trace_p_transform(self, cabac.range(), [x, y], side, unit, *delta, probe);
                    }
                    if p_omission_trace() {
                        picture.trace_p_omission(self, cabac.range(), [x, y], side, unit, *delta, probe);
                    }
                }
                self.write_inter_residual(cabac, side, unit, delta, picture.options.transform_skip);
            }
            Tree::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    if let Some(child) = child {
                        self.tree(
                            cabac,
                            picture,
                            x + dx * half,
                            y + dy * half,
                            half,
                            child,
                            delta,
                        );
                    }
                }
            }
            Tree::Leaf(unit) => {
                let intra_parts = matches!(unit.luma, LumaModes::Parts(_));
                if side == MIN_CU {
                    cabac.bin(&mut self.part, !intra_parts);
                }
                let modes = unit.luma.entries();
                // For NxN, the flags for all four luma partitions precede
                // their mode payloads. For 2Nx2N these loops run once.
                for mode in modes {
                    cabac.bin(&mut self.luma_mode, mode.index().is_some());
                }
                for mode in modes {
                    mode.write(cabac);
                }
                cabac.bin(&mut self.chroma_mode, unit.explicit_chroma.is_some());
                if let Some(mode) = unit.explicit_chroma {
                    bypass_bits(cabac, usize::from(mode), 2);
                }
                self.transform(
                    cabac,
                    &unit.transform,
                    side,
                    0,
                    [true; 2],
                    [None; 2],
                    delta,
                    picture.options.transform_skip,
                    intra_parts,
                    usize::from(picture.intra_transform_depth),
                );
            }
        }
    }

    pub(super) fn write_inter_residual<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        side: usize,
        unit: &TemporalUnit,
        delta: &mut Option<i32>,
        transform_skip: bool,
    ) {
        if let Some(split) = unit.transform.as_deref() {
            debug_assert!(side <= CTU || matches!(split, TransformTree::Split { .. }));
            self.transform(cabac, split, side, 0, [true; 2], [None; 2], delta,
                transform_skip, side == WIDE_CTU, usize::from(split_settings().inter_depth()));
            return;
        }
        if let Some(edge) = &unit.partition {
            if split_settings().min > 0 {
                cabac.bin(&mut self.split_transform[5-side.ilog2() as usize], true);
            }
            self.split_inter_residual(
                cabac,
                &edge.luma,
                &unit.blocks,
                delta,
                transform_skip,
            );
            return;
        }
        let [y, cb, cr] = unit.blocks.each_ref().map(Block::coded);
        if y || cb || cr {
            if split_settings().min > 0 {
                cabac.bin(&mut self.split_transform[5-side.ilog2() as usize], false);
            }
            cabac.bin(&mut self.cbf_c[0], cb);
            cabac.bin(&mut self.cbf_c[0], cr);
            // The inter root infers a luma residual when both chroma flags are zero.
            if cb || cr {
                cabac.bin(&mut self.cbf_y[0], y);
            }
            if let Some(delta) = delta.take() {
                self.write_delta(cabac, delta);
            }
            for (component, block) in unit.blocks.iter().enumerate() {
                block.write(
                    cabac,
                    &mut self.residuals[usize::from(component != 0)],
                    component == 0,
                    transform_skip,
                );
            }
        }
    }

    pub(super) fn transform<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        tree: &TransformTree,
        side: usize,
        depth: usize,
        parent_cbf: [bool; 2],
        shared_chroma: [Option<&Block>; 2],
        delta: &mut Option<i32>,
        skip: bool,
        infer_split: bool,
        depth_limit: usize,
    ) {
        if side > 4 && depth < depth_limit && !infer_split {
            cabac.bin(
                &mut self.split_transform[5 - side.ilog2() as usize],
                matches!(tree, TransformTree::Split { .. }),
            );
        }
        let mut cbf = parent_cbf;
        if side > 4 {
            for component in 0..2 {
                cbf[component] = tree.coded(component + 1);
                if parent_cbf[component] {
                    cabac.bin(&mut self.cbf_c[depth], cbf[component]);
                }
            }
        }
        match tree {
            TransformTree::Split { children, chroma } => {
                for (index, child) in children.iter().enumerate() {
                    let shared = if index == 3 {
                        chroma.each_ref().map(Option::as_ref)
                    } else {
                        [None; 2]
                    };
                    self.transform(
                        cabac,
                        child,
                        side / 2,
                        depth + 1,
                        cbf,
                        shared,
                        delta,
                        skip,
                        false,
                        depth_limit,
                    );
                }
            }
            TransformTree::Leaf(blocks) => {
                let y_coded = tree.coded(0);
                cabac.bin(&mut self.cbf_y[usize::from(depth != 0)], y_coded);
                if y_coded || cbf.into_iter().any(|value| value) {
                    if let Some(delta) = delta.take() {
                        self.write_delta(cabac, delta);
                    }
                }
                blocks[0]
                    .as_ref()
                    .unwrap()
                    .write(cabac, &mut self.residuals[0], true, skip);
                for (index, shared) in shared_chroma.into_iter().enumerate() {
                    if let Some(block) = shared.or(blocks[index + 1].as_ref()) {
                        block.write(cabac, &mut self.residuals[1], false, skip);
                    }
                }
            }
        }
    }

    pub(super) fn split_inter_residual<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        luma: &[Block; 4],
        blocks: &[Block; 3],
        delta: &mut Option<i32>,
        skip: bool,
    ) {
        let [_, cb, cr] = blocks;
        let chroma_coded = cb.coded() || cr.coded();
        // H.265 §7.4.9.8 infers this split for PART_2NxN at inter depth zero.
        cabac.bin(&mut self.cbf_c[0], cb.coded());
        cabac.bin(&mut self.cbf_c[0], cr.coded());
        for block in luma {
            let coded = block.coded();
            cabac.bin(&mut self.cbf_y[1], coded);
            if coded || chroma_coded {
                if let Some(delta) = delta.take() {
                    self.write_delta(cabac, delta);
                }
            }
            block.write(cabac, &mut self.residuals[0], true, skip);
        }
        // The four luma blocks share a single 4×4 block per chroma plane.
        cb.write(cabac, &mut self.residuals[1], false, skip);
        cr.write(cabac, &mut self.residuals[1], false, skip);
    }

    pub(super) fn write_delta<const COUNT: bool>(&mut self, cabac: &mut Cabac<'_, COUNT>, value: i32) {
        let abs = value.unsigned_abs();
        for bin in 0..5 {
            cabac.bin(&mut self.delta_qp[usize::from(bin > 0)], abs > bin);
            if abs == bin {
                break;
            }
        }
        if abs >= 5 {
            let code = abs - 4;
            let order = code.ilog2();
            for _ in 0..order {
                cabac.bypass(true);
            }
            cabac.bypass(false);
            bypass_bits(cabac, code as usize, order);
        }
        if value != 0 {
            cabac.bypass(value < 0);
        }
    }
}

pub(super) fn bypass_bits<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: usize, width: u32) {
    if cfg!(r251_pack_cabac) {
        cabac.bypass_value(value, width);
        return;
    }
    for shift in (0..width).rev() {
        cabac.bypass(value >> shift & 1 != 0);
    }
}
