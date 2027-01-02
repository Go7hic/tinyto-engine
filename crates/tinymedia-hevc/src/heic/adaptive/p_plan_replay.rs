use super::*;

pub(super) struct PastPlanPair {
    pub(super) before: Vec<PartitionReplayFrame>,
    pub(super) after: Vec<PartitionReplayFrame>,
}

pub(super) fn past_plan_pair(poc: u8) -> Option<[&'static PartitionReplayFrame; 2]> {
    static PAIR: OnceLock<PastPlanPair> = OnceLock::new();
    let pair = PAIR.get_or_init(|| PastPlanPair {
        before: read_p_motion("R275_P_PLAN_CONTROL"),
        after: read_p_motion("R275_P_PLAN_CANDIDATE"),
    });
    let picture = i32::from(poc);
    Some([pair.before.iter().find(|frame| frame.poc == picture)?,
          pair.after.iter().find(|frame| frame.poc == picture)?])
}

impl PartitionReplayFrame {
    pub(super) fn plan_cell(&self, [x, y]: [usize; 2]) -> [i16; 4] {
        self.cells[(y / 4) * (self.width / 4) + x / 4]
    }

    pub(super) fn uniform_p_plan(&self, [x, y]: [usize; 2], [width, height]: [usize; 2]) -> Option<[i16; 4]> {
        let first = self.plan_cell([x, y]);
        for row in (y..y + height).step_by(4) {
            for column in (x..x + width).step_by(4) {
                if self.plan_cell([column, row]) != first {
                    return None;
                }
            }
        }
        (first[0] & 1 != 0).then_some(first)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn plan_past_motion(&self, field: &PartitionReplayFrame, cell: [i16; 4]) -> Option<PastMotion> {
        let [_, past, x, y] = cell;
        let older = self.p_distances.iter().position(|&distance| {
            distance > 0 && field.poc - distance == i32::from(past)
        })? != 0;
        Some(PastMotion { older, vector: Vector { x, y } })
    }

    pub(super) fn p_plan_zero(&self, xy: [usize; 2], side: usize, past: PastMotion) -> Option<TemporalUnit> {
        fn predict<const N: usize, const C: usize, T: Copy + Into<i32>>(
            picture: &Picture<'_, T>, xy: [usize; 2], past: PastMotion,
        ) -> Option<TemporalUnit> {
            let motion = BudgetMotion { past, between: BMotion::from_past(past) };
            let planes = picture.budget_planes::<N, C>(xy, motion)?;
            fn samples<const N: usize>(plane: BudgetPlane<N>) -> Vec<u8> {
                plane.predicted.into_iter().flatten().map(|value| value as u8).collect()
            }
            let errors = [planes.y.prediction_error(), planes.cb.prediction_error(), planes.cr.prediction_error()];
            Some(past_skip(past, [samples(planes.y), samples(planes.cb), samples(planes.cr)],
                errors, errors.into_iter().sum()))
        }
        match side {
            8 => predict::<8, 4, _>(self, xy, past),
            16 => predict::<16, 8, _>(self, xy, past),
            32 => predict::<32, 16, _>(self, xy, past),
            _ => None,
        }
    }

    pub(super) fn render_p_plan(
        &self, field: &PartitionReplayFrame, xy: [usize; 2], side: usize, q: Quantization,
        preserve_mask: bool,
    ) -> Option<Tree> {
        let desc = field.plan_cell(xy)[0];
        let extent = ((desc >> 3) & 127) as usize;
        if extent < side && side > MIN_CU {
            let half = side / 2;
            let mut children = [None, None, None, None];
            for ((dx, dy), slot) in CHILDREN.into_iter().zip(&mut children) {
                let child = self.render_p_plan(field, [xy[0] + dx * half, xy[1] + dy * half], half, q, preserve_mask)?;
                *slot = Some(Box::new(child));
            }
            return Some(Tree::Split(children));
        }
        if side != extent {
            return None;
        }
        let keep = if preserve_mask { (desc as u16 >> 13) as u8 } else { 7 };
        let zero_residual = keep == 0 || !preserve_mask && desc & (1 << 13) != 0;
        let mut unit = match (desc >> 10) & 3 {
            0 => {
                let cell = field.uniform_p_plan(xy, [side; 2])?;
                let past = self.plan_past_motion(field, cell)?;
                if zero_residual {
                    self.p_plan_zero(xy, side, past)?
                } else {
                    let reference = self.past_reference(past)?;
                    let mut unit = self.p_fixed_motion(reference, xy, side, q, past.vector)?;
                    unit.older = past.older;
                    if desc & (1 << 12) != 0 && side > MIN_CU && split_settings().inter_depth() != 0 {
                        self.p_fixed_split(&mut unit, reference, xy, side, q, false);
                    }
                    unit
                }
            }
            shape @ (1 | 2) if side == CTU && split_settings().inter_depth() != 0 => {
                let horizontal = shape == 1;
                let mut rectangles = BRectangles {
                    horizontal, split: RectangleSplit::Equal, motion: [BMotion::COLOCATED; 2],
                };
                for (i, (origin, size)) in rectangles.areas(xy, side).into_iter().enumerate() {
                    let cell = field.uniform_p_plan(origin, size)?;
                    rectangles.motion[i] = BMotion::from_past(self.plan_past_motion(field, cell)?);
                }
                self.render_rectangles(xy, rectangles, (!zero_residual).then_some(q), [i64::MAX; 3])?
            }
            _ => return None,
        };
        if keep != 0 && keep != 7 {
            let remove = (0..3).fold(0, |removed, i| {
                let coded = unit.transform.as_ref().map_or_else(
                    || unit.blocks[i].coded(), |tree| tree.coded(i),
                );
                if coded && keep & (1 << i) == 0 { removed | (1 << i) } else { removed }
            });
            if remove != 0 {
                let prediction = if let Some(rectangles) = unit.b_rectangles.as_deref() {
                    self.render_rectangles(xy, *rectangles, None, [i64::MAX; 3])?
                } else {
                    self.p_plan_zero(xy, side, PastMotion { older: unit.older, vector: unit.vector })?
                };
                if unit.transform.is_some() {
                    unit.omit_split_residual(remove);
                }
                for (i, samples) in prediction.samples.into_iter().enumerate() {
                    if remove & (1 << i) != 0 {
                        unit.blocks[i].coefficients = None;
                        unit.samples[i] = samples;
                        unit.errors[i] = prediction.errors[i];
                    }
                }
            }
        }
        Some(Tree::Temporal(Box::new(unit)))
    }

    pub(super) fn mark_p_plan_depths(&mut self, tree: &Tree, [x, y]: [usize; 2], side: usize) {
        if let Tree::Split(children) = tree {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                self.mark_p_plan_depths(child.as_deref().unwrap(), [x + dx * half, y + dy * half], half);
            }
        } else {
            let depth = (self.coding_side / side).ilog2() as u8;
            for row in (y..y + side).step_by(MIN_CU) {
                let at = self.index(x, row);
                self.depths[at..at + side / MIN_CU].fill(depth);
            }
        }
    }

    pub(super) fn trace_p_plans(
        &mut self, xy: [usize; 2], q: Quantization, plans: [&PartitionReplayFrame; 2],
        contexts: &Contexts, range: u16, delta: Option<i32>,
    ) {
        let [x, y] = xy;
        let [width, height] = [self.planes[0].width, self.planes[0].height];
        if plans.iter().any(|frame| [frame.width, frame.height] != [width, height])
            || x + CTU > width || y + CTU > height
        {
            return;
        }
        let preserve_mask = crate::scoped_once!(bool, || crate::preset::tuning_var("R275_P_PLAN_MASK").as_deref() == Ok("1"));
        let [Some(mut before), Some(mut after)] = plans.map(|plan| self.render_p_plan(plan, xy, CTU, q, preserve_mask)) else {
            return;
        };
        const GRID: usize = CTU / MIN_CU;
        let saved = std::array::from_fn::<[u8; GRID], GRID, _>(|i| {
            let at = self.index(x, y + i * MIN_CU);
            self.depths[at..at + GRID].try_into().unwrap()
        });
        let scores = [&mut before, &mut after].map(|plan| {
            self.mark_p_plan_depths(plan, xy, CTU);
            let bits = contexts.count_inter_tree(range, self, xy, CTU, plan, delta);
            (bits, partition_errors(plan))
        });
        for (i, row) in saved.iter().enumerate() {
            let at = self.index(x, y + i * MIN_CU);
            self.depths[at..at + GRID].copy_from_slice(row);
        }
        eprintln!("R275_P_PLAN\t{}\t{x}\t{y}\t{scores:?}", plans[0].poc);
    }
}
