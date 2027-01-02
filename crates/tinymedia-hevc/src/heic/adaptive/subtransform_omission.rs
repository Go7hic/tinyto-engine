use super::*;

#[derive(Clone, Copy)]
pub(super) struct SubtransformOmission {
    pub(super) min_bits: i64,
    pub(super) loss_milli: [i64; 2],
    pub(super) structure: i64,
    pub(super) rate_percent: i64,
    pub(super) test_omission: bool,
    pub(super) trace: bool,
}

impl SubtransformOmission {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let (roles, policy, pictures) = crate::scoped_once!(Option<(u8, SubtransformOmission, Vec<u8>)>, || {
            let raw = crate::preset::tuning_var("R276_SUBTRANSFORM").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let mut number = |min, max| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(min, max));
            let policy = Self {
                min_bits: number(8, 512)?,
                loss_milli: [number(0, 4_000)?, number(0, 4_000)?],
                structure: number(0, 20_000)?,
                rate_percent: number(40, 400)?,
                test_omission: fields.next() != Some("split"),
                trace: crate::preset::tuning_var("R276_SUBTRANSFORM_TRACE").as_deref() == Ok("1"),
            };
            let pictures = crate::preset::tuning_var("R276_SUBTRANSFORM_PICTURES").ok().map_or_else(Vec::new, |positions|
                positions.split(',').map(|poc| poc.parse().expect("transform trial picture")).collect());
            Some((roles, policy, pictures))
        })?;
        (role & roles != 0 && (pictures.is_empty() || pictures.contains(&poc))).then_some(policy)
    }
}

impl TemporalUnit {
    pub(super) fn omit_luma_quadrants(&mut self, mask: u8) {
        let tree = self.transform.as_mut().unwrap();
        let TransformTree::Split { children, .. } = tree.as_mut() else { unreachable!() };
        for (index, child) in children.iter_mut().enumerate() {
            if mask & (1 << index) != 0 {
                child.clear_residual_planes(1);
            }
        }
        if (0..3).all(|plane| !tree.coded(plane)) {
            self.transform = None;
            for block in &mut self.blocks {
                block.coefficients = None;
            }
        }
    }
}

#[test]
fn omitting_luma_quadrants_keeps_chroma_and_unselected_luma() {
    let block = Block {
        coefficients: Some(Coefficients::N4(CoeffBuf::new([[1, 0, 0, 0], [0; 4], [0; 4], [0; 4]]))),
        scan: Scan::Diagonal,
        skip: false,
    };
    let mut unit = past_skip(PastMotion::default(), [Vec::new(), Vec::new(), Vec::new()], [0; 3], 0);
    let children = Box::new(std::array::from_fn(|_| {
        TransformTree::Leaf([Some(block.clone()), Some(block.clone()), None])
    }));
    unit.transform = Some(Box::new(TransformTree::Split { children, chroma: [None, None] }));
    unit.omit_luma_quadrants(0b0101);
    let TransformTree::Split { children, .. } = unit.transform.as_deref().unwrap() else { unreachable!() };
    for (i, child) in children.iter().enumerate() {
        assert_eq!(child.coded(0), i % 2 != 0);
        assert!(child.coded(1));
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_subtransform_omission(
        &mut self, tree: &mut Tree, xy: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, policy: SubtransformOmission, poc: u8,
    ) {
        let Tree::Temporal(unit) = tree else { return; };
        if unit.partition.is_some() || unit.b_rectangles.is_some()
            || xy[0] + CTU > self.planes[0].width || xy[1] + CTU > self.planes[0].height
            || !unit.transform.as_ref().map_or_else(|| unit.blocks[0].coded(), |tree| tree.coded(0))
        {
            return;
        }
        let count = |candidate: &mut Tree| {
            contexts.count_inter_tree(range, self, xy, CTU, candidate, delta)
        };
        let before = count(&mut Tree::Temporal(unit.clone()));
        if before < policy.min_bits { return; }

        const HALF: usize = CTU / 2;
        let motion = BudgetMotion::new(unit);
        let Some(planes) = self.budget_planes::<CTU, HALF>(xy, motion) else { return; };
        let split = if matches!(unit.transform.as_deref(), Some(TransformTree::Split { .. })) {
            (**unit).clone()
        } else {
            let Some(trial) = planes.split_transform(
                q, self.options, motion, Coefficients::N16, Coefficients::N8, None,
            ) else { return; };
            trial
        };
        let Some(TransformTree::Split { children, .. }) = split.transform.as_deref() else { return; };
        let allowed = |area: usize, chroma: bool| area as i64 * policy.loss_milli[usize::from(chroma)] / 1000;
        if (1..3).any(|i| split.errors[i] - unit.errors[i] > allowed(HALF * HALF, true)) {
            return;
        }
        let sse = |pixels: &[u8], dx: usize, dy: usize| {
            let mut total = 0;
            for y in dy * HALF..(dy + 1) * HALF {
                for x in dx * HALF..(dx + 1) * HALF {
                    total += i64::from(planes.y.source[y][x] - i32::from(pixels[y * CTU + x])).pow(2);
                }
            }
            total
        };
        let mut available = 0u8;
        let mut error_change = [0i64; 4];
        if policy.test_omission {
            for (i, (dx, dy)) in CHILDREN.into_iter().enumerate() {
                if !children[i].coded(0) { continue; }
                let prediction_error = planes.y.quadrant::<HALF>(dx, dy).prediction_error();
                if prediction_error <= sse(&unit.samples[0], dx, dy) + allowed(HALF * HALF, false) {
                    available |= 1 << i;
                    error_change[i] = prediction_error - sse(&split.samples[0], dx, dy);
                }
            }
        }
        let mut winner = None;
        let mut best = 0;
        let mut mask = available;
        let old_errors = unit.errors;
        loop {
            let change = error_change.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, &change)| change).sum::<i64>();
            let trial_errors = [split.errors[0] + change, split.errors[1], split.errors[2]];
            let [y, cb, cr] = std::array::from_fn(|i| trial_errors[i] - old_errors[i]);
            if y <= allowed(CTU * CTU, false) {
                let mut trial = Box::new(split.clone());
                if mask != 0 { trial.omit_luma_quadrants(mask); }
                let mut trial_tree = Tree::Temporal(trial);
                let saved = before - count(&mut trial_tree);
                let score = saved * q.lambda * policy.rate_percent - (2 * y + cb + cr) * 100;
                if saved >= 2 && score > best {
                    let Tree::Temporal(mut trial) = trial_tree else { unreachable!() };
                    for (index, (dx, dy)) in CHILDREN.into_iter().enumerate() {
                        if mask & (1 << index) == 0 { continue; }
                        for y in dy * HALF..(dy + 1) * HALF {
                            let x = dx * HALF;
                            let start = y * CTU + x;
                            for (pixel, &predictor) in trial.samples[0][start..start + HALF].iter_mut()
                                .zip(&planes.y.predicted[y][x..x + HALF])
                            {
                                *pixel = predictor as u8;
                            }
                        }
                    }
                    let [structure, peak] = luma_structure_loss(
                        &planes.y.source, &unit.samples[0], &trial.samples[0],
                    );
                    if structure <= 16 * policy.structure && peak <= 3 * policy.structure {
                        best = score;
                        trial.errors = trial_errors;
                        trial.cost = (unit.cost + y + cb + cr - saved * q.lambda)
                            .max(trial_errors.iter().sum());
                        winner = Some((trial, mask, saved, [y, cb, cr]));
                    }
                }
            }
            if mask == 0 { break; }
            mask = (mask - 1) & available;
        }
        if let Some((winner, mask, saved, error)) = winner {
            if policy.trace {
                eprintln!("R276_SUBTRANSFORM\t{poc}\t{}\t{}\t{mask}\t{saved}\t{error:?}", xy[0], xy[1]);
            }
            self.write_inter_neighbours(xy, CTU, Some(&winner));
            *unit = winner;
        }
    }
}
