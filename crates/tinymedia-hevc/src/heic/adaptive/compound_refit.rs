use super::*;

#[derive(Clone, Copy)]
pub(super) struct CompoundRefit {
    pub(super) roles: u8,
    pub(super) single: bool,
    pub(super) rectangles: bool,
    pub(super) loss_milli: i64,
    pub(super) mean_weight: i64,
    pub(super) future_weight: i64,
    pub(super) shadow: bool,
    pub(super) trace: bool,
}

impl CompoundRefit {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let (policy, pictures) = crate::scoped_once!(Option<(CompoundRefit, Vec<u8>)>, || {
            let raw = crate::preset::tuning_var("R357_COMPOUND").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let mode = fields.next()?;
            let (single, rectangles) = match mode {
                "single" => (true, false),
                "rect" => (false, true),
                "both" => (true, true),
                _ => return None,
            };
            let mut number = |maximum| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(0, maximum));
            let policy = Self {
                roles,
                single,
                rectangles,
                loss_milli: number(2_000)?,
                mean_weight: number(400)?,
                future_weight: number(400)?,
                shadow: crate::preset::tuning_var_os("R357_COMPOUND_SHADOW").is_some(),
                trace: crate::preset::tuning_var_os("R357_COMPOUND_TRACE").is_some(),
            };
            let pictures = fields.map(str::parse).collect::<Result<Vec<u8>, _>>().ok()?;
            Some((policy, pictures))
        })?;
        (policy.roles & role != 0 && (pictures.is_empty() || pictures.contains(&poc))).then_some(policy)
    }
}

pub(super) fn single_reference_motion(mut motion: BMotion, keep: usize) -> BMotion {
    motion.lists = 1 << keep;
    motion.indices[1 - keep] = 0;
    motion.vectors[1 - keep] = Vector::ZERO;
    motion
}

#[derive(Clone, Copy)]
pub(super) struct CompoundLayout {
    pub(super) states: [usize; 2],
    pub(super) horizontal: Option<bool>,
}

pub(super) struct CompoundEdit {
    pub(super) unit: Box<TemporalUnit>,
    pub(super) layout: CompoundLayout,
    pub(super) position: [usize; 2],
    pub(super) size: usize,
    pub(super) path: Vec<usize>,
    pub(super) loss: [i64; 3],
    pub(super) predicted_gain: i64,
    pub(super) dependent_gain: i64,
}

pub(super) fn compound_errors<const N: usize>(
    source: &[[i32; N]; N], predictions: [&[[i32; N]; N]; 3], mean_weight: i64,
) -> [[i64; 4]; 3] {
    predictions.map(|prediction| {
        let mut error = [0; 4];
        for y in (0..N).step_by(4) {
            for x in (0..N).step_by(4) {
                let (mut sse, mut sum) = (0, 0);
                for row in y..y + 4 {
                    for column in x..x + 4 {
                        let difference = i64::from(source[row][column] - prediction[row][column]);
                        sse += difference * difference;
                        sum += difference;
                    }
                }
                let quadrant = 2 * usize::from(y >= N / 2) + usize::from(x >= N / 2);
                error[quadrant] += sse + sum * sum * mean_weight / (100 * 16);
            }
        }
        error
    })
}

pub(super) fn compound_layouts(
    errors: [[i64; 4]; 3], policy: CompoundRefit, allow_rectangles: bool,
) -> Vec<(CompoundLayout, i64)> {
    let baseline: i64 = errors[0].into_iter().sum();
    let mut choices = Vec::with_capacity(4);
    if policy.single {
        for (index, error) in errors.iter().enumerate().skip(1) {
            let gain = baseline - error.iter().sum::<i64>();
            if gain > 0 {
                choices.push((CompoundLayout { states: [index; 2], horizontal: None }, gain));
            }
        }
    }
    if policy.rectangles && allow_rectangles {
        for horizontal in [true, false] {
            let partitions = if horizontal { [[0, 1], [2, 3]] } else { [[0, 2], [1, 3]] };
            let two = partitions.map(|[a, b]| {
                (0..3).map(|i| (errors[i][a] + errors[i][b], i)).min().unwrap()
            });
            let [(first_error, first), (second_error, second)] = two;
            if first != second {
                choices.push((CompoundLayout { states: [first, second], horizontal: Some(horizontal) },
                    baseline - first_error - second_error));
            }
        }
    }
    choices
}

pub(super) fn merge_compound_planes<const N: usize>(
    samples: [&[[i32; N]; N]; 2], horizontal: Option<bool>,
) -> [[i32; N]; N] {
    std::array::from_fn(|y| std::array::from_fn(|x| {
        samples[usize::from(horizontal.is_some_and(|h| (if h { y } else { x }) >= N / 2))][y][x]
    }))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn compound_luma<const N: usize>(
        &self, origin: [usize; 2], motion: BMotion,
    ) -> Option<[[[i32; N]; N]; 3]> {
        let refs = self.selected_b_references(self.bi?, motion.indices);
        let first = self.reference_filter(origin, N, motion.vectors[0], false)?
            .predict_internal::<N>(self.motion_reference(refs[0]).luma(), self.planes[0].stride);
        let second = self.reference_filter(origin, N, motion.vectors[1], false)?
            .predict_internal::<N>(self.motion_reference(refs[1]).luma(), self.planes[0].stride);
        let both = std::array::from_fn(|y| std::array::from_fn(|x| {
            ((first[y][x] + second[y][x] + 64) >> 7).clamp(0, 255)
        }));
        let single = |data: [[i32; N]; N]| data.map(|row| row.map(|value| ((value + 32) >> 6).clamp(0, 255)));
        Some([both, single(first), single(second)])
    }

    pub(super) fn render_compound_edit<const N: usize, const C: usize, const K: usize>(
        &self, origin: [usize; 2], old: &TemporalUnit, q: Quantization,
        luma: &[[[i32; N]; N]; 3], layout: CompoundLayout, motions: [BMotion; 3],
        wrap_y: fn(CoeffBuf<N>) -> Coefficients,
        wrap_c: fn(CoeffBuf<C>) -> Coefficients,
        split_chroma: fn(CoeffBuf<K>) -> Coefficients,
    ) -> Option<TemporalUnit> {
        let choices = layout.states.map(|state| motions[state]);
        let chroma = |p: usize| {
            let xy = origin.map(|value| value / 2);
            let predict = |motion: BMotion| {
                self.b_plane_prediction::<C>(p, xy, self.selected_b_references(self.bi.unwrap(), motion.indices),
                                             motion.vectors, motion.lists)
            };
            let first = predict(choices[0])?;
            let second = if layout.horizontal.is_some() { predict(choices[1])? } else { first };
            Some(BudgetPlane::new(self.planes[p].source_block(xy[0], xy[1]),
                merge_compound_planes([&first, &second], layout.horizontal)))
        };
        let planes = InterBudgetPlanes {
            y: BudgetPlane::new(self.planes[0].source_block(origin[0], origin[1]),
                merge_compound_planes(layout.states.map(|state| &luma[state]), layout.horizontal)),
            cb: chroma(1)?,
            cr: chroma(2)?,
        };
        let motion = BudgetMotion {
            past: PastMotion { vector: choices[0].vectors[0], older: false },
            between: choices[0],
        };
        let mut unit = if old.transform.is_some() && N >= 16 {
            planes.split_transform(q, self.options, motion, wrap_c, split_chroma, None)?
        } else {
            planes.solve(q, self.options, motion, wrap_y, wrap_c)
        };
        if let Some(horizontal) = layout.horizontal {
            unit.b_rectangles = Some(Box::new(BRectangles {
                horizontal, split: RectangleSplit::Equal, motion: choices,
            }));
        }
        Some(unit)
    }

    pub(super) fn collect_compound_edits<const N: usize, const C: usize, const K: usize>(
        &self, old: &TemporalUnit, position: [usize; 2], path: &[usize], q: Quantization,
        policy: CompoundRefit, poc: u8, dependents: Option<&DependentTiles>, boundary_protected: bool,
        edits: &mut Vec<CompoundEdit>, wrap_y: fn(CoeffBuf<N>) -> Coefficients,
        wrap_c: fn(CoeffBuf<C>) -> Coefficients, split_chroma: fn(CoeffBuf<K>) -> Coefficients,
    ) {
        let motion = old.b_motion();
        let Some(luma) = self.compound_luma::<N>(position, motion) else { return; };
        let source = self.planes[0].source_block::<N>(position[0], position[1]);
        let errors = compound_errors(&source, luma.each_ref(), policy.mean_weight);
        let shapes = compound_layouts(errors, policy, N >= 16);
        let log = |layout: CompoundLayout, gain: i64, stage: &str| {
            if policy.trace {
                eprintln!("R357_CHOICE\t{poc}\t{}\t{}\t{N}\t{:?}\t{:?}\t{gain}\t{stage}",
                    position[0], position[1], layout.states, layout.horizontal);
            }
        };
        if shapes.is_empty() {
            log(CompoundLayout { states: [0, 0], horizontal: None }, 0, "unchanged");
            return;
        }
        let motions = [motion, single_reference_motion(motion, 0), single_reference_motion(motion, 1)];
        let allowance = (N * N) as i64 * policy.loss_milli / 1_000;
        for (layout, predicted_gain) in shapes {
            let Some(unit) = self.render_compound_edit(position, old, q, &luma, layout, motions, wrap_y, wrap_c, split_chroma) else {
                log(layout, predicted_gain, "unavailable");
                continue;
            };
            let loss: [i64; 3] = std::array::from_fn(|i| unit.errors[i] - old.errors[i]);
            if loss[0] > allowance || loss[1..].iter().any(|&error| error > allowance / 4) {
                log(layout, predicted_gain, "sse");
                continue;
            }
            if boundary_protected && !preserves_intra_boundary(old, &unit, N) {
                log(layout, predicted_gain, "intra");
                continue;
            }
            let [total, worst] = luma_structure_loss(&source, &old.samples[0], &unit.samples[0]);
            if total > 1800 * (N * N) as i64 / 64 || worst > 5400
                || luma_low_pass_loss(&source, &old.samples[0], &unit.samples[0]) > allowance
            {
                log(layout, predicted_gain, "structure");
                continue;
            }
            let dependent_gain = dependents.map_or(0, |tiles| {
                dependent_luma_rate::<N>(tiles, position, &old.samples[0], &unit.samples[0])
            });
            log(layout, predicted_gain, "syntax");
            edits.push(CompoundEdit { unit: Box::new(unit), layout, position, size: N,
                path: path.to_vec(), loss, predicted_gain, dependent_gain });
        }
    }

    pub(super) fn refit_compound(
        &mut self, tree: &mut Tree, origin: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, policy: CompoundRefit, poc: u8,
        dependents: Option<&DependentTiles>,
    ) {
        if self.b_weight != 8 || self.b_spatial.is_empty() { return; }
        let mut edits = Vec::new();
        visit_small_inter(tree, origin, CTU, &mut Vec::new(), &mut |unit, position, side, path| {
            if unit.lists != 3 || !unit.coded() || unit.b_rectangles.is_some()
                || position[0] + side > self.planes[0].width || position[1] + side > self.planes[0].height
            {
                return;
            }
            let protected = later_intra_in_tree(tree, path);
            match side {
                8 => self.collect_compound_edits::<8, 4, 4>(unit, position, path, q, policy, poc,
                    dependents, protected, &mut edits, Coefficients::N8, Coefficients::N4, Coefficients::N4),
                16 => self.collect_compound_edits::<16, 8, 4>(unit, position, path, q, policy, poc,
                    dependents, protected, &mut edits, Coefficients::N16, Coefficients::N8, Coefficients::N4),
                32 => self.collect_compound_edits::<32, 16, 8>(unit, position, path, q, policy, poc,
                    dependents, protected, &mut edits, Coefficients::N32, Coefficients::N16, Coefficients::N8),
                _ => (),
            }
        });
        if edits.is_empty() { return; }
        let count = |picture: &Self, tree: &mut Tree| {
            let mut snapshot = contexts.snapshot_inter_tree(origin, CTU);
            let mut counter = Cabac::counter(range);
            let mut delta = delta;
            snapshot.tree(&mut counter, picture, origin[0], origin[1], CTU, tree, &mut delta);
            counter.bits_q8(range)
        };
        let mut incumbent = count(self, tree);
        let mut edits = edits.into_iter().peekable();
        while let Some(first) = edits.next() {
            let path = first.path.clone();
            let mut next = Some(first);
            let mut best = None::<(i64, i64, CompoundEdit)>;
            while let Some(mut edit) = next {
                std::mem::swap(small_inter_at(tree, &path), &mut edit.unit);
                let bits = count(self, tree);
                std::mem::swap(small_inter_at(tree, &path), &mut edit.unit);
                let saved = incumbent - bits;
                let [y, cb, cr] = edit.loss;
                let future = edit.dependent_gain * policy.future_weight / 100;
                let merit = q.lambda * (saved + future) - 256 * (2 * y + cb + cr);
                let admissible = saved >= 256 && merit > 0;
                if policy.trace {
                    eprintln!("R357_RATE\t{poc}\t{}\t{}\t{}\t{:?}\t{:?}\t{}\t{saved}\t{future}\t{y}\t{cb}\t{cr}\t{admissible}",
                        edit.position[0], edit.position[1], edit.size, edit.layout.states,
                        edit.layout.horizontal, edit.predicted_gain);
                }
                if admissible && best.as_ref().is_none_or(|(previous, _, _)| merit > *previous) {
                    best = Some((merit, bits, edit));
                }
                next = edits.next_if(|next| next.path == path);
            }
            if let Some((_, after, edit)) = best {
                if policy.trace {
                    eprintln!("R357_WIN\t{poc}\t{}\t{}\t{}\t{:?}\t{}",
                        edit.position[0], edit.position[1], edit.size, edit.layout.horizontal, incumbent-after);
                }
                if !policy.shadow {
                    incumbent = after;
                    self.write_inter_neighbours(edit.position, edit.size, Some(&edit.unit));
                    let unit = &edit.unit;
                    let regions = unit.b_rectangles.as_ref().map_or_else(
                        || [((edit.position, [edit.size; 2]), unit.b_motion()); 2],
                        |rectangles| {
                            let [a, b] = rectangles.areas(edit.position, edit.size);
                            [(a, rectangles.motion[0]), (b, rectangles.motion[1])]
                        },
                    );
                    let parts = if unit.b_rectangles.is_some() { 2 } else { 1 };
                    for (([x, y], [width, height]), motion) in regions.into_iter().take(parts) {
                        for row in (y..y + height).step_by(MIN_CU) {
                            let start = self.index(x, row);
                            self.b_spatial[start..start + width / MIN_CU].fill(Some(motion));
                        }
                    }
                    *small_inter_at(tree, &path) = edit.unit;
                }
            }
        }
    }
}

#[test]
fn rectangle_choices_use_a_common_reference_when_a_half_has_no_gain() {
    let policy = CompoundRefit { roles: 2, single: true, rectangles: true, loss_milli: 0,
        mean_weight: 0, future_weight: 0, shadow: false, trace: false };
    let choices = compound_layouts([[10; 4], [1, 1, 32, 32], [25; 4]], policy, true);
    assert_eq!(choices.len(), 1);
    let (layout, gain) = choices[0];
    assert_eq!((layout.states, layout.horizontal, gain), ([1, 0], Some(true), 18));
    let raster = merge_compound_planes([&[[1; 16]; 16], &[[0; 16]; 16]], layout.horizontal);
    assert_eq!(raster[7], [1; 16]);
    assert_eq!(raster[8], [0; 16]);
}
