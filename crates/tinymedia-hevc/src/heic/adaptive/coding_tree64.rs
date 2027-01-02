use super::*;

pub(super) const WIDE_CTU: usize = 2 * CTU;

pub(in crate::heic) fn video_coding_side() -> usize {
    crate::scoped_once!(usize, || {
        if crate::preset::tuning_var("R250_CTU").as_deref() == Ok("64") { WIDE_CTU } else { CTU }
    })
}

pub(in crate::heic) fn suppress_video_sao() -> bool {
    (video_coding_side() == WIDE_CTU && wide_sao_rate().is_none() && FullSaoPolicy::configured().is_none())
        || crate::scoped_once!(bool, || crate::preset::tuning_var("R250_NO_SAO").as_deref() == Ok("1"))
}

pub(super) fn wide_sao_rate() -> Option<i64> {
    if !cfg!(r148_record_bins) { return None; }
    crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R250_SAO64").ok()?.parse::<i64>().ok().map(|rate| rate.clamp(1, 500)))
}

pub(super) struct WideSaoPicture {
    pub(super) header_bytes: usize,
    pub(super) syntax: [Context; 2],
    pub(super) lambda: i64,
    pub(super) roots: Vec<([usize; 2], std::ops::Range<usize>)>,
}


impl WideSaoPicture {
    pub(super) fn rewrite<T: Copy + Into<i32>>(
        &self, source: &Bits, header_prefix: Option<Bits>, kind: u8, record: &[u8], plane: &Plane<'_, T>, decoded: &mut [u8],
    ) -> Result<Vec<u8>, WriteError> {
        if let Some(header_prefix) = header_prefix {
            let columns = plane.stride.div_ceil(WIDE_CTU);
            let rows = plane.rows.div_ceil(WIDE_CTU);
            let mut substreams = Vec::with_capacity(rows);
            let mut saved_syntax = self.syntax;
            let mut row_bits = Bits::default();
            let mut cabac = Cabac::new(&mut row_bits);
            let [mut merge, mut ty] = self.syntax;
            for (xy, decisions) in &self.roots {
                let [x, y] = *xy;
                let col = x / WIDE_CTU;
                let row = y / WIDE_CTU;
                if col == 0 && row > 0 {
                    [merge, ty] = if columns >= 2 { saved_syntax } else { self.syntax };
                }
                let (band, gain) = ChromaSaoBand::select_region(plane, decoded, *xy, self.lambda, WIDE_CTU);
                let offset = if gain > 2 * self.lambda && band.offsets != [0; 4] {
                    band.apply_region(decoded, plane.stride, plane.rows, *xy, WIDE_CTU);
                    SampleOffset::Band(band.start, band.offsets)
                } else {
                    SampleOffset::None
                };
                write_sample_offsets(&mut cabac, [&mut merge, &mut ty], x, y, offset, 8, None);
                cabac.replay_decisions(&record[decisions.clone()]);
                if col == 1 {
                    saved_syntax = [merge, ty];
                }
                let last_col = col + 1 == columns;
                let last = last_col && row + 1 == rows;
                cabac.terminate(last);
                if last_col {
                    if !last {
                        cabac.terminate(true);
                    }
                    cabac.finish();
                    row_bits.align();
                    substreams.push(std::mem::take(&mut row_bits.bytes));
                    row_bits = Bits::default();
                    cabac = Cabac::new(&mut row_bits);
                }
            }
            return picture_sample_wpp(header_prefix, &substreams, kind);
        }
        let mut output = Bits::default();
        output.bytes.extend_from_slice(&source.bytes[..self.header_bytes]);
        let mut cabac = Cabac::new(&mut output);
        let [mut merge, mut ty] = self.syntax;
        for (xy, decisions) in &self.roots {
            let [x, y] = *xy;
            let (band, gain) = ChromaSaoBand::select_region(plane, decoded, *xy, self.lambda, WIDE_CTU);
            let offset = if gain > 2 * self.lambda && band.offsets != [0; 4] {
                band.apply_region(decoded, plane.stride, plane.rows, *xy, WIDE_CTU);
                SampleOffset::Band(band.start, band.offsets)
            } else {
                SampleOffset::None
            };
            write_sample_offsets(&mut cabac, [&mut merge, &mut ty], x, y, offset, 8, None);
            cabac.replay_decisions(&record[decisions.clone()]);
            cabac.terminate(x + WIDE_CTU >= plane.stride && y + WIDE_CTU >= plane.rows);
        }
        cabac.finish();
        picture_sample(output, kind)
    }
}

pub(super) fn coding_patches([width, height]: [usize; 2], side: usize) -> impl Iterator<Item = ([usize; 2], [usize; 2], bool)> {
    (0..height).step_by(side).flat_map(move |top| {
        (0..width).step_by(side).flat_map(move |left| {
            let patches = if side == WIDE_CTU { 4 } else { 1 };
            let right = (left + side).min(width);
            let bottom = (top + side).min(height);
            CHILDREN.into_iter().take(patches).filter_map(move |(dx, dy)| {
                let [x, y] = [left + dx * CTU, top + dy * CTU];
                (x < right && y < bottom).then_some((
                    [left, top], [x, y], x + CTU >= right && y + CTU >= bottom,
                ))
            })
        })
    })
}

pub(super) struct WideQuantizers(pub(super) [u8; (WIDE_CTU / MIN_CU).pow(2)]);

impl WideQuantizers {
    pub(super) const ROW: usize = WIDE_CTU / MIN_CU;

    pub(super) fn new(qp: u8) -> Self {
        Self([qp; (WIDE_CTU / MIN_CU).pow(2)])
    }

    pub(super) fn adjacent(&self, [x, y]: [usize; 2], previous: u8) -> [u8; 2] {
        let x = x % WIDE_CTU / MIN_CU;
        let y = y % WIDE_CTU / MIN_CU;
        [
            if x == 0 { previous } else { self.0[y * Self::ROW + x - 1] },
            if y == 0 { previous } else { self.0[(y - 1) * Self::ROW + x] },
        ]
    }

    pub(super) fn predict(&self, xy: [usize; 2], previous: u8) -> u8 {
        let [left, above] = self.adjacent(xy, previous);
        (left + above).div_ceil(2)
    }

    pub(super) fn record(&mut self, [x, y]: [usize; 2], inner: [u8; 16]) {
        let x = x % WIDE_CTU / MIN_CU;
        let y = y % WIDE_CTU / MIN_CU;
        for (row, qps) in inner.chunks_exact(CTU / MIN_CU).enumerate() {
            let start = (y + row) * Self::ROW + x;
            self.0[start..start + qps.len()].copy_from_slice(qps);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct WideBPolicy {
    pub(super) roles: u8,
    pub(super) span: u32,
    pub(super) quality: SkipDistortion,
    pub(super) structure_limit: Option<i64>,
    pub(super) past_only: bool,
    pub(super) trace: bool,
}

#[derive(Clone, Copy)]
pub(super) struct WideResidualPolicy {
    pub(super) roles: u8,
    pub(super) span: u32,
    pub(super) prediction_limit: i64,
    pub(super) error_limits: [i64; 2],
    pub(super) bit_limit: i64,
    pub(super) qp_step: i8,
    pub(super) trace: bool,
}

impl WideResidualPolicy {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        (crate::scoped_once!(Option<WideResidualPolicy>, || {
            let raw = crate::preset::tuning_var("R256_WIDE_RESIDUAL").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let span = fields.next()?.parse::<u32>().ok()?.clamp(2, 32);
            let mut number = |min, max| {
                fields.next()?.parse::<i64>().ok().filter(|value| (min..=max).contains(value))
            };
            let prediction_limit = number(1_000, 100_000)?;
            let error_limits = [number(250, 8_000)?, number(250, 8_000)?];
            let bit_limit = number(8, 2_048)?;
            let qp_step = match fields.next() {
                Some(value) => value.parse::<i8>().ok().filter(|step| (-2..=2).contains(step))?,
                None => 0,
            };
            if fields.next().is_some() {
                return None;
            }
            Some(Self {
                roles, span, prediction_limit, error_limits, bit_limit, qp_step,
                trace: crate::preset::tuning_var_os("R256_WIDE_TRACE").is_some(),
            })
        })).filter(|policy| policy.roles & role != 0)
    }
}

#[cfg(test)]
#[test]
fn wide_patches_end_each_partial_root_once() {
    let patches: Vec<_> = coding_patches([88, 88], WIDE_CTU).collect();
    assert_eq!(patches, vec![
        ([0, 0], [0, 0], false), ([0, 0], [32, 0], false),
        ([0, 0], [0, 32], false), ([0, 0], [32, 32], true),
        ([64, 0], [64, 0], false), ([64, 0], [64, 32], true),
        ([0, 64], [0, 64], false), ([0, 64], [32, 64], true),
        ([64, 64], [64, 64], true),
    ]);
}

#[cfg(test)]
#[test]
fn wide_quantizers_predict_from_the_parent_root() {
    let mut history = WideQuantizers::new(19);
    history.record([0, 0], [20; 16]);
    history.record([32, 0], [25; 16]);
    history.record([0, 32], [22; 16]);
    assert_eq!(history.predict([32, 32], 22), 24);
    assert_eq!(history.predict([64, 0], 27), 27);
}

impl WideBPolicy {
    pub(super) fn for_p() -> Option<Self> {
        (crate::scoped_once!(Option<WideBPolicy>, || Self::read("R272_WIDE_P", 2, true, "R272_WIDE_P_STRUCTURE")))
            .filter(|policy| policy.roles != 0)
    }

    pub(super) fn for_role(role: u8) -> Option<Self> {
        let policy = if role == 2 {
            crate::scoped_once!(Option<WideBPolicy>, || {
                Self::read("R254_WIDE_ANCHOR", 2, true, "R253_WIDE_STRUCTURE")
            })
        } else {
            crate::scoped_once!(Option<WideBPolicy>, || {
                Self::read("R250_WIDE_B", 12, false, "R253_WIDE_STRUCTURE")
            })
        };
        policy.filter(|policy| policy.roles & role != 0)
    }

    pub(super) fn read(setting: &str, role_mask: u8, past_only: bool, structure: &str) -> Option<Self> {
        let raw = crate::preset::tuning_var(setting).ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & role_mask;
        let span = fields.next()?.parse::<u32>().ok()?.clamp(2, 32);
        let mut mse = || fields.next()?.parse::<i64>().ok().filter(|v| (500..=16000).contains(v));
        let mean_milli = [mse()?, mse()?];
        let tile_milli = [mse()?, mse()?];
        if fields.next().is_some() { return None; }
        let quality = SkipDistortion { mean_milli, tile_milli, tile_bias_milli: [0; 2] };
        let structure_limit = crate::preset::tuning_var(structure).ok()
            .and_then(|value| value.parse::<i64>().ok())
            .filter(|value| (1..=200).contains(value));
        Some(Self {
            roles, span, quality, structure_limit, past_only,
            trace: crate::preset::tuning_var_os("R250_WIDE_TRACE").is_some(),
        })
    }

    pub(super) fn accepts_distances(self, first: i32, second: i32) -> bool {
        first > 0 && if self.past_only {
            second > 0 && first.max(second) as u32 <= self.span
        } else {
            second < 0 && first.abs_diff(second) <= self.span
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn wide_p_candidate(&self, xy: [usize; 2], policy: WideBPolicy, contexts: &Contexts) -> Option<TemporalUnit> {
        let [x, y] = xy;
        let [distance, _] = self.p_distances;
        if distance <= 0 || distance.unsigned_abs() > policy.span
            || CHILDREN.into_iter().any(|(dx, dy)| self.block_copies(x + dx * CTU, y + dy * CTU).mask() != 0)
        {
            return None;
        }
        let state = contexts.predicted.as_ref()?.motion.as_ref()?;
        let count = self.p_merge_count;
        state.merge_past(x, y, WIDE_CTU, count).into_iter().take(count)
            .filter_map(|past| {
                let motion = BMotion { vectors: [past.vector, Vector::ZERO], indices: [0; 2], lists: 1 };
                self.render_wide_skip(xy, past, motion, policy)
            })
            .min_by_key(|unit| unit.cost)
    }

    pub(super) fn wide_b_candidate(&self, xy: [usize; 2], policy: WideBPolicy, contexts: &Contexts) -> Option<TemporalUnit> {
        let distances = self.bi_distance?;
        let [[past, _], [future, _]] = distances;
        let [x, y] = xy;
        let luma = &self.planes[0];
        if !policy.accepts_distances(past, future) || self.b_weight != 8
            || x + WIDE_CTU > luma.width || y + WIDE_CTU > luma.height
            || CHILDREN.into_iter().any(|(dx, dy)| self.block_copies(x + dx * CTU, y + dy * CTU).mask() != 0)
        {
            return None;
        }
        let motion_state = contexts.predicted.as_ref()?.motion.as_ref()?;
        let count = self.b_merge_count;
        let temporal = self.temporal_merge_candidate(xy, WIDE_CTU);
        motion_state.merge_b(x, y, WIDE_CTU, count, distances, temporal).into_iter().take(count)
            .filter_map(|motion| self.render_wide_skip(xy, PastMotion { vector: motion.vectors[0], older: false }, motion, policy))
            .min_by_key(|unit| unit.cost)
    }

    pub(super) fn wide_residual_candidate(
        &self, xy: [usize; 2], policy: WideResidualPolicy, q: Quantization,
        contexts: &Contexts, range: u16, qp_delta: Option<i32>, poc: u8,
    ) -> Option<TemporalUnit> {
        let distances = self.bi_distance?;
        let [[past, _], [other, _]] = distances;
        let span = if other > 0 { past.max(other) as u32 } else { past.abs_diff(other) };
        if past <= 0 || other == 0 || span > policy.span || self.b_weight != 8 {
            return None;
        }
        let state = contexts.predicted.as_ref()?.motion.as_ref()?;
        let count = self.b_merge_count;
        let temporal = self.temporal_merge_candidate(xy, WIDE_CTU);
        let candidates = state.merge_b(xy[0], xy[1], WIDE_CTU, count, distances, temporal);
        let tiles = CHILDREN.map(|(dx, dy)| [xy[0] + dx * CTU, xy[1] + dy * CTU]);
        let merges = &candidates[..count];
        let measure = |motion: BMotion| {
            let past = PastMotion { vector: motion.vectors[0], older: false };
            if !tiles.into_iter().all(|tile| {
                self.inter_prediction_for_motion(tile, CTU, past, motion).is_some_and(|(reference, prediction)| {
                    self.wide_b_prefilter(tile, reference, &prediction, policy.prediction_limit)
                })
            }) {
                return None;
            }
            let unit = self.render_wide_residual(tiles, motion, q, policy)?;
            let [y, cb, cr] = unit.errors;
            let mut tree = Tree::Temporal(Box::new(unit));
            let bits = contexts.count_inter_tree(range, self, xy, WIDE_CTU, &mut tree, qp_delta);
            let Tree::Temporal(unit) = tree else { unreachable!() };
            (bits <= policy.bit_limit).then_some((unit, bits, bits * q.lambda + 2 * y + cb + cr))
        };
        let best = merges.iter().copied().filter_map(measure).min_by_key(|(_, _, score)| *score);
        #[cfg(r289_wide_motion)]
        let best = if let Some(settings) = SharedWideMotion::for_picture(poc)
            .filter(|settings| settings.minimum_saving.is_none() || best.is_some())
        {
            let extra = self.shared_wide_motions(xy, tiles, merges, q, settings);
            let alternative = extra.into_iter().filter_map(measure).filter(|(unit, bits, score)| {
                if let Some((old, old_bits, old_score)) = &best {
                    if score >= old_score { return false; }
                    if let Some(minimum) = settings.minimum_saving {
                        return old_bits - bits >= minimum && unit.errors.iter().zip(old.errors)
                            .all(|(&error, old_error)| error <= old_error);
                    }
                }
                true
            }).min_by_key(|(_, _, score)| *score);
            alternative.or(best)
        } else {
            best
        };
        let (unit, bits, _) = best?;
        if policy.trace {
            eprintln!("R256_WIDE_RESIDUAL\t{poc}\t{}\t{}\t{bits}\t{:?}", xy[0], xy[1], unit.errors);
            #[cfg(r289_wide_motion)]
            if !merges.contains(&unit.b_motion()) {
                eprintln!("R289_WIDE_MOTION\t{poc}\t{}\t{}\t{bits}\t{:?}", xy[0], xy[1], unit.errors);
            }
        }
        Some(*unit)
    }

    pub(super) fn render_wide_residual(
        &self, tiles: [[usize; 2]; 4], motion: BMotion, q: Quantization, policy: WideResidualPolicy,
    ) -> Option<TemporalUnit> {
        let references = self.selected_b_references(self.bi?, motion.indices);
        let mut children = [None, None, None, None];
        let mut errors = [0; 3];
        let mut coded = false;
        let mut samples = std::array::from_fn(|component| {
            vec![0; (WIDE_CTU >> usize::from(component != 0)).pow(2)]
        });
        for (i, tile) in tiles.into_iter().enumerate() {
            let mut blocks = [None, None, None];
            let (dx, dy) = CHILDREN[i];
            macro_rules! solve_plane {
                ($component:expr, $n:expr, $wrap:path) => {{
                    let position = tile.map(|value| value >> usize::from($component != 0));
                    let solution = self.solve_b_plane::<$n>($component, position, references,
                                                           motion.vectors, motion.lists, q, $wrap)?;
                    let limit = policy.error_limits[usize::from($component != 0)];
                    if 1_000 * solution.distortion > ($n * $n) as i64 * limit {
                        return None;
                    }
                    if $component == 0 && !wide_structure_preserved(&solution.reconstructed, 40, |x, y| {
                        self.planes[0].original(tile[0] + x, tile[1] + y)
                    }) {
                        return None;
                    }
                    for (row, values) in solution.reconstructed.into_iter().enumerate() {
                        let at = ((dy * $n + row) * 2 + dx) * $n;
                        for (out, value) in samples[$component][at..at + $n].iter_mut().zip(values) {
                            *out = value as u8;
                        }
                    }
                    errors[$component] += solution.distortion;
                    coded |= solution.block.coded();
                    blocks[$component] = Some(solution.block);
                }};
            }
            solve_plane!(0, CTU, Coefficients::N32);
            solve_plane!(1, { CTU / 2 }, Coefficients::N16);
            solve_plane!(2, { CTU / 2 }, Coefficients::N16);
            children[i] = Some(TransformTree::Leaf(blocks));
        }
        coded.then(|| TemporalUnit {
            vector: motion.vectors[0], future: motion.vectors[1], lists: motion.lists,
            b_indices: motion.indices, b_rectangles: None, older: false, partition: None,
            blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
            transform: Some(Box::new(TransformTree::Split {
                children: Box::new(children.map(Option::unwrap)), chroma: [None, None],
            })),
            samples, errors, cost: 2 * errors[0] + errors[1] + errors[2],
        })
    }

    pub(super) fn render_wide_skip(&self, xy: [usize; 2], past: PastMotion, motion: BMotion, policy: WideBPolicy) -> Option<TemporalUnit> {
        let tiles = CHILDREN.map(|(dx, dy)| [xy[0] + dx * CTU, xy[1] + dy * CTU]);
        let prepare = |tile| {
            let (reference, prediction) = self.inter_prediction_for_motion(tile, CTU, past, motion)?;
            self.wide_b_prefilter(tile, reference, &prediction, policy.quality.mean_milli[0])
                .then_some((reference, prediction))
        };
        let predictions = if cfg!(r256_wide_precheck) {
            let mut predictions = [None, None, None, None];
            for (slot, tile) in predictions.iter_mut().zip(tiles) {
                *slot = Some(prepare(tile)?);
            }
            Some(predictions.map(Option::unwrap))
        } else {
            None
        };
        let allocate = || [vec![0; WIDE_CTU * WIDE_CTU], vec![0; CTU * CTU], vec![0; CTU * CTU]];
        let mut samples = (!cfg!(r252_defer_wide_buffers)).then(allocate);
        let mut errors = [0; 3];
        for (index, tile) in tiles.into_iter().enumerate() {
            let (dx, dy) = CHILDREN[index];
            let current;
            let (reference, prediction) = if let Some(predictions) = &predictions {
                &predictions[index]
            } else {
                current = prepare(tile)?;
                &current
            };
            let blocks = [self.wide_b_plane::<CTU>(tile, 0, reference, prediction, policy)?,
                self.wide_b_plane::<{ CTU / 2 }>(tile, 1, reference, prediction, policy)?,
                self.wide_b_plane::<{ CTU / 2 }>(tile, 2, reference, prediction, policy)?];
            let samples = samples.get_or_insert_with(allocate);
            for (component, (pixels, error)) in blocks.into_iter().enumerate() {
                let side = CTU >> usize::from(component != 0);
                for (row, values) in pixels.chunks_exact(side).enumerate() {
                    let at = (dy * side + row) * 2 * side + dx * side;
                    samples[component][at..at + side].copy_from_slice(values);
                }
                errors[component] += error;
            }
        }
        let [y, u, v] = errors;
        let samples = samples.expect("four tiles completed");
        Some(TemporalUnit {
            vector: motion.vectors[0], future: motion.vectors[1], lists: motion.lists,
            b_indices: motion.indices, b_rectangles: None, older: past.older,
            blocks: std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false }),
            partition: None, transform: None, samples, errors, cost: 2 * y + u + v,
        })
    }

    pub(super) fn wide_b_prefilter(&self, [x, y]: [usize; 2], reference: &Reference,
                        prediction: &GuardedPrediction<'_>, limit: i64) -> bool {
        const SAMPLES: i64 = (CTU / 8 * (CTU / 8)) as i64;
        self.wide_luma_sampled_error([x, y], reference, prediction) * 1000 <= SAMPLES * limit * 2
    }

    pub(super) fn wide_luma_sampled_error(&self, [x, y]: [usize; 2], reference: &Reference,
                               prediction: &GuardedPrediction<'_>) -> i64 {
        let plane = &self.planes[0];
        const STEP: usize = 8;
        const N: usize = CTU / STEP;
        let inset = STEP / 2;
        let coarse = match prediction {
            GuardedPrediction::CoLocated => std::array::from_fn(|dy| std::array::from_fn(|dx| {
                i32::from(reference.planes[0][(y + dy * STEP + inset) * plane.stride + x + dx * STEP + inset])
            })),
            GuardedPrediction::Between { references, filters, lists, weight } => predict_b_samples::<N>(|i| {
                filters[i][0].predict_sparse_internal::<N>(&references[i].planes[0], plane.stride, STEP)
            }, *lists, *weight),
            GuardedPrediction::Filtered(filters) => filters[0]
                .predict_sparse_internal::<N>(&reference.planes[0], plane.stride, STEP)
                .map(|row| row.map(|sample| ((sample + 32) >> 6).clamp(0, 255))),
        };
        coarse.iter().enumerate().flat_map(|(dy, row)| row.iter().enumerate().map(move |(dx, sample)| {
            i64::from((plane.original(x + dx * STEP + inset, y + dy * STEP + inset) - sample).pow(2))
        })).sum()
    }

    pub(super) fn wide_b_plane<const N: usize>(
        &self, xy: [usize; 2], component: usize, reference: &Reference,
        prediction: &GuardedPrediction<'_>, policy: WideBPolicy,
    ) -> Option<(Vec<u8>, i64)> {
        let plane = &self.planes[component];
        let chroma = component != 0;
        let xy = xy.map(|c| c >> usize::from(chroma));
        let predicted = reconstruct_inter_prediction::<N, _>(plane, &reference.planes[component], xy, component, prediction);
        if !chroma && let Some(limit) = policy.structure_limit
            && !wide_structure_preserved(&predicted, limit, |x, y| plane.original(xy[0] + x, xy[1] + y))
        {
            return None;
        }
        precheck_skip_samples(plane, xy, predicted, i64::MAX, 2, Some((policy.quality, chroma)))
    }
}

pub(super) fn wide_structure_preserved<const N: usize>(
    predicted: &[[i32; N]; N], limit: i64, source: impl Fn(usize, usize) -> i32,
) -> bool {
    pub(super) const TILE: usize = 8;
    pub(super) const AREA: i64 = (TILE * TILE) as i64;
    pub(super) const CONTRAST_FLOOR: i64 = 58 * AREA * AREA;
    debug_assert_eq!(N % TILE, 0);
    for top in (0..N).step_by(TILE) {
        for left in (0..N).step_by(TILE) {
            let mut sum = [0i64; 3];
            let mut squares = [0i64; 3];
            for y in top..top + TILE {
                for x in left..left + TILE {
                    let a = i64::from(source(x, y));
                    let b = i64::from(predicted[y][x]);
                    let residual = a - b;
                    sum[0] += a;
                    sum[1] += b;
                    sum[2] += residual;
                    squares[0] += a * a;
                    squares[1] += b * b;
                    squares[2] += residual * residual;
                }
            }
            // Bound the centered error relative to contrast, as in the SSIM structure term.
            let variance = |i: usize| AREA * squares[i] - sum[i] * sum[i];
            if 1000 * variance(2) > limit * (variance(0) + variance(1) + CONTRAST_FLOOR) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
#[test]
fn wide_structure_guard_protects_local_luma_contrast() {
    let predicted = [[120; 8]; 8];
    assert!(wide_structure_preserved(&predicted, 20, |_, _| 123));
    assert!(!wide_structure_preserved(&predicted, 20, |x, y| 120 + 2 * (2 * ((x + y) % 2) as i32 - 1)));
}

#[cfg(test)]
#[test]
fn wide_anchor_accepts_both_lists_on_the_earlier_side() {
    let anchor = WideBPolicy {
        roles: 2, span: 10, structure_limit: None, past_only: true, trace: false,
        quality: SkipDistortion { mean_milli: [2500, 2000], tile_milli: [5000, 4000], tile_bias_milli: [0; 2] },
    };
    assert!(anchor.accepts_distances(10, 10));
    assert!(anchor.accepts_distances(7, 9));
    assert!(!anchor.accepts_distances(7, 11));
    assert!(!anchor.accepts_distances(5, -4));

    let between = WideBPolicy { past_only: false, ..anchor };
    assert!(between.accepts_distances(5, -4));
    assert!(!between.accepts_distances(7, 9));
}
