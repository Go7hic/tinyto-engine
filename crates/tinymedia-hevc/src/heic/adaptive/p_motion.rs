use super::*;

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn scroll_edge(
        &self,
        reference: &Reference,
        x: usize,
        y: usize,
        side: usize,
        q: Quantization,
    ) -> Option<TemporalUnit> {
        let luma = &self.planes[0];
        let shift = self.shift;
        debug_assert_ne!(shift, 0);
        debug_assert_eq!(shift % 2, 0);
        // HEVC extends the coded picture with its outermost sample. Check
        // the in-picture rows we will read, including the replicated row.
        let row = |y| reference_row(y, shift, luma.rows);
        let start = row(y);
        let end = row(y + side - 1) + 1;
        if !reference.contains([[x, start], [x + side, end]], luma.stride) {
            return None;
        }
        let mut sad = 0;
        for dy in (0..side).step_by(2) {
            let at = row(y + dy) * luma.stride + x;
            for dx in (0..side).step_by(2) {
                let predicted = reference.planes[0][at + dx];
                sad += luma.original(x + dx, y + dy).abs_diff(i32::from(predicted));
            }
        }
        let can_split = self.split_scroll_edge && side == MIN_CU;
        let cheap = sad <= 12 * (side * side / 4) as u32;
        if !cheap && !can_split {
            return None;
        }
        let (mut unit, luma_cost) = self.solve_temporal_unit(
            reference,
            [x, y],
            side,
            Vector::vertical(shift),
            q,
            [
                TemporalPrediction::ExtendedVertical(shift),
                TemporalPrediction::ExtendedVertical(shift / 2),
                TemporalPrediction::ExtendedVertical(shift / 2),
            ],
        );
        if can_split && unit.coded() && unit.cost > 12 * q.lambda {
            self.split_edge_residual(reference, [x, y], q, luma_cost, &mut unit);
        }
        (cheap || unit.partition.is_some()).then_some(unit)
    }

    pub(super) fn split_edge_residual(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        q: Quantization,
        luma_cost: i64,
        unit: &mut TemporalUnit,
    ) {
        const HALF: usize = MIN_CU / 2;
        let unchanged = TemporalPrediction::ExtendedVertical(self.shift);
        let evaluate = |dx, dy, prediction| {
            solve_temporal_block(
                &self.planes[0],
                &reference.planes[0],
                [x + dx * HALF, y + dy * HALF],
                prediction,
                self.options,
                q.scale[0],
                q.lambda,
                Coefficients::N4,
            )
        };
        let mut luma = CHILDREN.map(|(dx, dy)| evaluate(dx, dy, unchanged));
        let mut vectors = [unit.vector; 2];
        let mut extra = 0;
        if self.neutral_chroma && self.allow_edge_search {
            // Keep the nominal scroll vector on the overlapping half. The
            // exposed half can use another position from the preceding frame.
            let outer = usize::from(self.shift > 0);
            if let Some((mv, penalty)) = self.edge_half_vector(reference, [x, y + outer * HALF], q)
            {
                let trial =
                    [0, 1].map(|dx| evaluate(dx, outer, TemporalPrediction::ExtendedInteger(mv)));
                let old = &luma[2 * outer..2 * outer + 2];
                let alt_cost = trial.iter().map(|b| b.cost).sum::<i64>() + penalty;
                let alt_error = trial.iter().map(|b| b.distortion).sum::<i64>();
                if alt_cost < old.iter().map(|b| b.cost).sum()
                    && alt_error <= old.iter().map(|b| b.distortion).sum()
                {
                    let [a, b] = trial;
                    luma[2 * outer] = a;
                    luma[2 * outer + 1] = b;
                    vectors[outer] = Vector {
                        x: mv[0] * 4,
                        y: mv[1] * 4,
                    };
                    extra = penalty;
                }
            }
        }
        unit.consider_split_luma(luma, vectors, 6 * q.lambda + extra, luma_cost);
    }

    pub(super) fn edge_half_vector(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        q: Quantization,
    ) -> Option<([i16; 2], i64)> {
        let plane = &self.planes[0];
        let [w, h] = [plane.stride, plane.rows];
        let original = i16::from(self.shift);
        let offset = |base: usize, by: i16, end: usize| {
            base.saturating_add_signed(isize::from(by)).min(end - 1)
        };
        let s = std::array::from_fn::<_, 4, _>(|row| {
            std::array::from_fn::<_, 4, _>(|column| {
                plane.original(x + 2 * column + (row & 1), y + row) as u8
            })
        });
        let columns = |dx| std::array::from_fn::<_, 8, _>(|i| offset(x + i, dx, w));
        let lines = |dy| std::array::from_fn::<_, 4, _>(|i| offset(y + i, dy, h));
        let previous = &reference.planes[0];
        let score = |xs: [usize; 8], ys: [usize; 4], limit: u32| {
            let mut sad = 0;
            for (i, (src, y)) in s.into_iter().zip(ys).enumerate() {
                let line = &previous[y * w..][..w];
                for (j, a) in src.into_iter().enumerate() {
                    sad += u32::from(a.abs_diff(line[xs[2 * j + (i & 1)]]));
                }
                if sad >= limit {
                    return None;
                }
            }
            reference
                .contains([[xs[0], ys[0]], [xs[7] + 1, ys[3] + 1]], w)
                .then_some(sad)
        };
        let base = score(columns(0), lines(original), u32::MAX)?;
        if base < 16 * 5 {
            return None;
        }
        let mut best = (base * 3 / 4, [0, original], 0);
        const HORIZONTAL: i16 = 8;
        const VERTICAL: i16 = 18;
        let bins = |d: i16| {
            u32::from(d.unsigned_abs())
                .checked_ilog2()
                .map_or(0, |n| n * 2 + 3)
        };
        let xs = std::array::from_fn::<_, 17, _>(|i| columns(i as i16 - HORIZONTAL));
        let xbins = std::array::from_fn::<_, 17, _>(|i| bins(i as i16 - HORIZONTAL));
        let rate = q.scale[0] as u32 / 128;
        // Score a staggered grid first; only the best alternative needs
        // transform coding and a full reconstructed-pixel error calculation.
        for dy in original - VERTICAL..=original + VERTICAL {
            let ys = lines(dy);
            let common = 4 + bins(dy - original);
            for (i, (columns, signaling)) in xs.iter().zip(xbins).enumerate() {
                let dx = i as i16 - HORIZONTAL;
                if dx == 0 && dy == original {
                    continue;
                }
                let bins = common + signaling;
                let budget = (bins * rate).max(3);
                if best.0 <= budget {
                    continue;
                }
                if let Some(sad) = score(*columns, ys, best.0 - budget) {
                    best = (sad + budget, [dx, dy], bins);
                }
            }
        }
        (best.2 != 0).then_some((best.1, q.lambda * i64::from(best.2)))
    }

    pub(super) fn rank_p_motion(
        &self, reference: &Reference, x: usize, y: usize, side: usize, [budget,bias,radius,metric,gate]: [i64;5],
    ) -> Vec<Vector> {
        let luma = &self.planes[0];
        let pixels = &reference.planes[0];
        let samples = 8.min(side);
        let stride = side / samples;
        let inset = stride / 2;
        let mut source = [0;64];
        let mut base = 0;
        let error = |a: i32, b: i32| {
            let delta = i64::from(a-b).abs();
            if metric == 1 { delta * delta } else { delta }
        };
        for row in 0..samples {
            for col in 0..samples {
                let i = x + col * stride + inset;
                let j = y + row * stride + inset;
                let a = luma.original(i, j);
                source[row*samples+col] = a;
                base += error(a,i32::from(pixels[j*luma.stride+i]));
            }
        }
        let rate = |v: Vector| v.estimated_bits() * bias;
        let score = |v: Vector, mut best: i64| {
            let rx = x.checked_add_signed(isize::from(v.x.div_euclid(4)))?;
            let ry = y.checked_add_signed(isize::from(v.y.div_euclid(4)))?;
            let fx = i32::from(v.x.rem_euclid(4));
            let fy = i32::from(v.y.rem_euclid(4));
            let hx = usize::from(fx != 0);
            let hy = usize::from(fy != 0);
            if rx + side + hx > luma.stride || ry + side + hy > luma.rows {return None}
            let weights = [(4-fx)*(4-fy), fx*(4-fy), (4-fx)*fy, fx*fy];
            let hy = hy*luma.stride;
            let mut score = rate(v);
            best = best.max(1);
            for row in 0..samples {
                let line = (ry+row*stride+inset)*luma.stride+rx+inset;
                for col in 0..samples {
                    let at=line+col*stride;
                    let values=[pixels[at],pixels[at+hx],pixels[at+hy],pixels[at+hy+hx]];
                    let predicted = (weights.into_iter().zip(values)
                        .map(|(w,p)|w*i32::from(p)).sum::<i32>()+8)>>4;
                    score += error(source[row*samples+col],predicted);
                }
                if score >= best {return None}
            }
            self.motion_filters(reference,[x,y],side,v).map(|_|score)
        };
        let mut candidates = Vec::with_capacity((budget+1) as usize);
        let add = |v: Vector, c: &mut Vec<(i64, Vector)>| {
            if v == Vector::ZERO || c.iter().any(|u|u.1==v) {return;}
            let limit = if c.len() < budget as usize {
                base * (102 + gate) / 100
            } else {
                c.last().unwrap().0
            };
            if let Some(s) = score(v,limit) {
                let pos = c.partition_point(|p|p.0<=s);
                c.insert(pos,(s,v));
                c.truncate(budget as usize);
            }
        };
        for size in [2,4,8,12] {
            if i64::from(size)>radius {break}
            for dy in [-size,0,size] {
                for dx in [-size,0,size] {
                    add(Vector{x:dx,y:dy},&mut candidates);
                }
            }
        }
        for center in [Vector::ZERO, candidates.first().map_or(Vector::ZERO, |c|c.1)] {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    add(Vector{x:center.x+dx,y:center.y+dy},&mut candidates);
                }
            }
        }
        candidates.into_iter().map(|c|c.1).collect()
    }

    pub(super) fn dense_motion_candidates(
        &self, reference: &Reference, position: [usize; 2], side: usize, budget: usize, radius: i16,
        parent: Option<BMotion>,
    ) -> Vec<Vector> {
        let probe = MotionProbe::new(&self.planes[0], position, side, budget);
        let seed = self.p_motion_seeds(position, side, false);
        self.rank_dense_motion(reference, &probe, budget, radius, i32::MAX, seed,
            parent.map(|motion| motion.vectors[0]))
    }

    pub(super) fn search_motion<const FINE: bool>(
        &self,
        reference: &Reference,
        x: usize,
        y: usize,
        side: usize,
    ) -> Option<Vector> {
        const STEPS: [(i16, i16); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ];
        let plane = &self.planes[0];
        let pixels = &reference.planes[0];
        let step = side / 4;
        let inset = if FINE { step / 2 } else { 0 };
        let mut src = [0i32; 16];
        let mut base = 0u32;
        for row in 0..4 {
            for col in 0..4 {
                let (x, y) = (x + col * step + inset, y + row * step + inset);
                let sample = plane.original(x, y);
                src[row * 4 + col] = sample;
                base += sample.abs_diff(i32::from(pixels[y * plane.stride + x]));
            }
        }
        // The full reconstruction ranks the displaced candidate. Allow
        // closer sampled errors on continuous color scenes, where a small
        // shift can still reduce the coded residual.
        let mut limit = if self.use_inter_neighbours {
            (base * 94 / 100).min(base.saturating_sub(4))
        } else {
            (base * 3 / 4).min(base.saturating_sub(if FINE { 10 } else { 12 }))
        };
        if limit == 0 {
            return None;
        }
        let score = |vector: Vector, limit: u32| {
            let Vector { x: dx, y: dy } = vector;
            let rx = x.checked_add_signed(isize::from(dx.div_euclid(4)))?;
            let ry = y.checked_add_signed(isize::from(dy.div_euclid(4)))?;
            let fx = i32::from(dx.rem_euclid(4));
            let fy = i32::from(dy.rem_euclid(4));
            let hx = usize::from(fx != 0);
            let hy = usize::from(fy != 0);
            if rx + side + hx > plane.stride || ry + side + hy > plane.rows {
                return None;
            }
            let weights = [(4 - fx) * (4 - fy), fx * (4 - fy), (4 - fx) * fy, fx * fy];
            let hy = hy * plane.stride;
            let mut error = 0;
            for row in 0..4 {
                let at = (ry + row * step + inset) * plane.stride + rx + inset;
                for col in 0..4 {
                    let at = at + col * step;
                    let a = i32::from(pixels[at]);
                    let b = i32::from(pixels[at + hx]);
                    let c = i32::from(pixels[at + hy]);
                    let d = i32::from(pixels[at + hx + hy]);
                    // Bilinear scoring ranks vectors. The final candidate
                    // uses the HEVC interpolation filters and coded residuals.
                    let prediction = if FINE {
                        (weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d + 8) >> 4
                    } else {
                        (a + b + c + d + 2) >> 2
                    };
                    error += src[row * 4 + col].abs_diff(prediction);
                }
                if error >= limit {
                    return None;
                }
            }
            self.motion_filters(reference, [x, y], side, vector)
                .map(|_| error)
        };
        let mut best = Vector::ZERO;
        for (dx, dy) in STEPS {
            let vector = Vector {
                x: dx * 2,
                y: dy * 2,
            };
            if let Some(error) = score(vector, limit) {
                best = vector;
                limit = error;
            }
        }
        if FINE && self.use_inter_neighbours {
            for (dx, dy) in STEPS {
                let v = Vector {
                    x: dx * 4,
                    y: dy * 4,
                };
                if let Some(error) = score(v, limit) {
                    best = v;
                    limit = error;
                }
            }
        }
        let (center, radius) = if FINE { (best, 1) } else { (Vector::ZERO, 4) };
        for (dx, dy) in STEPS {
            let vector = Vector {
                x: center.x + dx * radius,
                y: center.y + dy * radius,
            };
            if let Some(error) = score(vector, limit) {
                best = vector;
                limit = error;
            }
        }
        (best != Vector::ZERO).then_some(best)
    }

    #[inline]
    pub(super) fn motion_reference<'r>(&'r self, reference: &'r Reference) -> &'r Reference {
        if let Some(frame) = self.frame_motion {
            frame.references.iter().find_map(|&(local, full)| {
                std::ptr::eq(local, reference).then_some(full)
            }).expect("motion reference belongs to the current slice")
        } else {
            reference
        }
    }

    #[inline]
    pub(super) fn motion_position(&self, [x, y]: [usize; 2], chroma: bool) -> [usize; 2] {
        [x, y + self.frame_motion.map_or(0, |frame| frame.top >> usize::from(chroma))]
    }

    #[inline]
    pub(super) fn motion_height(&self, chroma: bool) -> usize {
        let shift = usize::from(chroma);
        self.frame_motion.map_or(self.planes[shift].rows, |frame| frame.height >> shift)
    }

    #[inline]
    pub(super) fn seed_position(&self, [x, y]: [usize; 2]) -> ([usize; 2], usize) {
        if let Some((top, height)) = self.frame_motion.and_then(|frame| {
            frame.seed_height.map(|height| (frame.top, height))
        }) {
            ([x, y + top], height)
        } else {
            ([x, y], self.planes[0].height)
        }
    }

    pub(super) fn reference_filter(
        &self,
        position: [usize; 2],
        side: usize,
        vector: Vector,
        chroma: bool,
    ) -> Option<Interpolation> {
        let plane = &self.planes[usize::from(chroma)];
        let dimensions = [plane.stride, self.motion_height(chroma)];
        let position = self.motion_position(position, chroma);
        let margin = self.boundary_motion.margin;
        let margin = if chroma { margin.div_ceil(2) } else { margin };
        if margin != 0 {
            Interpolation::with_boundary(position, side, dimensions,
                                         vector, chroma, margin)
        } else {
            Interpolation::new(position, side, dimensions, vector, chroma)
        }
    }

    pub(super) fn motion_filters(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
    ) -> Option<[Interpolation; 2]> {
        let luma = &self.planes[0];
        let y_filter = self.reference_filter([x, y], side, vector, false)?;
        let c_filter = self.reference_filter([x / 2, y / 2], side / 2, vector, true)?;
        let reference = self.motion_reference(reference);
        (reference.contains(y_filter.bounds(false), luma.stride)
            && reference.contains(c_filter.bounds(true), luma.stride))
        .then_some([y_filter, c_filter])
    }

    pub(super) fn make_temporal(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
    ) -> Option<TemporalUnit> {
        let predictions = if vector == Vector::ZERO {
            [TemporalPrediction::CoLocated; 3]
        } else {
            let [y_filter, c_filter] = self.motion_filters(reference, [x, y], side, vector)?;
            [y_filter, c_filter, c_filter].map(TemporalPrediction::Filtered)
        };
        let (mut unit, luma_cost) =
            self.solve_temporal_unit(reference, [x, y], side, vector, q, predictions);
        if side == MIN_CU && self.use_inter_neighbours && !self.bidirectional && unit.coded() && luma_cost > q.lambda * 18
        {
            self.refine_inter_luma4(&mut unit, reference, [x, y], q, luma_cost, split_settings().short);
        }
        let params = split_settings();
        if side >= params.min && params.min >= 16 && side > MIN_CU
            && self.use_inter_neighbours && unit.coded() && unit.cost >= q.lambda * params.threshold
            && !(self.bidirectional && defer_b_transform_search())
            && !(!self.bidirectional && self.p_distances[0] > 0 && defer_p_transform())
        {
            self.split_inter_tu(&mut unit, reference, [x, y], side, q, params.inter_depth());
        }
        if self.p_distances[0] > 0 && p_amvp_rate() & 1 != 0
            && unit.partition.as_ref().is_none_or(|part| !part.motion_partition)
        {
            let older = self.older_reference.is_some_and(|past| std::ptr::eq(past, reference));
            let rate = self.p_motion_bits([x, y], side, vector, older);
            unit.cost += q.lambda * (rate - vector.estimated_bits());
        }
        Some(unit)
    }

    pub(super) fn refine_inter_luma4(&self, unit: &mut TemporalUnit, reference: &Reference,
                          [x, y]: [usize; 2], q: Quantization, luma_cost: i64, regular_motion: bool) {
        let vector = unit.vector;
        let luma = &self.planes[0];
        const HALF: usize = MIN_CU / 2;
        let from = &self.motion_reference(reference).planes[0];
        let header = if regular_motion { 2 } else { 6 };
        let syntax = header * q.lambda;
        let mut options = self.options;
        let mut fit_split_levels = false;
        if cfg!(r333_p_tu4_levels) && regular_motion && !self.bidirectional && self.p_distances[0] > 0 {
            let strength = crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R333_P_TU4_LEVELS")
                .ok().and_then(|raw| raw.parse::<i64>().ok()).filter(|&value| value > 0));
            if let Some((rate, strength)) = options.residual_rate.as_mut().zip(strength) {
                // These alternatives affect only the four luma transforms.
                // The enclosing CU keeps its motion, chroma and quantizer.
                rate.group_search = Some(ResidualGroupPolicy {
                    min_side: HALF,
                    planes: 1,
                    strength: strength.clamp(1, 250),
                });
                fit_split_levels = true;
            }
        }
        let parts = if cfg!(r259_small_tu_cutoff) || fit_split_levels {
            let mut remaining_cost = luma_cost - syntax;
            let mut remaining_error = unit.errors[0];
            let predicted = if vector == Vector::ZERO {
                std::array::from_fn(|row| std::array::from_fn(|col| {
                    i32::from(from[(y + row) * luma.stride + x + col])
                }))
            } else {
                let filter = self.reference_filter([x, y], MIN_CU, vector, false)
                    .expect("enclosing motion already checked prediction");
                filter.predict::<MIN_CU>(from, luma.stride)
            };
            let mut parts = [None, None, None, None];
            for ((dx, dy), slot) in CHILDREN.into_iter().zip(&mut parts) {
                let cx = dx * HALF;
                let cy = dy * HALF;
                let source = luma.source_block::<HALF>(x + cx, y + cy);
                let quadrant = std::array::from_fn(|row| std::array::from_fn(|col| {
                    predicted[cy + row][cx + col]
                }));
                let Some(part) = solve_temporal_prediction_bounded(
                    &source, &quadrant, options, q.scale[0], q.lambda, remaining_cost, Coefficients::N4,
                ) else { return; };
                if part.distortion > remaining_error {
                    return;
                }
                remaining_cost -= part.cost;
                remaining_error -= part.distortion;
                *slot = Some(part);
            }
            parts.map(Option::unwrap)
        } else {
            CHILDREN.map(|(dx, dy)| {
                let position = [x + dx * HALF, y + dy * HALF];
                let prediction = if vector == Vector::ZERO {
                    TemporalPrediction::CoLocated
                } else {
                    // The enclosing motion trial checked the taps for the whole block.
                    let filter = self.reference_filter(position, HALF, vector, false)
                        .expect("enclosing motion already checked prediction");
                    TemporalPrediction::Filtered(filter)
                };
                solve_temporal_block(luma, from, position, prediction, self.options, q.scale[0], q.lambda, Coefficients::N4)
            })
        };
        unit.consider_split_luma(parts, [vector; 2], syntax, luma_cost);
        if let Some(edge) = &mut unit.partition { edge.motion_partition = !regular_motion; }
    }

    pub(super) fn split_inter_tu(
        &self,
        unit: &mut TemporalUnit,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        depth: u8,
    ) {
        let half = side / 2;
        let vector = unit.vector;
        let whole_cost = unit.cost;
        let header = q.lambda * (3 + vector.estimated_bits());
        let mut split_cost = header + q.lambda * 6;
        let mut errors = [0; 3];
        let mut split = [None, None, None, None];
        let level = if depth == 1 && !self.bidirectional { p_transform_bound() } else { 0 };
        let mut order = [0, 1, 2, 3];
        if side == CTU && level >= 3 {
            let source = &self.planes[0];
            let weight = |i: usize| {
                let (dx, dy) = CHILDREN[i];
                let [left, top] = [dx * half, dy * half];
                let mut error = 0i64;
                for row in (top + 2..top+half).step_by(4) {
                    for col in (left + 2..left+half).step_by(4) {
                        let reconstructed = i32::from(unit.samples[0][row * side + col]);
                        error += i64::from(source.original(x + col, y + row)-reconstructed).pow(2);
                    }
                }
                std::cmp::Reverse(error)
            };
            let priorities = order.map(weight);
            order.sort_by_key(|&i| priorities[i]);
        }
        for i in order {
            let (dx, dy) = CHILDREN[i];
            let xy = [x + dx * half, y + dy * half];
            let predicts = if vector == Vector::ZERO {
                [TemporalPrediction::CoLocated; 3]
            } else {
                let Some([luma, chroma]) = self.motion_filters(reference, xy, half, vector) else {
                    return;
                };
                [luma, chroma, chroma].map(TemporalPrediction::Filtered)
            };
            let bound = (level != 0).then(|| {
                InterPlaneBound {
                    limit_search: level >= 2,
                    cost: whole_cost - split_cost,
                    distortion: std::array::from_fn(|c| unit.errors[c] + unit.errors[c] / 8 - errors[c]),
                }
            });
            let Some((mut trial, luma_cost)) =
                self.solve_temporal_unit_bounded(reference, xy, half, vector, q, predicts, bound)
            else {
                return;
            };
            let params = split_settings();
            let residual_cost = trial.cost - trial.errors.iter().sum::<i64>() - header;
            if depth > 1 && trial.coded() && residual_cost >= params.min_recursive_rate * q.lambda {
                if half >= 16 {
                    self.split_inter_tu(&mut trial, reference, xy, half, q, depth - 1);
                } else if params.split_luma4 {
                    self.refine_inter_luma4(&mut trial, reference, xy, q, luma_cost, true);
                }
            }
            split_cost += trial.cost - header;
            if split_cost >= whole_cost { return; }
            for (total, value) in errors.iter_mut().zip(trial.errors) { *total += value; }
            split[i] = Some(trial);
        }
        if !split.iter().flatten().any(TemporalUnit::coded)
            || errors.into_iter().zip(unit.errors).any(|(a,b)| a > b + b / 8)
        {
            return;
        }
        let mut split = split.into_iter();
        let children = Box::new(CHILDREN.map(|(dx,dy)| {
            let part = split.next().unwrap().unwrap();
            for (c, src) in part.samples.iter().enumerate() {
                let shift = usize::from(c != 0);
                let root_width = side >> shift;
                let width = half >> shift;
                let origin = dy * width * root_width + dx * width;
                for (y, row) in src.chunks_exact(width).enumerate() {
                    let at = origin + y * root_width;
                    unit.samples[c][at..at+width].copy_from_slice(row);
                }
            }
            if let Some(tree) = part.transform { *tree }
            else if let Some(split) = part.partition {
                let [_, cb, cr] = part.blocks;
                let children = Box::new(split.luma.map(|c| TransformTree::Leaf([Some(c), None, None])));
                TransformTree::Split { children, chroma: [Some(cb), Some(cr)] }
            } else { TransformTree::Leaf(part.blocks.map(Some)) }
        }));
        unit.transform=Some(Box::new(TransformTree::Split {children,chroma:[None,None]}));
        unit.cost=split_cost;
        unit.errors=errors;
    }

    pub(super) fn solve_temporal_unit(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
        predictions: [TemporalPrediction; 3],
    ) -> (TemporalUnit, i64) {
        self.solve_temporal_unit_bounded(reference, [x, y], side, vector, q, predictions, None)
            .expect("unbounded temporal unit")
    }

    pub(super) fn solve_temporal_unit_bounded(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
        predictions: [TemporalPrediction; 3],
        bound: Option<InterPlaneBound>,
    ) -> Option<(TemporalUnit, i64)> {
        let solve_plane = |component: usize, used: i64| {
            let shift = usize::from(component != 0);
            if component != 0 && self.neutral_chroma {
                return Some((
                    q.lambda,
                    0,
                    Block {
                        coefficients: None,
                        scan: Scan::Diagonal,
                        skip: false,
                    },
                    Vec::new(),
                ));
            }
            let plane = &self.planes[component];
            let position = [x >> shift, y >> shift];
            let options = self.temporal_plane_options(component);
            let prediction = predictions[component];
            let from = match prediction {
                TemporalPrediction::Filtered(_) => &self.motion_reference(reference).planes[component],
                _ => &reference.planes[component],
            };
            let ceiling = bound.filter(|b| b.limit_search).map_or(i64::MAX, |b| b.cost - used);
            macro_rules! solve {
                ($n:literal, $wrap:path) => {{
                    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    temporal_pixels_into::<$n, _>(plane, from, position, prediction, &mut predicted_buf);
                    // SAFETY: temporal_pixels_into initialized all elements of predicted_buf.
                    let predicted = unsafe { predicted_buf.assume_init_ref() };
                    let mut recon_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    let calculate = |out: &mut std::mem::MaybeUninit<[[i32; $n]; $n]>| {
                        let mut source_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                        plane.source_block_into::<$n>(position[0], position[1], &mut source_buf);
                        // SAFETY: source_block_into initialized all elements of source_buf.
                        let source = unsafe { source_buf.assume_init_ref() };
                        solve_temporal_prediction_into(
                            source, predicted, options,
                            q.scale[component], q.lambda, ceiling, $wrap, out,
                        )
                    };
                    let solved = if ceiling == i64::MAX {
                        self.inter_reconstructions.solve_into(component, position, predicted, q,
                            &options, false, $wrap, &mut recon_buf, calculate)
                    } else {
                        calculate(&mut recon_buf)
                    }?;
                    // SAFETY: solved is Some, so recon_buf is fully initialized.
                    Some((solved.cost, solved.distortion, solved.block,
                        b_reconstruction_samples(unsafe { recon_buf.assume_init_ref() })))
                }};
            }
            match side >> shift {
                4 => solve!(4, Coefficients::N4),
                8 => solve!(8, Coefficients::N8),
                16 => solve!(16, Coefficients::N16),
                32 => solve!(32, Coefficients::N32),
                _ => unreachable!(),
            }
        };
        let y = solve_plane(0, 0)?;
        if bound.is_some_and(|b| y.0 >= b.cost || y.1 > b.distortion[0]) {
            return None;
        }
        let cb = solve_plane(1, y.0)?;
        if bound.is_some_and(|b| y.0 + cb.0 >= b.cost || cb.1 > b.distortion[1]) {
            return None;
        }
        let cr = solve_plane(2, y.0 + cb.0)?;
        if bound.is_some_and(|b| y.0 + cb.0 + cr.0 >= b.cost || cr.1 > b.distortion[2]) {
            return None;
        }
        Some((
            TemporalUnit {
                b_rectangles: None,
                vector,
                older: false,
                b_indices: [0; 2],
                future:Vector::ZERO,
                lists: if self.bidirectional {3} else {1},
                errors: [y.1, cb.1, cr.1],
                cost: y.0 + cb.0 + cr.0 + q.lambda * (3 + vector.estimated_bits()),
                blocks: [y.2, cb.2, cr.2],
                partition: None,
                transform: None,
                samples: [y.3, cb.3, cr.3],
            },
            y.0,
        ))
    }
}
