use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorPairPolicy {
    pub(super) span: [i32; 2],
    pub(super) minimum_mse: i64,
    pub(super) radius: i16,
    pub(super) dc_discount: i64,
    pub(super) slope_discount: i64,
    pub(super) loss_milli: i64,
    pub(super) finalists: usize,
    pub(super) joint: bool,
    pub(super) trace: bool,
}

impl AnchorPairPolicy {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<AnchorPairPolicy>, || {
            let raw = crate::preset::tuning_var("R234_ANCHOR_PAIR").ok()?;
            let mut fields = raw.split(',');
            let mut limit = |min, max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(min, max));
            let first = limit(2, 32)? as i32;
            Some(Self {
                span: [first, limit(i64::from(first), 32)? as i32],
                minimum_mse: limit(0, 40_000)?,
                radius: limit(1, 4)? as i16,
                dc_discount: limit(0, 100)?,
                slope_discount: limit(0, 100)?,
                loss_milli: limit(0, 2000)?,
                finalists: limit(1, 4)? as usize,
                joint: fields.next() != Some("axis"),
                trace: crate::preset::tuning_var_os("R234_PAIR_TRACE").is_some(),
            })
        })
    }
}

pub(super) fn anchor_pair_audit() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R234_ANCHOR_AUDIT").is_some())
}

// The constant and the two linear basis vectors are orthogonal on
// a square. Subtract their projected energy only in the search score.
pub(super) fn residual_moments<const N: usize>(difference: impl Fn(usize, usize) -> i32) -> [i64; 3] {
    let n = N as i64;
    let mut total = 0;
    let mut bias = 0;
    let mut horizontal = 0;
    let mut vertical = 0;
    for y in 0..N {
        let mut row = 0;
        for x in 0..N {
            let error = i64::from(difference(x, y));
            total += error * error;
            row += error;
            horizontal += error * (2 * x as i64 + 1 - n);
        }
        bias += row;
        vertical += row * (2 * y as i64 + 1 - n);
    }
    [total, bias * bias / (n * n),
        (horizontal * horizontal + vertical * vertical) / (n * n * (n * n - 1) / 3)]
}

pub(super) fn pair_residual(
    source: &[[i32; 8]; 8], left: &[[i32; 8]; 8], right: &[[i32; 8]; 8], lists: u8, local_dc: i64,
) -> [i64; 4] {
    let difference = |x: usize, y: usize| {
        let predicted = match lists {
            1 => (left[y][x] + 32) >> 6,
            2 => (right[y][x] + 32) >> 6,
            _ => (left[y][x] + right[y][x] + 64) >> 7,
        };
        source[y][x] - predicted.clamp(0, 255)
    };
    let [sse, dc, slopes] = residual_moments::<8>(difference);
    let local = if local_dc > 0 { tile_mean_error::<8>(difference) } else { 0 };
    [sse, dc, slopes, local]
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refine_anchor_pair(
        &self, primary: [&Reference; 2], xy: [usize; 2], side: usize,
        quant: Quantization, original: &TemporalUnit,
    ) -> Option<TemporalUnit> {
        let policy = AnchorPairPolicy::get()?;
        let [[span, _], [older, _]] = self.bi_distance?;
        if !(policy.span[0]..=policy.span[1]).contains(&span) {
            return None;
        }
        if older <= 0 || self.depth != 8 || self.b_weight != 8 || side < 16
            || !original.blocks[0].coded()
            || original.partition.is_some() || original.transform.is_some()
        {
            return None;
        }
        let initial = original.b_motion();
        let initial_vectors = initial.vectors;
        let references = self.selected_b_references(primary, initial.indices);
        let plane = &self.planes[0];
        let step = side / 8;
        let source = std::array::from_fn(|y| std::array::from_fn(|x| {
            plane.original(xy[0] + x * step + step / 2, xy[1] + y * step + step / 2)
        }));
        let load = |list, vector| {
            let reference: &Reference = references[list];
            let [luma, _] = self.motion_filters(reference, xy, side, vector)?;
            Some(luma.predict_sparse_internal::<8>(self.motion_reference(reference).luma(), plane.stride, step))
        };
        let left = load(0, initial_vectors[0])?;
        let right = load(1, initial_vectors[1])?;
        let local_dc = local_motion_dc_percent();
        let incumbent = pair_residual(&source, &left, &right, initial.lists, local_dc);
        if incumbent[0] * 1000 < 64 * policy.minimum_mse {
            return None;
        }
        let signal = self.b_signal_model(xy, side);
        let rate = |motion| quant.lambda * signal(motion);
        let distortion = |[sse, dc, slope, local]: [i64; 4]| {
            (sse - (dc * policy.dc_discount + slope * policy.slope_discount) / 100 + local_dc * local / 1600)
                * (step * step) as i64
        };
        let baseline = distortion(incumbent) + rate(initial);
        let seed = [&left, &right];
        let propose = |list: usize| {
            let origin = initial_vectors[list];
            let mut vectors = vec![origin];
            if origin != Vector::ZERO {
                vectors.push(Vector::ZERO);
            }
            for width in [1, 2, 4, policy.radius * 4] {
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    if let Some(x) = origin.x.checked_add(dx * width)
                        && let Some(y) = origin.y.checked_add(dy * width)
                    {
                        let trial = Vector { x, y };
                        if !vectors.contains(&trial) {
                            vectors.push(trial);
                        }
                    }
                }
            }
            let mut samples = Vec::with_capacity(vectors.len());
            for vector in vectors {
                let Some(pixels) = load(list, vector) else { continue };
                let mut rows = seed;
                rows[list] = &pixels;
                let mut compound = BMotion { lists: 3, ..initial };
                compound.vectors[list] = vector;
                let mut uni = compound;
                uni.lists = 1 << list;
                uni.vectors[1 - list] = Vector::ZERO;
                uni.indices[1 - list] = 0;
                let bi = distortion(pair_residual(&source, rows[0], rows[1], 3, local_dc)) + rate(compound);
                let single = distortion(pair_residual(&source, rows[0], rows[1], uni.lists, local_dc)) + rate(uni);
                samples.push((vector, pixels, bi, single));
            }
            samples.sort_by_key(|a| a.2);
            let mut shortlist: Vec<_> = samples.iter().take(4).map(|a| (a.0, a.1)).collect();
            // Keep the incumbent available for an axis step even if
            // all four ranked candidates move this reference.
            if !shortlist.iter().any(|a| a.0 == origin) {
                shortlist.push((origin, *seed[list]));
            }
            samples.sort_by_key(|a| a.3);
            for sample in samples.iter().take(3) {
                if !shortlist.iter().any(|a| a.0 == sample.0) {
                    shortlist.push((sample.0, sample.1));
                }
            }
            shortlist
        };
        let left = propose(0);
        let right = propose(1);
        let mut ranked = Vec::with_capacity(policy.finalists + 1);
        let mut offer = |lists, vectors: [Vector; 2], pixels: [&[[i32; 8]; 8]; 2]| {
            let mut motion = BMotion { lists, vectors, ..initial };
            for list in 0..2 {
                if lists & (1 << list) == 0 {
                    motion.vectors[list] = Vector::ZERO;
                    motion.indices[list] = 0;
                }
            }
            if motion == initial {
                return;
            }
            let score = distortion(pair_residual(&source, pixels[0], pixels[1], lists, local_dc)) + rate(motion);
            if score < baseline && !ranked.iter().any(|&(_, known)| motion == known) {
                let slot = ranked.partition_point(|&(previous, _)| previous <= score);
                if slot < policy.finalists {
                    ranked.insert(slot, (score, motion));
                    ranked.truncate(policy.finalists);
                }
            }
        };
        for (a, pixels_a) in &left {
            offer(1, [*a, Vector::ZERO], [pixels_a, seed[1]]);
            for (b, pixels_b) in &right {
                if policy.joint || *a == initial_vectors[0] || *b == initial_vectors[1] {
                    offer(3, [*a, *b], [pixels_a, pixels_b]);
                }
            }
        }
        for (b, pixels_b) in &right {
            offer(2, [Vector::ZERO, *b], [seed[0], pixels_b]);
        }
        let mut winner = None;
        for (score, motion) in ranked {
            let references = self.selected_b_references(primary, motion.indices);
            let ceiling = winner.as_ref().map_or(original.cost, |(unit, _): &(TemporalUnit, i64)| unit.cost);
            let Some(trial) = self.solve_b_motion(references, xy, side, quant, original, motion, false, ceiling)
                else { continue };
            if trial.cost < ceiling && trial.errors.iter().zip(original.errors).zip(&original.samples)
                .all(|((&after, before), old)| (after - before) * 1000 <= policy.loss_milli * old.len() as i64)
            {
                winner = Some((trial, baseline - score));
            }
        }
        if let Some((unit, gain)) = winner.as_ref().filter(|_| policy.trace) {
            let [x, y] = xy;
            eprintln!("R234_PAIR\t{span}\t{x}\t{y}\t{side}\t{gain}\t{}\t{}\t{}\t{}",
                      original.cost - unit.cost, initial.lists, unit.lists,
                      usize::from(initial.vectors[0] != unit.vector && initial.vectors[1] != unit.future));
        }
        winner.map(|(unit, _)| unit)
    }

    pub(super) fn trace_anchor_residual(&self, tree: &Tree, xy: [usize; 2], side: usize, poc: u8) {
        let [x, y] = xy;
        match tree {
            Tree::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    if let Some(child) = child {
                        self.trace_anchor_residual(child, [x + dx * half, y + dy * half], half, poc);
                    }
                }
            }
            Tree::Temporal(unit) if unit.partition.is_none() => {
                let plane = &self.planes[0];
                if x + side > plane.width || y + side > plane.height {
                    return;
                }
                let Some((reference, motion)) = self.inter_prediction_at(xy, side, unit) else { return };
                let statistics = match side {
                    8 => self.anchor_moments::<8>(plane, reference, &motion, xy),
                    16 => self.anchor_moments::<16>(plane, reference, &motion, xy),
                    32 => self.anchor_moments::<32>(plane, reference, &motion, xy),
                    _ => return,
                };
                eprintln!("R234_RESIDUAL\t{poc}\t{x}\t{y}\t{side}\t{}\t{}\t{}\t{}",
                          statistics[0], statistics[1], statistics[2], u8::from(unit.blocks[0].coded()));
            }
            _ => {}
        }
    }

    pub(super) fn anchor_moments<const N: usize>(
        &self, plane: &Plane<'_, T>, reference: &Reference, motion: &GuardedPrediction<'_>,
        xy: [usize; 2],
    ) -> [i64; 3] {
        let source = plane.source_block::<N>(xy[0], xy[1]);
        let prediction = reconstruct_inter_prediction::<N, _>(plane, &reference.planes[0], xy, 0, motion);
        residual_moments::<N>(|x, y| source[y][x] - prediction[y][x])
    }
}

#[cfg(test)]
#[test]
fn separates_a_constant_and_linear_residual_from_texture() {
    let [total, dc, slopes] = residual_moments::<8>(|x, y| 7 + 2 * x as i32 - 3 * y as i32);
    assert_eq!(total, dc + slopes);
    let [total, dc, slopes] = residual_moments::<8>(|x, y| if (x + y) % 2 == 0 { 5 } else { -5 });
    assert_eq!([total, dc, slopes], [1600, 0, 0]);
}
