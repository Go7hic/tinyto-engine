use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorMotionSearch {
    pub(super) span: [i32; 2],
    pub(super) sides: [usize; 2],
    pub(super) minimum_error_milli: i64,
    pub(super) radius: i16,
    pub(super) finalists: usize,
    pub(super) allow_single: bool,
    pub(super) maximum_drift_milli: Option<i64>,
    pub(super) dc_discount: i64,
    pub(super) quantized_percent: i64,
    pub(super) replaces_sparse_refinement: bool,
    pub(super) trace: bool,
}

impl AnchorMotionSearch {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<AnchorMotionSearch>, || {
            let value = crate::preset::tuning_var("R191_ANCHOR_MOTION").ok()?;
            let mut fields = value.split(',');
            let first = fields.next()?.parse::<i32>().ok()?.clamp(1, 32);
            let last = fields.next()?.parse::<i32>().ok()?.clamp(first, 32);
            let sides = match fields.next()? {
                "small" => [8; 2],
                side => [side.parse::<usize>().ok()?.clamp(16, 32), 32],
            };
            Some(Self {
                span: [first, last],
                sides,
                minimum_error_milli: fields.next()?.parse::<i64>().ok()?.clamp(0, 100_000),
                radius: fields.next()?.parse::<i16>().ok()?.clamp(1, 4),
                finalists: fields.next()?.parse::<usize>().ok()?.clamp(1, 4),
                allow_single: fields.next() == Some("single"),
                maximum_drift_milli: fields.next().and_then(|value| {
                    value.parse::<i64>().ok().map(|limit| limit.clamp(0, 65_025_000))
                }),
                dc_discount: fields.next().and_then(|value| value.parse::<i64>().ok())
                    .unwrap_or(0).clamp(0, 100),
                quantized_percent: crate::preset::tuning_var("R261_ANCHOR_RESIDUAL_COST").ok()
                    .and_then(|value| value.parse::<i64>().ok()).unwrap_or(0).clamp(0, 100),
                replaces_sparse_refinement: fields.next() == Some("replace"),
                trace: crate::preset::tuning_var("R191_MOTION_TRACE").as_deref() == Ok("1"),
            })
        })
    }
}

pub(super) fn anchor_prediction_sse<const N: usize>(
    source: &[[i32; N]; N],
    predictions: [&[[i32; N]; N]; 2],
    lists: u8,
    dc_discount: i64,
) -> i64 {
    let [left, right] = predictions;
    let value = |a: i32, b: i32| match lists {
        1 => (a + 32) >> 6,
        2 => (b + 32) >> 6,
        _ => (a + b + 64) >> 7,
    };
    let errors = source.iter().flatten().zip(left.iter().flatten()).zip(right.iter().flatten())
        .map(|((&source, &a), &b)| {
            i64::from(source - value(a,b).clamp(0,255))
        });
    let mean = if dc_discount == 0 { 0 } else { errors.clone().sum::<i64>() };
    // An almost constant offset can be represented with one DC level.
    errors.map(|e| e * e).sum::<i64>() - dc_discount * mean * mean / (100 * N * N) as i64
}

pub(super) fn anchor_quantized_cost<const N: usize>(
    source: &[[i32; N]; N],
    [first, second]: [&[[i32; N]; N]; 2],
    lists: u8,
    q: Quantization,
    scaling: transform::ScalingList,
) -> i64 {
    let prediction = predict_b_samples::<N>(|list| if list == 0 { *first } else { *second }, lists, 8);
    let residual: [[i32; N]; N] =
        std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - prediction[y][x]));
    let transformed = transform::forward_inter_dct(residual);
    let step = 64 * N as i64 * i64::from(q.scale[0]);
    let mut error = 0;
    let levels: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
        let magnitude = transformed[y][x].abs();
        let step = step * i64::from(scaling.factor::<N>(x, y)) / 16;
        let level = (magnitude + step / 2) / step;
        error += (magnitude - level * step).pow(2);
        level as i32
    }));
    let signal = approximate_coefficient_bits(&levels);
    let bits = if signal == 0 { 0 } else { residual_bits(&levels, signal, 8) };
    error / (4096 * N as i64).pow(2) + q.lambda * bits
}

#[cfg(test)]
#[test]
fn anchor_difference_counts_only_the_signaled_motion_lists() {
    let a = [[640; 4]; 4];
    let b = [[1408; 4]; 4];
    let target = [[12; 4]; 4];
    assert_eq!(anchor_prediction_sse(&target, [&a, &b], 1, 0), 16 * 4);
    assert_eq!(anchor_prediction_sse(&target, [&a, &b], 2, 0), 16 * 100);
    assert_eq!(anchor_prediction_sse(&target, [&a, &b], 3, 0), 16 * 16);
    assert_eq!(anchor_prediction_sse(&target, [&a, &b], 3, 100), 0);
}

#[cfg(test)]
#[test]
fn anchor_quantized_cost_uses_only_active_predictions() {
    let first = [[640; 16]; 16];
    let second = [[1408; 16]; 16];
    let source = [[10; 16]; 16];
    let q = Quantization { scale: [576; 3], lambda: 32 };
    let flat = transform::ScalingList::FLAT;
    assert_eq!(anchor_quantized_cost(&source, [&first, &second], 1, q, flat), 0);
    assert!(anchor_quantized_cost(&source, [&first, &second], 2, q, flat) > 0);
    assert!(anchor_quantized_cost(&source, [&first, &second], 3, q, flat) > 0);
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn anchor_motion_policy(&self, side: usize) -> Option<AnchorMotionSearch> {
        let policy = AnchorMotionSearch::get()?;
        let [[span, _], [older, _]] = self.bi_distance?;
        ((policy.span[0]..=policy.span[1]).contains(&span) && older > 0
            && self.depth == 8 && self.b_weight == 8 && (policy.sides[0]..=policy.sides[1]).contains(&side))
            .then_some(policy)
    }

    pub(super) fn refine_anchor_motion(
        &self, primary: [&Reference; 2], position: [usize; 2], side: usize,
        q: Quantization, base: &TemporalUnit,
    ) -> Option<TemporalUnit> {
        let policy = self.anchor_motion_policy(side)?;
        if !base.blocks[0].coded()
            || base.partition.is_some() || base.transform.is_some()
        {
            return None;
        }
        let initial = base.b_motion();
        let (motion, gain) = match side {
            8 => self.anchor_motion_candidate::<8>(primary, position, q, initial, policy),
            16 => self.anchor_motion_candidate::<16>(primary, position, q, initial, policy),
            32 => self.anchor_motion_candidate::<32>(primary, position, q, initial, policy),
            _ => None,
        }?;
        let references = self.selected_b_references(primary, motion.indices);
        let unit = self.solve_b_motion(references, position, side, q, base, motion, false, base.cost)?;
        if side == 8 && unit.errors.into_iter().zip(base.errors).any(|(new, old)| new > old) {
            return None;
        }
        if let Some(limit) = policy.maximum_drift_milli {
            for (before, after) in base.samples.iter().zip(&unit.samples) {
                let drift = before.iter().zip(after).map(|(&a,&b)| {
                    (i64::from(a) - i64::from(b)).pow(2)
                }).sum::<i64>();
                if drift * 1000 > limit * before.len() as i64 {
                    return None;
                }
            }
        }
        if policy.trace {
            let span = self.bi_distance.unwrap()[0][0];
            eprintln!("R191_MOTION\t{span}\t{}\t{}\t{side}\t{gain}\t{}\t{}\t{}",
                position[0],position[1],base.cost-unit.cost,initial.lists,motion.lists);
        }
        Some(unit)
    }

    pub(super) fn anchor_motion_candidate<const N: usize>(
        &self, primary: [&Reference; 2], position: [usize; 2], q: Quantization,
        initial: BMotion, policy: AnchorMotionSearch,
    ) -> Option<(BMotion, i64)> {
        let luma = &self.planes[0];
        let [x,y] = position;
        let references = self.selected_b_references(primary, initial.indices)
            .map(|reference| self.motion_reference(reference));
        let filter = |v| self.reference_filter(position, N, v, false);
        let step = N / 8;
        let source: [[i32; 8]; 8] = std::array::from_fn(|dy| std::array::from_fn(|dx| {
            luma.original(x + dx * step + step / 2, y + dy * step + step / 2)
        }));
        let small = |list: usize, vector| {
            Some(filter(vector)?.predict_sparse_internal::<8>(
                &references[list].planes[0],luma.stride,step,
            ))
        };
        let sparse = [
            if initial.uses(0) { small(0,initial.vectors[0])? } else { [[0;8];8] },
            if initial.uses(1) { small(1,initial.vectors[1])? } else { [[0;8];8] },
        ];
        if 1000 * anchor_prediction_sse(&source,[&sparse[0],&sparse[1]],initial.lists,0)
            < 64 * policy.minimum_error_milli
        {
            return None;
        }

        let signal = self.b_signal_model(position, N);
        let price = |motion| q.lambda * signal(motion);
        let unpack = |list: usize, v| {
            Some(filter(v)?.predict_internal::<N>(&references[list].planes[0],luma.stride))
        };
        let mut full = [
            if initial.uses(0) { unpack(0,initial.vectors[0])? } else { [[0;N];N] },
            if initial.uses(1) { unpack(1,initial.vectors[1])? } else { [[0;N];N] },
        ];
        let source_full = luma.source_block::<N>(x,y);
        let scaling = self.options.video_scaling.list(false, false);
        let score_full = |prediction: [&[[i32; N]; N]; 2], motion: BMotion| {
            let percent = policy.quantized_percent;
            let error = if percent < 100 {
                anchor_prediction_sse(&source_full, prediction, motion.lists, policy.dc_discount)
            } else { 0 };
            let residual = if percent > 0 {
                anchor_quantized_cost(&source_full, prediction, motion.lists, q, scaling)
            } else { 0 };
            (error * (100 - percent) + residual * percent) / 100 + price(motion)
        };
        let original = score_full([&full[0], &full[1]], initial);
        let (mut score, mut winner) = (original, initial);
        let (mut same_mode_score, mut same_mode) = (original, initial);
        for list in 0..2 {
            if !initial.uses(list) { continue; }
            let origin = initial.vectors[list];
            let single = |v| {
                let mut mode = BMotion { lists: 1 << list, indices: [0;2], vectors: [Vector::ZERO;2] };
                mode.indices[list] = initial.indices[list];
                mode.vectors[list] = v;
                mode
            };
            let select_single = policy.allow_single && initial.lists == 3;
            let mut ranked = [[(i64::MAX, origin);4];2];
            let shortlist = |row: &mut [(i64,Vector)], score, vector| {
                let at = row.partition_point(|&(prior,_)| prior <= score);
                if at < row.len() {
                    row.copy_within(at..row.len()-1,at+1);
                    row[at] = (score,vector);
                }
            };
            let local = [-4i16,-2,-1,0,1,2,4];
            let wide = (-policy.radius..=policy.radius).map(|offset| offset * 4);
            for (dx,dy) in local.into_iter().flat_map(|dy| local.into_iter().map(move |dx| (dx,dy)))
                .chain(wide.clone().flat_map(|dy| wide.clone().map(move |dx| (dx,dy)))
                    .filter(|&(dx,dy)| dx.unsigned_abs() > 4 || dy.unsigned_abs() > 4))
            {
                // Eight-pixel blocks already sample every point. Keep the
                // refinement local and leave wider searches to the main pass.
                if N == 8 && (dx.abs() + dy.abs() > 2 || dx != 0 && dy != 0) {
                    continue;
                }
                let (Some(px),Some(py)) = (origin.x.checked_add(dx),origin.y.checked_add(dy)) else { continue; };
                let vector = Vector {x:px,y:py};
                let Some(pixels) = small(list,vector) else { continue; };
                let mut motion = initial;
                motion.vectors[list] = vector;
                let (left,right) = if list == 0 {(&pixels,&sparse[1])} else {(&sparse[0],&pixels)};
                let error = anchor_prediction_sse(&source,[left,right],motion.lists,policy.dc_discount)
                    * (step*step) as i64;
                if N != 8 || vector != origin {
                    shortlist(&mut ranked[0][..policy.finalists],error+price(motion),vector);
                }
                if select_single {
                    let motion = single(vector);
                    let error = anchor_prediction_sse(&source,[left,right],motion.lists,policy.dc_discount)
                        * (step*step) as i64;
                    shortlist(&mut ranked[1][..policy.finalists],error+price(motion),vector);
                }
            }
            let mut saved_block = full[list];
            for (mode, choices) in ranked.iter().take(1+usize::from(select_single)).enumerate() {
                for &(_,vector) in choices.iter().filter(|&&(cost,_)| cost != i64::MAX) {
                    let Some(pixels) = unpack(list,vector) else { continue; };
                    let mut motion = if mode == 0 { same_mode } else { single(vector) };
                    motion.vectors[list] = vector;
                    let mate = &full[list ^ 1];
                    let rows = if list == 0 {[&pixels,mate]} else {[mate,&pixels]};
                    let value = score_full(rows, motion);
                    if mode == 0 && value < same_mode_score {
                        same_mode_score = value;
                        same_mode = motion;
                        saved_block = pixels;
                    }
                    if value < score {
                        score = value;
                        winner = motion;
                    }
                }
            }
            full[list] = saved_block;
        }
        (winner != initial).then_some((winner, original - score))
    }
}
