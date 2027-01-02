use super::*;

#[derive(Clone, Copy)]
pub(super) struct PBlockRefinement {
    pub(super) reference_span: u32,
    pub(super) minimum_side: usize,
    pub(super) minimum_mse: u32,
    pub(super) gain: u32,
    pub(super) start_step: i16,
    pub(super) chroma_weight: u32,
    #[cfg(r304_p_dc)]
    pub(super) dc_percent: u32,
}

impl PBlockRefinement {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<PBlockRefinement>, || {
            let value = crate::preset::tuning_var("R164_P_REFINE").ok()?;
            let mut fields = value.split(',');
            Some(Self {
                reference_span: fields.next()?.parse::<u32>().ok()?.max(1),
                minimum_side: fields.next()?.parse::<usize>().ok()?.clamp(8, 32),
                minimum_mse: fields.next()?.parse::<u32>().ok()?.clamp(1, 128),
                gain: fields.next()?.parse::<u32>().ok()?.min(50),
                start_step: fields.next()?.parse::<i16>().ok()?.clamp(1, 16),
                chroma_weight: fields
                    .next()
                    .and_then(|value| value.parse::<u32>().ok())
                    .unwrap_or(0)
                    .min(4),
                #[cfg(r304_p_dc)]
                dc_percent: crate::preset::tuning_var("R304_P_DC")
                    .ok()
                    .and_then(|value| value.parse::<u32>().ok())
                    .unwrap_or(0)
                    .min(100),
            })
        })
    }
}

pub(super) fn p_secondary_seed(span: u32) -> bool {
    (crate::scoped_once!(Option<u32>, || crate::preset::tuning_var("R164_P_SECONDARY").ok()?.parse().ok()))
        .is_some_and(|minimum| span >= minimum)
}

pub(super) fn use_dense_p_grid(span: u32, side: usize) -> bool {
    type Minimum = (u32, usize);
    (&crate::scoped_once!(Option<Minimum>, || {
            let value = crate::preset::tuning_var("R164_P_GRID").ok()?;
            let (span, side) = value.split_once(',')?;
            Some((span.parse().ok()?, side.parse::<usize>().ok()?.clamp(8, 32)))
        }))
        .is_some_and(|(minimum_span, minimum_side)| span >= minimum_span && side >= minimum_side)
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refine_difficult_p_block(
        &self,
        reference: &Reference,
        original: &MotionProbe,
        incumbent: Vector,
        finalist_vectors: &[Vector],
        predictors: Option<[Option<Vector>; 2]>,
        rate_weight: u32,
    ) -> Option<Vector> {
        let settings = PBlockRefinement::read()?;
        let older = self
            .older_reference
            .is_some_and(|past| std::ptr::eq(past, reference));
        if original.side < settings.minimum_side
            || self.p_distances[usize::from(older)].unsigned_abs() < settings.reference_span
        {
            return None;
        }
        let probe = MotionProbe::new(&self.planes[0], original.position, original.side, 2);
        let chroma = (settings.chroma_weight != 0).then(|| {
            [1, 2].map(|component| {
                MotionProbe::new(
                    &self.planes[component],
                    original.position.map(|value| value / 2),
                    original.side / 2,
                    1,
                )
            })
        });
        let local_dc = local_motion_dc_percent();
        let score = |vector: Vector, cutoff: u32| {
            let rate = predictors.map_or_else(
                || vector.estimated_bits(),
                |predictions| crate::heic::motion::past_vector_bins(vector, predictions),
            ) as u32
                * rate_weight;
            let maximum_error = cutoff.checked_sub(rate)?;
            let [filter, color] =
                self.motion_filters(reference, probe.position, probe.side, vector)?;
            #[cfg(r304_p_dc)]
            let (error, raw_error) = if local_dc > 0 {
                let predicted = filter.predict_sparse_internal::<8>(
                    &reference.planes[0], probe.dimensions[0], probe.step,
                );
                let difference = |x: usize, y: usize| {
                    probe.source[y][x] - ((predicted[y][x] + 32) >> 6).clamp(0, 255)
                };
                let [sse, dc, _] = residual_moments::<8>(difference);
                let cost = sse + local_dc * tile_mean_error::<8>(difference) / 1600
                    - dc * i64::from(settings.dc_percent) / 100;
                if cost >= i64::from(maximum_error) {
                    return None;
                }
                (cost as u32, sse as u32)
            } else if settings.dc_percent > 0 {
                probe.grid_luma_cost::<8, true>(
                    &reference.planes[0], filter, maximum_error, settings.dc_percent,
                )?
            } else {
                probe.grid_luma_cost::<8, false>(&reference.planes[0], filter, maximum_error, 0)?
            };
            #[cfg(not(r304_p_dc))]
            let (error, raw_error) =
                probe.grid_luma_cost::<8, false>(&reference.planes[0], filter, maximum_error, 0)?;
            let mut cost = error + rate;
            if let Some(planes) = &chroma {
                for (plane, pixels) in planes.iter().zip(&reference.planes[1..]) {
                    let limit = cutoff.checked_sub(cost)?.div_ceil(settings.chroma_weight);
                    cost += settings.chroma_weight
                        * plane.grid_luma_score::<4>(pixels, color, limit)?;
                }
            }
            Some((cost, raw_error))
        };
        let (initial, error) = score(incumbent, u32::MAX)?;
        if error < settings.minimum_mse * 64 {
            return None;
        }
        let mut winner = (initial, incumbent);
        let mut seen = [Vector::ZERO; 48];
        let mut count = 0;
        let mut offer = |vector, winner: &mut (u32, Vector)| {
            if vector == incumbent || seen[..count].contains(&vector) {
                return;
            }
            if let Some(slot) = seen.get_mut(count) {
                *slot = vector;
                count += 1;
            }
            if let Some((cost, _)) = score(vector, winner.0) {
                *winner = (cost, vector);
            }
        };
        for &vector in finalist_vectors {
            offer(vector, &mut winner);
        }
        for step in [16, 8, 4, 2, 1] {
            if step > settings.start_step {
                continue;
            }
            let center = winner.1;
            for [dx, dy] in [
                [-1, 0],
                [1, 0],
                [0, -1],
                [0, 1],
                [-1, -1],
                [-1, 1],
                [1, -1],
                [1, 1],
            ] {
                offer(
                    Vector {
                        x: center.x.saturating_add(dx * step),
                        y: center.y.saturating_add(dy * step),
                    },
                    &mut winner,
                );
            }
        }
        (winner.1 != Vector::ZERO
            && winner.1 != incumbent
            && !finalist_vectors.contains(&winner.1)
            && 100 * winner.0 <= (100 - settings.gain) * initial)
            .then_some(winner.1)
    }
}
