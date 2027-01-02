use super::*;

#[derive(Clone, Copy)]
pub(super) struct LocalBMeanSearch {
    pub(super) mean_weight: i64,
    pub(super) minimum_milli: i64,
    pub(super) wide: bool,
    #[cfg(r338_b_refinement_dc)]
    pub(super) rank_with_exact_motion: bool,
}

impl LocalBMeanSearch {
    pub(super) fn for_picture(poc: u8) -> Option<Self> {
        let (search, allowed) = crate::scoped_once!(Option<(LocalBMeanSearch, [bool; 256])>, || {
            let raw = crate::preset::tuning_var("R323_B_LOCAL_MEAN").ok()?;
            let mut values = raw.split(',');
            let mean_weight = values.next()?.parse::<i64>().ok()?.clamp(0, 400);
            let minimum_milli = values.next()?.parse::<i64>().ok()?.clamp(0, 65_025_000);
            let mode = values.next();
            let search = Self {
                mean_weight,
                minimum_milli,
                wide: mode == Some("wide"),
                #[cfg(r338_b_refinement_dc)]
                rank_with_exact_motion: mode == Some("rank"),
            };
            let mut allowed = [true; 256];
            if let Ok(positions) = crate::preset::tuning_var("R323_B_LOCAL_PICTURES") {
                allowed.fill(false);
                for position in positions.split(',') {
                    allowed[usize::from(position.parse::<u8>().ok()?)] = true;
                }
            }
            Some((search, allowed))
        })?;
        allowed[usize::from(poc)].then_some(search)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refine_local_b_mean(
        &self, primary: [&Reference; 2], position: [usize; 2], side: usize,
        q: Quantization, base: &TemporalUnit,
    ) -> Option<TemporalUnit> {
        let search = self.b_local_mean?;
        #[cfg(r338_b_refinement_dc)]
        if search.rank_with_exact_motion {
            return None;
        }
        if !matches!(side, 8 | 16) || base.partition.is_some() || base.transform.is_some()
            || base.b_rectangles.is_some() || base.low_error_and_rate(side, q)
        {
            return None;
        }
        const GRID: usize = 8;
        let step = side / GRID;
        let tile = 4 / step;
        let plane = &self.planes[0];
        let [x, y] = position;
        let source: [[i32; GRID]; GRID] = std::array::from_fn(|row| std::array::from_fn(|column| {
            plane.original(x + column * step + step / 2, y + row * step + step / 2)
        }));
        let initial = base.b_motion();
        let refs = self.selected_b_references(primary, initial.indices);
        let samples = |list: usize, vector| {
            if !initial.uses(list) {
                return Some([[0; GRID]; GRID]);
            }
            let filter = self.reference_filter(position, side, vector, false)?;
            Some(filter.predict_sparse_internal::<GRID>(self.motion_reference(refs[list]).luma(), plane.stride, step))
        };
        let mut grids = [samples(0, initial.vectors[0])?, samples(1, initial.vectors[1])?];
        let weight = self.b_weight;
        let measure = |grids: &[[[i32; GRID]; GRID]; 2]| {
            local_b_errors(&source, grids, tile, weight, initial.lists == 3)
        };
        let (squared, means) = measure(&grids);
        if squared * 1000 < search.minimum_milli * (GRID * GRID) as i64 {
            return None;
        }
        let signal = self.b_signal_model(position, side);
        let cost = |squared, means, motion| {
            // The sampled SSE is scaled to the block area. A tile's mean
            // contributes sum² divided by its sample count to the SSE.
            let error = squared + means * search.mean_weight / (100 * (tile * tile) as i64);
            error * (step * step) as i64 + q.lambda * signal(motion)
        };
        let mut best = cost(squared, means, initial);
        let mut motion = initial;
        let steps: &[i16] = if search.wide { &[4, 2, 1] } else { &[1] };
        let compass = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];
        for &distance in steps {
            for list in 0..2 {
                if !motion.uses(list) {
                    continue;
                }
                let center = motion.vectors[list];
                let mut selected = grids[list];
                for (dx, dy) in compass {
                    let vector = Vector { x: center.x + dx * distance, y: center.y + dy * distance };
                    let Some(grid) = samples(list, vector) else { continue; };
                    grids[list] = grid;
                    let mut trial = motion;
                    trial.vectors[list] = vector;
                    let (squared, means) = measure(&grids);
                    let score = cost(squared, means, trial);
                    if score < best {
                        best = score;
                        motion = trial;
                        selected = grid;
                    }
                }
                grids[list] = selected;
            }
        }
        if motion == initial {
            return None;
        }
        self.solve_b_motion(refs, position, side, q, base, motion, false, base.cost)
    }
}

pub(super) fn local_b_errors<const N: usize>(
    source: &[[i32; N]; N], planes: &[[[i32; N]; N]; 2],
    tile: usize, weight: i32, bidirectional: bool,
) -> (i64, i64) {
    let (shift, round) = if bidirectional { (10, 512) } else { (9, 256) };
    let mut energy = 0;
    let mut means = 0;
    for top in (0..N).step_by(tile) {
        for left in (0..N).step_by(tile) {
            let mut residual = 0;
            for y in top..top + tile {
                for x in left..left + tile {
                    let total = weight * planes[0][y][x] + (16 - weight) * planes[1][y][x];
                    let error = source[y][x] - ((total + round) >> shift).clamp(0, 255);
                    energy += error * error;
                    residual += error;
                }
            }
            means += residual * residual;
        }
    }
    (i64::from(energy), i64::from(means))
}
