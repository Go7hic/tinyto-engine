use super::*;

pub(super) type BGrid = [[u16; 8]; 8];

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) mod b_grid_neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) fn neon_b_grid() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R130_B_NEON_GRID").as_deref() == Ok("1"))
}

pub(super) fn cache_b_prediction_grid() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R120_B_GRID_CACHE").as_deref() == Ok("1"))
}

pub(super) fn simple_b_interpolation() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R120_B_AXIS_TAPS").as_deref() == Ok("1"))
}

pub(super) fn bounded_b_satd() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R121_B_SATD_BOUND").as_deref() == Ok("1"))
}

#[derive(Clone, Copy, Default)]
pub(super) struct BoundaryMotion {
    pub(super) margin: u8,
    pub(super) guard_planes: usize,
}

impl BoundaryMotion {
    pub(super) fn for_picture(role: u8, preview: bool) -> Self {
        (&crate::scoped_once!(Option<(u8, BoundaryMotion, bool)>, || {
            let input = crate::preset::tuning_var("R267_EDGE_MOTION").ok()?;
            let (roles, margin) = input.split_once(',')?;
            let guard_planes = match crate::preset::tuning_var("R267_EDGE_GUARD").as_deref() {
                Ok("luma") => 1,
                Ok("planes") => 3,
                _ => 0,
            };
            let setting = Self { margin: margin.parse::<u8>().ok()?.min(32), guard_planes };
            let apply_preview = crate::preset::tuning_var("R267_EDGE_PREVIEW").as_deref() != Ok("0");
            Some((roles.parse().ok()?, setting, apply_preview))
        })).filter(|(roles, _, apply_preview)| roles & role != 0 && (!preview || *apply_preview))
            .map_or_else(Self::default, |(_, setting, _)| setting)
    }

    pub(super) fn for_past_picture() -> Self {
        let margin = crate::scoped_once!(u8, || {
            crate::preset::tuning_var("R268_P_EDGE").ok().and_then(|text| text.parse::<u8>().ok())
                .unwrap_or(0).min(32)
        });
        Self { margin, guard_planes: 0 }
    }
}

#[cold]
pub(super) fn boundary_grid_score(
    source: &[[i32; 8]; 8],
    references: [&[u8]; 2],
    dimensions: [usize; 2],
    position: [usize; 2],
    side: usize,
    step: usize,
    lists: u8,
    vectors: [Vector; 2],
    weight: i32,
    margin: u8,
    metric: i64,
    cutoff: u32,
) -> Option<u32> {
    if margin == 0 {
        return None;
    }
    let mut filters = [None; 2];
    for (list, filter) in filters.iter_mut().enumerate() {
        if lists & (1 << list) != 0 {
            *filter = Some(BoundaryBilinear::new(dimensions, position, side, vectors[list], margin)?);
        }
    }
    let sample = |list: usize, dy, dx| filters[list].unwrap().scaled_sample(references[list], [dx, dy]);
    let prediction = |dy, dx| match lists {
        1 => (sample(0, dy, dx) * weight + 64) >> 7,
        2 => (sample(1, dy, dx) * (16 - weight) + 64) >> 7,
        _ => (sample(0, dy, dx) * weight + sample(1, dy, dx) * (16 - weight) + 128) >> 8,
    };
    let count = side / step;
    if metric == 2 && matches!(count, 4 | 8) {
        return bounded_grid_satd(source, step, count, cutoff, prediction);
    }
    let mut cost = 0;
    for (y, row) in source[..count].iter().enumerate() {
        for (x, &value) in row[..count].iter().enumerate() {
            let error = value - prediction(y * step + step / 2, x * step + step / 2).clamp(0, 255);
            cost += if metric == 1 { (error * error) as u32 } else { error.unsigned_abs() };
        }
        if cost >= cutoff {
            return None;
        }
    }
    Some(cost)
}

pub(super) fn bounded_grid_satd(
    source: &[[i32; 8]; 8], step: usize, count: usize, cutoff: u32,
    prediction: impl Fn(usize, usize) -> i32,
) -> Option<u32> {
    let half = step / 2;
    let residual = |y: usize, x: usize| {
        source[y][x] - prediction(y * step + half, x * step + half).clamp(0, 255)
    };
    let mut score = 0;
    for (row, col) in [(0, 0), (0, 4), (4, 0), (4, 4)].into_iter().take(if count == 8 { 4 } else { 1 }) {
        let center = residual(row + 1, col + 1);
        // The inverse Hadamard matrix has unit entries divided by 16.
        // A single residual bounds the sum of absolute transform terms.
        if score + 8 * center.unsigned_abs() > cutoff { return None; }
        let tile = std::array::from_fn(|dy| std::array::from_fn(|dx| {
            if (dy, dx) == (1, 1) { center } else { residual(row + dy, col + dx) }
        }));
        score += satd4_local(tile);
        if score > cutoff { return None; }
    }
    Some(score)
}

pub(super) struct BGridCache {
    pub(super) keys: [Option<Vector>; 32],
    pub(super) grids: [BGrid; 32],
}

impl BGridCache {
    pub(super) fn new() -> Self {
        Self { keys: [None; 32], grids: [[[0; 8]; 8]; 32] }
    }

    pub(super) fn grid(&mut self, vector: Vector, make: impl FnOnce() -> BGrid) -> &BGrid {
        let [x, y] = [vector.x, vector.y].map(|value| u32::from(value as u16));
        let slot = ((x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0xec13_ef19)) >> 27) as usize;
        if self.keys[slot] != Some(vector) {
            self.keys[slot] = Some(vector);
            self.grids[slot] = make();
        }
        &self.grids[slot]
    }
}

#[derive(Clone, Copy)]
pub(super) enum SharedSampleCost {
    Exact(u32),
    RejectedAt(u32),
}

pub(super) struct SamePictureScores {
    pub(super) epoch: u32,
    pub(super) stamps: [u32; 128],
    pub(super) entries: [(Vector, SharedSampleCost); 128],
}

impl Default for SamePictureScores {
    fn default() -> Self {
        Self {
            epoch: 0,
            stamps: [0; 128],
            entries: [(Vector::ZERO, SharedSampleCost::Exact(0)); 128],
        }
    }
}

impl SamePictureScores {
    #[cfg(test)]
    pub(super) fn with_center(score: u32) -> Self {
        let mut out = Self::default();
        out.reset_with_center(score);
        out
    }

    #[inline]
    pub(super) fn reset_with_center(&mut self, score: u32) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamps.fill(0);
            self.epoch = 1;
        }
        self.stamps[0] = self.epoch;
        self.entries[0] = (Vector::ZERO, SharedSampleCost::Exact(score));
    }

    #[inline(always)]
    pub(super) fn lookup(&self, slot: usize, vector: Vector) -> Option<SharedSampleCost> {
        (self.stamps[slot] == self.epoch && self.entries[slot].0 == vector)
            .then_some(self.entries[slot].1)
    }

    #[inline(always)]
    pub(super) fn insert(&mut self, slot: usize, vector: Vector, cost: SharedSampleCost) {
        self.stamps[slot] = self.epoch;
        self.entries[slot] = (vector, cost);
    }

    #[cfg(test)]
    pub(super) fn score(&mut self, vector: Vector, cutoff: u32, evaluate: impl FnOnce() -> Option<u32>) -> Option<u32> {
        let x = u32::from(vector.x as u16);
        let y = u32::from(vector.y as u16);
        let slot = ((x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0xec13_ef19)) >> 25) as usize;
        if let Some(cost) = self.lookup(slot, vector) {
            match cost {
                SharedSampleCost::Exact(score) => return (score < cutoff).then_some(score),
                SharedSampleCost::RejectedAt(limit) if cutoff <= limit => return None,
                SharedSampleCost::RejectedAt(_) => {}
            }
        }
        let score = evaluate();
        let remembered = score.map_or(SharedSampleCost::RejectedAt(cutoff), SharedSampleCost::Exact);
        self.insert(slot, vector, remembered);
        score.filter(|&score| score < cutoff)
    }
}

pub(super) fn cached_b_satd(
    source: &[[i32; 8]; 8], past: Option<&BGrid>, future: Option<&BGrid>,
    weight: i32, count: usize,
) -> u32 {
    let bi = past.is_some() && future.is_some();
    let tile = |row: usize, col: usize| {
        satd4_local(std::array::from_fn(|dy| std::array::from_fn(|dx| {
            let (y, x) = (row + dy, col + dx);
            let a = past.map_or(0, |grid| i32::from(grid[y][x]) * weight);
            let b = future.map_or(0, |grid| i32::from(grid[y][x]) * (16 - weight));
            let predicted = if bi { (a + b + 128) >> 8 } else { (a + b + 64) >> 7 };
            source[y][x] - predicted.clamp(0, 255)
        })))
    };
    let first = tile(0, 0);
    if count == 8 { first + tile(0, 4) + tile(4, 0) + tile(4, 4) } else { first }
}

#[cfg(test)]
mod motion_score_tests {
    use super::*;

    #[test]
    fn repeated_sample_scores_respect_stricter_and_looser_limits() {
        let target = Vector { x: -18, y: 33 };
        let mut cache = SamePictureScores::with_center(100);
        assert_eq!(cache.score(Vector::ZERO, 101, || unreachable!()), Some(100));
        assert_eq!(cache.score(Vector::ZERO, 100, || unreachable!()), None);
        assert_eq!(cache.score(target, 23, || None), None);
        assert_eq!(cache.score(target, 19, || unreachable!()), None);
        assert_eq!(cache.score(target, 32, || Some(28)), Some(28));
        assert_eq!(cache.score(target, 31, || unreachable!()), Some(28));
        assert_eq!(cache.score(target, 21, || unreachable!()), None);
    }

    #[test]
    fn sampled_motion_bound_rejects_only_scores_above_cutoff() {
        let mut seed = 2026u32;
        for count in [4, 8] {
            for step in [1, 2, 4] {
                for _ in 0..32 {
                    let mut pixel = || {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 24) as i32
                    };
                    let source = std::array::from_fn(|_| std::array::from_fn(|_| pixel()));
                    let shifted: [[i32; 8]; 8] = std::array::from_fn(|_| std::array::from_fn(|_| pixel()));
                    let prediction = |y: usize, x: usize| shifted[y / step][x / step];
                    let full = fixed_grid_satd(&source, step, count, prediction);
                    for limit in [0, full / 2, full.saturating_sub(1), full, full + 1, u32::MAX] {
                        let reduced = bounded_grid_satd(&source, step, count, limit, prediction);
                        assert_eq!(reduced, (full <= limit).then_some(full));
                    }
                }
            }
        }
    }
}
