//! Motion vectors and prediction syntax for P and B pictures.

use super::{
    adaptive::MIN_CU,
    cabac::{Cabac, Context},
    temporal_motion::{ColocatedField, ColocatedMotion, MOTION_SAMPLE_SIDE, TemporalBlock},
};

const MAX_SHIFT: i8 = 12;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub(super) struct Vector {
    // In quarter luma samples.
    pub x: i16,
    pub y: i16,
}

impl Vector {
    pub const ZERO: Self = Self { x: 0, y: 0 };

    pub fn vertical(pixels: i8) -> Self {
        Self {
            x: 0,
            y: i16::from(pixels) * 4,
        }
    }

    pub fn scale_distance(self, from: i32, to: i32) -> Self {
        if from == to {
            return self;
        }
        let td = from.clamp(-128, 127);
        let tb = to.clamp(-128, 127);
        let tx = (16_384 + (td.abs() >> 1)) / td;
        let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
        let scale = |v: i16| {
            let exact = factor * i32::from(v);
            (exact.signum() * ((exact.abs() + 127) >> 8)).clamp(-32_768, 32_767) as i16
        };
        Self {
            x: scale(self.x),
            y: scale(self.y),
        }
    }

    #[inline(always)]
    pub fn estimated_bits(self) -> i64 {
        self.estimated_difference_bits(Self::ZERO)
    }

    #[inline(always)]
    pub fn estimated_difference_bits(self, predictor: Self) -> i64 {
        let dx = (i32::from(self.x) - i32::from(predictor.x)).unsigned_abs();
        let dy = (i32::from(self.y) - i32::from(predictor.y)).unsigned_abs();
        let bx = if dx == 0 { 0 } else { i64::from(33 - dx.leading_zeros()) };
        let by = if dy == 0 { 0 } else { i64::from(33 - dy.leading_zeros()) };
        bx + by
    }
}

// H.265 §8.5.3.3.3, quarter-sample luma and eighth-sample 4:2:0 chroma.
const IDENTITY: [i32; 1] = [64];
const LUMA: [[i32; 8]; 3] = [
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];
const CHROMA: [[i32; 4]; 7] = [
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

#[cfg(r326_luma_cache)]
mod horizontal_luma;
#[cfg(r326_luma_cache)]
use horizontal_luma::*;
#[cfg(r326_luma_cache)]
pub(super) use horizontal_luma::HorizontalLumaCache;

/// Bilinear samples used to rank motion candidates at a coded picture edge.
#[derive(Clone, Copy)]
pub(super) struct BoundaryBilinear {
    origin: [i32; 2],
    fractions: [i32; 2],
    dimensions: [usize; 2],
}

impl BoundaryBilinear {
    pub fn new(
        dimensions: [usize; 2], position: [usize; 2], side: usize, vector: Vector, margin: u8,
    ) -> Option<Self> {
        if margin == 0 || dimensions.contains(&0) {
            return None;
        }
        let vectors = [vector.x, vector.y];
        let fractions = vectors.map(|v| i32::from(v.rem_euclid(4)));
        let origin = std::array::from_fn(|axis| {
            position[axis] as i32 + i32::from(vectors[axis].div_euclid(4))
        });
        let margin = i32::from(margin);
        for axis in 0..2 {
            let end = origin[axis] + side as i32 + i32::from(fractions[axis] != 0);
            if origin[axis] < -margin || end > dimensions[axis] as i32 + margin {
                return None;
            }
        }
        Some(Self { origin, fractions, dimensions })
    }

    pub fn scaled_sample(self, plane: &[u8], [dx, dy]: [usize; 2]) -> i32 {
        let [width, height] = self.dimensions;
        let [fx, fy] = self.fractions;
        let [x, y] = [self.origin[0] + dx as i32, self.origin[1] + dy as i32];
        let [x0, x1] = [x, x + 1].map(|at| at.clamp(0, width as i32 - 1) as usize);
        let [y0, y1] = [y, y + 1].map(|at| at.clamp(0, height as i32 - 1) as usize * width);
        let top = i32::from(plane[y0 + x0]) * (4 - fx) + i32::from(plane[y0 + x1]) * fx;
        let bottom = i32::from(plane[y1 + x0]) * (4 - fx) + i32::from(plane[y1 + x1]) * fx;
        top * (4 - fy) + bottom * fy
    }
}

// Accumulate a whole output row per tap so the inner loop can vectorize.
#[inline]
fn fractional_row<const N: usize>(rows: &[[i32; N]], weights: &[i32]) -> [i32; N] {
    let mut result = [0; N];
    for (&weight, row) in weights.iter().zip(rows) {
        for (value, &sample) in result.iter_mut().zip(row) {
            *value += weight * sample;
        }
    }
    result.map(|value| value >> 6)
}

#[derive(Clone, Copy)]
pub(super) struct Interpolation {
    start: [usize; 2],
    end: [usize; 2],
    filters: [&'static [i32]; 2],
    // Signed distances from the first in-picture sample to the first tap.
    boundary: Option<[i16; 2]>,
}

impl Interpolation {
    pub fn new(
        position: [usize; 2],
        side: usize,
        dimensions: [usize; 2],
        vector: Vector,
        chroma: bool,
    ) -> Option<Self> {
        Self::with_boundary(position, side, dimensions, vector, chroma, 0)
    }

    pub fn with_boundary(
        position: [usize; 2],
        side: usize,
        dimensions: [usize; 2],
        vector: Vector,
        chroma: bool,
        margin: u8,
    ) -> Option<Self> {
        let denominator = if chroma { 8 } else { 4 };
        let mut start = [0; 2];
        let mut end = [0; 2];
        let mut filters: [&[i32]; 2] = [&IDENTITY; 2];
        let mut offsets = [0; 2];
        let mut boundary = false;
        for (axis, displacement) in [vector.x, vector.y].into_iter().enumerate() {
            let phase = displacement.rem_euclid(denominator);
            let (offset, weights): (i32, &[i32]) = if phase == 0 {
                (0, &IDENTITY)
            } else if chroma {
                (1, &CHROMA[(phase - 1) as usize])
            } else {
                (3, &LUMA[(phase - 1) as usize])
            };
            let at =
                position[axis] as i32 + i32::from(displacement.div_euclid(denominator)) - offset;
            let limit = dimensions[axis] as i32;
            let last = at + (side + weights.len() - 1) as i32;
            if at >= 0 && last <= limit {
                start[axis] = at as usize;
                end[axis] = last as usize;
            } else {
                if limit == 0 || at < -i32::from(margin) || last > limit + i32::from(margin) {
                    return None;
                }
                let first = at.clamp(0, limit - 1);
                start[axis] = first as usize;
                end[axis] = last.clamp(1, limit) as usize;
                offsets[axis] = (at - first) as i16;
                boundary = true;
            }
            filters[axis] = weights;
        }
        Some(Self {
            start,
            end,
            filters,
            boundary: boundary.then_some(offsets),
        })
    }

    fn boundary_coordinate(self, axis: usize, offset: i16, tap: usize) -> usize {
        let origin = self.start[axis] as i32 + i32::from(offset);
        (origin + tap as i32).clamp(self.start[axis] as i32, self.end[axis] as i32 - 1) as usize
    }

    pub fn uses_boundary(self) -> bool {
        self.boundary.is_some()
    }

    #[cfg(r386_merge_rate)]
    pub fn is_fractional(self) -> bool {
        self.filters.iter().any(|weights| weights.len() > 1)
    }

    #[cfg(r320_integer_prediction)]
    pub fn integer_origin(self) -> Option<[usize; 2]> {
        (self.boundary.is_none() && self.filters.iter().all(|taps| taps.len() == 1))
            .then_some(self.start)
    }

    fn boundary_sample(
        self, plane: &[u8], stride: usize, [dx, dy]: [usize; 2], offsets: [i16; 2],
    ) -> i32 {
        let [horizontal, vertical] = self.filters;
        let taps = vertical.iter().enumerate().map(|(r, &v)| {
            let y = self.boundary_coordinate(1, offsets[1], dy + r);
            let row = &plane[y * stride..(y + 1) * stride];
            let line = horizontal.iter().enumerate().map(|(c, &h)| {
                let x = self.boundary_coordinate(0, offsets[0], dx + c);
                h * i32::from(row[x])
            }).sum::<i32>();
            v * line
        }).sum::<i32>();
        taps >> 6
    }

    pub fn bounds(self, chroma: bool) -> [[usize; 2]; 2] {
        let shift = usize::from(chroma);
        [self.start.map(|p| p << shift), self.end.map(|p| p << shift)]
    }

    pub fn tap_plane(self) -> ([usize; 2], [&'static [i32]; 2]) {
        debug_assert!(self.boundary.is_none());
        (self.start, self.filters)
    }

    pub fn sample(self, plane: &[u8], stride: usize, [dx, dy]: [usize; 2]) -> i32 {
        if let Some(offsets) = self.boundary {
            return ((self.boundary_sample(plane, stride, [dx, dy], offsets) + 32) >> 6)
                .clamp(0, 255);
        }
        let [x, y] = self.start;
        let [horizontal, vertical] = self.filters;
        let mut sum = 0;
        for (row, coefficient) in vertical.iter().enumerate() {
            let at = (y + dy + row) * stride + x + dx;
            let line = &plane[at..at + horizontal.len()];
            let taps = line
                .iter()
                .zip(horizontal)
                .map(|(&v, &c)| i32::from(v) * c)
                .sum::<i32>();
            sum += *coefficient * taps;
        }
        ((sum + 2048) >> 12).clamp(0, 255)
    }

    #[inline]
    pub fn predict<const N: usize>(self, plane: &[u8], stride: usize) -> [[i32; N]; N] {
        // Shifting the full filter sum by six before adding 32 gives
        // the same final rounding as adding 2048 to the full sum.
        let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        self.predict_internal_into(plane, stride, &mut out);
        let mut block = unsafe { out.assume_init() };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if N.is_multiple_of(4) {
            use std::arch::aarch64::*;
            let ptr = block.as_mut_ptr().cast::<i32>();
            let len = N * N;
            unsafe {
                let zero = vdupq_n_s32(0);
                let max255 = vdupq_n_s32(255);
                let round = vdupq_n_s32(32);
                for i in (0..len).step_by(4) {
                    let v = vld1q_s32(ptr.add(i));
                    let s = vshrq_n_s32::<6>(vaddq_s32(v, round));
                    vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                }
            }
            return block;
        }
        for row in &mut block {
            for sample in row {
                *sample = ((*sample + 32) >> 6).clamp(0, 255);
            }
        }
        block
    }

    // H.265 8.5.3.3.3/4, eight-bit bi-prediction. Keep six fractional
    // sample bits until the two predictors are combined and rounded.
    #[inline]
    pub fn predict_internal<const N: usize>(self, plane: &[u8], stride: usize) -> [[i32; N]; N] {
        let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        self.predict_internal_into(plane, stride, &mut out);
        unsafe { out.assume_init() }
    }

    #[inline]
    pub fn predict_internal_into<const N: usize>(
        self, plane: &[u8], stride: usize, out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
    ) {
        if let Some(offsets) = self.boundary {
            out.write(self.predict_boundary(plane, stride, offsets));
            return;
        }
        self.predict_in_bounds_into(plane, stride, out);
    }

    #[cold]
    fn predict_boundary<const N: usize>(
        self, plane: &[u8], stride: usize, offsets: [i16; 2],
    ) -> [[i32; N]; N] {
        let [width, height] = self.filters.map(|taps| N + taps.len() - 1);
        let mut tile = [0; (32 + 7) * (32 + 7)];
        for (y, row) in tile[..width * height].chunks_exact_mut(width).enumerate() {
            let source_y = self.boundary_coordinate(1, offsets[1], y);
            let source = &plane[source_y * stride..(source_y + 1) * stride];
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = source[self.boundary_coordinate(0, offsets[0], x)];
            }
        }
        let local = Self { start: [0; 2], end: [width, height], boundary: None, ..self };
        let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        local.predict_in_bounds_into(&tile[..width * height], width, &mut out);
        unsafe { out.assume_init() }
    }

    #[inline]
    fn predict_in_bounds_into<const N: usize>(
        self, plane: &[u8], stride: usize, out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
    ) {
        #[cfg(all(target_arch = "aarch64", r200_interpolation))]
        if matches!(N, 8 | 16 | 32) && self.filters.iter().any(|weights| weights.len() > 1) {
            interpolation_neon::predict_into(self, plane, stride, out);
            return;
        }
        out.write(self.predict_internal_scalar(plane, stride));
    }

    fn predict_internal_scalar<const N: usize>(self, plane: &[u8], stride: usize) -> [[i32; N]; N] {
        let [x, y] = self.start;
        let [horizontal, vertical] = self.filters;
        match (horizontal.len(), vertical.len()) {
            (1, 1) => {
                return std::array::from_fn(|dy| {
                    let at = (y + dy) * stride + x;
                    let row: &[u8; N] = plane[at..at + N].try_into().unwrap();
                    row.map(|sample| i32::from(sample) << 6)
                });
            }
            (1, _) => {
                let mut result = [[0; N]; N];
                for (dy, row) in result.iter_mut().enumerate() {
                    for (tap, &weight) in vertical.iter().enumerate() {
                        let at = (y + dy + tap) * stride + x;
                        let samples: &[u8; N] = plane[at..at + N].try_into().unwrap();
                        for (value, &sample) in row.iter_mut().zip(samples) {
                            *value += weight * i32::from(sample);
                        }
                    }
                }
                return result;
            }
            _ => {}
        }
        let horizontal_row = |dy| {
            let start = (y + dy) * stride + x;
            let line = &plane[start..start + N + horizontal.len() - 1];
            let mut filtered = [0; N];
            for (tap, &weight) in horizontal.iter().enumerate() {
                let samples: &[u8; N] = line[tap..tap + N].try_into().unwrap();
                for (value, &sample) in filtered.iter_mut().zip(samples) {
                    *value += weight * i32::from(sample);
                }
            }
            filtered
        };
        if vertical.len() == 1 {
            return std::array::from_fn(horizontal_row);
        }
        let mut rows = [[0; N]; 39];
        for (dy, row) in rows[..N + vertical.len() - 1].iter_mut().enumerate() {
            *row = horizontal_row(dy);
        }
        std::array::from_fn(|dy| fractional_row::<N>(&rows[dy..], vertical))
    }

    pub fn predict_sparse_internal<const N: usize>(
        self,
        plane: &[u8],
        stride: usize,
        step: usize,
    ) -> [[i32; N]; N] {
        self.predict_sparse_internal_until(plane, stride, step, |_, _| true)
            .unwrap()
    }

    pub fn predict_sparse_internal_until<const N: usize>(
        self,
        plane: &[u8],
        stride: usize,
        step: usize,
        mut accept: impl FnMut(usize, &[i32; N]) -> bool,
    ) -> Option<[[i32; N]; N]> {
        if step == 1 && !matches!(N, 4 | 8) {
            let samples = self.predict_internal(plane, stride);
            return samples
                .iter()
                .enumerate()
                .all(|(y, row)| accept(y, row))
                .then_some(samples);
        }
        if let Some(offsets) = self.boundary {
            let mut samples = [[0; N]; N];
            for (dy, row) in samples.iter_mut().enumerate() {
                *row = std::array::from_fn(|dx| {
                    self.boundary_sample(plane, stride, [dx * step + step / 2, dy * step + step / 2],
                                         offsets)
                });
                if !accept(dy, row) {
                    return None;
                }
            }
            return Some(samples);
        }
        let [x, y] = self.start.map(|value| value + step / 2);
        let [horizontal, vertical] = self.filters;
        if step == 1 && horizontal.len() == 1 && vertical.len() == 1 {
            let mut result = [[0; N]; N];
            for (dy, dst) in result.iter_mut().enumerate() {
                let at = (y + dy) * stride + x;
                let src: &[u8; N] = plane[at..at + N].try_into().unwrap();
                *dst = src.map(|sample| i32::from(sample) << 6);
                if !accept(dy, dst) {
                    return None;
                }
            }
            return Some(result);
        }
        #[cfg(all(target_arch = "aarch64", r200_interpolation, r331_sparse_interp))]
        if matches!(N, 4 | 8) && matches!(step, 1 | 2 | 4 | 8)
            && (N - 1) * step + horizontal.len() <= 32
            && (horizontal.len() != 1 || vertical.len() != 1)
            && interpolation_neon::sparse_enabled()
        {
            return interpolation_neon::predict_sparse(self, plane, stride, step, accept);
        }
        if cfg!(r323_sparse_vertical) && horizontal.len() == 1 && vertical.len() > 1 {
            // With no horizontal filtering, the internal << 6 and the
            // vertical filter's >> 6 cancel exactly.
            let mut result = [[0; N]; N];
            let span = (N - 1) * step + 1;
            for (dy, row) in result.iter_mut().enumerate() {
                let start = (y + dy * step) * stride + x;
                for (tap, &weight) in vertical.iter().enumerate() {
                    let at = start + tap * stride;
                    for (value, &sample) in row.iter_mut().zip(plane[at..at + span].iter().step_by(step)) {
                        *value += i32::from(sample) * weight;
                    }
                }
                if !accept(dy, row) {
                    return None;
                }
            }
            return Some(result);
        }
        let scan_row = |dy| {
            let start = (y + dy) * stride + x;
            let line = &plane[start..start + (N - 1) * step + horizontal.len()];
            if horizontal.len() == 1 {
                return std::array::from_fn(|dx| i32::from(line[dx * step]) << 6);
            }
            let mut filtered = [0; N];
            for (tap, &weight) in horizontal.iter().enumerate() {
                for (dx, value) in filtered.iter_mut().enumerate() {
                    *value += i32::from(line[tap + dx * step]) * weight;
                }
            }
            filtered
        };
        let mut result = [[0; N]; N];
        let mut rows = [[0; N]; 39];
        let mut completed = 0;
        for dy in 0..N {
            let offset = dy * step;
            if vertical.len() == 1 {
                result[dy] = scan_row(offset);
            } else {
                let first = completed.max(offset);
                let end = offset + vertical.len();
                for (i, row) in rows[first..end].iter_mut().enumerate() {
                    *row = scan_row(first + i);
                }
                completed = end;
                result[dy] = fractional_row::<N>(&rows[offset..], vertical);
            }
            if !accept(dy, &result[dy]) {
                return None;
            }
        }
        Some(result)
    }
}

#[cfg(all(test, r323_sparse_vertical))]
#[test]
fn sparse_vertical_only_matches_full_interpolation_and_stop_row() {
    let size = [64, 64];
    let plane: Vec<u8> = (0..4096).map(|at| ((at * 17 + at / 5 * 31) & 255) as u8).collect();
    for chroma in [false, true] {
        let phases = if chroma { 8 } else { 4 };
        for phase in 1..phases {
            for y in [phase, -phase] {
                let filter = Interpolation::new([13, 17], 16, size, Vector { x: 0, y }, chroma).unwrap();
                let full = filter.predict_internal::<16>(&plane, size[0]);
                for step in [2, 4] {
                    let expected = std::array::from_fn(|dy| {
                        std::array::from_fn(|dx| full[dy * step + step / 2][dx * step + step / 2])
                    });
                    let mut visited = 0;
                    let actual = filter.predict_sparse_internal_until::<4>(&plane, size[0], step, |dy, row| {
                        assert_eq!(*row, expected[dy]);
                        visited += 1;
                        dy < 1
                    });
                    assert_eq!(visited, 2);
                    assert_eq!(actual, None);
                    assert_eq!(filter.predict_sparse_internal::<4>(&plane, size[0], step), expected);
                }
            }
        }
    }
}

#[test]
fn boundary_filters_match_explicitly_extended_planes() {
    let [width, height] = [24usize, 20];
    let stride = 28usize;
    let margin = 12usize;
    let plane: Vec<u8> = (0..stride * height)
        .map(|at| ((at * 13 + at / 7 * 31) & 255) as u8)
        .collect();
    let expanded = [width + 2 * margin, height + 2 * margin];
    let extended: Vec<u8> = (0..expanded[1])
        .flat_map(|y| {
            let source = &plane[y.saturating_sub(margin).min(height - 1) * stride..];
            (0..expanded[0]).map(move |x| source[x.saturating_sub(margin).min(width - 1)])
        }).collect();
    for chroma in [false, true] {
        let phases = if chroma { 8 } else { 4 };
        for position in [[0, 0], [width - 8, 0], [0, height - 8], [width - 8, height - 8]] {
            let direction = position.map(|at| if at == 0 { -1 } else { 1 });
            for dy in 0..phases {
                for dx in 0..phases {
                    let vector = Vector { x: direction[0] * (phases + dx), y: direction[1] * (phases + dy) };
                    let clamped = Interpolation::with_boundary(position, 8, [width, height],
                                                                vector, chroma, margin as u8).unwrap();
                    let explicit = Interpolation::new(position.map(|at| at + margin), 8, expanded,
                                                      vector, chroma).unwrap();
                    assert!(clamped.boundary.is_some());
                    let grid = explicit.predict_internal::<8>(&extended, expanded[0]);
                    assert_eq!(clamped.predict_internal::<8>(&plane, stride), grid);
                    let sparse = std::array::from_fn(|y| std::array::from_fn(|x| grid[y * 2 + 1][x * 2 + 1]));
                    assert_eq!(clamped.predict_sparse_internal::<4>(&plane, stride, 2), sparse);
                    for (y, row) in grid.iter().enumerate() {
                        for (x, &sample) in row.iter().enumerate() {
                            assert_eq!(clamped.sample(&plane, stride, [x, y]), ((sample + 32) >> 6).clamp(0, 255));
                        }
                    }
                }
            }
        }
    }
    assert!(Interpolation::with_boundary([0, 0], 8, [width, height], Vector { x: -64, y: 0 },
                                         false, margin as u8).is_none());
}

pub(super) fn vertical_shift(
    current: &[u8],
    previous: &[u8],
    [width, height]: [usize; 2],
) -> Option<i8> {
    let margin = MAX_SHIFT as usize;
    let rows = (margin..height.saturating_sub(margin)).step_by(8);
    let columns = (2..width).step_by(8);
    let stationary: u64 = rows
        .clone()
        .map(|y| {
            let from = y * width;
            let here = &current[from..from + width];
            let there = &previous[from..from + width];
            columns
                .clone()
                .map(|x| u64::from(here[x].abs_diff(there[x])))
                .sum::<u64>()
        })
        .sum();
    if stationary == 0 {
        return None;
    }
    let mut limit = stationary / 8;
    let mut best = None;
    // Closest first, with negative before positive for equal distances.
    for shift in (2..=MAX_SHIFT).step_by(2).flat_map(|shift| [-shift, shift]) {
        let mut cost = 0;
        for y in rows.clone() {
            let from = y * width;
            let shifted = y.wrapping_add_signed(isize::from(shift)) * width;
            let here = &current[from..from + width];
            let still = &previous[from..from + width];
            let there = &previous[shifted..shifted + width];
            for x in columns.clone() {
                let pixel = here[x];
                if pixel != still[x] {
                    cost += u64::from(pixel.abs_diff(there[x]));
                }
            }
            if cost > limit {
                break;
            }
        }
        if cost <= limit {
            best = Some(shift);
            if cost == 0 {
                break;
            }
            limit = cost - 1;
        }
    }
    best
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PastMotion {
    pub vector: Vector,
    pub older: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct BMotion {
    pub lists: u8,
    pub indices: [u8; 2],
    pub vectors: [Vector; 2],
}

#[derive(Clone, Copy)]
pub(super) enum RectangleSplit {
    Equal,
    SmallFirst,
    SmallLast,
}

impl RectangleSplit {
    fn first_samples(self, side: usize) -> usize {
        match self {
            Self::Equal => side / 2,
            Self::SmallFirst => side / 4,
            Self::SmallLast => 3 * (side / 4),
        }
    }
}

pub(super) fn asymmetric_partitions() -> bool {
    crate::scoped_once!(bool, || {
        crate::preset::tuning_var_os("R269_AMP").is_some()
            || crate::preset::tuning_var_os("R269_AMP_SYNTAX").is_some()
    })
}

#[derive(Clone, Copy)]
pub(super) struct BRectangles {
    pub horizontal: bool,
    pub split: RectangleSplit,
    pub motion: [BMotion; 2],
}

impl BRectangles {
    pub fn areas(self, [x, y]: [usize; 2], side: usize) -> [([usize; 2], [usize; 2]); 2] {
        let first = self.split.first_samples(side);
        let second = side - first;
        if self.horizontal {
            [([x, y], [side, first]), ([x, y + first], [side, second])]
        } else {
            [([x, y], [first, side]), ([x + first, y], [second, side])]
        }
    }

    pub fn motion_at(self, [x, y]: [usize; 2], side: usize) -> BMotion {
        let coordinate = if self.horizontal { y } else { x };
        self.motion[usize::from(coordinate >= self.split.first_samples(side))]
    }
}

#[derive(Clone, Copy)]
pub(super) struct BMotionNeighbours {
    left: [Option<BMotion>; 2],
    above: [Option<BMotion>; 3],
}

impl BMotionNeighbours {
    pub fn new(
        [x, y]: [usize; 2],
        side: usize,
        at: impl Fn(isize, isize) -> Option<BMotion>,
    ) -> Self {
        Self::for_rectangle([x, y], [side; 2], at)
    }

    fn for_rectangle([x, y]: [usize; 2], [width, height]: [usize; 2],
                     at: impl Fn(isize, isize) -> Option<BMotion>) -> Self {
        let [x, y, width, height] = [x, y, width, height].map(|value| value as isize);
        Self {
            left: [at(x - 1, y + height), at(x - 1, y + height - 1)],
            above: [at(x + width, y - 1), at(x + width - 1, y - 1), at(x - 1, y - 1)],
        }
    }

    pub fn predictors(
        self,
        distances: [[i32; 2]; 2],
        list: usize,
        index: usize,
    ) -> [Option<Vector>; 2] {
        let same = |candidate: BMotion| {
            [list, list ^ 1].into_iter().find_map(|other| {
                let same_reference = distances[other][usize::from(candidate.indices[other])]
                    == distances[list][index];
                (candidate.uses(other) && same_reference).then_some(candidate.vectors[other])
            })
        };
        let scale = |candidate: BMotion| {
            let source = if candidate.uses(list) { list } else { list ^ 1 };
            let from = distances[source][usize::from(candidate.indices[source])];
            candidate.vectors[source].scale_distance(from, distances[list][index])
        };
        let left = self
            .left
            .into_iter()
            .flatten()
            .find_map(same)
            .or_else(|| self.left.into_iter().flatten().next().map(scale));
        let above = self.above.into_iter().flatten().find_map(same);
        if left.is_some() {
            [left, above]
        } else {
            [above, self.above.into_iter().flatten().next().map(scale)]
        }
    }

    pub fn difference_cost(vector: Vector, [left, above]: [Option<Vector>; 2]) -> i64 {
        let (delta, _) = predictor_delta(vector, left, || above);
        i64::from(difference_bins(delta))
    }
}

pub(super) fn b_merge_limit(role: u8) -> usize {
    let &(ordinary, extended, roles) = (&crate::scoped_once!((usize, usize, u8), || {
        let ordinary = 1 + usize::from(crate::preset::tuning_var("R118_B_MERGE_TWO").as_deref() == Ok("1"));
        let extended = crate::preset::tuning_var("R469_B_MERGE_LIMIT").ok()
            .and_then(|value| value.parse().ok())
            .filter(|limit| (1..=MAX_B_MERGE_CANDIDATES).contains(limit))
            .unwrap_or(ordinary);
        let roles = crate::preset::tuning_var("R469_B_MERGE_ROLES").ok().and_then(|value| value.parse().ok()).unwrap_or(14);
        (ordinary, extended, roles)
    }));
    if roles & role != 0 { extended } else { ordinary }
}

pub(super) const MAX_P_MERGE_CANDIDATES: usize = 5;
pub(super) const MAX_B_MERGE_CANDIDATES: usize = 5;
pub(super) type BMergeCandidates = [BMotion; MAX_B_MERGE_CANDIDATES];

pub(super) fn p_merge_limit() -> usize {
    crate::scoped_once!(usize, || {
        crate::preset::tuning_var("R400_P_MERGE_LIMIT").ok()
            .and_then(|value| value.parse().ok())
            .filter(|limit| (1..=MAX_P_MERGE_CANDIDATES).contains(limit))
            .unwrap_or_else(|| 1 + usize::from(crate::preset::tuning_var("R119_P_MERGE_TWO").as_deref() == Ok("1")))
    })
}

impl PastMotion {
    pub fn spatial_merge(
        x: usize,
        y: usize,
        side: usize,
        limit: usize,
        second_zero: bool,
        at: impl FnMut(isize, isize) -> Option<Self>,
    ) -> [Self; MAX_P_MERGE_CANDIDATES] {
        let primary = Self::default();
        let secondary = Self {
            older: second_zero,
            ..primary
        };
        let (mut merge, count) = square_merge_candidates(x, y, side, limit, primary, None, at);
        if count + 1 < limit {
            merge[count + 1] = secondary;
        }
        merge
    }
}

impl BMotion {
    pub const COLOCATED: Self = Self {
        lists: 3,
        indices: [0; 2],
        vectors: [Vector::ZERO; 2],
    };

    pub fn from_past(motion: PastMotion) -> Self {
        Self { lists: 1, indices: [u8::from(motion.older), 0], vectors: [motion.vector, Vector::ZERO] }
    }

    pub fn as_past(self) -> PastMotion {
        debug_assert_eq!(self.lists, 1);
        PastMotion { vector: self.vectors[0], older: self.indices[0] != 0 }
    }

    pub fn uses(self, list: usize) -> bool {
        self.lists & (1 << list) != 0
    }

    pub fn spatial_merge(
        x: usize,
        y: usize,
        side: usize,
        limit: usize,
        distances: [[i32; 2]; 2],
        at: impl FnMut(isize, isize) -> Option<Self>,
    ) -> BMergeCandidates {
        Self::merge_candidates(x, y, side, limit, distances, None, at)
    }

    pub fn merge_candidates(
        x: usize, y: usize, side: usize, limit: usize, distances: [[i32; 2]; 2],
        temporal: Option<Self>, at: impl FnMut(isize, isize) -> Option<Self>,
    ) -> BMergeCandidates {
        let (mut merge, mut count) = square_merge_candidates(x, y, side, limit, Self::COLOCATED, temporal, at);
        if (2..limit).contains(&count) {
            // H.265 Table 8-7 pairs only original spatial/temporal entries.
            const PAIRS: [[usize; 2]; 12] = [[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1],
                                          [0, 3], [3, 0], [1, 3], [3, 1], [2, 3], [3, 2]];
            for [first, second] in PAIRS.into_iter().take(count * (count - 1)) {
                let [left, right] = [merge[first], merge[second]];
                if !left.uses(0) || !right.uses(1) { continue; }
                let indices = [left.indices[0], right.indices[1]];
                let vectors = [left.vectors[0], right.vectors[1]];
                let same_reference = distances[0][usize::from(indices[0])] == distances[1][usize::from(indices[1])];
                if same_reference && vectors[0] == vectors[1] { continue; }
                merge[count] = Self { lists: 3, indices, vectors };
                count += 1;
                if count == limit { return merge; }
            }
        }
        if count + 1 < limit && distances.into_iter().all(|list| list[1] != 0) {
            merge[count + 1].indices = [1; 2];
        }
        merge
    }
}

fn square_merge_candidates<M: Copy + Eq, const N: usize>(
    x: usize,
    y: usize,
    side: usize,
    limit: usize,
    zero: M,
    temporal: Option<M>,
    mut at: impl FnMut(isize, isize) -> Option<M>,
) -> ([M; N], usize) {
    debug_assert!((1..=N).contains(&limit));
    let [x, y, side] = [x, y, side].map(|value| value as isize);
    let a1 = at(x - 1, y + side - 1);
    let mut merge = [zero; N];
    if limit == 1 {
        let candidate = a1
            .or_else(|| {
                [
                    (x + side - 1, y - 1),
                    (x + side, y - 1),
                    (x - 1, y + side),
                    (x - 1, y - 1),
                ]
                .into_iter()
                .find_map(|(px, py)| at(px, py))
            })
            .or(temporal);
        merge[0] = candidate.unwrap_or(zero);
        return (merge, usize::from(candidate.is_some()));
    }
    // Drop spatial duplicates before appending the temporal candidate.
    let b1 = at(x + side - 1, y - 1);
    let options = [
        a1,
        b1.filter(|&motion| Some(motion) != a1),
        at(x + side, y - 1).filter(|&motion| Some(motion) != b1),
        at(x - 1, y + side).filter(|&motion| Some(motion) != a1),
    ];
    let mut count = 0;
    for motion in options.into_iter().flatten() {
        merge[count] = motion;
        count += 1;
        if count == limit {
            return (merge, count);
        }
    }
    // The above-left motion may fill a missing spatial slot.
    if count < 4 && let Some(motion) = at(x - 1, y - 1)
        && Some(motion) != a1 && Some(motion) != b1
    {
        merge[count] = motion;
        count += 1;
    }
    if count < limit && let Some(motion) = temporal {
        merge[count] = motion;
        count += 1;
    }
    (merge, count)
}

#[derive(Clone, Copy)]
pub(super) struct MotionCabacState {
    merge: Context,
    merge_index: Context,
    reference_index: Context,
    bi_mode: [Context; 5],
    nonzero: Context,
    greater_one: Context,
    predictor: Context,
    residual: Context,
}

#[derive(Clone)]
pub(super) struct MotionContexts {
    columns: usize,
    rows: usize,
    coding_side: usize,
    blocks: super::wpp::FrameBuf<Option<MotionBlock>>,
    #[cfg(r145_motion_window)]
    origin: [usize; 2],
    merge: Context,
    merge_index: Context,
    reference_index: Context,
    past_distances: Option<[i32; 2]>,
    bi_mode: [Context; 5],
    nonzero: Context,
    greater_one: Context,
    predictor: Context,
    residual: Context,
}

#[derive(Clone, Copy)]
struct MotionBlock {
    vectors: [Vector; 2],
    future: Vector,
    lists: u8,
    b_indices: [u8; 2],
    older: bool,
    skipped: bool,
}

impl MotionContexts {
    pub fn new(qp: u8, [width, height]: [usize; 2], past_distances: Option<[i32; 2]>, b_init: bool) -> Self {
        let (columns, rows) = (width / MIN_CU, height / MIN_CU);
        Self {
            columns,
            rows,
            coding_side: 32,
            blocks: super::wpp::FrameBuf::from_vec(vec![None; columns * rows]),
            #[cfg(r145_motion_window)]
            origin: [0, 0],
            merge: Context::new(if b_init { 154 } else { 110 }, qp),
            merge_index: Context::new(if b_init { 137 } else { 122 }, qp),
            reference_index: Context::new(153, qp), // Table 9-18.
            past_distances,
            bi_mode: [95, 79, 63, 31, 31].map(|v| Context::new(v, qp)),
            nonzero: Context::new(if b_init { 169 } else { 140 }, qp),
            greater_one: Context::new(198, qp),
            predictor: Context::new(168, qp),
            residual: Context::new(79, qp),
        }
    }

    pub fn with_coding_side(mut self, side: usize) -> Self {
        self.coding_side = side;
        self
    }

    pub fn cabac_state(&self) -> MotionCabacState {
        MotionCabacState {
            merge: self.merge,
            merge_index: self.merge_index,
            reference_index: self.reference_index,
            bi_mode: self.bi_mode,
            nonzero: self.nonzero,
            greater_one: self.greater_one,
            predictor: self.predictor,
            residual: self.residual,
        }
    }

    pub fn restore_cabac_state(&mut self, state: MotionCabacState) {
        self.merge = state.merge;
        self.merge_index = state.merge_index;
        self.reference_index = state.reference_index;
        self.bi_mode = state.bi_mode;
        self.nonzero = state.nonzero;
        self.greater_one = state.greater_one;
        self.predictor = state.predictor;
        self.residual = state.residual;
    }

    /// Create a worker-private `MotionContexts` sharing `blocks` for WPP row execution.
    ///
    /// # Safety
    /// The owner must outlive all views, and workers must synchronize row-disjoint writes.
    pub unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            columns: self.columns,
            rows: self.rows,
            coding_side: self.coding_side,
            blocks: unsafe { self.blocks.borrow_shared() },
            #[cfg(r145_motion_window)]
            origin: self.origin,
            merge: self.merge,
            merge_index: self.merge_index,
            reference_index: self.reference_index,
            past_distances: self.past_distances,
            bi_mode: self.bi_mode,
            nonzero: self.nonzero,
            greater_one: self.greater_one,
            predictor: self.predictor,
            residual: self.residual,
        }
    }

    pub fn for_count(&self, [x, y]: [usize; 2], side: usize) -> Self {
        #[cfg(not(r145_motion_window))]
        {
            let _ = (x, y, side);
            self.clone()
        }
        #[cfg(r145_motion_window)]
        {
            let left = (x / MIN_CU).saturating_sub(1);
            let top = (y / MIN_CU).saturating_sub(1);
            let right = ((x + side) / MIN_CU + 1).min(self.columns);
            let bottom = ((y + side) / MIN_CU + 1).min(self.rows);
            debug_assert_eq!(self.origin, [0, 0]);
            let mut blocks = Vec::with_capacity((right - left) * (bottom - top));
            for row in top..bottom {
                let offset = row * self.columns;
                blocks.extend_from_slice(&self.blocks[offset + left..offset + right]);
            }
            // Spatial prediction reads at most one cell beyond the
            // counted tree. All descendant writes fit inside this window.
            Self {
                columns: right - left,
                rows: bottom - top,
                coding_side: self.coding_side,
                blocks: super::wpp::FrameBuf::from_vec(blocks),
                origin: [left, top],
                merge: self.merge,
                merge_index: self.merge_index,
                reference_index: self.reference_index,
                past_distances: self.past_distances,
                bi_mode: self.bi_mode,
                nonzero: self.nonzero,
                greater_one: self.greater_one,
                predictor: self.predictor,
                residual: self.residual,
            }
        }
    }

    #[inline]
    fn grid_offset(&self, [x, y]: [usize; 2]) -> [usize; 2] {
        #[cfg(r145_motion_window)]
        {
            [
                x.wrapping_sub(self.origin[0]),
                y.wrapping_sub(self.origin[1]),
            ]
        }
        #[cfg(not(r145_motion_window))]
        {
            [x, y]
        }
    }

    pub fn skip_neighbours(&self, x: usize, y: usize) -> usize {
        let (x, y) = ((x / MIN_CU) as isize, (y / MIN_CU) as isize);
        usize::from(self.block(x - 1, y).is_some_and(|block| block.skipped))
            + usize::from(self.block(x, y - 1).is_some_and(|block| block.skipped))
    }

    pub fn merge_past(&self, x: usize, y: usize, side: usize, limit: usize) -> [PastMotion; MAX_P_MERGE_CANDIDATES] {
        PastMotion::spatial_merge(
            x,
            y,
            side,
            limit,
            self.past_distances.is_some(),
            |px, py| self.past_at(px, py),
        )
    }

    pub fn encode<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        [x, y]: [usize; 2],
        side: usize,
        motion: PastMotion,
        merge: bool,
        coded: bool,
    ) {
        coder.bin(&mut self.merge, merge);
        if merge {
            debug_assert!(coded);
            // With one candidate and 2Nx2N, the index and root CBF are inferred.
            return;
        }
        let [x, y, n] = [x, y, side].map(|v| v as isize);
        let left = [self.past_at(x - 1, y + n), self.past_at(x - 1, y + n - 1)];
        let above = [
            self.past_at(x + n, y - 1),
            self.past_at(x + n - 1, y - 1),
            self.past_at(x - 1, y - 1),
        ];
        self.write_past_vector(coder, motion, left, above);
        coder.bin(&mut self.residual, coded);
    }

    fn write_past_vector<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        motion: PastMotion,
        left: [Option<PastMotion>; 2],
        above: [Option<PastMotion>; 3],
    ) {
        if self.past_distances.is_some() {
            coder.bin(&mut self.reference_index, motion.older);
        }
        let [a, b] = past_vector_predictors(motion.older, self.past_distances, left, above);
        let (delta, use_second) = predictor_delta(motion.vector, a, || b);
        self.write_vector(coder, delta, use_second);
    }

    pub fn merge_b(
        &self,
        x: usize,
        y: usize,
        side: usize,
        limit: usize,
        distances: [[i32; 2]; 2],
        temporal: Option<BMotion>,
    ) -> BMergeCandidates {
        BMotion::merge_candidates(x, y, side, limit, distances, temporal, |px, py| self.bi_at(px, py))
    }

    pub fn write_merge_index<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        index: usize,
        limit: usize,
    ) {
        debug_assert!(index < limit);
        if limit > 1 {
            coder.bin(&mut self.merge_index, index != 0);
            if index > 0 {
                for candidate in 1..limit - 1 {
                    let more = index > candidate;
                    coder.bypass(more);
                    if !more {
                        break;
                    }
                }
            }
        }
    }

    pub fn encode_b<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        [x, y]: [usize; 2],
        side: usize,
        distances: [[i32; 2]; 2],
        motion: BMotion,
        merge: bool,
        coded: bool,
        temporal: Option<TemporalBlock>,
    ) {
        coder.bin(&mut self.merge, merge);
        if merge {
            debug_assert!(coded);
            return;
        }
        self.write_b_vectors(coder, [x, y], [side; 2], side, distances, motion, temporal);
        coder.bin(&mut self.residual, coded);
    }

    fn write_b_vectors<const COUNT: bool>(
        &mut self, coder: &mut Cabac<'_, COUNT>, xy: [usize; 2], size: [usize; 2],
        cu_side: usize, distances: [[i32; 2]; 2], motion: BMotion, temporal: Option<TemporalBlock>,
    ) {
        let depth = (self.coding_side / cu_side).ilog2() as usize;
        coder.bin(&mut self.bi_mode[depth], motion.lists == 3);
        if motion.lists != 3 {
            coder.bin(&mut self.bi_mode[4], motion.lists == 2);
        }
        let neighbours = BMotionNeighbours::for_rectangle(xy, size, |px, py| self.bi_at(px, py));
        for (list, vector) in motion.vectors.into_iter().enumerate() {
            if !motion.uses(list) {
                continue;
            }
            let index = motion.indices[list];
            if distances[list][1] != 0 {
                coder.bin(&mut self.reference_index, index != 0);
            }
            let spatial = neighbours.predictors(distances, list, usize::from(index));
            let temporal = temporal.and_then(|block| block.vector(list, distances[list][usize::from(index)]));
            let (delta, second) = b_predictor_delta(vector, spatial, temporal);
            self.write_vector(coder, delta, second);
        }
    }

    pub fn encode_b_rectangles<const COUNT: bool>(
        &mut self, coder: &mut Cabac<'_, COUNT>, xy: [usize; 2], side: usize,
        distances: [[i32; 2]; 2], rectangles: BRectangles, coded: bool,
        colocated: Option<ColocatedMotion<'_>>,
    ) {
        debug_assert!(side >= 16);
        for ((origin, size), motion) in rectangles.areas(xy, side).into_iter().zip(rectangles.motion) {
            coder.bin(&mut self.merge, false);
            let temporal = colocated.and_then(|source| source.block(origin, size));
            self.write_b_vectors(coder, origin, size, side, distances, motion, temporal);
            self.record_b_area(origin, size, motion, false);
        }
        coder.bin(&mut self.residual, coded);
    }

    pub fn encode_p_rectangles<const COUNT: bool>(
        &mut self, coder: &mut Cabac<'_, COUNT>, xy: [usize; 2], side: usize,
        rectangles: BRectangles, coded: bool,
    ) {
        debug_assert!(side >= 16 && matches!(rectangles.split, RectangleSplit::Equal));
        for ((origin, size), motion) in rectangles.areas(xy, side).into_iter().zip(rectangles.motion) {
            let [x, y] = origin.map(|v| v as isize);
            let [w, h] = size.map(|v| v as isize);
            let left = [self.past_at(x - 1, y + h), self.past_at(x - 1, y + h - 1)];
            let above = [self.past_at(x + w, y - 1), self.past_at(x + w - 1, y - 1), self.past_at(x - 1, y - 1)];
            coder.bin(&mut self.merge, false);
            let past = motion.as_past();
            self.write_past_vector(coder, past, left, above);
            self.record_past_area(origin, size, [past.vector; 2], past.older, false);
        }
        coder.bin(&mut self.residual, coded);
    }

    pub fn record_b(&mut self, x: usize, y: usize, side: usize, motion: BMotion, skipped: bool) {
        self.record_b_area([x, y], [side; 2], motion, skipped);
    }

    fn record_b_area(&mut self, xy: [usize; 2], size: [usize; 2], motion: BMotion, skipped: bool) {
        let [x, y] = self.grid_offset(xy.map(|v| v / MIN_CU));
        let [width, height] = size.map(|v| v / MIN_CU);
        let [past, future] = motion.vectors;
        let block = Some(MotionBlock {
            vectors: [past; 2],
            future,
            lists: motion.lists,
            b_indices: motion.indices,
            older: false,
            skipped,
        });
        for row in y..y + height {
            let at = row * self.columns + x;
            self.blocks[at..at + width].fill(block);
        }
    }

    fn bi_at(&self, x: isize, y: isize) -> Option<BMotion> {
        let n = MIN_CU as isize;
        let block = self.block(x.div_euclid(n), y.div_euclid(n))?;
        Some(BMotion {
            lists: block.lists,
            indices: block.b_indices,
            vectors: [block.vectors[0], block.future],
        })
    }

    pub fn colocated_field(&self, between: Option<[[i32; 2]; 2]>, past: [i32; 2]) -> ColocatedField {
        let dimensions = [self.columns * MIN_CU, self.rows * MIN_CU];
        let [columns, rows] = dimensions.map(|value| value.div_ceil(MOTION_SAMPLE_SIDE));
        let mut cells = Vec::with_capacity(columns * rows);
        for y in 0..rows {
            for x in 0..columns {
                let [x, y] = [x, y].map(|value| (value * MOTION_SAMPLE_SIDE / MIN_CU) as isize);
                let motion = self.block(x, y).map(|block| {
                    if between.is_some() {
                        BMotion { lists: block.lists, indices: block.b_indices,
                            vectors: [block.vectors[0], block.future] }
                    } else {
                        BMotion { lists: 1, indices: [u8::from(block.older), 0],
                            vectors: [block.vectors[0], Vector::ZERO] }
                    }
                });
                cells.push(motion);
            }
        }
        ColocatedField { dimensions, ages: between.unwrap_or([past, [0; 2]]), cells }
    }

    pub fn encode_horizontal_partition<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        [x, y]: [usize; 2],
        [top, bottom]: [Vector; 2],
        older: bool,
    ) {
        let [x, y] = [x, y].map(|v| v as isize);
        let n = MIN_CU as isize;
        let h = n / 2;
        let top_left = [self.past_at(x - 1, y + h), self.past_at(x - 1, y + h - 1)];
        let top_above = [
            self.past_at(x + n, y - 1),
            self.past_at(x + n - 1, y - 1),
            self.past_at(x - 1, y - 1),
        ];
        let bottom_left = [self.past_at(x - 1, y + n), self.past_at(x - 1, y + n - 1)];
        let bottom_above = [
            None,
            Some(PastMotion { vector: top, older }),
            self.past_at(x - 1, y + h - 1),
        ];
        // The top half is available to the bottom half. The latter's
        // upper-right position belongs to a CU that has not been written.
        for (vector, left, above) in [
            (top, top_left, top_above),
            (bottom, bottom_left, bottom_above),
        ] {
            coder.bin(&mut self.merge, false);
            self.write_past_vector(coder, PastMotion { vector, older }, left, above);
        }
        coder.bin(&mut self.residual, true);
    }

    pub fn record(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        vectors: [Vector; 2],
        older: bool,
        skipped: bool,
    ) {
        self.record_past_area([x, y], [side; 2], vectors, older, skipped);
    }

    fn record_past_area(&mut self, xy: [usize; 2], size: [usize; 2], vectors: [Vector; 2], older: bool, skipped: bool) {
        let [x, y] = self.grid_offset(xy.map(|v| v / MIN_CU));
        let [width, height] = size.map(|v| v / MIN_CU);
        for row in y..y + height {
            let at = row * self.columns + x;
            self.blocks[at..at + width].fill(Some(MotionBlock {
                vectors,
                future: Vector::ZERO,
                lists: 1,
                b_indices: [0; 2],
                older,
                skipped,
            }));
        }
    }

    fn write_vector<const COUNT: bool>(
        &mut self,
        coder: &mut Cabac<'_, COUNT>,
        delta: [i32; 2],
        use_second: bool,
    ) {
        for value in delta {
            coder.bin(&mut self.nonzero, value != 0);
        }
        for value in delta.into_iter().filter(|&value| value != 0) {
            coder.bin(&mut self.greater_one, value.unsigned_abs() > 1);
        }
        for value in delta.into_iter().filter(|&value| value != 0) {
            if value.unsigned_abs() > 1 {
                let mut remainder = value.unsigned_abs() - 2;
                let mut bits = 1;
                while remainder >= 1 << bits {
                    coder.bypass(true);
                    remainder -= 1 << bits;
                    bits += 1;
                }
                coder.bypass(false);
                for bit in (0..bits).rev() {
                    coder.bypass(remainder & (1 << bit) != 0);
                }
            }
            coder.bypass(value < 0);
        }
        coder.bin(&mut self.predictor, use_second);
    }

    fn past_at(&self, x: isize, y: isize) -> Option<PastMotion> {
        let n = MIN_CU as isize;
        let block = self.block(x.div_euclid(n), y.div_euclid(n))?;
        let vector = block.vectors[usize::from(y.rem_euclid(n) >= n / 2)];
        Some(PastMotion {
            vector,
            older: block.older,
        })
    }

    fn block(&self, x: isize, y: isize) -> Option<MotionBlock> {
        let [x, y] = self.grid_offset([x as usize, y as usize]);
        if x >= self.columns || y >= self.rows {
            return None;
        }
        self.blocks[y * self.columns + x]
    }
}

pub(super) fn past_vector_predictors(
    older: bool,
    distances: Option<[i32; 2]>,
    left: [Option<PastMotion>; 2],
    above: [Option<PastMotion>; 3],
) -> [Option<Vector>; 2] {
    // H.265 §8.5.3.2.7. First prefer a spatial neighbor on the same
    // reference. Scale a vector across short-term reference distances
    // only in the candidate slots where the standard permits it.
    let same = |candidate: PastMotion| (candidate.older == older).then_some(candidate.vector);
    let scale = |candidate: PastMotion| {
        let Some([recent, older_distance]) = distances else {
            return candidate.vector;
        };
        if candidate.older == older {
            return candidate.vector;
        }
        let [td, tb] = if older {
            [recent, older_distance]
        } else {
            [older_distance, recent]
        };
        if td < 0 || tb < 0 {
            return candidate.vector.scale_distance(td, tb);
        }
        let tx = (16_384 + (td >> 1)) / td;
        let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
        let apply = |v| {
            let exact = factor * i32::from(v);
            (exact.signum() * ((exact.abs() + 127) >> 8)).clamp(-32_768, 32_767) as i16
        };
        Vector {
            x: apply(candidate.vector.x),
            y: apply(candidate.vector.y),
        }
    };
    let top = above.into_iter().flatten().find_map(same);
    let (a, b) = if let Some(first_left) = left.into_iter().flatten().next() {
        let a = left
            .into_iter()
            .flatten()
            .find_map(same)
            .unwrap_or_else(|| scale(first_left));
        (Some(a), top)
    } else {
        (top, above.into_iter().flatten().next().map(scale))
    };
    [a, b]
}

pub(super) fn past_vector_bins(vector: Vector, [a, b]: [Option<Vector>; 2]) -> i64 {
    let (delta, _) = predictor_delta(vector, a, || b);
    i64::from(difference_bins(delta))
}

#[inline]
fn predictor_delta(
    vector: Vector,
    left: Option<Vector>,
    above: impl Fn() -> Option<Vector>,
) -> ([i32; 2], bool) {
    let first = left.or_else(&above).unwrap_or(Vector::ZERO);
    compare_predictors(vector, first, || {
        left.and_then(|a| above().filter(|&b| a != b)).unwrap_or(Vector::ZERO)
    })
}

fn b_predictor_delta(
    vector: Vector, [a, b]: [Option<Vector>; 2], temporal: Option<Vector>,
) -> ([i32; 2], bool) {
    let Some(temporal) = temporal else { return predictor_delta(vector, a, || b); };
    let Some(first) = a.or(b) else {
        return compare_predictors(vector, temporal, || Vector::ZERO);
    };
    let second = a.and_then(|a| b.filter(|&b| a != b)).unwrap_or(temporal);
    compare_predictors(vector, first, || second)
}

#[inline]
fn compare_predictors(
    vector: Vector, primary: Vector, secondary: impl FnOnce() -> Vector,
) -> ([i32; 2], bool) {
    let difference = |prediction: Vector| {
        [
            i32::from(vector.x) - i32::from(prediction.x),
            i32::from(vector.y) - i32::from(prediction.y),
        ]
    };
    let first = difference(primary);
    let first_cost = difference_bins(first);
    // Changing the predictor flag and the difference's context bins can
    // offset a small saving. Keep candidate zero on close calls.
    const MIN_SAVED_BINS: u32 = 4;
    if first_cost >= MIN_SAVED_BINS {
        let second = difference(secondary());
        if difference_bins(second) + MIN_SAVED_BINS <= first_cost {
            return (second, true);
        }
    }
    (first, false)
}

fn difference_bins(delta: [i32; 2]) -> u32 {
    // The two nonzero flags are present for either predictor. Each nonzero
    // component adds a sign and a greater-than-one flag; magnitudes above
    // one also add the bypass-coded prefix and suffix.
    delta
        .into_iter()
        .filter_map(|d| d.unsigned_abs().checked_ilog2())
        .map(|log| 2 + 2 * log)
        .sum()
}

fn grid_position(x: usize, y: usize, side: usize) -> [isize; 3] {
    [x, y, side].map(|value| (value / MIN_CU) as isize)
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_opposite_list_neighbour_with_the_same_picture_has_priority() {
        let from_below_left = Vector { x: 9, y: -2 };
        let from_left = Vector { x: 1, y: 6 };
        let neighbour = super::BMotionNeighbours {
            left: [
                Some(BMotion { lists: 2, indices: [0; 2], vectors: [Vector::ZERO, from_below_left] }),
                Some(BMotion { lists: 1, indices: [0; 2], vectors: [from_left, Vector::ZERO] }),
            ],
            above: [None; 3],
        };
        assert!(neighbour.predictors([[10, 0], [10, 0]], 0, 0)[0] == Some(from_below_left));
        assert!(neighbour.predictors([[10, 0], [-10, 0]], 0, 0)[0] == Some(from_left));
    }

    use super::{BMotion, Interpolation, MotionContexts, PastMotion, Vector};

    #[cfg(r145_motion_window)]
    #[test]
    fn cropped_motion_map_preserves_p_and_b_neighbours_after_split_writes() {
        use super::Cabac;
        let mut map = MotionContexts::new(23, [96, 64], Some([3, 5]), false);
        let pair = |x: usize, y: usize| BMotion {
            lists: 3,
            indices: [usize::from(x == 0) as u8, usize::from(y == 0) as u8],
            vectors: [
                Vector {
                    x: (x % 11) as i16,
                    y: -2,
                },
                Vector {
                    x: -3,
                    y: (y % 7) as i16,
                },
            ],
        };
        for y in (0..64).step_by(8) {
            for x in (0..96).step_by(8) {
                map.record_b(x, y, 8, pair(x, y), (x + y) % 3 == 0);
            }
        }
        for [x, y] in [[0, 0], [32, 32], [64, 0], [64, 32]] {
            let (mut full, mut cropped) = (map.clone(), map.for_count([x, y], 32));
            let (mut a, mut b) = (Cabac::counter(415), Cabac::counter(415));
            for dy in [0, 16] {
                for dx in [0, 16] {
                    let at = [x + dx, y + dy];
                    assert!(
                        full.merge_b(at[0], at[1], 16, 2, [[1, 0], [-1, 0]], None)
                            == cropped.merge_b(at[0], at[1], 16, 2, [[1, 0], [-1, 0]], None)
                    );
                    assert_eq!(
                        full.skip_neighbours(at[0], at[1]),
                        cropped.skip_neighbours(at[0], at[1])
                    );
                    let current = pair(at[0] + 8, at[1] + 8);
                    full.encode_b(&mut a, at, 16, [[3, 5], [-2, -4]], current, false, true, None);
                    cropped.encode_b(&mut b, at, 16, [[3, 5], [-2, -4]], current, false, true, None);
                    full.record_b(at[0], at[1], 16, current, false);
                    cropped.record_b(at[0], at[1], 16, current, false);

                    assert!(
                        full.merge_past(at[0], at[1], 16, 2)
                            == cropped.merge_past(at[0], at[1], 16, 2)
                    );
                    let past = PastMotion {
                        vector: current.vectors[0],
                        older: true,
                    };
                    full.encode(&mut a, at, 16, past, false, true);
                    cropped.encode(&mut b, at, 16, past, false, true);
                    full.record(at[0], at[1], 16, [past.vector; 2], true, true);
                    cropped.record(at[0], at[1], 16, [past.vector; 2], true, true);
                    assert_eq!(a.count_checkpoint(), b.count_checkpoint());
                }
            }
        }
    }

    #[test]
    fn past_merge_distinguishes_reference_pictures_and_pads_the_second_slot() {
        let first = PastMotion {
            vector: Vector { x: 5, y: -2 },
            older: false,
        };
        let second = PastMotion {
            older: true,
            ..first
        };
        let result = PastMotion::spatial_merge(16, 16, 8, 2, false, |x, y| match (x, y) {
            (15, 23) => Some(first),
            (23, 15) => Some(second),
            _ => None,
        });
        assert!(result[..2] == [first, second]);
        let result = PastMotion::spatial_merge(0, 0, 8, 2, true, |_, _| None);
        assert!(
            result[..2]
                == [
                    PastMotion::default(),
                    PastMotion {
                        vector: Vector::ZERO,
                        older: true
                    }
                ]
        );
    }

    #[test]
    fn full_p_merge_uses_four_spatial_slots_and_fills_with_zero_motion() {
        let motion = |x| PastMotion { vector: Vector { x, y: 0 }, older: false };
        let candidates = PastMotion::spatial_merge(16, 16, 8, 5, true, |x, y| match (x, y) {
            (15, 23) => Some(motion(1)),
            (23, 15) => Some(motion(2)),
            (24, 15) => Some(motion(3)),
            (15, 24) => Some(motion(4)),
            (15, 15) => Some(motion(5)),
            _ => None,
        });
        assert!(candidates == [motion(1), motion(2), motion(3), motion(4), motion(0)]);

        let candidates = PastMotion::spatial_merge(16, 16, 8, 5, true, |x, y| match (x, y) {
            (15, 23) | (23, 15) => Some(motion(1)),
            (15, 15) => Some(motion(3)),
            _ => None,
        });
        let older_zero = PastMotion { older: true, ..motion(0) };
        assert!(candidates == [motion(1), motion(3), motion(0), older_zero, motion(0)]);
    }

    #[test]
    fn sparse_filter_matches_full_prediction_for_each_signed_phase() {
        let plane: Vec<u8> = (0..40 * 32)
            .map(|index| ((index * 11 + (index / 40) * 31) % 251) as u8)
            .collect();
        for chroma in [false, true] {
            for x in -7..=7 {
                for y in -7..=7 {
                    let tap =
                        Interpolation::new([9, 9], 8, [40, 32], Vector { x, y }, chroma).unwrap();
                    let full = tap.predict::<8>(&plane, 40);
                    for (dy, row) in full.into_iter().enumerate() {
                        for (dx, value) in row.into_iter().enumerate() {
                            assert_eq!(tap.sample(&plane, 40, [dx, dy]), value);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_internal_prediction_keeps_the_full_filter_rounding() {
        let plane: Vec<u8> = (0..48 * 48)
            .map(|index| ((index * 11 + (index / 48) * 31) % 251) as u8)
            .collect();
        fn check<const SIDE: usize>(plane: &[u8], vector: Vector, chroma: bool) {
            const GRID: usize = 4;
            let step = SIDE / GRID;
            let filter = Interpolation::new([8, 8], SIDE, [48, 48], vector, chroma).unwrap();
            let full = filter.predict_internal::<SIDE>(plane, 48);
            let sparse = filter.predict_sparse_internal::<GRID>(plane, 48, step);
            for y in 0..GRID {
                for x in 0..GRID {
                    assert_eq!(sparse[y][x], full[y * step + step / 2][x * step + step / 2]);
                }
            }
        }
        for chroma in [false, true] {
            for x in -7..=7 {
                for y in -7..=7 {
                    let vector = Vector { x, y };
                    check::<8>(&plane, vector, chroma);
                    check::<16>(&plane, vector, chroma);
                    check::<32>(&plane, vector, chroma);
                }
            }
        }
    }

    #[test]
    fn sparse_exact_filter_stops_after_the_rejected_row() {
        let plane: Vec<u8> = (0usize..48 * 48).map(|i| (i * 43 % 251) as u8).collect();
        for vector in [
            Vector::ZERO,
            Vector { x: -1, y: 0 },
            Vector { x: 0, y: 3 },
            Vector { x: 1, y: -3 },
        ] {
            let filter = Interpolation::new([8, 8], 16, [48; 2], vector, false).unwrap();
            let full = filter.predict_sparse_internal::<4>(&plane, 48, 4);
            let mut visited = 0;
            let result = filter.predict_sparse_internal_until::<4>(&plane, 48, 4, |i, row| {
                assert_eq!(i, visited);
                assert_eq!(row, &full[i]);
                visited += 1;
                i < 1
            });
            assert!(result.is_none());
            assert_eq!(visited, 2);
        }
    }

    #[test]
    fn internal_interpolation_matches_the_unrounded_separable_filter() {
        const STRIDE: usize = 48;
        let plane: Vec<u8> = (0..STRIDE * STRIDE)
            .map(|i| (i.wrapping_mul(73) ^ (i / STRIDE).wrapping_mul(37)) as u8)
            .collect();
        for chroma in [false, true] {
            for dy in -7..=7 {
                for dx in -7..=7 {
                    let filter =
                        Interpolation::new([8, 8], 8, [STRIDE; 2], Vector { x: dx, y: dy }, chroma)
                            .unwrap();
                    let [left, top] = filter.start;
                    let [horizontal, vertical] = filter.filters;
                    let expected: [[i32; 8]; 8] = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            let mut sum = 0;
                            for (ky, &wy) in vertical.iter().enumerate() {
                                for (kx, &wx) in horizontal.iter().enumerate() {
                                    sum +=
                                        i32::from(plane[(top + y + ky) * STRIDE + left + x + kx])
                                            * wx
                                            * wy;
                                }
                            }
                            sum >> 6
                        })
                    });
                    assert_eq!(filter.predict_internal::<8>(&plane, STRIDE), expected);
                }
            }
        }
    }

    #[test]
    fn b_merge_substitutes_a_distinct_neighbor_or_the_next_zero_reference() {
        let same = BMotion {
            lists: 1,
            vectors: [Vector { x: 4, y: -3 }, Vector::ZERO],
            indices: [0; 2],
        };
        let other = BMotion {
            indices: [1, 0],
            ..same
        };
        let spatial = BMotion::spatial_merge(16, 16, 8, 2, [[1, 0], [-1, 0]], |x, y| match (x, y) {
            (15, 23) | (23, 15) => Some(same),
            (24, 15) => Some(other),
            _ => None,
        });
        assert!(spatial[..2] == [same, other]);
        let zeros = BMotion::spatial_merge(0, 0, 8, 2, [[1, 2], [-1, -2]], |_, _| None);
        assert!(
            zeros[..2]
                == [
                    BMotion::COLOCATED,
                    BMotion {
                        indices: [1; 2],
                        ..BMotion::COLOCATED
                    }
                ]
        );
    }

    #[test]
    fn combined_b_merge_uses_the_two_original_lists_before_zero_fill() {
        let left = BMotion { lists: 1, indices: [1, 0], vectors: [Vector::vertical(4), Vector::ZERO] };
        let above = BMotion { lists: 2, indices: [0; 2], vectors: [Vector::ZERO, Vector::vertical(4)] };
        let at = |x, y| match (x, y) {
            (15, 23) => Some(left),
            (23, 15) => Some(above),
            _ => None,
        };
        let list = BMotion::spatial_merge(16, 16, 8, 5, [[1, 2], [-1, 0]], at);
        assert!(list[..2] == [left, above]);
        assert!(list[2] == BMotion { lists: 3, indices: [1, 0], vectors: [Vector::vertical(4); 2] });
        assert!(list[3..] == [BMotion::COLOCATED; 2]);
        let same_reference = BMotion::spatial_merge(16, 16, 8, 5, [[1, 2], [2, 0]], at);
        assert!(same_reference[2..] == [BMotion::COLOCATED; 3]);
    }

    #[test]
    fn neighboring_cus_find_the_motion_of_the_half_they_touch() {
        let mut window = MotionContexts::new(26, [24, 24], None, false);
        let top = Vector::vertical(4);
        let bottom = Vector { x: -8, y: 12 };
        window.record(0, 0, 8, [top, bottom], false, false);
        assert!(window.past_at(7, 3).map(|p| p.vector) == Some(top));
        assert!(window.past_at(7, 4).map(|p| p.vector) == Some(bottom));
        // The square at the right finds the left CU through its lower half.
        assert!(window.merge_past(8, 0, 8, 1)[0].vector == bottom);
        // The square below finds the vector in the top neighbor's bottom row.
        assert!(window.merge_past(0, 8, 8, 1)[0].vector == bottom);
        assert!(window.past_at(-1, 0).is_none());
    }

    #[test]
    fn predicts_signed_fractional_luma_and_chroma() {
        for (displacement, luma_slope, chroma_slope) in [(1, 4, 8), (2, 2, 4)] {
            for (chroma, slope) in [(false, luma_slope), (true, chroma_slope)] {
                let plane = (0..24 * 24)
                    .map(|at| (24 + slope * (at % 24) + (slope * 2) * (at / 24)).min(255) as u8)
                    .collect::<Vec<_>>();
                for sign in [-1, 1] {
                    let vector = Vector {
                        x: -sign * displacement,
                        y: sign * displacement,
                    };
                    let prediction = Interpolation::new([4, 4], 4, [24, 24], vector, chroma)
                        .unwrap()
                        .predict::<4>(&plane, 24);
                    let expected = std::array::from_fn(|y| {
                        std::array::from_fn(|x| {
                            i32::from(sign) + i32::from(plane[(y + 4) * 24 + x + 4])
                        })
                    });
                    assert_eq!(prediction, expected);
                    assert!(Interpolation::new([0, 0], 4, [24, 24], vector, chroma).is_none());
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", r200_interpolation))]
mod interpolation_neon;
