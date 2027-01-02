use super::*;

pub(super) fn source_motion_roles() -> u8 {
    crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R143_SOURCE_SEED").ok().and_then(|value| value.parse::<u8>().ok())
            .unwrap_or(0) & 12
    })
}

#[derive(Clone, Copy)]
pub(super) struct CoarseBSearch {
    pub(super) radius: i16,
    pub(super) spacing: usize,
    pub(super) gain_percent: u32,
    #[cfg(r340_coarse_phases)]
    pub(super) minimum_phase_step: i16,
}

pub(super) fn b_coarse_search() -> Option<CoarseBSearch> {
    crate::scoped_once!(Option<CoarseBSearch>, || CoarseBSearch::read("R125_COARSE_B"))
}

pub(super) fn p_coarse_search() -> Option<CoarseBSearch> {
    static SETTINGS: std::sync::OnceLock<Option<CoarseBSearch>> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| CoarseBSearch::read("R153_P_COARSE"))
}

pub(super) fn distant_b_seeds(role: u8) -> bool {
    role & 6 != 0 && crate::scoped_once!(bool, || crate::preset::tuning_var("R433_DISTANT_B").as_deref() == Ok("1"))
}

impl CoarseBSearch {
    pub(super) fn read(key: &str) -> Option<Self> {
        let value = crate::preset::tuning_var(key).ok()?;
        let mut fields = value.split(',');
        let radius = fields.next()?.parse::<i16>().ok()?.clamp(16, 96) / 4;
        let spacing = fields.next()?.parse::<usize>().ok()?.clamp(32, 128) / 4;
        let gain_percent = fields.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(10).clamp(0, 50);
        #[cfg(r340_coarse_phases)]
        let minimum_phase_step = if key == "R125_COARSE_B" {
            match crate::preset::tuning_var("R340_COARSE_B_PHASES").as_deref() {
                Ok("1") => 1,
                Ok("2") => 2,
                _ => 0,
            }
        } else {
            0
        };
        Some(Self {
            radius, spacing, gain_percent,
            #[cfg(r340_coarse_phases)]
            minimum_phase_step,
        })
    }
}

#[derive(Clone)]
pub(super) struct CoarseReferenceLuma {
    pub(super) shape: [usize; 2],
    pub(super) stride: usize,
    pub(super) raster: Vec<u8>,
}

#[derive(Clone)]
pub(super) struct CoarseBField {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) spacing: usize,
    pub(super) tiles: Vec<[Vector; 2]>,
    pub(super) distant: Option<DistantBField>,
}

impl CoarseBField {
    pub(super) const SCALE: usize = 4;

    pub(super) fn build<T: Copy + Into<i32>>(
        source: &[T], [width, height]: [usize; 2], references: [Option<&Reference>; 2],
        stride: usize, plan: CoarseBSearch, cached_source: Option<&[u8]>, use_source_references: bool,
        distant: bool,
    ) -> Self {
        let [w, h] = [width / Self::SCALE, height / Self::SCALE];
        let columns = w.max(1).div_ceil(plan.spacing);
        let rows = h.max(1).div_ceil(plan.spacing);
        let mut field = Self { width: columns, height: rows, spacing: plan.spacing * Self::SCALE,
            tiles: vec![[Vector::ZERO; 2]; columns * rows], distant: None };
        if w != 0 && h != 0 {
            let source = cached_source.filter(|samples| samples.len() == w * h)
                .map_or_else(|| std::borrow::Cow::Owned(Self::downsample(source, width, [w, h])),
                    std::borrow::Cow::Borrowed);
            let references = references.map(|reference| {
                reference.map(|reference| Self::reference_proxy(reference, stride, [w, h], use_source_references))
            });
            for (slot, pair) in field.tiles.iter_mut().enumerate() {
                let left = slot % columns * plan.spacing;
                let top = slot / columns * plan.spacing;
                let right = (left + plan.spacing).min(w);
                let bottom = (top + plan.spacing).min(h);
                let mut points = Vec::with_capacity((right-left).div_ceil(2) * (bottom-top).div_ceil(2));
                for y in (top..bottom).step_by(2) {
                    for x in (left..right).step_by(2) {
                        points.push(([x, y], source[y * w + x]));
                    }
                }
                for (vector, reference) in pair.iter_mut().zip(&references).filter_map(|(vector, reference)| {
                    reference.as_ref().map(|reference| (vector, reference))
                }) {
                    *vector = Self::match_points(&points, reference, [w, h], plan);
                }
            }
            if distant {
                field.distant = Some(DistantBField::build(&source, [w, h], references.each_ref().map(|r| r.as_deref()),
                    &field, plan));
            }
        }
        field
    }

    pub(super) fn reference_proxy(
        reference: &Reference, stride: usize, shape: [usize; 2], use_source: bool,
    ) -> std::borrow::Cow<'_, [u8]> {
        if use_source && reference.source_luma_proxy.len() == shape[0] * shape[1] {
            return std::borrow::Cow::Borrowed(&reference.source_luma_proxy);
        }
        if crate::heic::video::coarse_luma_cache() {
            let cached = reference.coarse_luma.get_or_init(|| CoarseReferenceLuma {
                shape, stride, raster: Self::downsample(reference.luma(), stride, shape),
            });
            if cached.shape == shape && cached.stride == stride {
                return std::borrow::Cow::Borrowed(&cached.raster);
            }
        }
        std::borrow::Cow::Owned(Self::downsample(reference.luma(), stride, shape))
    }

    pub(super) fn downsample<T: Copy + Into<i32>>(pixels: &[T], stride: usize, [w, h]: [usize; 2]) -> Vec<u8> {
        let mut output = Vec::with_capacity(w * h);
        for y in (0..h).map(|y| y * Self::SCALE) {
            for x in (0..w).map(|x| x * Self::SCALE) {
                let mut sum = 0;
                for dy in 0..Self::SCALE {
                    let offset = (y + dy) * stride + x;
                    for &sample in &pixels[offset..offset + Self::SCALE] { sum += sample.into(); }
                }
                output.push(((sum + 8) >> 4).clamp(0, 255) as u8);
            }
        }
        output
    }

    pub(super) fn match_points(points: &[([usize; 2], u8)], reference: &[u8], [width, height]: [usize; 2], plan: CoarseBSearch) -> Vector {
        const COMPASS: [[i16; 2]; 8] = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];
        let ([left, top], _) = points[0];
        let ([right, bottom], _) = points[points.len() - 1];
        let min_x = (-(left as i32)).max(i32::from(-plan.radius)) as i16;
        let min_y = (-(top as i32)).max(i32::from(-plan.radius)) as i16;
        let max_x = (width as i32 - right as i32 - 1).min(i32::from(plan.radius)) as i16;
        let max_y = (height as i32 - bottom as i32 - 1).min(i32::from(plan.radius)) as i16;
        let score = |x: i16, y: i16, cutoff| {
            let mut error = u32::from(x.abs_diff(0) + y.abs_diff(0)) * 2;
            for &([px, py], source) in points {
                let rx = px.wrapping_add_signed(isize::from(x));
                let ry = py.wrapping_add_signed(isize::from(y));
                error += u32::from(source.abs_diff(reference[ry * width + rx]));
                if error >= cutoff { return None; }
            }
            Some(error)
        };
        let colocated = score(0, 0, u32::MAX).unwrap();
        let mut best = ([0, 0], (colocated as u64 * (100 - plan.gain_percent) as u64 / 100) as u32);
        // A displaced integer seed costs at least 2 even with perfect samples.
        // Ties keep the centre. Optional fractional probes pay floor(step / 2).
        let minimum = 2;
        #[cfg(r340_coarse_phases)]
        let minimum = match plan.minimum_phase_step {
            1 => 0,
            2 => 1,
            _ => minimum,
        };
        if best.1 <= minimum {
            return Vector::ZERO;
        }
        let test = |x, y, best: &mut ([i16; 2], u32)| {
            if (x == 0 && y == 0) || x < min_x || x > max_x || y < min_y || y > max_y { return; }
            if let Some(score) = score(x, y, best.1) { *best = ([x, y], score); }
        };
        let broad = if plan.radius >= 13 { 4 } else { 3 };
        let last = plan.radius / broad;
        // Skip the broad grid when its vector penalty alone reaches the cutoff.
        if best.1 > 2 * broad as u32 {
            for dy in -last..=last {
                for dx in -last..=last {
                    test(dx * broad, dy * broad, &mut best);
                }
            }
        }
        for step in [2, 1] {
            let [x, y] = best.0;
            if [x, y] == [0, 0] && best.1 <= 2 * step as u32 { continue; }
            for [dx, dy] in COMPASS {
                test(x + dx * step, y + dy * step, &mut best);
            }
        }
        #[cfg(r340_coarse_phases)]
        if plan.minimum_phase_step > 0 {
            // The proxy's integer grid is four full-resolution pixels apart.
            // Keep its cutoff and compare the in-between translations on the same samples.
            let mut refined = (best.0.map(|value| value * 4), best.1);
            for step in [2, 1].into_iter().filter(|&step| step >= plan.minimum_phase_step) {
                let [x, y] = refined.0;
                for [dx, dy] in COMPASS {
                    let shift = [x + dx * step, y + dy * step];
                    let [x, y] = shift;
                    if shift == [0, 0] || x < min_x * 4 || x > max_x * 4 || y < min_y * 4 || y > max_y * 4 {
                        continue;
                    }
                    if let Some(error) = Self::phase_cost(points, reference, width, shift, refined.1) {
                        refined = (shift, error);
                    }
                }
            }
            let [x, y] = refined.0.map(|value| value * 4);
            return Vector { x, y };
        }
        let [x, y] = best.0.map(|value| value * Self::SCALE as i16 * 4);
        Vector { x, y }
    }

    #[cfg(r340_coarse_phases)]
    pub(super) fn phase_cost(points: &[([usize; 2], u8)], reference: &[u8], width: usize,
                  [x, y]: [i16; 2], cutoff: u32) -> Option<u32> {
        let [fx, fy] = [x, y].map(|value| u32::from(value.rem_euclid(4) as u16));
        let [dx, dy] = [x, y].map(|value| isize::from(value.div_euclid(4)));
        let [right, down] = [usize::from(fx != 0), usize::from(fy != 0) * width];
        let weights = [(4-fx)*(4-fy), fx*(4-fy), (4-fx)*fy, fx*fy];
        let mut error = u32::from(x.unsigned_abs() + y.unsigned_abs()) / 2;
        for &([px, py], source) in points {
            let at = py.wrapping_add_signed(dy) * width + px.wrapping_add_signed(dx);
            let samples = [reference[at], reference[at+right], reference[at+down], reference[at+right+down]];
            let interpolated = samples.into_iter().zip(weights)
                .map(|(sample, weight)| u32::from(sample) * weight).sum::<u32>();
            error += u32::from(source.abs_diff(((interpolated + 8) >> 4) as u8));
            if error >= cutoff { return None; }
        }
        Some(error)
    }

    pub(super) fn at(&self, [x, y]: [usize; 2]) -> [Vector; 2] {
        self.tiles[(y / self.spacing).min(self.height - 1) * self.width + (x / self.spacing).min(self.width - 1)]
    }

    pub(super) fn distant_at(&self, xy: [usize; 2]) -> Option<[Vector; 2]> {
        self.distant.as_ref().map(|field| field.at(xy)).filter(|pair| *pair != [Vector::ZERO; 2])
    }
}

#[derive(Clone)]
pub(super) struct DistantBField {
    pub(super) columns: usize,
    pub(super) rows: usize,
    pub(super) tiles: Vec<[Vector; 2]>,
}

impl DistantBField {
    pub(super) const TILE: usize = 8;
    pub(super) const RADIUS: i16 = 80;

    pub(super) fn build(source: &[u8], [width, height]: [usize; 2], references: [Option<&[u8]>; 2],
             near: &CoarseBField, plan: CoarseBSearch) -> Self {
        let columns = width.div_ceil(Self::TILE);
        let rows = height.div_ceil(Self::TILE);
        let mut tiles = vec![[Vector::ZERO; 2]; columns * rows];
        let mut points = Vec::with_capacity(16);
        for (index, tile) in tiles.iter_mut().enumerate() {
            let [left, top] = [index % columns * Self::TILE, index / columns * Self::TILE];
            let [right, bottom] = [(left + Self::TILE).min(width), (top + Self::TILE).min(height)];
            if right - left < 4 || bottom - top < 4 { continue; }
            points.clear();
            for y in (top..bottom).step_by(2) {
                for x in (left..right).step_by(2) {
                    points.push(([x, y], source[y * width + x]));
                }
            }
            let center = [(left + right) * 2, (top + bottom) * 2];
            for (list, incumbent) in near.at(center).into_iter().enumerate() {
                if let Some(reference) = references[list] {
                    tile[list] = Self::find(&points, reference, [width, height], incumbent, plan.radius,
                        plan.gain_percent);
                }
            }
        }
        Self { columns, rows, tiles }
    }

    pub(super) fn find(points: &[([usize; 2], u8)], reference: &[u8], [width, height]: [usize; 2],
            incumbent: Vector, near_radius: i16, gain: u32) -> Vector {
        let ([left, top], _) = points[0];
        let ([right, bottom], _) = points[points.len() - 1];
        let min = [-(left as i16), -(top as i16)];
        let max = [(width - right - 1) as i16, (height - bottom - 1) as i16];
        let score = |[dx, dy]: [i16; 2], cutoff| {
            if dx < min[0] || dy < min[1] || dx > max[0] || dy > max[1] { return None; }
            let mut error = 0;
            for &([x, y], value) in points {
                let row = y.wrapping_add_signed(isize::from(dy)) * width;
                let col = x.wrapping_add_signed(isize::from(dx));
                error += u32::from(value.abs_diff(reference[row + col]));
                if error >= cutoff { return None; }
            }
            Some(error)
        };
        let short = [incumbent.x, incumbent.y].map(|v| (v + 8).div_euclid(16));
        let short_error = score(short, u32::MAX).unwrap_or_else(|| score([0, 0], u32::MAX).unwrap());
        if short_error <= points.len() as u32 * 3 { return Vector::ZERO; }
        let mut best = None;
        let mut limit = short_error * (100 - gain) / 100;
        let consider = |pos, best: &mut Option<[i16; 2]>, limit: &mut u32| {
            if let Some(error) = score(pos, *limit) {
                *best = Some(pos);
                *limit = error;
            }
        };
        // Search long axial motion in the cached quarter-resolution rasters.
        // Full-resolution shortlist evaluation still charges the actual vector.
        for axis in 0..2 {
            for main in (-Self::RADIUS..=Self::RADIUS).step_by(4) {
                if main.abs() <= near_radius || main < min[axis] || main > max[axis] { continue; }
                for cross in [0, -4, 4] {
                    let position = if axis == 0 { [main, cross] } else { [cross, main] };
                    consider(position, &mut best, &mut limit);
                }
            }
        }
        let Some(mut position) = best else { return Vector::ZERO; };
        for step in [2, 1] {
            let [x, y] = position;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    consider([x + dx, y + dy], &mut best, &mut limit);
                }
            }
            position = best.unwrap();
        }
        let [x, y] = position.map(|v| v * 16);
        Vector { x, y }
    }

    pub(super) fn at(&self, [x, y]: [usize; 2]) -> [Vector; 2] {
        let spacing = Self::TILE * CoarseBField::SCALE;
        self.tiles[(y / spacing).min(self.rows - 1) * self.columns + (x / spacing).min(self.columns - 1)]
    }
}

#[cfg(test)]
mod coarse_seed_tests {
    use super::*;

    #[test]
    fn stationary_cutoff_keeps_ties_but_allows_a_one_step_win() {
        let plan = CoarseBSearch {
            radius: 12, spacing: 16, gain_percent: 0,
            #[cfg(r340_coarse_phases)]
            minimum_phase_step: 0,
        };
        let reference = [80, 40, 43];
        for (sample, expected) in [(40, 0), (42, 0), (43, 16)] {
            let mv = CoarseBField::match_points(&[([1, 0], sample)], &reference, [3, 1], plan);
            assert_eq!([mv.x, mv.y], [expected, 0]);
        }
        #[cfg(r340_coarse_phases)]
        {
            let fractional = CoarseBSearch { minimum_phase_step: 1, ..plan };
            let mv = CoarseBField::match_points(&[([1, 0], 41)], &[80, 40, 44], [3, 1], fractional);
            assert_eq!([mv.x, mv.y], [4, 0]);
        }
    }

    #[test]
    fn recycled_reference_clears_its_quarter_resolution_luma() {
        let dimensions = [16, 16];
        let mut scratch = PictureScratch::default();
        let mut reference = Reference::new(dimensions);
        reference.planes[0].fill(31);
        reference.coarse_luma.get_or_init(|| CoarseReferenceLuma {
            shape: [4, 4],
            stride: 16,
            raster: CoarseBField::downsample(reference.luma(), 16, [4, 4]),
        });
        scratch.recycle_reference(Some(reference));
        reference = scratch.take_reference(dimensions);
        assert!(reference.coarse_luma.get().is_none());
        reference.planes[0].fill(72);
        assert_eq!(CoarseBField::downsample(reference.luma(), 16, [4, 4]), [72; 16]);
    }

    #[test]
    fn seed_scaling_recovers_displacement_outside_the_local_range() {
        let [w, h] = [48, 40];
        let mut state = 44391u32;
        let reference: Vec<u8> = (0..w*h).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        }).collect();
        let points: Vec<_> = (12..28).step_by(2).flat_map(|y| (10..26).step_by(2).map(move |x| [x, y]))
            .map(|[x, y]| ([x, y], reference[(y - 6) * w + x + 9]))
            .collect();
        let settings = CoarseBSearch {
            radius: 12, spacing: 16, gain_percent: 10,
            #[cfg(r340_coarse_phases)]
            minimum_phase_step: 0,
        };
        let vector = CoarseBField::match_points(&points, &reference, [w, h], settings);
        assert_eq!([vector.x, vector.y], [144, -96]);
    }

    #[test]
    fn distant_seeds_recover_both_axes_outside_the_local_window() {
        let width = 160;
        let mut state = 44391u32;
        let reference: Vec<u8> = (0..width * width).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        }).collect();
        for [dx, dy] in [[60, 4], [-4, 68]] {
            let points: Vec<_> = (28usize..36).step_by(2).flat_map(|y| (28usize..36).step_by(2).map(move |x| [x, y]))
                .map(|[x, y]| ([x, y], reference[y.wrapping_add_signed(dy) * width + x.wrapping_add_signed(dx)]))
                .collect();
            let candidate = DistantBField::find(&points, &reference, [width; 2], Vector::ZERO, 12, 10);
            assert_eq!([candidate.x, candidate.y], [dx as i16 * 16, dy as i16 * 16]);
        }
    }

    #[cfg(r340_coarse_phases)]
    #[test]
    fn seed_refinement_recovers_quarter_proxy_sample_at_image_edge() {
        let [w, h] = [17, 11];
        let mut state = 9321u32;
        let reference: Vec<_> = (0..w*h).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        }).collect();
        let points: Vec<_> = (0..h).step_by(2).flat_map(|y| (1..w).step_by(2).map(move |x| [x, y]))
            .map(|[x, y]| {
                let at = y * w + x;
                let mixed = (3*u16::from(reference[at]) + u16::from(reference[at-1]) + 2) / 4;
                ([x, y], mixed as u8)
            }).collect();
        let settings = CoarseBSearch { radius: 4, spacing: 16, gain_percent: 10, minimum_phase_step: 1 };
        let vector = CoarseBField::match_points(&points, &reference, [w, h], settings);
        assert_eq!([vector.x, vector.y], [-4, 0]);
    }
}
