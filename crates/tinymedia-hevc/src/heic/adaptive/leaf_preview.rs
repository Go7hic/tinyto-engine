use super::*;


#[derive(Default)]
pub(super) struct LeafPreview {
    pub(super) squared_error: u64,
    pub(super) area: Option<AreaPreview>,
    #[cfg(r373_retained_budget)]
    pub(super) filter: Option<PreviewScale>,
    #[cfg(r373_retained_budget)]
    pub(super) filtered_mean_sum: f64,
    #[cfg(r373_retained_budget)]
    pub(super) filtered_cells: usize,
    pub(super) samples: u64,
    pub(super) structure: f64,
    pub(super) windows: usize,
    pub(super) chroma_error: [u64; 2],
    pub(super) chroma_samples: u64,
    pub(super) regions: Option<Vec<BPreviewRegion>>,
}

#[derive(Clone, Copy)]
pub(super) struct AreaPreview {
    pub(super) source: [usize; 2],
    pub(super) scaled: [usize; 2],
}

impl AreaPreview {
    pub(super) fn new(source: [usize; 2]) -> Option<Self> {
        let edge = source[0].max(source[1]);
        (edge > 960).then(|| Self {
            source,
            scaled: source.map(|size| ((size * 960 + edge / 2) / edge).max(16)),
        })
    }

    pub(super) fn error(self, [left, top, right, bottom]: [usize; 4],
             mut residual: impl FnMut(usize, usize) -> i32) -> [u64; 2] {
        let [width, height] = self.source;
        let [scaled_w, scaled_h] = self.scaled;
        let normalization = (width * height) as i64;
        let mut squared = 0;
        let mut count = 0;
        // Only score scaled samples whose footprint lies inside the reconstructed CTU.
        for y in (top * scaled_h).div_ceil(height)..bottom * scaled_h / height {
            let start_y = y * height;
            let end_y = start_y + height;
            for x in (left * scaled_w).div_ceil(width)..right * scaled_w / width {
                let start_x = x * width;
                let end_x = start_x + width;
                let mut error = 0i64;
                for sy in start_y / scaled_h..end_y.div_ceil(scaled_h) {
                    let wy = end_y.min((sy + 1) * scaled_h) - start_y.max(sy * scaled_h);
                    for sx in start_x / scaled_w..end_x.div_ceil(scaled_w) {
                        let wx = end_x.min((sx + 1) * scaled_w) - start_x.max(sx * scaled_w);
                        error += i64::from(residual(sx, sy)) * (wx * wy) as i64;
                    }
                }
                // Preserve four fractional bits in each area-averaged error.
                let value = (16 * error + error.signum() * (normalization / 2)) / normalization;
                squared += value.pow(2) as u64;
                count += 256;
            }
        }
        [squared, count]
    }
}

#[cfg(test)]
#[test]
fn area_error_keeps_fractional_residuals_and_uses_only_the_selected_tile() {
    let preview = AreaPreview { source: [8, 8], scaled: [6, 6] };
    assert_eq!(preview.error([0, 0, 8, 8], |_, _| -3), [36 * 256 * 9, 36 * 256]);
    let cropped = preview.error([4, 4, 8, 8], |x, y| {
        assert!(x >= 4 && y >= 4 && x < 8 && y < 8);
        i32::from(x == 4 && y == 4)
    });
    assert_eq!(cropped, [81, 9 * 256]);
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct BPreviewRegion {
    pub position: [usize; 2],
    pub error: u32,
    pub structure: Option<u32>,
}

pub(in crate::heic) struct BPreviewMeasurements {
    pub scores: [u32; 4],
    pub regions: Vec<BPreviewRegion>,
}

pub(super) fn retained_preview_grid() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R160_PREVIEW_GRID").as_deref() == Ok("1"))
}

pub(super) fn disposable_preview_grid() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R166_LEAF_PREVIEW_GRID").as_deref() == Ok("1"))
}

pub(super) fn sample_preview_ctu([x, y]: [usize; 2], [columns, rows]: [usize; 2], step: usize, poc: u8, grid: bool) -> bool {
    if !grid || step % 4 != 0 || step < 8 {
        return (x + 7 * y) % step == 0;
    }
    let cell_height = step / 4;
    let (column, row) = (x / 4, y / cell_height);
    let cell = row * columns.div_ceil(4) + column;
    let mut hash = (cell as u32).wrapping_mul(0x85eb_ca6b)
        ^ u32::from(poc).wrapping_mul(0x9e37_79b9);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7feb_352d);
    let width = 4.min(columns - 4 * column);
    let height = cell_height.min(rows - cell_height * row);
    let position = (hash ^ (hash >> 15)) as usize % (width * height);
    x == 4 * column + position % width && y == cell_height * row + position / width
}

#[cfg(test)]
#[test]
fn each_preview_cell_selects_one_ctu_including_partial_edges() {
    for [columns, rows] in [[1usize, 1usize], [40, 23], [41, 17]] {
        for step in [8, 12, 16, 24, 32, 64] {
            let cell_height = step / 4;
            let cell_columns = columns.div_ceil(4);
            for poc in [0, 1, 43, 254] {
                let mut counts = vec![0; cell_columns * rows.div_ceil(cell_height)];
                for y in 0..rows {
                    for x in 0..columns {
                        if sample_preview_ctu([x, y], [columns, rows], step, poc, true) {
                            counts[(y / cell_height) * cell_columns + x / 4] += 1;
                        }
                    }
                }
                assert!(counts.iter().all(|&count| count == 1));
            }
        }
    }
}

impl LeafPreview {
    pub(super) fn new(regions: bool) -> Self {
        Self { regions: regions.then(Vec::new), ..Self::default() }
    }

    pub(super) fn observe<T: Copy + Into<i32>>(&mut self, plane: &Plane<'_, T>, reference: &[u8], x: usize, y: usize) {
        let previous = (self.squared_error, self.samples, self.structure, self.windows);
        let right = (x + CTU).min(plane.width);
        let bottom = (y + CTU).min(plane.height);
        let pixel = |x, y| (plane.original(x, y), i32::from(reference[y * plane.stride + x]));
        let scaled = self.area.and_then(|area| {
            let [squared, count] = area.error([x, y, right, bottom], |x, y| {
                let (source, decoded) = pixel(x, y);
                source - decoded
            });
            (count != 0).then_some((squared, count))
        });
        if let Some((squared, count)) = scaled {
            self.squared_error += squared;
            self.samples += count;
        } else {
            let weight = if self.area.is_some() { 256 } else { 1 };
            for row in y..bottom {
                for col in x..right {
                    let (a, b) = pixel(col, row);
                    self.squared_error += u64::from(a.abs_diff(b)).pow(2) * weight;
                    self.samples += weight;
                }
            }
        }
        #[cfg(not(r373_retained_budget))]
        let filtered = false;
        #[cfg(r373_retained_budget)]
        let filtered = self.filter.is_some_and(|filter| {
            let Some((score, cells)) = filtered_structure([x, y, right, bottom], filter.scale, pixel) else {
                return false;
            };
            let sum = score * cells as f64;
            self.filtered_mean_sum += sum;
            self.filtered_cells += cells;
            if filter.apply {
                self.structure += sum;
                self.windows += cells;
            }
            filter.apply
        });
        if !filtered {
            for start_y in (y..bottom.saturating_sub(7)).step_by(6) {
                for start_x in (x..right.saturating_sub(7)).step_by(6) {
                    let (mut p, mut q, mut p2, mut q2, mut cross) = (0, 0, 0, 0, 0);
                    for row in (start_y..start_y + 8).step_by(2) {
                        for col in (start_x..start_x + 8).step_by(2) {
                            let (a, b) = pixel(col, row);
                            p += a;
                            q += b;
                            p2 += a * a;
                            q2 += b * b;
                            cross += a * b;
                        }
                    }
                    let [c1, c2] = [6.5025 * 256.0, 58.5225 * 256.0];
                    self.structure += (2.0 * f64::from(p * q) + c1) * (2.0 * f64::from(16 * cross - p * q) + c2)
                        / ((f64::from(p * p + q * q) + c1) * (f64::from(16 * (p2 + q2) - p * p - q * q) + c2));
                    self.windows += 1;
                }
            }
        }
        if let Some(regions) = &mut self.regions {
            let (error, samples, structure, windows) = previous;
            let samples = self.samples - samples;
            let windows = self.windows - windows;
            if samples != 0 {
                regions.push(BPreviewRegion {
                    position: [x / CTU, y / CTU],
                    error: ((self.squared_error - error) * 1000 / samples) as u32,
                    structure: (windows != 0).then(|| {
                        let mean = (self.structure - structure) / windows as f64;
                        (1_000_000.0 * (1.0 - mean).max(0.0)) as u32
                    }),
                });
            }
        }
    }

    pub(super) fn observe_chroma<T: Copy + Into<i32>>(
        &mut self, component: usize, plane: &Plane<'_, T>, reference: &[u8], x: usize, y: usize,
    ) {
        let right = (x + CTU / 2).min(plane.width);
        let bottom = (y + CTU / 2).min(plane.height);
        let mut error = 0;
        for row in y..bottom {
            for col in x..right {
                let source = plane.original(col, row);
                let decoded = i32::from(reference[row * plane.stride + col]);
                error += u64::from(source.abs_diff(decoded)).pow(2);
            }
        }
        self.chroma_error[component] += error;
        if component == 0 {
            self.chroma_samples += (right.saturating_sub(x) * bottom.saturating_sub(y)) as u64;
        }
    }

    #[cfg(r373_retained_budget)]
    pub(super) fn report_filtered(&self, poc: u8) {
        if let Some(setting) = self.filter.filter(|filter| filter.trace && self.filtered_cells != 0) {
            let loss = 1_000_000.0 * (1.0 - self.filtered_mean_sum / self.filtered_cells as f64).max(0.0);
            eprintln!("R373_FILTER\t{poc}\t{}\t{}\t{loss:.0}", setting.scale, self.filtered_cells);
        }
    }

    pub(super) fn scores(self) -> BPreviewMeasurements {
        let chroma = self.chroma_error.map(|error| {
            (error * 1000 / self.chroma_samples.max(1)) as u32
        });
        let mut scores = [0, 0, chroma[0], chroma[1]];
        if self.samples != 0 && self.windows != 0 {
            scores[0] = (self.squared_error * 1000 / self.samples) as u32;
            scores[1] = (1_000_000.0 * (1.0 - self.structure / self.windows as f64).max(0.0)) as u32;
        }
        BPreviewMeasurements { scores, regions: self.regions.unwrap_or_default() }
    }
}
