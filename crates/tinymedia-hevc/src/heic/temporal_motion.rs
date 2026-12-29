use super::WriteError;
use super::motion::{BMotion, Vector};
use std::sync::OnceLock;

pub(super) const MOTION_SAMPLE_SIDE: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct TemporalMotionPolicy {
    pub roles: u8,
    pub preferred: usize,
    pub search: bool,
    pub extra_seeds: bool,
    pub trace: bool,
}

impl TemporalMotionPolicy {
    pub fn get() -> Option<Self> {
        crate::scoped_once!(Option<TemporalMotionPolicy>, || {
            let value = crate::preset::tuning_var("R270_TMVP").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let preferred = match fields.next() {
                Some("l0") => 0,
                Some("l1") => 1,
                _ => return None,
            };
            let search = match fields.next() {
                Some("signal") => false,
                Some("search") => true,
                _ => return None,
            };
            fields.next().is_none().then_some(Self {
                roles, preferred, search,
                extra_seeds: crate::preset::tuning_var("R270_TMVP_SEEDS").as_deref() == Ok("1"),
                trace: crate::preset::tuning_var("R270_TMVP_TRACE").as_deref() == Ok("1"),
            })
        })
    }

    pub fn applies(self, role: u8, picture: u8) -> bool {
        self.roles & role != 0 && (&crate::scoped_once!(Option<[bool; 256]>, || {
            let raw = crate::preset::tuning_var("R270_TMVP_PICTURES").ok()?;
            let mut selected = [false; 256];
            for item in raw.split(',') {
                selected[usize::from(item.parse::<u8>().expect("temporal MVP picture number"))] = true;
            }
            Some(selected)
        })).as_ref().is_none_or(|selected| selected[usize::from(picture)])
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ColocatedField {
    pub dimensions: [usize; 2],
    pub ages: [[i32; 2]; 2],
    pub cells: Vec<Option<BMotion>>,
}

impl ColocatedField {
    // Slice starts are CTU-aligned. A temporal probe cannot cross the CTU row,
    // so local coordinates need no overlap, even for the bottom-right probe.
    pub(super) fn slice_rows(&self, y: usize, bottom: usize) -> Result<Self, WriteError> {
        let [width, height] = self.dimensions;
        if !y.is_multiple_of(MOTION_SAMPLE_SIDE) || bottom > height || bottom <= y {
            return Err(WriteError::Raster);
        }
        let cols = width.div_ceil(MOTION_SAMPLE_SIDE);
        let rows = y / MOTION_SAMPLE_SIDE * cols..bottom.div_ceil(MOTION_SAMPLE_SIDE) * cols;
        Ok(Self {
            dimensions: [width, bottom - y],
            ages: self.ages,
            cells: self.cells.get(rows).ok_or(WriteError::Raster)?.to_vec(),
        })
    }

    pub(super) fn append_band(
        full: &mut Option<Self>, band: Option<Self>, [width, height]: [usize; 2],
        y: usize, bottom: usize,
    ) -> Result<(), WriteError> {
        let Some(band) = band else {
            return if full.is_none() { Ok(()) } else { Err(WriteError::Raster) };
        };
        let cols = width.div_ceil(MOTION_SAMPLE_SIDE);
        let field = full.get_or_insert_with(|| Self {
            dimensions: [width, height],
            ages: band.ages,
            cells: Vec::with_capacity(cols * height.div_ceil(MOTION_SAMPLE_SIDE)),
        });
        if field.ages != band.ages || band.dimensions != [width, bottom - y]
            || field.cells.len() != cols * (y / MOTION_SAMPLE_SIDE)
            || band.cells.len() != cols * (bottom - y).div_ceil(MOTION_SAMPLE_SIDE)
        {
            return Err(WriteError::Raster);
        }
        field.cells.extend(band.cells);
        Ok(())
    }

    fn at(&self, [x, y]: [usize; 2]) -> Option<BMotion> {
        if x >= self.dimensions[0] || y >= self.dimensions[1] {
            return None;
        }
        let columns = self.dimensions[0].div_ceil(MOTION_SAMPLE_SIDE);
        self.cells[y / MOTION_SAMPLE_SIDE * columns + x / MOTION_SAMPLE_SIDE]
    }
}

#[derive(Clone, Copy)]
pub(super) struct ColocatedMotion<'a> {
    field: &'a ColocatedField,
    coding_side: usize,
    pub list: usize,
    low_delay: bool,
    pub search: bool,
}

impl<'a> ColocatedMotion<'a> {
    pub fn new(
        field: &'a ColocatedField,
        dimensions: [usize; 2],
        coding_side: usize,
        active: [[i32; 2]; 2],
        list: usize,
        search: bool,
    ) -> Option<Self> {
        if field.dimensions != dimensions {
            return None;
        }
        let low_delay = active.into_iter().flatten().all(|distance| distance >= 0);
        Some(Self { field, coding_side, list, low_delay, search })
    }

    pub fn block(self, [x, y]: [usize; 2], [width, height]: [usize; 2]) -> Option<TemporalBlock> {
        let [right, bottom] = [x + width, y + height];
        // The probe below and to the right must stay inside the current CTU row.
        let motion = if bottom / self.coding_side == y / self.coding_side
            && right < self.field.dimensions[0] && bottom < self.field.dimensions[1]
        {
            self.field.at([right, bottom])
        } else { None }
        .or_else(|| self.field.at([x + width / 2, y + height / 2]))?;
        Some(TemporalBlock {
            motion, age: self.field.ages, source_list: (!self.low_delay).then_some(self.list ^ 1),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct TemporalBlock {
    motion: BMotion,
    age: [[i32; 2]; 2],
    // In low-delay slices the source list depends on the target list.
    source_list: Option<usize>,
}

impl TemporalBlock {
    pub fn vector(self, target_list: usize, distance: i32) -> Option<Vector> {
        if distance == 0 { return None; }
        let preferred = self.source_list.unwrap_or(target_list);
        let list = if self.motion.uses(preferred) { preferred } else { preferred ^ 1 };
        let age = self.age[list][usize::from(self.motion.indices[list])];
        (age != 0).then(|| self.motion.vectors[list].scale_distance(age, distance))
    }

    pub fn merge(self, distances: [[i32; 2]; 2]) -> Option<BMotion> {
        let [a, b] = std::array::from_fn(|list| self.vector(list, distances[list][0]));
        let lists = u8::from(a.is_some()) | (u8::from(b.is_some()) << 1);
        (lists != 0).then(|| BMotion {
            lists, vectors: [a.unwrap_or(Vector::ZERO), b.unwrap_or(Vector::ZERO)], indices: [0; 2],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_bands_preserve_probes_and_reassemble_partial_edge_cells() {
        let dimensions = [40, 104];
        let ages = [[3, 1], [-2, -1]];
        let field = ColocatedField {
            dimensions, ages,
            cells: (0..21).map(|x| Some(BMotion {
                lists: 3, indices: [1, 0], vectors: [Vector { x, y: 2 }; 2],
            })).collect(),
        };
        let source = ColocatedMotion::new(&field, dimensions, 32, ages, 1, true).unwrap();
        let mut joined = None;
        for (top, bottom) in [(0, 32), (32, 96), (96, 104)] {
            let band = field.slice_rows(top, bottom).unwrap();
            let local = ColocatedMotion::new(&band, [40, bottom - top], 32, ages, 1, true).unwrap();
            for y in (top..bottom).step_by(8) {
                for x in (0..40).step_by(8) {
                    let expected = source.block([x, y], [8; 2]).unwrap().merge(ages);
                    let actual = local.block([x, y - top], [8; 2]).unwrap().merge(ages);
                    assert!(actual == expected);
                }
            }
            ColocatedField::append_band(&mut joined, Some(band), dimensions, top, bottom).unwrap();
        }
        assert!(joined.as_ref() == Some(&field));
    }

    #[test]
    fn temporal_bands_reject_missing_or_inconsistent_motion() {
        let mut band = ColocatedField {
            dimensions: [32; 2], ages: [[1, 0]; 2], cells: vec![None; 4],
        };
        let mut joined = None;
        let mut append = |part, y| {
            ColocatedField::append_band(&mut joined, part, [32, 64], y, y + 32)
        };
        append(Some(band.clone()), 0).unwrap();
        assert_eq!(append(None, 32), Err(WriteError::Raster));
        band.ages[0][0] = 2;
        assert_eq!(append(Some(band), 32), Err(WriteError::Raster));
    }

    #[test]
    fn bottom_right_temporal_sample_stays_inside_the_ctu_row() {
        let dimensions = [64; 2];
        let ages = [[1, 0]; 2];
        let mut field = ColocatedField { dimensions, ages, cells: vec![None; 16] };
        let prediction = |x, y| BMotion {
            lists: 3, indices: [0; 2], vectors: [Vector { x, y }; 2],
        };
        field.cells[0] = Some(prediction(4, 8));
        field.cells[4 + 1] = Some(prediction(8, 12));
        field.cells[8 + 2] = Some(prediction(32, 64));
        let source = ColocatedMotion::new(&field, dimensions, 32, ages, 0, true).unwrap();
        assert_eq!(source.block([8,8], [8; 2]).unwrap().vector(0, 1), Some(Vector { x: 8, y: 12 }));
        assert_eq!(source.block([16,16], [16; 2]).unwrap().vector(1, 1), Some(Vector { x: 8, y: 12 }));
        let wide = ColocatedMotion::new(&field, dimensions, 64, ages, 0, true).unwrap();
        assert_eq!(wide.block([16,16], [16; 2]).unwrap().vector(1, 1), Some(Vector { x: 32, y: 64 }));
        field.cells[4 + 1] = None;
        let source = ColocatedMotion::new(&field, dimensions, 32, ages, 0, true).unwrap();
        assert_eq!(source.block([8,8], [8; 2]).unwrap().vector(0, 1), Some(Vector { x: 4, y: 8 }));
    }

    #[test]
    fn non_low_delay_temporal_prediction_uses_the_opposite_source_list() {
        let a = Vector { x: 3, y: 1 };
        let b = Vector { x: 17, y: -8 };
        let motion = BMotion { lists: 3, indices: [0; 2], vectors: [a,b] };
        let ages = [[1, 0]; 2];
        let field = ColocatedField { dimensions: [32; 2], ages, cells: vec![Some(motion); 4] };
        let source = ColocatedMotion::new(&field, [32; 2], 32, [[1,0],[-1,0]], 0, false).unwrap();
        assert_eq!(source.block([0,0], [32; 2]).unwrap().vector(0, 1), Some(b));
        let source = ColocatedMotion::new(&field, [32; 2], 32, ages, 0, false).unwrap();
        assert_eq!(source.block([0,0], [32; 2]).unwrap().vector(0, 1), Some(a));
    }
}
