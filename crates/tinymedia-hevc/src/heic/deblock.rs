//! H.265 §8.7.2 for single-slice 8-bit 4:2:0 pictures.

use super::{encode::chroma_qp, motion::{BMotion, BRectangles, Vector}};

const VERTICAL: u8 = 1;
const HORIZONTAL: u8 = 2;
const GRID: usize = 4;

// H.265 Table 8-12.
const BETA: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
const TC: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

#[cfg(r353_reference_deblock)]
fn reference_filter_offsets(poc: u8) -> Option<[i8; 2]> {
    type Offsets = [Option<[i8; 2]>; 256];
    (&crate::scoped_once!(Option<Offsets>, || {
        let raw = crate::preset::tuning_var("R353_REFERENCE_DEBLOCK").ok()?;
        let mut result = [None; 256];
        for rule in raw.split(',') {
            let (poc, values) = rule.split_once(':')?;
            let (beta, tc) = values.split_once(':')?;
            let offsets = [beta.parse::<i8>().ok()?, tc.parse::<i8>().ok()?];
            if offsets.iter().any(|value| !(-6..=6).contains(value)) {
                return None;
            }
            let index = usize::from(poc.parse::<u8>().ok()?);
            if result[index].replace(offsets).is_some() {
                return None;
            }
        }
        Some(result)
    })).as_ref()?[usize::from(poc)]
}

pub(super) fn filter_offsets(role: u8, _poc: u8) -> [i8; 2] {
    #[cfg(r353_reference_deblock)]
    if role & 6 != 0 {
        if let Some(offsets) = reference_filter_offsets(_poc) {
            return offsets;
        }
    }
    if role == 1 {
        return crate::scoped_once!([i8; 2], || {
            crate::preset::tuning_var("R242_KEY_DEBLOCK").ok()
                .and_then(|raw| {
                    let (beta, tc) = raw.split_once(',')?;
                    Some([beta.parse::<i8>().ok()?.clamp(-6, 6), tc.parse::<i8>().ok()?.clamp(-6, 6)])
                })
                .unwrap_or_default()
        });
    }
    (&crate::scoped_once!(Option<(u8, [i8; 2])>, || {
        let raw = crate::preset::tuning_var("R178_DEBLOCK").ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        let beta = fields.next()?.parse::<i8>().ok()?.clamp(-6, 6);
        let tc = fields.next()?.parse::<i8>().ok()?.clamp(-6, 6);
        Some((roles, [beta, tc]))
    })).filter(|(roles, _)| roles & role != 0).map_or([0; 2], |(_, offsets)| offsets)
}

fn offset_thresholds<const N: usize>(table: [i32; N], offset_div2: i8) -> [i32; N] {
    let shift = 2 * isize::from(offset_div2);
    std::array::from_fn(|index| table[index.saturating_add_signed(shift).min(N - 1)])
}

#[derive(Clone, Copy, Default)]
struct FilterBlock {
    intra: bool,
    coded_luma: bool,
    motion: Vector,
    future: Vector,
    lists: u8,
    b_indices: [u8; 2],
    older: bool,
}

pub(super) struct DeblockEdges {
    width: usize,
    edges: super::wpp::FrameBuf<u8>,
    qps: super::wpp::FrameBuf<u8>,
    blocks: super::wpp::FrameBuf<FilterBlock>,
    shared_b_reference_distances: Option<[[i32; 2]; 2]>,
}

impl DeblockEdges {
    pub fn new([width, height]: [usize; 2], predicted: bool) -> Self {
        let cells = (width / GRID) * (height / GRID);
        Self {
            width,
            edges: super::wpp::FrameBuf::from_vec(vec![0; cells]),
            qps: super::wpp::FrameBuf::from_vec(vec![0; cells]),
            shared_b_reference_distances: None,
            blocks: super::wpp::FrameBuf::from_vec(if predicted {
                vec![FilterBlock::default(); cells]
            } else {
                Vec::new()
            }),
        }
    }

    /// Create a worker-local view sharing backing buffers for row-disjoint WPP writes.
    ///
    /// # Safety
    /// Owner must outlive all views; workers must write strictly disjoint CTU rows.
    pub unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            width: self.width,
            edges: unsafe { self.edges.borrow_shared() },
            qps: unsafe { self.qps.borrow_shared() },
            blocks: unsafe { self.blocks.borrow_shared() },
            shared_b_reference_distances: self.shared_b_reference_distances,
        }
    }

    pub fn set_b_reference_distances(&mut self, distances: [[i32; 2]; 2]) {
        if distances[0].into_iter().any(|value| value != 0 && distances[1].contains(&value)) {
            self.shared_b_reference_distances = Some(distances);
        }
    }

    pub fn quantizer(&mut self, x: usize, y: usize, side: usize, qp: u8) {
        let columns = self.width / GRID;
        for row in (y..y + side).step_by(GRID) {
            let at = row / GRID * columns + x / GRID;
            self.qps[at..at + side / GRID].fill(qp);
        }
    }

    pub fn record_prediction(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        mv: Option<Vector>,
        coded_luma: bool,
        older: bool,
    ) {
        if !self.blocks.is_empty() {
            let columns = self.width / GRID;
            let block = FilterBlock {
                intra: mv.is_none(),
                motion: mv.unwrap_or_default(),
                future: Vector::ZERO,
                lists:1,
                b_indices: [0; 2],
                coded_luma,
                older,
            };
            for row in (y..y + side).step_by(GRID) {
                let at = row / GRID * columns + x / GRID;
                self.blocks[at..at + side / GRID].fill(block);
            }
        }
    }

    pub fn record_b(&mut self, x:usize, y:usize, side:usize, motion: BMotion) {
        let columns=self.width/GRID;
        for row in (y..y+side).step_by(GRID) {
            let at=row/GRID*columns+x/GRID;
            for block in &mut self.blocks[at..at+side/GRID] {
                block.future = motion.vectors[1];
                block.lists = motion.lists;
                block.b_indices = motion.indices;
            }
        }
    }

    pub fn record_rectangles(&mut self, xy: [usize; 2], side: usize, rectangles: BRectangles, bidirectional: bool) {
        let columns = self.width / GRID;
        self.mark(xy[0], xy[1], side);
        for ((origin, size), motion) in rectangles.areas(xy, side).into_iter().zip(rectangles.motion) {
            let [x, y] = origin;
            let [width, height] = size;
            self.mark_area(origin, size, false);
            let block = FilterBlock {
                intra: false,
                motion: motion.vectors[0],
                future: motion.vectors[1],
                lists: motion.lists,
                b_indices: if bidirectional { motion.indices } else { [0; 2] },
                coded_luma: false,
                older: !bidirectional && motion.as_past().older,
            };
            for row in (y..y + height).step_by(GRID) {
                let at = row / GRID * columns + x / GRID;
                self.blocks[at..at + width / GRID].fill(block);
            }
        }
    }

    pub fn record_transform_luma(&mut self, [x, y]: [usize; 2], side: usize, coded: bool) {
        self.mark(x, y, side);
        let columns = self.width / GRID;
        for row in (y..y + side).step_by(GRID) {
            let k = row / GRID * columns + x / GRID;
            for block in &mut self.blocks[k..k + side / GRID] {
                block.coded_luma = coded;
            }
        }
    }

    fn strength(&self, p: usize, q: usize, direction: u8) -> usize {
        if self.blocks.is_empty() {
            return 2;
        }
        // Nonzero coefficients contribute to strength only at a transform
        // boundary. An asymmetric prediction split can cross one transform.
        let transform_edge = self.edges[q] & (direction << 2) != 0;
        let [p, q] = [self.blocks[p], self.blocks[q]];
        if p.intra || q.intra {
            return 2;
        }
        let coded_edge = transform_edge && (p.coded_luma || q.coded_luma);
        if let Some(distances) = self.shared_b_reference_distances {
            return usize::from(coded_edge || shared_b_motion_differs(p, q, distances));
        }
        usize::from(
            coded_edge
                || p.older != q.older
                || p.b_indices != q.b_indices
                || p.motion.x.abs_diff(q.motion.x) >= 4
                || p.motion.y.abs_diff(q.motion.y) >= 4
                || p.lists!=q.lists
                || p.future.x.abs_diff(q.future.x) >= 4
                || p.future.y.abs_diff(q.future.y) >= 4,
        )
    }

    pub fn mark(&mut self, x: usize, y: usize, side: usize) {
        self.mark_area([x, y], [side; 2], true);
    }

    fn mark_area(&mut self, [x, y]: [usize; 2], [width, height]: [usize; 2], transform: bool) {
        let columns = self.width / GRID;
        let flags = |direction| if transform { direction | (direction << 2) } else { direction };
        // Mark the four-sample stretches that start at aligned boundaries.
        if x != 0 && x % 8 == 0 {
            for row in (y..y + height).step_by(GRID) {
                self.edges[row / GRID * columns + x / GRID] |= flags(VERTICAL);
            }
        }
        if y != 0 && y % 8 == 0 {
            let at = y / GRID * columns + x / GRID;
            for flag in &mut self.edges[at..at + width / GRID] {
                *flag |= flags(HORIZONTAL);
            }
        }
    }

    #[cfg(r149_capture_filters)]
    pub fn capture(&self, dir: &std::path::Path, [width, height]: [usize; 2],
        planes: &[Vec<u8>; 3], filtered: bool,
    ) {
        let data: Vec<u8> = planes.iter().enumerate().flat_map(|(i, plane)| {
            let sub = usize::from(i != 0);
            plane.chunks_exact(self.width >> sub).take(height >> sub)
                .flat_map(move |row| row[..width >> sub].iter().copied())
        }).collect();
        let file = if filtered { "encoder-deblocked.yuv" } else { "encoder-pre-deblock.yuv" };
        std::fs::write(dir.join(file), data).unwrap();
        if !filtered {
            let columns = self.width / GRID;
            let mut data = Vec::new();
            for y in (0..height).step_by(GRID) {
                for x in (0..width).step_by(GRID) {
                    let i = y / GRID * columns + x / GRID;
                    let at = self.edges[i];
                    data.push(self.qps[i]);
                    data.push(if at & VERTICAL != 0 { self.strength(i - 1, i, VERTICAL) as u8 } else { 0 });
                    data.push(if at & HORIZONTAL != 0 { self.strength(i - columns, i, HORIZONTAL) as u8 } else { 0 });
                }
            }
            std::fs::write(dir.join("encoder-edgemap.raw"), data).unwrap();
        }
    }

    pub fn apply(
        &self, [y, cb, cr]: &mut [Vec<u8>; 3], offsets: [i8; 2], neutral_chroma: bool,
        [beta_offset, tc_offset]: [i8; 2],
    ) {
        let beta = offset_thresholds(BETA, beta_offset);
        let tc = offset_thresholds(TC, tc_offset);
        let columns = self.width / GRID;
        let chroma_width = self.width / 2;
        for direction in [VERTICAL, HORIZONTAL] {
            let vertical = direction == VERTICAL;
            let [normal, along] = if vertical {
                [1, self.width]
            } else {
                [self.width, 1]
            };
            let [cn, ca] = if vertical {
                [1, chroma_width]
            } else {
                [chroma_width, 1]
            };
            for (index, &flags) in self.edges.iter().enumerate() {
                if flags & direction == 0 {
                    continue;
                }
                let (col, row) = (index % columns * GRID, index / columns * GRID);
                let previous = index - if vertical { 1 } else { columns };
                let strength = self.strength(previous, index, direction);
                if strength == 0 {
                    continue;
                }
                let q = self.qps[index];
                let p = self.qps[previous];
                let qp = (usize::from(q) + usize::from(p)).div_ceil(2);
                luma(
                    y,
                    row * self.width + col,
                    normal,
                    along,
                    beta[qp],
                    tc[qp + 2 * (strength - 1)],
                );
                let chroma_edge = if vertical {
                    col % 16 == 0 && row % 8 == 0
                } else {
                    row % 16 == 0 && col % 8 == 0
                };
                if chroma_edge && !neutral_chroma && strength == 2 {
                    let at = (row / 2) * chroma_width + col / 2;
                    for (plane, offset) in [&mut *cb, &mut *cr].into_iter().zip(offsets) {
                        let index = (qp as i32 + i32::from(offset)).clamp(0, 57) as u8;
                        chroma(plane, at, cn, ca, tc[usize::from(chroma_qp(index)) + 2]);
                    }
                }
            }
        }
    }
}

#[test]
fn residual_only_raises_strength_at_transform_boundaries() {
    use super::motion::RectangleSplit;

    let mut edges = DeblockEdges::new([32, 32], true);
    let first = BMotion::COLOCATED;
    let second = BMotion { vectors: [Vector { x: 1, y: 0 }, Vector::ZERO], ..first };
    edges.record_rectangles([0, 0], 32, BRectangles {
        horizontal: true, split: RectangleSplit::SmallFirst, motion: [first, second],
    }, true);
    edges.record_transform_luma([0, 0], 16, true);
    edges.record_transform_luma([0, 16], 16, true);

    let columns = 32 / GRID;
    let prediction = 8 / GRID * columns;
    let transform = 16 / GRID * columns;
    assert_eq!(edges.edges[prediction] & HORIZONTAL, HORIZONTAL);
    assert_eq!(edges.strength(prediction - columns, prediction, HORIZONTAL), 0);
    assert_eq!(edges.strength(transform - columns, transform, HORIZONTAL), 1);
}

#[test]
fn p_rectangle_and_square_share_the_same_reference_identity() {
    use super::motion::{PastMotion, RectangleSplit};

    let mut edges = DeblockEdges::new([48, 32], true);
    edges.record_prediction(0, 0, 16, Some(Vector::ZERO), false, true);
    let past = BMotion::from_past(PastMotion { vector: Vector::ZERO, older: true });
    edges.record_rectangles([16, 0], 32, BRectangles {
        horizontal: false, split: RectangleSplit::Equal, motion: [past; 2],
    }, false);
    let boundary = 16 / GRID;
    assert_eq!(edges.strength(boundary - 1, boundary, VERTICAL), 0);
}

fn shared_b_motion_differs(p: FilterBlock, q: FilterBlock, distances: [[i32; 2]; 2]) -> bool {
    let references = |block: FilterBlock| std::array::from_fn::<_, 2, _>(|i| {
        (block.lists & (1 << i) != 0).then(|| distances[i][usize::from(block.b_indices[i])])
    });
    let p_refs = references(p);
    let q_refs = references(q);
    let p_vectors = [p.motion, p.future];
    let q_vectors = [q.motion, q.future];
    let differs = |swap: usize| (0..2).any(|i| {
        let j = i ^ swap;
        let (a, b) = (p_vectors[i], q_vectors[j]);
        p_refs[i] != q_refs[j]
            || p_refs[i].is_some() && (a.x.abs_diff(b.x) >= 4 || a.y.abs_diff(b.y) >= 4)
    });
    differs(0) && differs(1)
}

fn luma(plane: &mut [u8], at: usize, normal: usize, along: usize, beta: i32, tc: i32) {
    if tc == 0 || beta == 0 {
        return;
    }
    let adjacent = |line| {
        let at = at + line * along;
        [
            std::array::from_fn(|i| i32::from(plane[at - (i + 1) * normal])),
            std::array::from_fn(|i| i32::from(plane[at + i * normal])),
        ]
    };
    let ends = [adjacent(0), adjacent(3)];
    let variation = ends.map(|sides| sides.map(|[a, b, c, _]| (a - 2 * b + c).abs()));
    let dp = variation[0][0] + variation[1][0];
    let dq = variation[0][1] + variation[1][1];
    if dp + dq >= beta {
        return;
    }
    let strong =
        ends.into_iter()
            .zip(variation)
            .all(|([[p0, _, _, p3], [q0, _, _, q3]], [p, q])| {
                2 * (p + q) < beta / 4
                    && (p0 - p3).abs() + (q0 - q3).abs() < beta / 8
                    && (p0 - q0).abs() < (5 * tc + 1) / 2
            });
    let limit = (beta + beta / 2) / 8;
    for line in 0..4 {
        let at = at + line * along;
        let p: [i32; 4] = std::array::from_fn(|i| i32::from(plane[at - (i + 1) * normal]));
        let q: [i32; 4] = std::array::from_fn(|i| i32::from(plane[at + i * normal]));
        if strong {
            let strong_side = |[a, b, c, d]: [i32; 4], [e, f, _, _]: [i32; 4]| {
                [
                    (c + 2 * b + 2 * a + 2 * e + f + 4) >> 3,
                    (c + b + a + e + 2) >> 2,
                    (2 * d + 3 * c + b + a + e + 4) >> 3,
                ]
                .into_iter()
                .zip([a, b, c])
                .map(move |(value, sample)| value.clamp(sample - 2 * tc, sample + 2 * tc))
            };
            for (i, (p, q)) in strong_side(p, q).zip(strong_side(q, p)).enumerate() {
                plane[at - (i + 1) * normal] = p as u8;
                plane[at + i * normal] = q as u8;
            }
        } else {
            let delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
            if delta.abs() >= 10 * tc {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            plane[at - normal] = (p[0] + delta).clamp(0, 255) as u8;
            plane[at] = (q[0] - delta).clamp(0, 255) as u8;
            let side_sample = |[a, b, c, _]: [i32; 4], delta| {
                let shift: i32 = (((a + c + 1) >> 1) - b + delta) >> 1;
                (b + shift.clamp(-(tc / 2), tc / 2)).clamp(0, 255) as u8
            };
            if dp < limit {
                plane[at - 2 * normal] = side_sample(p, delta);
            }
            if dq < limit {
                plane[at + normal] = side_sample(q, -delta);
            }
        }
    }
}

fn chroma(plane: &mut [u8], at: usize, normal: usize, along: usize, tc: i32) {
    if tc == 0 {
        return;
    }
    for line in 0..4 {
        let at = at + line * along;
        let a = i32::from(plane[at - normal]);
        let b = i32::from(plane[at]);
        let p = i32::from(plane[at - 2 * normal]);
        let q = i32::from(plane[at + normal]);
        let delta = ((4 * (b - a) + p - q + 4) >> 3).clamp(-tc, tc);
        plane[at - normal] = (a + delta).clamp(0, 255) as u8;
        plane[at] = (b - delta).clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffled_lists_compare_reference_identity() {
        let refs = [[13, 15], [15, 13]];
        let a = FilterBlock { lists: 3, b_indices: [0, 0], motion: Vector { x: 4, y: 12 },
                              future: Vector { x: 20, y: 7 }, ..FilterBlock::default() };
        let b = FilterBlock { lists: 3, b_indices: [1, 1], motion: a.future,
                              future: a.motion, ..FilterBlock::default() };
        assert!(!shared_b_motion_differs(a, b, refs));
        assert!(shared_b_motion_differs(a, FilterBlock { b_indices: [0, 1], ..b }, refs));
    }

    #[test]
    fn shared_reference_compares_vectors_in_both_orders() {
        let v = Vector { x: 12, y: -3 };
        let a = FilterBlock { lists: 3, motion: v, ..FilterBlock::default() };
        let b = FilterBlock { lists: 3, future: v, ..FilterBlock::default() };
        assert!(!shared_b_motion_differs(a, b, [[10, 0]; 2]));
        let unipred_a = FilterBlock { lists: 1, motion: v, ..FilterBlock::default() };
        let unipred_b = FilterBlock { lists: 2, future: v, ..FilterBlock::default() };
        assert!(!shared_b_motion_differs(unipred_a, unipred_b, [[10, 0]; 2]));
        assert!(shared_b_motion_differs(unipred_a, b, [[10, 0]; 2]));
        let shifted = FilterBlock { future: Vector { x: v.x + 4, y: v.y }, ..unipred_b };
        assert!(shared_b_motion_differs(unipred_a, shifted, [[10, 0]; 2]));
    }
}
