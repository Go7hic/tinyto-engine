//! Quantized square AV1 intra transforms and their reconstructed references.

#[path = "quant_probability.rs"]
pub(super) mod probability;
mod read;
mod search;
mod transform;

use transform::plane_steps;

use std::num::NonZeroU8;
use std::sync::Arc;

use super::range::RangeWriter;
use super::rdoq;
use super::residual::{sign_context, CoefficientCdfs, Neighbor, DC_SIGN};
use super::segments::Segments;
use super::{
    angles, cfl, dct, qmatrix, Block, Coding, ColorFormat, Mode, PhotoBlockOptions,
    PhotoMatrixLevel, PhotoOptions, PhotoPredictionOptions, PhotoResidualOptions, Picture, Search,
    SourcePlanes, MIN_BLOCK,
};

const QMATRIX_WEIGHT_LIMIT: usize = 208;

/// Exact unsigned reciprocal multiplier for non-negative `i32` dividend.
/// For any `0 <= n <= i32::MAX` and `1 <= d <= 2^30`, `div(n) == n / d` exactly.
#[derive(Clone, Copy, Default)]
struct Recip {
    step: i32,
    mul: u64,
    shift: u32,
}

impl Recip {
    #[inline]
    const fn new(step: i32) -> Self {
        let d = step as u32;
        let shift = 32 + d.ilog2();
        let mul = ((1u64 << shift) + (d as u64) - 1) / (d as u64);
        Self { step, mul, shift }
    }

    #[inline(always)]
    fn div(self, n: i32) -> i32 {
        debug_assert!(n >= 0);
        (((n as u64) * self.mul) >> self.shift) as i32
    }
}

pub(super) enum PartitionOp {
    Split {
        x: usize,
        y: usize,
        side: usize,
    },
    Block {
        x: usize,
        y: usize,
        side: usize,
        segment: u8,
        quantized: QuantizedBlock,
    },
}

const fn diagonal_scan<const SIDE: usize, const COUNT: usize>() -> [usize; COUNT] {
    let mut order = [0; COUNT];
    let mut index = 0;
    let mut diagonal: usize = 0;
    while diagonal < 2 * SIDE - 1 {
        let first = diagonal.saturating_sub(SIDE - 1);
        let last = if diagonal < SIDE { diagonal } else { SIDE - 1 };
        let mut n = 0;
        while n <= last - first {
            let row = if diagonal & 1 == 0 {
                last - n
            } else {
                first + n
            };
            order[index] = row * SIDE + diagonal - row;
            index += 1;
            n += 1;
        }
        diagonal += 1;
    }
    order
}

#[derive(Clone, Copy)]
pub(in crate::encode) struct TransformCdfs<const EOB: usize, const EXTRA: usize> {
    pub(in crate::encode) skip: [[u16; 3]; 4],
    pub(in crate::encode) coefficients: CoefficientCdfs<EOB, EXTRA>,
}

struct Plane<const COUNT: usize> {
    coefficients: [i32; COUNT],
    end: usize,
    cost: i64,
}

struct Planes<const COUNT: usize> {
    values: [Plane<COUNT>; 3],
}

enum Transforms {
    Tx8(Planes<64>),
    Tx16(Planes<256>),
    Tx32(Box<Planes<1024>>),
}

pub(super) struct QuantizedBlock {
    pub(super) luma: Mode,
    luma_angle_delta: i8,
    pub(super) luma_tx_type: u8,
    pub(super) chroma: Mode,
    chroma_angle_delta: i8,
    pub(super) alphas: [i8; 2],
    ac: [i32; 3],
    transforms: Transforms,
}

impl QuantizedBlock {
    pub(super) fn coding(&self) -> Coding {
        Coding {
            luma: self.luma,
            luma_angle_delta: self.luma_angle_delta,
            chroma: self.chroma,
            chroma_angle_delta: self.chroma_angle_delta,
            skip: self.zero(),
            ..Coding::default()
        }
    }

    fn unified_cost(&self, base_ac_sq: i64) -> i64 {
        fn cost_of<const N: usize>(planes: &Planes<N>, ac: [i32; 3], base_ac_sq: i64) -> i64 {
            let mut total = 0i128;
            for p in 0..3 {
                let c = planes.values[p].cost;
                if c != 0 {
                    let ac_sq = i128::from(ac[p]) * i128::from(ac[p]);
                    total += (i128::from(c) * i128::from(base_ac_sq)) / ac_sq.max(1);
                }
            }
            total as i64
        }
        match &self.transforms {
            Transforms::Tx8(planes) => cost_of(planes, self.ac, base_ac_sq),
            Transforms::Tx16(planes) => cost_of(planes, self.ac, base_ac_sq),
            Transforms::Tx32(planes) => cost_of(planes, self.ac, base_ac_sq),
        }
    }

    pub(super) fn zero(&self) -> bool {
        fn zero<const COUNT: usize>(planes: &Planes<COUNT>) -> bool {
            planes.values.iter().all(|plane| plane.end == 0)
        }
        match &self.transforms {
            Transforms::Tx8(planes) => zero(planes),
            Transforms::Tx16(planes) => zero(planes),
            Transforms::Tx32(planes) => zero(planes),
        }
    }
}

struct References<const SIDE: usize> {
    top: [i32; SIDE],
    top_right: [i32; SIDE],
    left: [i32; SIDE],
    bottom_left: [i32; SIDE],
    corner: i32,
    dc: i32,
}

impl<const SIDE: usize> References<SIDE> {
    fn predict(&self, mode: Mode, i: usize) -> i32 {
        match mode {
            Mode::Dc => self.dc,
            Mode::Vertical => self.top[i % SIDE],
            Mode::Horizontal => self.left[i / SIDE],
            Mode::D45 => self.zone1(i, 64),
            Mode::D67 => self.zone1(i, 27),
            Mode::D135 => self.diagonal(i, 64, 64),
            Mode::D113 => self.diagonal(i, 27, 151),
            Mode::D157 => self.diagonal(i, 151, 27),
            Mode::D203 => self.zone3(i, 27),
            Mode::Smooth | Mode::SmoothVertical | Mode::SmoothHorizontal => {
                self.smooth(mode, i % SIDE, i / SIDE)
            }
            Mode::Paeth => {
                let top = self.top[i % SIDE];
                let left = self.left[i / SIDE];
                let prediction = top + left - self.corner;
                let left_error = (prediction - left).abs();
                let top_error = (prediction - top).abs();
                let corner_error = (prediction - self.corner).abs();
                if left_error <= top_error && left_error <= corner_error {
                    left
                } else if top_error <= corner_error {
                    top
                } else {
                    self.corner
                }
            }
        }
    }

    fn predict_angle(&self, i: usize, angle: u16, slope: [i32; 2]) -> i32 {
        if angle < 90 {
            self.zone1(i, slope[0])
        } else if angle < 180 {
            self.diagonal(i, slope[0], slope[1])
        } else {
            self.zone3(i, slope[1])
        }
    }

    // Zone 1 (angle < 90°): projects up-right into top + top_right.
    fn zone1(&self, i: usize, dx: i32) -> i32 {
        let x = (i % SIDE) as i32;
        let y = (i / SIDE) as i32;
        let idx = (y + 1) * dx;
        let base = (idx >> 6) + x;
        let weight = (idx >> 1) & 31;
        let max_base = (2 * SIDE - 1) as i32;
        let sample = |k: usize| {
            if k < SIDE {
                self.top[k]
            } else {
                self.top_right[k - SIDE]
            }
        };
        if base < max_base {
            let a = sample(base as usize);
            let b = sample((base + 1) as usize);
            a + (((b - a) * weight + 16) >> 5)
        } else {
            self.top_right[SIDE - 1]
        }
    }

    // Zone 3 (angle > 180°): projects down-left into left + bottom_left.
    fn zone3(&self, i: usize, dy: i32) -> i32 {
        let x = (i % SIDE) as i32;
        let y = (i / SIDE) as i32;
        let idx = (x + 1) * dy;
        let base = (idx >> 6) + y;
        let weight = (idx >> 1) & 31;
        let max_base = (2 * SIDE - 1) as i32;
        let sample = |k: usize| {
            if k < SIDE {
                self.left[k]
            } else {
                self.bottom_left[k - SIDE]
            }
        };
        if base < max_base {
            let a = sample(base as usize);
            let b = sample((base + 1) as usize);
            a + (((b - a) * weight + 16) >> 5)
        } else {
            self.bottom_left[SIDE - 1]
        }
    }

    // Zone 2 uses the above or left edge. The sequence disables edge upsampling.
    fn diagonal(&self, i: usize, dx: i32, dy: i32) -> i32 {
        let x = (i % SIDE) as i32;
        let y = (i / SIDE) as i32;
        let above = (x << 6) - (y + 1) * dx;
        let (edge, position) = if above >= -64 {
            (&self.top, above)
        } else {
            (&self.left, (y << 6) - (x + 1) * dy)
        };
        let base = position >> 6;
        let weight = (position >> 1) & 31;
        let first = if base < 0 {
            self.corner
        } else {
            edge[base as usize]
        };
        first + (((edge[(base + 1) as usize] - first) * weight + 16) >> 5)
    }

    fn smooth(&self, mode: Mode, x: usize, y: usize) -> i32 {
        // AV1 uses the same weights on both axes of a square transform.
        let weights: &[i32] = match SIDE {
            8 => &[255, 197, 146, 105, 73, 50, 37, 32],
            16 => &[
                255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
            ],
            32 => &[
                255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66,
                59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
            ],
            _ => unreachable!("unsupported smooth transform"),
        };
        let wx = weights[x];
        let wy = weights[y];
        let column = || wy * self.top[x] + (256 - wy) * self.left[SIDE - 1];
        let row = || wx * self.left[y] + (256 - wx) * self.top[SIDE - 1];
        match mode {
            Mode::SmoothVertical => (column() + 128) >> 8,
            Mode::SmoothHorizontal => (row() + 128) >> 8,
            _ => (column() + row() + 256) >> 9,
        }
    }
}

#[derive(Default, Copy, Clone)]
struct CoefficientContext {
    nonzero_above: bool,
    nonzero_left: bool,
    dc_sign: i32,
}

enum Pixels {
    Eight(Vec<[u8; 3]>),
    Ten(Vec<[u16; 3]>),
    /// 65×65 superblock-local reconstructed buffer (row 0 = top border, col 0 = left border).
    Local {
        buf: Box<[[i16; 3]; 65 * 65]>,
        sb_x: usize,
        sb_y: usize,
    },
}

impl Pixels {
    #[inline(always)]
    fn get_xy(&self, stride: usize, x: usize, y: usize, plane: usize) -> i32 {
        match self {
            Self::Eight(p) => i32::from(p[y * stride + x][plane]),
            Self::Ten(p) => i32::from(p[y * stride + x][plane]),
            Self::Local { buf, sb_x, sb_y } => {
                i32::from(buf[(y + 1 - *sb_y) * 65 + (x + 1 - *sb_x)][plane])
            }
        }
    }

    #[inline(always)]
    fn set_xy(&mut self, stride: usize, x: usize, y: usize, plane: usize, value: i32) {
        match self {
            Self::Eight(p) => p[y * stride + x][plane] = value as u8,
            Self::Ten(p) => p[y * stride + x][plane] = value as u16,
            Self::Local { buf, sb_x, sb_y } => {
                buf[(y + 1 - *sb_y) * 65 + (x + 1 - *sb_x)][plane] = value as i16;
            }
        }
    }
}

pub(super) struct QuantizedTile {
    stride: usize,
    mi_width: usize,
    mi_height: usize,
    pixels: Pixels,
    top_right_border: Option<[[i16; 3]; 32]>,
    source: Option<Arc<SourcePlanes>>,
    format: ColorFormat,
    center: i32,
    sample_max: i32,
    qindex: u8,
    base_q_ctx: usize,
    base_ac_sq: i64,
    use_rdoq: bool,
    sb_x: usize,
    sb_y: usize,
    sb_luma_ctx: [u8; 64],
    ac_table: &'static [i32; 256],
    dc_table: &'static [i32; 256],
    neighbors: Vec<[Neighbor; 3]>,
    dc: [i32; 3],
    ac: [i32; 3],
    dc_recip: [Recip; 3],
    ac_recip: [Recip; 3],
    ac_matrix_recip: Option<Box<[[Recip; QMATRIX_WEIGHT_LIMIT]; 3]>>,
    chroma_quantizers: super::ChromaQuantizers,
    chroma_spatial_rate: Option<NonZeroU8>,
    chroma_angle_rate: Option<NonZeroU8>,
    photo: Option<PhotoOptions>,
    diagonal_rate: i64,
    block_options: PhotoBlockOptions,
    residual: PhotoResidualOptions,
    prediction: PhotoPredictionOptions,
    matrix: [PhotoMatrixLevel; 2],
    alpha_coder: cfl::AlphaCoder,
    tx8: TransformCdfs<8, 5>,
    tx16: TransformCdfs<10, 7>,
    tx32: TransformCdfs<12, 9>,
    dc_sign: [[[u16; 3]; 3]; 2],
    intra_transform8: [[u16; 6]; 13],
    intra_transform16: [[u16; 6]; 13],
}

impl QuantizedTile {
    pub(super) fn new(
        width: usize,
        height: usize,
        qindex: u8,
        format: ColorFormat,
        search: Search,
    ) -> Self {
        let pixels = if format.ten_bit() {
            Pixels::Ten(vec![[0; 3]; width * height])
        } else {
            Pixels::Eight(vec![[0; 3]; width * height])
        };
        Self::new_inner(width, height, qindex, format, search, pixels, None, true)
    }

    pub(super) fn new_for_entropy(
        width: usize,
        height: usize,
        qindex: u8,
        format: ColorFormat,
        search: Search,
    ) -> Self {
        Self::new_inner(
            width,
            height,
            qindex,
            format,
            search,
            Pixels::Eight(Vec::new()),
            None,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_for_superblock(
        source: Arc<SourcePlanes>,
        width: usize,
        height: usize,
        _vis_width: usize,
        _vis_height: usize,
        qindex: u8,
        format: ColorFormat,
        search: Search,
        sb_x: usize,
        sb_y: usize,
        top: Option<&[[i16; 3]; 64]>,
        top_right: Option<&[[i16; 3]; 64]>,
        left: Option<&[[i16; 3]; 64]>,
        corner: Option<[i16; 3]>,
    ) -> Self {
        let mut buf = Box::new([[0i16; 3]; 65 * 65]);
        if let Some(c) = corner {
            buf[0] = c;
        }
        if let Some(t) = top {
            buf[1..65].copy_from_slice(t);
        }
        if let Some(l) = left {
            for (r, &px) in l.iter().enumerate() {
                buf[(r + 1) * 65] = px;
            }
        }
        let mut tile = Self::new_inner(
            width,
            height,
            qindex,
            format,
            search,
            Pixels::Local { buf, sb_x, sb_y },
            Some(source),
            false,
        );
        tile.mi_width = width;
        tile.mi_height = height;
        tile.top_right_border = top_right.map(|tr| *tr.first_chunk::<32>().unwrap());
        tile.sb_x = sb_x;
        tile.sb_y = sb_y;
        tile
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        width: usize,
        height: usize,
        qindex: u8,
        format: ColorFormat,
        search: Search,
        pixels: Pixels,
        source: Option<Arc<SourcePlanes>>,
        with_neighbors: bool,
    ) -> Self {
        let options = search.photo();
        let (block_options, residual, chroma_angle_rate) = match search {
            Search::Photo {
                blocks,
                residual,
                chroma_angle_rate,
                ..
            } => (blocks, residual, chroma_angle_rate),
            _ => (
                PhotoBlockOptions {
                    limit_to_16x16: false,
                    directional_chroma: false,
                },
                PhotoResidualOptions {
                    coefficient_level_strength: [0; 2],
                    large_solid_blocks: false,
                },
                None,
            ),
        };
        let chroma = search.chroma();
        let chroma_quantizers = search.chroma_quantizers(qindex);
        let context = match qindex {
            0..=20 => 0,
            21..=60 => 1,
            61..=120 => 2,
            _ => 3,
        };
        let (ac_table, dc_table, center) = if format.ten_bit() {
            (&probability::AC_STEP_10, &probability::DC_STEP_10, 512)
        } else {
            (&probability::AC_STEP, &probability::DC_STEP, 128)
        };
        let dc = plane_steps(dc_table, qindex, chroma_quantizers.dc);
        let ac = plane_steps(ac_table, qindex, chroma_quantizers.ac);
        let matrix = search.matrices();
        let needs_qmatrix =
            source.is_some() && (matrix[0] != PhotoMatrixLevel::Flat || matrix[1] != PhotoMatrixLevel::Flat);
        let mut tile = Self {
            stride: width,
            mi_width: width,
            mi_height: height,
            pixels,
            top_right_border: None,
            source,
            format,
            center,
            sample_max: center * 2 - 1,
            qindex,
            base_q_ctx: context,
            base_ac_sq: i64::from(ac[0]) * i64::from(ac[0]),
            use_rdoq: matches!(search, Search::Photo { .. }),
            sb_x: 0,
            sb_y: 0,
            sb_luma_ctx: [0; 64],
            ac_table,
            dc_table,
            neighbors: if with_neighbors {
                vec![[Neighbor::default(); 3]; width / MIN_BLOCK * (height / MIN_BLOCK)]
            } else {
                Vec::new()
            },
            dc,
            ac,
            dc_recip: dc.map(Recip::new),
            ac_recip: ac.map(Recip::new),
            ac_matrix_recip: needs_qmatrix
                .then(|| Box::new([[Recip::default(); QMATRIX_WEIGHT_LIMIT]; 3])),
            chroma_quantizers,
            chroma_spatial_rate: chroma.spatial_rate,
            chroma_angle_rate,
            photo: options.map(|options| options.coding.quantization),
            diagonal_rate: options
                .and_then(|options| options.diagonal_rate_cost)
                .map_or(0, |cost| i64::from(cost.get())),
            block_options,
            residual,
            prediction: chroma.prediction,
            matrix,
            alpha_coder: cfl::AlphaCoder::new(),
            tx8: probability::TX8[context],
            tx16: probability::TX16[context],
            tx32: probability::TX32[context],
            dc_sign: DC_SIGN,
            intra_transform8: super::probability::INTRA_TX_8,
            intra_transform16: super::probability::INTRA_TX_16,
        };
        tile.refresh_qmatrix_recips();
        tile
    }

    fn refresh_qmatrix_recips(&mut self) {
        let Some(table) = self.ac_matrix_recip.as_deref_mut() else {
            return;
        };
        if self.matrix[0] != PhotoMatrixLevel::Flat {
            let ac = self.ac[0];
            for w in 30..QMATRIX_WEIGHT_LIMIT {
                table[0][w] = Recip::new((ac * w as i32 + 16) >> 5);
            }
        }
        if !self.format.monochrome() && self.matrix[1] != PhotoMatrixLevel::Flat {
            let ac1 = self.ac[1];
            for w in 30..QMATRIX_WEIGHT_LIMIT {
                table[1][w] = Recip::new((ac1 * w as i32 + 16) >> 5);
            }
            if self.ac[2] == ac1 {
                table[2] = table[1];
            } else {
                let ac2 = self.ac[2];
                for w in 30..QMATRIX_WEIGHT_LIMIT {
                    table[2][w] = Recip::new((ac2 * w as i32 + 16) >> 5);
                }
            }
        }
    }

    pub(super) fn extract_borders(&self) -> ([[i16; 3]; 64], [[i16; 3]; 64]) {
        let Pixels::Local { buf, .. } = &self.pixels else {
            unreachable!("extract_borders requires Local pixel buffer");
        };
        let mut bottom = [[0i16; 3]; 64];
        bottom.copy_from_slice(&buf[64 * 65 + 1..64 * 65 + 65]);
        let right = std::array::from_fn(|r| buf[(r + 1) * 65 + 64]);
        (bottom, right)
    }

    pub(super) fn extract_sb_pixels(&self, dst: &mut [[u16; 3]], stride: usize, sb_x: usize, sb_y: usize, coded_width: usize, coded_height: usize) {
        let Pixels::Local { buf, .. } = &self.pixels else {
            unreachable!("extract_sb_pixels requires Local pixel buffer");
        };
        let rows = 64.min(coded_height - sb_y);
        let cols = 64.min(coded_width - sb_x);
        for r in 0..rows {
            let src_row = &buf[(r + 1) * 65 + 1..(r + 1) * 65 + 1 + cols];
            let dst_row = &mut dst[(sb_y + r) * stride + sb_x..(sb_y + r) * stride + sb_x + cols];
            for (d, s) in dst_row.iter_mut().zip(src_row) {
                *d = [s[0] as u16, s[1] as u16, s[2] as u16];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn analyze_partition(
        &mut self,
        picture: Picture<'_>,
        x: usize,
        y: usize,
        side: usize,
        coded_width: usize,
        coded_height: usize,
        rd_partition: bool,
        segments: Option<&Segments>,
        ops: &mut Vec<PartitionOp>,
    ) {
        if x >= picture.width || y >= picture.height {
            return;
        }
        let half = side / 2;
        let has_rows = y + half < coded_height;
        let has_cols = x + half < coded_width;
        let block = Block::new(picture, x, y, side, side);
        let may_keep =
            has_rows && has_cols && x + side <= coded_width && y + side <= coded_height;
        let segment = if let Some(segments) = segments {
            let segment = segments.choose(&block);
            self.set_qindex(segments.qindex(segment));
            segment
        } else {
            0
        };
        if may_keep && rd_partition && side == 32 && block.width == 32 && block.height == 32 && !self.block_options.limit_to_16x16 {
            self.compare_split_32(&block, segment, segments, ops);
            return;
        }
        if may_keep && rd_partition && side == 16 && block.width == 16 && block.height == 16 {
            let _ = self.compare_split_16(&block, segment, segments, ops);
            return;
        }
        if may_keep && self.should_keep(&block) {
            let quantized = self.prepare(&block);
            ops.push(PartitionOp::Block {
                x,
                y,
                side,
                segment,
                quantized,
            });
            return;
        }

        debug_assert!(side > MIN_BLOCK);
        ops.push(PartitionOp::Split { x, y, side });
        self.analyze_partition(
            picture,
            x,
            y,
            half,
            coded_width,
            coded_height,
            rd_partition,
            segments,
            ops,
        );
        self.analyze_partition(
            picture,
            x + half,
            y,
            half,
            coded_width,
            coded_height,
            rd_partition,
            segments,
            ops,
        );
        self.analyze_partition(
            picture,
            x,
            y + half,
            half,
            coded_width,
            coded_height,
            rd_partition,
            segments,
            ops,
        );
        self.analyze_partition(
            picture,
            x + half,
            y + half,
            half,
            coded_width,
            coded_height,
            rd_partition,
            segments,
            ops,
        );
    }

    pub(super) fn set_qindex(&mut self, index: u8) {
        if self.qindex == index {
            return;
        }
        self.qindex = index;
        self.dc = plane_steps(self.dc_table, index, self.chroma_quantizers.dc);
        self.ac = plane_steps(self.ac_table, index, self.chroma_quantizers.ac);
        self.dc_recip = self.dc.map(Recip::new);
        self.ac_recip = self.ac.map(Recip::new);
        self.refresh_qmatrix_recips();
    }

    pub(super) fn set_qindex_force(&mut self, index: u8) {
        self.qindex = index;
        self.dc = plane_steps(self.dc_table, index, self.chroma_quantizers.dc);
        self.ac = plane_steps(self.ac_table, index, self.chroma_quantizers.ac);
        self.dc_recip = self.dc.map(Recip::new);
        self.ac_recip = self.ac.map(Recip::new);
        self.refresh_qmatrix_recips();
    }

    pub(super) fn should_keep(&self, block: &Block<'_>) -> bool {
        match block.block_width {
            MIN_BLOCK => return true,
            16 => {}
            32 if !self.block_options.limit_to_16x16 => {}
            32 if self.residual.large_solid_blocks && block.width == 32 && block.height == 32 => {
                return self.within_color_span(block);
            }
            _ => return false,
        }

        // Curvature on the green channel finds edges and fine detail without
        // penalizing smooth slopes. Large transforms favor those smooth areas.
        let mut curvature = 0i32;
        let mut count = 0i32;
        if let Some(source) = &self.source {
            let stride = source.green.stride;
            let data = &source.green.data;
            for j in (1..block.height - 1).step_by(2) {
                let y = block.y + j;
                let r_cur = y * stride;
                let r_up = (y - 1) * stride;
                let r_dn = (y + 1) * stride;
                for i in (1..block.width - 1).step_by(2) {
                    let x = block.x + i;
                    let center = 2 * i32::from(data[r_cur + x]);
                    curvature += (center
                        - i32::from(data[r_cur + x - 1])
                        - i32::from(data[r_cur + x + 1]))
                    .abs()
                        + (center - i32::from(data[r_up + x]) - i32::from(data[r_dn + x])).abs();
                    count += 1;
                }
            }
        } else {
            let green = |x, y| i32::from(block.picture.gbr(x, y)[0]);
            for j in (1..block.height - 1).step_by(2) {
                let y = block.y + j;
                for i in (1..block.width - 1).step_by(2) {
                    let x = block.x + i;
                    let center = 2 * green(x, y);
                    curvature += (center - green(x - 1, y) - green(x + 1, y)).abs()
                        + (center - green(x, y - 1) - green(x, y + 1)).abs();
                    count += 1;
                }
            }
        }
        let threshold = (probability::AC_STEP[self.qindex as usize]
            / (block.block_width as i32 / 2))
            .clamp(4, 24);
        let fine = self.photo.is_some_and(|options| options.fine_partitions);
        curvature * (1 + i32::from(fine)) <= threshold * count
    }

    fn within_color_span(&self, block: &Block<'_>) -> bool {
        let color = block.picture.gbr(block.x, block.y);
        let rows = block.y..block.y + block.height;
        let cols = block.x..block.x + block.width;
        if self.prediction.max_color_span == 0 {
            return rows
                .into_iter()
                .all(|y| cols.clone().all(|x| block.picture.gbr(x, y) == color));
        }

        let mut min = color;
        let mut max = color;
        for y in rows {
            for x in cols.clone() {
                let sample = block.picture.gbr(x, y);
                for plane in 0..3 {
                    min[plane] = min[plane].min(sample[plane]);
                    max[plane] = max[plane].max(sample[plane]);
                }
                if (0..3).any(|plane| max[plane] - min[plane] > self.prediction.max_color_span) {
                    return false;
                }
            }
        }
        true
    }

    fn compare_split_16(
        &mut self,
        block: &Block<'_>,
        parent_segment: u8,
        segments: Option<&Segments>,
        ops: &mut Vec<PartitionOp>,
    ) -> i64 {
        const HALF: usize = 8;
        const SIDE: usize = 16;
        debug_assert_eq!(block.block_width, SIDE);
        if let Some(segments) = segments {
            self.set_qindex(segments.qindex(parent_segment));
        }
        let samples = self.block_samples::<SIDE, 256>(block);
        let saved_ctx = self.sb_luma_ctx;
        let parent = self.prepare_square::<SIDE, 256>(block, &samples, Transforms::Tx16);
        let parent_cost = parent.unified_cost(self.base_ac_sq);
        let base_lambda = (self.base_ac_sq * 11) / 100;
        let signal = 5 * base_lambda;
        let mut remaining = parent_cost - signal;
        if remaining <= 0 {
            ops.push(PartitionOp::Block {
                x: block.x,
                y: block.y,
                side: SIDE,
                segment: parent_segment,
                quantized: parent,
            });
            return parent_cost;
        }

        let parent_ctx = self.sb_luma_ctx;
        self.sb_luma_ctx = saved_ctx;
        let stride = self.stride;
        let reconstructed: [[i32; 3]; SIDE * SIDE] = std::array::from_fn(|i| {
            let px = block.x + i % SIDE;
            let py = block.y + i / SIDE;
            std::array::from_fn(|p| self.pixels.get_xy(stride, px, py, p))
        });
        let mut children: [Option<(u8, QuantizedBlock)>; 4] = [const { None }; 4];
        let mut child_total = signal;
        for (i, child) in children.iter_mut().enumerate() {
            let x = (i % 2) * HALF;
            let y = (i / 2) * HALF;
            let child_block = Block::new(block.picture, block.x + x, block.y + y, HALF, HALF);
            let child_seg = if let Some(segments) = segments {
                let s = segments.choose(&child_block);
                self.set_qindex(segments.qindex(s));
                s
            } else {
                0
            };
            let child_samples =
                std::array::from_fn(|j| samples[(y + j / HALF) * SIDE + x + j % HALF]);
            let candidate =
                self.prepare_square::<HALF, 64>(&child_block, &child_samples, Transforms::Tx8);
            let c_cost = candidate.unified_cost(self.base_ac_sq);
            child_total += c_cost;
            remaining -= c_cost;
            if remaining <= 0 {
                for (i, rgb) in reconstructed.into_iter().enumerate() {
                    let px = block.x + i % SIDE;
                    let py = block.y + i / SIDE;
                    for (p, value) in rgb.into_iter().enumerate() {
                        self.pixels.set_xy(stride, px, py, p, value);
                    }
                }
                self.sb_luma_ctx = parent_ctx;
                ops.push(PartitionOp::Block {
                    x: block.x,
                    y: block.y,
                    side: SIDE,
                    segment: parent_segment,
                    quantized: parent,
                });
                return parent_cost;
            }
            *child = Some((child_seg, candidate));
        }
        ops.push(PartitionOp::Split {
            x: block.x,
            y: block.y,
            side: SIDE,
        });
        for (i, item) in children.into_iter().enumerate() {
            let (child_seg, part) = item.unwrap();
            ops.push(PartitionOp::Block {
                x: block.x + (i % 2) * HALF,
                y: block.y + (i / 2) * HALF,
                side: HALF,
                segment: child_seg,
                quantized: part,
            });
        }
        child_total
    }

    fn compare_split_32(
        &mut self,
        block: &Block<'_>,
        parent_segment: u8,
        segments: Option<&Segments>,
        ops: &mut Vec<PartitionOp>,
    ) {
        const HALF: usize = 16;
        const SIDE: usize = 32;
        debug_assert_eq!(block.block_width, SIDE);
        if let Some(segments) = segments {
            self.set_qindex(segments.qindex(parent_segment));
        }
        let samples = self.block_samples::<SIDE, 1024>(block);
        let saved_ctx = self.sb_luma_ctx;
        let parent = self.prepare_square::<SIDE, 1024>(block, &samples, |planes| {
            Transforms::Tx32(Box::new(planes))
        });
        let parent_cost = parent.unified_cost(self.base_ac_sq);
        let base_lambda = (self.base_ac_sq * 11) / 100;
        let signal = 6 * base_lambda;
        if parent_cost <= signal {
            ops.push(PartitionOp::Block {
                x: block.x,
                y: block.y,
                side: SIDE,
                segment: parent_segment,
                quantized: parent,
            });
            return;
        }

        let parent_ctx = self.sb_luma_ctx;
        self.sb_luma_ctx = saved_ctx;
        let stride = self.stride;
        let reconstructed: Vec<[i32; 3]> = (0..SIDE * SIDE)
            .map(|i| {
                let px = block.x + i % SIDE;
                let py = block.y + i / SIDE;
                std::array::from_fn(|p| self.pixels.get_xy(stride, px, py, p))
            })
            .collect();
        let mut sub_ops = Vec::with_capacity(21);
        sub_ops.push(PartitionOp::Split {
            x: block.x,
            y: block.y,
            side: SIDE,
        });
        let mut remaining = parent_cost - signal;
        for i in 0..4 {
            let cx = block.x + (i % 2) * HALF;
            let cy = block.y + (i / 2) * HALF;
            let child_block = Block::new(block.picture, cx, cy, HALF, HALF);
            let child_seg = if let Some(segments) = segments {
                segments.choose(&child_block)
            } else {
                0
            };
            let c_cost = self.compare_split_16(&child_block, child_seg, segments, &mut sub_ops);
            remaining -= c_cost;
            if remaining <= 0 {
                for (j, rgb) in reconstructed.into_iter().enumerate() {
                    let px = block.x + j % SIDE;
                    let py = block.y + j / SIDE;
                    for (p, value) in rgb.into_iter().enumerate() {
                        self.pixels.set_xy(stride, px, py, p, value);
                    }
                }
                self.sb_luma_ctx = parent_ctx;
                ops.push(PartitionOp::Block {
                    x: block.x,
                    y: block.y,
                    side: SIDE,
                    segment: parent_segment,
                    quantized: parent,
                });
                return;
            }
        }
        ops.extend(sub_ops);
    }

}


#[derive(Clone, Copy)]
enum SpatialChroma {
    Base(Mode),
    Refined(angles::IntraAngle),
}

fn chroma_shortlist<const SIDE: usize, const COUNT: usize>(
    pixels: &[[i32; 3]; COUNT],
    references: &[References<SIDE>; 3],
    available: [(Mode, bool); 3],
    refine_angles: bool,
) -> [Option<SpatialChroma>; 2] {
    let interior = available[2].1;
    let candidates = [
        available[0],
        available[1],
        available[2],
        (Mode::D45, available[0].1),
        (Mode::D67, available[0].1),
        (Mode::D203, available[1].1),
        (Mode::Smooth, interior),
        (Mode::SmoothVertical, interior),
        (Mode::SmoothHorizontal, interior),
        (Mode::D135, interior),
        (Mode::D113, interior),
        (Mode::D157, interior),
    ];
    let positions = const { angles::sample_positions::<SIDE>() };
    let mut choices = [None; 2];
    let mut best = [i32::MAX; 2];
    for (mode, valid) in candidates {
        if !valid {
            continue;
        }
        let squared_error = |positions: &[usize]| {
            positions
                .iter()
                .map(|&i| {
                    let u = pixels[i][1] - references[1].predict(mode, i);
                    let v = pixels[i][2] - references[2].predict(mode, i);
                    u * u + v * v
                })
                .sum::<i32>()
        };
        let partial = squared_error(&positions[..8]);
        if partial >= best[1] {
            continue;
        }
        let error = partial + squared_error(&positions[8..]);
        if error < best[0] {
            best = [error, best[0]];
            choices = [Some(SpatialChroma::Base(mode)), choices[0]];
        } else if error < best[1] {
            best[1] = error;
            choices[1] = Some(SpatialChroma::Base(mode));
        }
    }
    if interior && refine_angles {
        for (angle, error) in angles::chroma_shortlist(
            pixels,
            [&references[1].top, &references[2].top],
            [&references[1].top_right, &references[2].top_right],
            [&references[1].left, &references[2].left],
            [&references[1].bottom_left, &references[2].bottom_left],
            [references[1].corner, references[2].corner],
            best[1],
        )
        .into_iter()
        .flatten()
        {
            if error < best[0] {
                best = [error, best[0]];
                choices = [Some(SpatialChroma::Refined(angle)), choices[0]];
            } else if error < best[1] {
                best[1] = error;
                choices[1] = Some(SpatialChroma::Refined(angle));
            }
        }
    }
    choices
}

fn coefficient_rate_weight(ac_step: i32) -> i64 {
    i64::from(ac_step).pow(2) / 8
}

fn tx_type_axes(tx_type: u8) -> [bool; 2] {
    // AV1 TX_SET_INTRA_2: 1 = DCT_DCT, 2 = ADST_ADST, 3 = ADST_DCT (vert ADST), 4 = DCT_ADST (horiz ADST).
    // First flag is horizontal ADST, second flag is vertical ADST.
    match tx_type {
        2 => [true, true],
        3 => [false, true],
        4 => [true, false],
        _ => [false, false],
    }
}

fn chroma_adst(mode: Mode) -> [bool; 2] {
    // The first flag is the horizontal transform, applied to each row.
    match mode {
        Mode::Vertical | Mode::D113 | Mode::D67 | Mode::SmoothVertical => [false, true],
        Mode::Horizontal | Mode::D157 | Mode::D203 | Mode::SmoothHorizontal => [true, false],
        Mode::Paeth | Mode::D135 | Mode::Smooth => [true, true],
        _ => [false; 2],
    }
}

impl<const EOB: usize, const EXTRA: usize> TransformCdfs<EOB, EXTRA> {
    fn write<const SIDE: usize, const COUNT: usize, const PADDED: usize>(
        &mut self,
        writer: &mut RangeWriter,
        planes: &Planes<COUNT>,
        contexts: [CoefficientContext; 3],
        dc_sign: &mut [[[u16; 3]; 3]; 2],
        mut intra_transform: Option<&mut [u16; 6]>,
        luma_tx_type: u8,
        mono: bool,
    ) -> [Neighbor; 3] {
        let scan = const { diagonal_scan::<SIDE, COUNT>() };
        let mut state = [Neighbor::default(); 3];
        let count = if mono { 1 } else { 3 };
        for (i, (plane, ctx)) in planes.values[..count].iter().zip(contexts).enumerate() {
            let ptype = usize::from(i != 0);
            let skip_ctx = if ptype == 0 {
                0
            } else {
                1 + usize::from(ctx.nonzero_above) + usize::from(ctx.nonzero_left)
            };
            writer.symbol(usize::from(plane.end == 0), &mut self.skip[skip_ctx]);
            if plane.end == 0 {
                continue;
            }
            if i == 0 {
                if let Some(cdf) = intra_transform.take() {
                    writer.symbol(usize::from(luma_tx_type), cdf);
                }
            }
            state[i] = self.coefficients.write::<SIDE, COUNT, PADDED>(
                writer,
                &plane.coefficients,
                &scan[..plane.end],
                &mut dc_sign[ptype][sign_context(ctx.dc_sign)],
                ptype,
            );
        }
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_division_is_exact_for_all_av1_steps() {
        for &table in &[
            &probability::DC_STEP,
            &probability::AC_STEP,
            &probability::DC_STEP_10,
            &probability::AC_STEP_10,
        ] {
            for &base in table {
                for weight in [1i32, 30, 32, 64, 128, 199] {
                    let step = if weight == 1 {
                        base
                    } else {
                        (base * weight + 16) >> 5
                    };
                    let recip = Recip::new(step);
                    for n in [
                        0,
                        1,
                        step - 1,
                        step,
                        step + 1,
                        2 * step - 1,
                        2 * step,
                        65_535,
                        1_000_000,
                        10_000_000,
                        i32::MAX / 2,
                        i32::MAX,
                    ] {
                        assert_eq!(recip.div(n), n / step, "n={n} step={step}");
                    }
                }
            }
        }
    }

    #[test]
    fn dc_only_quantization_matches_generic_at_ac_zero_limit() {
        fn check<const SIDE: usize, const COUNT: usize>(tile: &QuantizedTile, plane: usize) {
            let scale = if SIDE == 32 { 2 } else { 1 };
            let step = tile.ac[plane];
            let limit = (step - step / 2 - 1) / scale;
            let prediction = 421;
            let mut source: [i32; COUNT] =
                std::array::from_fn(|i| if i % 2 == 0 { -limit } else { limit });
            for residual in [-1577, -1, 0, 1, 1613] {
                source[0] = prediction + residual;
                let dc = tile
                    .quantize_dc_only::<SIDE, COUNT>(&source, prediction, plane)
                    .unwrap();
                let generic = tile.quantize::<SIDE, COUNT>(
                    |i| source[i] - if i == 0 { prediction } else { 0 },
                    plane,
                    0,
                    None,
                );
                assert_eq!(dc.coefficients, generic.coefficients);
                assert_eq!(dc.end, generic.end);
                assert_eq!(dc.cost, generic.cost);
            }
            source[1] = limit + 1;
            assert!(tile
                .quantize_dc_only::<SIDE, COUNT>(&source, prediction, plane)
                .is_none());
        }

        for format in [ColorFormat::Yuv444, ColorFormat::Bt601Ten] {
            for qindex in [1, 120, 121, 255] {
                let mut tile = QuantizedTile::new(32, 32, qindex, format, Search::Baseline);
                tile.photo = Some(PhotoOptions {
                    adaptive_quantization: 0,
                    coefficient_pruning: 80,
                    fine_partitions: false,
                });
                for plane in 0..3 {
                    check::<8, 64>(&tile, plane);
                    check::<16, 256>(&tile, plane);
                    check::<32, 1024>(&tile, plane);
                }
            }
        }
    }
}
