//! Quantized square AV1 intra transforms and their reconstructed references.

#[path = "quant_probability.rs"]
pub(super) mod probability;
mod read;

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

    pub(super) fn prepare(&mut self, block: &Block<'_>) -> QuantizedBlock {
        match block.block_width {
            8 => self.prepare_square::<8, 64>(
                block,
                &self.block_samples::<8, 64>(block),
                Transforms::Tx8,
            ),
            16 => self.prepare_square::<16, 256>(
                block,
                &self.block_samples::<16, 256>(block),
                Transforms::Tx16,
            ),
            32 => self.prepare_square::<32, 1024>(
                block,
                &self.block_samples::<32, 1024>(block),
                |planes| Transforms::Tx32(Box::new(planes)),
            ),
            _ => unreachable!("only supported transform sizes are kept"),
        }
    }

    fn block_samples<const SIDE: usize, const COUNT: usize>(
        &self,
        block: &Block<'_>,
    ) -> [[i32; 3]; COUNT] {
        if let Some(source) = &self.source {
            let stride = source.coded_width;
            let mut out = [[0i32; 3]; COUNT];
            if source.mono {
                for dy in 0..SIDE {
                    let row_start = (block.y + dy) * stride + block.x;
                    let y_row = &source.y[row_start..row_start + SIDE];
                    let dst = &mut out[dy * SIDE..dy * SIDE + SIDE];
                    for dx in 0..SIDE {
                        dst[dx] = [i32::from(y_row[dx]), 128, 128];
                    }
                }
            } else {
                for dy in 0..SIDE {
                    let row_start = (block.y + dy) * stride + block.x;
                    let y_row = &source.y[row_start..row_start + SIDE];
                    let u_row = &source.u[row_start..row_start + SIDE];
                    let v_row = &source.v[row_start..row_start + SIDE];
                    let dst = &mut out[dy * SIDE..dy * SIDE + SIDE];
                    for dx in 0..SIDE {
                        dst[dx] = [
                            i32::from(y_row[dx]),
                            i32::from(u_row[dx]),
                            i32::from(v_row[dx]),
                        ];
                    }
                }
            }
            return out;
        }
        std::array::from_fn(|i| {
            self.format
                .yuv(block.picture.gbr(block.x + i % SIDE, block.y + i / SIDE))
        })
    }

    fn prepare_square<const SIDE: usize, const COUNT: usize>(
        &mut self,
        block: &Block<'_>,
        pixels: &[[i32; 3]; COUNT],
        transforms: impl FnOnce(Planes<COUNT>) -> Transforms,
    ) -> QuantizedBlock {
        let ((luma, luma_angle_delta, luma_tx_type), (chroma, chroma_angle_delta), alphas, planes) =
            self.prepare_planes::<SIDE, COUNT>(block, pixels);
        QuantizedBlock {
            luma,
            luma_angle_delta,
            luma_tx_type,
            chroma,
            chroma_angle_delta,
            alphas,
            ac: self.ac,
            transforms: transforms(planes),
        }
    }

    fn prepare_planes<const SIDE: usize, const COUNT: usize>(
        &mut self,
        block: &Block<'_>,
        pixels: &[[i32; 3]; COUNT],
    ) -> ((Mode, i8, u8), (Mode, i8), [i8; 2], Planes<COUNT>) {
        if self.format.monochrome() {
            let reference: References<SIDE> = self.references(0, block.x, block.y);
            let source: [i32; COUNT] = dct::forward::<SIDE, COUNT>(
                pixels.map(|pixel| pixel[0] - self.center),
                self.format.ten_bit(),
            );
            let weights = self.matrix_weights::<SIDE>(0);
            let candidate = |mode| self.transform(&source, &reference, mode, 0, weights);
            let mut luma = Mode::Dc;
            let mut selected_y = candidate(luma);
            let luma_rate = coefficient_rate_weight(self.ac[0]);
            let luma_mode_cost = 4 * luma_rate;
            for (mode, available) in [
                (Mode::Vertical, block.y > 0),
                (Mode::Horizontal, block.x > 0),
            ] {
                if available && selected_y.cost > luma_mode_cost {
                    let y = candidate(mode);
                    if y.cost < selected_y.cost {
                        selected_y = y;
                        luma = mode;
                    }
                }
            }
            let complete = block.width == SIDE && block.height == SIDE;
            if self.photo.is_some() && complete && block.x != 0 && block.y != 0 {
                if selected_y.cost > luma_mode_cost {
                    let smoothed = candidate(Mode::Smooth);
                    if smoothed.cost < selected_y.cost {
                        luma = Mode::Smooth;
                        selected_y = smoothed;
                    }
                }
                if self.diagonal_rate > 0 && selected_y.end != 0 {
                    let diagonal_mode_cost = self.diagonal_rate * luma_rate;
                    for mode in [Mode::D135, Mode::D113, Mode::D157] {
                        if selected_y.cost <= diagonal_mode_cost {
                            break;
                        }
                        let diagonal = candidate(mode);
                        if diagonal.cost < selected_y.cost {
                            luma = mode;
                            selected_y = diagonal;
                        }
                    }
                }
            }
            let mut refined_angle = None;
            if let Some(rate) = self.prediction.luma_angle_rate {
                let angle_rate = i64::from(rate.get());
                let minimum_rate = angle_rate + self.diagonal_rate.min(4);
                if complete
                    && block.x != 0
                    && block.y != 0
                    && selected_y.end != 0
                    && selected_y.cost > minimum_rate * luma_rate
                {
                    let shortlist = angles::luma_shortlist(
                        pixels,
                        &reference.top,
                        &reference.top_right,
                        &reference.left,
                        &reference.bottom_left,
                        reference.corner,
                    );
                    for angle in shortlist {
                        let pred_rate = if matches!(angle.mode, Mode::Horizontal | Mode::Vertical) {
                            4
                        } else {
                            self.diagonal_rate
                        };
                        let cost = pred_rate + angle_rate;
                        if selected_y.cost <= luma_rate * cost {
                            continue;
                        }
                        let prediction = dct::forward::<SIDE, COUNT>(
                            std::array::from_fn(|i| {
                                reference.predict_angle(i, angle.angle, angle.slope) - self.center
                            }),
                            self.format.ten_bit(),
                        );
                        let candidate = self.quantize::<SIDE, COUNT>(
                            |i| source[i] - prediction[i],
                            0,
                            cost,
                            weights,
                        );
                        if candidate.cost < selected_y.cost {
                            luma = angle.mode;
                            selected_y = candidate;
                            refined_angle = Some(angle);
                        }
                    }
                }
            }
            let luma_tx_type = self.refine_luma_tx_type::<SIDE, COUNT>(
                pixels,
                &reference,
                luma,
                refined_angle,
                &mut selected_y,
                weights,
            );
            self.reconstruct::<SIDE, COUNT>(0, block, &selected_y, luma, luma_tx_type, |i| {
                if let Some(angle) = refined_angle {
                    reference.predict_angle(i, angle.angle, angle.slope)
                } else {
                    reference.predict(luma, i)
                }
            });
            let empty_u = Plane {
                coefficients: [0; COUNT],
                end: 0,
                cost: 0,
            };
            let empty_v = Plane {
                coefficients: [0; COUNT],
                end: 0,
                cost: 0,
            };
            return (
                (luma, refined_angle.map_or(0, |angle| angle.delta), luma_tx_type),
                (Mode::Dc, 0),
                [0; 2],
                Planes {
                    values: [selected_y, empty_u, empty_v],
                },
            );
        }

        if self.use_rdoq {
            return self.prepare_planes_rdoq::<SIDE, COUNT>(block, pixels);
        }

        let references: [References<SIDE>; 3] =
            std::array::from_fn(|plane| self.references(plane, block.x, block.y));
        let source: [[i32; COUNT]; 3] = std::array::from_fn(|plane| {
            dct::forward::<SIDE, COUNT>(
                pixels.map(|pixel| pixel[plane] - self.center),
                self.format.ten_bit(),
            )
        });
        let weights = |plane| self.matrix_weights::<SIDE>(plane);
        let candidate = |plane: usize, mode| {
            self.transform(
                &source[plane],
                &references[plane],
                mode,
                plane,
                weights(plane),
            )
        };

        let mut luma = Mode::Dc;
        let mut chroma = Mode::Dc;
        let mut chroma_angle = None;
        let mut selected_y = candidate(0, luma);
        let mut selected_u = candidate(1, chroma);
        let mut selected_v = candidate(2, chroma);
        // Signaling costs bound each candidate before its residual is transformed.
        let [luma_rate, u_rate, v_rate] = self.ac.map(coefficient_rate_weight);
        let chroma_rate = u_rate + v_rate;
        let luma_mode_cost = 4 * luma_rate;
        let chroma_mode_cost = 4 * chroma_rate;
        for (mode, available) in [
            (Mode::Vertical, block.y > 0),
            (Mode::Horizontal, block.x > 0),
        ] {
            if !available {
                continue;
            }
            if selected_y.cost > luma_mode_cost {
                let y = candidate(0, mode);
                if y.cost < selected_y.cost {
                    selected_y = y;
                    luma = mode;
                }
            }
            // Directional UV at smaller sizes implies an ADST in the decoder.
            if SIDE == 32 && selected_u.cost + selected_v.cost > chroma_mode_cost {
                let u = candidate(1, mode);
                let v = candidate(2, mode);
                if u.cost + v.cost < selected_u.cost + selected_v.cost {
                    selected_u = u;
                    selected_v = v;
                    chroma = mode;
                }
            }
        }
        let complete = block.width == SIDE && block.height == SIDE;
        if self.block_options.directional_chroma
            && SIDE <= 16
            && complete
            && (selected_u.end != 0 || selected_v.end != 0)
        {
            let available = [
                (Mode::Vertical, block.y > 0),
                (Mode::Horizontal, block.x > 0),
                (Mode::Paeth, block.x > 0 && block.y > 0),
            ];
            let rate = self
                .chroma_spatial_rate
                .map_or(4, |rate| i64::from(rate.get()));
            let mode_cost = rate * chroma_rate;
            if selected_u.cost + selected_v.cost > mode_cost {
                let angle_rate = self.chroma_angle_rate.map_or(0, |n| i64::from(n.get()));
                let mut compare = |choice: SpatialChroma| {
                    let (mode, angle, rate) = match choice {
                        SpatialChroma::Base(mode) => (mode, None, rate),
                        SpatialChroma::Refined(angle) => {
                            (angle.mode, Some(angle), rate + angle_rate)
                        }
                    };
                    if selected_u.cost + selected_v.cost <= rate * chroma_rate {
                        return;
                    }
                    let evaluate = |plane: usize| {
                        let reference = &references[plane];
                        let samples = if let Some(angle) = angle {
                            std::array::from_fn(|i| {
                                pixels[i][plane]
                                    - reference.predict_angle(i, angle.angle, angle.slope)
                            })
                        } else {
                            std::array::from_fn(|i| pixels[i][plane] - reference.predict(mode, i))
                        };
                        let coefficients =
                            dct::forward_mixed::<SIDE, COUNT>(samples, chroma_adst(mode));
                        self.quantize::<SIDE, COUNT>(
                            |i| coefficients[i],
                            plane,
                            rate,
                            weights(plane),
                        )
                    };
                    let (u, v) = (evaluate(1), evaluate(2));
                    if u.cost + v.cost < selected_u.cost + selected_v.cost {
                        chroma = mode;
                        chroma_angle = angle;
                        selected_u = u;
                        selected_v = v;
                    }
                };
                if self.chroma_spatial_rate.is_some() {
                    for choice in chroma_shortlist(
                        pixels,
                        &references,
                        available,
                        self.chroma_angle_rate.is_some(),
                    )
                    .into_iter()
                    .flatten()
                    {
                        compare(choice);
                    }
                } else {
                    for (mode, valid) in available {
                        if valid {
                            compare(SpatialChroma::Base(mode));
                        }
                    }
                }
            }
        }
        if self.photo.is_some() && complete && block.x != 0 && block.y != 0 {
            if selected_y.cost > luma_mode_cost {
                let smoothed = candidate(0, Mode::Smooth);
                if smoothed.cost < selected_y.cost {
                    luma = Mode::Smooth;
                    selected_y = smoothed;
                }
            }
            if self.diagonal_rate > 0 && selected_y.end != 0 {
                let diagonal_mode_cost = self.diagonal_rate * luma_rate;
                for mode in [Mode::D135, Mode::D113, Mode::D157] {
                    if selected_y.cost <= diagonal_mode_cost {
                        break;
                    }
                    let diagonal = candidate(0, mode);
                    if diagonal.cost < selected_y.cost {
                        luma = mode;
                        selected_y = diagonal;
                    }
                }
            }
        }

        let mut refined_angle = None;
        if let Some(rate) = self.prediction.luma_angle_rate {
            let angle_rate = i64::from(rate.get());
            let minimum_rate = angle_rate + self.diagonal_rate.min(4);
            if complete
                && block.x != 0
                && block.y != 0
                && selected_y.end != 0
                && selected_y.cost > minimum_rate * luma_rate
            {
                let edge = &references[0];
                let shortlist = angles::luma_shortlist(
                    pixels,
                    &edge.top,
                    &edge.top_right,
                    &edge.left,
                    &edge.bottom_left,
                    edge.corner,
                );
                for angle in shortlist {
                    let pred_rate = if matches!(angle.mode, Mode::Horizontal | Mode::Vertical) {
                        4
                    } else {
                        self.diagonal_rate
                    };
                    let cost = pred_rate + angle_rate;
                    if selected_y.cost <= luma_rate * cost {
                        continue;
                    }
                    let prediction = dct::forward::<SIDE, COUNT>(
                        std::array::from_fn(|i| {
                            edge.predict_angle(i, angle.angle, angle.slope) - self.center
                        }),
                        self.format.ten_bit(),
                    );
                    let candidate = self.quantize::<SIDE, COUNT>(
                        |i| source[0][i] - prediction[i],
                        0,
                        cost,
                        weights(0),
                    );
                    if candidate.cost < selected_y.cost {
                        luma = angle.mode;
                        selected_y = candidate;
                        refined_angle = Some(angle);
                    }
                }
            }
        }
        let luma_tx_type = self.refine_luma_tx_type::<SIDE, COUNT>(
            pixels,
            &references[0],
            luma,
            refined_angle,
            &mut selected_y,
            weights(0),
        );
        self.reconstruct::<SIDE, COUNT>(0, block, &selected_y, luma, luma_tx_type, |i| {
            if let Some(angle) = refined_angle {
                references[0].predict_angle(i, angle.angle, angle.slope)
            } else {
                references[0].predict(luma, i)
            }
        });
        let mut alphas = [0; 2];
        let mut luma_ac = [0; COUNT];
        // CfL signals at least one nonzero alpha (four rate units plus one on the other plane).
        if self.photo.is_some()
            && complete
            && selected_u.cost + selected_v.cost > 4 * u_rate.min(v_rate) + u_rate.max(v_rate)
        {
            luma_ac = self.luma_ac::<SIDE, COUNT>(block);
            let energy = luma_ac
                .iter()
                .map(|&value| i64::from(value).pow(2))
                .sum::<i64>();
            if energy > (COUNT as i64) * i64::from(self.center / 16).pow(2) {
                let scales = cfl::estimate(
                    &luma_ac,
                    pixels,
                    [references[1].dc, references[2].dc],
                    energy,
                );
                if scales != [0; 2] {
                    let [u, v] = std::array::from_fn(|p| {
                        let alpha = scales[p];
                        let dc = references[p + 1].dc;
                        if alpha == 0 {
                            let dc_term = dct::forward_constant_dc::<SIDE>(dc - self.center);
                            return self.quantize::<SIDE, COUNT>(
                                |i| source[p + 1][i] - if i == 0 { dc_term } else { 0 },
                                p + 1,
                                1,
                                self.matrix_weights::<SIDE>(p + 1),
                            );
                        }
                        let prediction = dct::forward::<SIDE, COUNT>(
                            std::array::from_fn(|i| {
                                cfl::predict(dc, luma_ac[i], alpha, self.sample_max) - self.center
                            }),
                            self.format.ten_bit(),
                        );
                        self.quantize::<SIDE, COUNT>(
                            |i| source[p + 1][i] - prediction[i],
                            p + 1,
                            4,
                            self.matrix_weights::<SIDE>(p + 1),
                        )
                    });
                    if u.cost + v.cost < selected_u.cost + selected_v.cost {
                        alphas = scales;
                        selected_u = u;
                        selected_v = v;
                        chroma = Mode::Dc;
                        chroma_angle = None;
                    }
                }
            }
        }
        let sample_max = self.sample_max;
        for (p, value) in [&selected_u, &selected_v].into_iter().enumerate() {
            self.reconstruct::<SIDE, COUNT>(p + 1, block, value, chroma, 1, |i| {
                if alphas == [0; 2] {
                    if let Some(angle) = chroma_angle {
                        references[p + 1].predict_angle(i, angle.angle, angle.slope)
                    } else {
                        references[p + 1].predict(chroma, i)
                    }
                } else {
                    cfl::predict(references[p + 1].dc, luma_ac[i], alphas[p], sample_max)
                }
            });
        }
        (
            (luma, refined_angle.map_or(0, |angle| angle.delta), luma_tx_type),
            (chroma, chroma_angle.map_or(0, |angle| angle.delta)),
            alphas,
            Planes {
                values: [selected_y, selected_u, selected_v],
            },
        )
    }

    fn neighbor_luma_ctx(&self, x: usize, y: usize) -> (usize, usize) {
        let lx = (x.saturating_sub(self.sb_x)) / MIN_BLOCK;
        let ly = (y.saturating_sub(self.sb_y)) / MIN_BLOCK;
        let above = if ly > 0 && lx < 8 && ly <= 8 {
            usize::from(self.sb_luma_ctx[(ly - 1) * 8 + lx])
        } else {
            0
        };
        let left = if lx > 0 && lx <= 8 && ly < 8 {
            usize::from(self.sb_luma_ctx[ly * 8 + (lx - 1)])
        } else {
            0
        };
        (above, left)
    }

    fn set_sb_luma_ctx(&mut self, x: usize, y: usize, side: usize, mode: Mode) {
        if x < self.sb_x || y < self.sb_y {
            return;
        }
        let lx = (x - self.sb_x) / MIN_BLOCK;
        let ly = (y - self.sb_y) / MIN_BLOCK;
        let span = (side / MIN_BLOCK).max(1);
        let ctx = mode.luma_context() as u8;
        for dy in 0..span {
            if ly + dy >= 8 {
                break;
            }
            for dx in 0..span {
                if lx + dx >= 8 {
                    break;
                }
                self.sb_luma_ctx[(ly + dy) * 8 + (lx + dx)] = ctx;
            }
        }
    }

    fn prepare_planes_rdoq<const SIDE: usize, const COUNT: usize>(
        &mut self,
        block: &Block<'_>,
        pixels: &[[i32; 3]; COUNT],
    ) -> ((Mode, i8, u8), (Mode, i8), [i8; 2], Planes<COUNT>) {
        let tables = rdoq::tables();
        let (above_ctx, left_ctx) = self.neighbor_luma_ctx(block.x, block.y);
        let references: [References<SIDE>; 3] =
            std::array::from_fn(|plane| self.references(plane, block.x, block.y));
        let source: [[i32; COUNT]; 3] = std::array::from_fn(|plane| {
            dct::forward::<SIDE, COUNT>(
                pixels.map(|pixel| pixel[plane] - self.center),
                self.format.ten_bit(),
            )
        });
        let complete = block.width == SIDE && block.height == SIDE;
        let interior = complete && block.x != 0 && block.y != 0;
        let y_weights = self.matrix_weights::<SIDE>(0);

        let luma_mode_q8 = |mode: Mode, delta: i8| -> i64 {
            let m = i64::from(tables.luma_mode[above_ctx][left_ctx][mode.symbol()]);
            let a = mode
                .angle_context()
                .map_or(0, |c| i64::from(tables.angle[c][(3 + delta) as usize]));
            m + a
        };
        let tx_cost_q8 = |mode: Mode, tx_type: u8| -> i64 {
            if SIDE == 8 {
                i64::from(tables.tx_type8[mode as usize][usize::from(tx_type)])
            } else if SIDE == 16 {
                i64::from(tables.tx_type16[mode as usize][usize::from(tx_type)])
            } else {
                0
            }
        };

        // Evaluate luma modes with exact CDF mode + angle + DCT_DCT tx_type costs,
        // keeping the top 3 distinct candidates for joint ADST transform search.
        let mut top3: [Option<(Mode, Option<angles::IntraAngle>, Plane<COUNT>)>; 3] =
            [const { None }; 3];
        let mut insert_top = |mode: Mode, angle: Option<angles::IntraAngle>, plane: Plane<COUNT>| {
            let cost = plane.cost;
            let mut item = (mode, angle, plane);
            for slot in &mut top3 {
                match slot {
                    None => {
                        *slot = Some(item);
                        return;
                    }
                    Some(existing) if cost < existing.2.cost => {
                        std::mem::swap(existing, &mut item);
                    }
                    _ => {}
                }
            }
        };

        // Fast-path DCT evaluation for DC, Vertical, Horizontal.
        {
            let scale = if SIDE == 32 { 4 } else { 8 };
            let dc_pred = (references[0].dc - self.center) * SIDE as i32 * scale;
            let dc_plane = self.quantize_q8::<SIDE, COUNT>(
                |i| source[0][i] - if i == 0 { dc_pred } else { 0 },
                0,
                luma_mode_q8(Mode::Dc, 0),
                tx_cost_q8(Mode::Dc, 1),
                y_weights,
            );
            insert_top(Mode::Dc, None, dc_plane);
        }
        if block.y > 0 {
            let edge = dct::forward_repeated_edge(&references[0].top, self.center);
            let p = self.quantize_q8::<SIDE, COUNT>(
                |i| source[0][i] - if i < SIDE { edge[i] } else { 0 },
                0,
                luma_mode_q8(Mode::Vertical, 0),
                tx_cost_q8(Mode::Vertical, 1),
                y_weights,
            );
            insert_top(Mode::Vertical, None, p);
        }
        if block.x > 0 {
            let edge = dct::forward_repeated_edge(&references[0].left, self.center);
            let p = self.quantize_q8::<SIDE, COUNT>(
                |i| source[0][i] - if i % SIDE == 0 { edge[i / SIDE] } else { 0 },
                0,
                luma_mode_q8(Mode::Horizontal, 0),
                tx_cost_q8(Mode::Horizontal, 1),
                y_weights,
            );
            insert_top(Mode::Horizontal, None, p);
        }
        if complete {
            let extra_modes: [(Mode, bool); 10] = [
                (Mode::D45, block.y > 0 && self.diagonal_rate != 0),
                (Mode::D67, block.y > 0 && self.diagonal_rate != 0),
                (Mode::D203, block.x > 0 && self.diagonal_rate != 0),
                (Mode::Paeth, interior),
                (Mode::Smooth, interior),
                (Mode::SmoothVertical, interior),
                (Mode::SmoothHorizontal, interior),
                (Mode::D135, interior && self.diagonal_rate != 0),
                (Mode::D113, interior && self.diagonal_rate != 0),
                (Mode::D157, interior && self.diagonal_rate != 0),
            ];
            for (mode, valid) in extra_modes {
                if !valid {
                    continue;
                }
                let pred = dct::forward::<SIDE, COUNT>(
                    std::array::from_fn(|i| references[0].predict(mode, i) - self.center),
                    self.format.ten_bit(),
                );
                let p = self.quantize_q8::<SIDE, COUNT>(
                    |i| source[0][i] - pred[i],
                    0,
                    luma_mode_q8(mode, 0),
                    tx_cost_q8(mode, 1),
                    y_weights,
                );
                insert_top(mode, None, p);
            }
            if interior && self.prediction.luma_angle_rate.is_some() {
                let edge = &references[0];
                let shortlist = angles::luma_shortlist(
                    pixels,
                    &edge.top,
                    &edge.top_right,
                    &edge.left,
                    &edge.bottom_left,
                    edge.corner,
                );
                for angle in shortlist {
                    let pred = dct::forward::<SIDE, COUNT>(
                        std::array::from_fn(|i| {
                            edge.predict_angle(i, angle.angle, angle.slope) - self.center
                        }),
                        self.format.ten_bit(),
                    );
                    let p = self.quantize_q8::<SIDE, COUNT>(
                        |i| source[0][i] - pred[i],
                        0,
                        luma_mode_q8(angle.mode, angle.delta),
                        tx_cost_q8(angle.mode, 1),
                        y_weights,
                    );
                    insert_top(angle.mode, Some(angle), p);
                }
            }
        }

        // Joint transform type search (ADST_ADST, ADST_DCT, DCT_ADST) over top 3 luma modes.
        let (mut luma, mut refined_angle, mut selected_y) = top3[0].take().unwrap();
        let mut luma_tx_type = 1u8;
        if SIDE <= 16 {
            let try_adst_for = |mode: Mode,
                                angle: Option<angles::IntraAngle>,
                                best_luma: &mut Mode,
                                best_angle: &mut Option<angles::IntraAngle>,
                                best_plane: &mut Plane<COUNT>,
                                best_tx: &mut u8| {
                let m_q8 = luma_mode_q8(mode, angle.map_or(0, |a| a.delta));
                let residual: [i32; COUNT] = std::array::from_fn(|i| {
                    let pred = if let Some(a) = angle {
                        references[0].predict_angle(i, a.angle, a.slope)
                    } else {
                        references[0].predict(mode, i)
                    };
                    pixels[i][0] - pred
                });
                for tx_type in [2u8, 3, 4] {
                    let coeffs = dct::forward_mixed::<SIDE, COUNT>(residual, tx_type_axes(tx_type));
                    let cand = self.quantize_q8::<SIDE, COUNT>(
                        |i| coeffs[i],
                        0,
                        m_q8,
                        tx_cost_q8(mode, tx_type),
                        y_weights,
                    );
                    if cand.cost < best_plane.cost {
                        *best_luma = mode;
                        *best_angle = angle;
                        *best_plane = cand;
                        *best_tx = tx_type;
                    }
                }
            };
            if selected_y.end != 0 {
                try_adst_for(
                    luma,
                    refined_angle,
                    &mut luma,
                    &mut refined_angle,
                    &mut selected_y,
                    &mut luma_tx_type,
                );
            }
            for slot in top3[1..].iter_mut().flatten() {
                if slot.2.end != 0 && slot.2.cost <= selected_y.cost + selected_y.cost / 4 {
                    try_adst_for(
                        slot.0,
                        slot.1,
                        &mut luma,
                        &mut refined_angle,
                        &mut selected_y,
                        &mut luma_tx_type,
                    );
                }
            }
        }

        self.reconstruct::<SIDE, COUNT>(0, block, &selected_y, luma, luma_tx_type, |i| {
            if let Some(angle) = refined_angle {
                references[0].predict_angle(i, angle.angle, angle.slope)
            } else {
                references[0].predict(luma, i)
            }
        });
        self.set_sb_luma_ctx(block.x, block.y, SIDE, luma);

        // Chroma search AFTER luma is known, using exact CHROMA_WITH_CFL[luma] CDF costs
        // charged ONCE (on U plane) instead of twice!
        let chroma_mode_q8 = |mode: Mode, delta: i8| -> i64 {
            let m = i64::from(tables.chroma_mode[luma as usize][mode.symbol()]);
            let a = mode
                .angle_context()
                .map_or(0, |c| i64::from(tables.angle[c][(3 + delta) as usize]));
            m + a
        };
        let u_weights = self.matrix_weights::<SIDE>(1);
        let v_weights = self.matrix_weights::<SIDE>(2);

        let mut chroma = Mode::Dc;
        let mut chroma_angle: Option<angles::IntraAngle> = None;
        let mut alphas = [0i8; 2];

        let scale = if SIDE == 32 { 4 } else { 8 };
        let u_dc_pred = (references[1].dc - self.center) * SIDE as i32 * scale;
        let v_dc_pred = (references[2].dc - self.center) * SIDE as i32 * scale;
        let mut selected_u = self.quantize_q8::<SIDE, COUNT>(
            |i| source[1][i] - if i == 0 { u_dc_pred } else { 0 },
            1,
            chroma_mode_q8(Mode::Dc, 0),
            0,
            u_weights,
        );
        let mut selected_v = self.quantize_q8::<SIDE, COUNT>(
            |i| source[2][i] - if i == 0 { v_dc_pred } else { 0 },
            2,
            0,
            0,
            v_weights,
        );
        let mut best_uv_cost = selected_u.cost + selected_v.cost;

        if SIDE == 32 {
            for (mode, valid) in [
                (Mode::Vertical, block.y > 0),
                (Mode::Horizontal, block.x > 0),
                (Mode::D45, complete && block.y > 0),
                (Mode::D67, complete && block.y > 0),
                (Mode::D203, complete && block.x > 0),
                (Mode::Smooth, interior),
                (Mode::Paeth, interior),
                (Mode::SmoothVertical, interior),
                (Mode::SmoothHorizontal, interior),
                (Mode::D135, interior),
                (Mode::D113, interior),
                (Mode::D157, interior),
            ] {
                if !valid {
                    continue;
                }
                let m_q8 = chroma_mode_q8(mode, 0);
                let eval_32 = |plane: usize, rate_q8: i64, w: Option<&[u8]>| -> Plane<COUNT> {
                    match mode {
                        Mode::Vertical => {
                            let edge = dct::forward_repeated_edge(&references[plane].top, self.center);
                            self.quantize_q8::<SIDE, COUNT>(
                                |i| source[plane][i] - if i < SIDE { edge[i] } else { 0 },
                                plane,
                                rate_q8,
                                0,
                                w,
                            )
                        }
                        Mode::Horizontal => {
                            let edge = dct::forward_repeated_edge(&references[plane].left, self.center);
                            self.quantize_q8::<SIDE, COUNT>(
                                |i| source[plane][i] - if i % SIDE == 0 { edge[i / SIDE] } else { 0 },
                                plane,
                                rate_q8,
                                0,
                                w,
                            )
                        }
                        _ => {
                            let pred = dct::forward::<SIDE, COUNT>(
                                std::array::from_fn(|i| references[plane].predict(mode, i) - self.center),
                                self.format.ten_bit(),
                            );
                            self.quantize_q8::<SIDE, COUNT>(
                                |i| source[plane][i] - pred[i],
                                plane,
                                rate_q8,
                                0,
                                w,
                            )
                        }
                    }
                };
                let u = eval_32(1, m_q8, u_weights);
                let v = eval_32(2, 0, v_weights);
                if u.cost + v.cost < best_uv_cost {
                    best_uv_cost = u.cost + v.cost;
                    selected_u = u;
                    selected_v = v;
                    chroma = mode;
                }
            }
        } else if self.block_options.directional_chroma && complete {
            let available = [
                (Mode::Vertical, block.y > 0),
                (Mode::Horizontal, block.x > 0),
                (Mode::Paeth, block.x > 0 && block.y > 0),
            ];
            let mut compare = |choice: SpatialChroma| {
                let (mode, angle) = match choice {
                    SpatialChroma::Base(mode) => (mode, None),
                    SpatialChroma::Refined(angle) => (angle.mode, Some(angle)),
                };
                let m_q8 = chroma_mode_q8(mode, angle.map_or(0, |a| a.delta));
                let eval = |plane: usize, rate_q8: i64, w: Option<&[u8]>| {
                    let reference = &references[plane];
                    let samples = if let Some(a) = angle {
                        std::array::from_fn(|i| {
                            pixels[i][plane] - reference.predict_angle(i, a.angle, a.slope)
                        })
                    } else {
                        std::array::from_fn(|i| pixels[i][plane] - reference.predict(mode, i))
                    };
                    let coeffs = dct::forward_mixed::<SIDE, COUNT>(samples, chroma_adst(mode));
                    self.quantize_q8::<SIDE, COUNT>(|i| coeffs[i], plane, rate_q8, 0, w)
                };
                let u = eval(1, m_q8, u_weights);
                let v = eval(2, 0, v_weights);
                if u.cost + v.cost < best_uv_cost {
                    best_uv_cost = u.cost + v.cost;
                    selected_u = u;
                    selected_v = v;
                    chroma = mode;
                    chroma_angle = angle;
                }
            };
            // Always try luma's mode if it's a valid non-DC spatial mode (very cheap in CHROMA_WITH_CFL[luma]!).
            let luma_valid = match luma {
                Mode::Dc => false,
                Mode::Vertical | Mode::D45 | Mode::D67 => block.y > 0,
                Mode::Horizontal | Mode::D203 => block.x > 0,
                _ => interior,
            };
            if luma_valid {
                if let Some(a) = refined_angle {
                    compare(SpatialChroma::Refined(a));
                } else {
                    compare(SpatialChroma::Base(luma));
                }
            }
            for choice in chroma_shortlist(
                pixels,
                &references,
                available,
                self.chroma_angle_rate.is_some(),
            )
            .into_iter()
            .flatten()
            {
                compare(choice);
            }
        }

        // CfL search with exact CHROMA_WITH_CFL[luma][13] + AlphaCoder Q8 bit costs.
        let mut luma_ac = [0; COUNT];
        if complete {
            luma_ac = self.luma_ac::<SIDE, COUNT>(block);
            let energy = luma_ac
                .iter()
                .map(|&value| i64::from(value).pow(2))
                .sum::<i64>();
            if energy > (COUNT as i64) * i64::from(self.center / 16).pow(2) {
                let scales = cfl::estimate(
                    &luma_ac,
                    pixels,
                    [references[1].dc, references[2].dc],
                    energy,
                );
                if scales != [0; 2] {
                    let cfl_mode_q8 = i64::from(tables.chroma_mode[luma as usize][13]);
                    let mut try_cfl = |cand_scales: [i8; 2]| {
                        let sig_q8 = cfl_mode_q8 + tables.cfl_alphas_cost_q8(cand_scales);
                        let eval_cfl = |p: usize, rate_q8: i64, w: Option<&[u8]>| {
                            let alpha = cand_scales[p];
                            let dc = references[p + 1].dc;
                            if alpha == 0 {
                                let dc_term = dct::forward_constant_dc::<SIDE>(dc - self.center);
                                self.quantize_q8::<SIDE, COUNT>(
                                    |i| source[p + 1][i] - if i == 0 { dc_term } else { 0 },
                                    p + 1,
                                    rate_q8,
                                    0,
                                    w,
                                )
                            } else {
                                let pred = dct::forward::<SIDE, COUNT>(
                                    std::array::from_fn(|i| {
                                        cfl::predict(dc, luma_ac[i], alpha, self.sample_max)
                                            - self.center
                                    }),
                                    self.format.ten_bit(),
                                );
                                self.quantize_q8::<SIDE, COUNT>(
                                    |i| source[p + 1][i] - pred[i],
                                    p + 1,
                                    rate_q8,
                                    0,
                                    w,
                                )
                            }
                        };
                        let u = eval_cfl(0, sig_q8, u_weights);
                        let v = eval_cfl(1, 0, v_weights);
                        if u.cost + v.cost < best_uv_cost {
                            best_uv_cost = u.cost + v.cost;
                            selected_u = u;
                            selected_v = v;
                            alphas = cand_scales;
                            chroma = Mode::Dc;
                            chroma_angle = None;
                        }
                    };
                    try_cfl(scales);
                    if scales[0] != 0 && scales[1] != 0 {
                        if scales[0].abs() <= 2 {
                            try_cfl([0, scales[1]]);
                        }
                        if scales[1].abs() <= 2 {
                            try_cfl([scales[0], 0]);
                        }
                    }
                }
            }
        }

        let sample_max = self.sample_max;
        for (p, value) in [&selected_u, &selected_v].into_iter().enumerate() {
            self.reconstruct::<SIDE, COUNT>(p + 1, block, value, chroma, 1, |i| {
                if alphas == [0; 2] {
                    if let Some(angle) = chroma_angle {
                        references[p + 1].predict_angle(i, angle.angle, angle.slope)
                    } else {
                        references[p + 1].predict(chroma, i)
                    }
                } else {
                    cfl::predict(references[p + 1].dc, luma_ac[i], alphas[p], sample_max)
                }
            });
        }
        (
            (luma, refined_angle.map_or(0, |angle| angle.delta), luma_tx_type),
            (chroma, chroma_angle.map_or(0, |angle| angle.delta)),
            alphas,
            Planes {
                values: [selected_y, selected_u, selected_v],
            },
        )
    }

    fn quantize_q8<const SIDE: usize, const COUNT: usize>(
        &self,
        coefficient: impl Fn(usize) -> i32,
        plane: usize,
        extra_rate_q8: i64,
        tx_type_rate_q8: i64,
        weights: Option<&[u8]>,
    ) -> Plane<COUNT> {
        let chroma = plane != 0;
        let ac = self.ac[plane];
        let raw: [i32; COUNT] = std::array::from_fn(&coefficient);
        let steps: [i32; COUNT] = if let Some(matrix) = weights {
            std::array::from_fn(|i| {
                let base = if i == 0 { self.dc[plane] } else { ac };
                (base * i32::from(matrix[i]) + 16) >> 5
            })
        } else {
            let mut s = [ac; COUNT];
            s[0] = self.dc[plane];
            s
        };
        let ptype = usize::from(chroma);
        let lambda_tx = (i64::from(ac) * i64::from(ac) * 11) / 100;
        let tables = rdoq::tables();
        let (coefficients, end, cost) = match SIDE {
            8 => {
                let raw8: &[i32; 64] = raw.as_slice().try_into().unwrap();
                let steps8: &[i32; 64] = steps.as_slice().try_into().unwrap();
                let scan8 = const { diagonal_scan::<8, 64>() };
                let (c, e, cost) = rdoq::quantize_rdoq::<8, 64, 100>(
                    raw8,
                    &scan8,
                    steps8,
                    &tables.tx8[self.base_q_ctx],
                    ptype,
                    lambda_tx,
                    extra_rate_q8,
                    tx_type_rate_q8,
                );
                let mut out = [0i32; COUNT];
                out.copy_from_slice(&c);
                (out, e, cost)
            }
            16 => {
                let raw16: &[i32; 256] = raw.as_slice().try_into().unwrap();
                let steps16: &[i32; 256] = steps.as_slice().try_into().unwrap();
                let scan16 = const { diagonal_scan::<16, 256>() };
                let (c, e, cost) = rdoq::quantize_rdoq::<16, 256, 324>(
                    raw16,
                    &scan16,
                    steps16,
                    &tables.tx16[self.base_q_ctx],
                    ptype,
                    lambda_tx,
                    extra_rate_q8,
                    tx_type_rate_q8,
                );
                let mut out = [0i32; COUNT];
                out.copy_from_slice(&c);
                (out, e, cost)
            }
            32 => {
                let raw32: &[i32; 1024] = raw.as_slice().try_into().unwrap();
                let steps32: &[i32; 1024] = steps.as_slice().try_into().unwrap();
                let scan32 = const { diagonal_scan::<32, 1024>() };
                let (c, e, cost) = rdoq::quantize_rdoq::<32, 1024, 1156>(
                    raw32,
                    &scan32,
                    steps32,
                    &tables.tx32[self.base_q_ctx],
                    ptype,
                    lambda_tx,
                    extra_rate_q8,
                    tx_type_rate_q8,
                );
                let mut out = [0i32; COUNT];
                out.copy_from_slice(&c);
                (out, e, cost)
            }
            _ => unreachable!(),
        };
        Plane {
            coefficients,
            end,
            cost,
        }
    }

    fn refine_luma_tx_type<const SIDE: usize, const COUNT: usize>(
        &self,
        pixels: &[[i32; 3]; COUNT],
        reference: &References<SIDE>,
        luma: Mode,
        refined_angle: Option<angles::IntraAngle>,
        selected_y: &mut Plane<COUNT>,
        weights: Option<&[u8]>,
    ) -> u8 {
        if !self.use_rdoq || SIDE > 16 || selected_y.end == 0 {
            return 1;
        }
        let tables = rdoq::tables();
        let mode_idx = luma as usize;
        let tx_costs = if SIDE == 8 {
            &tables.tx_type8[mode_idx]
        } else {
            &tables.tx_type16[mode_idx]
        };
        let pred_rate = match luma {
            Mode::Dc => 0,
            Mode::Vertical | Mode::Horizontal | Mode::Smooth => 4,
            _ => self.diagonal_rate,
        } + if refined_angle.is_some() {
            self.prediction.luma_angle_rate.map_or(0, |r| i64::from(r.get()))
        } else {
            0
        };
        // Adjust DCT_DCT cost from default 384 Q8 bits to exact CDF cost for this luma mode.
        let lambda_tx = (i64::from(self.ac[0]) * i64::from(self.ac[0]) * 11) / 100;
        let dct_tx_q8 = i64::from(tx_costs[1]);
        selected_y.cost += (lambda_tx * (dct_tx_q8 - 384)) >> 8;

        let residual: [i32; COUNT] = std::array::from_fn(|i| {
            let pred = if let Some(angle) = refined_angle {
                reference.predict_angle(i, angle.angle, angle.slope)
            } else {
                reference.predict(luma, i)
            };
            pixels[i][0] - pred
        });
        let mut best_tx = 1u8;
        for tx_type in [2u8, 3, 4] {
            let axes = tx_type_axes(tx_type);
            let coeffs = dct::forward_mixed::<SIDE, COUNT>(residual, axes);
            let cand = self.quantize_with_tx_rate::<SIDE, COUNT>(
                |i| coeffs[i],
                0,
                pred_rate,
                weights,
                i64::from(tx_costs[usize::from(tx_type)]),
            );
            if cand.cost < selected_y.cost {
                *selected_y = cand;
                best_tx = tx_type;
            }
        }
        best_tx
    }

    fn reconstruct<const SIDE: usize, const COUNT: usize>(
        &mut self,
        plane: usize,
        block: &Block<'_>,
        value: &Plane<COUNT>,
        mode: Mode,
        luma_tx_type: u8,
        predict: impl Fn(usize) -> i32,
    ) {
        self.reconstruct_at::<SIDE, COUNT, false>(
            plane,
            [block.x, block.y],
            value,
            mode,
            luma_tx_type,
            predict,
        );
    }

    fn reconstruct_at<const SIDE: usize, const COUNT: usize, const DECODE: bool>(
        &mut self,
        plane: usize,
        [x, y]: [usize; 2],
        value: &Plane<COUNT>,
        mode: Mode,
        luma_tx_type: u8,
        predict: impl Fn(usize) -> i32,
    ) {
        let ac = self.ac[plane];
        let weights = self.matrix_weights::<SIDE>(plane);
        let mixed = if SIDE <= 16 {
            if plane != 0 {
                chroma_adst(mode)
            } else {
                tx_type_axes(luma_tx_type)
            }
        } else {
            [false; 2]
        };
        let dequantize = |i| {
            let level: i32 = value.coefficients[i];
            let step = self.step(i, plane, ac, weights);
            if DECODE {
                let product = i64::from(step) * i64::from(level);
                let magnitude = (product.abs() & 0xff_ffff) as i32;
                let signed = magnitude * level.signum() / if SIDE == 32 { 2 } else { 1 };
                let limit = self.center << 8;
                signed.clamp(-limit, limit - 1)
            } else {
                Self::dequantize::<SIDE>(level, step)
            }
        };
        let residual = if value.end == 0 {
            [0; COUNT]
        } else if value.end == 1 && mixed == [false; 2] {
            [dct::inverse_dc::<SIDE>(dequantize(0), self.format.ten_bit()); COUNT]
        } else {
            let coefficients = if value.end < COUNT / 4 {
                let scan = const { diagonal_scan::<SIDE, COUNT>() };
                let mut coefficients = [0; COUNT];
                for &i in &scan[..value.end] {
                    coefficients[i] = dequantize(i);
                }
                coefficients
            } else {
                std::array::from_fn(dequantize)
            };
            if mixed == [false; 2] {
                dct::inverse::<SIDE, COUNT>(coefficients, self.format.ten_bit())
            } else {
                dct::inverse_mixed::<SIDE, COUNT>(coefficients, self.format.ten_bit(), mixed)
            }
        };
        let stride = self.stride;
        for (i, delta) in residual.into_iter().enumerate() {
            self.pixels.set_xy(
                stride,
                x + i % SIDE,
                y + i / SIDE,
                plane,
                (predict(i) + delta).clamp(0, self.sample_max),
            );
        }
    }

    fn luma_ac<const SIDE: usize, const COUNT: usize>(&self, block: &Block<'_>) -> [i32; COUNT] {
        self.luma_ac_at::<SIDE, COUNT>([block.x, block.y])
    }

    fn luma_ac_at<const SIDE: usize, const COUNT: usize>(
        &self,
        [x, y]: [usize; 2],
    ) -> [i32; COUNT] {
        let stride = self.stride;
        let scaled: [i32; COUNT] = std::array::from_fn(|i| {
            8 * self.pixels.get_xy(stride, x + i % SIDE, y + i / SIDE, 0)
        });
        let mean = (scaled.iter().sum::<i32>() + COUNT as i32 / 2) / COUNT as i32;
        scaled.map(|y| y - mean)
    }

    pub(super) fn write_alphas(&mut self, writer: &mut RangeWriter, alphas: [i8; 2]) {
        self.alpha_coder.write(writer, alphas);
    }

    fn transform<const SIDE: usize, const COUNT: usize>(
        &self,
        source: &[i32; COUNT],
        reference: &References<SIDE>,
        mode: Mode,
        plane: usize,
        weights: Option<&[u8]>,
    ) -> Plane<COUNT> {
        if matches!(mode, Mode::Smooth | Mode::D135 | Mode::D113 | Mode::D157) {
            let prediction = dct::forward::<SIDE, COUNT>(
                std::array::from_fn(|i| reference.predict(mode, i) - self.center),
                self.format.ten_bit(),
            );
            let rate = if mode == Mode::Smooth {
                4
            } else {
                self.diagonal_rate
            };
            return self.quantize::<SIDE, COUNT>(
                |i| source[i] - prediction[i],
                plane,
                rate,
                weights,
            );
        }
        // Reuse the source transform across modes. DC and directional
        // predictions are constant on at least one axis.
        let edge = match mode {
            Mode::Dc => {
                let scale = if SIDE == 32 { 4 } else { 8 };
                let prediction = (reference.dc - self.center) * SIDE as i32 * scale;
                if !self.use_rdoq && weights.is_none() {
                    if let Some(dc) =
                        self.quantize_dc_only::<SIDE, COUNT>(source, prediction, plane)
                    {
                        return dc;
                    }
                }
                let mut edge = [0; SIDE];
                edge[0] = prediction;
                edge
            }
            Mode::Vertical => dct::forward_repeated_edge(&reference.top, self.center),
            Mode::Horizontal => dct::forward_repeated_edge(&reference.left, self.center),
            _ => unreachable!(),
        };
        self.quantize::<SIDE, COUNT>(
            |i| {
                let predicted = match mode {
                    Mode::Dc | Mode::Vertical if i < SIDE => edge[i],
                    Mode::Horizontal if i % SIDE == 0 => edge[i / SIDE],
                    _ => 0,
                };
                source[i] - predicted
            },
            plane,
            if mode == Mode::Dc { 0 } else { 4 },
            weights,
        )
    }

    fn quantize_dc_only<const SIDE: usize, const COUNT: usize>(
        &self,
        source: &[i32; COUNT],
        prediction: i32,
        plane: usize,
    ) -> Option<Plane<COUNT>> {
        let scale = if SIDE == 32 { 2 } else { 1 };
        let ac = self.ac[plane];
        // The half-step bias is the largest used at any AC position.
        let zero_limit = (ac - ac / 2 - 1) / scale;
        if !source[1..].iter().all(|&value| value.abs() <= zero_limit) {
            return None;
        }
        let residual = source[0] - prediction;
        let recip = self.dc_recip[plane];
        let step = recip.step;
        let level = recip.div(residual.abs() * scale + step / 2) * residual.signum();
        let error = residual - Self::dequantize::<SIDE>(level, step);
        let squared_error = i64::from(error).pow(2)
            + source[1..]
                .iter()
                .map(|&value| i64::from(value).pow(2))
                .sum::<i64>();
        let rate = if level == 0 {
            0
        } else {
            3 + 2 * i64::from(level.unsigned_abs().ilog2())
        };
        let mut coefficients = [0; COUNT];
        coefficients[0] = level;
        Some(Plane {
            coefficients,
            end: usize::from(level != 0),
            cost: squared_error * i64::from(scale * scale) + coefficient_rate_weight(ac) * rate,
        })
    }

    fn quantize<const SIDE: usize, const COUNT: usize>(
        &self,
        coefficient: impl Fn(usize) -> i32,
        plane: usize,
        rate: i64,
        weights: Option<&[u8]>,
    ) -> Plane<COUNT> {
        let tx_type_rate_q8 = if plane == 0 && SIDE <= 16 { 384 } else { 0 };
        self.quantize_with_tx_rate::<SIDE, COUNT>(coefficient, plane, rate, weights, tx_type_rate_q8)
    }

    fn quantize_with_tx_rate<const SIDE: usize, const COUNT: usize>(
        &self,
        coefficient: impl Fn(usize) -> i32,
        plane: usize,
        mut rate: i64,
        weights: Option<&[u8]>,
        tx_type_rate_q8: i64,
    ) -> Plane<COUNT> {
        let chroma = plane != 0;
        let ac = self.ac[plane];
        if self.use_rdoq {
            let raw: [i32; COUNT] = std::array::from_fn(&coefficient);
            let steps: [i32; COUNT] = if let Some(matrix) = weights {
                std::array::from_fn(|i| {
                    let base = if i == 0 { self.dc[plane] } else { ac };
                    (base * i32::from(matrix[i]) + 16) >> 5
                })
            } else {
                let mut s = [ac; COUNT];
                s[0] = self.dc[plane];
                s
            };
            let ptype = usize::from(chroma);
            let lambda_tx = (i64::from(ac) * i64::from(ac) * 11) / 100;
            let extra_rate_q8 = rate * 256;
            let tables = rdoq::tables();
            let (coefficients, end, cost) = match SIDE {
                8 => {
                    let raw8: &[i32; 64] = raw.as_slice().try_into().unwrap();
                    let steps8: &[i32; 64] = steps.as_slice().try_into().unwrap();
                    let scan8 = const { diagonal_scan::<8, 64>() };
                    let (c, e, cost) = rdoq::quantize_rdoq::<8, 64, 100>(
                        raw8,
                        &scan8,
                        steps8,
                        &tables.tx8[self.base_q_ctx],
                        ptype,
                        lambda_tx,
                        extra_rate_q8,
                        tx_type_rate_q8,
                    );
                    let mut out = [0i32; COUNT];
                    out.copy_from_slice(&c);
                    (out, e, cost)
                }
                16 => {
                    let raw16: &[i32; 256] = raw.as_slice().try_into().unwrap();
                    let steps16: &[i32; 256] = steps.as_slice().try_into().unwrap();
                    let scan16 = const { diagonal_scan::<16, 256>() };
                    let (c, e, cost) = rdoq::quantize_rdoq::<16, 256, 324>(
                        raw16,
                        &scan16,
                        steps16,
                        &tables.tx16[self.base_q_ctx],
                        ptype,
                        lambda_tx,
                        extra_rate_q8,
                        tx_type_rate_q8,
                    );
                    let mut out = [0i32; COUNT];
                    out.copy_from_slice(&c);
                    (out, e, cost)
                }
                32 => {
                    let raw32: &[i32; 1024] = raw.as_slice().try_into().unwrap();
                    let steps32: &[i32; 1024] = steps.as_slice().try_into().unwrap();
                    let scan32 = const { diagonal_scan::<32, 1024>() };
                    let (c, e, cost) = rdoq::quantize_rdoq::<32, 1024, 1156>(
                        raw32,
                        &scan32,
                        steps32,
                        &tables.tx32[self.base_q_ctx],
                        ptype,
                        lambda_tx,
                        extra_rate_q8,
                        tx_type_rate_q8,
                    );
                    let mut out = [0i32; COUNT];
                    out.copy_from_slice(&c);
                    (out, e, cost)
                }
                _ => unreachable!(),
            };
            return Plane {
                coefficients,
                end,
                cost,
            };
        }
        let rate_weight = coefficient_rate_weight(ac);
        let level_weight = rate_weight
            * i64::from(self.residual.coefficient_level_strength[usize::from(chroma)])
            / 64;
        let mut squared_error = 0i64;
        let high_q_photo = self.photo.is_some() && self.qindex >= 121;
        let scale = if SIDE == 32 { 2 } else { 1 };
        let dc_recip = match weights {
            None => self.dc_recip[plane],
            Some(matrix) => Recip::new((self.dc[plane] * i32::from(matrix[0]) + 16) >> 5),
        };
        let ac_recip = self.ac_recip[plane];
        let qm_recips = self.ac_matrix_recip.as_deref().map(|t| &t[plane]);
        let mut coefficients = std::array::from_fn(|i| {
            let value = coefficient(i);
            let recip = if i == 0 {
                dc_recip
            } else if let Some(matrix) = weights {
                let w = usize::from(matrix[i]);
                if let Some(table) = qm_recips {
                    table[w]
                } else {
                    Recip::new((ac * w as i32 + 16) >> 5)
                }
            } else {
                ac_recip
            };
            let step = recip.step;
            // Preserve the low frequencies. The highest AV1 quantizer
            // context benefits from a wider zero bin on fine detail.
            let bias = if high_q_photo && i / SIDE + i % SIDE > 2 {
                step * 3 / 8
            } else {
                step / 2
            };
            let scaled = value.abs() * scale + bias;
            if scaled < step {
                squared_error += i64::from(value).pow(2);
                return 0;
            }
            let sign = value.signum();
            let magnitude = recip.div(scaled);
            let mut level = magnitude * sign;
            let mut delta = i64::from(value - Self::dequantize::<SIDE>(level, step));
            // Crossing a power of two lowers the rate estimate. At magnitude
            // one, the zero also avoids coding a sign. Preserve the DC level.
            if level_weight != 0 && i != 0 && (magnitude as u32).is_power_of_two() {
                let lower = level - sign;
                let error = i64::from(value - Self::dequantize::<SIDE>(lower, step));
                let saved = if magnitude == 1 { 3 } else { 2 };
                if (error * error - delta * delta) * i64::from(scale * scale) < level_weight * saved
                {
                    level = lower;
                    delta = error;
                }
            }
            squared_error += delta * delta;
            if level != 0 {
                rate += 3 + 2 * i64::from(level.unsigned_abs().ilog2());
            }
            level
        });
        let scan = const { diagonal_scan::<SIDE, COUNT>() };
        let mut end = scan
            .iter()
            .rposition(|&i| coefficients[i] != 0)
            .map_or(0, |i| i + 1);
        let pruning = self.photo.map_or(0, |options| options.coefficient_pruning);
        if pruning != 0 && end > 1 {
            // Removing the last few nonzero terms can also remove a run of
            // coded zeros. Keep the DC and the first two frequency diagonals.
            let weight = i64::from(ac).pow(2) * i64::from(pruning) / 800;
            let mut extra_error = 0;
            let mut saved_rate = 0;
            let mut best_gain = 0;
            let mut cut = end;
            let mut removed_error = 0;
            let mut removed_rate = 0;
            for position in (1..end).rev() {
                let i = scan[position];
                if i / SIDE + i % SIDE <= 2 {
                    break;
                }
                let level = coefficients[i];
                if level != 0 {
                    let value = i64::from(coefficient(i));
                    let reconstructed = i64::from(Self::dequantize::<SIDE>(
                        level,
                        self.step(i, plane, ac, weights),
                    ));
                    extra_error += value.pow(2) - (value - reconstructed).pow(2);
                    saved_rate += 3 + 2 * i64::from(level.unsigned_abs().ilog2());
                }
                let gain = weight * (saved_rate + ((end - position) / 4) as i64)
                    - extra_error * i64::from(scale * scale);
                if gain > best_gain && coefficients[scan[position - 1]] != 0 {
                    best_gain = gain;
                    cut = position;
                    removed_error = extra_error;
                    removed_rate = saved_rate;
                }
            }
            for &i in &scan[cut..end] {
                coefficients[i] = 0;
            }
            end = cut;
            squared_error += removed_error;
            rate -= removed_rate;
        }
        rate += (end / 4) as i64;
        let cost = squared_error * i64::from(scale * scale) + rate_weight * rate;
        Plane {
            coefficients,
            end,
            cost,
        }
    }

    fn matrix_weights<const SIDE: usize>(&self, plane: usize) -> Option<&'static [u8]> {
        let chroma = plane != 0;
        qmatrix::weights(SIDE, self.matrix[usize::from(chroma)], chroma)
    }

    fn step(&self, i: usize, plane: usize, ac: i32, matrix: Option<&[u8]>) -> i32 {
        let step = if i == 0 { self.dc[plane] } else { ac };
        matrix.map_or(step, |matrix| (step * i32::from(matrix[i]) + 16) >> 5)
    }

    fn dequantize<const SIDE: usize>(level: i32, step: i32) -> i32 {
        (step * level) / if SIDE == 32 { 2 } else { 1 }
    }

    fn references<const SIDE: usize>(&self, plane: usize, x: usize, y: usize) -> References<SIDE> {
        let needs_corner = if plane == 0 {
            self.diagonal_rate != 0 || self.prediction.luma_angle_rate.is_some()
        } else {
            self.block_options.directional_chroma
        };
        self.references_at(plane, x, y, needs_corner)
    }

    fn references_at<const SIDE: usize>(
        &self,
        plane: usize,
        x: usize,
        y: usize,
        needs_corner: bool,
    ) -> References<SIDE> {
        let stride = self.stride;
        let top: [i32; SIDE] = if y != 0 {
            std::array::from_fn(|i| self.pixels.get_xy(stride, x + i, y - 1, plane))
        } else {
            [0; SIDE]
        };
        let left: [i32; SIDE] = if x != 0 {
            std::array::from_fn(|i| self.pixels.get_xy(stride, x - 1, y + i, plane))
        } else {
            [0; SIDE]
        };
        let lx = x % 64;
        let ly = y % 64;
        let has_tr = y != 0
            && x + SIDE < self.mi_width
            && (ly == 0 || (lx + SIDE < 64 && (ly ^ (ly - 1)) >= (lx ^ (lx + SIDE))));
        let top_right: [i32; SIDE] = if y == 0 {
            [0; SIDE]
        } else if has_tr {
            let max_x = self.mi_width - 1;
            std::array::from_fn(|i| {
                let px = (x + SIDE + i).min(max_x);
                if ly == 0 && px >= self.sb_x + 64 {
                    if let Some(tr) = &self.top_right_border {
                        i32::from(tr[px - (self.sb_x + 64)][plane])
                    } else {
                        self.pixels.get_xy(stride, px, y - 1, plane)
                    }
                } else {
                    self.pixels.get_xy(stride, px, y - 1, plane)
                }
            })
        } else {
            [top[SIDE - 1]; SIDE]
        };
        let has_bl = x != 0
            && y + SIDE < self.mi_height
            && ly + SIDE < 64
            && (lx == 0 || (ly ^ (ly + SIDE)) < (lx & lx.wrapping_neg()));
        let bottom_left: [i32; SIDE] = if x == 0 {
            [0; SIDE]
        } else if has_bl {
            let max_y = self.mi_height - 1;
            std::array::from_fn(|i| {
                let py = (y + SIDE + i).min(max_y);
                self.pixels.get_xy(stride, x - 1, py, plane)
            })
        } else {
            [left[SIDE - 1]; SIDE]
        };
        let count = SIDE as i32 * (i32::from(x != 0) + i32::from(y != 0));
        let dc = if count == 0 {
            self.center
        } else {
            (top.iter().chain(&left).sum::<i32>() + count / 2) / count
        };
        let corner = if x > 0 && y > 0 && needs_corner {
            self.pixels.get_xy(stride, x - 1, y - 1, plane)
        } else {
            0
        };
        References {
            top,
            top_right,
            left,
            bottom_left,
            corner,
            dc,
        }
    }

    pub(super) fn write(
        &mut self,
        writer: &mut RangeWriter,
        block: &Block<'_>,
        quantized: &QuantizedBlock,
    ) {
        let span = block.block_width / MIN_BLOCK;
        let [x, y] = [block.x, block.y];
        let (at, contexts) = self.coefficient_contexts([x, y], span);
        let luma = quantized.luma as usize;
        let mono = self.format.monochrome();
        let state = match &quantized.transforms {
            Transforms::Tx8(planes) => self.tx8.write::<8, 64, 100>(
                writer,
                planes,
                contexts,
                &mut self.dc_sign,
                Some(&mut self.intra_transform8[luma]),
                quantized.luma_tx_type,
                mono,
            ),
            Transforms::Tx16(planes) => self.tx16.write::<16, 256, 324>(
                writer,
                planes,
                contexts,
                &mut self.dc_sign,
                Some(&mut self.intra_transform16[luma]),
                quantized.luma_tx_type,
                mono,
            ),
            Transforms::Tx32(planes) => self.tx32.write::<32, 1024, 1156>(
                writer,
                planes,
                contexts,
                &mut self.dc_sign,
                None,
                1,
                mono,
            ),
        };
        self.store_coefficient_contexts(at, span, state);
    }

    fn coefficient_contexts(
        &self,
        [x, y]: [usize; 2],
        span: usize,
    ) -> (usize, [CoefficientContext; 3]) {
        let stride = self.stride / MIN_BLOCK;
        let at = y / MIN_BLOCK * stride + x / MIN_BLOCK;
        let mut contexts = [CoefficientContext::default(); 3];
        for i in 0..span {
            if y != 0 {
                let above = self.neighbors[at - stride + i];
                for (context, cell) in contexts.iter_mut().zip(above) {
                    context.nonzero_above |= cell.level != 0;
                    context.dc_sign += i32::from(cell.dc_sign);
                }
            }
            if x != 0 {
                let left = self.neighbors[at - 1 + i * stride];
                for (context, cell) in contexts.iter_mut().zip(left) {
                    context.nonzero_left |= cell.level != 0;
                    context.dc_sign += i32::from(cell.dc_sign);
                }
            }
        }
        (at, contexts)
    }

    fn store_coefficient_contexts(&mut self, at: usize, span: usize, state: [Neighbor; 3]) {
        let stride = self.stride / MIN_BLOCK;
        for row in 0..span {
            let start = at + row * stride;
            self.neighbors[start..start + span].fill(state);
        }
    }
}

fn plane_steps(table: &[i32; 256], index: u8, [u, v]: [i8; 2]) -> [i32; 3] {
    [0, u, v].map(|delta| table[index.saturating_add_signed(delta) as usize])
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
