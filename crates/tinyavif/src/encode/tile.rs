use super::*;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Mode {
    #[default]
    Dc = 0,
    Vertical = 1,
    Horizontal = 2,
    D45 = 3,
    D135 = 4,
    D113 = 5,
    D157 = 6,
    D203 = 7,
    D67 = 8,
    Smooth = 9,
    SmoothVertical = 10,
    SmoothHorizontal = 11,
    Paeth = 12,
}

impl Mode {
    pub(super) fn symbol(self) -> usize {
        self as usize
    }

    pub(super) fn angle_context(self) -> Option<usize> {
        match self {
            Self::Vertical => Some(0),
            Self::Horizontal => Some(1),
            Self::D45 => Some(2),
            Self::D135 => Some(3),
            Self::D113 => Some(4),
            Self::D157 => Some(5),
            Self::D203 => Some(6),
            Self::D67 => Some(7),
            _ => None,
        }
    }

    pub(super) fn luma_context(self) -> usize {
        // AV1 §9.3 Intra_Mode_Context[13].
        match self {
            Self::Dc | Self::Smooth | Self::Paeth => 0,
            Self::Vertical | Self::SmoothVertical => 1,
            Self::Horizontal | Self::SmoothHorizontal => 2,
            Self::D45 | Self::D67 => 3,
            Self::D135 | Self::D113 | Self::D157 | Self::D203 => 4,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct EncodedBlock {
    pub(super) segment: u8,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) luma: Mode,
    pub(super) palettes: Palettes,
    pub(super) skip: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Coding {
    pub(super) segment: u8,
    pub(super) luma: Mode,
    pub(super) luma_angle_delta: i8,
    pub(super) chroma: Mode,
    pub(super) chroma_angle_delta: i8,
    pub(super) palettes: Palettes,
    pub(super) skip: bool,
}

pub(super) struct Block<'a> {
    pub(super) picture: Picture<'a>,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) block_width: usize,
    pub(super) block_height: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl<'a> Block<'a> {
    pub(super) fn new(
        picture: Picture<'a>,
        x: usize,
        y: usize,
        block_width: usize,
        block_height: usize,
    ) -> Self {
        Self {
            picture,
            x,
            y,
            block_width,
            block_height,
            width: block_width.min(picture.width - x),
            height: block_height.min(picture.height - y),
        }
    }

    pub(super) fn palette_cost(&self, coding: &Coding) -> u32 {
        let luma = coding.palettes.y.as_ref().map_or(0, |palette| {
            8 + 6 * palette.size() as u32 + self.index_cost(|[y, _, _]| [y])
        });
        let chroma = coding.palettes.uv.as_ref().map_or(0, |palette| {
            8 + 13 * palette.size() as u32 + self.index_cost(|[_, u, v]| [u, v])
        });
        8 + luma + chroma
    }

    pub(super) fn index_cost<const C: usize>(&self, plane: impl Fn([u8; 3]) -> [u8; C]) -> u32 {
        let sample = |x, y| plane(self.picture.gbr(self.x + x, self.y + y));
        let mut cost = 0;
        for y in 0..self.height {
            for x in 0..self.width {
                let value = sample(x, y);
                let left = x != 0 && sample(x - 1, y) == value;
                let above = y != 0 && sample(x, y - 1) == value;
                cost += match (left, above) {
                    (true, true) => 0,
                    (false, false) => 3,
                    _ => 1,
                };
            }
        }
        cost
    }

    pub(super) fn predict_exactly(&self) -> Option<Coding> {
        let (luma, y) = self.choose(|[g, _, _]| [g])?;
        let (chroma, uv) = if self.picture.alpha_only {
            (Mode::Dc, None)
        } else {
            self.choose(|[_, b, r]| [b, r])?
        };
        Some(Coding {
            luma,
            chroma,
            palettes: Palettes { y, uv },
            skip: true,
            ..Coding::default()
        })
    }

    pub(super) fn choose_small_block(&self) -> (Coding, Option<[[[i32; 16]; 4]; 3]>) {
        let exact = self.predict_exactly();
        // An 8×8 map often reuses its neighbors. Budget half a bit per
        // pixel for the map plus the color table for each coded plane group.
        let palette_cost = exact.map_or(0, |coding| {
            let y = coding.palettes.y.map_or(0, |p| 32 + 5 * p.size() as u32);
            let uv = coding.palettes.uv.map_or(0, |p| 32 + 13 * p.size() as u32);
            y + uv
        });
        if let Some(coding) = exact.filter(|_| palette_cost == 0) {
            return (coding, None);
        }
        let (luma, luma_cost, luma_wht) = self.residual_mode_single(0);
        let (chroma, chroma_cost, u_wht, v_wht) = if self.picture.alpha_only {
            (Mode::Dc, 0, [[0; 16]; 4], [[0; 16]; 4])
        } else {
            self.residual_mode_chroma()
        };
        if let Some(coding) = exact.filter(|_| palette_cost <= luma_cost + chroma_cost) {
            return (coding, None);
        }
        (
            Coding {
                luma,
                chroma,
                ..Coding::default()
            },
            Some([luma_wht, u_wht, v_wht]),
        )
    }

    pub(super) fn plane_wht(&self, plane: usize, mode: Mode) -> (u32, [[i32; 16]; 4]) {
        let mut bits = 0u32;
        let mut coeffs = [[0i32; 16]; 4];
        let mut idx = 0;
        for y in (self.y..self.y + MIN_BLOCK).step_by(TRANSFORM) {
            for x in (self.x..self.x + MIN_BLOCK).step_by(TRANSFORM) {
                let (b, c) = residual::estimate_with_coeffs(self.residuals(plane, mode, x, y));
                bits += b;
                coeffs[idx] = c;
                idx += 1;
            }
        }
        (bits, coeffs)
    }

    pub(super) fn residual_mode_single(&self, plane: usize) -> (Mode, u32, [[i32; 16]; 4]) {
        let (mut best, mut best_coeffs) = self.plane_wht(plane, Mode::Dc);
        let mut selected = Mode::Dc;
        if self.y > 0 {
            let (bits, coeffs) = self.plane_wht(plane, Mode::Vertical);
            let total = 4 + bits;
            if total < best {
                selected = Mode::Vertical;
                best = total;
                best_coeffs = coeffs;
            }
        }
        if self.x > 0 {
            let (bits, coeffs) = self.plane_wht(plane, Mode::Horizontal);
            let total = 4 + bits;
            if total < best {
                return (Mode::Horizontal, total, coeffs);
            }
        }
        (selected, best, best_coeffs)
    }

    pub(super) fn residual_mode_chroma(&self) -> (Mode, u32, [[i32; 16]; 4], [[i32; 16]; 4]) {
        let eval = |mode| {
            let base = if mode == Mode::Dc { 0 } else { 4 };
            let (bu, cu) = self.plane_wht(1, mode);
            let (bv, cv) = self.plane_wht(2, mode);
            (base + bu + bv, cu, cv)
        };
        let mut selected = Mode::Dc;
        let (mut best, mut best_u, mut best_v) = eval(Mode::Dc);
        if self.y > 0 {
            let (bits, cu, cv) = eval(Mode::Vertical);
            if bits < best {
                selected = Mode::Vertical;
                best = bits;
                best_u = cu;
                best_v = cv;
            }
        }
        if self.x > 0 {
            let (bits, cu, cv) = eval(Mode::Horizontal);
            if bits < best {
                return (Mode::Horizontal, bits, cu, cv);
            }
        }
        (selected, best, best_u, best_v)
    }

    pub(super) fn residuals(&self, plane: usize, mode: Mode, x: usize, y: usize) -> [i16; 16] {
        let dc = if mode == Mode::Dc {
            self.picture.dc4(x, y, &|gbr| [gbr[plane]])[0]
        } else {
            0
        };
        std::array::from_fn(|index| {
            let i = x + index % TRANSFORM;
            let j = y + index / TRANSFORM;
            let predicted = match mode {
                Mode::Dc => dc,
                Mode::Vertical => self.picture.gbr(i, y - 1)[plane],
                Mode::Horizontal => self.picture.gbr(x - 1, j)[plane],
                _ => unreachable!("lossless transforms use spatial modes"),
            };
            i16::from(self.picture.gbr(i, j)[plane]) - i16::from(predicted)
        })
    }

    pub(super) fn choose<const C: usize>(
        &self,
        plane: impl Fn([u8; 3]) -> [u8; C],
    ) -> Option<(Mode, Option<Palette<C>>)> {
        // An accepted block reconstructs the source exactly, so the original
        // pixels preceding this block are also its reconstructed reference.
        let above = self.y > 0;
        let left = self.x > 0;
        // Lossless coding predicts each 4×4 transform, even with skipped
        // coefficients. One average across the whole block is insufficient.
        if self.matches_dc(&plane) {
            return Some((Mode::Dc, None));
        }
        let matches = |predict: &dyn Fn(usize, usize) -> [u8; C]| {
            (0..self.height).all(|j| {
                (0..self.width)
                    .all(|i| plane(self.picture.gbr(self.x + i, self.y + j)) == predict(i, j))
            })
        };
        if above && matches(&|i, _| plane(self.picture.gbr(self.x + i, self.y - 1))) {
            return Some((Mode::Vertical, None));
        }
        if left && matches(&|_, j| plane(self.picture.gbr(self.x - 1, self.y + j))) {
            return Some((Mode::Horizontal, None));
        }

        Palette::collect(self.width, self.height, |i, j| {
            plane(self.picture.gbr(self.x + i, self.y + j))
        })
        .map(|palette| (Mode::Dc, Some(palette)))
    }

    pub(super) fn matches_dc<const C: usize>(&self, plane: &impl Fn([u8; 3]) -> [u8; C]) -> bool {
        for y in (0..self.height).step_by(TRANSFORM) {
            for x in (0..self.width).step_by(TRANSFORM) {
                let dc = self.picture.dc4(self.x + x, self.y + y, plane);
                for j in y..(y + TRANSFORM).min(self.height) {
                    for i in x..(x + TRANSFORM).min(self.width) {
                        if plane(self.picture.gbr(self.x + i, self.y + j)) != dc {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
pub(super) enum Partition {
    Keep,
    Horizontal,
    Vertical,
    Split,
}

pub(super) fn split_probability(cdf: &[u16], has_rows: bool) -> u16 {
    let members = if has_rows {
        [1, 3, 4, 5, 6, 8]
    } else {
        [2, 3, 4, 6, 7, 9]
    };
    members
        .into_iter()
        .map(|symbol| cdf[symbol] - cdf[symbol - 1])
        .sum()
}

pub(super) struct Tile<'a> {
    pub(super) picture: Picture<'a>,
    pub(super) coded_width: usize,
    pub(super) coded_height: usize,
    pub(super) qindex: u8,
    pub(super) search: Search,
    pub(super) format: ColorFormat,
    pub(super) mono: bool,
    pub(super) rectangles: bool,
    pub(super) rd_partition: bool,
    pub(super) source: Option<Arc<SourcePlanes>>,
    pub(super) superblock_q: Option<aq::SuperblockQuantizers>,
    pub(super) segments: Option<segments::Segments>,
    pub(super) blocks: Vec<EncodedBlock>,
    pub(super) writer: RangeWriter,
    pub(super) palette: Box<PaletteCoder>,
    pub(super) residual: Option<Box<ResidualCoder>>,
    pub(super) quantized: Option<Box<QuantizedTile>>,
    pub(super) partition_8: [[u16; 5]; 4],
    pub(super) partitions: [[[u16; 11]; 4]; 3],
    pub(super) skip: [[u16; 3]; 3],
    pub(super) luma: [[[u16; 14]; 5]; 5],
    pub(super) chroma: [[u16; 14]; 3],
    pub(super) chroma_with_cfl: [[u16; 15]; 13],
    pub(super) angle: [[u16; 8]; 8],
}

impl<'a> Tile<'a> {
    pub(super) fn new(picture: Picture<'a>, qindex: u8, search: Search, format: ColorFormat) -> Self {
        let cols = picture.width.div_ceil(MIN_BLOCK);
        let rows = picture.height.div_ceil(MIN_BLOCK);
        let coded_width = cols * MIN_BLOCK;
        let coded_height = rows * MIN_BLOCK;
        let options = search.photo();
        let coding = options.map(|options| options.coding);
        let photo = coding.map(|coding| coding.quantization);
        let source = (qindex != 0)
            .then(|| Arc::new(SourcePlanes::new(picture, coded_width, coded_height, format)));
        let segments = source
            .as_ref()
            .and_then(|src| {
                options
                    .and_then(|options| options.refinement)
                    .map(|options| segments::Segments::new(&src.green, qindex, options))
            });
        let superblock_q = source
            .as_ref()
            .and_then(|src| {
                photo
                    .filter(|_| segments.is_none())
                    .filter(|options| options.adaptive_quantization != 0)
                    .map(|options| {
                        aq::SuperblockQuantizers::new(
                            &src.green,
                            qindex,
                            options.adaptive_quantization,
                        )
                    })
            });
        Self {
            picture,
            coded_width,
            coded_height,
            qindex,
            search,
            format,
            mono: format.monochrome(),
            rectangles: search == Search::Palette,
            rd_partition: coding.is_some_and(|options| options.partition_search),
            source,
            superblock_q,
            segments,
            blocks: vec![EncodedBlock::default(); cols * rows],
            writer: RangeWriter::new(),
            palette: Box::new(PaletteCoder::new()),
            residual: (qindex == 0)
                .then(|| Box::new(ResidualCoder::new(coded_width, coded_height))),
            quantized: (qindex != 0).then(|| {
                Box::new(QuantizedTile::new_for_entropy(
                    coded_width,
                    coded_height,
                    qindex,
                    format,
                    search,
                ))
            }),
            partition_8: probability::PARTITION_8,
            partitions: [
                probability::PARTITION_16,
                probability::PARTITION_32,
                probability::PARTITION_64,
            ],
            skip: probability::SKIP,
            luma: probability::LUMA,
            chroma: probability::CHROMA,
            chroma_with_cfl: probability::CHROMA_WITH_CFL,
            angle: probability::ANGLE,
        }
    }

    pub(super) fn encode(mut self) -> Vec<u8> {
        if let Some(source) = self.source.clone() {
            let sb_cols = self.picture.width.div_ceil(SUPERBLOCK);
            let sb_rows = self.picture.height.div_ceil(SUPERBLOCK);
            let total_sb = sb_cols * sb_rows;
            let mut bottom_rows = vec![[[0i16; 3]; 64]; total_sb];
            let mut right_cols = vec![[[0i16; 3]; 64]; total_sb];
            let mut ready: Vec<Option<Vec<PartitionOp>>> = (0..total_sb).map(|_| None).collect();
            let mut next_write = 0usize;

            let picture = self.picture;
            let coded_width = self.coded_width;
            let coded_height = self.coded_height;
            let base_q = self.qindex;
            let format = self.format;
            let search = self.search;
            let rd_partition = self.rd_partition;

            let max_wave = 2 * (sb_rows - 1) + (sb_cols - 1);
            for wave in 0..=max_wave {
                let sy_min = wave.saturating_sub(sb_cols - 1).div_ceil(2);
                let sy_max = (wave / 2).min(sb_rows - 1);
                let run_sb = |sy: usize| {
                    let sx = wave - 2 * sy;
                    let idx = sy * sb_cols + sx;
                    let sb_q = self
                        .superblock_q
                        .as_ref()
                        .map_or(base_q, |aq| aq.target(idx));
                    let top = (sy > 0).then(|| &bottom_rows[(sy - 1) * sb_cols + sx]);
                    let top_right = (sy > 0 && sx + 1 < sb_cols)
                        .then(|| &bottom_rows[(sy - 1) * sb_cols + (sx + 1)]);
                    let left = (sx > 0).then(|| &right_cols[sy * sb_cols + (sx - 1)]);
                    let corner = (sx > 0 && sy > 0)
                        .then(|| bottom_rows[(sy - 1) * sb_cols + (sx - 1)][63]);
                    let mut worker = QuantizedTile::new_for_superblock(
                        Arc::clone(&source),
                        coded_width,
                        coded_height,
                        picture.width,
                        picture.height,
                        sb_q,
                        format,
                        search,
                        sx * SUPERBLOCK,
                        sy * SUPERBLOCK,
                        top,
                        top_right,
                        left,
                        corner,
                    );
                    let mut ops = Vec::with_capacity(64);
                    worker.analyze_partition(
                        picture,
                        sx * SUPERBLOCK,
                        sy * SUPERBLOCK,
                        SUPERBLOCK,
                        coded_width,
                        coded_height,
                        rd_partition,
                        self.segments.as_ref(),
                        &mut ops,
                    );
                    let (bottom, right) = worker.extract_borders();
                    (idx, bottom, right, ops)
                };

                #[cfg(not(target_arch = "wasm32"))]
                let wave_results: Vec<_> = if sy_max > sy_min {
                    (sy_min..=sy_max).into_par_iter().map(run_sb).collect()
                } else {
                    (sy_min..=sy_max).map(run_sb).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let wave_results: Vec<_> = (sy_min..=sy_max).map(run_sb).collect();

                for (idx, bottom, right, ops) in wave_results {
                    bottom_rows[idx] = bottom;
                    right_cols[idx] = right;
                    ready[idx] = Some(ops);
                }
                while next_write < total_sb {
                    let Some(ops) = ready[next_write].take() else {
                        break;
                    };
                    if let Some(quantizers) = &mut self.superblock_q {
                        quantizers.advance();
                    }
                    self.write_superblock_ops(ops);
                    next_write += 1;
                }
            }
            debug_assert_eq!(next_write, total_sb);
            return self.writer.finish();
        }

        for y in (0..self.picture.height).step_by(SUPERBLOCK) {
            for x in (0..self.picture.width).step_by(SUPERBLOCK) {
                self.partition(x, y, SUPERBLOCK);
            }
        }
        self.writer.finish()
    }

    pub(super) fn analyze_wavefront(self) -> DeferredTile<'a> {
        let source = self
            .source
            .clone()
            .expect("analyze_wavefront requires lossy photo source");
        let sb_cols = self.picture.width.div_ceil(SUPERBLOCK);
        let sb_rows = self.picture.height.div_ceil(SUPERBLOCK);
        let total_sb = sb_cols * sb_rows;
        let mut bottom_rows = vec![[[0i16; 3]; 64]; total_sb];
        let mut right_cols = vec![[[0i16; 3]; 64]; total_sb];
        let mut all_ops: Vec<Option<Vec<PartitionOp>>> = (0..total_sb).map(|_| None).collect();
        let mut full_recon = vec![[0u16; 3]; self.coded_width * self.coded_height];
        let block_stride = self.coded_width / MIN_BLOCK;
        let mut blocks = vec![EncodedBlock::default(); block_stride * (self.coded_height / MIN_BLOCK)];

        let picture = self.picture;
        let coded_width = self.coded_width;
        let coded_height = self.coded_height;
        let base_q = self.qindex;
        let format = self.format;
        let search = self.search;
        let rd_partition = self.rd_partition;

        let max_wave = 2 * (sb_rows - 1) + (sb_cols - 1);
        for wave in 0..=max_wave {
            let sy_min = wave.saturating_sub(sb_cols - 1).div_ceil(2);
            let sy_max = (wave / 2).min(sb_rows - 1);
            let run_sb = |sy: usize| {
                let sx = wave - 2 * sy;
                let idx = sy * sb_cols + sx;
                let sb_q = self
                    .superblock_q
                    .as_ref()
                    .map_or(base_q, |aq| aq.target(idx));
                let top = (sy > 0).then(|| &bottom_rows[(sy - 1) * sb_cols + sx]);
                let top_right = (sy > 0 && sx + 1 < sb_cols)
                    .then(|| &bottom_rows[(sy - 1) * sb_cols + (sx + 1)]);
                let left = (sx > 0).then(|| &right_cols[sy * sb_cols + (sx - 1)]);
                let corner = (sx > 0 && sy > 0)
                    .then(|| bottom_rows[(sy - 1) * sb_cols + (sx - 1)][63]);
                let mut worker = QuantizedTile::new_for_superblock(
                    Arc::clone(&source),
                    coded_width,
                    coded_height,
                    picture.width,
                    picture.height,
                    sb_q,
                    format,
                    search,
                    sx * SUPERBLOCK,
                    sy * SUPERBLOCK,
                    top,
                    top_right,
                    left,
                    corner,
                );
                let mut ops = Vec::with_capacity(64);
                worker.analyze_partition(
                    picture,
                    sx * SUPERBLOCK,
                    sy * SUPERBLOCK,
                    SUPERBLOCK,
                    coded_width,
                    coded_height,
                    rd_partition,
                    self.segments.as_ref(),
                    &mut ops,
                );
                let (bottom, right) = worker.extract_borders();
                let mut tile_buf = vec![[0u16; 3]; 64 * 64];
                worker.extract_sb_pixels(
                    &mut tile_buf,
                    64,
                    0,
                    0,
                    64.min(coded_width - sx * SUPERBLOCK),
                    64.min(coded_height - sy * SUPERBLOCK),
                );
                (idx, sx * SUPERBLOCK, sy * SUPERBLOCK, bottom, right, ops, tile_buf)
            };

            #[cfg(not(target_arch = "wasm32"))]
            let wave_results: Vec<_> = if sy_max > sy_min {
                (sy_min..=sy_max).into_par_iter().map(run_sb).collect()
            } else {
                (sy_min..=sy_max).map(run_sb).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let wave_results: Vec<_> = (sy_min..=sy_max).map(run_sb).collect();

            for (idx, sb_x, sb_y, bottom, right, ops, tile_buf) in wave_results {
                bottom_rows[idx] = bottom;
                right_cols[idx] = right;
                let rows = 64.min(coded_height - sb_y);
                let cols = 64.min(coded_width - sb_x);
                for r in 0..rows {
                    let dst = (sb_y + r) * coded_width + sb_x;
                    full_recon[dst..dst + cols]
                        .copy_from_slice(&tile_buf[r * 64..r * 64 + cols]);
                }
                for op in &ops {
                    if let PartitionOp::Block {
                        x,
                        y,
                        side,
                        segment,
                        quantized,
                    } = op
                    {
                        let coding = quantized.coding();
                        let state = EncodedBlock {
                            segment: *segment,
                            width: *side,
                            height: *side,
                            luma: coding.luma,
                            skip: coding.skip,
                            ..EncodedBlock::default()
                        };
                        let span = side / MIN_BLOCK;
                        for row in (*y..*y + *side).step_by(MIN_BLOCK) {
                            let start = row / MIN_BLOCK * block_stride + *x / MIN_BLOCK;
                            blocks[start..start + span].fill(state);
                        }
                    }
                }
                all_ops[idx] = Some(ops);
            }
        }

        let ops: Vec<Vec<PartitionOp>> = all_ops.into_iter().map(|o| o.unwrap()).collect();
        DeferredTile {
            tile: self,
            sb_cols,
            sb_rows,
            ops,
            source,
            recon: full_recon,
            blocks,
            coded_width,
            coded_height,
        }
    }

    pub(super) fn write_superblock_ops(&mut self, ops: Vec<PartitionOp>) {
        for op in ops {
            match op {
                PartitionOp::Split { x, y, side } => {
                    let [above, left] = self.neighbors(x, y);
                    let context = usize::from(above.width > 0 && above.width < side)
                        + 2 * usize::from(left.height > 0 && left.height < side);
                    let half = side / 2;
                    let has_rows = y + half < self.coded_height;
                    let has_cols = x + half < self.coded_width;
                    self.write_partition(side, context, has_rows, has_cols, Partition::Split);
                }
                PartitionOp::Block {
                    x,
                    y,
                    side,
                    segment,
                    quantized,
                } => {
                    let block = Block::new(self.picture, x, y, side, side);
                    let [above, left] = self.neighbors(x, y);
                    let context = if side == MIN_BLOCK {
                        0
                    } else {
                        usize::from(above.width > 0 && above.width < side)
                            + 2 * usize::from(left.height > 0 && left.height < side)
                    };
                    self.write_partition(side, context, true, true, Partition::Keep);
                    let coding = Coding {
                        segment,
                        ..quantized.coding()
                    };
                    self.write_block(&block, coding, above, left, Some(&quantized), None);
                }
            }
        }
    }

    pub(super) fn cell(&self, x: usize, y: usize) -> usize {
        y / MIN_BLOCK * (self.coded_width / MIN_BLOCK) + x / MIN_BLOCK
    }

    pub(super) fn partition(&mut self, x: usize, y: usize, side: usize) {
        if x >= self.picture.width || y >= self.picture.height {
            return;
        }
        let [above, left] = self.neighbors(x, y);
        let context = usize::from(above.width > 0 && above.width < side)
            + 2 * usize::from(left.height > 0 && left.height < side);
        let half = side / 2;
        let has_rows = y + half < self.coded_height;
        let has_cols = x + half < self.coded_width;
        let block = Block::new(self.picture, x, y, side, side);
        let may_keep =
            has_rows && has_cols && x + side <= self.coded_width && y + side <= self.coded_height;
        if may_keep {
            let (coding, wht_coeffs) = if side == MIN_BLOCK {
                let (c, w) = block.choose_small_block();
                (Some(c), w)
            } else {
                (block.predict_exactly(), None)
            };
            if self.rectangles && side > MIN_BLOCK {
                if let Some((partition, halves)) = self.palette_halves(&block, coding.as_ref()) {
                    self.write_partition(side, context, has_rows, has_cols, partition);
                    for (half, coding) in halves {
                        let [above, left] = self.neighbors(half.x, half.y);
                        self.write_block(&half, coding, above, left, None, None);
                    }
                    return;
                }
            }
            if let Some(coding) = coding {
                self.write_partition(side, context, has_rows, has_cols, Partition::Keep);
                self.write_block(&block, coding, above, left, None, wht_coeffs.as_ref());
                return;
            }
        }

        debug_assert!(side > MIN_BLOCK);
        self.write_partition(side, context, has_rows, has_cols, Partition::Split);
        self.partition(x, y, half);
        self.partition(x + half, y, half);
        self.partition(x, y + half, half);
        self.partition(x + half, y + half, half);
    }

    pub(super) fn neighbors(&self, x: usize, y: usize) -> [EncodedBlock; 2] {
        let above = if y > 0 {
            self.blocks[self.cell(x, y - 1)]
        } else {
            EncodedBlock::default()
        };
        let left = if x > 0 {
            self.blocks[self.cell(x - 1, y)]
        } else {
            EncodedBlock::default()
        };
        [above, left]
    }

    pub(super) fn palette_halves(
        &self,
        block: &Block<'a>,
        whole: Option<&Coding>,
    ) -> Option<(Partition, [(Block<'a>, Coding); 2])> {
        if whole.is_some_and(|c| c.palettes.y.is_none() && c.palettes.uv.is_none()) {
            return None;
        }
        let side = block.block_width;
        let half = side / 2;
        let mut best_cost = whole.map_or(u32::MAX, |coding| block.palette_cost(coding));
        let mut best = None;
        for (partition, width, height, dx, dy) in [
            (Partition::Horizontal, side, half, 0, half),
            (Partition::Vertical, half, side, half, 0),
        ] {
            let first = Block::new(block.picture, block.x, block.y, width, height);
            let second = Block::new(block.picture, block.x + dx, block.y + dy, width, height);
            if let (Some(a), Some(b)) = (first.predict_exactly(), second.predict_exactly()) {
                let cost = 8 + first.palette_cost(&a) + second.palette_cost(&b);
                if cost < best_cost {
                    best_cost = cost;
                    best = Some((partition, [(first, a), (second, b)]));
                }
            }
        }
        best
    }

    pub(super) fn write_partition(
        &mut self,
        side: usize,
        context: usize,
        has_rows: bool,
        has_cols: bool,
        partition: Partition,
    ) {
        let cdf: &mut [u16] = if side == MIN_BLOCK {
            &mut self.partition_8[context]
        } else {
            &mut self.partitions[side.ilog2() as usize - 4][context]
        };
        match (has_rows, has_cols) {
            (true, true) => self.writer.symbol(partition as usize, cdf),
            (false, false) => {} // Split is implicit at the corner.
            _ => {
                // At one edge the decoder folds the full distribution into
                // a temporary two-symbol model. The original CDF stays intact.
                let probability = split_probability(cdf, has_rows);
                self.writer
                    .symbol_static(1, &[32768 - probability, 32768, 0]);
            }
        }
    }

    pub(super) fn write_block(
        &mut self,
        block: &Block<'_>,
        coding: Coding,
        above: EncodedBlock,
        left: EncodedBlock,
        quantized: Option<&QuantizedBlock>,
        wht_coeffs: Option<&[[[i32; 16]; 4]; 3]>,
    ) {
        let Coding {
            luma,
            luma_angle_delta,
            chroma,
            chroma_angle_delta,
            palettes,
            skip,
            segment,
        } = coding;
        let near_skip = usize::from(above.skip) + usize::from(left.skip);
        self.writer
            .symbol(usize::from(skip), &mut self.skip[near_skip]);
        let segment = if self.segments.is_some() {
            let above_left = (block.x != 0 && block.y != 0)
                .then(|| self.blocks[self.cell(block.x - 1, block.y - 1)].segment);
            let neighbors = [
                above_left,
                (block.y != 0).then_some(above.segment),
                (block.x != 0).then_some(left.segment),
            ];
            self.segments
                .as_mut()
                .unwrap()
                .write_id(&mut self.writer, neighbors, segment, skip)
        } else {
            0
        };
        if let Some(quantizers) = &mut self.superblock_q {
            quantizers.write_delta(&mut self.writer);
        }
        self.writer.symbol(
            luma.symbol(),
            &mut self.luma[above.luma.luma_context()][left.luma.luma_context()],
        );
        if let Some(context) = luma.angle_context() {
            self.writer
                .symbol((3 + luma_angle_delta) as usize, &mut self.angle[context]);
        }
        if !self.mono {
            let chroma_cdf: &mut [u16] = if quantized.is_some() {
                &mut self.chroma_with_cfl[luma as usize]
            } else {
                &mut self.chroma[luma as usize]
            };
            let alphas = quantized.map_or([0; 2], |block| block.alphas);
            if alphas == [0; 2] {
                self.writer.symbol(chroma.symbol(), chroma_cdf);
            } else {
                self.writer.symbol(13, chroma_cdf); // Chroma predicted from reconstructed luma.
                self.quantized
                    .as_mut()
                    .unwrap()
                    .write_alphas(&mut self.writer, alphas);
            }
            if let Some(context) = chroma.angle_context() {
                self.writer
                    .symbol((3 + chroma_angle_delta) as usize, &mut self.angle[context]);
            }
        }
        if let Some(quantized) = quantized {
            if !skip {
                self.quantized
                    .as_mut()
                    .unwrap()
                    .write(&mut self.writer, block, quantized);
            }
        } else {
            self.palette.write_modes(
                &mut self.writer,
                [block.block_width, block.block_height],
                [luma == Mode::Dc, !self.mono && chroma == Mode::Dc],
                palettes,
                above.palettes,
                left.palettes,
                block.y % SUPERBLOCK != 0,
            );
            self.palette.write_maps(
                &mut self.writer,
                block.width,
                block.height,
                palettes,
                |x, y| block.picture.gbr(block.x + x, block.y + y),
            );
            if !skip {
                self.write_residuals(block, wht_coeffs.expect("non-skip lossless block has precomputed WHT"));
            }
        }

        let state = EncodedBlock {
            segment,
            width: block.block_width,
            height: block.block_height,
            luma,
            palettes,
            skip,
        };
        for y in (block.y..block.y + block.height).step_by(MIN_BLOCK) {
            let start = self.cell(block.x, y);
            let end = start + block.width.div_ceil(MIN_BLOCK);
            self.blocks[start..end].fill(state);
        }
    }

    pub(super) fn write_residuals(&mut self, block: &Block<'_>, coeffs: &[[[i32; 16]; 4]; 3]) {
        // Each transform predicts from the preceding reconstructed samples.
        let residual = self.residual.as_mut().unwrap();
        let count = if self.mono { 1 } else { 3 };
        for (plane, plane_coeffs) in coeffs[..count].iter().enumerate() {
            let mut idx = 0;
            for y in (block.y..block.y + MIN_BLOCK).step_by(TRANSFORM) {
                for x in (block.x..block.x + MIN_BLOCK).step_by(TRANSFORM) {
                    residual.write_coeffs(&mut self.writer, plane, x, y, &plane_coeffs[idx]);
                    idx += 1;
                }
            }
        }
    }
}

pub(super) struct DeferredTile<'a> {
    pub(super) tile: Tile<'a>,
    pub(super) sb_cols: usize,
    pub(super) sb_rows: usize,
    pub(super) ops: Vec<Vec<PartitionOp>>,
    pub(super) source: Arc<SourcePlanes>,
    pub(super) recon: Vec<[u16; 3]>,
    pub(super) blocks: Vec<EncodedBlock>,
    pub(super) coded_width: usize,
    pub(super) coded_height: usize,
}

impl<'a> DeferredTile<'a> {
    pub(super) fn finish(mut self, restoration: Option<&read_lossy::filters::RestorationPlan>) -> Vec<u8> {
        let mut lr_coder = restoration
            .map(|plan| read_lossy::filters::LrCoder::new(plan.clone(), self.tile.mono));
        let mut iter = self.ops.into_iter();
        for sy in 0..self.sb_rows {
            for sx in 0..self.sb_cols {
                if let Some(lr) = &mut lr_coder {
                    lr.write_sb(&mut self.tile.writer, sx, sy);
                }
                if let Some(quantizers) = &mut self.tile.superblock_q {
                    quantizers.advance();
                }
                let ops = iter.next().unwrap();
                self.tile.write_superblock_ops(ops);
            }
        }
        self.tile.writer.finish()
    }
}

