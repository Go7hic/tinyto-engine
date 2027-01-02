use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ColorFormat {
    Rgb,
    Yuv444,
    Bt601Ten,
    Bt709Ten,
    Mono8,
}

impl ColorFormat {
    pub(super) fn ten_bit(self) -> bool {
        matches!(self, Self::Bt601Ten | Self::Bt709Ten)
    }

    pub(crate) fn monochrome(self) -> bool {
        self == Self::Mono8
    }

    pub(super) fn matrix(self) -> u32 {
        match self {
            Self::Rgb => 0,
            Self::Bt601Ten => 6,
            _ => 1,
        }
    }

    pub(super) fn yuv(self, gbr: [u8; 3]) -> [i32; 3] {
        if self == Self::Mono8 {
            return [i32::from(gbr[0]), 128, 128];
        }
        let coefficients = match self {
            Self::Bt601Ten => [
                [4899, 9617, 1868],
                [-2765, -5427, 8192],
                [8192, -6860, -1332],
            ],
            Self::Bt709Ten => [
                [3483, 11718, 1183],
                [-1877, -6315, 8192],
                [8192, -7441, -751],
            ],
            _ => return rgb_to_yuv(gbr),
        };
        // Convert at the coded precision, with no intermediate 8-bit YCbCr.
        let [g, b, r] = gbr.map(i32::from);
        // Reduce 1023/255 to 341/85. The largest weighted numerator,
        // including the chroma center and rounding, fits in i32.
        const DIVISOR: i32 = 85 * 16384;
        std::array::from_fn(|plane| {
            let [kr, kg, kb] = coefficients[plane];
            let raw = kr * r + kg * g + kb * b;
            let offset = if plane == 0 { 0 } else { 512 };
            ((raw * 341 + DIVISOR * offset + DIVISOR / 2) / DIVISOR).clamp(0, 1023)
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Search {
    Baseline,
    Palette,
    Photo {
        options: PhotoSearchOptions,
        blocks: PhotoBlockOptions,
        residual: PhotoResidualOptions,
        chroma: PhotoChromaSearchOptions,
        chroma_angle_rate: Option<NonZeroU8>,
        chroma_ac_deltas: Option<[i8; 2]>,
    },
}

impl Search {
    pub(super) fn photo(self) -> Option<PhotoSearchOptions> {
        match self {
            Self::Photo { options, .. } => Some(options),
            _ => None,
        }
    }

    pub(super) fn chroma(self) -> PhotoChromaSearchOptions {
        match self {
            Self::Photo { chroma, .. } => chroma,
            _ => PhotoChromaSearchOptions {
                prediction: PhotoPredictionOptions {
                    max_color_span: 0,
                    luma_angle_rate: None,
                },
                spatial_rate: None,
                dc_deltas: [0; 2],
            },
        }
    }

    pub(super) fn chroma_dc_deltas(self) -> [i8; 2] {
        self.chroma().dc_deltas.map(|delta| delta.clamp(-64, 63))
    }

    pub(super) fn chroma_quantizers(self, qindex: u8) -> ChromaQuantizers {
        let ac = match self {
            Self::Photo {
                chroma_ac_deltas: Some(deltas),
                ..
            } => deltas.map(|delta| delta.clamp(-64, 63)),
            _ => [chroma_ac_delta(qindex) as i8; 2],
        };
        ChromaQuantizers {
            dc: self.chroma_dc_deltas(),
            ac,
        }
    }

    pub(super) fn matrices(self) -> [PhotoMatrixLevel; 2] {
        self.photo()
            .map_or([PhotoMatrixLevel::Flat; 2], |options| options.matrices)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ChromaQuantizers {
    pub(super) dc: [i8; 2],
    pub(super) ac: [i8; 2],
}

impl ChromaQuantizers {
    pub(super) fn separate_uv(self) -> bool {
        self.dc[0] != self.dc[1] || self.ac[0] != self.ac[1]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileGrid {
    pub(crate) sb_cols: usize,
    pub(crate) sb_rows: usize,
    pub(crate) cols_log2: u32,
    pub(crate) rows_log2: u32,
    pub(crate) tile_width_sb: usize,
    pub(crate) tile_height_sb: usize,
    pub(crate) tile_cols: usize,
    pub(crate) tile_rows: usize,
}

pub(super) fn tile_log2(blk_size: usize, target: usize) -> u32 {
    let mut k = 0u32;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

impl TileGrid {
    pub(crate) fn for_frame(width: usize, height: usize) -> Self {
        let sb_cols = width.div_ceil(SUPERBLOCK);
        let sb_rows = height.div_ceil(SUPERBLOCK);
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, sb_cols * sb_rows));
        let mut cols_log2 = min_log2_cols;
        let mut rows_log2 = min_log2_tiles.saturating_sub(cols_log2);
        if rows_log2 > max_log2_rows {
            cols_log2 = (cols_log2 + rows_log2 - max_log2_rows).min(max_log2_cols);
            rows_log2 = max_log2_rows;
        }
        let (tile_width_sb, tile_height_sb) = loop {
            let tw = (sb_cols + (1usize << cols_log2) - 1) >> cols_log2;
            let th = (sb_rows + (1usize << rows_log2) - 1) >> rows_log2;
            if tw <= max_tile_width_sb && tw * th <= MAX_TILE_SUPERBLOCKS {
                break (tw, th);
            }
            if rows_log2 < max_log2_rows {
                rows_log2 += 1;
            } else if cols_log2 < max_log2_cols {
                cols_log2 += 1;
            } else {
                break (tw, th);
            }
        };
        let tile_cols = sb_cols.div_ceil(tile_width_sb);
        let tile_rows = sb_rows.div_ceil(tile_height_sb);
        Self {
            sb_cols,
            sb_rows,
            cols_log2,
            rows_log2,
            tile_width_sb,
            tile_height_sb,
            tile_cols,
            tile_rows,
        }
    }

    pub(crate) fn num_tiles(self) -> usize {
        self.tile_cols * self.tile_rows
    }

    pub(super) fn write_tile_info(self, bits: &mut Bits) {
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, self.sb_cols);
        let max_log2_cols = tile_log2(1, self.sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, self.sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, self.sb_cols * self.sb_rows));
        let min_log2_rows = min_log2_tiles.saturating_sub(self.cols_log2);

        bits.write(1, 1); // Uniform tile spacing.
        let mut k = min_log2_cols;
        while k < max_log2_cols {
            if k < self.cols_log2 {
                bits.write(1, 1);
                k += 1;
            } else {
                bits.write(0, 1);
                break;
            }
        }
        let mut k = min_log2_rows;
        while k < max_log2_rows {
            if k < self.rows_log2 {
                bits.write(1, 1);
                k += 1;
            } else {
                bits.write(0, 1);
                break;
            }
        }
        if self.cols_log2 > 0 || self.rows_log2 > 0 {
            bits.write(0, self.rows_log2 + self.cols_log2); // context_update_tile_id = 0
            bits.write(3, 2); // tile_size_bytes_minus_1 = 3 (4-byte LE sizes)
        }
    }

    pub(crate) fn read_tile_info(
        bits: &mut HeaderBits<'_>,
        sb_cols: usize,
        sb_rows: usize,
    ) -> Result<(Self, usize), WriteError> {
        if !bits.flag()? {
            return Err(WriteError::UnsupportedSequence);
        }
        let max_tile_width_sb = MAX_TILE_SIDE / SUPERBLOCK;
        let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles =
            min_log2_cols.max(tile_log2(MAX_TILE_SUPERBLOCKS, sb_cols * sb_rows));
        let mut cols_log2 = min_log2_cols;
        while cols_log2 < max_log2_cols && bits.flag()? {
            cols_log2 += 1;
        }
        let min_log2_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_rows;
        while rows_log2 < max_log2_rows && bits.flag()? {
            rows_log2 += 1;
        }
        let tile_width_sb = (sb_cols + (1usize << cols_log2) - 1) >> cols_log2;
        let tile_height_sb = (sb_rows + (1usize << rows_log2) - 1) >> rows_log2;
        if tile_width_sb > max_tile_width_sb || tile_width_sb * tile_height_sb > MAX_TILE_SUPERBLOCKS
        {
            return Err(WriteError::UnsupportedSequence);
        }
        let tile_size_bytes = if cols_log2 > 0 || rows_log2 > 0 {
            let _context_update_tile_id = bits.get((rows_log2 + cols_log2) as usize)?;
            bits.get(2)? as usize + 1
        } else {
            0
        };
        let tile_cols = sb_cols.div_ceil(tile_width_sb);
        let tile_rows = sb_rows.div_ceil(tile_height_sb);
        Ok((
            Self {
                sb_cols,
                sb_rows,
                cols_log2,
                rows_log2,
                tile_width_sb,
                tile_height_sb,
                tile_cols,
                tile_rows,
            },
            tile_size_bytes,
        ))
    }

    pub(crate) fn split_tiles<'a>(
        self,
        mut body: &'a [u8],
        tile_size_bytes: usize,
    ) -> Result<Vec<&'a [u8]>, DecodeError> {
        let total = self.num_tiles();
        if total == 1 {
            return Ok(vec![body]);
        }
        let (&flag_byte, rest) = body.split_first().ok_or(DecodeError::Bitstream)?;
        if flag_byte != 0 {
            return Err(DecodeError::Unsupported);
        }
        body = rest;
        let mut tiles = Vec::with_capacity(total);
        for index in 0..total {
            if index + 1 == total {
                if body.is_empty() {
                    return Err(DecodeError::Bitstream);
                }
                tiles.push(body);
            } else {
                let (len_bytes, rest) = body
                    .split_at_checked(tile_size_bytes)
                    .ok_or(DecodeError::Bitstream)?;
                let mut raw = 0u32;
                for (i, &b) in len_bytes.iter().enumerate() {
                    raw |= u32::from(b) << (8 * i);
                }
                let len = (raw as usize)
                    .checked_add(1)
                    .ok_or(DecodeError::Bitstream)?;
                let (tile, next) = rest.split_at_checked(len).ok_or(DecodeError::Bitstream)?;
                tiles.push(tile);
                body = next;
            }
        }
        Ok(tiles)
    }
}

pub(super) fn encode_still(
    picture: Picture<'_>,
    qindex: u8,
    format: ColorFormat,
    search: Search,
) -> Result<Vec<u8>, EncodeError> {
    let sample = encode_av1_sample(picture, qindex, format, ColorPrimaries::Bt709, search)?;
    write_av1_still(&sample).map_err(EncodeError::Container)
}

pub(super) fn encode_av1_sample(
    picture: Picture<'_>,
    qindex: u8,
    format: ColorFormat,
    primaries: ColorPrimaries,
    search: Search,
) -> Result<Vec<u8>, EncodeError> {
    let grid = TileGrid::for_frame(picture.width, picture.height);
    let mono = format.monochrome();
    let refinement = (qindex != 0)
        .then(|| search.photo().and_then(|options| options.refinement))
        .flatten();
    let adaptive = qindex != 0
        && refinement.is_none()
        && search
            .photo()
            .is_some_and(|options| options.coding.quantization.adaptive_quantization != 0);
    let mut filters = LoopFilters::new(qindex, refinement);
    let frame = if grid.num_tiles() == 1 {
        let optimize_filters = qindex != 0 && matches!(search, Search::Photo { .. });
        let tile = if optimize_filters {
            let mut deferred = Tile::new(picture, qindex, search, format).analyze_wavefront();
            let depth = if format.ten_bit() { 10 } else { 8 };
            filters = read_lossy::filters::optimize_loop_filters(
                &deferred.source,
                &mut deferred.recon,
                &deferred.blocks,
                [picture.width, picture.height],
                [deferred.coded_width, deferred.coded_height],
                depth,
                qindex,
                filters,
            );
            deferred.finish(filters.restoration.as_ref())
        } else {
            Tile::new(picture, qindex, search, format).encode()
        };
        let mut frame = frame_header(grid, qindex, adaptive, refinement, &filters, search, mono);
        frame.extend_from_slice(&tile);
        frame
    } else {
        let mut frame = frame_header(grid, qindex, adaptive, refinement, &filters, search, mono);
        frame.push(0); // tile_start_and_end_present_flag = 0 + 7 alignment zero bits
        let total = grid.num_tiles();
        let mut tile_specs = Vec::with_capacity(total);
        for tr in 0..grid.tile_rows {
            let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
            let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(picture.height - y0);
            for tc in 0..grid.tile_cols {
                let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
                let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(picture.width - x0);
                tile_specs.push((x0, y0, tile_w, tile_h));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let tiles: Vec<Vec<u8>> = tile_specs
            .into_par_iter()
            .map(|(x0, y0, tile_w, tile_h)| {
                let sub = picture.tile(x0, y0, tile_w, tile_h);
                Tile::new(sub, qindex, search, format).encode()
            })
            .collect();
        #[cfg(target_arch = "wasm32")]
        let tiles: Vec<Vec<u8>> = tile_specs
            .into_iter()
            .map(|(x0, y0, tile_w, tile_h)| {
                let sub = picture.tile(x0, y0, tile_w, tile_h);
                Tile::new(sub, qindex, search, format).encode()
            })
            .collect();
        for (index, tile) in tiles.iter().enumerate() {
            if index + 1 < total {
                let size_minus_1 = tile
                    .len()
                    .checked_sub(1)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or(EncodeError::Container(WriteError::FileTooLarge))?;
                frame.extend_from_slice(&size_minus_1.to_le_bytes());
            }
            frame.extend_from_slice(tile);
        }
        frame
    };
    let mut sample = Vec::with_capacity(frame.len() + 24);
    let sequence = sequence_header(
        picture.width as u32,
        picture.height as u32,
        format,
        primaries,
        filters.cdef,
        filters.restoration.is_some(),
        !mono && search.chroma_quantizers(qindex).separate_uv(),
    );
    obu(&mut sample, 1, &sequence);
    obu(&mut sample, 6, &frame);
    Ok(sample)
}

pub(super) fn obu(output: &mut Vec<u8>, kind: u8, payload: &[u8]) {
    output.push((kind << 3) | 2);
    let mut left = payload.len();
    while left >= 128 {
        output.push(((left & 127) as u8) | 128);
        left >>= 7;
    }
    output.push(left as u8);
    output.extend_from_slice(payload);
}

#[derive(Default)]
pub(super) struct Bits {
    pub(super) bytes: Vec<u8>,
    pub(super) bit: u8,
}

impl Bits {
    pub(super) fn write(&mut self, value: u32, count: u32) {
        debug_assert!(count == 32 || value < 1 << count);
        for shift in (0..count).rev() {
            if self.bit == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= (((value >> shift) & 1) as u8) << (7 - self.bit);
            self.bit = (self.bit + 1) & 7;
        }
    }

    pub(super) fn write_quantizer_delta(&mut self, delta: i8) {
        self.write(u32::from(delta != 0), 1);
        if delta != 0 {
            self.write(u32::from(delta as u8 & 127), 7);
        }
    }
}

pub(super) fn sequence_header(
    width: u32,
    height: u32,
    format: ColorFormat,
    primaries: ColorPrimaries,
    cdef: bool,
    restoration: bool,
    separate_uv: bool,
) -> Vec<u8> {
    let mut bits = Bits::default();
    let width_bits = (32 - (width - 1).leading_zeros()).max(1);
    let height_bits = (32 - (height - 1).leading_zeros()).max(1);
    let area = u64::from(width) * u64::from(height);
    let level = if width.min(height) < 16 || width > 16384 || height > 8704 || area > 35_651_584 {
        31 // Annex A maximum parameters.
    } else if width > 8192 || height > 4352 || area > 8_912_896 {
        16 // Level 6.0.
    } else {
        13 // Level 5.1.
    };
    let mono = format.monochrome();
    bits.write(if mono { 0 } else { 1 }, 3); // Profile 0 (Main) for monochrome, 1 (High) for 4:4:4.
    bits.write(3, 2); // Still picture and reduced still-picture header.
    bits.write(level, 5);
    bits.write(width_bits - 1, 4);
    bits.write(height_bits - 1, 4);
    bits.write(width - 1, width_bits);
    bits.write(height - 1, height_bits);
    bits.write(0, 4); // 64×64 superblocks; no intra filters or superresolution.
    bits.write(u32::from(cdef), 1);
    bits.write(u32::from(restoration), 1);
    bits.write(u32::from(format.ten_bit()), 1);
    if mono {
        bits.write(1, 1); // mono_chrome = 1
        bits.write(0, 1); // color_description_present_flag = 0 (unspecified CICP for alpha)
        bits.write(1, 1); // color_range = 1 (full range)
    } else {
        bits.write(1, 1); // Explicit CICP color description.
        bits.write(primaries.code(), 8);
        bits.write(13, 8); // sRGB transfer.
        bits.write(format.matrix(), 8);
        if !(format == ColorFormat::Rgb && primaries == ColorPrimaries::Bt709) {
            bits.write(1, 1); // Full range.
        }
        bits.write(u32::from(separate_uv), 1);
    }
    bits.write(0, 1); // No film grain.
    bits.write(1, 1); // Trailing bits for the sequence header OBU.
    bits.bytes
}

#[derive(Clone)]
pub(in crate::encode) struct LoopFilters {
    pub(in crate::encode) y_v: u32,
    pub(in crate::encode) y_h: u32,
    pub(in crate::encode) u: u32,
    pub(in crate::encode) v: u32,
    pub(in crate::encode) sharpness: u32,
    pub(in crate::encode) cdef: bool,
    pub(in crate::encode) cdef_damping: u32,
    pub(in crate::encode) cdef_y_pri: u32,
    pub(in crate::encode) cdef_y_sec: u32,
    pub(in crate::encode) cdef_uv_pri: u32,
    pub(in crate::encode) cdef_uv_sec: u32,
    pub(in crate::encode) restoration: Option<read_lossy::filters::RestorationPlan>,
}

impl LoopFilters {
    pub(super) fn new(qindex: u8, refinement: Option<PhotoRefinement>) -> Self {
        let q = u32::from(qindex);
        let level = (q / 4).min(50);
        let u_percent =
            refinement.map_or(100, |options| u32::from(options.chroma_u_deblock_percent));
        Self {
            y_v: level,
            y_h: level,
            u: (level / 2 * u_percent / 100).min(63),
            v: level / 2,
            sharpness: 0,
            cdef: qindex != 0 && refinement.is_none_or(|options| options.cdef),
            cdef_damping: q / 64,
            cdef_y_pri: q / 21,
            cdef_y_sec: u32::from(q >= 64),
            cdef_uv_pri: q / 32,
            cdef_uv_sec: u32::from(q >= 96),
            restoration: None,
        }
    }
}

pub(super) fn frame_header(
    grid: TileGrid,
    qindex: u8,
    adaptive: bool,
    refinement: Option<PhotoRefinement>,
    filters: &LoopFilters,
    search: Search,
    mono: bool,
) -> Vec<u8> {
    let mut bits = Bits::default();
    bits.write(0, 1); // Adapt tile CDFs.
    bits.write(u32::from(qindex == 0), 1); // Screen tools for the lossless palette.
    if qindex == 0 {
        bits.write(1, 1); // Integer motion vectors.
    }
    bits.write(0, 1); // Render size is the coded size.
    if qindex == 0 {
        bits.write(0, 1); // No intra block copy.
    }
    grid.write_tile_info(&mut bits);
    bits.write(u32::from(qindex), 8);
    bits.write_quantizer_delta(0); // Luma DC.
    let separate_uv = if mono {
        false
    } else {
        let quantizers = search.chroma_quantizers(qindex);
        let [u_dc, v_dc] = quantizers.dc;
        let [u_ac, v_ac] = quantizers.ac;
        let separate_uv = quantizers.separate_uv();
        if separate_uv {
            bits.write(1, 1); // Separate deltas for U and V.
        }
        bits.write_quantizer_delta(u_dc);
        bits.write_quantizer_delta(u_ac);
        if separate_uv {
            bits.write_quantizer_delta(v_dc);
            bits.write_quantizer_delta(v_ac);
        }
        separate_uv
    };
    let matrix = search.matrices();
    let uses_matrix = if mono {
        matrix[0] != PhotoMatrixLevel::Flat
    } else {
        matrix != [PhotoMatrixLevel::Flat; 2]
    };
    bits.write(u32::from(uses_matrix), 1);
    if uses_matrix {
        let [y, uv] = matrix;
        bits.write(y as u32, 4);
        // AV1 §5.9.12: qm_u is always coded when using_qmatrix == 1, even for monochrome.
        bits.write(if mono { 0 } else { uv as u32 }, 4);
        if separate_uv {
            bits.write(uv as u32, 4);
        }
    }
    bits.write(u32::from(refinement.is_some()), 1);
    if let Some(options) = refinement {
        segments::Segments::write_header_features(&mut bits, qindex, options);
    }
    if qindex == 0 {
        bits.write(0, 1); // Default transform set. Lossless selects 4×4 WHT.
    } else {
        bits.write(u32::from(adaptive), 1); // Delta-Q present.
        if adaptive {
            bits.write(aq::SHIFT, 2);
            bits.write(0, 1); // No loop-filter deltas.
        }
        bits.write(filters.y_v, 6);
        bits.write(filters.y_h, 6);
        if !mono && (filters.y_v | filters.y_h) != 0 {
            bits.write(filters.u, 6);
            bits.write(filters.v, 6);
        }
        bits.write(filters.sharpness, 3);
        bits.write(0, 1); // Loop-filter delta flag.
        if filters.cdef {
            bits.write(filters.cdef_damping, 2); // CDEF damping minus three.
            bits.write(0, 2); // One strength shared by all superblocks.
            bits.write(filters.cdef_y_pri, 4); // Primary and secondary luma strength.
            bits.write(filters.cdef_y_sec, 2);
            if !mono {
                bits.write(filters.cdef_uv_pri, 4); // Primary and secondary chroma strength.
                bits.write(filters.cdef_uv_sec, 2);
            }
        }
        if let Some(lr) = &filters.restoration {
            let planes = if mono { 1 } else { 3 };
            for p in 0..planes {
                bits.write(if lr.enabled[p] { 2 } else { 0 }, 2);
            }
            if lr.any_enabled() {
                bits.write(u32::from(lr.unit_size > 64), 1);
                if lr.unit_size > 64 {
                    bits.write(u32::from(lr.unit_size > 128), 1);
                }
            }
        }
        bits.write(0, 1); // Largest available transform.
        bits.write(1, 1); // Reduced intra transform set.
    }
    bits.bytes
}

pub(super) fn chroma_ac_delta(qindex: u8) -> u8 {
    qindex / 8
}

