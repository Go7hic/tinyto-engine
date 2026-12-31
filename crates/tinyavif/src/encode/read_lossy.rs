//! Intra-only 4:4:4 and monochrome readback for the native still encoder (single and multi-tile).

pub(super) mod filters;

use super::{
    aq, frame_header, probability, quant::QuantizedTile, range::RangeReader, read_lossless,
    read_partition::PartitionReader, segments::SegmentReader, sequence_header, ChromaQuantizers,
    Coding, ColorFormat, ColorPrimaries, EncodedBlock, LoopFilters, Mode, Partition,
    PhotoMatrixLevel, Search, TileGrid, MAX_FRAME_SIDE, MIN_BLOCK, SUPERBLOCK,
};
use crate::{
    sequence::{Bits, Settings},
    DecodeError, WriteError,
};
use filters::{Cdef, Filters, LrCoder, RestorationPlan};

pub(crate) fn decode(
    settings: &Settings,
    sequence: &[u8],
    frame: &[u8],
    depth: u8,
    primaries: ColorPrimaries,
    matrix: u16,
) -> Result<Vec<[u16; 3]>, DecodeError> {
    let format = match (depth, matrix) {
        (8, 1) => ColorFormat::Yuv444,
        (10, 1) => ColorFormat::Bt709Ten,
        (10, 6) => ColorFormat::Bt601Ten,
        _ => return Err(DecodeError::Unsupported),
    };
    decode_with_format(settings, sequence, frame, depth, primaries, format)
}

pub(crate) fn decode_mono(
    settings: &Settings,
    sequence: &[u8],
    frame: &[u8],
) -> Result<Vec<u8>, DecodeError> {
    if !settings.monochrome {
        return Err(DecodeError::Unsupported);
    }
    let samples = decode_with_format(
        settings,
        sequence,
        frame,
        8,
        ColorPrimaries::Bt709,
        ColorFormat::Mono8,
    )?;
    let mut alpha = Vec::new();
    alpha
        .try_reserve_exact(samples.len())
        .map_err(|_| DecodeError::Allocation)?;
    alpha.extend(samples.into_iter().map(|sample| sample[0] as u8));
    Ok(alpha)
}

fn decode_with_format(
    settings: &Settings,
    sequence: &[u8],
    frame: &[u8],
    depth: u8,
    primaries: ColorPrimaries,
    format: ColorFormat,
) -> Result<Vec<[u16; 3]>, DecodeError> {
    let mono = format.monochrome();
    let (width, height) = (settings.width as usize, settings.height as usize);
    let (sb_cols, sb_rows) = (width.div_ceil(SUPERBLOCK), height.div_ceil(SUPERBLOCK));
    if !(1..=MAX_FRAME_SIDE).contains(&width)
        || !(1..=MAX_FRAME_SIDE).contains(&height)
        || sequence
            != sequence_header(
                settings.width,
                settings.height,
                format,
                primaries,
                settings.cdef,
                settings.restoration,
                settings.separate_uv,
            )
    {
        return Err(DecodeError::Unsupported);
    }
    if !mono && depth == 8 && !settings.cdef && !settings.restoration && !settings.separate_uv {
        let grid = TileGrid::for_frame(width, height);
        let palette = frame_header(
            grid,
            0,
            false,
            None,
            &LoopFilters::new(0, None),
            Search::Baseline,
            false,
        );
        if let Some(body) = frame.strip_prefix(palette.as_slice()) {
            return read_lossless::decode_palette(width, height, grid, body);
        }
    }

    let (mut header, grid, tile_size_bytes, body) = Header::read(settings, frame, sb_cols, sb_rows)
        .map_err(|error| {
            if error == WriteError::Sample {
                DecodeError::Bitstream
            } else {
                DecodeError::Unsupported
            }
        })?;
    let tiles = grid.split_tiles(body, tile_size_bytes)?;
    let padded = [
        width.next_multiple_of(MIN_BLOCK),
        height.next_multiple_of(MIN_BLOCK),
    ];
    let (mut pixels, blocks) = if grid.num_tiles() == 1 {
        let tile = Tile::new(width, height, format, &header, tiles[0]).read_tile()?;
        header.filters.restoration = tile.restoration;
        (tile.pixels, tile.blocks)
    } else {
        if header.restoration_cfg.is_some() {
            return Err(DecodeError::Unsupported);
        }
        let mut full_pixels = Vec::new();
        full_pixels
            .try_reserve_exact(padded[0] * padded[1])
            .map_err(|_| DecodeError::Allocation)?;
        full_pixels.resize(padded[0] * padded[1], [0; 3]);
        let block_stride = padded[0] / MIN_BLOCK;
        let block_rows = padded[1] / MIN_BLOCK;
        let mut full_blocks = vec![EncodedBlock::default(); block_stride * block_rows];
        let mut tile_index = 0;
        for tr in 0..grid.tile_rows {
            let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
            let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(height - y0);
            for tc in 0..grid.tile_cols {
                let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
                let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(width - x0);
                let tile =
                    Tile::new(tile_w, tile_h, format, &header, tiles[tile_index]).read_tile()?;
                let [tw_pad, th_pad] = tile.padded;
                for row in 0..th_pad {
                    let src = row * tw_pad;
                    let dst = (y0 + row) * padded[0] + x0;
                    full_pixels[dst..dst + tw_pad]
                        .copy_from_slice(&tile.pixels[src..src + tw_pad]);
                }
                let t_bcols = tw_pad / MIN_BLOCK;
                let t_brows = th_pad / MIN_BLOCK;
                for brow in 0..t_brows {
                    let src = brow * t_bcols;
                    let dst = (y0 / MIN_BLOCK + brow) * block_stride + x0 / MIN_BLOCK;
                    full_blocks[dst..dst + t_bcols]
                        .copy_from_slice(&tile.blocks[src..src + t_bcols]);
                }
                tile_index += 1;
            }
        }
        (full_pixels, full_blocks)
    };
    header
        .filters
        .apply(&mut pixels, [width, height], padded, depth, &blocks)?;
    let stride = padded[0];
    if width != stride {
        for y in 1..height {
            pixels.copy_within(y * stride..y * stride + width, y * width);
        }
    }
    pixels.truncate(width * height);
    Ok(pixels)
}

#[derive(Clone, Copy)]
struct LrHeaderConfig {
    unit_size: usize,
    enabled: [bool; 3],
}

struct Header {
    qindex: u8,
    quantizers: ChromaQuantizers,
    matrices: [PhotoMatrixLevel; 2],
    segments: Option<SegmentReader>,
    delta: Option<aq::DeltaReader>,
    filters: Filters,
    restoration_cfg: Option<LrHeaderConfig>,
}

impl Header {
    fn read<'a>(
        settings: &Settings,
        frame: &'a [u8],
        sb_cols: usize,
        sb_rows: usize,
    ) -> Result<(Self, TileGrid, usize, &'a [u8]), WriteError> {
        let mut bits = Bits::new(frame);
        // Reduced still header with CDF adaptation, fixed display size, and uniform tiles.
        if bits.get(3)? != 0 {
            return Err(WriteError::UnsupportedSequence);
        }
        let (grid, tile_size_bytes) = TileGrid::read_tile_info(&mut bits, sb_cols, sb_rows)?;
        let qindex = bits.get(8)? as u8;
        if qindex == 0 || read_quantizer_delta(&mut bits)? != 0 {
            return Err(WriteError::UnsupportedSequence);
        }
        let mono = settings.monochrome;
        let quantizers = if mono {
            ChromaQuantizers {
                dc: [0, 0],
                ac: [0, 0],
            }
        } else {
            let separate = settings.separate_uv && bits.flag()?;
            let (u_dc, u_ac) = (
                read_quantizer_delta(&mut bits)?,
                read_quantizer_delta(&mut bits)?,
            );
            let (v_dc, v_ac) = if separate {
                (
                    read_quantizer_delta(&mut bits)?,
                    read_quantizer_delta(&mut bits)?,
                )
            } else {
                (u_dc, u_ac)
            };
            ChromaQuantizers {
                dc: [u_dc, v_dc],
                ac: [u_ac, v_ac],
            }
        };
        let matrices = if bits.flag()? {
            let y = bits.get(4)?;
            // AV1 §5.9.12: qm_u is always read when using_qmatrix == 1, even for monochrome.
            let uv = bits.get(4)?;
            if !mono && settings.separate_uv && bits.get(4)? != uv {
                return Err(WriteError::UnsupportedSequence);
            }
            [
                PhotoMatrixLevel::read(y).ok_or(WriteError::UnsupportedSequence)?,
                if mono {
                    PhotoMatrixLevel::Flat
                } else {
                    PhotoMatrixLevel::read(uv).ok_or(WriteError::UnsupportedSequence)?
                },
            ]
        } else {
            [PhotoMatrixLevel::Flat; 2]
        };
        let segments = if bits.flag()? {
            Some(SegmentReader::read_features(&mut bits, qindex)?)
        } else {
            None
        };
        let delta = if bits.flag()? {
            let shift = bits.get(2)?;
            if bits.flag()? || segments.is_some() {
                return Err(WriteError::UnsupportedSequence);
            }
            Some(aq::DeltaReader::new(qindex, shift))
        } else {
            None
        };

        let y_vertical = bits.get(6)? as u8;
        let y_horizontal = bits.get(6)? as u8;
        let [u, v] = if !mono && (y_vertical | y_horizontal != 0) {
            [bits.get(6)? as u8, bits.get(6)? as u8]
        } else {
            [0; 2]
        };
        let sharpness = bits.get(3)? as u8;
        if bits.flag()? {
            return Err(WriteError::UnsupportedSequence);
        }
        let cdef = if settings.cdef {
            let damping = bits.get(2)? as u8 + 3;
            if bits.get(2)? != 0 {
                return Err(WriteError::UnsupportedSequence);
            }
            let luma = [bits.get(4)? as u8, bits.get(2)? as u8];
            let chroma = if mono {
                [0, 0]
            } else {
                [bits.get(4)? as u8, bits.get(2)? as u8]
            };
            Some(Cdef {
                damping,
                luma,
                chroma,
            })
        } else {
            None
        };
        let restoration_cfg = if settings.restoration {
            let planes = if mono { 1 } else { 3 };
            let mut enabled = [false; 3];
            for p in 0..planes {
                match bits.get(2)? {
                    0 => enabled[p] = false,
                    2 => enabled[p] = true,
                    _ => return Err(WriteError::UnsupportedSequence),
                }
            }
            if enabled[0] || enabled[1] || enabled[2] {
                let shift = if bits.flag()? {
                    1 + usize::from(bits.flag()?)
                } else {
                    0
                };
                Some(LrHeaderConfig {
                    unit_size: 64usize << shift,
                    enabled,
                })
            } else {
                None
            }
        } else {
            None
        };
        if bits.get(2)? != 1 {
            return Err(WriteError::UnsupportedSequence);
        }
        Ok((
            Self {
                qindex,
                quantizers,
                matrices,
                segments,
                delta,
                filters: Filters {
                    levels: [y_vertical, y_horizontal, u, v],
                    sharpness,
                    cdef,
                    restoration: None,
                },
                restoration_cfg,
            },
            grid,
            tile_size_bytes,
            bits.byte_aligned_body()?,
        ))
    }
}

fn read_quantizer_delta(bits: &mut Bits<'_>) -> Result<i8, WriteError> {
    if bits.flag()? {
        Ok(bits.signed(7)? as i8)
    } else {
        Ok(0)
    }
}

struct DecodedTile {
    padded: [usize; 2],
    pixels: Vec<[u16; 3]>,
    blocks: Vec<EncodedBlock>,
    restoration: Option<RestorationPlan>,
}

struct Tile<'a> {
    width: usize,
    height: usize,
    padded: [usize; 2],
    mono: bool,
    reader: RangeReader<'a>,
    blocks: Vec<EncodedBlock>,
    reconstruction: Box<QuantizedTile>,
    segments: Option<SegmentReader>,
    delta: Option<aq::DeltaReader>,
    current_qindex: u8,
    partitions: PartitionReader,
    skip: [[u16; 3]; 3],
    luma: [[[u16; 14]; 5]; 5],
    chroma: [[u16; 15]; 13],
    angle: [[u16; 8]; 8],
    restoration: Option<LrCoder>,
}

impl<'a> Tile<'a> {
    fn new(
        width: usize,
        height: usize,
        format: ColorFormat,
        header: &Header,
        bits: &'a [u8],
    ) -> Self {
        let padded = [
            width.next_multiple_of(MIN_BLOCK),
            height.next_multiple_of(MIN_BLOCK),
        ];
        Self {
            width,
            height,
            padded,
            mono: format.monochrome(),
            reader: RangeReader::new(bits),
            blocks: vec![EncodedBlock::default(); padded[0] * padded[1] / MIN_BLOCK.pow(2)],
            reconstruction: Box::new(QuantizedTile::for_readback(
                padded[0],
                padded[1],
                width,
                height,
                header.qindex,
                format,
                header.quantizers,
                header.matrices,
            )),
            segments: header.segments.clone(),
            delta: header.delta.clone(),
            current_qindex: header.qindex,
            partitions: PartitionReader::new(),
            skip: probability::SKIP,
            luma: probability::LUMA,
            chroma: probability::CHROMA_WITH_CFL,
            angle: probability::ANGLE,
            restoration: header.restoration_cfg.map(|cfg| {
                LrCoder::new(
                    RestorationPlan::empty(width, height, cfg.unit_size, cfg.enabled),
                    format.monochrome(),
                )
            }),
        }
    }

    fn read_tile(mut self) -> Result<DecodedTile, DecodeError> {
        for (sy, y) in (0..self.height).step_by(SUPERBLOCK).enumerate() {
            for (sx, x) in (0..self.width).step_by(SUPERBLOCK).enumerate() {
                if !self.reader.has_data() {
                    return Err(DecodeError::Bitstream);
                }
                if let Some(lr) = &mut self.restoration {
                    lr.read_sb(&mut self.reader, sx, sy);
                }
                self.partition(x, y, SUPERBLOCK)?;
            }
        }
        if !self.reader.trailing_bits() {
            return Err(DecodeError::Bitstream);
        }
        Ok(DecodedTile {
            padded: self.padded,
            pixels: self.reconstruction.into_pixels()?,
            blocks: self.blocks,
            restoration: self.restoration.map(|lr| lr.plan),
        })
    }

    fn cell(&self, x: usize, y: usize) -> usize {
        y / MIN_BLOCK * (self.padded[0] / MIN_BLOCK) + x / MIN_BLOCK
    }

    fn neighbors(&self, x: usize, y: usize) -> [EncodedBlock; 2] {
        let above = (y != 0).then(|| self.blocks[self.cell(x, y - 1)]);
        let left = (x != 0).then(|| self.blocks[self.cell(x - 1, y)]);
        [above.unwrap_or_default(), left.unwrap_or_default()]
    }

    fn partition(&mut self, x: usize, y: usize, side: usize) -> Result<(), DecodeError> {
        if x >= self.width || y >= self.height {
            return Ok(());
        }
        let half = side / 2;
        let neighbors = self.neighbors(x, y);
        match self.partitions.read(
            &mut self.reader,
            neighbors,
            side,
            [y + half < self.padded[1], x + half < self.padded[0]],
        )? {
            Partition::Keep
                if side <= 32 && x + side <= self.padded[0] && y + side <= self.padded[1] =>
            {
                self.block(x, y, side, neighbors)?;
            }
            Partition::Split if side > MIN_BLOCK => {
                for [offset_x, offset_y] in [[0, 0], [half, 0], [0, half], [half, half]] {
                    self.partition(x + offset_x, y + offset_y, half)?;
                }
            }
            _ => return Err(DecodeError::Unsupported),
        }
        Ok(())
    }

    fn block(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        [above, left]: [EncodedBlock; 2],
    ) -> Result<(), DecodeError> {
        let near_skip = usize::from(above.skip) + usize::from(left.skip);
        let skip = self.reader.symbol(&mut self.skip[near_skip]) != 0;
        let above_left = (x != 0 && y != 0).then(|| self.blocks[self.cell(x - 1, y - 1)].segment);
        if let Some(delta) = &mut self.delta {
            if (x | y) % SUPERBLOCK == 0 {
                self.current_qindex = delta.read_superblock(&mut self.reader);
            }
        }
        let (segment, qindex) = if let Some(segments) = &mut self.segments {
            segments.read_id(
                &mut self.reader,
                [
                    above_left,
                    (y != 0).then_some(above.segment),
                    (x != 0).then_some(left.segment),
                ],
                skip,
            )?
        } else {
            (0, self.current_qindex)
        };
        let symbol = self
            .reader
            .symbol(&mut self.luma[above.luma.luma_context()][left.luma.luma_context()]);
        let (luma, luma_angle_delta) = self.mode(symbol, [x, y])?;
        let (alphas, chroma, chroma_angle_delta) = if self.mono {
            ([0; 2], Mode::Dc, 0)
        } else {
            if luma as usize >= self.chroma.len() {
                return Err(DecodeError::Unsupported);
            }
            let uv_symbol = self.reader.symbol(&mut self.chroma[luma as usize]);
            let alphas = if uv_symbol == 13 {
                self.reconstruction.read_alphas(&mut self.reader)
            } else {
                [0; 2]
            };
            let (chroma, chroma_angle_delta) = if uv_symbol == 13 {
                (Mode::Dc, 0)
            } else {
                self.mode(uv_symbol, [x, y])?
            };
            (alphas, chroma, chroma_angle_delta)
        };
        self.reconstruction.set_qindex(qindex);
        self.reconstruction.read_transform(
            &mut self.reader,
            [x, y],
            side,
            Coding {
                segment,
                luma,
                luma_angle_delta,
                chroma,
                chroma_angle_delta,
                skip,
                ..Coding::default()
            },
            alphas,
        )?;
        let state = EncodedBlock {
            segment,
            width: side,
            height: side,
            luma,
            skip,
            ..EncodedBlock::default()
        };
        for row in (y..y + side).step_by(MIN_BLOCK) {
            let start = self.cell(x, row);
            self.blocks[start..start + side / MIN_BLOCK].fill(state);
        }
        Ok(())
    }

    fn mode(&mut self, symbol: usize, [x, y]: [usize; 2]) -> Result<(Mode, i8), DecodeError> {
        let both = x != 0 && y != 0;
        let mode = match symbol {
            0 => Mode::Dc,
            1 if y != 0 => Mode::Vertical,
            2 if x != 0 => Mode::Horizontal,
            3 if y != 0 => Mode::D45,
            4 if both => Mode::D135,
            5 if both => Mode::D113,
            6 if both => Mode::D157,
            7 if x != 0 => Mode::D203,
            8 if y != 0 => Mode::D67,
            9 if both => Mode::Smooth,
            10 if both => Mode::SmoothVertical,
            11 if both => Mode::SmoothHorizontal,
            12 if both => Mode::Paeth,
            _ => return Err(DecodeError::Unsupported),
        };
        let angle = mode.angle_context().map_or(0, |context| {
            self.reader.symbol(&mut self.angle[context]) as i8 - 3
        });
        if angle != 0 {
            let valid = match mode {
                Mode::D45 | Mode::D67 => y != 0,
                Mode::D203 => x != 0,
                Mode::Vertical if angle < 0 => y != 0,
                Mode::Horizontal if angle > 0 => x != 0,
                _ => both,
            };
            if !valid {
                return Err(DecodeError::Unsupported);
            }
        }
        Ok((mode, angle))
    }
}
