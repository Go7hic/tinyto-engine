//! Reconstruct lossless RGB, palette, and monochrome alpha frames written by the native still encoder.

use super::{
    frame_header, palette::PaletteCoder, probability, range::RangeReader,
    read_partition::PartitionReader, residual::ResidualCoder, sequence_header, ColorFormat,
    ColorPrimaries, EncodedBlock, LoopFilters, Mode, Partition, Search, TileGrid, MAX_FRAME_SIDE,
    MIN_BLOCK, SUPERBLOCK, TRANSFORM,
};
use crate::{sequence::Settings, DecodeError, RgbRaster};

pub(crate) fn decode(
    settings: &Settings,
    sequence: &[u8],
    frame: &[u8],
    primaries: ColorPrimaries,
) -> Result<RgbRaster, DecodeError> {
    let width = settings.width as usize;
    let height = settings.height as usize;
    if !(1..=MAX_FRAME_SIDE).contains(&width)
        || !(1..=MAX_FRAME_SIDE).contains(&height)
        || sequence
            != sequence_header(
                settings.width,
                settings.height,
                ColorFormat::Rgb,
                primaries,
                false,
                false,
                false,
            )
    {
        return Err(DecodeError::Unsupported);
    }
    let grid = TileGrid::for_frame(width, height);
    let still = frame_header(
        grid,
        0,
        false,
        None,
        &LoopFilters::new(0, None),
        Search::Baseline,
        false,
    );
    let body = frame
        .strip_prefix(still.as_slice())
        .ok_or(DecodeError::Unsupported)?;
    let tiles = grid.split_tiles(body, 4)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(width * height * 3)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(width * height * 3, 0);
    let mut tile_index = 0;
    for tr in 0..grid.tile_rows {
        let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
        let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(height - y0);
        for tc in 0..grid.tile_cols {
            let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
            let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(width - x0);
            let tile = Tile::new(tile_w, tile_h, false, tiles[tile_index])?.read()?;
            for (row_idx, row) in tile.pixels.chunks_exact(tile.coded_width).take(tile_h).enumerate()
            {
                let dst_row = ((y0 + row_idx) * width + x0) * 3;
                for (col_idx, &[g, b, r]) in row[..tile_w].iter().enumerate() {
                    let dst = dst_row + col_idx * 3;
                    samples[dst] = r;
                    samples[dst + 1] = g;
                    samples[dst + 2] = b;
                }
            }
            tile_index += 1;
        }
    }
    Ok(RgbRaster {
        width: settings.width,
        height: settings.height,
        samples,
    })
}

pub(crate) fn decode_mono(
    settings: &Settings,
    sequence: &[u8],
    frame: &[u8],
) -> Result<Vec<u8>, DecodeError> {
    let width = settings.width as usize;
    let height = settings.height as usize;
    if !settings.monochrome
        || !(1..=MAX_FRAME_SIDE).contains(&width)
        || !(1..=MAX_FRAME_SIDE).contains(&height)
        || sequence
            != sequence_header(
                settings.width,
                settings.height,
                ColorFormat::Mono8,
                ColorPrimaries::Bt709,
                false,
                false,
                false,
            )
    {
        return Err(DecodeError::Unsupported);
    }
    let grid = TileGrid::for_frame(width, height);
    let still = frame_header(
        grid,
        0,
        false,
        None,
        &LoopFilters::new(0, None),
        Search::Baseline,
        true,
    );
    let body = frame
        .strip_prefix(still.as_slice())
        .ok_or(DecodeError::Unsupported)?;
    let tiles = grid.split_tiles(body, 4)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(width * height)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(width * height, 0);
    let mut tile_index = 0;
    for tr in 0..grid.tile_rows {
        let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
        let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(height - y0);
        for tc in 0..grid.tile_cols {
            let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
            let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(width - x0);
            let tile = Tile::new(tile_w, tile_h, true, tiles[tile_index])?.read()?;
            for (row_idx, row) in tile.pixels.chunks_exact(tile.coded_width).take(tile_h).enumerate()
            {
                let dst_row = (y0 + row_idx) * width + x0;
                for (col_idx, &[a, _, _]) in row[..tile_w].iter().enumerate() {
                    samples[dst_row + col_idx] = a;
                }
            }
            tile_index += 1;
        }
    }
    Ok(samples)
}

pub(super) fn decode_palette(
    width: usize,
    height: usize,
    grid: TileGrid,
    body: &[u8],
) -> Result<Vec<[u16; 3]>, DecodeError> {
    let tiles = grid.split_tiles(body, 4)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(width * height)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(width * height, [0; 3]);
    let mut tile_index = 0;
    for tr in 0..grid.tile_rows {
        let y0 = tr * grid.tile_height_sb * SUPERBLOCK;
        let tile_h = (grid.tile_height_sb * SUPERBLOCK).min(height - y0);
        for tc in 0..grid.tile_cols {
            let x0 = tc * grid.tile_width_sb * SUPERBLOCK;
            let tile_w = (grid.tile_width_sb * SUPERBLOCK).min(width - x0);
            let tile = Tile::new(tile_w, tile_h, false, tiles[tile_index])?.read()?;
            for (row_idx, row) in tile.pixels.chunks_exact(tile.coded_width).take(tile_h).enumerate()
            {
                let dst_row = (y0 + row_idx) * width + x0;
                for (col_idx, pixel) in row[..tile_w].iter().enumerate() {
                    samples[dst_row + col_idx] = pixel.map(u16::from);
                }
            }
            tile_index += 1;
        }
    }
    Ok(samples)
}

struct Tile<'a> {
    width: usize,
    height: usize,
    coded_width: usize,
    coded_height: usize,
    mono: bool,
    pixels: Vec<[u8; 3]>,
    blocks: Vec<EncodedBlock>,
    reader: RangeReader<'a>,
    palette: PaletteCoder,
    residual: ResidualCoder,
    partitions: PartitionReader,
    skip: [[u16; 3]; 3],
    luma: [[[u16; 14]; 5]; 5],
    chroma: [[u16; 14]; 3],
    angle: [[u16; 8]; 8],
}

impl<'a> Tile<'a> {
    fn new(width: usize, height: usize, mono: bool, bits: &'a [u8]) -> Result<Self, DecodeError> {
        let coded_width = width.next_multiple_of(MIN_BLOCK);
        let coded_height = height.next_multiple_of(MIN_BLOCK);
        let len = coded_width * coded_height;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|_| DecodeError::Allocation)?;
        pixels.resize(len, [0; 3]);
        Ok(Self {
            width,
            height,
            coded_width,
            coded_height,
            mono,
            pixels,
            blocks: vec![EncodedBlock::default(); len / (MIN_BLOCK * MIN_BLOCK)],
            reader: RangeReader::new(bits),
            palette: PaletteCoder::new(),
            residual: ResidualCoder::new(coded_width, coded_height),
            partitions: PartitionReader::new(),
            skip: probability::SKIP,
            luma: probability::LUMA,
            chroma: probability::CHROMA,
            angle: probability::ANGLE,
        })
    }

    fn read(mut self) -> Result<Self, DecodeError> {
        for y in (0..self.height).step_by(SUPERBLOCK) {
            for x in (0..self.width).step_by(SUPERBLOCK) {
                if !self.reader.has_data() {
                    return Err(DecodeError::Bitstream);
                }
                self.partition(x, y, SUPERBLOCK)?;
            }
        }
        if !self.reader.trailing_bits() {
            return Err(DecodeError::Bitstream);
        }
        Ok(self)
    }

    fn partition(&mut self, x: usize, y: usize, side: usize) -> Result<(), DecodeError> {
        if x >= self.width || y >= self.height {
            return Ok(());
        }
        let neighbors = self.neighbors(x, y);
        let half = side / 2;
        let has_rows = y + half < self.coded_height;
        let has_cols = x + half < self.coded_width;
        let partition =
            self.partitions
                .read(&mut self.reader, neighbors, side, [has_rows, has_cols])?;
        match partition {
            Partition::Keep if x + side <= self.coded_width && y + side <= self.coded_height => {
                self.block(x, y, side, side)
            }
            Partition::Horizontal
                if side > MIN_BLOCK
                    && x + side <= self.coded_width
                    && y + side <= self.coded_height =>
            {
                self.block(x, y, side, half)?;
                self.block(x, y + half, side, half)
            }
            Partition::Vertical
                if side > MIN_BLOCK
                    && x + side <= self.coded_width
                    && y + side <= self.coded_height =>
            {
                self.block(x, y, half, side)?;
                self.block(x + half, y, half, side)
            }
            Partition::Split if side > MIN_BLOCK => {
                self.partition(x, y, half)?;
                self.partition(x + half, y, half)?;
                self.partition(x, y + half, half)?;
                self.partition(x + half, y + half, half)
            }
            _ => Err(DecodeError::Unsupported),
        }
    }

    fn cell(&self, x: usize, y: usize) -> usize {
        y / MIN_BLOCK * (self.coded_width / MIN_BLOCK) + x / MIN_BLOCK
    }

    fn neighbors(&self, x: usize, y: usize) -> [EncodedBlock; 2] {
        let above = (y != 0).then(|| self.blocks[self.cell(x, y - 1)]);
        let left = (x != 0).then(|| self.blocks[self.cell(x - 1, y)]);
        [above.unwrap_or_default(), left.unwrap_or_default()]
    }

    fn block(
        &mut self,
        x: usize,
        y: usize,
        columns: usize,
        rows: usize,
    ) -> Result<(), DecodeError> {
        let [above, left] = self.neighbors(x, y);
        let near_skip = usize::from(above.skip) + usize::from(left.skip);
        let skip = self.reader.symbol(&mut self.skip[near_skip]) != 0;
        if !skip && (columns != MIN_BLOCK || rows != MIN_BLOCK) {
            return Err(DecodeError::Unsupported);
        }
        let y_symbol = self
            .reader
            .symbol(&mut self.luma[above.luma.luma_context()][left.luma.luma_context()]);
        let luma = self.mode(y_symbol, x, y)?;
        let chroma = if self.mono {
            Mode::Dc
        } else {
            let uv_symbol = self.reader.symbol(&mut self.chroma[y_symbol]);
            self.mode(uv_symbol, x, y)?
        };
        let palettes = self
            .palette
            .read_modes(
                &mut self.reader,
                [columns, rows],
                [luma == Mode::Dc, !self.mono && chroma == Mode::Dc],
                above.palettes,
                left.palettes,
                y % SUPERBLOCK != 0,
            )
            .ok_or(DecodeError::Bitstream)?;
        let paletted = [
            palettes.y.is_some(),
            palettes.uv.is_some(),
            palettes.uv.is_some(),
        ];
        if !skip && paletted.into_iter().any(|value| value) {
            return Err(DecodeError::Unsupported);
        }
        let width = columns.min(self.width - x);
        let height = rows.min(self.height - y);
        self.palette.read_maps(
            &mut self.reader,
            width,
            height,
            palettes,
            |col, row, plane, value| {
                self.pixels[(y + row) * self.coded_width + x + col][plane] = value;
            },
        );
        let plane_count = if self.mono { 1 } else { 3 };
        for (plane, mode) in [luma, chroma, chroma][..plane_count]
            .iter()
            .copied()
            .enumerate()
        {
            if paletted[plane] {
                continue;
            }
            for row in (y..y + rows).step_by(TRANSFORM) {
                for col in (x..x + columns).step_by(TRANSFORM) {
                    let samples = if skip {
                        [0; 16]
                    } else {
                        self.residual
                            .read(&mut self.reader, plane, col, row)
                            .ok_or(DecodeError::Bitstream)?
                    };
                    self.reconstruct(col, row, plane, mode, samples);
                }
            }
        }
        let state = EncodedBlock {
            width: columns,
            height: rows,
            luma,
            palettes,
            skip,
            ..EncodedBlock::default()
        };
        for row in (y..y + height).step_by(MIN_BLOCK) {
            let start = self.cell(x, row);
            self.blocks[start..start + width.div_ceil(MIN_BLOCK)].fill(state);
        }
        Ok(())
    }

    fn mode(&mut self, symbol: usize, x: usize, y: usize) -> Result<Mode, DecodeError> {
        let mode = match symbol {
            0 => Mode::Dc,
            1 if y != 0 => Mode::Vertical,
            2 if x != 0 => Mode::Horizontal,
            _ => return Err(DecodeError::Unsupported),
        };
        if let Some(context) = mode.angle_context() {
            if self.reader.symbol(&mut self.angle[context]) != 3 {
                return Err(DecodeError::Unsupported);
            }
        }
        Ok(mode)
    }

    fn sample(&self, x: usize, y: usize, plane: usize) -> i32 {
        let at = y.min(self.height - 1) * self.coded_width + x.min(self.width - 1);
        i32::from(self.pixels[at][plane])
    }

    fn reconstruct(&mut self, x: usize, y: usize, plane: usize, mode: Mode, samples: [i32; 16]) {
        let dc = if mode == Mode::Dc {
            let count = 4 * (i32::from(x > 0) + i32::from(y > 0));
            let mut sum = 0;
            for offset in 0..4 {
                if y > 0 {
                    sum += self.sample(x + offset, y - 1, plane);
                }
                if x > 0 {
                    sum += self.sample(x - 1, y + offset, plane);
                }
            }
            if count == 0 {
                128
            } else {
                (sum + count / 2) / count
            }
        } else {
            0
        };
        for (i, residual) in samples.into_iter().enumerate() {
            let col = x + i % TRANSFORM;
            let row = y + i / TRANSFORM;
            let prediction = match mode {
                Mode::Vertical => self.sample(col, y - 1, plane),
                Mode::Horizontal => self.sample(x - 1, row, plane),
                _ => dc,
            };
            self.pixels[row * self.coded_width + col][plane] =
                (prediction + residual).clamp(0, 255) as u8;
        }
    }
}
