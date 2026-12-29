use super::entropy::{self, Coding, Symbols};
use super::modular::PlaneCoding;
use super::patches::{Patch, References};
use super::transforms::{self, Strategy, Transforms};
use super::{Bits, DecodeError, Layout, Raster, Result};
use crate::vardct::filter;
use crate::vardct::matrix::{from_half, kind_for_table, multiplier, Matrices, TABLES};
use crate::vardct::order::{permutation_context, PERMUTATION_CONTEXTS};
use crate::vardct::{
    ac_context, ceil_log2, count_context, dequantize, modular_ac_stream, predict_count,
    store_count, FrameOptions, Grid, Group, BAND_COUNT, DC_SCALE, DEFAULT_COLOR_FACTOR,
    GROUP_BLOCKS, LUMA_FIRST, ORDER_COUNT,
};
use crate::xyb;

struct Block {
    x: usize,
    y: usize,
    strategy: Strategy,
}

pub(super) fn read(
    layout: Layout,
    frame: FrameOptions,
    streams: &[&[u8]],
    references: &References,
) -> Result<Raster> {
    let grid = Grid::new(layout.width, layout.height);
    let group_count = grid.group_count();
    let lf_count = grid.lf_group_count();
    let joined = group_count == 1;
    let alpha = layout.channels == 4;
    let mut lf_global = Bits::new(streams[0]);
    let patches = if layout.patches {
        Patch::read(&mut lf_global, layout, references)?
    } else {
        Vec::new()
    };
    let LowFrequency {
        ac_scale: scale,
        dc_steps,
        contexts,
        color,
        modular,
    } = LowFrequency::read(&mut lf_global)?;
    let mut samples = Vec::new();
    let len = layout.width * layout.height * layout.channels;
    samples
        .try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(len, 0);
    let alpha_palette = if alpha && !joined {
        PlaneCoding::global_alpha(modular.as_ref(), &mut lf_global)?
    } else {
        if alpha {
            read_alpha(
                modular.as_ref(),
                &mut lf_global,
                0,
                grid.group(0).pixels(layout.width, layout.height),
                layout.width,
                &[],
                &mut samples,
            )?;
        }
        Vec::new()
    };
    if !joined {
        lf_global.finish()?;
    }
    let mut averages = vec![[0.0; BAND_COUNT]; grid.len()];
    let mut dc_buckets = vec![0; grid.len()];
    let mut blocks = Vec::new();
    let mut locations = vec![usize::MAX; grid.len()];
    let mut quant = Vec::new();
    let mut sharpness = vec![0; grid.len()];
    let tile_stride = grid.width.div_ceil(8);
    let mut correlations = vec![[0; 2]; tile_stride * grid.height.div_ceil(8)];
    for region_id in 0..lf_count {
        let mut lf = if joined {
            lf_global
        } else {
            Bits::new(streams[1 + region_id])
        };
        let region = grid.lf_group(region_id);
        let precision = 1u16 << lf.take(2)?;
        let dc = PlaneCoding::planes(
            modular.as_ref(),
            &mut lf,
            &[(region.width, region.height, 0); BAND_COUNT],
            1 + region_id,
        )?;
        let dc_weights = dc_steps.map(|value| value / f32::from(precision));
        let [x_dc, b_dc] = color.ratios(color.dc);
        for (from, to) in region.indices(grid.width) {
            let y = f32::from(dc[0][from]) * dc_weights[1];
            averages[to] = [
                x_dc.mul_add(y, f32::from(dc[1][from]) * dc_weights[0]),
                y,
                b_dc.mul_add(y, f32::from(dc[2][from]) * dc_weights[2]),
            ];
            dc_buckets[to] = contexts.dc_bucket([dc[1][from], dc[0][from], dc[2][from]]);
        }
        let count = lf.take(ceil_log2(region.len()))? as usize + 1;
        if count > region.len() {
            return Err(DecodeError::Invalid);
        }
        let tiles = region.color_tiles();
        let metadata = PlaneCoding::planes(
            modular.as_ref(),
            &mut lf,
            &[
                (tiles.width, tiles.height, 3),
                (tiles.width, tiles.height, 3),
                (count, 2, 0),
                (region.width, region.height, 0),
            ],
            1 + 2 * lf_count + region_id,
        )?;
        let (strategies, quant_region) = metadata[2].split_at(count);
        if quant_region.iter().any(|&q| !(0..256).contains(&q))
            || metadata[3].iter().any(|&v| !(0..8).contains(&v))
            || metadata[..2]
                .iter()
                .flatten()
                .any(|&v| !(-128..=127).contains(&v))
        {
            return Err(DecodeError::Invalid);
        }
        plan(grid, region, strategies, &mut blocks, &mut locations)?;
        quant.extend_from_slice(quant_region);
        for (from, to) in tiles.indices(tile_stride) {
            correlations[to] = [metadata[0][from], metadata[1][from]];
        }
        for (from, to) in region.indices(grid.width) {
            sharpness[to] = metadata[3][from];
        }
        if joined {
            lf_global = lf;
        } else {
            lf.finish()?;
        }
    }
    if frame.smooth_dc {
        filter::smooth_dc(&mut averages, (grid.width, grid.height), dc_steps);
    }
    let hf_index = 1 + lf_count;
    let mut hf_global = if joined {
        lf_global
    } else {
        Bits::new(streams[hf_index])
    };
    let matrices = read_matrices(&mut hf_global)?;
    let sets = hf_global.take(ceil_log2(group_count))? as usize + 1;
    if sets > group_count {
        return Err(DecodeError::Invalid);
    }
    let mut used_strategies = [false; 21];
    let mut used_orders = [false; ORDER_COUNT];
    for block in &blocks {
        used_strategies[usize::from(block.strategy.raw)] = true;
        used_orders[block.strategy.order] = true;
    }
    let tables = Transforms::new(frame, &matrices, &used_strategies);
    let orders = read_orders(&mut hf_global, &used_orders)?;
    let contexts_per_set = contexts.count * (37 + 458);
    let coding = Coding::read(&mut hf_global, sets * contexts_per_set)?;
    if !joined {
        // The group cursor does not depend on bytes after the Huffman/ANS tables.
        let mut global_end = hf_global;
        global_end.finish()?;
    }
    let mut filtered = if frame.gaborish || frame.epf != 0 || !patches.is_empty() {
        let mut spatial = Vec::new();
        spatial
            .try_reserve_exact(layout.width * layout.height)
            .map_err(|_| DecodeError::Allocation)?;
        spatial.resize(layout.width * layout.height, [0.0; 3]);
        Some(spatial)
    } else {
        None
    };
    let decode_group = |group_id: usize, initial_bits: Bits<'_>| -> Result<(
        Group,
        Vec<[f32; 3]>,
        Vec<[u8; 3]>,
        Vec<u8>,
    )> {
        let mut bits = initial_bits;
        let group = grid.group(group_id);
        let pixel_region = group.pixels(layout.width, layout.height);
        let set = bits.take(ceil_log2(sets))? as usize;
        if set >= sets {
            return Err(DecodeError::Invalid);
        }
        let model_offset = set * contexts_per_set;
        let mut symbols = Symbols::new(bits, &coding, 0, 64 * BAND_COUNT * group.len())?;
        let mut counts = vec![[0; BAND_COUNT]; group.width * group.height];
        let tile_pixels = pixel_region.width * pixel_region.height;
        let mut tile_xyb = if filtered.is_some() {
            vec![[0.0f32; 3]; tile_pixels]
        } else {
            Vec::new()
        };
        let mut tile_rgb = if filtered.is_none() {
            vec![[0u8; 3]; tile_pixels]
        } else {
            Vec::new()
        };
        let mut block_buf: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; 1024]);
        let mut spatial_buf: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; 1024]);
        for by in 0..group.height {
            for bx in 0..group.width {
                let (x, y) = (group.x + bx, group.y + by);
                let block_index = locations[y * grid.width + x];
                let transform = &blocks[block_index];
                if transform.x != x || transform.y != y {
                    continue;
                }
                let strategy = transform.strategy;
                let (cw, ch) = strategy.cells;
                let (width, height) = strategy.size();
                let area = width * height;
                let low = cw * ch;
                let scans = orders[strategy.order]
                    .as_ref()
                    .ok_or(DecodeError::Invalid)?;
                let weights = tables.weights(strategy);
                let qf = quant[block_index] as u32 + 1;
                let ac_scale = qf as f32 * scale;
                let [x_correlation, b_correlation] =
                    color.ratios(correlations[(y / 8) * tile_stride + x / 8]);
                let mut dc_block = [[0.0; 64]; BAND_COUNT];
                for dy in 0..ch {
                    for dx in 0..cw {
                        let at = (y + dy) * grid.width + x + dx;
                        let pos = dy * cw + dx;
                        for (channel, &average) in dc_block.iter_mut().zip(&averages[at]) {
                            channel[pos] = average;
                        }
                    }
                }
                for plane in &mut block_buf {
                    if plane.len() < area {
                        plane.resize(area, 0.0);
                    }
                    plane[..area].fill(0.0);
                }
                for plane in &mut spatial_buf {
                    if plane.len() < area {
                        plane.resize(area, 0.0);
                    }
                }
                for (plane, mean) in block_buf.iter_mut().zip(&dc_block) {
                    tables.set_dc(strategy, mean, &mut plane[..area]);
                }
                for (class, channel) in LUMA_FIRST.into_iter().enumerate() {
                    let scan = &scans[channel];
                    let prediction = predict_count(&counts, group.width, bx, by, channel);
                    let context =
                        contexts.at(class, strategy.order, qf, dc_buckets[y * grid.width + x]);
                    let count_model =
                        model_offset + count_context(contexts.count, context, prediction);
                    let mut left = symbols.next(count_model)? as usize;
                    if left > scan.len() - low {
                        return Err(DecodeError::Invalid);
                    }
                    store_count(&mut counts, group.width, bx, by, (cw, ch), channel, left);
                    let mut previous = usize::from(left <= scan.len() / 16);
                    for (k, &coefficient) in scan.iter().enumerate().skip(low) {
                        if left == 0 {
                            break;
                        }
                        if left > scan.len() - k {
                            return Err(DecodeError::Invalid);
                        }
                        let model = model_offset
                            + ac_context(contexts.count, context, k, left, previous, low);
                        let value = symbols.next(model)?;
                        let signed = i16::try_from(entropy::signed(value))
                            .map_err(|_| DecodeError::Unsupported)?;
                        block_buf[channel][coefficient] = dequantize(signed, channel)
                            / (weights[channel][coefficient] * ac_scale);
                        previous = usize::from(signed != 0);
                        left -= previous;
                    }
                }
                for &k in &scans[0][low..] {
                    let y_coeff = block_buf[1][k];
                    block_buf[0][k] = x_correlation.mul_add(y_coeff, block_buf[0][k]);
                    block_buf[2][k] = b_correlation.mul_add(y_coeff, block_buf[2][k]);
                }
                for c in 0..3 {
                    tables.inverse_into(strategy, &block_buf[c][..area], &mut spatial_buf[c][..area]);
                }
                let max_py = height.min(layout.height - 8 * y);
                let max_px = width.min(layout.width - 8 * x);
                let base_ty = 8 * by;
                let base_tx = 8 * bx;
                if filtered.is_some() {
                    for py in 0..max_py {
                        let dst_row = (base_ty + py) * pixel_region.width + base_tx;
                        let src_row = py * width;
                        for px in 0..max_px {
                            tile_xyb[dst_row + px] = [
                                spatial_buf[0][src_row + px],
                                spatial_buf[1][src_row + px],
                                spatial_buf[2][src_row + px],
                            ];
                        }
                    }
                } else {
                    for py in 0..max_py {
                        let dst_row = (base_ty + py) * pixel_region.width + base_tx;
                        let src_row = py * width;
                        for px in 0..max_px {
                            tile_rgb[dst_row + px] = xyb::render_float([
                                spatial_buf[0][src_row + px],
                                spatial_buf[1][src_row + px],
                                spatial_buf[2][src_row + px],
                            ]);
                        }
                    }
                }
            }
        }
        bits = symbols.complete()?;
        let tile_alpha = if alpha && !joined {
            read_alpha_tile(
                modular.as_ref(),
                &mut bits,
                modular_ac_stream(lf_count, group_id),
                pixel_region,
                &alpha_palette,
            )?
        } else {
            Vec::new()
        };
        bits.finish()?;
        Ok((pixel_region, tile_xyb, tile_rgb, tile_alpha))
    };

    #[cfg(feature = "parallel")]
    let decoded_groups: Vec<_> = if !joined && group_count > 1 {
        use rayon::prelude::*;
        (0..group_count)
            .into_par_iter()
            .map(|group_id| decode_group(group_id, Bits::new(streams[hf_index + 1 + group_id])))
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..group_count)
            .map(|group_id| {
                let bits = if joined {
                    hf_global
                } else {
                    Bits::new(streams[hf_index + 1 + group_id])
                };
                decode_group(group_id, bits)
            })
            .collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let decoded_groups: Vec<_> = (0..group_count)
        .map(|group_id| {
            let bits = if joined {
                hf_global
            } else {
                Bits::new(streams[hf_index + 1 + group_id])
            };
            decode_group(group_id, bits)
        })
        .collect::<Result<Vec<_>>>()?;

    for (pixel_region, tile_xyb, tile_rgb, tile_alpha) in decoded_groups {
        if let Some(raster) = &mut filtered {
            for py in 0..pixel_region.height {
                let dst = (pixel_region.y + py) * layout.width + pixel_region.x;
                let src = py * pixel_region.width;
                raster[dst..dst + pixel_region.width]
                    .copy_from_slice(&tile_xyb[src..src + pixel_region.width]);
            }
        } else {
            for py in 0..pixel_region.height {
                let dst_row = (pixel_region.y + py) * layout.width + pixel_region.x;
                let src_row = py * pixel_region.width;
                for px in 0..pixel_region.width {
                    samples[(dst_row + px) * layout.channels..][..3]
                        .copy_from_slice(&tile_rgb[src_row + px]);
                }
            }
        }
        if !tile_alpha.is_empty() {
            for py in 0..pixel_region.height {
                let dst_row = (pixel_region.y + py) * layout.width + pixel_region.x;
                let src_row = py * pixel_region.width;
                for px in 0..pixel_region.width {
                    samples[(dst_row + px) * 4 + 3] = tile_alpha[src_row + px];
                }
            }
        }
    }

    if let Some(mut spatial) = filtered {
        if frame.gaborish {
            spatial = filter::apply_gaborish(&spatial, (layout.width, layout.height));
        }
        if frame.epf != 0 {
            let sigma: Vec<_> = locations
                .iter()
                .zip(&sharpness)
                .map(|(&block, &sharp)| {
                    filter::epf_sigma((f32::from(quant[block]) + 1.0) * scale, sharp)
                })
                .collect();
            spatial = filter::apply_epf(
                spatial,
                (layout.width, layout.height),
                grid.width,
                &sigma,
                frame.epf,
            );
        }
        for patch in patches {
            patch.apply(layout, references, &mut spatial);
        }
        #[cfg(feature = "parallel")]
        if spatial.len() >= 16_384 && layout.height > 1 {
            use rayon::prelude::*;
            samples
                .par_chunks_exact_mut(layout.width * layout.channels)
                .zip(spatial.par_chunks_exact(layout.width))
                .for_each(|(out_row, in_row)| xyb::render_slice(in_row, layout.channels, out_row));
        } else {
            xyb::render_slice(&spatial, layout.channels, &mut samples);
        }
        #[cfg(not(feature = "parallel"))]
        xyb::render_slice(&spatial, layout.channels, &mut samples);
    }
    Ok(Raster {
        width: layout.width as u32,
        height: layout.height as u32,
        channels: layout.channels as u8,
        samples,
    })
}

fn read_matrices(bits: &mut Bits<'_>) -> Result<Matrices> {
    let mut matrices = Matrices::new();
    if bits.take(1)? != 0 {
        return Ok(matrices);
    }
    for index in 0..TABLES {
        match bits.take(3)? {
            0 => {}
            6 => {
                let kind = kind_for_table(index).ok_or(DecodeError::Unsupported)?;
                let mut bands: [Vec<u16>; BAND_COUNT] = std::array::from_fn(|_| Vec::new());
                let count = bits.take(4)? as usize + 1;
                for band in &mut bands {
                    let seed = bits.take(16)? as u16;
                    let mut previous = 64.0 * from_half(seed);
                    if !(1e-6..=1e8).contains(&previous) {
                        return Err(DecodeError::Unsupported);
                    }
                    band.push(seed);
                    for _ in 1..count {
                        let entry = bits.take(16)? as u16;
                        previous *= multiplier(from_half(entry));
                        if !(1e-6..=1e8).contains(&previous) {
                            return Err(DecodeError::Unsupported);
                        }
                        band.push(entry);
                    }
                }
                matrices.set(kind, bands);
            }
            _ => return Err(DecodeError::Unsupported),
        }
    }
    Ok(matrices)
}

type Orders = [Option<[Vec<usize>; BAND_COUNT]>; ORDER_COUNT];

fn read_orders(bits: &mut Bits<'_>, used: &[bool; ORDER_COUNT]) -> Result<Orders> {
    let mask = match bits.take(2)? {
        0 => 0x5f,
        1 => 0x13,
        2 => 0,
        _ => bits.take(13)? as u16,
    };
    let coding = (mask != 0)
        .then(|| Coding::read(bits, PERMUTATION_CONTEXTS))
        .transpose()?;
    let mut symbols = if let Some(coding) = &coding {
        let limit: usize = (0..ORDER_COUNT)
            .filter(|&i| mask & (1 << i) != 0)
            .map(|i| BAND_COUNT * transforms::coefficients(i))
            .sum();
        Some(Symbols::new(*bits, coding, 0, limit)?)
    } else {
        None
    };
    let mut orders = std::array::from_fn(|_| None);
    for (index, &needed) in used.iter().enumerate() {
        let custom = mask & (1 << index) != 0;
        if !custom && !needed {
            continue;
        }
        let count = transforms::coefficients(index);
        let skip = count / 64;
        let natural = if needed {
            transforms::scan(index)
        } else {
            Vec::new()
        };
        let mut scans = std::array::from_fn(|_| natural.clone());
        if custom {
            let symbols = symbols.as_mut().ok_or(DecodeError::Invalid)?;
            for scan in &mut scans {
                let length = symbols.next(permutation_context(count))? as usize;
                if length > count - skip {
                    return Err(DecodeError::Invalid);
                }
                let mut available = if needed {
                    natural[skip..].to_vec()
                } else {
                    Vec::new()
                };
                let mut last = 0;
                for k in 0..length {
                    last = symbols.next(permutation_context(last))? as usize;
                    if last >= count - skip - k {
                        return Err(DecodeError::Invalid);
                    }
                    if needed {
                        scan[skip + k] = available.remove(last);
                    }
                }
                if needed {
                    scan[skip + length..].copy_from_slice(&available);
                }
            }
        }
        if needed {
            orders[index] = Some(scans);
        }
    }
    if let Some(symbols) = symbols {
        *bits = symbols.complete()?;
    }
    Ok(orders)
}

fn plan(
    grid: Grid,
    region: Group,
    strategies: &[i16],
    blocks: &mut Vec<Block>,
    locations: &mut [usize],
) -> Result<()> {
    let start = blocks.len();
    for y in region.y..region.y + region.height {
        for x in region.x..region.x + region.width {
            if locations[y * grid.width + x] != usize::MAX {
                continue;
            }
            let strategy = *strategies
                .get(blocks.len() - start)
                .ok_or(DecodeError::Invalid)?;
            let strategy = Strategy::read(strategy)?;
            let (cw, ch) = strategy.cells;
            if x + cw > region.x + region.width
                || y + ch > region.y + region.height
                || x % GROUP_BLOCKS + cw > GROUP_BLOCKS
                || y % GROUP_BLOCKS + ch > GROUP_BLOCKS
            {
                return Err(DecodeError::Invalid);
            }
            for row in y..y + ch {
                let from = row * grid.width + x;
                let range = &mut locations[from..][..cw];
                if range.iter().any(|&seen| seen != usize::MAX) {
                    return Err(DecodeError::Invalid);
                }
                range.fill(blocks.len());
            }
            blocks.push(Block { x, y, strategy });
        }
    }
    if blocks.len() - start != strategies.len() {
        return Err(DecodeError::Invalid);
    }
    Ok(())
}

fn read_alpha(
    modular: Option<&PlaneCoding>,
    bits: &mut Bits<'_>,
    stream: usize,
    region: Group,
    width: usize,
    palette: &[i16],
    output: &mut [u8],
) -> Result<()> {
    let planes = PlaneCoding::planes(modular, bits, &[(region.width, region.height, 0)], stream)?;
    for (from, to) in region.indices(width) {
        let index = planes[0][from];
        let alpha = if palette.is_empty() {
            index
        } else {
            *palette
                .get(usize::try_from(index).map_err(|_| DecodeError::Invalid)?)
                .ok_or(DecodeError::Invalid)?
        };
        output[to * 4 + 3] = u8::try_from(alpha).map_err(|_| DecodeError::Invalid)?;
    }
    Ok(())
}

fn read_alpha_tile(
    modular: Option<&PlaneCoding>,
    bits: &mut Bits<'_>,
    stream: usize,
    region: Group,
    palette: &[i16],
) -> Result<Vec<u8>> {
    let planes = PlaneCoding::planes(modular, bits, &[(region.width, region.height, 0)], stream)?;
    let mut tile = Vec::with_capacity(region.width * region.height);
    for &index in &planes[0] {
        let alpha = if palette.is_empty() {
            index
        } else {
            *palette
                .get(usize::try_from(index).map_err(|_| DecodeError::Invalid)?)
                .ok_or(DecodeError::Invalid)?
        };
        tile.push(u8::try_from(alpha).map_err(|_| DecodeError::Invalid)?);
    }
    Ok(tile)
}

struct LowFrequency {
    ac_scale: f32,
    dc_steps: [f32; BAND_COUNT],
    contexts: BlockContexts,
    color: ColorCorrelation,
    modular: Option<PlaneCoding>,
}

impl LowFrequency {
    fn read(bits: &mut Bits<'_>) -> Result<Self> {
        let mut dc_base = DC_SCALE;
        if bits.take(1)? == 0 {
            for factor in &mut dc_base {
                *factor = from_half(bits.take(16)? as u16) / 128.0;
                if !(1e-6..=1.0).contains(factor) {
                    return Err(DecodeError::Invalid);
                }
            }
        }
        let scale = bits.u32([(1, 11), (2049, 11), (4097, 12), (8193, 16)])?;
        let dc_quant = bits.u32([(16, 0), (1, 5), (1, 8), (1, 16)])?;
        let contexts = BlockContexts::read(bits)?;
        let color = ColorCorrelation::read(bits)?;
        let modular = if bits.take(1)? != 0 {
            Some(PlaneCoding::read(bits)?)
        } else {
            None
        };
        let ac_scale = scale as f32 / 65_536.0;
        let dc_steps = dc_base.map(|value| value / (ac_scale * dc_quant as f32));
        Ok(Self {
            ac_scale,
            dc_steps,
            contexts,
            color,
            modular,
        })
    }
}

struct BlockContexts {
    map: Vec<usize>,
    count: usize,
    dc_thresholds: [Vec<i32>; BAND_COUNT],
    qf_thresholds: Vec<u32>,
    dc_count: usize,
}

impl BlockContexts {
    fn read(bits: &mut Bits<'_>) -> Result<Self> {
        let mut dc_thresholds = std::array::from_fn(|_| Vec::new());
        let mut qf_thresholds = Vec::new();
        let mut dc_count = 1;
        let map = if bits.take(1)? != 0 {
            vec![
                0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, // Y
                7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // X
                7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // B
            ]
        } else {
            for thresholds in &mut dc_thresholds {
                let count = bits.take(4)? as usize;
                dc_count *= count + 1;
                for _ in 0..count {
                    thresholds.push(entropy::signed(bits.u32([
                        (0, 4),
                        (16, 8),
                        (272, 16),
                        (65_808, 32),
                    ])?));
                }
            }
            let qf_count = bits.take(4)? as usize + 1;
            if dc_count * qf_count > 64 {
                return Err(DecodeError::Invalid);
            }
            for _ in 1..qf_count {
                qf_thresholds.push(bits.u32([(0, 2), (4, 3), (12, 5), (44, 8)])? + 1);
            }
            entropy::read_map(bits, BAND_COUNT * ORDER_COUNT * dc_count * qf_count)?
        };
        let count = map.iter().copied().max().unwrap_or(0) + 1;
        if count > 16 {
            return Err(DecodeError::Invalid);
        }
        Ok(Self {
            map,
            count,
            dc_thresholds,
            qf_thresholds,
            dc_count,
        })
    }

    fn dc_bucket(&self, values: [i16; BAND_COUNT]) -> u8 {
        if self.dc_count == 1 {
            return 0;
        }
        let mut index = 0;
        for channel in [0, 2, 1] {
            let thresholds = &self.dc_thresholds[channel];
            index *= thresholds.len() + 1;
            index += thresholds
                .iter()
                .filter(|&&t| i32::from(values[channel]) > t)
                .count();
        }
        index as u8
    }

    fn at(&self, channel: usize, order: usize, qf: u32, dc: u8) -> usize {
        let qf_bucket = self.qf_thresholds.iter().filter(|&&t| qf > t).count();
        let index = (channel * ORDER_COUNT + order) * (self.qf_thresholds.len() + 1) + qf_bucket;
        self.map[index * self.dc_count + usize::from(dc)]
    }
}

struct ColorCorrelation {
    base: [f32; 2],
    scale: f32,
    dc: [i16; 2],
}

impl ColorCorrelation {
    fn read(bits: &mut Bits<'_>) -> Result<Self> {
        if bits.take(1)? != 0 {
            return Ok(Self {
                base: [0.0, 1.0],
                scale: 1.0 / DEFAULT_COLOR_FACTOR,
                dc: [0, 0],
            });
        }
        let factor = bits.u32([
            (DEFAULT_COLOR_FACTOR as u32, 0),
            (256, 0),
            (2, 8),
            (258, 16),
        ])?;
        let base = [
            from_half(bits.take(16)? as u16),
            from_half(bits.take(16)? as u16),
        ];
        if base.iter().any(|value| !(-4.0..=4.0).contains(value)) {
            return Err(DecodeError::Invalid);
        }
        Ok(Self {
            base,
            scale: 1.0 / factor as f32,
            dc: [bits.take(8)? as i16 - 128, bits.take(8)? as i16 - 128],
        })
    }

    fn ratios(&self, offsets: [i16; 2]) -> [f32; 2] {
        std::array::from_fn(|i| self.base[i] + f32::from(offsets[i]) * self.scale)
    }
}
