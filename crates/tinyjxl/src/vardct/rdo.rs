use super::*;

pub(super) fn partition_dct8(grid: Grid) -> (Vec<Block>, Vec<usize>) {
    let mut locations = Vec::with_capacity(grid.len());
    let mut blocks = Vec::with_capacity(grid.len());
    for y in 0..grid.height {
        for x in 0..grid.width {
            locations.push(blocks.len());
            blocks.push(Block {
                x,
                y,
                kind: Kind::Dct8,
            });
        }
    }
    (blocks, locations)
}

pub(super) fn forward_all_blocks(
    grid: Grid,
    (width, height): (usize, usize),
    input: &[[f32; 3]],
    blocks: &[Block],
    options: VarDctOptions,
) -> (Vec<usize>, Vec<f32>, Vec<[f32; 3]>) {
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    let mut total_coeffs = 0usize;
    offsets.push(0);
    for block in blocks {
        total_coeffs += block.kind.side().pow(2);
        offsets.push(total_coeffs);
    }

    let base_options = FrameOptions {
        chroma: options.chroma,
        gaborish: options.prefilter != 0,
        epf: options.epf,
        smooth_dc: options.smooth_dc,
    };
    let base_tables = Tables::new(base_options, &Matrices::new());
    let mut transforms = vec![0.0f32; 3 * total_coeffs];
    let mut dc_averages = vec![[0.0f32; 3]; grid.len()];

    let chunk_blocks = 64usize;
    let mut slices = Vec::with_capacity(blocks.len().div_ceil(chunk_blocks));
    let mut rem_transforms = transforms.as_mut_slice();
    let mut start = 0usize;
    while start < blocks.len() {
        let end = (start + chunk_blocks).min(blocks.len());
        let coeff_len = 3 * (offsets[end] - offsets[start]);
        let (t_chunk, t_rest) = rem_transforms.split_at_mut(coeff_len);
        rem_transforms = t_rest;
        slices.push((start, end, t_chunk));
        start = end;
    }

    let run_dct_chunk = |start: usize, end: usize, t_chunk: &mut [f32]| -> Vec<(usize, [f32; 3])> {
        let mut pixels_buf = [[0.0f32; 1024]; 3];
        let mut avg_buf = [[0.0f32; 16]; 3];
        let mut dc_out = Vec::with_capacity((end - start) * 4);
        let base_offset = offsets[start];
        for local_i in 0..(end - start) {
            let idx = start + local_i;
            let block = blocks[idx];
            let side = block.kind.side();
            let cells = block.kind.cells();
            let area = side * side;
            let mut pos = 0;
            for y in 0..side {
                let source_y = (block.y * 8 + y).min(height - 1);
                let row = &input[source_y * width..source_y * width + width];
                let bx = block.x * 8;
                if bx + side <= width {
                    for x in 0..side {
                        let color = row[bx + x];
                        pixels_buf[0][pos] = color[0];
                        pixels_buf[1][pos] = color[1];
                        pixels_buf[2][pos] = color[2];
                        pos += 1;
                    }
                } else {
                    for x in 0..side {
                        let color = row[(bx + x).min(width - 1)];
                        pixels_buf[0][pos] = color[0];
                        pixels_buf[1][pos] = color[1];
                        pixels_buf[2][pos] = color[2];
                        pos += 1;
                    }
                }
            }
            let local_base = 3 * (offsets[idx] - base_offset);
            for c in 0..3 {
                let dst = &mut t_chunk[local_base + c * area..local_base + (c + 1) * area];
                base_tables.forward_into(block.kind, &pixels_buf[c][..area], dst);
                base_tables.dc_samples_into(block.kind, dst, &mut avg_buf[c]);
            }
            for dy in 0..cells {
                for dx in 0..cells {
                    let at = dy * cells + dx;
                    let at_grid = (block.y + dy) * grid.width + block.x + dx;
                    dc_out.push((at_grid, [avg_buf[0][at], avg_buf[1][at], avg_buf[2][at]]));
                }
            }
        }
        dc_out
    };

    #[cfg(feature = "parallel")]
    let dc_chunks: Vec<Vec<(usize, [f32; 3])>> = if slices.len() > 1 {
        use rayon::prelude::*;
        slices
            .into_par_iter()
            .map(|(s, e, t)| run_dct_chunk(s, e, t))
            .collect()
    } else {
        slices
            .into_iter()
            .map(|(s, e, t)| run_dct_chunk(s, e, t))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let dc_chunks: Vec<Vec<(usize, [f32; 3])>> = slices
        .into_iter()
        .map(|(s, e, t)| run_dct_chunk(s, e, t))
        .collect();

    for chunk in dc_chunks {
        for (at_grid, avg) in chunk {
            dc_averages[at_grid] = avg;
        }
    }
    (offsets, transforms, dc_averages)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rdo_block_rd(
    (width, height): (usize, usize),
    samples: &[[f32; 3]],
    bx: usize,
    by: usize,
    kind: Kind,
    qf: u16,
    ref_scale2: f32,
    ch_w2: [f32; 3],
    multiplier: f32,
    tables: &Tables,
    pixels_buf: &mut [[f32; 1024]; 3],
    coeff_buf: &mut [[f32; 1024]; 3],
) -> f32 {
    let side = kind.side();
    let low = kind.cells().pow(2);
    let area = side * side;
    let mut pos = 0;
    for y in 0..side {
        let sy = (by * 8 + y).min(height - 1);
        let row = &samples[sy * width..sy * width + width];
        let px0 = bx * 8;
        if px0 + side <= width {
            for x in 0..side {
                let c = row[px0 + x];
                pixels_buf[0][pos] = c[0];
                pixels_buf[1][pos] = c[1];
                pixels_buf[2][pos] = c[2];
                pos += 1;
            }
        } else {
            for x in 0..side {
                let c = row[(px0 + x).min(width - 1)];
                pixels_buf[0][pos] = c[0];
                pixels_buf[1][pos] = c[1];
                pixels_buf[2][pos] = c[2];
                pos += 1;
            }
        }
    }
    for c in 0..3 {
        tables.forward_into(kind, &pixels_buf[c][..area], &mut coeff_buf[c][..area]);
    }
    let ac_scale = multiplier * f32::from(qf);
    let weights = tables.weights(kind);
    let scan = tables.order(kind);
    let w0 = &weights[0];
    let w1 = &weights[1];
    let w2 = &weights[2];
    let mut sse = [0.0f32; 3];
    let mut nz = [0usize; 3];
    let mut last_nz = [low; 3];
    let mut mag_bits = [0.0f32; 3];

    for (pos_idx, &k) in scan.iter().enumerate().skip(low) {
        let s1 = w1[k] * ac_scale;
        let q1 = quantize(coeff_buf[1][k] * s1, 1);
        let y_rec = if q1 == 0 {
            0.0
        } else {
            nz[1] += 1;
            last_nz[1] = pos_idx;
            let a = q1.unsigned_abs();
            mag_bits[1] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q1, 1) / s1
        };
        let e1 = coeff_buf[1][k] - y_rec;
        sse[1] += e1 * e1;

        let s0 = w0[k] * ac_scale;
        let q0 = quantize(coeff_buf[0][k] * s0, 0);
        let x_rec = if q0 == 0 {
            0.0
        } else {
            nz[0] += 1;
            last_nz[0] = pos_idx;
            let a = q0.unsigned_abs();
            mag_bits[0] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q0, 0) / s0
        };
        let e0 = coeff_buf[0][k] - x_rec;
        sse[0] += e0 * e0;

        let s2 = w2[k] * ac_scale;
        let b_res = coeff_buf[2][k] - y_rec;
        let q2 = quantize(b_res * s2, 2);
        let b_rec = if q2 == 0 {
            0.0
        } else {
            nz[2] += 1;
            last_nz[2] = pos_idx;
            let a = q2.unsigned_abs();
            mag_bits[2] += 2.2 + 1.8 * f32::from(a).log2();
            dequantize(q2, 2) / s2
        };
        let e2 = b_res - b_rec;
        sse[2] += e2 * e2;
    }

    let mut bits = 3.5f32; // Strategy + quant metadata overhead per block.
    for c in 0..3 {
        if nz[c] > 0 {
            let span = (last_nz[c] - low + 1).saturating_sub(nz[c]);
            bits += 2.0 + 0.5 * (nz[c] as f32).log2() + mag_bits[c] + 0.50 * span as f32;
        } else {
            bits += 0.65;
        }
    }
    let dist = (area as f32)
        * ref_scale2
        * (ch_w2[0] * sse[0] + ch_w2[1] * sse[1] + ch_w2[2] * sse[2]);
    dist + 0.08 * bits
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rdo_partition(
    grid: Grid,
    (width, height): (usize, usize),
    samples: &[[f32; 3]],
    cell_var: &[f32],
    eff_precision: f32,
    multiplier: f32,
    tables: &Tables,
    options: VarDctOptions,
) -> (Vec<Block>, Vec<usize>) {
    if options.merge_tolerance == 0 || options.max_transform <= 8 {
        return partition_dct8(grid);
    }
    let cx = 1.25f32.powi(i32::from(options.chroma[0]) - 2);
    let cb = 1.25f32.powi(i32::from(options.chroma[1]) - 2);
    let ch_w2 = [
        (1800.0 * cx).powi(2),
        380.0f32.powi(2),
        (180.0 * cb).powi(2),
    ];
    let sb_w = grid.width.div_ceil(4);
    let sb_h = grid.height.div_ceil(4);
    let sb_count = sb_w * sb_h;

    let eval_superblock = |sb_idx: usize| -> Vec<Block> {
        let sbx = (sb_idx % sb_w) * 4;
        let sby = (sb_idx / sb_w) * 4;
        let mut pixels_buf = [[0.0f32; 1024]; 3];
        let mut coeff_buf = [[0.0f32; 1024]; 3];
        let mut chosen_16: [Vec<Block>; 4] = std::array::from_fn(|_| Vec::new());
        let mut cost_16 = [0.0f32; 4];
        let mut all_dct16 = true;
        let full_32 = options.max_transform >= 32
            && sbx + 4 <= grid.width
            && sby + 4 <= grid.height;

        // Evaluate four 16x16 quadrants inside this 32x32 superblock.
        for qy in 0..2 {
            for qx in 0..2 {
                let bx0 = sbx + qx * 2;
                let by0 = sby + qy * 2;
                let qi = qy * 2 + qx;
                if bx0 >= grid.width || by0 >= grid.height {
                    all_dct16 = false;
                    continue;
                }
                let full_16 = bx0 + 2 <= grid.width && by0 + 2 <= grid.height;
                if !full_16 {
                    all_dct16 = false;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let cx = bx0 + dx;
                            let cy = by0 + dy;
                            if cx < grid.width && cy < grid.height {
                                chosen_16[qi].push(Block {
                                    x: cx,
                                    y: cy,
                                    kind: Kind::Dct8,
                                });
                            }
                        }
                    }
                    continue;
                }
                let blk16 = Block {
                    x: bx0,
                    y: by0,
                    kind: Kind::Dct16,
                };
                let mut min_v = f32::INFINITY;
                let mut max_v = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let v = cell_var[(by0 + dy) * grid.width + (bx0 + dx)];
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
                // Only merge spatially homogeneous, non-busy 16x16 regions so per-8x8-cell
                // spatial AQ is preserved across mixed smooth/textured boundaries.
                let homogeneous_16 = max_v <= 2.4 * (min_v + 0.0004) && max_v <= 0.012;
                if !homogeneous_16 {
                    all_dct16 = false;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            chosen_16[qi].push(Block {
                                x: bx0 + dx,
                                y: by0 + dy,
                                kind: Kind::Dct8,
                            });
                        }
                    }
                    continue;
                }
                let var16 = block_variance(cell_var, grid.width, blk16);
                let qf16 = block_precision_from_variance(var16, Kind::Dct16, eff_precision, options);
                let ref_scale2 = (multiplier * f32::from(qf16)).powi(2) / 64.0;

                let mut cost_4x8 = 0.0f32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let cx = bx0 + dx;
                        let cy = by0 + dy;
                        let qf8 = block_precision_from_variance(
                            cell_var[cy * grid.width + cx],
                            Kind::Dct8,
                            eff_precision,
                            options,
                        );
                        cost_4x8 += rdo_block_rd(
                            (width, height),
                            samples,
                            cx,
                            cy,
                            Kind::Dct8,
                            qf8,
                            ref_scale2,
                            ch_w2,
                            multiplier,
                            tables,
                            &mut pixels_buf,
                            &mut coeff_buf,
                        );
                    }
                }
                let c16 = rdo_block_rd(
                    (width, height),
                    samples,
                    bx0,
                    by0,
                    Kind::Dct16,
                    qf16,
                    ref_scale2,
                    ch_w2,
                    multiplier,
                    tables,
                    &mut pixels_buf,
                    &mut coeff_buf,
                );
                // Require a meaningful RD margin to cover strategy map & order overhead.
                if c16 + 0.40 < cost_4x8 {
                    chosen_16[qi].push(blk16);
                    cost_16[qi] = c16;
                } else {
                    all_dct16 = false;
                    cost_16[qi] = cost_4x8;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            chosen_16[qi].push(Block {
                                x: bx0 + dx,
                                y: by0 + dy,
                                kind: Kind::Dct8,
                            });
                        }
                    }
                }
            }
        }

        if full_32 && all_dct16 {
            let mut min_v32 = f32::INFINITY;
            let mut max_v32 = 0.0f32;
            for dy in 0..4 {
                for dx in 0..4 {
                    let v = cell_var[(sby + dy) * grid.width + (sbx + dx)];
                    min_v32 = min_v32.min(v);
                    max_v32 = max_v32.max(v);
                }
            }
            if max_v32 <= 2.2 * (min_v32 + 0.0003) && max_v32 <= 0.0045 {
                let blk32 = Block {
                    x: sbx,
                    y: sby,
                    kind: Kind::Dct32,
                };
                let var32 = block_variance(cell_var, grid.width, blk32);
                let qf32 =
                    block_precision_from_variance(var32, Kind::Dct32, eff_precision, options);
                let ref_scale2 = (multiplier * f32::from(qf32)).powi(2) / 64.0;
                // Re-score the 4 DCT16 children with the same ref_scale2 for exact comparison.
                let mut sum_16 = 0.0f32;
                for qy in 0..2 {
                    for qx in 0..2 {
                        let bx0 = sbx + qx * 2;
                        let by0 = sby + qy * 2;
                        let b16 = Block {
                            x: bx0,
                            y: by0,
                            kind: Kind::Dct16,
                        };
                        let qf16 = block_precision_from_variance(
                            block_variance(cell_var, grid.width, b16),
                            Kind::Dct16,
                            eff_precision,
                            options,
                        );
                        sum_16 += rdo_block_rd(
                            (width, height),
                            samples,
                            bx0,
                            by0,
                            Kind::Dct16,
                            qf16,
                            ref_scale2,
                            ch_w2,
                            multiplier,
                            tables,
                            &mut pixels_buf,
                            &mut coeff_buf,
                        );
                    }
                }
                let c32 = rdo_block_rd(
                    (width, height),
                    samples,
                    sbx,
                    sby,
                    Kind::Dct32,
                    qf32,
                    ref_scale2,
                    ch_w2,
                    multiplier,
                    tables,
                    &mut pixels_buf,
                    &mut coeff_buf,
                );
                if c32 + 0.60 < sum_16 {
                    return vec![blk32];
                }
            }
        }
        chosen_16.into_iter().flatten().collect()
    };

    #[cfg(feature = "parallel")]
    let sb_blocks: Vec<Vec<Block>> = if sb_count > 4 {
        use rayon::prelude::*;
        (0..sb_count).into_par_iter().map(eval_superblock).collect()
    } else {
        (0..sb_count).map(eval_superblock).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let sb_blocks: Vec<Vec<Block>> = (0..sb_count).map(eval_superblock).collect();

    // Place chosen block kinds at their top-left grid cell, then emit in strict raster order.
    let mut top_left: Vec<Option<Kind>> = vec![None; grid.len()];
    let mut cells_16 = 0usize;
    let mut cells_32 = 0usize;
    for list in sb_blocks {
        for block in list {
            match block.kind {
                Kind::Dct16 => cells_16 += 4,
                Kind::Dct32 => cells_32 += 16,
                Kind::Dct8 => {}
            }
            top_left[block.y * grid.width + block.x] = Some(block.kind);
        }
    }
    let large_cells = cells_16 + cells_32;
    // If very few blocks merged into DCT16/32, keep pure DCT8 to avoid strategy/context overhead.
    if large_cells * 16 < grid.len() {
        return partition_dct8(grid);
    }
    // If very few blocks used DCT32, demote them to 4xDCT16 to avoid extra matrix/order headers.
    if cells_32 > 0 && cells_32 * 24 < grid.len() {
        for y in (0..grid.height).step_by(4) {
            for x in (0..grid.width).step_by(4) {
                if top_left[y * grid.width + x] == Some(Kind::Dct32) {
                    for dy in [0, 2] {
                        for dx in [0, 2] {
                            top_left[(y + dy) * grid.width + (x + dx)] = Some(Kind::Dct16);
                        }
                    }
                }
            }
        }
    }
    let mut locations = vec![usize::MAX; grid.len()];
    let mut blocks = Vec::with_capacity(grid.len());
    for y in 0..grid.height {
        for x in 0..grid.width {
            if locations[y * grid.width + x] != usize::MAX {
                continue;
            }
            let kind = top_left[y * grid.width + x].unwrap_or(Kind::Dct8);
            let cells = kind.cells();
            for row in y..y + cells {
                let from = row * grid.width + x;
                locations[from..][..cells].fill(blocks.len());
            }
            blocks.push(Block { x, y, kind });
        }
    }
    (blocks, locations)
}

pub(super) fn compute_cell_variance(
    samples: &[[f32; 3]],
    (width, height): (usize, usize),
    grid: Grid,
) -> Vec<f32> {
    let mut raw = vec![0.0f32; grid.len()];
    for by in 0..grid.height {
        for bx in 0..grid.width {
            let mut sum = [0.0f32; 3];
            let mut sum2 = [0.0f32; 3];
            for dy in 0..8 {
                let py = (by * 8 + dy).min(height - 1);
                let row = &samples[py * width..py * width + width];
                for dx in 0..8 {
                    let px = (bx * 8 + dx).min(width - 1);
                    let c = row[px];
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    sum2[0] += c[0] * c[0];
                    sum2[1] += c[1] * c[1];
                    sum2[2] += c[2] * c[2];
                }
            }
            let mx = sum[0] * (1.0 / 64.0);
            let my = sum[1] * (1.0 / 64.0);
            let mb = sum[2] * (1.0 / 64.0);
            let vx = (sum2[0] * (1.0 / 64.0) - mx * mx).max(0.0);
            let vy = (sum2[1] * (1.0 / 64.0) - my * my).max(0.0);
            let vb = (sum2[2] * (1.0 / 64.0) - mb * mb).max(0.0);
            // Combine luma variance with perceptually weighted chroma variance, and gently
            // lower effective variance in shadows where XYB's sRGB slope (dsRGB/dY) is steeper.
            let dark_scale = 1.0 - 0.18 * ((0.24 - my).max(0.0) / 0.24);
            raw[by * grid.width + bx] = (vy + 1.8 * vx + 0.18 * vb) * dark_scale;
        }
    }
    // Mild spatial smoothing in log-variance space for smooth raw_quant_field transitions.
    pub(super) const C0: f32 = 0.0005;
    let logs: Vec<f32> = raw.iter().map(|&v| (v + C0).ln()).collect();
    let mut out = vec![0.0f32; grid.len()];
    for by in 0..grid.height {
        let y0 = by.saturating_sub(1);
        let y2 = (by + 1).min(grid.height - 1);
        for bx in 0..grid.width {
            let x0 = bx.saturating_sub(1);
            let x2 = (bx + 1).min(grid.width - 1);
            let c = logs[by * grid.width + bx];
            let avg4 = 0.25
                * (logs[by * grid.width + x0]
                    + logs[by * grid.width + x2]
                    + logs[y0 * grid.width + bx]
                    + logs[y2 * grid.width + bx]);
            out[by * grid.width + bx] = ((0.80 * c + 0.20 * avg4).exp() - C0).max(0.0);
        }
    }
    out
}

#[inline]
pub(super) fn block_variance(cell_var: &[f32], stride: usize, block: Block) -> f32 {
    let cells = block.kind.cells();
    if cells == 1 {
        return cell_var[block.y * stride + block.x];
    }
    let mut sum = 0.0f32;
    let mut min_v = f32::INFINITY;
    for dy in 0..cells {
        for dx in 0..cells {
            let v = cell_var[(block.y + dy) * stride + block.x + dx];
            sum += v;
            min_v = min_v.min(v);
        }
    }
    let mean = sum / (cells * cells) as f32;
    0.70 * mean + 0.30 * min_v
}

#[inline]
pub(super) fn block_precision_from_variance(
    var: f32,
    kind: Kind,
    eff_precision: f32,
    options: VarDctOptions,
) -> u16 {
    let size_scale = if kind == Kind::Dct8 {
        1.0
    } else {
        f32::from(options.large_precision) * 0.01
    };
    if options.texture == 0 {
        return (eff_precision * size_scale).round().clamp(1.0, 256.0) as u16;
    }
    // Optimal SSIM variance AQ: qf ~ ((REF_VAR + C0) / (var + C0))^alpha.
    // Negative options.texture boosts smooth blocks and coarsens high-variance textures.
    pub(super) const C0: f32 = 0.0005;
    pub(super) const REF_VAR: f32 = 0.0035;
    let alpha = -f32::from(options.texture) * 0.008; // texture = -50 -> alpha = 0.40
    let aq_scale = ((REF_VAR + C0) / (var + C0))
        .powf(alpha)
        .clamp(0.45, 1.65);
    let raw = (eff_precision * size_scale * aq_scale)
        .round()
        .clamp(1.0, 256.0) as u16;
    let step = (eff_precision as u16 / 12).clamp(1, 4);
    if step <= 1 {
        raw
    } else {
        (((raw + step / 2) / step) * step).clamp(1, 256)
    }
}

pub(super) fn chroma_map(
    (columns, rows): (usize, usize),
    blocks: &[Block],
    offsets: &[usize],
    transforms: &[f32],
    tables: &Tables,
    enabled: bool,
) -> Vec<[i16; 2]> {
    let mut correlations = vec![[0; 2]; columns * rows];
    if !enabled {
        return correlations;
    }
    let tile_count = correlations.len();
    let accumulate_range = |range: std::ops::Range<usize>| -> Vec<[f32; 4]> {
        let mut sums = vec![[0.0f32; 4]; tile_count];
        for idx in range {
            let block = blocks[idx];
            let area = block.kind.side().pow(2);
            let base = 3 * offsets[idx];
            let t0 = &transforms[base..base + area];
            let t1 = &transforms[base + area..base + 2 * area];
            let t2 = &transforms[base + 2 * area..base + 3 * area];
            let weights = tables.weights(block.kind);
            let w0 = &weights[0];
            let w2 = &weights[2];
            let tile = (block.y / 8) * columns + block.x / 8;
            let statistics = &mut sums[tile];
            for &k in &tables.order(block.kind)[block.kind.cells().pow(2)..] {
                let y = t1[k];
                let wx2 = w0[k] * w0[k];
                let wb2 = w2[k] * w2[k];
                statistics[0] += wx2 * y * y;
                statistics[1] += wx2 * y * t0[k];
                statistics[2] += wb2 * y * y;
                statistics[3] += wb2 * y * (t2[k] - y);
            }
        }
        sums
    };

    #[cfg(feature = "parallel")]
    let sums = if blocks.len() >= 1024 {
        use rayon::prelude::*;
        let chunk = (blocks.len() / rayon::current_num_threads().max(1)).max(256);
        let parts: Vec<Vec<[f32; 4]>> = (0..blocks.len())
            .step_by(chunk)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|start| accumulate_range(start..(start + chunk).min(blocks.len())))
            .collect();
        let mut total = vec![[0.0f32; 4]; tile_count];
        for part in parts {
            for (dst, src) in total.iter_mut().zip(part) {
                for c in 0..4 {
                    dst[c] += src[c];
                }
            }
        }
        total
    } else {
        accumulate_range(0..blocks.len())
    };
    #[cfg(not(feature = "parallel"))]
    let sums = accumulate_range(0..blocks.len());

    // Regularize strongly in weighted-energy space so noisy tiles stay near zero
    // without amplifying Y quantization error into X/B.
    for (correlation, [ex, yx, eb, yb]) in correlations.iter_mut().zip(sums) {
        let cx = (yx * DEFAULT_COLOR_FACTOR / (ex + 1_500_000.0))
            .round()
            .clamp(-48.0, 48.0) as i16;
        let cb = (yb * DEFAULT_COLOR_FACTOR / (eb + 40_000.0))
            .round()
            .clamp(-48.0, 48.0) as i16;
        *correlation = [
            if cx.abs() <= 1 { 0 } else { cx },
            if cb.abs() <= 1 { 0 } else { cb },
        ];
    }
    correlations
}

pub(super) struct BlockContextLayout {
    pub(super) count: usize,
    pub(super) qf_thresholds: Vec<u16>,
    pub(super) ctx: [[[usize; 3]; 3]; BAND_COUNT],
}

impl BlockContextLayout {
    pub(super) fn from_blocks(blocks: &[Block], quant: &[u16]) -> Self {
        let mut used = [false; 3];
        for block in blocks {
            used[block.kind as usize] = true;
        }
        let kind_count = used.iter().filter(|&&u| u).count();

        // Split AC contexts by raw_quant_field quantiles when AQ spans a meaningful range.
        // For single-kind DCT8 frames, use 3 qf buckets (smooth/mid/busy) on luma and 2 on chroma.
        // For multi-size frames (including DCT8+DCT16+DCT32), share one large-transform context
        // pair between DCT16 and DCT32 so qf_thresholds stay active within <= 8 contexts.
        let has_large = used[1] || used[2];
        let mut qf_thresholds = Vec::new();
        if blocks.len() >= 256 {
            let mut sorted_q = quant.to_vec();
            sorted_q.sort_unstable();
            let n = sorted_q.len();
            if kind_count == 1 {
                let t1 = sorted_q[n / 3];
                let t2 = sorted_q[2 * n / 3];
                if t2 >= t1 + 3 && t1 >= 1 && t2 < 256 {
                    qf_thresholds.push(t1);
                    qf_thresholds.push(t2);
                } else {
                    let lo = sorted_q[n / 5];
                    let med = sorted_q[n / 2];
                    let hi = sorted_q[n * 4 / 5];
                    if hi >= lo + 3 && med >= 1 && med < 256 {
                        qf_thresholds.push(med);
                    }
                }
            } else {
                let lo = sorted_q[n / 5];
                let med = sorted_q[n / 2];
                let hi = sorted_q[n * 4 / 5];
                if hi >= lo + 3 && med >= 1 && med < 256 {
                    qf_thresholds.push(med);
                }
            }
        }
        let qf_buckets = qf_thresholds.len() + 1;

        let mut ctx = [[[0; 3]; 3]; BAND_COUNT];
        let mut next = 0usize;
        // Luma (class 0): dedicated contexts per (DCT8 vs large, qf_bucket).
        if used[0] {
            for qb in 0..qf_buckets {
                ctx[0][0][qb] = next;
                next += 1;
            }
        }
        if has_large {
            for qb in 0..qf_buckets {
                let id = next;
                next += 1;
                if used[1] {
                    ctx[0][1][qb] = id;
                }
                if used[2] {
                    ctx[0][2][qb] = id;
                }
            }
        }
        // Chroma (classes 1 and 2): for single-kind with 3 qf buckets, split low vs high qf (2 ctx each).
        for class in 1..BAND_COUNT {
            if kind_count == 1 && qf_buckets == 3 && used[0] {
                let lo_id = next;
                let hi_id = next + 1;
                next += 2;
                ctx[class][0][0] = lo_id;
                ctx[class][0][1] = lo_id;
                ctx[class][0][2] = hi_id;
            } else {
                if used[0] {
                    let id = next;
                    next += 1;
                    for qb in 0..qf_buckets {
                        ctx[class][0][qb] = id;
                    }
                }
                if has_large {
                    let id = next;
                    next += 1;
                    for qb in 0..qf_buckets {
                        if used[1] {
                            ctx[class][1][qb] = id;
                        }
                        if used[2] {
                            ctx[class][2][qb] = id;
                        }
                    }
                }
            }
        }
        if next > 8 {
            return Self::without_qf(used);
        }
        Self {
            count: next.max(1),
            qf_thresholds,
            ctx,
        }
    }

    pub(super) fn without_qf(used: [bool; 3]) -> Self {
        let mut ctx = [[[0; 3]; 3]; BAND_COUNT];
        let mut next = 0usize;
        for k in 0..3 {
            if used[k] {
                ctx[0][k] = [next; 3];
                next += 1;
            }
        }
        for class in 1..BAND_COUNT {
            if used[0] {
                ctx[class][0] = [next; 3];
                next += 1;
            }
            if used[1] || used[2] {
                let id = next;
                next += 1;
                if used[1] {
                    ctx[class][1] = [id; 3];
                }
                if used[2] {
                    ctx[class][2] = [id; 3];
                }
            }
        }
        Self {
            count: next.max(1),
            qf_thresholds: Vec::new(),
            ctx,
        }
    }

    #[inline]
    pub(super) fn at(&self, class: usize, kind: Kind, qf: u16) -> usize {
        let mut qb = 0usize;
        for &t in &self.qf_thresholds {
            qb += usize::from(qf > t);
        }
        self.ctx[class][kind as usize][qb]
    }

    #[inline]
    pub(super) fn ac_contexts(&self) -> usize {
        self.count * (37 + 458)
    }

    pub(super) fn write(&self, out: &mut BitWriter) {
        out.put(0, 1); // Explicit block context map.
        out.put(0, 12); // No DC thresholds (3 x 4 bits).
        out.put(self.qf_thresholds.len() as u16, 4);
        for &t in &self.qf_thresholds {
            let v = t - 1;
            if v < 4 {
                out.put(0, 2);
                out.put(v, 2);
            } else if v < 12 {
                out.put(1, 2);
                out.put(v - 4, 3);
            } else if v < 44 {
                out.put(2, 2);
                out.put(v - 12, 5);
            } else {
                out.put(3, 2);
                out.put(v - 44, 8);
            }
        }
        out.put(1, 1); // Simple context map (count <= 8).
        let bits = if self.count <= 1 {
            0
        } else {
            (self.count - 1).ilog2() as u8 + 1
        };
        out.put(u16::from(bits), 2);
        let qf_buckets = self.qf_thresholds.len() + 1;
        for class in 0..BAND_COUNT {
            for order in 0..ORDER_COUNT {
                for qb in 0..qf_buckets {
                    let entry = match order {
                        0 => self.ctx[class][0][qb],
                        2 => self.ctx[class][1][qb],
                        3 => self.ctx[class][2][qb],
                        _ => 0,
                    };
                    out.put(entry as u16, bits);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rdoq_group(
    grid: Grid,
    group: usize,
    tiles: (usize, usize),
    blocks: &[Block],
    locations: &[usize],
    offsets: &[usize],
    transforms: &[f32],
    quant: &[u16],
    correlation: &[[i16; 2]],
    multiplier: f32,
    tables: &Tables,
    order: &Orders,
    bc_layout: &BlockContextLayout,
    bit_costs: &model::BitCosts,
) -> Vec<(usize, Vec<i16>)> {
    let region = grid.group(group);
    let mut nonzeros = vec![[0; BAND_COUNT]; region.width * region.height];
    let mut out = Vec::new();
    let mut raw = [0.0f32; 1024];
    let mut q_scan = [0i16; 1024];
    let mut nz_pos = Vec::with_capacity(1024);

    for by in 0..region.height {
        for bx in 0..region.width {
            let (ax, ay) = (region.x + bx, region.y + by);
            let block_idx = locations[ay * grid.width + ax];
            let block = blocks[block_idx];
            if block.x != ax || block.y != ay {
                continue;
            }
            let kind = block.kind;
            let side = kind.side();
            let cells = kind.cells();
            let low = cells * cells;
            let area = side * side;
            let tile = (block.y / 8) * tiles.0 + block.x / 8;
            let color = correlation[tile];
            let from_y = [
                f32::from(color[0]) / DEFAULT_COLOR_FACTOR,
                0.0,
                1.0 + f32::from(color[1]) / DEFAULT_COLOR_FACTOR,
            ];
            let ac_scale = multiplier * f32::from(quant[block_idx]);
            let weights = tables.weights(kind);
            let t_base = 3 * offsets[block_idx];
            let mut block_q = vec![0i16; 3 * area];

            for (class, channel) in LUMA_FIRST.into_iter().enumerate() {
                let scan = order.order(kind, channel);
                let w_c = &weights[channel];
                let w1 = &weights[1];
                let t_c = &transforms[t_base + channel * area..t_base + (channel + 1) * area];
                let bc = bc_layout.at(class, kind, quant[block_idx]);
                let prediction = predict_count(&nonzeros, region.width, bx, by, channel);
                let count_ctx = count_context(bc_layout.count, bc, prediction);
                let lambda = [0.080f32, 0.076, 0.080][channel];
                let init_thresh = [0.55f32, 0.52, 0.55][channel];

                // Compute scaled raw coefficients and initial candidates.
                let mut nz = 0usize;
                for pos in low..area {
                    let at = scan[pos];
                    let val = if channel == 1 {
                        t_c[at] * (w_c[at] * ac_scale)
                    } else {
                        let y_q = block_q[area + at];
                        let y_rec = if y_q == 0 {
                            0.0
                        } else {
                            dequantize(y_q, 1) / (w1[at] * ac_scale)
                        };
                        (t_c[at] - y_rec * from_y[channel]) * (w_c[at] * ac_scale)
                    };
                    raw[pos] = val;
                    let mag = val.abs();
                    let q = if mag < init_thresh {
                        0
                    } else {
                        (mag.round().clamp(1.0, 32767.0) * val.signum()) as i16
                    };
                    q_scan[pos] = q;
                    nz += usize::from(q != 0);
                }

                // Step 1: full RDOQ interior level refinement (including |q| >= 2 on all channels
                // and exact next-token prev-flag delta when dropping interior ±1s).
                if nz > 0 {
                    let mut left = nz;
                    let mut prev = usize::from(left <= area / 16);
                    for pos in low..area {
                        if left == 0 {
                            break;
                        }
                        let q = q_scan[pos];
                        if q != 0 {
                            let ac_ctx = ac_context(bc_layout.count, bc, pos, left, prev, low);
                            let r = raw[pos];
                            let cur_err = dequantize(q, channel) - r;
                            let cur_cost = cur_err * cur_err
                                + lambda * bit_costs.token_bits(ac_ctx, pack_signed(q));
                            if q.abs() >= 2 {
                                let alt = q - q.signum();
                                let alt_err = dequantize(alt, channel) - r;
                                let alt_cost = alt_err * alt_err
                                    + lambda * bit_costs.token_bits(ac_ctx, pack_signed(alt));
                                if alt_cost < cur_cost {
                                    q_scan[pos] = alt;
                                }
                                prev = 1;
                                left -= 1;
                            } else if left > 1 {
                                let next_delta = if pos + 1 < area {
                                    let next_tok = pack_signed(q_scan[pos + 1]);
                                    let ctx_keep =
                                        ac_context(bc_layout.count, bc, pos + 1, left - 1, 1, low);
                                    let ctx_drop =
                                        ac_context(bc_layout.count, bc, pos + 1, left - 1, 0, low);
                                    bit_costs.token_bits(ctx_drop, next_tok)
                                        - bit_costs.token_bits(ctx_keep, next_tok)
                                } else {
                                    0.0
                                };
                                let ac_ctx_drop =
                                    ac_context(bc_layout.count, bc, pos, left - 1, prev, low);
                                let zero_cost = r * r
                                    + lambda
                                        * (bit_costs.token_bits(ac_ctx_drop, 0)
                                            + next_delta
                                            + bit_costs.token_bits(count_ctx, (nz - 1) as u16)
                                            - bit_costs.token_bits(count_ctx, nz as u16));
                                if zero_cost < cur_cost {
                                    q_scan[pos] = 0;
                                    nz -= 1;
                                    left -= 1;
                                    prev = 0;
                                } else {
                                    prev = 1;
                                    left -= 1;
                                }
                            } else {
                                prev = 1;
                                left -= 1;
                            }
                        } else {
                            prev = 0;
                        }
                    }
                }

                // Step 2: exact backward trailing-zero truncation.
                if nz > 0 {
                    nz_pos.clear();
                    for pos in low..area {
                        if q_scan[pos] != 0 {
                            nz_pos.push(pos);
                        }
                    }
                    let mut cum_delta = 0.0f32;
                    let mut best_delta = 0.0f32;
                    let mut best_drop = 0usize;
                    for drop in 1..=nz {
                        let m = nz - drop + 1;
                        let pos_last = nz_pos[m - 1];
                        let prev_nz = if m > 1 { nz_pos[m - 2] } else { low - 1 };
                        let r = raw[pos_last];
                        let err = dequantize(q_scan[pos_last], channel) - r;
                        let delta_d = r * r - err * err;

                        let mut saved_bits = bit_costs.token_bits(count_ctx, m as u16)
                            - bit_costs.token_bits(count_ctx, (m - 1) as u16);
                        let start_prev = usize::from(prev_nz >= low || m <= area / 16);
                        for z in (prev_nz + 1)..pos_last {
                            let p_flag = if z == prev_nz + 1 { start_prev } else { 0 };
                            let ctx = ac_context(bc_layout.count, bc, z, 1, p_flag, low);
                            saved_bits += bit_costs.token_bits(ctx, 0);
                        }
                        let p_last = if pos_last == prev_nz + 1 {
                            start_prev
                        } else {
                            0
                        };
                        let last_ctx = ac_context(bc_layout.count, bc, pos_last, 1, p_last, low);
                        saved_bits += bit_costs.token_bits(last_ctx, pack_signed(q_scan[pos_last]));

                        cum_delta += delta_d - lambda * saved_bits;
                        if cum_delta < best_delta {
                            best_delta = cum_delta;
                            best_drop = drop;
                        }
                    }
                    if best_drop > 0 {
                        for &pos in &nz_pos[nz - best_drop..] {
                            q_scan[pos] = 0;
                        }
                        nz -= best_drop;
                    }
                }

                store_count(
                    &mut nonzeros,
                    region.width,
                    bx,
                    by,
                    (cells, cells),
                    channel,
                    nz,
                );
                let dst = &mut block_q[channel * area..(channel + 1) * area];
                for pos in low..area {
                    dst[scan[pos]] = q_scan[pos];
                }
            }
            out.push((block_idx, block_q));
        }
    }
    out
}

