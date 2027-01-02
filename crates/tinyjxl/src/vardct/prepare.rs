use super::*;

impl PreparedVarDct {
    /// Prepare pixel XYB conversion, prefiltering, partitioning, and forward DCTs once.
    pub fn new(
        pixels: Pixels<'_>,
        width: u32,
        height: u32,
        options: VarDctOptions,
        tuning: Option<VarDctTuning>,
    ) -> Result<Self, EncodeError> {
        let (width, height) = (width as usize, height as usize);
        if !(1..=MAX_SIDE).contains(&width)
            || !(1..=MAX_SIDE).contains(&height)
            || width * height > MAX_PIXELS
        {
            return Err(EncodeError::Dimensions);
        }
        validate_options(options)?;
        if let Some(t) = tuning {
            validate_tuning(t)?;
        }
        let tuning = tuning.unwrap_or_default();
        let (samples, channels) = match pixels {
            Pixels::Rgb(samples) => (samples, 3),
            Pixels::Rgba(samples) => (samples, 4),
        };
        if samples.len() != width * height * channels {
            return Err(EncodeError::RasterLength);
        }
        let crop = tuning
            .transparent_padding
            .filter(|_| channels == 4)
            .and_then(|margin| crop_transparency(samples, width, height, margin.map(usize::from)));
        let width = crop.as_ref().map_or(width, |(_, width, _, _)| *width);
        let height = crop.as_ref().map_or(height, |(_, _, height, _)| *height);
        let samples = crop
            .as_ref()
            .map_or(samples, |(_, _, _, samples)| samples.as_slice());
        let placement = crop.as_ref().map(|(placement, _, _, _)| *placement);
        let grid = Grid::new(width, height);
        let converter = xyb::Encoder::new();
        let mut input = vec![[0.0f32; 3]; width * height];
        #[cfg(feature = "parallel")]
        if width * height >= 16_384 && height > 1 {
            use rayon::prelude::*;
            input
                .par_chunks_exact_mut(width)
                .zip(samples.par_chunks_exact(width * channels))
                .for_each(|(out_row, in_row)| converter.convert_slice(in_row, channels, out_row));
        } else {
            converter.convert_slice(samples, channels, &mut input);
        }
        #[cfg(not(feature = "parallel"))]
        converter.convert_slice(samples, channels, &mut input);

        if channels == 4 {
            filter::extend_transparent_colors(&mut input, samples, width);
        }
        let cell_var = compute_cell_variance(&input, (width, height), grid);
        let prefiltered = filter::prefilter(input, (width, height), options.prefilter);
        let (blocks, locations, offsets, transforms, dc_averages, correlation, lf_blocks) =
            if options.max_transform == 8 {
                let (blocks, locations) = partition_dct8(grid);
                let (offsets, transforms, dc_averages) =
                    forward_all_blocks(grid, (width, height), &prefiltered, &blocks, options);
                let base_options = FrameOptions {
                    chroma: options.chroma,
                    gaborish: options.prefilter != 0,
                    epf: options.epf,
                    smooth_dc: options.smooth_dc,
                };
                let base_tables = Tables::new(base_options, &Matrices::new());
                let tiles = (grid.width.div_ceil(8), grid.height.div_ceil(8));
                let correlation = chroma_map(
                    tiles,
                    &blocks,
                    &offsets,
                    &transforms,
                    &base_tables,
                    options.local_chroma,
                );
                let lf_count = grid.lf_group_count();
                let mut lf_blocks = vec![Vec::new(); lf_count];
                for (id, block) in blocks.iter().enumerate() {
                    lf_blocks[grid.lf_group_index(block.x, block.y)].push(id);
                }
                (
                    blocks,
                    locations,
                    offsets,
                    transforms,
                    dc_averages,
                    correlation,
                    lf_blocks,
                )
            } else {
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            };

        let group_count = grid.group_count();
        let alpha_planes: Vec<_> = if channels == 4 {
            (0..group_count)
                .map(|group| {
                    let pixels = grid.group(group).pixels(width, height);
                    vec![pixels.plane(|x, y| i16::from(samples[4 * (y * width + x) + 3]))]
                })
                .collect()
        } else {
            Vec::new()
        };
        let alpha_only: Vec<u8> = if channels == 4 {
            samples.chunks_exact(4).map(|p| p[3]).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            width,
            height,
            channels,
            placement,
            grid,
            prefilter: options.prefilter,
            max_transform: options.max_transform,
            merge_tolerance: options.merge_tolerance,
            prefiltered,
            blocks,
            locations,
            offsets,
            transforms,
            dc_averages,
            cell_var,
            local_chroma: options.local_chroma,
            correlation,
            lf_blocks,
            alpha_planes,
            alpha_only,
        })
    }

    /// Encode this prepared image using the given quantization and entropy options.
    ///
    /// `options.prefilter`, `options.max_transform`, and `options.merge_tolerance` must match
    /// the options passed to [`PreparedVarDct::new`].
    pub fn encode(
        &self,
        options: VarDctOptions,
        tuning: Option<VarDctTuning>,
    ) -> Result<Vec<u8>, EncodeError> {
        validate_options(options)?;
        if let Some(t) = tuning {
            validate_tuning(t)?;
        }
        if options.prefilter != self.prefilter
            || options.max_transform != self.max_transform
            || options.merge_tolerance != self.merge_tolerance
        {
            return Err(EncodeError::Quantization);
        }
        let has_tuning = tuning.is_some();
        let tuning = tuning.unwrap_or_default();
        let grid = self.grid;
        let width = self.width;
        let height = self.height;
        let channels = self.channels;
        let frame_options = FrameOptions {
            chroma: options.chroma,
            gaborish: options.prefilter != 0,
            epf: options.epf,
            smooth_dc: options.smooth_dc,
        };
        let matrices = Matrices::tuned(
            options.spectral_bias,
            options.ac_chroma_percent,
            tuning.low_band_bias,
            true,
        );
        let tables = Tables::new(frame_options, &matrices);
        let base_global_scale =
            (u32::from(GLOBAL_SCALE) * u32::from(options.scale_percent) + 50) / 100;
        let (global_scale, eff_precision) = if options.texture != 0 && options.precision < 32 {
            let boost = (32.0 / f32::from(options.precision))
                .min(base_global_scale as f32 / 512.0)
                .max(1.0);
            let gs = (base_global_scale as f32 / boost)
                .round()
                .clamp(512.0, 8192.0) as u16;
            let ep = f32::from(options.precision) * (base_global_scale as f32 / f32::from(gs));
            (gs, ep)
        } else {
            (base_global_scale as u16, f32::from(options.precision))
        };
        let base_dc = if options.dc_precision == 16 {
            // Keep default DC precision >= 16 at low bitrate, and scale smoothly with precision
            // so DC quantization never bottlenecks high-quality SSIM/SSIMULACRA2.
            let eff_ac = f32::from(options.precision) * f32::from(options.scale_percent) * 0.01;
            (13.0 + eff_ac * 0.85).round().clamp(16.0, 48.0) as u32
        } else {
            u32::from(options.dc_precision)
        };
        let dc_precision = ((base_dc * u32::from(GLOBAL_SCALE)
            + u32::from(global_scale) / 2)
            / u32::from(global_scale))
        .clamp(1, 255) as u8;
        let multiplier = f32::from(global_scale) * (1.0 / 65_536.0);
        let dc_matrix = (options.dc_chroma_percent != [100; 2]).then(|| {
            let [x, b] = options.dc_chroma_percent;
            let scale = [x, 100, b];
            std::array::from_fn(|c| to_half(12_800.0 * DC_SCALE[c] / f32::from(scale[c])))
        });
        let dc_base = dc_matrix.map_or(DC_SCALE, |weights| weights.map(|v| from_half(v) / 128.0));
        let dc_weights = dc_base.map(|value| value / (multiplier * f32::from(dc_precision)));

        let rdo_state = (options.max_transform > 8).then(|| {
            let (blocks, locations) = rdo_partition(
                grid,
                (width, height),
                &self.prefiltered,
                &self.cell_var,
                eff_precision,
                multiplier,
                &tables,
                options,
            );
            let (offsets, transforms, dc_averages) =
                forward_all_blocks(grid, (width, height), &self.prefiltered, &blocks, options);
            let lf_count = grid.lf_group_count();
            let mut lf_blocks = vec![Vec::new(); lf_count];
            for (id, block) in blocks.iter().enumerate() {
                lf_blocks[grid.lf_group_index(block.x, block.y)].push(id);
            }
            (blocks, locations, offsets, transforms, dc_averages, lf_blocks)
        });
        let blocks: &[Block] = rdo_state
            .as_ref()
            .map_or(self.blocks.as_slice(), |s| s.0.as_slice());
        let locations: &[usize] = rdo_state
            .as_ref()
            .map_or(self.locations.as_slice(), |s| s.1.as_slice());
        let offsets: &[usize] = rdo_state
            .as_ref()
            .map_or(self.offsets.as_slice(), |s| s.2.as_slice());
        let transforms: &[f32] = rdo_state
            .as_ref()
            .map_or(self.transforms.as_slice(), |s| s.3.as_slice());
        let dc_averages: &[[f32; 3]] = rdo_state
            .as_ref()
            .map_or(self.dc_averages.as_slice(), |s| s.4.as_slice());
        let lf_blocks: &[Vec<usize>] = rdo_state
            .as_ref()
            .map_or(self.lf_blocks.as_slice(), |s| s.5.as_slice());

        let dc_corr = fit_dc_correlation(dc_averages, grid, options.local_chroma);
        let [x_dc_ratio, b_dc_ratio] = dc_corr.dc_ratios();

        let dc_rate = if has_tuning {
            tuning.dc_rate
        } else {
            [0.16, 0.16, 0.16]
        };
        let want_targets = dc_rate.iter().any(|&rate| rate > 0.0);
        let mut dc = vec![[0i16; 3]; grid.len()];
        let mut targets = want_targets.then(|| vec![[0.0f32; 3]; grid.len()]);
        for (at_grid, &avg) in dc_averages.iter().enumerate() {
            let y_dc = (avg[1] / dc_weights[1]).round_ties_even() as i16;
            let y_val = f32::from(y_dc) * dc_weights[1];
            let x_dc = ((avg[0] - x_dc_ratio * y_val) / dc_weights[0]).round_ties_even() as i16;
            let b_dc = ((avg[2] - b_dc_ratio * y_val) / dc_weights[2]).round_ties_even() as i16;
            if [x_dc, y_dc, b_dc]
                .iter()
                .any(|&value| !(-2048..=2048).contains(&value))
            {
                return Err(EncodeError::Quantization);
            }
            dc[at_grid] = [x_dc, y_dc, b_dc];
            if let Some(target) = &mut targets {
                target[at_grid] = std::array::from_fn(|c| avg[c] / dc_weights[c]);
            }
        }
        if let Some(targets) = targets {
            fit_dc_prediction(
                &mut dc,
                &targets,
                grid,
                (width, height),
                (channels == 4).then_some(self.alpha_only.as_slice()),
                dc_weights,
                [x_dc_ratio, b_dc_ratio],
                dc_rate,
            );
        }

        let tiles = (grid.width.div_ceil(8), grid.height.div_ceil(8));
        let computed_correlation;
        let correlation: &[[i16; 2]] =
            if rdo_state.is_none() && options.local_chroma == self.local_chroma {
                &self.correlation
            } else {
                computed_correlation = chroma_map(
                    tiles,
                    blocks,
                    offsets,
                    transforms,
                    &tables,
                    options.local_chroma,
                );
                &computed_correlation
            };

        let quant: Vec<u16> = blocks
            .iter()
            .map(|block| {
                let var = block_variance(&self.cell_var, grid.width, *block);
                block_precision_from_variance(var, block.kind, eff_precision, options)
            })
            .collect();

        let total_coeffs = *offsets.last().unwrap_or(&0);
        let mut spectra = vec![0i16; 3 * total_coeffs];
        // Fused parallel quantization of luma + chroma AC into the flat spectra arena.
        let chunk_blocks = 128usize;
        let mut q_slices = Vec::with_capacity(blocks.len().div_ceil(chunk_blocks));
        let mut rem_spectra = spectra.as_mut_slice();
        let mut start = 0usize;
        while start < blocks.len() {
            let end = (start + chunk_blocks).min(blocks.len());
            let len = 3 * (offsets[end] - offsets[start]);
            let (s_chunk, s_rest) = rem_spectra.split_at_mut(len);
            rem_spectra = s_rest;
            q_slices.push((start, end, s_chunk));
            start = end;
        }
        let quantize_chunk = |start: usize, end: usize, s_chunk: &mut [i16]| {
            let base_offset = offsets[start];
            for idx in start..end {
                let block = blocks[idx];
                let kind = block.kind;
                let side = kind.side();
                let area = side * side;
                let low = kind.cells().pow(2);
                let tile = (block.y / 8) * tiles.0 + block.x / 8;
                let color = correlation[tile];
                let from_y = [
                    f32::from(color[0]) / DEFAULT_COLOR_FACTOR,
                    0.0,
                    1.0 + f32::from(color[1]) / DEFAULT_COLOR_FACTOR,
                ];
                let ac_scale = multiplier * f32::from(quant[idx]);
                let weights = tables.weights(kind);
                let t_base = 3 * offsets[idx];
                let s_base = 3 * (offsets[idx] - base_offset);
                let t0 = &transforms[t_base..t_base + area];
                let t1 = &transforms[t_base + area..t_base + 2 * area];
                let t2 = &transforms[t_base + 2 * area..t_base + 3 * area];
                let (s0_out, s_rest) = s_chunk[s_base..s_base + 3 * area].split_at_mut(area);
                let (s1_out, s2_out) = s_rest.split_at_mut(area);
                let w0 = &weights[0];
                let w1 = &weights[1];
                let w2 = &weights[2];
                for &k in &tables.order(kind)[low..] {
                    let w1_scale = w1[k] * ac_scale;
                    let q1 = quantize(t1[k] * w1_scale, 1);
                    s1_out[k] = q1;
                    let y = dequantize(q1, 1) / w1_scale;
                    s0_out[k] = quantize((t0[k] - y * from_y[0]) * w0[k] * ac_scale, 0);
                    s2_out[k] = quantize((t2[k] - y * from_y[2]) * w2[k] * ac_scale, 2);
                }
            }
        };
        #[cfg(feature = "parallel")]
        if q_slices.len() > 1 {
            use rayon::prelude::*;
            q_slices
                .into_par_iter()
                .for_each(|(s, e, chunk)| quantize_chunk(s, e, chunk));
        } else {
            for (s, e, chunk) in q_slices {
                quantize_chunk(s, e, chunk);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (s, e, chunk) in q_slices {
            quantize_chunk(s, e, chunk);
        }

        let bc_layout = BlockContextLayout::from_blocks(blocks, &quant);
        let natural_order = Orders::natural(&tables);
        let group_count = grid.group_count();

        // Pass 1: build initial AC models from scalar-quantized spectra to obtain
        // accurate per-context ANS bit costs for Pass-2 RDOQ.
        let extract_ac = |spec: &[i16], order: &Orders| -> Vec<Tokens> {
            #[cfg(feature = "parallel")]
            if group_count > 1 {
                use rayon::prelude::*;
                return (0..group_count)
                    .into_par_iter()
                    .map(|index| {
                        ac_tokens(
                            grid,
                            index,
                            blocks,
                            locations,
                            offsets,
                            &quant,
                            spec,
                            order,
                            &bc_layout,
                        )
                    })
                    .collect();
            }
            (0..group_count)
                .map(|index| {
                    ac_tokens(
                        grid,
                        index,
                        blocks,
                        locations,
                        offsets,
                        &quant,
                        spec,
                        order,
                        &bc_layout,
                    )
                })
                .collect()
        };

        let p1_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let rdoq_order = p1_order.as_ref().unwrap_or(&natural_order);
        let p1_tokens = extract_ac(&spectra, rdoq_order);
        let (p1_map, p1_models) = model::ac_models(&p1_tokens, bc_layout.ac_contexts());
        let bit_costs = model::BitCosts::from_models(&p1_map, &p1_models);
        drop(p1_tokens);

        // Pass 2 + Pass 3: closed-loop RDOQ per group (re-estimating ANS bit costs once
        // after initial RDOQ pruning so symbol probabilities match the pruned spectra).
        let run_rdoq_pass = |costs: &model::BitCosts, ord: &Orders, out_spec: &mut [i16]| {
            let run_group = |group: usize| -> Vec<(usize, Vec<i16>)> {
                rdoq_group(
                    grid,
                    group,
                    tiles,
                    blocks,
                    locations,
                    offsets,
                    transforms,
                    &quant,
                    correlation,
                    multiplier,
                    &tables,
                    ord,
                    &bc_layout,
                    costs,
                )
            };
            #[cfg(feature = "parallel")]
            let groups: Vec<Vec<(usize, Vec<i16>)>> = if group_count > 1 {
                use rayon::prelude::*;
                (0..group_count).into_par_iter().map(run_group).collect()
            } else {
                (0..group_count).map(run_group).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let groups: Vec<Vec<(usize, Vec<i16>)>> = (0..group_count).map(run_group).collect();
            for group_blocks in groups {
                for (block_idx, block_q) in group_blocks {
                    let base = 3 * offsets[block_idx];
                    out_spec[base..base + block_q.len()].copy_from_slice(&block_q);
                }
            }
        };
        run_rdoq_pass(&bit_costs, rdoq_order, &mut spectra);
        // Pass 3: refine RDOQ with updated post-RDOQ ANS probabilities.
        let p2_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let p2_ord = p2_order.as_ref().unwrap_or(&natural_order);
        let p2_tokens = extract_ac(&spectra, p2_ord);
        let (p2_map, p2_models) = model::ac_models(&p2_tokens, bc_layout.ac_contexts());
        let p2_costs = model::BitCosts::from_models(&p2_map, &p2_models);
        drop(p2_tokens);
        run_rdoq_pass(&p2_costs, p2_ord, &mut spectra);

        let lf_count = grid.lf_group_count();
        let single_group = group_count == 1;
        let alpha = channels == 4;
        let mut low = Vec::with_capacity(lf_count);
        let mut metadata = Vec::with_capacity(lf_count);
        let base_sharpness = if options.epf == 0 {
            0
        } else if options.sharpness == 4 && options.precision >= 18 {
            // Taper EPF sharpness smoothly at high quality so fine micro-texture is preserved.
            if options.precision >= 32 {
                1
            } else if options.precision >= 24 {
                2
            } else {
                3
            }
        } else {
            i16::from(options.sharpness)
        };
        for (group, ids) in lf_blocks.iter().enumerate() {
            let region = grid.lf_group(group);
            low.push(
                LUMA_FIRST
                    .map(|channel| region.plane(|x, y| dc[y * grid.width + x][channel]))
                    .into_iter()
                    .collect(),
            );
            let color_tiles = region.color_tiles();
            let y_to_x = color_tiles.plane(|x, y| correlation[y * tiles.0 + x][0]);
            let y_to_b = color_tiles.plane(|x, y| correlation[y * tiles.0 + x][1]);
            let transforms_and_quant = ids
                .iter()
                .map(|&i| blocks[i].kind.strategy())
                .chain(ids.iter().map(|&i| quant[i] as i16 - 1))
                .collect();
            metadata.push(vec![
                y_to_x,
                y_to_b,
                (ids.len(), transforms_and_quant),
                (region.width, vec![base_sharpness; region.len()]),
            ]);
        }
        let mut numeric_regions: Vec<&[photo::NumericPlanes]> = vec![&low, &metadata];
        let mut stream_cutoffs = vec![lf_count as i16];
        let first_region = usize::from(alpha && single_group);
        if alpha {
            if single_group {
                numeric_regions.insert(0, &self.alpha_planes);
                stream_cutoffs.insert(0, 0);
            } else {
                numeric_regions.push(&self.alpha_planes);
                stream_cutoffs.push((modular_ac_stream(lf_count, 0) - 1) as i16);
            }
        }
        let alpha_region = (alpha && tuning.adaptive_alpha).then_some(if single_group { 0 } else { 2 });
        let numeric = photo::NumericCoding::fit(&numeric_regions, &stream_cutoffs, alpha_region);

        // Pre-encode all shared frame/LF/metadata/alpha sections ONCE.
        let mut frame_header = BitWriter::default();
        write_frame_header(&mut frame_header, width, height, frame_options, alpha, self.placement);

        let mut base_global = BitWriter::default();
        write_lf_global(
            &mut base_global,
            &numeric,
            global_scale,
            dc_precision,
            dc_matrix,
            &bc_layout,
            dc_corr,
        );
        if alpha && single_group {
            numeric.write(&mut base_global, 0, 0);
        } else if alpha {
            // The untransformed alpha plane is stored in the AC groups.
            crate::write_modular_header(&mut base_global, false, None);
        }

        let (shared_lf_groups, shared_alpha_bits) = if single_group {
            base_global.put(0, 2); // No extra DC precision bits.
            numeric.write(&mut base_global, first_region, 0);
            wide(
                &mut base_global,
                lf_blocks[0].len() - 1,
                ceil_log2(grid.lf_group(0).len()),
            );
            numeric.write(&mut base_global, first_region + 1, 0);
            (Vec::new(), Vec::new())
        } else {
            base_global.align();
            let encode_lf = |index: usize| {
                let ids = &lf_blocks[index];
                let mut lf = BitWriter::default();
                lf.put(0, 2); // No extra DC precision bits.
                numeric.write(&mut lf, first_region, index);
                wide(&mut lf, ids.len() - 1, ceil_log2(grid.lf_group(index).len()));
                numeric.write(&mut lf, first_region + 1, index);
                lf.align();
                lf.output
            };
            #[cfg(feature = "parallel")]
            let lf_groups: Vec<Vec<u8>> = if lf_count > 1 {
                use rayon::prelude::*;
                (0..lf_count).into_par_iter().map(encode_lf).collect()
            } else {
                (0..lf_count).map(encode_lf).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let lf_groups: Vec<Vec<u8>> = (0..lf_count).map(encode_lf).collect();

            let alpha_bits: Vec<BitWriter> = if alpha {
                let encode_alpha = |index: usize| {
                    let mut w = BitWriter::default();
                    numeric.write(&mut w, 2, index);
                    w
                };
                #[cfg(feature = "parallel")]
                if group_count > 1 {
                    use rayon::prelude::*;
                    (0..group_count).into_par_iter().map(encode_alpha).collect()
                } else {
                    (0..group_count).map(encode_alpha).collect()
                }
                #[cfg(not(feature = "parallel"))]
                (0..group_count).map(encode_alpha).collect()
            } else {
                Vec::new()
            };
            (lf_groups, alpha_bits)
        };

        let encode_ac_variant = |order: &Orders| -> (usize, Vec<Vec<u8>>) {
            let ac = extract_ac(&spectra, order);
            let (map, models) = model::ac_models(&ac, bc_layout.ac_contexts());
            if single_group {
                let mut global = base_global.clone();
                matrices.write(&mut global, Some(blocks));
                global.put(0, ceil_log2(group_count)); // One histogram set.
                order.write(&mut global, &tables);
                photo::config(&mut global, &map, &models, false);
                write_ac(&mut global, &ac[0], &map, &models);
                global.align();
                let mut h = frame_header.clone();
                toc_entry(&mut h, global.output.len());
                h.align();
                let total_len = h.output.len() + global.output.len();
                (total_len, vec![global.output])
            } else {
                let mut hf = BitWriter::default();
                matrices.write(&mut hf, Some(blocks));
                hf.put(0, ceil_log2(group_count)); // One histogram set.
                order.write(&mut hf, &tables);
                photo::config(&mut hf, &map, &models, false);
                hf.align();

                let write_group = |(index, tokens): (usize, Tokens)| {
                    let mut group = BitWriter::default();
                    write_ac(&mut group, &tokens, &map, &models);
                    if alpha {
                        append_bits(&mut group, &shared_alpha_bits[index]);
                    }
                    group.align();
                    group.output
                };
                #[cfg(feature = "parallel")]
                let ac_groups: Vec<Vec<u8>> = if group_count > 1 {
                    use rayon::prelude::*;
                    ac.into_par_iter().enumerate().map(write_group).collect()
                } else {
                    ac.into_iter().enumerate().map(write_group).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let ac_groups: Vec<Vec<u8>> = ac.into_iter().enumerate().map(write_group).collect();

                let mut h = frame_header.clone();
                toc_entry(&mut h, base_global.output.len());
                for lf in &shared_lf_groups {
                    toc_entry(&mut h, lf.len());
                }
                toc_entry(&mut h, hf.output.len());
                for g in &ac_groups {
                    toc_entry(&mut h, g.len());
                }
                h.align();
                let mut variant_groups = Vec::with_capacity(1 + ac_groups.len());
                let payload_len = base_global.output.len()
                    + shared_lf_groups.iter().map(Vec::len).sum::<usize>()
                    + hf.output.len()
                    + ac_groups.iter().map(Vec::len).sum::<usize>();
                variant_groups.push(hf.output);
                variant_groups.extend(ac_groups);
                (h.output.len() + payload_len, variant_groups)
            }
        };

        let trained_order = if options.reorder {
            Orders::train(&tables, blocks, offsets, &spectra)
        } else {
            None
        };
        let (_, chosen_groups) = if let Some(trained) = trained_order {
            #[cfg(feature = "parallel")]
            let (natural_res, trained_res) =
                rayon::join(|| encode_ac_variant(&natural_order), || encode_ac_variant(&trained));
            #[cfg(not(feature = "parallel"))]
            let (natural_res, trained_res) =
                (encode_ac_variant(&natural_order), encode_ac_variant(&trained));
            if trained_res.0 < natural_res.0 {
                trained_res
            } else {
                natural_res
            }
        } else {
            encode_ac_variant(&natural_order)
        };

        if single_group {
            toc_entry(&mut frame_header, chosen_groups[0].len());
            frame_header.align();
            frame_header.output.extend_from_slice(&chosen_groups[0]);
            Ok(frame_header.output)
        } else {
            toc_entry(&mut frame_header, base_global.output.len());
            for lf in &shared_lf_groups {
                toc_entry(&mut frame_header, lf.len());
            }
            for g in &chosen_groups {
                toc_entry(&mut frame_header, g.len());
            }
            frame_header.align();
            let total_payload = base_global.output.len()
                + shared_lf_groups.iter().map(Vec::len).sum::<usize>()
                + chosen_groups.iter().map(Vec::len).sum::<usize>();
            frame_header.output.reserve(total_payload);
            frame_header.output.extend_from_slice(&base_global.output);
            for lf in shared_lf_groups {
                frame_header.output.extend_from_slice(&lf);
            }
            for g in chosen_groups {
                frame_header.output.extend_from_slice(&g);
            }
            Ok(frame_header.output)
        }
    }
}

pub(super) fn append_bits(dst: &mut BitWriter, src: &BitWriter) {
    while dst.bits >= 8 {
        dst.output.push(dst.pending as u8);
        dst.pending >>= 8;
        dst.bits -= 8;
    }
    if dst.bits == 0 {
        dst.output.extend_from_slice(&src.output);
        dst.pending = src.pending;
        dst.bits = src.bits;
    } else {
        let shift = dst.bits;
        let inv = 8 - shift;
        for &byte in &src.output {
            dst.output.push((dst.pending as u8) | (byte << shift));
            dst.pending = (byte >> inv).into();
        }
        let mut rem_bits = src.bits;
        let mut rem_val = src.pending;
        while rem_bits > 0 {
            let chunk = rem_bits.min(16);
            dst.put((rem_val & ((1 << chunk) - 1)) as u16, chunk);
            rem_val >>= chunk;
            rem_bits -= chunk;
        }
    }
}

pub(super) fn encode(
    pixels: Pixels<'_>,
    width: u32,
    height: u32,
    options: VarDctOptions,
    tuning: Option<VarDctTuning>,
) -> Result<Vec<u8>, EncodeError> {
    let prepared = PreparedVarDct::new(pixels, width, height, options, tuning)?;
    prepared.encode(options, tuning)
}

