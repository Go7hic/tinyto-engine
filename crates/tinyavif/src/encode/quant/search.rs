use super::*;

impl QuantizedTile {
    pub(in crate::encode) fn prepare(&mut self, block: &Block<'_>) -> QuantizedBlock {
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

    pub(super) fn block_samples<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn prepare_square<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn prepare_planes<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn neighbor_luma_ctx(&self, x: usize, y: usize) -> (usize, usize) {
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

    pub(super) fn set_sb_luma_ctx(&mut self, x: usize, y: usize, side: usize, mode: Mode) {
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

    pub(super) fn prepare_planes_rdoq<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn quantize_q8<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn refine_luma_tx_type<const SIDE: usize, const COUNT: usize>(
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

}
