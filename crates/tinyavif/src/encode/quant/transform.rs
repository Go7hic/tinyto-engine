use super::*;

impl QuantizedTile {
    pub(super) fn reconstruct<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn reconstruct_at<const SIDE: usize, const COUNT: usize, const DECODE: bool>(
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

    pub(super) fn luma_ac<const SIDE: usize, const COUNT: usize>(&self, block: &Block<'_>) -> [i32; COUNT] {
        self.luma_ac_at::<SIDE, COUNT>([block.x, block.y])
    }

    pub(super) fn luma_ac_at<const SIDE: usize, const COUNT: usize>(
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

    pub(in crate::encode) fn write_alphas(&mut self, writer: &mut RangeWriter, alphas: [i8; 2]) {
        self.alpha_coder.write(writer, alphas);
    }

    pub(super) fn transform<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn quantize_dc_only<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn quantize<const SIDE: usize, const COUNT: usize>(
        &self,
        coefficient: impl Fn(usize) -> i32,
        plane: usize,
        rate: i64,
        weights: Option<&[u8]>,
    ) -> Plane<COUNT> {
        let tx_type_rate_q8 = if plane == 0 && SIDE <= 16 { 384 } else { 0 };
        self.quantize_with_tx_rate::<SIDE, COUNT>(coefficient, plane, rate, weights, tx_type_rate_q8)
    }

    pub(super) fn quantize_with_tx_rate<const SIDE: usize, const COUNT: usize>(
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

    pub(super) fn matrix_weights<const SIDE: usize>(&self, plane: usize) -> Option<&'static [u8]> {
        let chroma = plane != 0;
        qmatrix::weights(SIDE, self.matrix[usize::from(chroma)], chroma)
    }

    pub(super) fn step(&self, i: usize, plane: usize, ac: i32, matrix: Option<&[u8]>) -> i32 {
        let step = if i == 0 { self.dc[plane] } else { ac };
        matrix.map_or(step, |matrix| (step * i32::from(matrix[i]) + 16) >> 5)
    }

    pub(super) fn dequantize<const SIDE: usize>(level: i32, step: i32) -> i32 {
        (step * level) / if SIDE == 32 { 2 } else { 1 }
    }

    pub(super) fn references<const SIDE: usize>(&self, plane: usize, x: usize, y: usize) -> References<SIDE> {
        let needs_corner = if plane == 0 {
            self.diagonal_rate != 0 || self.prediction.luma_angle_rate.is_some()
        } else {
            self.block_options.directional_chroma
        };
        self.references_at(plane, x, y, needs_corner)
    }

    pub(super) fn references_at<const SIDE: usize>(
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

    pub(in crate::encode) fn write(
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

    pub(super) fn coefficient_contexts(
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

    pub(super) fn store_coefficient_contexts(&mut self, at: usize, span: usize, state: [Neighbor; 3]) {
        let stride = self.stride / MIN_BLOCK;
        for row in 0..span {
            let start = at + row * stride;
            self.neighbors[start..start + span].fill(state);
        }
    }
}

pub(super) fn plane_steps(table: &[i32; 256], index: u8, [u, v]: [i8; 2]) -> [i32; 3] {
    [0, u, v].map(|delta| table[index.saturating_add_signed(delta) as usize])
}
