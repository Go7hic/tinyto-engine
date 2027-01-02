use super::*;

#[derive(Clone, Copy)]
pub(super) struct OlderReferenceSearch {
    pub(super) finalists: usize,
    pub(super) radius: i16,
    pub(super) error_allowance_percent: i64,
    pub(super) sampled_slack_percent: Option<i32>,
}

pub(super) fn older_reference_search() -> OlderReferenceSearch {
    crate::scoped_once!(OlderReferenceSearch, || {
        let value = |key, default| {
            crate::preset::tuning_var(key)
                .ok()
                .and_then(|value| value.parse::<i64>().ok())
                .unwrap_or(default)
        };
        OlderReferenceSearch {
            finalists: value("R117_REF_BUDGET", 2).clamp(0, 6) as usize,
            radius: value("R117_REF_RADIUS", 32).clamp(2, 64) as i16,
            error_allowance_percent: value("R117_REF_GUARD", 8).clamp(0, 30),
            sampled_slack_percent: i32::try_from(value("R117_REF_PRUNE", -1))
                .ok()
                .filter(|percent| (0..=100).contains(percent)),
        }
    })
}

pub(super) fn p_regional_search() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_P_REGIONS").as_deref() == Ok("1"))
}

pub(super) struct MotionProbe {
    pub(super) source: [[i32; 8]; 8],
    pub(super) position: [usize; 2],
    pub(super) dimensions: [usize; 2],
    pub(super) side: usize,
    pub(super) samples_per_axis: usize,
    pub(super) step: usize,
}

impl MotionProbe {
    pub(super) fn new<T: Copy + Into<i32>>(
        plane: &Plane<'_, T>,
        [x, y]: [usize; 2],
        side: usize,
        budget: usize,
    ) -> Self {
        let samples_per_axis = side.min(if budget == 1 { 4 } else { 8 });
        let step = side / samples_per_axis;
        let mut source = [[0; 8]; 8];
        for (row, line) in source[..samples_per_axis].iter_mut().enumerate() {
            for (col, cell) in line[..samples_per_axis].iter_mut().enumerate() {
                *cell = plane.original(x + col * step + step / 2, y + row * step + step / 2);
            }
        }
        Self {
            source,
            position: [x, y],
            dimensions: [plane.stride, plane.rows],
            side,
            samples_per_axis,
            step,
        }
    }

    pub(super) fn score(&self, reference: &[u8], vector: Vector, cutoff: i32) -> Option<i32> {
        self.score_with_rate(reference, vector, vector.estimated_bits() as i32, cutoff)
    }

    pub(super) fn score_with_rate(&self, reference: &[u8], vector: Vector, rate: i32, cutoff: i32) -> Option<i32> {
        self.score_with_boundary(reference, vector, rate, cutoff, 0)
    }

    pub(super) fn score_with_boundary(
        &self, reference: &[u8], vector: Vector, rate: i32, cutoff: i32, margin: u8,
    ) -> Option<i32> {
        if rate >= cutoff {
            return None;
        }
        let [x, y] = self.position;
        let [stride, rows] = self.dimensions;
        let fx = i32::from(vector.x & 3);
        let fy = i32::from(vector.y & 3);
        let right = usize::from(fx != 0);
        let down = usize::from(fy != 0);
        let rx = x.checked_add_signed(isize::from(vector.x >> 2))
            .filter(|&at| at + self.side + right <= stride);
        let ry = y.checked_add_signed(isize::from(vector.y >> 2))
            .filter(|&at| at + self.side + down <= rows);
        let (Some(rx), Some(ry)) = (rx, ry) else {
            return self.boundary_score(reference, vector, rate, cutoff, margin);
        };
        let next_row = down * stride;
        let [a, b, c, d] = [(4 - fx) * (4 - fy), fx * (4 - fy), (4 - fx) * fy, fx * fy];
        let mut error = rate;
        let step = self.step;
        let inset = step / 2;
        let n = self.samples_per_axis;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r254_motion_probe_neon))]
        if matches!(step, 1 | 2 | 4) {
            let start = (ry + inset) * stride + rx + inset;
            if n == 8 {
                let row_step = stride * step;
                let last_row = start + 7 * row_step + next_row;
                let load_width = 8 * step + if step == 1 { right } else { 0 };
                if last_row + load_width <= reference.len() {
                    if right == 0 && down == 0 {
                        return match step {
                            1 => self.score_integer_8_neon::<1>(reference, start, row_step, rate, cutoff),
                            2 => self.score_integer_8_neon::<2>(reference, start, row_step, rate, cutoff),
                            _ => self.score_integer_8_neon::<4>(reference, start, row_step, rate, cutoff),
                        };
                    }
                    let layout = [start, row_step, right, next_row];
                    let weights = [a, b, c, d];
                    return match step {
                        1 => self.score_rows_neon::<1>(reference, layout, weights, rate, cutoff),
                        2 => self.score_rows_neon::<2>(reference, layout, weights, rate, cutoff),
                        _ => self.score_rows_neon::<4>(reference, layout, weights, rate, cutoff),
                    };
                }
            } else if n == 4 {
                let row_step = stride * step;
                let last_row = start + 3 * row_step + next_row;
                if last_row + 16 <= reference.len() {
                    return self.score_4_neon(
                        reference, [start, row_step, right, next_row], step, [a, b, c, d], rate, cutoff,
                    );
                }
            }
        }
        if right == 0 && down == 0 {
            let sampled_span = (n - 1) * step + 1;
            for (row, source) in self.source[..n].iter().enumerate() {
                let line = (ry + row * step + inset) * stride + rx + inset;
                let prediction = reference[line..line + sampled_span].iter().step_by(step);
                for (&pixel, &sample) in source[..n].iter().zip(prediction) {
                    error += pixel.abs_diff(i32::from(sample)) as i32;
                }
                if error >= cutoff {
                    return None;
                }
            }
            return Some(error);
        }
        let add = |row: usize, col: usize, predicted: i32, score: &mut i32| {
            *score += self.source[row][col].abs_diff(predicted) as i32;
        };
        if right == 0 || down == 0 {
            let neighbour = right + next_row;
            let weight = fx + fy;
            for row in 0..n {
                let start = (ry + row * step + inset) * stride + rx + inset;
                for col in 0..n {
                    let at = start + col * step;
                    let prediction = ((4-weight) * i32::from(reference[at])
                                        + weight * i32::from(reference[at+neighbour]) + 2) >> 2;
                    add(row,col,prediction,&mut error);
                }
                if error >= cutoff { return None; }
            }
        } else {
            for row in 0..n {
                let start = (ry + row * step + inset) * stride + rx + inset;
                for col in 0..n {
                    let at = start + col * step;
                    let pixel = |offset| i32::from(reference[at + offset]);
                    let prediction = (a * pixel(0) + b * pixel(1) + c * pixel(next_row)
                                        + d * pixel(next_row+1) + 8) >> 4;
                    add(row,col,prediction,&mut error);
                }
                if error >= cutoff { return None; }
            }
        }
        Some(error)
    }

    #[cold]
    pub(super) fn boundary_score(
        &self, reference: &[u8], vector: Vector, mut cost: i32, cutoff: i32, margin: u8,
    ) -> Option<i32> {
        let filter = BoundaryBilinear::new(self.dimensions, self.position, self.side, vector, margin)?;
        let n = self.samples_per_axis;
        let inset = self.step / 2;
        for (y, row) in self.source[..n].iter().enumerate() {
            for (x, &pixel) in row[..n].iter().enumerate() {
                let position = [x * self.step + inset, y * self.step + inset];
                let prediction = (filter.scaled_sample(reference, position) + 8) >> 4;
                cost += pixel.abs_diff(prediction) as i32;
            }
            if cost >= cutoff {
                return None;
            }
        }
        Some(cost)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r254_motion_probe_neon))]
    pub(super) fn score_integer_8_neon<const STEP: usize>(
        &self, reference: &[u8], start: usize, row_step: usize, mut rate: i32, cutoff: i32,
    ) -> Option<i32> {
        use std::arch::aarch64::*;

        // SAFETY: caller verified `start + 7 * row_step + 8 * STEP <= reference.len()`.
        // `self.source` holds 8..=12-bit pixels (0..=4095), so `vmovn_s32` and `vabdq_s16`
        // are exact and overflow-free.
        unsafe {
            let base = reference.as_ptr().add(start);
            let sel4 = vld1_u8([0u8, 4, 8, 12, 16, 20, 24, 28].as_ptr());
            for (row_idx, source) in self.source.iter().enumerate() {
                let ptr = base.add(row_idx * row_step);
                let samples = match STEP {
                    1 => vld1_u8(ptr),
                    2 => {
                        if cfg!(target_endian = "little") {
                            vmovn_u16(vreinterpretq_u16_u8(vld1q_u8(ptr)))
                        } else {
                            vld2_u8(ptr).0
                        }
                    }
                    _ => vqtbl2_u8(uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))), sel4),
                };
                let pred = vreinterpretq_s16_u16(vmovl_u8(samples));
                let src = vcombine_s16(
                    vmovn_s32(vld1q_s32(source.as_ptr())),
                    vmovn_s32(vld1q_s32(source.as_ptr().add(4))),
                );
                rate += vaddlvq_u16(vreinterpretq_u16_s16(vabdq_s16(src, pred))) as i32;
                if rate >= cutoff {
                    return None;
                }
            }
        }
        Some(rate)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r254_motion_probe_neon))]
    pub(super) fn score_rows_neon<const STEP: usize>(
        &self, reference: &[u8], [start, row_step, right, next_row]: [usize; 4],
        weights: [i32; 4], mut rate: i32, cutoff: i32,
    ) -> Option<i32> {
        use std::arch::aarch64::*;

        // SAFETY: caller verified `start + 7 * row_step + next_row + load_width <= reference.len()`.
        // `self.source` holds 8..=12-bit pixels (0..=4095), and weighted prediction lies in 0..=255.
        unsafe {
            let base = reference.as_ptr().add(start);
            let sel4 = vld1_u8([0u8, 4, 8, 12, 16, 20, 24, 28].as_ptr());
            let pair4 = vld1q_u8([0u8, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29].as_ptr());
            let single = |ptr: *const u8| -> uint8x8_t {
                // SAFETY: caller verified `ptr` has at least `8 * STEP` readable bytes.
                unsafe {
                    match STEP {
                        1 => vld1_u8(ptr),
                        2 => {
                            if cfg!(target_endian = "little") {
                                vmovn_u16(vreinterpretq_u16_u8(vld1q_u8(ptr)))
                            } else {
                                vld2_u8(ptr).0
                            }
                        }
                        _ => vqtbl2_u8(uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))), sel4),
                    }
                }
            };
            let pair = |ptr: *const u8| -> [uint8x8_t; 2] {
                // SAFETY: caller verified `ptr` has at least `load_width` readable bytes.
                unsafe {
                    match STEP {
                        1 => [vld1_u8(ptr), vld1_u8(ptr.add(right))],
                        2 => {
                            if cfg!(target_endian = "little") {
                                let data = vreinterpretq_u16_u8(vld1q_u8(ptr));
                                [vmovn_u16(data), vshrn_n_u16::<8>(data)]
                            } else {
                                let values = vld2_u8(ptr);
                                [values.0, values.1]
                            }
                        }
                        _ => {
                            let g = vqtbl2q_u8(uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))), pair4);
                            [vget_low_u8(g), vget_high_u8(g)]
                        }
                    }
                }
            };
            let [a, b, c, d] = weights;
            let [va, vb, vc, vd] = weights.map(|value| vdup_n_u8(value as u8));
            if right == 0 {
                let half_pel = a == 8 && c == 8;
                for (row_idx, source) in self.source.iter().enumerate() {
                    let ptr = base.add(row_idx * row_step);
                    let top_u8 = single(ptr);
                    let bot_u8 = single(ptr.add(next_row));
                    let pred = if half_pel {
                        vreinterpretq_s16_u16(vmovl_u8(vrhadd_u8(top_u8, bot_u8)))
                    } else {
                        let total = vmlal_u8(vmull_u8(top_u8, va), bot_u8, vc);
                        vreinterpretq_s16_u16(vrshrq_n_u16::<4>(total))
                    };
                    let src = vcombine_s16(
                        vmovn_s32(vld1q_s32(source.as_ptr())),
                        vmovn_s32(vld1q_s32(source.as_ptr().add(4))),
                    );
                    rate += vaddlvq_u16(vreinterpretq_u16_s16(vabdq_s16(src, pred))) as i32;
                    if rate >= cutoff {
                        return None;
                    }
                }
            } else if next_row == 0 {
                let half_pel = a == 8 && b == 8;
                for (row_idx, source) in self.source.iter().enumerate() {
                    let ptr = base.add(row_idx * row_step);
                    let [left, rgt] = pair(ptr);
                    let pred = if half_pel {
                        vreinterpretq_s16_u16(vmovl_u8(vrhadd_u8(left, rgt)))
                    } else {
                        let total = vmlal_u8(vmull_u8(left, va), rgt, vb);
                        vreinterpretq_s16_u16(vrshrq_n_u16::<4>(total))
                    };
                    let src = vcombine_s16(
                        vmovn_s32(vld1q_s32(source.as_ptr())),
                        vmovn_s32(vld1q_s32(source.as_ptr().add(4))),
                    );
                    rate += vaddlvq_u16(vreinterpretq_u16_s16(vabdq_s16(src, pred))) as i32;
                    if rate >= cutoff {
                        return None;
                    }
                }
            } else if STEP == 4 {
                let vbq = vdupq_n_u8(b as u8);
                let vdq = vdupq_n_u8(d as u8);
                for (row_idx, source) in self.source.iter().enumerate() {
                    let ptr = base.add(row_idx * row_step);
                    let top_g = vqtbl2q_u8(uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))), pair4);
                    let bot_p = ptr.add(next_row);
                    let bot_g = vqtbl2q_u8(uint8x16x2_t(vld1q_u8(bot_p), vld1q_u8(bot_p.add(16))), pair4);
                    let mut total = vmull_u8(vget_low_u8(top_g), va);
                    total = vmlal_high_u8(total, top_g, vbq);
                    total = vmlal_u8(total, vget_low_u8(bot_g), vc);
                    total = vmlal_high_u8(total, bot_g, vdq);
                    let pred = vreinterpretq_s16_u16(vrshrq_n_u16::<4>(total));
                    let src = vcombine_s16(
                        vmovn_s32(vld1q_s32(source.as_ptr())),
                        vmovn_s32(vld1q_s32(source.as_ptr().add(4))),
                    );
                    rate += vaddlvq_u16(vreinterpretq_u16_s16(vabdq_s16(src, pred))) as i32;
                    if rate >= cutoff {
                        return None;
                    }
                }
            } else {
                for (row_idx, source) in self.source.iter().enumerate() {
                    let ptr = base.add(row_idx * row_step);
                    let upper = pair(ptr);
                    let lower = pair(ptr.add(next_row));
                    let mut total = vmull_u8(upper[0], va);
                    total = vmlal_u8(total, upper[1], vb);
                    total = vmlal_u8(total, lower[0], vc);
                    total = vmlal_u8(total, lower[1], vd);
                    let pred = vreinterpretq_s16_u16(vrshrq_n_u16::<4>(total));
                    let src = vcombine_s16(
                        vmovn_s32(vld1q_s32(source.as_ptr())),
                        vmovn_s32(vld1q_s32(source.as_ptr().add(4))),
                    );
                    rate += vaddlvq_u16(vreinterpretq_u16_s16(vabdq_s16(src, pred))) as i32;
                    if rate >= cutoff {
                        return None;
                    }
                }
            }
        }
        Some(rate)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r254_motion_probe_neon))]
    pub(super) fn score_4_neon(
        &self, reference: &[u8], [start, row_step, right, next_row]: [usize; 4],
        step: usize, weights: [i32; 4], mut rate: i32, cutoff: i32,
    ) -> Option<i32> {
        use std::arch::aarch64::*;

        // SAFETY: caller verified `start + 3 * row_step + next_row + 16 <= reference.len()`,
        // `step in {1, 2, 4}`, and `right <= 1`, so max gathered index is `3 * 4 + 1 = 13 < 16`.
        unsafe {
            let base = reference.as_ptr().add(start);
            let s = step as u8;
            let sel = vld1_u8([0u8, s, 2 * s, 3 * s, 16, 16, 16, 16].as_ptr());
            let sel_r = vadd_u8(sel, vdup_n_u8(right as u8));
            let [va, vb, vc, vd] = weights.map(|value| vdup_n_u8(value as u8));
            for row_idx in 0..4 {
                let ptr = base.add(row_idx * row_step);
                let pred = if right == 0 && next_row == 0 {
                    let p = vqtbl1_u8(vld1q_u8(ptr), sel);
                    vreinterpret_s16_u16(vget_low_u16(vmovl_u8(p)))
                } else if next_row == 0 {
                    let raw = vld1q_u8(ptr);
                    let total = vmlal_u8(vmull_u8(vqtbl1_u8(raw, sel), va), vqtbl1_u8(raw, sel_r), vb);
                    vreinterpret_s16_u16(vget_low_u16(vrshrq_n_u16::<4>(total)))
                } else if right == 0 {
                    let top_p = vqtbl1_u8(vld1q_u8(ptr), sel);
                    let bot_p = vqtbl1_u8(vld1q_u8(ptr.add(next_row)), sel);
                    let total = vmlal_u8(vmull_u8(top_p, va), bot_p, vc);
                    vreinterpret_s16_u16(vget_low_u16(vrshrq_n_u16::<4>(total)))
                } else {
                    let raw_t = vld1q_u8(ptr);
                    let raw_b = vld1q_u8(ptr.add(next_row));
                    let mut total = vmull_u8(vqtbl1_u8(raw_t, sel), va);
                    total = vmlal_u8(total, vqtbl1_u8(raw_t, sel_r), vb);
                    total = vmlal_u8(total, vqtbl1_u8(raw_b, sel), vc);
                    total = vmlal_u8(total, vqtbl1_u8(raw_b, sel_r), vd);
                    vreinterpret_s16_u16(vget_low_u16(vrshrq_n_u16::<4>(total)))
                };
                let src = vmovn_s32(vld1q_s32(self.source[row_idx].as_ptr()));
                rate += vaddlv_u16(vreinterpret_u16_s16(vabd_s16(src, pred))) as i32;
                if rate >= cutoff {
                    return None;
                }
            }
        }
        Some(rate)
    }

    pub(super) fn exact_luma_score(&self, reference: &[u8], filter: Interpolation, cutoff: u32) -> Option<u32> {
        let stride = self.dimensions[0];
        let n = self.samples_per_axis;
        let step = self.step;
        let midpoint = step / 2;
        let mut error = 0;
        for (dy, row) in self.source[..n].iter().enumerate() {
            for (dx, &source) in row[..n].iter().enumerate() {
                let sample = filter.sample(reference, stride, [dx * step + midpoint, dy * step + midpoint]);
                error += source.abs_diff(sample).pow(2);
            }
            if error >= cutoff { return None; }
        }
        Some(error)
    }

    pub(super) fn grid_luma_score<const N: usize>(
        &self, reference: &[u8], filter: Interpolation, cutoff: u32,
    ) -> Option<u32> {
        self.grid_luma_cost::<N, false>(reference, filter, cutoff, 0)
            .map(|(cost, _)| cost)
    }

    pub(super) fn grid_luma_cost<const N: usize, const DISCOUNT_DC: bool>(
        &self, reference: &[u8], filter: Interpolation, cutoff: u32, dc_percent: u32,
    ) -> Option<(u32, u32)> {
        assert_eq!(self.samples_per_axis, N);
        let mut squared = 0;
        let mut sum = 0_i64;
        let mut cost = 0;
        filter.predict_sparse_internal_until::<N>(
            reference, self.dimensions[0], self.step, |y, row| {
                for (&pixel, &prediction) in self.source[y][..N].iter().zip(row) {
                    let difference = pixel - ((prediction + 32) >> 6).clamp(0, 255);
                    squared += difference.unsigned_abs().pow(2);
                    if DISCOUNT_DC {
                        sum += i64::from(difference);
                    }
                }
                cost = squared;
                if DISCOUNT_DC {
                    // The centered and raw sums of squares both increase with more samples.
                    let sample_count = ((y + 1) * N) as i64;
                    cost -= (sum * sum * i64::from(dc_percent) / (100 * sample_count)) as u32;
                }
                cost < cutoff
            },
        )?;
        Some((cost, squared))
    }
}

#[test]
fn motion_probe_boundary_matches_a_padded_reference() {
    let dimensions = [24usize, 20];
    let [width, height] = dimensions;
    let margin = 6usize;
    let data: Vec<u8> = (0..width * height).map(|i| (17 * i + 13 * (i / 7)) as u8).collect();
    let expanded = dimensions.map(|side| side + 2 * margin);
    let padded: Vec<_> = (0..expanded[1]).flat_map(|y| {
        let row = &data[y.saturating_sub(margin).min(height - 1) * width..];
        (0..expanded[0]).map(move |x| row[x.saturating_sub(margin).min(width - 1)])
    }).collect();
    let source = std::array::from_fn(|y| std::array::from_fn(|x| ((y * 43 + x * 17) & 255) as i32));
    for position in [[0, 0], [width - 8, 0], [0, height - 8], [width - 8, height - 8]] {
        let direct = MotionProbe { source, position, dimensions, side: 8, samples_per_axis: 8, step: 1 };
        let reference = MotionProbe {
            position: position.map(|p| p + margin), dimensions: expanded, ..direct
        };
        let sign = position.map(|p| if p == 0 { -1 } else { 1 });
        for y in 4..8 {
            for x in 4..8 {
                let motion = Vector { x: x * sign[0], y: y * sign[1] };
                let expected = reference.score_with_rate(&padded, motion, 7, i32::MAX).unwrap();
                assert_eq!(direct.score_with_rate(&data, motion, 7, i32::MAX), None);
                assert_eq!(direct.score_with_boundary(&data, motion, 7, expected + 1, margin as u8),
                           Some(expected));
                assert_eq!(direct.score_with_boundary(&data, motion, 7, expected, margin as u8),
                           None);
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", r254_motion_probe_neon))]
#[test]
fn motion_probe_neon_matches_bilinear_sad_and_cutoffs() {
    let [width, height] = [80usize, 72];
    let reference: Vec<u8> = (0..width * height).map(|i| ((i * 43 + i / 13 * 19) & 255) as u8).collect();
    let source = std::array::from_fn(|y| std::array::from_fn(|x| ((y * 86 + x * 117) & 255) as i32));
    for n in [4usize, 8] {
        for step in [1, 2, 4] {
            let position = [13, 17];
            let probe = MotionProbe { source, position, dimensions: [width, height],
                                      side: step * n, samples_per_axis: n, step };
            for y in -4i16..=4 {
                for x in -4i16..=4 {
                    let vector = Vector { x, y };
                    let filter = BoundaryBilinear::new([width, height], position, step * n, vector, 1).unwrap();
                    let rate = 19;
                    let mut expected = rate;
                    for (dy, row) in source[..n].iter().enumerate() {
                        for (dx, &pixel) in row[..n].iter().enumerate() {
                            let sampled = [dx * step + step / 2, dy * step + step / 2];
                            let predicted = (filter.scaled_sample(&reference, sampled) + 8) >> 4;
                            expected += pixel.abs_diff(predicted) as i32;
                        }
                    }
                    assert_eq!(probe.score_with_rate(&reference, vector, rate, expected + 1), Some(expected));
                    assert_eq!(probe.score_with_rate(&reference, vector, rate, expected), None);
                    assert_eq!(probe.score_with_rate(&reference, vector, rate, rate), None);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ExactPProbe {
    pub(super) grid: usize,
    pub(super) rate: u32,
    pub(super) replace: bool,
    pub(super) gain: u32,
}

pub(super) fn exact_p_probe() -> Option<ExactPProbe> {
    crate::scoped_once!(Option<ExactPProbe>, || {
        let input = crate::preset::tuning_var("R147_P_MATCH").ok()?;
        let mut fields = input.split(',');
        let grid = fields.next()?.parse::<usize>().ok()?;
        let rate = fields.next()?.parse::<u32>().ok()?.min(16);
        let replace = fields.next()==Some("replace");
        let gain = fields.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0).min(40);
        matches!(grid,4 | 8).then_some(ExactPProbe { grid, rate, replace, gain })
    })
}

pub(super) fn dense_spatial_p_seeds(span: u32) -> bool {
    let limit = crate::scoped_once!(u32, || crate::preset::tuning_var("R299_P_SPATIAL").ok()
        .and_then(|value| value.parse::<u32>().ok()).unwrap_or(0).min(32));
    span != 0 && span <= limit
}

#[derive(Clone, Copy)]
pub(super) struct PGradientSearch {
    pub(super) replace: bool,
    pub(super) minimum_side: usize,
    pub(super) radius: i16,
}

pub(super) fn p_gradient_search() -> Option<PGradientSearch> {
    crate::scoped_once!(Option<PGradientSearch>, || {
        let value = crate::preset::tuning_var("R153_P_GRADIENT").ok()?;
        let mut fields = value.split(',');
        Some(PGradientSearch {
            replace: fields.next()? == "replace",
            minimum_side: fields.next()?.parse::<usize>().ok()?.clamp(8, 32),
            radius: fields.next()?.parse::<i16>().ok()?.clamp(1, 16),
        })
    })
}

pub(super) fn p_gradient_offset<const N: usize>(
    probe: &MotionProbe,
    raster: &[u8],
    center: Vector,
    radius: i16,
) -> Option<Vector> {
    let [width, height] = probe.dimensions;
    let filter = Interpolation::new(probe.position, probe.side, probe.dimensions, center, false)?;
    let samples = filter.predict_sparse_internal::<N>(raster, width, probe.step);
    let [offset_x, offset_y] = [center.x, center.y].map(|v| (isize::from(v)+2).div_euclid(4));
    let [x, y] = probe.position;
    let middle = probe.step / 2;
    let mut gradient = MotionGradient::default();
    let mut count = 0;
    for (row, line) in samples.iter().enumerate() {
        let Some(yy) = (y+row*probe.step+middle).checked_add_signed(offset_y)
            .filter(|&py| py > 0 && py < height-1) else { continue; };
        for (col, &value) in line.iter().enumerate() {
            let Some(xx) = (x+col*probe.step+middle).checked_add_signed(offset_x)
                .filter(|&px| px > 0 && px < width-1) else { continue; };
            let at = yy*width+xx;
            let pixel = |i| i32::from(raster[i]);
            let reconstructed = ((value+32)>>6).clamp(0,255);
            let error = (probe.source[row][col]-reconstructed).clamp(-32,32);
            gradient.add([8*(pixel(at+1)-pixel(at-1)), 8*(pixel(at+width)-pixel(at-width))], error);
            count += 1;
        }
    }
    Some(gradient.offset(count, 8, 8, radius)).filter(|&vector| vector != Vector::ZERO)
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn shifted_camera_seed(&self, probe: &MotionProbe, model: CameraMotion, older: bool) -> Option<Vector> {
        if self.p_spatial.is_empty()
            || !crate::scoped_once!(bool, || crate::preset::tuning_var("R156_CAMERA_TRACK").as_deref() == Ok("1"))
        {
            return None;
        }
        let [x, y] = probe.position;
        let center = [x + probe.side / 2, y + probe.side / 2];
        let current = model.at(center);
        let left = x.checked_sub(1).map(|left| [left, center[1]]);
        let top = y.checked_sub(1).map(|top| [center[0], top]);
        for at in [left, top].into_iter().flatten() {
            let Some(motions) = self.p_spatial[self.index(at[0], at[1])] else { continue; };
            let Some(motion) = motions.iter().find(|motion| motion.older == older) else { continue; };
            let sampled = model.at(at.map(|p| p / MIN_CU * MIN_CU + MIN_CU / 2));
            return Some(Vector {
                x: motion.vector.x.saturating_add(current.x - sampled.x),
                y: motion.vector.y.saturating_add(current.y - sampled.y),
            });
        }
        None
    }

    pub(super) fn p_motion_seeds(&self, [x, y]: [usize; 2], side: usize, older: bool) -> [Vector; 6] {
        let plane = &self.planes[0];
        let index = usize::from(older);
        let regional = self.p_seeds[index].at(x, y, plane.width, plane.height);
        let local = if !older {
            self.gpu_motion
                .and_then(|field| field.at(x, y, side))
                .map(|gm| gm.uni(0))
                .or_else(|| {
                    self.p_coarse.as_ref().map(|field| {
                        field.at([x + side / 2, y + side / 2])[index]
                    })
                })
                .unwrap_or(Vector::ZERO)
        } else {
            self.p_coarse.as_ref().map_or(Vector::ZERO, |field| {
                field.at([x + side / 2, y + side / 2])[index]
            })
        };
        let chain = if self.flow_finalist.is_none() {
            self.motion_flow[index].map_or(Vector::ZERO, |field| {
                field.at([x + side / 2, y + side / 2])
            })
        } else { Vector::ZERO };
        let mode = p_seed_mode();
        if self.p_spatial.is_empty() || mode == 0 {
            return [regional, Vector::ZERO, Vector::ZERO, Vector::ZERO, local, chain];
        }
        let distance = self.p_distances[index];
        let spatial = if mode & 1 != 0 {
            let [first, second, ..] = self.past_merges([x, y], side);
            [first, second].map(|motion| {
                let age = self.p_distances[usize::from(motion.older)];
                if age == 0 || distance == 0 { Vector::ZERO } else { motion.vector.scale_distance(age, distance) }
            })
        } else { [Vector::ZERO; 2] };
        let temporal = if mode & 2 != 0 && distance != 0 {
            let center = [x + side / 2, y + side / 2];
            self.reference.and_then(|reference| reference.colocated_motion(center, plane.stride, distance))
                .unwrap_or(Vector::ZERO)
        } else { Vector::ZERO };
        [regional, spatial[0], spatial[1], temporal, local, chain]
    }

    pub(super) fn rank_dense_motion(
        &self,
        reference: &Reference,
        probe: &MotionProbe,
        budget: usize,
        radius: i16,
        maximum_score: i32,
        seeds: [Vector; 6],
        parent: Option<Vector>,
    ) -> Vec<Vector> {
        const RAYS: [(i16, i16); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ];
        let pixels = &reference.planes[0];
        let older = self.older_reference.is_some_and(|past| std::ptr::eq(past, reference));
        let camera = self.p_camera[usize::from(older)];
        let camera_seed = camera.map(|model| model.at(probe.position.map(|p| p + probe.side / 2)));
        let tracked_seed = camera.and_then(|model| self.shifted_camera_seed(probe, model, older));
        let use_predictor_rate = self.p_distances[0] > 0 && p_amvp_rate() & 2 != 0;
        let search_predictors = !self.bidirectional && !self.p_spatial.is_empty()
            && dense_spatial_p_seeds(self.p_distances[0].unsigned_abs());
        let spatial = (use_predictor_rate || search_predictors).then(|| {
            self.p_spatial_predictors(probe.position, probe.side, older)
        });
        let predictors = spatial.filter(|_| use_predictor_rate);
        let spatial_seeds = spatial.filter(|_| search_predictors).into_iter().flatten().flatten();
        let boundary = if self.bidirectional { 0 } else { self.boundary_motion.margin };
        let score = |vector: Vector, cutoff| {
            let rate = predictors.map_or_else(|| vector.estimated_bits(),
                |candidates| crate::heic::motion::past_vector_bins(vector, candidates));
            probe.score_with_boundary(pixels, vector, rate as i32, cutoff, boundary)
        };
        let baseline = score(Vector::ZERO, i32::MAX).unwrap().min(maximum_score);
        // SAD cannot offset the cost of a nonzero delta. A nonzero spatial
        // predictor may itself be free. Exact probes and flow can still add a
        // vector independently of the bilinear shortlist.
        let free_shift = predictors.into_iter().flatten().flatten().any(|v| v != Vector::ZERO);
        let minimum = if free_shift { 0 } else { 2 };
        if baseline <= minimum && (self.p_distances[0] == 0 || exact_p_probe().is_none())
            && !self.flow_finalist.is_some_and(|p| !p.commit)
        {
            return Vec::new();
        }
        let mut ranked: Vec<(i32, Vector)> = Vec::with_capacity(budget + 1);
        let mut visited = [0u32; 128];
        let mut add = |v: Vector, ranked: &mut Vec<(i32, Vector)>| {
            if v == Vector::ZERO { return; }
            let key = (u32::from(v.x as u16) << 16) | u32::from(v.y as u16);
            // Both seed and refinement scans can reach the same vector.
            // The cutoff only decreases, so an earlier rejected vector
            // cannot enter the shortlist on a subsequent visit.
            let mixed = key.rotate_left(13) ^ key;
            let mut slot = (mixed.wrapping_mul(0x9e37_79b9) >> 25) as usize;
            while visited[slot] != 0 {
                if visited[slot] == key { return; }
                slot = (slot + 1) & (visited.len() - 1);
            }
            visited[slot] = key;
            let cutoff = if ranked.len() == budget {
                ranked.last().unwrap().0
            } else {
                baseline
            };
            if let Some(score) = score(v, cutoff) {
                if self
                    .motion_filters(reference, probe.position, probe.side, v)
                    .is_none()
                {
                    return;
                }
                let at = ranked.partition_point(|row| row.0 <= score);
                ranked.insert(at, (score, v));
                ranked.truncate(budget);
            }
        };
        for seed in seeds.into_iter().chain(spatial_seeds.clone()) { add(seed, &mut ranked); }
        if let Some(parent) = parent {
            add(parent, &mut ranked);
        }
        for seed in [camera_seed, tracked_seed].into_iter().flatten() {
            add(seed, &mut ranked);
        }
        let local_threshold = if parent.is_some() {
            p_child_split().map_or(0, |policy| policy.local).max(p_local_threshold())
        } else if self.p_distances[0] != 0 { p_local_threshold() } else { 0 };
        let local = local_threshold != 0 && ranked.first().is_some_and(|&(score, _)| {
            score * 100 <= local_threshold * (probe.samples_per_axis.pow(2) as i32)
                && score * 100 <= baseline * 82
        }) || camera.is_some_and(|model| model.local) && ranked.first().is_some_and(|&(score, _)| {
            score <= 8 * probe.samples_per_axis.pow(2) as i32 && score * 100 <= baseline * 72
        });
        if !local {
            for step in [2, 4, 8, 16, 32, 64] {
                if step > radius { break; }
                for (dx, dy) in RAYS {
                    add(Vector { x: dx * step, y: dy * step }, &mut ranked);
                }
            }
        }
        for step in [16, 8, 4, 2, 1] {
            if step > radius || local && step > 4 {
                continue;
            }
            let center = ranked.first().map_or(Vector::ZERO, |row| row.1);
            for (dx, dy) in RAYS {
                add(
                    Vector {
                        x: center.x + dx * step,
                        y: center.y + dy * step,
                    },
                    &mut ranked,
                );
            }
        }
        let mut vectors: Vec<_> = ranked.into_iter().map(|row| row.1).collect();
        if let Some(mut policy) = exact_p_probe().filter(|_| self.p_distances[0] != 0) {
            if use_dense_p_grid(self.p_distances[usize::from(older)].unsigned_abs(), probe.side) {
                policy.grid = 8;
            }
            let selected = MotionProbe::new(&self.planes[0],probe.position,probe.side,
                if policy.grid==4 {1} else {2});
            let pixels = reference.planes[0].as_slice();
            let cost = |vector: Vector, bound: u32| {
                let rate = predictors.map_or_else(|| vector.estimated_bits(),
                    |pred| crate::heic::motion::past_vector_bins(vector,pred)) as u32 * policy.rate;
                if rate >= bound {return None;}
                let [filter,_] = self.motion_filters(reference,probe.position,probe.side,vector)?;
                let sse = if policy.grid==4 {
                    selected.grid_luma_score::<4>(pixels,filter,bound-rate)
                } else {
                    selected.grid_luma_score::<8>(pixels,filter,bound-rate)
                }?;
                Some(sse+rate)
            };
            let mut winner = (u32::MAX,Vector::ZERO);
            let mut tried = [Vector::ZERO; 32];
            let mut tries = 0;
            let mut offer = |vector, winner: &mut (u32, Vector)| {
                if tried[..tries].contains(&vector) {
                    return;
                }
                if let Some(slot) = tried.get_mut(tries) {
                    *slot = vector;
                    tries += 1;
                }
                if let Some(score) = cost(vector, winner.0) {
                    *winner = (score, vector);
                }
            };
            for vector in std::iter::once(Vector::ZERO).chain(vectors.iter().copied()) {
                offer(vector, &mut winner);
            }
            let incumbent = winner.0;
            for vector in seeds.into_iter().chain(spatial_seeds) {
                offer(vector, &mut winner);
            }
            for vector in [camera_seed, tracked_seed].into_iter().flatten() {
                offer(vector, &mut winner);
            }
            let gradient = p_gradient_search().filter(|policy| probe.side >= policy.minimum_side);
            if !gradient.is_some_and(|policy| policy.replace) {
                for distance in [2,1] {
                    let center = winner.1;
                    for (dx,dy) in RAYS {
                        let vector = Vector {x:center.x+dx*distance,y:center.y+dy*distance};
                        offer(vector, &mut winner);
                    }
                }
            }
            if let Some(gradient) = gradient {
                let center = winner.1;
                let offset = if policy.grid == 4 {
                    p_gradient_offset::<4>(&selected, pixels, center, gradient.radius)
                } else {
                    p_gradient_offset::<8>(&selected, pixels, center, gradient.radius)
                };
                if let Some(offset) = offset {
                    for divisor in [1, 2] {
                        let vector = Vector {
                            x: center.x.saturating_add(offset.x / divisor),
                            y: center.y.saturating_add(offset.y / divisor),
                        };
                        offer(vector, &mut winner);
                    }
                }
            }
            if winner.1 != Vector::ZERO && !vectors.contains(&winner.1)
                && u64::from(winner.0) * 100 <= u64::from(incumbent) * u64::from(100-policy.gain)
            {
                if policy.replace && vectors.len()==budget {
                    vectors.pop();
                }
                vectors.push(winner.1);
            }
            if let Some(vector) = self.refine_difficult_p_block(
                reference, probe, winner.1, &vectors, predictors, policy.rate,
            ) {
                vectors.push(vector);
            }
            if self.flow_finalist.is_some_and(|p| !p.commit) {
                if let Some(vector) = self.independent_p_flow(reference, probe, &vectors) {
                    vectors.push(vector);
                }
            }
            return vectors;
        }
        let exact = p_exact_search();
        if self.p_distances[0] != 0 && exact != 0 && (exact >= 2 || probe.side <= 16) {
            self.refine_p_subpel(reference, probe, seeds, &mut vectors);
        }
        if self.flow_finalist.is_some_and(|p| !p.commit) {
            if let Some(vector) = self.independent_p_flow(reference, probe, &vectors) {
                vectors.push(vector);
            }
        }
        vectors
    }

    pub(super) fn consider_older_reference(
        &self,
        older: &Reference,
        position: [usize; 2],
        side: usize,
        q: Quantization,
        recent: TemporalUnit,
    ) -> TemporalUnit {
        let search = older_reference_search();
        if search.finalists == 0 || recent.low_error_and_rate(side, q) {
            return recent;
        }
        let weighted = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
        let scale = 100 + search.error_allowance_percent;
        let luma_limit = recent.errors[0] * scale;
        let color_limit = weighted(recent.errors) * scale;
        let probe = MotionProbe::new(&self.planes[0], position, side, search.finalists);
        let maximum_score = search
            .sampled_slack_percent
            .and_then(|slack| {
                let primary = self.reference?;
                probe
                    .score(&primary.planes[0], recent.vector, i32::MAX)
                    .map(|score| score * (100 + slack) / 100 + 1)
            })
            .unwrap_or(i32::MAX);
        let seed = self.p_motion_seeds(position, side, true);
        let from_recent = (self.p_distances[0] != 0 && p_secondary_seed(self.p_distances[1].unsigned_abs()))
            .then(|| recent.vector.scale_distance(self.p_distances[0], self.p_distances[1]))
            .filter(|vector| *vector != Vector::ZERO);
        let vectors = self.rank_dense_motion(
            older,
            &probe,
            search.finalists,
            search.radius,
            maximum_score,
            seed,
            from_recent,
        );
        let colocated = probe
            .score(&older.planes[0], Vector::ZERO, maximum_score)
            .map(|_| Vector::ZERO);
        let mut best = recent;
        for vector in colocated.into_iter().chain(vectors) {
            let Some(mut candidate) = self.make_temporal(older, position, side, vector, q) else {
                continue;
            };
            // Allow for signalling the less common of the two L0 indices.
            candidate.cost += q.lambda;
            if candidate.cost < best.cost
                && 100 * candidate.errors[0] <= luma_limit
                && 100 * weighted(candidate.errors) <= color_limit
            {
                candidate.older = true;
                best = candidate;
            }
        }
        best
    }
}

#[cfg(test)]
mod anchor_probe_tests {
    use super::*;

    #[test]
    fn sampled_cost_and_cutoff_match_four_taps_in_all_phases() {
        let width = 48;
        let pixels: Vec<u8> = (0..width * width)
            .map(|i| ((i * 59 + i / 7) % 251) as u8)
            .collect();
        let source: Vec<u8> = pixels.iter().map(|&value| value.rotate_left(2)).collect();
        let plane = Plane {
            source: &source, width, height: width, stride: width, rows: width, reconstructed: FrameBuf::new(),
        };
        for (side, budget) in [(8, 1), (16, 1), (8, 4), (16, 4), (32, 4)] {
            let probe = MotionProbe::new(&plane, [7, 7], side, budget);
            let step = probe.step;
            for y in -7i16..=7 {
                for x in -7i16..=7 {
                    let vector = Vector { x, y };
                    let fx = i32::from(x.rem_euclid(4));
                    let fy = i32::from(y.rem_euclid(4));
                    let rx = (7 + x.div_euclid(4)) as usize;
                    let ry = (7 + y.div_euclid(4)) as usize;
                    let mut expected = vector.estimated_bits() as i32;
                    for dy in 0..probe.samples_per_axis {
                        for dx in 0..probe.samples_per_axis {
                            let at = (ry + dy * step + step / 2) * width + rx + dx * step + step / 2;
                            let top = (4 - fx) * i32::from(pixels[at]) + fx * i32::from(pixels[at + 1]);
                            let bottom = (4 - fx) * i32::from(pixels[at + width])
                                + fx * i32::from(pixels[at + width + 1]);
                            let prediction = ((4 - fy) * top + fy * bottom + 8) >> 4;
                            expected += probe.source[dy][dx].abs_diff(prediction) as i32;
                        }
                    }
                    assert_eq!(probe.score(&pixels,vector,expected + 1),Some(expected));
                    assert_eq!(probe.score(&pixels,vector,expected),None);
                }
            }
        }
    }
}
