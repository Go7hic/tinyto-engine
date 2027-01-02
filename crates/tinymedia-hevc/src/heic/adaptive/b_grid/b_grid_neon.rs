use std::arch::aarch64::*;

type Prepared = (usize, usize, usize, usize, [i32; 4]);

// A block's origin, valid range and reference weights stay fixed across
// all probes. Include the fractional tap in the bounds by testing the
// quarter-sample coordinate before dropping its low bits.
pub(in crate::heic::adaptive) struct ProbeGrid {
    origin: [usize; 2],
    last: [usize; 2],
    stride: usize,
}

// Indexed by blend and the 16 possible (fy, fx) phases. Both lists use
// exactly the same integer products as Prediction::new.
static GAINS: [[[u16; 4]; 16]; 17] = {
    let mut table = [[[0; 4]; 16]; 17];
    let mut w = 0u16;
    while w <= 16 {
        let mut i = 0u16;
        while i < 16 {
            let (x, y) = (i % 4, i / 4);
            table[w as usize][i as usize] = [
                w * (4 - x) * (4 - y), w * x * (4 - y), w * (4 - x) * y, w * x * y,
            ];
            i += 1;
        }
        w += 1;
    }
    table
};

impl ProbeGrid {
    #[inline]
    pub(in crate::heic::adaptive) fn new(origin: [usize; 2], size: [usize; 2], side: usize) -> Option<Self> {
        Some(Self {
            origin: origin.map(|x| x * 4),
            last: [size[0].checked_sub(side)? * 4, size[1].checked_sub(side)? * 4],
            stride: size[0],
        })
    }

    #[inline(always)]
    pub(in crate::heic::adaptive) fn prediction<'a>(
        &self, plane: &'a [u8], v: super::Vector, weight: i32,
    ) -> Option<Prediction<'a>> {
        // Negative positions wrap above the upper bound. Frame dimensions
        // are bounded by the HEVC picture size limit.
        let x = self.origin[0].wrapping_add_signed(isize::from(v.x));
        let y = self.origin[1].wrapping_add_signed(isize::from(v.y));
        if x > self.last[0] || y > self.last[1] {
            return None;
        }
        Some(Prediction {
            plane,
            start: (y >> 2) * self.stride + (x >> 2),
            step_y: self.stride,
            next_x: usize::from(x & 3 != 0),
            next_y: if y & 3 == 0 { 0 } else { self.stride },
            gains: GAINS[weight as usize][(y & 3) * 4 + (x & 3)],
        })
    }
}

#[derive(Clone, Copy)]
pub(in crate::heic::adaptive) struct Prediction<'a> {
    plane: &'a [u8],
    start: usize,
    step_y: usize,
    next_x: usize,
    next_y: usize,
    gains: [u16; 4],
}

impl<'a> Prediction<'a> {
    fn new(plane: &'a [u8], stride: usize, prepared: Prepared, blend: i32) -> Self {
        let (x, y, next_x, next_y, taps) = prepared;
        Self {
            plane,
            start: y * stride + x,
            step_y: stride,
            next_x,
            next_y,
            // Each position uses a tap sum of 16 and a blend at most 16.
            // Folding the blend into the taps fits the complete sum in u16.
            gains: taps.map(|value| (value * blend) as u16),
        }
    }

    #[inline(always)]
    fn sample(self, at: usize) -> u16 {
        if cfg!(r172_motion_center) {
            let [a, b, c, d] = self.gains;
            let top = a * u16::from(self.plane[at]);
            let top = if self.next_x == 0 {
                top
            } else {
                top + b * u16::from(self.plane[at + self.next_x])
            };
            if self.next_y == 0 {
                return top;
            }
            let below = at + self.next_y;
            let total = top + c * u16::from(self.plane[below]);
            return if self.next_x == 0 {
                total
            } else {
                total + d * u16::from(self.plane[below + self.next_x])
            };
        }
        let offsets = [0, self.next_x, self.next_y, self.next_x + self.next_y];
        offsets.into_iter().zip(self.gains)
            .map(|(offset, gain)| gain * u16::from(self.plane[at + offset]))
            .sum::<u16>()
    }

    #[inline(always)]
    fn integer(self) -> bool {
        self.next_x == 0 && self.next_y == 0 && self.gains == [128, 0, 0, 0]
    }

    #[cold]
    #[inline(never)]
    fn integer_row_scalar<const STEP: usize, const WIDTH: usize>(self, at: usize) -> uint8x8_t {
        let lanes: [u8; 8] = std::array::from_fn(|i| {
            if i < WIDTH { self.plane[at + i * STEP] } else { 0 }
        });
        // SAFETY: all eight lanes are initialized by the scalar gather.
        unsafe { vld1_u8(lanes.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn integer_row_unchecked<const STEP: usize, const WIDTH: usize>(self, at: usize) -> uint8x8_t {
        // SAFETY: caller guarantees `at + span <= self.plane.len()`.
        unsafe {
            let ptr = self.plane.as_ptr().add(at);
            if WIDTH == 4 {
                let indices = [0, STEP as u8, (2 * STEP) as u8, (3 * STEP) as u8, 16, 16, 16, 16];
                vqtbl1_u8(vld1q_u8(ptr), vld1_u8(indices.as_ptr()))
            } else if cfg!(r229_grid_loads) && STEP == 4 {
                let selected = [0, 4, 8, 12, 16, 20, 24, 28];
                vqtbl2_u8(uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))),
                          vld1_u8(selected.as_ptr()))
            } else if cfg!(all(r229_grid_loads, target_endian = "little")) && STEP == 2 {
                // On little-endian, even bytes are the low byte of each u16 lane.
                vmovn_u16(vreinterpretq_u16_u8(vld1q_u8(ptr)))
            } else if STEP == 4 {
                vld4_u8(ptr).0
            } else if STEP == 2 {
                vld2_u8(ptr).0
            } else {
                vld1_u8(ptr)
            }
        }
    }

    #[inline(always)]
    fn integer_row<const STEP: usize, const WIDTH: usize>(self, at: usize) -> uint8x8_t {
        let span = if WIDTH == 4 { 16 } else { 8 * STEP };
        if at + span > self.plane.len() {
            return self.integer_row_scalar::<STEP, WIDTH>(at);
        }
        // SAFETY: the span above covers each complete SIMD load.
        unsafe { self.integer_row_unchecked::<STEP, WIDTH>(at) }
    }

    #[inline(always)]
    fn row8_span<const STEP: usize>(self) -> usize {
        if STEP == 1 { 8 + self.next_x } else { 8 * STEP }
    }

    #[inline(always)]
    fn grid8_in_bounds<const STEP: usize>(self) -> bool {
        let base = self.start + (STEP / 2) * self.step_y + STEP / 2;
        base + 7 * STEP * self.step_y + self.next_y + self.row8_span::<STEP>() <= self.plane.len()
    }

    #[cold]
    #[inline(never)]
    fn row8_scalar<const STEP: usize>(self, at: usize) -> uint16x8_t {
        let pixels = std::array::from_fn::<_, 8, _>(|i| self.sample(at + i * STEP));
        // SAFETY: the fallback array has eight initialized lanes.
        unsafe { vld1q_u16(pixels.as_ptr()) }
    }

    #[inline(always)]
    unsafe fn gather_pair_step4(ptr: *const u8) -> uint8x16_t {
        // SAFETY: caller guarantees at least 32 readable bytes at `ptr`.
        unsafe {
            let order = [0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29];
            vqtbl2q_u8(
                uint8x16x2_t(vld1q_u8(ptr), vld1q_u8(ptr.add(16))),
                vld1q_u8(order.as_ptr()),
            )
        }
    }

    #[inline(always)]
    unsafe fn taps_unchecked<const STEP: usize>(self, at: usize) -> [uint8x8_t; 2] {
        // SAFETY: caller guarantees `at + row8_span::<STEP>() <= self.plane.len()`.
        unsafe {
            let ptr = self.plane.as_ptr().add(at);
            if cfg!(r229_grid_loads) && STEP == 4 {
                let gathered = Self::gather_pair_step4(ptr);
                [vget_low_u8(gathered), vget_high_u8(gathered)]
            } else if cfg!(all(r229_grid_loads, target_endian = "little")) && STEP == 2 {
                // On little-endian, even bytes are low 8 bits and odd bytes are high 8 bits.
                let data = vreinterpretq_u16_u8(vld1q_u8(ptr));
                [vmovn_u16(data), vshrn_n_u16::<8>(data)]
            } else if cfg!(r229_grid_loads) && STEP == 2 {
                let data = vld1q_u8(ptr);
                let low = vget_low_u8(data);
                let high = vget_high_u8(data);
                [vuzp1_u8(low, high), vuzp2_u8(low, high)]
            } else if STEP == 4 {
                let pixels = vld4_u8(ptr);
                [pixels.0, pixels.1]
            } else if STEP == 2 {
                let pixels = vld2_u8(ptr);
                [pixels.0, pixels.1]
            } else {
                [vld1_u8(ptr), vld1_u8(ptr.add(self.next_x))]
            }
        }
    }

    #[inline(always)]
    unsafe fn row8_unchecked<const STEP: usize>(self, at: usize) -> uint16x8_t {
        #[cfg(r401_integer_grid_rows)]
        if self.integer() {
            // The integer leg of an equally weighted mixed pair has a
            // single tap of 128. Shifting the samples keeps its exact scale.
            return unsafe { vshll_n_u8::<7>(self.integer_row_unchecked::<STEP, 8>(at)) };
        }
        // SAFETY: caller guarantees `at + self.next_y + row8_span::<STEP>() <= self.plane.len()`.
        unsafe {
            let [a, b, c, d] = self.gains;
            if self.next_x == 0 {
                let left = self.integer_row_unchecked::<STEP, 8>(at);
                if self.next_y == 0 {
                    return if cfg!(r226_grid_widen) {
                        if a == 256 {
                            vshll_n_u8::<8>(left)
                        } else {
                            vmull_u8(left, vdup_n_u8(a as u8))
                        }
                    } else {
                        vmulq_n_u16(vmovl_u8(left), a)
                    };
                }
                let below = self.integer_row_unchecked::<STEP, 8>(at + self.next_y);
                return if cfg!(r226_grid_widen) {
                    // With `next_y != 0`, `a <= 12 * 16 = 192 <= 255`.
                    vmlal_u8(vmull_u8(left, vdup_n_u8(a as u8)), below, vdup_n_u8(c as u8))
                } else {
                    vmlaq_n_u16(vmulq_n_u16(vmovl_u8(left), a), vmovl_u8(below), c)
                };
            }
            if cfg!(all(r229_grid_loads, r226_grid_widen)) && STEP == 4 {
                // With `next_x != 0`, every tap gain is at most `12 * 16 = 192 <= 255`.
                let ptr = self.plane.as_ptr().add(at);
                let top = Self::gather_pair_step4(ptr);
                let mut row = vmull_u8(vget_low_u8(top), vdup_n_u8(a as u8));
                row = vmlal_high_u8(row, top, vdupq_n_u8(b as u8));
                if self.next_y != 0 {
                    let bottom = Self::gather_pair_step4(ptr.add(self.next_y));
                    row = vmlal_u8(row, vget_low_u8(bottom), vdup_n_u8(c as u8));
                    row = vmlal_high_u8(row, bottom, vdupq_n_u8(d as u8));
                }
                return row;
            }
            let [left, right] = self.taps_unchecked::<STEP>(at);
            let mut row = if cfg!(r226_grid_widen) {
                vmlal_u8(vmull_u8(left, vdup_n_u8(a as u8)), right, vdup_n_u8(b as u8))
            } else {
                vmlaq_n_u16(vmulq_n_u16(vmovl_u8(left), a), vmovl_u8(right), b)
            };
            if self.next_y != 0 {
                let [left, right] = self.taps_unchecked::<STEP>(at + self.next_y);
                row = if cfg!(r226_grid_widen) {
                    vmlal_u8(vmlal_u8(row, left, vdup_n_u8(c as u8)), right, vdup_n_u8(d as u8))
                } else {
                    vmlaq_n_u16(vmlaq_n_u16(row, vmovl_u8(left), c), vmovl_u8(right), d)
                };
            }
            row
        }
    }

    #[inline(always)]
    fn row8<const STEP: usize>(self, at: usize) -> uint16x8_t {
        if at + self.next_y + self.row8_span::<STEP>() > self.plane.len() {
            return self.row8_scalar::<STEP>(at);
        }
        // SAFETY: the span check above covers every vector load.
        unsafe { self.row8_unchecked::<STEP>(at) }
    }

    #[inline(always)]
    unsafe fn pred8_unchecked<const STEP: usize>(self, at: usize) -> uint8x8_t {
        // SAFETY: caller guarantees `at + self.next_y + row8_span::<STEP>() <= self.plane.len()`.
        unsafe {
            let [a, b, c, _] = self.gains;
            // Pure half-pel at unit list weight (8) has two equal taps of 64.
            // `(64 * x + 64 * y + 64) >> 7 == (x + y + 1) >> 1 == vrhadd_u8(x, y)`.
            if self.next_x == 0 && self.next_y != 0 && a == 64 && c == 64 {
                let top = self.integer_row_unchecked::<STEP, 8>(at);
                let bottom = self.integer_row_unchecked::<STEP, 8>(at + self.next_y);
                return vrhadd_u8(top, bottom);
            }
            if self.next_x != 0 && self.next_y == 0 && a == 64 && b == 64 {
                let [left, right] = self.taps_unchecked::<STEP>(at);
                return vrhadd_u8(left, right);
            }
            vqrshrn_n_u16::<7>(self.row8_unchecked::<STEP>(at))
        }
    }

    #[inline(always)]
    fn pred8<const STEP: usize>(self, at: usize) -> uint8x8_t {
        if at + self.next_y + self.row8_span::<STEP>() > self.plane.len() {
            return unsafe { vqrshrn_n_u16::<7>(self.row8_scalar::<STEP>(at)) };
        }
        // SAFETY: the span check above covers every vector load.
        unsafe { self.pred8_unchecked::<STEP>(at) }
    }

    #[inline(always)]
    fn row<const STEP: usize>(self, at: usize) -> uint16x4_t {
        let top = self.plane.get(at..at + 16);
        let bottom = self.plane.get(at + self.next_y..at + self.next_y + 16);
        // The sampled position is valid even when a sixteen-byte load
        // would pass the end of the plane. Use four scalar samples there.
        let (Some(top), Some(bottom)) = (top, bottom) else {
            let values = std::array::from_fn::<_, 4, _>(|i| self.sample(at + i * STEP));
            // SAFETY: values contains four u16 lanes.
            return unsafe { vld1_u16(values.as_ptr()) };
        };
        let offsets = [0, STEP as u8, (2 * STEP) as u8, (3 * STEP) as u8, 16, 16, 16, 16];
        let [a, b, c, d] = self.gains;
        // SAFETY: the slices above each contain sixteen initialized bytes.
        // STEP in {1, 2, 4} and next_x in {0, 1} keep every used index below 16.
        unsafe {
            let indices = vld1_u8(offsets.as_ptr());
            let first = vld1q_u8(top.as_ptr());
            let right = vadd_u8(indices, vdup_n_u8(self.next_x as u8));
            if cfg!(r229_grid_loads) {
                let left = vqtbl1_u8(first, indices);
                let mut result = if a == 256 {
                    vshll_n_u8::<8>(left)
                } else {
                    vmull_u8(left, vdup_n_u8(a as u8))
                };
                let add = |sum, pixels, index, gain| {
                    vmlal_u8(sum, vqtbl1_u8(pixels, index), vdup_n_u8(gain as u8))
                };
                if self.next_x != 0 { result = add(result, first, right, b); }
                if self.next_y != 0 {
                    let second = vld1q_u8(bottom.as_ptr());
                    result = add(result, second, indices, c);
                    if self.next_x != 0 { result = add(result, second, right, d); }
                }
                return vget_low_u16(result);
            }
            let gather = |pixels, index| vget_low_u16(vmovl_u8(vqtbl1_u8(pixels, index)));
            let mut result = vmul_n_u16(gather(first, indices), a);
            if self.next_x != 0 {
                result = vmla_n_u16(result, gather(first, right), b);
            }
            if self.next_y != 0 {
                let second = vld1q_u8(bottom.as_ptr());
                result = vmla_n_u16(result, gather(second, indices), c);
                if self.next_x != 0 {
                    result = vmla_n_u16(result, gather(second, right), d);
                }
            }
            result
        }
    }
}

#[inline(always)]
fn probe_sample<const LISTS: u8, const DIRECT: bool>(
    predictions: [Prediction<'_>; 2],
    positions: [usize; 2],
) -> u16 {
    if cfg!(r172_motion_center) && DIRECT {
        // A direct prediction has one tap and equal luma weights.
        let sample = |i: usize| u16::from(predictions[i].plane[positions[i]]);
        return match LISTS {
            1 => sample(0),
            2 => sample(1),
            _ => (sample(0) + sample(1) + 1) >> 1,
        };
    }
    let a = if LISTS & 1 != 0 { predictions[0].sample(positions[0]) } else { 0 };
    let b = if LISTS & 2 != 0 { predictions[1].sample(positions[1]) } else { 0 };
    if LISTS == 3 { (a + b + 128) >> 8 } else { (a + b + 64) >> 7 }
}

#[inline]
pub(in crate::heic::adaptive) fn score(
    source: &[[i16; 8]; 8], refs: [&[u8]; 2], stride: usize, prep: [Prepared; 2],
    weight: i32, lists: u8, step: usize, count: usize, cutoff: u32,
) -> Option<u32> {
    score_with_cache(source, refs, stride, prep, weight, lists, step, count, cutoff, None)
}

#[inline(always)]
unsafe fn sub_u8(original: int16x8_t, prediction: uint8x8_t) -> int16x8_t {
    // SAFETY: `vsubw_u8` computes `(original - zero_extend(prediction)) mod 2^16`,
    // which is bit-exact with `vsubq_s16(original, vmovl_u8(prediction))` in two's complement.
    unsafe { vreinterpretq_s16_u16(vsubw_u8(vreinterpretq_u16_s16(original), prediction)) }
}

pub(in crate::heic::adaptive) fn squared_score(
    source: &[[i16; 8]; 8], refs: [&[u8]; 2], stride: usize, prep: [Prepared; 2],
    weight: i32, lists: u8, step: usize, count: usize, cutoff: u32,
) -> Option<u32> {
    if lists == 1 || lists == 2 {
        let p = if lists == 1 {
            Prediction::new(refs[0], stride, prep[0], weight)
        } else {
            Prediction::new(refs[1], stride, prep[1], 16 - weight)
        };
        if cfg!(r151_integer_grid) && count == 8 && p.integer() {
            return match step {
                1 => squared_rows_uni::<1, 8, true>(source, p, cutoff),
                2 => squared_rows_uni::<2, 8, true>(source, p, cutoff),
                4 => squared_rows_uni::<4, 8, true>(source, p, cutoff),
                _ => unreachable!(),
            };
        }
        return match (step, count) {
            (1, 4) => squared_rows_uni::<1, 4, false>(source, p, cutoff),
            (2, 4) => squared_rows_uni::<2, 4, false>(source, p, cutoff),
            (4, 4) => squared_rows_uni::<4, 4, false>(source, p, cutoff),
            (1, 8) => squared_rows_uni::<1, 8, false>(source, p, cutoff),
            (2, 8) => squared_rows_uni::<2, 8, false>(source, p, cutoff),
            (4, 8) => squared_rows_uni::<4, 8, false>(source, p, cutoff),
            _ => unreachable!(),
        };
    }
    let predictions = [
        Prediction::new(refs[0], stride, prep[0], weight),
        Prediction::new(refs[1], stride, prep[1], 16 - weight),
    ];
    // At a gain of 128, dividing a single tap by 128 gives its pixel
    // value. Two such taps round exactly like an unsigned rounded average.
    if cfg!(r151_integer_grid) && count == 8
        && predictions[0].integer() && predictions[1].integer()
    {
        return match step {
            1 => squared_rows_bi::<1, 8, true>(source, predictions, cutoff),
            2 => squared_rows_bi::<2, 8, true>(source, predictions, cutoff),
            4 => squared_rows_bi::<4, 8, true>(source, predictions, cutoff),
            _ => unreachable!(),
        };
    }
    match (step, count) {
        (1, 4) => squared_rows_bi::<1, 4, false>(source, predictions, cutoff),
        (2, 4) => squared_rows_bi::<2, 4, false>(source, predictions, cutoff),
        (4, 4) => squared_rows_bi::<4, 4, false>(source, predictions, cutoff),
        (1, 8) => squared_rows_bi::<1, 8, false>(source, predictions, cutoff),
        (2, 8) => squared_rows_bi::<2, 8, false>(source, predictions, cutoff),
        (4, 8) => squared_rows_bi::<4, 8, false>(source, predictions, cutoff),
        _ => unreachable!(),
    }
}

fn squared_rows_uni<const STEP: usize, const COUNT: usize, const DIRECT: bool>(
    source: &[[i16; 8]; 8], p: Prediction<'_>, cutoff: u32,
) -> Option<u32> {
    let base = p.start + (STEP / 2) * p.step_y + STEP / 2;
    let row_stride = STEP * p.step_y;
    let safe = COUNT == 8 && p.grid8_in_bounds::<STEP>();
    let mut total = 0;
    for (row, original) in source.iter().enumerate().take(COUNT) {
        let at = base + row * row_stride;
        // SAFETY: the source row has eight initialized lanes, and the
        // caller checked the reference position for the whole grid.
        let error = unsafe {
            if COUNT == 8 {
                let pixels = if DIRECT {
                    if safe { p.integer_row_unchecked::<STEP, 8>(at) } else { p.integer_row::<STEP, 8>(at) }
                } else if safe {
                    p.pred8_unchecked::<STEP>(at)
                } else {
                    p.pred8::<STEP>(at)
                };
                let diff = sub_u8(vld1q_s16(original.as_ptr()), pixels);
                let low = vget_low_s16(diff);
                vaddvq_s32(vmlal_high_s16(vmull_s16(low, low), diff, diff)) as u32
            } else {
                let pixels = vrshr_n_u16::<7>(p.row::<STEP>(at));
                let diff = vsub_s16(vld1_s16(original.as_ptr()),
                                    vreinterpret_s16_u16(vmin_u16(pixels, vdup_n_u16(255))));
                vaddvq_s32(vmull_s16(diff, diff)) as u32
            }
        };
        total += error;
        if total >= cutoff {
            return None;
        }
    }
    Some(total)
}

fn squared_rows_bi<const STEP: usize, const COUNT: usize, const DIRECT: bool>(
    source: &[[i16; 8]; 8], [past, future]: [Prediction<'_>; 2], cutoff: u32,
) -> Option<u32> {
    let past_base = past.start + (STEP / 2) * past.step_y + STEP / 2;
    let future_base = future.start + (STEP / 2) * future.step_y + STEP / 2;
    let row_stride = STEP * past.step_y;
    let safe = COUNT == 8 && past.grid8_in_bounds::<STEP>() && future.grid8_in_bounds::<STEP>();
    let mut total = 0;
    for (row, original) in source.iter().enumerate().take(COUNT) {
        let offset = row * row_stride;
        let at_past = past_base + offset;
        let at_future = future_base + offset;
        // SAFETY: the source row has eight initialized lanes, and the
        // caller checked both reference positions for the whole grid.
        // A weighted reference is at most 16 * 16 * 255 before rounding.
        let error = unsafe {
            if COUNT == 8 {
                let pixels = if DIRECT {
                    let (a, b) = if safe {
                        (past.integer_row_unchecked::<STEP, 8>(at_past),
                         future.integer_row_unchecked::<STEP, 8>(at_future))
                    } else {
                        (past.integer_row::<STEP, 8>(at_past),
                         future.integer_row::<STEP, 8>(at_future))
                    };
                    vrhadd_u8(a, b)
                } else {
                    let (a, b) = if safe {
                        (past.row8_unchecked::<STEP>(at_past), future.row8_unchecked::<STEP>(at_future))
                    } else {
                        (past.row8::<STEP>(at_past), future.row8::<STEP>(at_future))
                    };
                    vraddhn_u16(a, b)
                };
                let diff = sub_u8(vld1q_s16(original.as_ptr()), pixels);
                let low = vget_low_s16(diff);
                vaddvq_s32(vmlal_high_s16(vmull_s16(low, low), diff, diff)) as u32
            } else {
                let pixels = vrshr_n_u16::<8>(vadd_u16(past.row::<STEP>(at_past), future.row::<STEP>(at_future)));
                let diff = vsub_s16(vld1_s16(original.as_ptr()),
                                    vreinterpret_s16_u16(vmin_u16(pixels, vdup_n_u16(255))));
                vaddvq_s32(vmull_s16(diff, diff)) as u32
            }
        };
        total += error;
        if total >= cutoff {
            return None;
        }
    }
    Some(total)
}

const CACHE_SLOTS: usize = 8;

pub(in crate::heic::adaptive) struct CompoundRowCache {
    entries: [[CachedWeightedRows; CACHE_SLOTS]; 2],
    stationary: [CachedWeightedRows; 2],
}

#[derive(Clone, Copy)]
struct CachedWeightedRows {
    key: u32,
    ready: u8,
    rows: [std::mem::MaybeUninit<uint16x8_t>; 8],
}

impl CompoundRowCache {
    pub(in crate::heic::adaptive) fn new() -> Self {
        // Eight rows are addressed by the eight-bit validity mask; uninitialized
        // row lanes are never read while their ready bit is zero.
        const EMPTY: CachedWeightedRows = CachedWeightedRows {
            key: 0,
            ready: 0,
            rows: [std::mem::MaybeUninit::uninit(); 8],
        };
        Self {
            entries: [[EMPTY; CACHE_SLOTS]; 2],
            stationary: [EMPTY; 2],
        }
    }

    #[inline]
    pub(in crate::heic::adaptive) fn reset(&mut self) {
        for list in &mut self.entries {
            for entry in list {
                entry.key = 0;
                entry.ready = 0;
            }
        }
        for entry in &mut self.stationary {
            entry.key = 0;
            entry.ready = 0;
        }
    }

    #[inline(always)]
    fn prepare(&mut self, keys: [u32; 2]) -> [&mut CachedWeightedRows; 2] {
        #[inline(always)]
        fn select<'a>(
            moving: &'a mut [CachedWeightedRows; CACHE_SLOTS],
            stationary: &'a mut CachedWeightedRows,
            key: u32,
        ) -> &'a mut CachedWeightedRows {
            if key == 0 {
                return stationary;
            }
            let slot = ((key ^ (key >> 11)).wrapping_mul(0x9e37_79b1) >> 29) as usize;
            let entry = &mut moving[slot];
            if entry.key != key {
                entry.key = key;
                entry.ready = 0;
            }
            entry
        }
        let [one, two] = &mut self.entries;
        let [zero_one, zero_two] = &mut self.stationary;
        // A permanent colocated entry survives probes of other vectors in the same list.
        [select(one, zero_one, keys[0]), select(two, zero_two, keys[1])]
    }
}

impl CachedWeightedRows {
    #[inline(always)]
    fn row<const STEP: usize>(&mut self, y: usize, predictor: Prediction<'_>, at: usize) -> uint16x8_t {
        let bit = 1u8 << y;
        if self.ready & bit == 0 {
            let value = predictor.row8::<STEP>(at);
            self.rows[y].write(value);
            self.ready |= bit;
            return value;
        }
        // SAFETY: `self.ready & bit != 0` guarantees `self.rows[y]` was written.
        unsafe { self.rows[y].assume_init() }
    }

    #[inline(always)]
    unsafe fn row_unchecked<const STEP: usize>(
        &mut self, y: usize, predictor: Prediction<'_>, at: usize,
    ) -> uint16x8_t {
        let bit = 1u8 << y;
        if self.ready & bit == 0 {
            let value = unsafe { predictor.row8_unchecked::<STEP>(at) };
            self.rows[y].write(value);
            self.ready |= bit;
            return value;
        }
        // SAFETY: `self.ready & bit != 0` guarantees `self.rows[y]` was written.
        unsafe { self.rows[y].assume_init() }
    }
}

#[inline]
pub(in crate::heic::adaptive) fn score_with_cache(
    source: &[[i16; 8]; 8], refs: [&[u8]; 2], stride: usize, prep: [Prepared; 2],
    weight: i32, lists: u8, step: usize, count: usize, cutoff: u32,
    cache: Option<(&mut CompoundRowCache, [u32; 2])>,
) -> Option<u32> {
    if lists == 1 || lists == 2 {
        let p = if lists == 1 {
            Prediction::new(refs[0], stride, prep[0], weight)
        } else {
            Prediction::new(refs[1], stride, prep[1], 16 - weight)
        };
        return score_uni(source, p, step, count, cutoff);
    }
    let predictions = [
        Prediction::new(refs[0], stride, prep[0], weight),
        Prediction::new(refs[1], stride, prep[1], 16 - weight),
    ];
    score_bi(source, predictions, step, count, cutoff, cache)
}

pub(in crate::heic::adaptive) fn score_uni(
    source: &[[i16; 8]; 8], p: Prediction<'_>, step: usize, count: usize, cutoff: u32,
) -> Option<u32> {
    let wide = count == 8 && wide_grid();
    if cfg!(r151_integer_grid) && p.integer() {
        return match step {
            1 if wide => wide_score_uni::<1, true>(source, p, cutoff),
            2 if wide => wide_score_uni::<2, true>(source, p, cutoff),
            4 if wide => wide_score_uni::<4, true>(source, p, cutoff),
            1 => bounded::<1, 1, true>(source, [p, p], count, cutoff),
            2 => bounded::<2, 1, true>(source, [p, p], count, cutoff),
            4 => bounded::<4, 1, true>(source, [p, p], count, cutoff),
            _ => unreachable!(),
        };
    }
    match step {
        1 if wide => wide_score_uni::<1, false>(source, p, cutoff),
        2 if wide => wide_score_uni::<2, false>(source, p, cutoff),
        4 if wide => wide_score_uni::<4, false>(source, p, cutoff),
        1 => bounded::<1, 1, false>(source, [p, p], count, cutoff),
        2 => bounded::<2, 1, false>(source, [p, p], count, cutoff),
        4 => bounded::<4, 1, false>(source, [p, p], count, cutoff),
        _ => unreachable!(),
    }
}

pub(in crate::heic::adaptive) fn score_bi(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], step: usize, count: usize, cutoff: u32,
    cache: Option<(&mut CompoundRowCache, [u32; 2])>,
) -> Option<u32> {
    let wide = count == 8 && wide_grid();
    if cfg!(r151_integer_grid) && predictions[0].integer() && predictions[1].integer() {
        return match step {
            1 if wide => wide_score_bi::<1, true, false>(source, predictions, cutoff, None),
            2 if wide => wide_score_bi::<2, true, false>(source, predictions, cutoff, None),
            4 if wide => wide_score_bi::<4, true, false>(source, predictions, cutoff, None),
            1 => bounded::<1, 3, true>(source, predictions, count, cutoff),
            2 => bounded::<2, 3, true>(source, predictions, count, cutoff),
            4 => bounded::<4, 3, true>(source, predictions, count, cutoff),
            _ => unreachable!(),
        };
    }
    if cfg!(all(r173_grid_fusion, r229_row_bound)) && wide
        && let Some((cache, keys)) = cache
    {
        let entries = cache.prepare(keys);
        return match step {
            1 => wide_score_bi::<1, false, true>(source, predictions, cutoff, Some(entries)),
            2 => wide_score_bi::<2, false, true>(source, predictions, cutoff, Some(entries)),
            4 => wide_score_bi::<4, false, true>(source, predictions, cutoff, Some(entries)),
            _ => unreachable!(),
        };
    }
    match step {
        1 if wide => wide_score_bi::<1, false, false>(source, predictions, cutoff, None),
        2 if wide => wide_score_bi::<2, false, false>(source, predictions, cutoff, None),
        4 if wide => wide_score_bi::<4, false, false>(source, predictions, cutoff, None),
        1 => bounded::<1, 3, false>(source, predictions, count, cutoff),
        2 => bounded::<2, 3, false>(source, predictions, count, cutoff),
        4 => bounded::<4, 3, false>(source, predictions, count, cutoff),
        _ => unreachable!(),
    }
}

#[inline(always)]
fn bounded<const STEP: usize, const LISTS: u8, const DIRECT: bool>(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], count: usize, cutoff: u32,
) -> Option<u32> {
    let [past, future] = predictions;
    let origin = |p: Prediction<'_>, y: usize, x: usize| {
        p.start + (y * STEP + STEP / 2) * p.step_y + x * STEP + STEP / 2
    };
    let blend = |y, x| probe_sample::<LISTS, DIRECT>(
        predictions, [origin(past, y, x), origin(future, y, x)],
    );
    let mut total = 0;
    let tiles = [(0, 0), (0, 4), (4, 0), (4, 4)];
    for (y, x) in tiles.into_iter().take(if count == 8 { 4 } else { 1 }) {
        let center = i32::from(source[y + 1][x + 1]) - i32::from(blend(y + 1, x + 1).min(255));
        if total + 8 * center.unsigned_abs() > cutoff {
            return None;
        }
        // SAFETY: the source loads read four samples from an eight-sample row.
        // Eight-bit input and weights summing to 16 keep the arithmetic in u16.
        let score = unsafe {
            let rows = std::array::from_fn(|i| {
                let yy = y + i;
                let raw = vld1_s16(source[yy][x..].as_ptr());
                if DIRECT {
                    let a = || past.integer_row::<STEP,4>(origin(past, yy, x));
                    let b = || future.integer_row::<STEP,4>(origin(future, yy, x));
                    let prediction = match LISTS { 1 => a(), 2 => b(), _ => vrhadd_u8(a(), b()) };
                    return vsub_s16(raw, vreinterpret_s16_u16(vget_low_u16(vmovl_u8(prediction))));
                }
                let prediction = match LISTS {
                    1 => vshr_n_u16::<7>(vadd_u16(past.row::<STEP>(origin(past, yy, x)), vdup_n_u16(64))),
                    2 => vshr_n_u16::<7>(vadd_u16(future.row::<STEP>(origin(future, yy, x)), vdup_n_u16(64))),
                    _ => {
                        let l0 = past.row::<STEP>(origin(past, yy, x));
                        let l1 = future.row::<STEP>(origin(future, yy, x));
                        vshr_n_u16::<8>(vadd_u16(vadd_u16(l0, l1), vdup_n_u16(128)))
                    }
                };
                vsub_s16(raw, vreinterpret_s16_u16(vmin_u16(prediction, vdup_n_u16(255))))
            });
            satd(rows)
        };
        total += score;
        if total > cutoff {
            return None;
        }
    }
    Some(total)
}

#[inline(always)]
fn wide_grid() -> bool {
    crate::preset::hot_tuning().wide_grid()
}

#[cfg(test)]
fn bounded_wide<const STEP: usize, const LISTS: u8, const DIRECT: bool>(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], cutoff: u32,
) -> Option<u32> {
    match LISTS {
        1 => wide_score_uni::<STEP, DIRECT>(source, predictions[0], cutoff),
        2 => wide_score_uni::<STEP, DIRECT>(source, predictions[1], cutoff),
        _ => wide_score_bi::<STEP, DIRECT, false>(source, predictions, cutoff, None),
    }
}

#[cfg(test)]
fn wide_score<const STEP: usize, const LISTS: u8, const DIRECT: bool, const REUSE: bool>(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], cutoff: u32,
    cache: Option<[&mut CachedWeightedRows; 2]>,
) -> Option<u32> {
    match LISTS {
        1 => wide_score_uni::<STEP, DIRECT>(source, predictions[0], cutoff),
        2 => wide_score_uni::<STEP, DIRECT>(source, predictions[1], cutoff),
        _ => wide_score_bi::<STEP, DIRECT, REUSE>(source, predictions, cutoff, cache),
    }
}

fn wide_score_uni<const STEP: usize, const DIRECT: bool>(
    source: &[[i16; 8]; 8], p: Prediction<'_>, cutoff: u32,
) -> Option<u32> {
    if !p.grid8_in_bounds::<STEP>() {
        return wide_score_uni_checked::<STEP, DIRECT>(source, p, cutoff);
    }
    let base = p.start + (STEP / 2) * p.step_y + STEP / 2;
    let row_stride = STEP * p.step_y;
    let mut total = 0;
    for y in [0, 4] {
        if !cfg!(r229_row_bound) {
            let center = |yy: usize, xx: usize| {
                let at = base + yy * row_stride + xx * STEP;
                probe_sample::<1, DIRECT>([p, p], [at, at])
            };
            let error = |xx| (i32::from(source[y + 1][xx])
                - i32::from(center(y + 1, xx).min(255))).unsigned_abs();
            let left = total + 8 * error(1);
            if left > cutoff { return None; }
            if cfg!(r229_two_centers) && left + 8 * error(5) > cutoff {
                return None;
            }
        }
        // SAFETY: `p.grid8_in_bounds::<STEP>()` proved all 8 rows are in bounds
        // for SIMD loads, and each source row contains all eight lanes.
        unsafe {
            let residual = |i: usize| {
                let yy = y + i;
                let at = base + yy * row_stride;
                let original = vld1q_s16(source[yy].as_ptr());
                if DIRECT {
                    return sub_u8(original, p.integer_row_unchecked::<STEP, 8>(at));
                }
                if cfg!(r173_grid_fusion) {
                    return sub_u8(original, p.pred8_unchecked::<STEP>(at));
                }
                let prediction = vrshrq_n_u16::<7>(p.row8_unchecked::<STEP>(at));
                vsubq_s16(original, vreinterpretq_s16_u16(vminq_u16(prediction, vdupq_n_u16(255))))
            };
            let rows = if cfg!(r229_row_bound) {
                let probe = residual(1);
                if total + paired_row_bound(probe) > cutoff { return None; }
                [residual(0), probe, residual(2), residual(3)]
            } else {
                std::array::from_fn(residual)
            };
            total += satd_pair(rows);
            if total > cutoff { return None; }
        }
    }
    Some(total)
}

#[cold]
#[inline(never)]
fn wide_score_uni_checked<const STEP: usize, const DIRECT: bool>(
    source: &[[i16; 8]; 8], p: Prediction<'_>, cutoff: u32,
) -> Option<u32> {
    let base = p.start + (STEP / 2) * p.step_y + STEP / 2;
    let row_stride = STEP * p.step_y;
    let mut total = 0;
    for y in [0, 4] {
        if !cfg!(r229_row_bound) {
            let center = |yy: usize, xx: usize| {
                let at = base + yy * row_stride + xx * STEP;
                probe_sample::<1, DIRECT>([p, p], [at, at])
            };
            let error = |xx| (i32::from(source[y + 1][xx])
                - i32::from(center(y + 1, xx).min(255))).unsigned_abs();
            let left = total + 8 * error(1);
            if left > cutoff { return None; }
            if cfg!(r229_two_centers) && left + 8 * error(5) > cutoff {
                return None;
            }
        }
        // SAFETY: each source row contains all eight lanes and checked loads guard plane bounds.
        unsafe {
            let residual = |i: usize| {
                let yy = y + i;
                let at = base + yy * row_stride;
                let original = vld1q_s16(source[yy].as_ptr());
                if DIRECT {
                    return sub_u8(original, p.integer_row::<STEP, 8>(at));
                }
                if cfg!(r173_grid_fusion) {
                    return sub_u8(original, p.pred8::<STEP>(at));
                }
                let prediction = vrshrq_n_u16::<7>(p.row8::<STEP>(at));
                vsubq_s16(original, vreinterpretq_s16_u16(vminq_u16(prediction, vdupq_n_u16(255))))
            };
            let rows = if cfg!(r229_row_bound) {
                let probe = residual(1);
                if total + paired_row_bound(probe) > cutoff { return None; }
                [residual(0), probe, residual(2), residual(3)]
            } else {
                std::array::from_fn(residual)
            };
            total += satd_pair(rows);
            if total > cutoff { return None; }
        }
    }
    Some(total)
}

fn wide_score_bi<const STEP: usize, const DIRECT: bool, const REUSE: bool>(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], cutoff: u32,
    mut cache: Option<[&mut CachedWeightedRows; 2]>,
) -> Option<u32> {
    let [past, future] = predictions;
    if !(past.grid8_in_bounds::<STEP>() && future.grid8_in_bounds::<STEP>()) {
        return wide_score_bi_checked::<STEP, DIRECT, REUSE>(source, predictions, cutoff, cache);
    }
    let past_base = past.start + (STEP / 2) * past.step_y + STEP / 2;
    let future_base = future.start + (STEP / 2) * future.step_y + STEP / 2;
    let past_stride = STEP * past.step_y;
    let future_stride = STEP * future.step_y;
    let mut total = 0;
    for y in [0, 4] {
        if !cfg!(r229_row_bound) {
            let center = |yy: usize, xx: usize| {
                probe_sample::<3, DIRECT>(
                    predictions,
                    [past_base + yy * past_stride + xx * STEP,
                     future_base + yy * future_stride + xx * STEP],
                )
            };
            let error = |xx| (i32::from(source[y + 1][xx])
                - i32::from(center(y + 1, xx).min(255))).unsigned_abs();
            let left = total + 8 * error(1);
            if left > cutoff { return None; }
            if cfg!(r229_two_centers) && left + 8 * error(5) > cutoff {
                return None;
            }
        }
        // SAFETY: both `grid8_in_bounds::<STEP>()` checks succeeded above, so all 8
        // rows of both planes are in bounds for SIMD loads.
        unsafe {
            let mut residual = |i: usize| {
                let yy = y + i;
                let at_past = past_base + yy * past_stride;
                let at_future = future_base + yy * future_stride;
                let original = vld1q_s16(source[yy].as_ptr());
                if REUSE {
                    let [past_rows, future_rows] = cache.as_mut().unwrap();
                    let a = past_rows.row_unchecked::<STEP>(yy, past, at_past);
                    let b = future_rows.row_unchecked::<STEP>(yy, future, at_future);
                    return sub_u8(original, vraddhn_u16(a, b));
                }
                if DIRECT {
                    let a = past.integer_row_unchecked::<STEP, 8>(at_past);
                    let b = future.integer_row_unchecked::<STEP, 8>(at_future);
                    return sub_u8(original, vrhadd_u8(a, b));
                }
                let a = past.row8_unchecked::<STEP>(at_past);
                let b = future.row8_unchecked::<STEP>(at_future);
                if cfg!(r173_grid_fusion) {
                    // The two list weights sum to 16. The weighted sum
                    // is at most 65,280 and rounds to at most 255.
                    return sub_u8(original, vraddhn_u16(a, b));
                }
                let prediction = vrshrq_n_u16::<8>(vaddq_u16(a, b));
                vsubq_s16(original, vreinterpretq_s16_u16(vminq_u16(prediction, vdupq_n_u16(255))))
            };
            let rows = if cfg!(r229_row_bound) {
                let probe = residual(1);
                if total + paired_row_bound(probe) > cutoff { return None; }
                [residual(0), probe, residual(2), residual(3)]
            } else {
                std::array::from_fn(residual)
            };
            total += satd_pair(rows);
            if total > cutoff { return None; }
        }
    }
    Some(total)
}

#[cold]
#[inline(never)]
fn wide_score_bi_checked<const STEP: usize, const DIRECT: bool, const REUSE: bool>(
    source: &[[i16; 8]; 8], predictions: [Prediction<'_>; 2], cutoff: u32,
    mut cache: Option<[&mut CachedWeightedRows; 2]>,
) -> Option<u32> {
    let [past, future] = predictions;
    let past_base = past.start + (STEP / 2) * past.step_y + STEP / 2;
    let future_base = future.start + (STEP / 2) * future.step_y + STEP / 2;
    let past_stride = STEP * past.step_y;
    let future_stride = STEP * future.step_y;
    let mut total = 0;
    for y in [0, 4] {
        if !cfg!(r229_row_bound) {
            let center = |yy: usize, xx: usize| {
                probe_sample::<3, DIRECT>(
                    predictions,
                    [past_base + yy * past_stride + xx * STEP,
                     future_base + yy * future_stride + xx * STEP],
                )
            };
            let error = |xx| (i32::from(source[y + 1][xx])
                - i32::from(center(y + 1, xx).min(255))).unsigned_abs();
            let left = total + 8 * error(1);
            if left > cutoff { return None; }
            if cfg!(r229_two_centers) && left + 8 * error(5) > cutoff {
                return None;
            }
        }
        // SAFETY: each source row contains all eight lanes and checked loads guard plane bounds.
        unsafe {
            let mut residual = |i: usize| {
                let yy = y + i;
                let at_past = past_base + yy * past_stride;
                let at_future = future_base + yy * future_stride;
                let original = vld1q_s16(source[yy].as_ptr());
                if REUSE {
                    let [past_rows, future_rows] = cache.as_mut().unwrap();
                    let a = past_rows.row::<STEP>(yy, past, at_past);
                    let b = future_rows.row::<STEP>(yy, future, at_future);
                    return sub_u8(original, vraddhn_u16(a, b));
                }
                if DIRECT {
                    let a = past.integer_row::<STEP, 8>(at_past);
                    let b = future.integer_row::<STEP, 8>(at_future);
                    return sub_u8(original, vrhadd_u8(a, b));
                }
                let a = past.row8::<STEP>(at_past);
                let b = future.row8::<STEP>(at_future);
                if cfg!(r173_grid_fusion) {
                    return sub_u8(original, vraddhn_u16(a, b));
                }
                let prediction = vrshrq_n_u16::<8>(vaddq_u16(a, b));
                vsubq_s16(original, vreinterpretq_s16_u16(vminq_u16(prediction, vdupq_n_u16(255))))
            };
            let rows = if cfg!(r229_row_bound) {
                let probe = residual(1);
                if total + paired_row_bound(probe) > cutoff { return None; }
                [residual(0), probe, residual(2), residual(3)]
            } else {
                std::array::from_fn(residual)
            };
            total += satd_pair(rows);
            if total > cutoff { return None; }
        }
    }
    Some(total)
}

#[inline(always)]
unsafe fn paired_row_bound(row: int16x8_t) -> u32 {
    // For each horizontal coefficient, the vertical Hadamard L1 norm
    // is at least four times its magnitude on any source row.
    // The horizontal half-norm of four samples is the sum of the
    // maxima of the two pair sums and of the two pair differences.
    unsafe {
        let reversed = vrev32q_s16(row);
        let terms = vabsq_s16(vuzp1q_s16(vaddq_s16(row, reversed), vsubq_s16(row, reversed)));
        let maxima = vget_low_s16(vpmaxq_s16(terms, terms));
        4 * vaddlv_u16(vreinterpret_u16_s16(maxima))
    }
}

#[inline(always)]
unsafe fn satd_pair(rows: [int16x8_t; 4]) -> u32 {
    // The two halves are independent 4×4 transforms.
    unsafe {
        let hadamard = |[a, b, c, d]: [int16x8_t; 4]| {
            let left = vaddq_s16(a, b);
            let right = vaddq_s16(c, d);
            let low = vsubq_s16(a, b);
            let high = vsubq_s16(c, d);
            [vaddq_s16(left, right), vaddq_s16(low, high),
             vsubq_s16(left, right), vsubq_s16(low, high)]
        };
        let [a, b, c, d] = hadamard(rows);
        let transpose = |ab, cd| {
            let ab = vreinterpretq_s32_s16(ab);
            let cd = vreinterpretq_s32_s16(cd);
            [vtrn1q_s32(ab, cd), vtrn2q_s32(ab, cd)].map(|row| vreinterpretq_s16_s32(row))
        };
        let [x0, x2] = transpose(vtrn1q_s16(a, b), vtrn1q_s16(c, d));
        let [x1, x3] = transpose(vtrn2q_s16(a, b), vtrn2q_s16(c, d));
        if cfg!(r347_satd_finish) {
            // |left + right| + |left - right| = 2 * max(|left|, |right|).
            // SATD divides the full norm by two. Eight-bit residuals keep
            // each of these pair magnitudes (<= 2040) and their sum in i16.
            let sums = vmaxq_s16(vabsq_s16(vaddq_s16(x0, x1)), vabsq_s16(vaddq_s16(x2, x3)));
            let differences = vmaxq_s16(vabdq_s16(x0, x1), vabdq_s16(x2, x3));
            return vaddlvq_u16(vreinterpretq_u16_s16(vaddq_s16(sums, differences)));
        }
        let [a, b, c, d] = hadamard([x0, x1, x2, x3]);
        let absolute = vreinterpretq_u16_s16(vaddq_s16(
            vaddq_s16(vabsq_s16(a), vabsq_s16(b)),
            vaddq_s16(vabsq_s16(c), vabsq_s16(d)),
        ));
        if cfg!(r226_grid_widen) {
            // Within each integer Hadamard transform all 16 coefficients
            // have the same parity. Each absolute sum is therefore even.
            return vaddlvq_u16(absolute) / 2;
        }
        let low = vaddlv_u16(vget_low_u16(absolute));
        let high = vaddlv_u16(vget_high_u16(absolute));
        low.div_ceil(2) + high.div_ceil(2)
    }
}

#[inline(always)]
unsafe fn satd(rows: [int16x4_t; 4]) -> u32 {
    // SAFETY: this module is compiled only with NEON enabled.
    unsafe {
        let hadamard = |[a, b, c, d]: [int16x4_t; 4]| {
            let left = vadd_s16(a, b);
            let right = vadd_s16(c, d);
            let low = vsub_s16(a, b);
            let high = vsub_s16(c, d);
            [vadd_s16(left, right), vadd_s16(low, high),
             vsub_s16(left, right), vsub_s16(low, high)]
        };
        let [a, b, c, d] = hadamard(rows);
        let ab = vtrn_s16(a, b);
        let cd = vtrn_s16(c, d);
        let left = vtrn_s32(vreinterpret_s32_s16(ab.0), vreinterpret_s32_s16(cd.0));
        let right = vtrn_s32(vreinterpret_s32_s16(ab.1), vreinterpret_s32_s16(cd.1));
        let axes = [left.0, right.0, left.1, right.1].map(|row| vreinterpret_s16_s32(row));
        if cfg!(r347_satd_finish) {
            let [x0, x1, x2, x3] = axes;
            let sums = vmax_s16(vabs_s16(vadd_s16(x0, x1)), vabs_s16(vadd_s16(x2, x3)));
            let differences = vmax_s16(vabd_s16(x0, x1), vabd_s16(x2, x3));
            return vaddlv_u16(vreinterpret_u16_s16(vadd_s16(sums, differences)));
        }
        let [a, b, c, d] = hadamard(axes);
        let absolute = vadd_s16(vadd_s16(vabs_s16(a), vabs_s16(b)), vadd_s16(vabs_s16(c), vabs_s16(d)));
        (vaddlv_u16(vreinterpret_u16_s16(absolute)) + 1) / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_grid_matches_fractional_bounds_and_blends() {
        let plane = [0; 11 * 10];
        for origin in [[0, 0], [1, 1], [3, 2]] {
            let grid = ProbeGrid::new(origin, [11, 10], 8).unwrap();
            for x in -18i16..=18 {
                for y in -14i16..=14 {
                    let v = super::super::Vector { x, y };
                    let rx = origin[0] as i32 + i32::from(x >> 2);
                    let ry = origin[1] as i32 + i32::from(y >> 2);
                    let (fx, fy) = (i32::from(x & 3), i32::from(y & 3));
                    let (hx, hy) = (i32::from(fx != 0), i32::from(fy != 0));
                    for weight in 0..=16 {
                        let p = grid.prediction(&plane, v, weight);
                        if rx < 0 || ry < 0 || rx + 8 + hx > 11 || ry + 8 + hy > 10 {
                            assert!(p.is_none());
                            continue;
                        }
                        let expected = Prediction::new(&plane, 11, (
                            rx as usize, ry as usize, hx as usize, hy as usize * 11,
                            [(4-fx)*(4-fy), fx*(4-fy), (4-fx)*fy, fx*fy],
                        ), weight);
                        let got = p.unwrap();
                        assert_eq!((got.start, got.next_x, got.next_y, got.gains),
                            (expected.start, expected.next_x, expected.next_y, expected.gains));
                    }
                }
            }
        }
        assert!(ProbeGrid::new([0, 0], [7, 8], 8).is_none());
    }

    #[cfg(r347_satd_finish)]
    #[test]
    fn compact_hadamard_finish_matches_scalar_for_signed_residuals() {
        for bits in 0..=u16::MAX {
            let tiles = [255, 127].map(|magnitude| {
                std::array::from_fn(|y| std::array::from_fn(|x| {
                    if bits & (1 << (4 * y + x)) == 0 { magnitude } else { -magnitude }
                }))
            });
            let combined: [[i16; 8]; 4] = std::array::from_fn(|y| std::array::from_fn(|x| {
                tiles[x / 4][y][x % 4] as i16
            }));
            let expected = tiles.map(super::super::satd4_local);
            // SAFETY: both arrays contain all lanes read by the loads.
            unsafe {
                assert_eq!(satd(combined.each_ref().map(|row| vld1_s16(row.as_ptr()))), expected[0]);
                assert_eq!(satd_pair(combined.each_ref().map(|row| vld1q_s16(row.as_ptr()))), expected.iter().sum());
            }
        }
    }

    #[test]
    fn reused_compound_rows_match_each_cutoff_and_reference_change() {
        let stride = 80;
        let first: Vec<u8> = (0..80 * 80).map(|i| (i * 19 + i / 11) as u8).collect();
        let second: Vec<u8> = (0..80 * 80).map(|i| (i * 13 + i / 7) as u8).collect();
        let source = std::array::from_fn(|y| std::array::from_fn(|x| ((x * 19 + y * 71) % 256) as i16));
        let mut cache = CompoundRowCache::new();
        for [a, b] in [[0, 0], [0, 1], [1, 1], [1, 3], [1, 1], [0, 1]] {
            let prep = [(3 + a, 0, 1, stride, [3, 9, 1, 3]),
                        (b, 3, 0, stride, [12, 0, 4, 0])];
            let references = [Prediction::new(&first, stride, prep[0], 7),
                              Prediction::new(&second, stride, prep[1], 9)];
            let exact = bounded_wide::<4, 3, false>(&source, references, u32::MAX).unwrap();
            for cutoff in [0, exact / 2, exact - 1, exact, u32::MAX] {
                let entries = cache.prepare([a as u32, b as u32]);
                assert_eq!(wide_score::<4, 3, false, true>(&source, references, cutoff, Some(entries)),
                           bounded_wide::<4, 3, false>(&source, references, cutoff));
            }
        }
    }

    #[test]
    fn vector_bilinear_scores_match_scalar_at_every_phase_and_cutoff() {
        let mut seed = 7001u32;
        let mut pixel = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        let source = std::array::from_fn(|_| std::array::from_fn(|_| i16::from(pixel())));
        let scalar_source = source.map(|row| row.map(i32::from));
        for count in [4, 8] {
            for step in [1, 2, 4] {
                let stride = count * step + 1;
                let input = [
                    (0..stride * stride).map(|_| pixel()).collect::<Vec<_>>(),
                    (0..stride * stride).map(|_| pixel()).collect::<Vec<_>>(),
                ];
                let refs = input.each_ref().map(Vec::as_slice);
                for fx in 0..4 {
                    for fy in 0..4 {
                        let prepare = |x, y| {
                            (0, 0, usize::from(x != 0), usize::from(y != 0) * stride,
                             [(4 - x) * (4 - y), x * (4 - y), (4 - x) * y, x * y])
                        };
                        let second = if fx == 0 && fy == 0 { prepare(0,0) } else { prepare(fy, 3-fx) };
                        let coordinates = [prepare(fx, fy), second];
                        for weight in [0, 2, 8, 14, 16] {
                            let p = [Prediction::new(refs[0], stride, coordinates[0], weight),
                                     Prediction::new(refs[1], stride, coordinates[1], 16 - weight)];
                            for lists in [1, 2, 3] {
                                let expected = |cutoff| super::super::bounded_grid_satd(
                                    &scalar_source, step, count, cutoff, |dy, dx| {
                                        let at = dy * stride + dx;
                                        let first = if lists & 1 != 0 { i32::from(p[0].sample(at)) } else { 0 };
                                        let second = if lists & 2 != 0 { i32::from(p[1].sample(at)) } else { 0 };
                                        if lists == 3 { (first + second + 128) >> 8 }
                                        else { (first + second + 64) >> 7 }
                                    });
                                let full = expected(u32::MAX).unwrap();
                                let mut squared = 0;
                                for (y, row) in source.iter().enumerate().take(count) {
                                    for (x, &original) in row.iter().enumerate().take(count) {
                                        let at = (y * step + step / 2) * stride + x * step + step / 2;
                                        let predicted = match lists {
                                            1 => probe_sample::<1, false>(p, [at; 2]),
                                            2 => probe_sample::<2, false>(p, [at; 2]),
                                            _ => probe_sample::<3, false>(p, [at; 2]),
                                        }.min(255);
                                        squared += (i32::from(original) - i32::from(predicted)).pow(2) as u32;
                                    }
                                }
                                for limit in [0, squared / 2, squared, squared + 1, u32::MAX] {
                                    assert_eq!(
                                        squared_score(&source, refs, stride, coordinates, weight, lists,
                                                      step, count, limit),
                                        (squared < limit).then_some(squared),
                                    );
                                }
                                for limit in [0, full / 2, full.saturating_sub(1), full, u32::MAX] {
                                    assert_eq!(score(&source, refs, stride, coordinates, weight, lists,
                                                     step, count, limit), expected(limit));
                                    if count == 8 {
                                        macro_rules! wide {
                                            ($lists:literal) => { match step {
                                                1 => bounded_wide::<1, $lists, false>(&source, p, limit),
                                                2 => bounded_wide::<2, $lists, false>(&source, p, limit),
                                                4 => bounded_wide::<4, $lists, false>(&source, p, limit),
                                                _ => unreachable!(),
                                            } };
                                        }
                                        let actual = match lists { 1 => wide!(1), 2 => wide!(2), _ => wide!(3) };
                                        assert_eq!(actual, expected(limit));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compound_cache_multi_slot_and_tail_boundary_match_uncached() {
        let mut seed = 1337u32;
        let mut pixel = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        let source = std::array::from_fn(|_| std::array::from_fn(|_| i16::from(pixel())));
        for step in [1usize, 2, 4] {
            let stride = 8 * step + 1;
            let first: Vec<u8> = (0..stride * stride).map(|_| pixel()).collect();
            let second: Vec<u8> = (0..stride * stride).map(|_| pixel()).collect();
            let mut cache = CompoundRowCache::new();
            let phases = [
                (0usize, 0usize, 0usize, 0usize, [16, 0, 0, 0]),
                (0, 0, 1, 0, [8, 8, 0, 0]),
                (0, 0, 0, stride, [8, 0, 8, 0]),
                (0, 0, 1, stride, [6, 2, 6, 2]),
            ];
            for (i, &pa) in phases.iter().enumerate() {
                for (j, &pb) in phases.iter().enumerate() {
                    let refs = [Prediction::new(&first, stride, pa, 8),
                                Prediction::new(&second, stride, pb, 8)];
                    let keys = [i as u32, ((j as u32) << 16) | (j as u32)];
                    let entries = cache.prepare(keys);
                    let cached = match step {
                        1 => wide_score::<1, 3, false, true>(&source, refs, u32::MAX, Some(entries)),
                        2 => wide_score::<2, 3, false, true>(&source, refs, u32::MAX, Some(entries)),
                        4 => wide_score::<4, 3, false, true>(&source, refs, u32::MAX, Some(entries)),
                        _ => unreachable!(),
                    };
                    let uncached = match step {
                        1 => bounded_wide::<1, 3, false>(&source, refs, u32::MAX),
                        2 => bounded_wide::<2, 3, false>(&source, refs, u32::MAX),
                        4 => bounded_wide::<4, 3, false>(&source, refs, u32::MAX),
                        _ => unreachable!(),
                    };
                    assert_eq!(cached, uncached);
                }
            }
        }
        // Tail boundary where SIMD span exceeds plane length (`grid8_in_bounds == false`).
        let stride = 16usize;
        let tight_a: Vec<u8> = (0..stride * stride).map(|_| pixel()).collect();
        let tight_b: Vec<u8> = (0..stride * stride).map(|_| pixel()).collect();
        let prep = (0usize, 0usize, 0usize, 0usize, [16, 0, 0, 0]);
        let p = [Prediction::new(&tight_a, stride, prep, 8),
                 Prediction::new(&tight_b, stride, prep, 8)];
        assert!(!p[0].grid8_in_bounds::<2>());
        assert_eq!(wide_score_uni::<2, true>(&source, p[0], u32::MAX),
                   wide_score_uni_checked::<2, true>(&source, p[0], u32::MAX));
        assert_eq!(wide_score_bi::<2, true, false>(&source, p, u32::MAX, None),
                   wide_score_bi_checked::<2, true, false>(&source, p, u32::MAX, None));
    }
}
