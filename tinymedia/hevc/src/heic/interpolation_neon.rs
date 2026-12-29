use super::Interpolation;
use core::arch::aarch64::*;

#[inline(always)]
pub(super) fn predict<const N: usize>(
    filter: Interpolation, plane: &[u8], stride: usize,
) -> [[i32; N]; N] {
    let mut pixels = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_into(filter, plane, stride, &mut pixels);
    unsafe { pixels.assume_init() }
}

pub(super) fn predict_into<const N: usize>(
    filter: Interpolation, plane: &[u8], stride: usize, pixels: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    let [x, y] = filter.start;
    let [horizontal, vertical] = filter.filters;
    let last_x = x + N + horizontal.len() - 1;
    let last_y = y + N + vertical.len() - 1;
    assert!(last_x <= stride);
    let source = &plane[y * stride + x..(last_y - 1) * stride + last_x];
    let pixels_ptr = pixels.as_mut_ptr().cast::<[i32; N]>();

    // Each group of eight loads only the filter's checked input footprint.
    // Squares for this path are 8, 16, or 32 samples on each side.
    unsafe {
        if horizontal.len() == 1 || vertical.len() == 1 {
            let (step, weights) = if horizontal.len() == 1 { (stride, vertical) } else { (1, horizontal) };
            for dy in 0..N {
                let row = (*pixels_ptr.add(dy)).as_mut_ptr();
                for dx in (0..N).step_by(8) {
                    let samples = source.as_ptr().add(dy * stride + dx);
                    let filtered = filter_bytes(samples, step, weights);
                    vst1q_s32(row.add(dx), vmovl_s16(vget_low_s16(filtered)));
                    vst1q_s32(row.add(dx + 4), vmovl_high_s16(filtered));
                }
            }
            return;
        }

        let mut rows_buf = std::mem::MaybeUninit::<[[i16; N]; 39]>::uninit();
        let rows_ptr = rows_buf.as_mut_ptr().cast::<[i16; N]>();
        let row_count = N + vertical.len() - 1;
        for dy in 0..row_count {
            let row = (*rows_ptr.add(dy)).as_mut_ptr();
            for dx in (0..N).step_by(8) {
                let samples = source.as_ptr().add(dy * stride + dx);
                vst1q_s16(row.add(dx), filter_bytes(samples, 1, horizontal));
            }
        }
        for dy in 0..N {
            let row = (*pixels_ptr.add(dy)).as_mut_ptr();
            if vertical.len() == 8 {
                let w = [
                    vertical[0] as i16, vertical[1] as i16, vertical[2] as i16, vertical[3] as i16,
                    vertical[4] as i16, vertical[5] as i16, vertical[6] as i16, vertical[7] as i16,
                ];
                let p0 = (*rows_ptr.add(dy)).as_ptr();
                let p1 = (*rows_ptr.add(dy + 1)).as_ptr();
                let p2 = (*rows_ptr.add(dy + 2)).as_ptr();
                let p3 = (*rows_ptr.add(dy + 3)).as_ptr();
                let p4 = (*rows_ptr.add(dy + 4)).as_ptr();
                let p5 = (*rows_ptr.add(dy + 5)).as_ptr();
                let p6 = (*rows_ptr.add(dy + 6)).as_ptr();
                let p7 = (*rows_ptr.add(dy + 7)).as_ptr();
                for dx in (0..N).step_by(8) {
                    let s1 = vld1q_s16(p1.add(dx));
                    let s2 = vld1q_s16(p2.add(dx));
                    let s3 = vld1q_s16(p3.add(dx));
                    let s4 = vld1q_s16(p4.add(dx));
                    let s5 = vld1q_s16(p5.add(dx));
                    let s6 = vld1q_s16(p6.add(dx));
                    let (mut low, mut high) = if w[0] != 0 {
                        let s0 = vld1q_s16(p0.add(dx));
                        (
                            vmlal_n_s16(vmull_n_s16(vget_low_s16(s0), w[0]), vget_low_s16(s1), w[1]),
                            vmlal_high_n_s16(vmull_high_n_s16(s0, w[0]), s1, w[1]),
                        )
                    } else {
                        (vmull_n_s16(vget_low_s16(s1), w[1]), vmull_high_n_s16(s1, w[1]))
                    };
                    low = vmlal_n_s16(low, vget_low_s16(s2), w[2]);
                    high = vmlal_high_n_s16(high, s2, w[2]);
                    low = vmlal_n_s16(low, vget_low_s16(s3), w[3]);
                    high = vmlal_high_n_s16(high, s3, w[3]);
                    low = vmlal_n_s16(low, vget_low_s16(s4), w[4]);
                    high = vmlal_high_n_s16(high, s4, w[4]);
                    low = vmlal_n_s16(low, vget_low_s16(s5), w[5]);
                    high = vmlal_high_n_s16(high, s5, w[5]);
                    low = vmlal_n_s16(low, vget_low_s16(s6), w[6]);
                    high = vmlal_high_n_s16(high, s6, w[6]);
                    if w[7] != 0 {
                        let s7 = vld1q_s16(p7.add(dx));
                        low = vmlal_n_s16(low, vget_low_s16(s7), w[7]);
                        high = vmlal_high_n_s16(high, s7, w[7]);
                    }
                    vst1q_s32(row.add(dx), vshrq_n_s32::<6>(low));
                    vst1q_s32(row.add(dx + 4), vshrq_n_s32::<6>(high));
                }
            } else if vertical.len() == 4 {
                let w = [vertical[0] as i16, vertical[1] as i16, vertical[2] as i16, vertical[3] as i16];
                let p0 = (*rows_ptr.add(dy)).as_ptr();
                let p1 = (*rows_ptr.add(dy + 1)).as_ptr();
                let p2 = (*rows_ptr.add(dy + 2)).as_ptr();
                let p3 = (*rows_ptr.add(dy + 3)).as_ptr();
                for dx in (0..N).step_by(8) {
                    let s0 = vld1q_s16(p0.add(dx));
                    let s1 = vld1q_s16(p1.add(dx));
                    let s2 = vld1q_s16(p2.add(dx));
                    let s3 = vld1q_s16(p3.add(dx));
                    let low = vmlal_n_s16(
                        vmlal_n_s16(
                            vmlal_n_s16(vmull_n_s16(vget_low_s16(s0), w[0]), vget_low_s16(s1), w[1]),
                            vget_low_s16(s2), w[2],
                        ),
                        vget_low_s16(s3), w[3],
                    );
                    let high = vmlal_high_n_s16(
                        vmlal_high_n_s16(
                            vmlal_high_n_s16(vmull_high_n_s16(s0, w[0]), s1, w[1]),
                            s2, w[2],
                        ),
                        s3, w[3],
                    );
                    vst1q_s32(row.add(dx), vshrq_n_s32::<6>(low));
                    vst1q_s32(row.add(dx + 4), vshrq_n_s32::<6>(high));
                }
            } else {
                for dx in (0..N).step_by(8) {
                    let first = vld1q_s16((*rows_ptr.add(dy)).as_ptr().add(dx));
                    let w0 = vertical[0] as i16;
                    let mut low = vmull_n_s16(vget_low_s16(first), w0);
                    let mut high = vmull_high_n_s16(first, w0);
                    for (k, &weight) in vertical[1..].iter().enumerate() {
                        let samples = vld1q_s16((*rows_ptr.add(dy + 1 + k)).as_ptr().add(dx));
                        low = vmlal_n_s16(low, vget_low_s16(samples), weight as i16);
                        high = vmlal_high_n_s16(high, samples, weight as i16);
                    }
                    vst1q_s32(row.add(dx), vshrq_n_s32::<6>(low));
                    vst1q_s32(row.add(dx + 4), vshrq_n_s32::<6>(high));
                }
            }
        }
    }
}

// The largest absolute tap sum is 112. Thus every partial sum for
// a byte input is within ±28,560 and fits in a signed 16-bit lane.
#[inline(always)]
unsafe fn filter_bytes(samples: *const u8, step: usize, weights: &[i32]) -> int16x8_t {
    unsafe {
        match weights.len() {
            1 => {
                let words = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples)));
                if weights[0] == 64 {
                    vshlq_n_s16::<6>(words)
                } else {
                    vmulq_n_s16(words, weights[0] as i16)
                }
            }
            4 => {
                let s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples)));
                let s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(step))));
                let s2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(2 * step))));
                let s3 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(3 * step))));
                let r = vmulq_n_s16(s0, weights[0] as i16);
                let r = vmlaq_n_s16(r, s1, weights[1] as i16);
                let r = vmlaq_n_s16(r, s2, weights[2] as i16);
                vmlaq_n_s16(r, s3, weights[3] as i16)
            }
            8 => {
                let s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(step))));
                let mut r = if weights[0] != 0 {
                    let s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples)));
                    vmlaq_n_s16(vmulq_n_s16(s0, weights[0] as i16), s1, weights[1] as i16)
                } else {
                    vmulq_n_s16(s1, weights[1] as i16)
                };
                r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(2 * step)))), weights[2] as i16);
                r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(3 * step)))), weights[3] as i16);
                r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(4 * step)))), weights[4] as i16);
                r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(5 * step)))), weights[5] as i16);
                r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(6 * step)))), weights[6] as i16);
                if weights[7] != 0 {
                    r = vmlaq_n_s16(r, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add(7 * step)))), weights[7] as i16);
                }
                r
            }
            _ => {
                let first = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples)));
                let mut result = vmulq_n_s16(first, weights[0] as i16);
                for (index, &weight) in weights[1..].iter().enumerate() {
                    let words = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.add((index + 1) * step))));
                    result = vmlaq_n_s16(result, words, weight as i16);
                }
                result
            }
        }
    }
}

#[cfg(r331_sparse_interp)]
#[inline(always)]
pub(super) fn sparse_enabled() -> bool {
    crate::preset::hot_tuning().sparse_interp_enabled()
}

#[cfg(r331_sparse_interp)]
pub(super) fn predict_sparse<const N: usize>(
    filter: Interpolation, plane: &[u8], stride: usize, step: usize,
    mut accept: impl FnMut(usize, &[i32; N]) -> bool,
) -> Option<[[i32; N]; N]> {
    assert!(matches!(N, 4 | 8));
    let [x, y] = filter.start.map(|position| position + step / 2);
    let [horizontal, vertical] = filter.filters;
    let span = (N - 1) * step + horizontal.len();
    assert!(span <= 32);
    let wide = span > 16;
    let load_width = if wide { 32 } else { 16 };
    let indices: [u8; 8] = std::array::from_fn(|i| (i * step) as u8);
    // Each sampled span is checked against the plane. When a full vector
    // would pass the allocation, the remaining bytes are padded locally.
    // The signed horizontal sum fits in i16 for HEVC's eight-bit taps.
    unsafe {
        let indices = vld1_u8(indices.as_ptr());
        let horizontal_row = |dy: usize| {
            let start = (y + dy) * stride + x;
            let padding;
            let source = if let Some(vector) = plane.get(start..start + load_width) {
                vector
            } else {
                let mut bytes = [0; 32];
                bytes[..span].copy_from_slice(&plane[start..start + span]);
                padding = bytes;
                &padding[..load_width]
            };
            if step == 1 {
                return filter_bytes(source.as_ptr(), 1, horizontal);
            }
            let left = vld1q_u8(source.as_ptr());
            let right = if wide { vld1q_u8(source.as_ptr().add(16)) } else { left };
            let gather = |tap: usize| {
                let selected = vadd_u8(indices, vdup_n_u8(tap as u8));
                let bytes = if wide {
                    vqtbl2_u8(uint8x16x2_t(left, right), selected)
                } else {
                    vqtbl1_u8(left, selected)
                };
                vreinterpretq_s16_u16(vmovl_u8(bytes))
            };
            if horizontal.len() == 1 {
                let samples = gather(0);
                return if horizontal[0] == 64 {
                    vshlq_n_s16::<6>(samples)
                } else {
                    vmulq_n_s16(samples, horizontal[0] as i16)
                };
            }
            let mut filtered = vmulq_n_s16(gather(0), horizontal[0] as i16);
            for (tap, &weight) in horizontal[1..].iter().enumerate() {
                filtered = vmlaq_n_s16(filtered, gather(tap + 1), weight as i16);
            }
            filtered
        };
        let mut result = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let res_ptr = result.as_mut_ptr().cast::<[i32; N]>();
        let mut rows = std::mem::MaybeUninit::<[int16x8_t; 39]>::uninit();
        let rows_ptr = rows.as_mut_ptr().cast::<int16x8_t>();
        let mut computed = 0;
        for dy in 0..N {
            let offset = dy * step;
            let row = (*res_ptr.add(dy)).as_mut_ptr();
            if vertical.len() == 1 {
                let pixels = horizontal_row(offset);
                vst1q_s32(row, vmovl_s16(vget_low_s16(pixels)));
                if N == 8 {
                    vst1q_s32(row.add(4), vmovl_high_s16(pixels));
                }
            } else {
                let end = offset + vertical.len();
                let start = computed.max(offset);
                for at in start..end {
                    rows_ptr.add(at).write(horizontal_row(at));
                }
                computed = end;
                let first = *rows_ptr.add(offset);
                let w0 = vertical[0] as i16;
                let mut low = vmull_n_s16(vget_low_s16(first), w0);
                let mut high = if N == 8 { vmull_high_n_s16(first, w0) } else { vdupq_n_s32(0) };
                for (k, &weight) in vertical[1..].iter().enumerate() {
                    let samples = *rows_ptr.add(offset + 1 + k);
                    low = vmlal_n_s16(low, vget_low_s16(samples), weight as i16);
                    if N == 8 {
                        high = vmlal_high_n_s16(high, samples, weight as i16);
                    }
                }
                vst1q_s32(row, vshrq_n_s32::<6>(low));
                if N == 8 {
                    vst1q_s32(row.add(4), vshrq_n_s32::<6>(high));
                }
            }
            if !accept(dy, &*res_ptr.add(dy)) {
                return None;
            }
        }
        Some(result.assume_init())
    }
}

#[cfg(all(test, r331_sparse_interp))]
#[test]
fn sparse_prediction_matches_dense_phases_and_stop_rows() {
    use super::Vector;

    fn check<const N: usize, const SIDE: usize>(step: usize) {
        let size = [59, 63];
        let plane: Vec<u8> = (0..size[0] * size[1])
            .map(|i| [0, 255, ((i * 17 + i / 7 * 61) & 255) as u8][i % 3]).collect();
        for chroma in [false, true] {
            let phases = if chroma { 8 } else { 4 };
            for dy in -phases..phases {
                for dx in -phases..phases {
                    for origin in [[7, 9], [size[0] - SIDE - 4, size[1] - SIDE - 4]] {
                        let Some(filter) =
                            Interpolation::new(origin, SIDE, size, Vector { x: dx, y: dy }, chroma)
                        else { continue; };
                        let dense = filter.predict_internal::<SIDE>(&plane, size[0]);
                        let expected = std::array::from_fn(|y| std::array::from_fn(|x| {
                            dense[y * step + step / 2][x * step + step / 2]
                        }));
                        assert_eq!(predict_sparse::<N>(filter, &plane, size[0], step, |_, _| true), Some(expected));
                        let mut visited = 0;
                        let stopped = predict_sparse::<N>(filter, &plane, size[0], step, |y, row| {
                            assert_eq!(*row, expected[y]);
                            visited += 1;
                            y < 1
                        });
                        assert!(stopped.is_none());
                        assert_eq!(visited, 2);
                    }
                }
            }
        }
    }
    check::<4, 4>(1);
    check::<8, 8>(1);
    check::<4, 8>(2);
    check::<4, 16>(4);
    check::<4, 32>(8);
    check::<8, 16>(2);
}

#[cfg(r326_luma_cache)]
pub(super) fn filter_horizontal_plane(input: &[u8], stride: usize, taps: &[i32; 8]) -> Box<[i16]> {
    let mut output = vec![0; input.len()].into_boxed_slice();
    let width = stride.saturating_sub(taps.len() - 1);
    let bulk = width / 8 * 8;
    for (source, target) in input.chunks_exact(stride).zip(output.chunks_exact_mut(stride)) {
        for x in (0..bulk).step_by(8) {
            // Each vector's final tap is inside the checked row width.
            unsafe {
                let filtered = filter_bytes(source.as_ptr().add(x), 1, taps);
                vst1q_s16(target.as_mut_ptr().add(x), filtered);
            }
        }
        for x in bulk..width {
            target[x] = source[x..x + taps.len()].iter().zip(taps)
                .map(|(&sample, &tap)| i32::from(sample) * tap).sum::<i32>() as i16;
        }
    }
    output
}

#[cfg(r326_luma_cache)]
pub(super) fn predict_with_horizontal<const N: usize>(
    filter: Interpolation, plane: &[i16], stride: usize,
) -> [[i32; N]; N] {
    let [x, y] = filter.start;
    let vertical = filter.filters[1];
    let last_y = y + N + vertical.len() - 1;
    assert!(x + N <= stride - (filter.filters[0].len() - 1));
    let source = &plane[y * stride + x..(last_y - 1) * stride + x + N];
    let mut pixels = [[0; N]; N];
    for (dy, row) in pixels.iter_mut().enumerate() {
        for dx in (0..N).step_by(8) {
            // N is an 8-, 16-, or 32-sample block. The cached rows contain
            // the signed horizontal sums, with six fractional bits intact.
            unsafe {
                let at = source.as_ptr().add(dy * stride + dx);
                let (low, high) = if vertical.len() == 1 {
                    let samples = vld1q_s16(at);
                    (vmovl_s16(vget_low_s16(samples)), vmovl_high_s16(samples))
                } else {
                    let (mut low, mut high) = (vdupq_n_s32(0), vdupq_n_s32(0));
                    for (tap, &weight) in vertical.iter().enumerate() {
                        let samples = vld1q_s16(at.add(tap * stride));
                        low = vmlal_n_s16(low, vget_low_s16(samples), weight as i16);
                        high = vmlal_high_n_s16(high, samples, weight as i16);
                    }
                    (vshrq_n_s32::<6>(low), vshrq_n_s32::<6>(high))
                };
                vst1q_s32(row.as_mut_ptr().add(dx), low);
                vst1q_s32(row.as_mut_ptr().add(dx + 4), high);
            }
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::super::{Interpolation, Vector};

    #[test]
    fn signed_lane_interpolation_agrees_for_every_luma_and_chroma_phase() {
        let dimensions = [80, 64];
        let mut state = 0x970592Bu32;
        let data = (0..dimensions[0] * dimensions[1])
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                match i % 5 { 0 => 0, 1 => 255, _ => state as u8 }
            })
            .collect::<Vec<_>>();
        for chroma in [false, true] {
            let phases = if chroma { 8 } else { 4 };
            for dy in 0..phases {
                for dx in 0..phases {
                    let vector = Vector { x: dx - phases, y: dy + phases };
                    let compare = |side| {
                        Interpolation::new([16, 19], side, dimensions, vector, chroma).unwrap()
                    };
                    macro_rules! check {
                        ($side:literal) => {{
                            let filter = compare($side);
                            assert_eq!(
                                filter.predict_internal::<$side>(&data, dimensions[0]),
                                filter.predict_internal_scalar::<$side>(&data, dimensions[0]),
                                "{chroma} [{dx}, {dy}] side {}", $side,
                            );
                        }};
                    }
                    check!(8);
                    check!(16);
                    check!(32);
                }
            }
        }
    }
}
