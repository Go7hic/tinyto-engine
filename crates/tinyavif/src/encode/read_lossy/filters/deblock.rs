//! AV1 §7.14 for intra blocks whose square transform spans the prediction block.

use crate::encode::{EncodedBlock, MIN_BLOCK};

pub(super) fn apply_plane_dir(
    pixels: &mut [[u16; 3]],
    [width, height]: [usize; 2],
    stride: usize,
    depth: u8,
    blocks: &[EncodedBlock],
    plane: usize,
    vertical: bool,
    level: u8,
    sharpness: u8,
) {
    if level == 0 {
        return;
    }
    let block_stride = stride / MIN_BLOCK;
    let block = |x, y| &blocks[(y / MIN_BLOCK) * block_stride + x / MIN_BLOCK];
    let strength = Strength::new(level, sharpness, depth);
    if vertical {
        for y in 0..height.next_multiple_of(4) {
            for x in (MIN_BLOCK..width).step_by(MIN_BLOCK) {
                let right = block(x, y).width;
                if x % right == 0 {
                    let span = right.min(block(x - 1, y).width);
                    strength.edge(pixels, y * stride + x, 1, plane, span);
                }
            }
        }
    } else {
        for y in (MIN_BLOCK..height).step_by(MIN_BLOCK) {
            for x in 0..width.next_multiple_of(4) {
                let bottom = block(x, y).height;
                if y % bottom == 0 {
                    let span = bottom.min(block(x, y - 1).height);
                    strength.edge(pixels, y * stride + x, stride, plane, span);
                }
            }
        }
    }
}

pub(super) fn apply(
    pixels: &mut [[u16; 3]],
    [width, height]: [usize; 2],
    [stride, _]: [usize; 2],
    depth: u8,
    blocks: &[EncodedBlock],
    levels: [u8; 4],
    sharpness: u8,
) {
    for plane in 0..3 {
        for vertical in [true, false] {
            let level = if plane == 0 {
                levels[usize::from(!vertical)]
            } else {
                levels[plane + 1]
            };
            apply_plane_dir(
                pixels,
                [width, height],
                stride,
                depth,
                blocks,
                plane,
                vertical,
                level,
                sharpness,
            );
        }
    }
}

#[derive(Clone, Copy)]
struct Strength {
    limit: i32,
    edge_limit: i32,
    variance: i32,
    flat: i32,
    center: i32,
}

impl Strength {
    fn new(level: u8, sharpness: u8, depth: u8) -> Self {
        let level = i32::from(level);
        let shift = u32::from(sharpness != 0) + u32::from(sharpness > 4);
        let limit = if sharpness == 0 {
            level.max(1)
        } else {
            (level >> shift).clamp(1, 9 - i32::from(sharpness))
        };
        let flat = 1 << (depth - 8);
        Self {
            limit: limit * flat,
            edge_limit: (2 * (level + 2) + limit) * flat,
            variance: (level >> 4) * flat,
            flat,
            center: 128 * flat,
        }
    }

    fn edge(self, pixels: &mut [[u16; 3]], at: usize, step: usize, plane: usize, span: usize) {
        let wide = plane == 0 && span >= 16;
        let near = if plane == 0 { 4 } else { 3 };
        let mut p = [0; 7];
        let mut q = [0; 7];
        for i in 0..near {
            p[i] = i32::from(pixels[at - (i + 1) * step][plane]);
            q[i] = i32::from(pixels[at + i * step][plane]);
        }
        if 2 * (p[0] - q[0]).abs() + (p[1] - q[1]).abs() / 2 > self.edge_limit
            || (1..near).any(|i| (p[i] - p[i - 1]).abs().max((q[i] - q[i - 1]).abs()) > self.limit)
        {
            return;
        }
        if (1..near).all(|i| (p[i] - p[0]).abs().max((q[i] - q[0]).abs()) <= self.flat) {
            let long = wide
                && (4..7).all(|i| {
                    p[i] = i32::from(pixels[at - (i + 1) * step][plane]);
                    q[i] = i32::from(pixels[at + i * step][plane]);
                    (p[i] - p[0]).abs().max((q[i] - q[0]).abs()) <= self.flat
                });
            let (radius, shift, double) = if long {
                (6, 4, 1)
            } else if plane == 0 {
                (3, 3, 0)
            } else {
                (2, 3, 1)
            };
            let sample = |offset: isize| {
                let offset = offset.clamp(-radius - 1, radius);
                if offset < 0 {
                    p[(-offset - 1) as usize]
                } else {
                    q[offset as usize]
                }
            };
            // Slide the unit-weight window. The center taps carry a second weight.
            let mut window: i32 = (-2 * radius..=0).map(sample).sum();
            for i in -radius..radius {
                let center: i32 = (i - double..=i + double).map(sample).sum();
                let sum = window + center;
                let index = at.wrapping_add_signed(i * step as isize);
                pixels[index][plane] = ((sum + (1 << (shift - 1))) >> shift) as u16;
                window += sample(i + radius + 1) - sample(i - radius);
            }
        } else {
            let high_variance = (p[1] - p[0]).abs().max((q[1] - q[0]).abs()) > self.variance;
            let signed = |value: i32| value.clamp(-self.center, self.center - 1);
            let pixel = |value: i32| value.clamp(0, 2 * self.center - 1) as u16;
            let correction = if high_variance {
                signed(p[1] - q[1])
            } else {
                0
            };
            let filter = signed(correction + 3 * (q[0] - p[0]));
            let inner_q = signed(filter + 4) >> 3;
            let inner_p = signed(filter + 3) >> 3;
            pixels[at][plane] = pixel(q[0] - inner_q);
            pixels[at - step][plane] = pixel(p[0] + inner_p);
            if !high_variance {
                let outer = (inner_q + 1) >> 1;
                pixels[at + step][plane] = pixel(q[1] - outer);
                pixels[at - 2 * step][plane] = pixel(p[1] + outer);
            }
        }
    }
}
