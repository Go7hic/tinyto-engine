use super::{
    DC, DOWN_LEFT, DOWN_RIGHT, HORIZONTAL, HORIZONTAL_DOWN, HORIZONTAL_UP, TRUE_MOTION, VERTICAL,
    VERTICAL_LEFT, VERTICAL_RIGHT,
};

fn idct([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    let sum = a + c;
    let diff = a - c;
    let fixed = |v: i32, coefficient| ((i64::from(v) * coefficient) >> 16) as i32;
    let sine = |v| fixed(v, 35468);
    let cosine = |v| v + fixed(v, 20091);
    let odd = sine(b) - cosine(d);
    let even = cosine(b) + sine(d);
    [sum + even, diff + odd, diff - odd, sum - even]
}

pub(super) fn walsh([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    let sum = a + d;
    let diff = a - d;
    [sum + b + c, diff + b - c, sum - b - c, diff - b + c]
}

pub(super) fn inverse(
    input: [i32; 16],
    pass: fn([i32; 4]) -> [i32; 4],
    rounding: i32,
) -> [i32; 16] {
    let mut temp = [0; 16];
    for x in 0..4 {
        for (y, value) in pass([input[x], input[4 + x], input[8 + x], input[12 + x]])
            .into_iter()
            .enumerate()
        {
            temp[y * 4 + x] = value;
        }
    }
    for row in temp.chunks_exact_mut(4) {
        let [a, b, c, d] = *row.first_chunk::<4>().unwrap();
        for (pixel, value) in row.iter_mut().zip(pass([a, b, c, d])) {
            *pixel = (value + rounding) >> 3;
        }
    }
    temp
}

pub(super) fn clip(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

pub(super) struct Plane {
    pub(super) stride: usize,
    pub(super) pixels: Vec<u8>,
}

impl Plane {
    pub(super) fn new(stride: usize, padded_height: usize) -> Option<Self> {
        let len = stride * padded_height;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(len).ok()?;
        pixels.resize(len, 0);
        Some(Self { stride, pixels })
    }

    fn at(&self, x: usize, y: usize) -> i32 {
        i32::from(self.pixels[y * self.stride + x])
    }

    fn top_left(&self, x: usize, y: usize) -> i32 {
        if y == 0 {
            127
        } else if x == 0 {
            129
        } else {
            self.at(x - 1, y - 1)
        }
    }

    pub(super) fn pred_large(&mut self, x: usize, y: usize, side: usize, mode: u8) {
        let mut top = [127; 16];
        let mut left = [129; 16];
        if y > 0 {
            for (i, p) in top[..side].iter_mut().enumerate() {
                *p = self.at(x + i, y - 1);
            }
        }
        if x > 0 {
            for (i, p) in left[..side].iter_mut().enumerate() {
                *p = self.at(x - 1, y + i);
            }
        }
        let count = side * (usize::from(x > 0) + usize::from(y > 0));
        let dc = if count == 0 {
            128
        } else {
            let s = i32::from(y > 0) * top[..side].iter().sum::<i32>()
                + i32::from(x > 0) * left[..side].iter().sum::<i32>();
            (s + count as i32 / 2) / count as i32
        };
        let corner = self.top_left(x, y);
        for (dy, &l) in left[..side].iter().enumerate() {
            let row = (y + dy) * self.stride + x;
            let dst = &mut self.pixels[row..][..side];
            match mode {
                DC => dst.fill(dc as u8),
                TRUE_MOTION => dst
                    .iter_mut()
                    .zip(top)
                    .for_each(|(v, t)| *v = clip(l + t - corner)),
                VERTICAL => dst.iter_mut().zip(top).for_each(|(v, t)| *v = t as u8),
                HORIZONTAL => dst.fill(l as u8),
                _ => unreachable!(),
            }
        }
    }

    pub(super) fn pred_small(&mut self, x: usize, y: usize, mode: u8) {
        let mb_top = y / 16 * 16;
        let mut top = [127; 8];
        if y > 0 {
            for (dx, p) in top[..4].iter_mut().enumerate() {
                *p = self.at(x + dx, y - 1);
            }
            // The subblock at the right of each macroblock needs lookahead
            // from the previous macroblock row, even when it is below row 0.
            for (dx, p) in top[4..].iter_mut().enumerate() {
                *p = if x % 16 != 12 {
                    self.at(x + 4 + dx, y - 1)
                } else if mb_top > 0 {
                    self.at((x + 4 + dx).min(self.stride - 1), mb_top - 1)
                } else {
                    127
                };
            }
        }
        let left = if x == 0 {
            [129; 4]
        } else {
            std::array::from_fn(|i| self.at(x - 1, y + i))
        };
        let corner = self.top_left(x, y);
        let dc = (top[..4].iter().sum::<i32>() + left.iter().sum::<i32>() + 4) >> 3;
        // A signed index along the boundary walks left downwards or top rightwards.
        let edge = |i: isize| match i {
            0 => corner,
            1.. => top[(i - 1) as usize],
            _ => left[(-i - 1) as usize],
        };
        let smooth = |i| avg3(edge(i - 1), edge(i), edge(i + 1));
        let at_top = |i: usize| top[i.min(7)];
        let at_left = |i: usize| left[i.min(3)];
        for j in 0..4 {
            for i in 0..4 {
                let a = i as isize;
                let b = j as isize;
                let p = match mode {
                    DC => dc,
                    TRUE_MOTION => left[j] + top[i] - corner,
                    VERTICAL => smooth(a + 1),
                    HORIZONTAL => avg3(edge(-b), left[j], at_left(j + 1)),
                    DOWN_LEFT => avg3(at_top(i + j), at_top(i + j + 1), at_top(i + j + 2)),
                    DOWN_RIGHT => smooth(a - b),
                    VERTICAL_RIGHT => vertical_right(a, b, &edge),
                    VERTICAL_LEFT => {
                        let k = i + j / 2;
                        if i == 3 && j >= 2 {
                            let k = 4 + j;
                            avg3(top[k - 2], top[k - 1], top[k])
                        } else if j % 2 == 0 {
                            avg2(top[k], top[k + 1])
                        } else {
                            avg3(top[k], top[k + 1], top[k + 2])
                        }
                    }
                    HORIZONTAL_DOWN => vertical_right(b, a, &|k| edge(-k)),
                    HORIZONTAL_UP => {
                        let k = j + i / 2;
                        if i % 2 == 0 {
                            avg2(at_left(k), at_left(k + 1))
                        } else {
                            avg3(at_left(k), at_left(k + 1), at_left(k + 2))
                        }
                    }
                    _ => unreachable!(),
                };
                self.pixels[(y + j) * self.stride + x + i] = clip(p);
            }
        }
    }

    pub(super) fn add(&mut self, x: usize, y: usize, coeff: [i32; 16]) {
        if coeff == [0; 16] {
            return;
        }
        let residual = inverse(coeff, idct, 4);
        for j in 0..4 {
            let start = (y + j) * self.stride + x;
            for (pixel, delta) in self.pixels[start..][..4]
                .iter_mut()
                .zip(&residual[j * 4..][..4])
            {
                *pixel = clip(i32::from(*pixel) + delta);
            }
        }
    }
}

fn avg2(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

fn avg3(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

fn vertical_right(x: isize, y: isize, edge: &impl Fn(isize) -> i32) -> i32 {
    let offset = 2 * x - y;
    if offset >= 0 && offset % 2 == 0 {
        avg2(edge(offset / 2), edge(offset / 2 + 1))
    } else {
        let k = if offset >= -1 {
            (offset + 1) / 2
        } else {
            offset + 1
        };
        avg3(edge(k - 1), edge(k), edge(k + 1))
    }
}

pub(crate) struct Yuv {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(super) y: Plane,
    pub(super) u: Plane,
    pub(super) v: Plane,
}

impl Yuv {
    pub(crate) fn rgba(&self, alpha: Option<&[u8]>) -> Option<Vec<u8>> {
        let count = self.width * self.height;
        if alpha.is_some_and(|samples| samples.len() != count) {
            return None;
        }
        let chroma_width = self.width.div_ceil(2);
        let chroma_height = self.height.div_ceil(2);
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(4 * count).ok()?;
        for y in 0..self.height {
            let (cy, near_y) = chroma_position(y, chroma_height);
            for x in 0..self.width {
                let (cx, near_x) = chroma_position(x, chroma_width);
                let interpolate = |plane: &Plane| {
                    (9 * plane.at(cx, cy)
                        + 3 * plane.at(near_x, cy)
                        + 3 * plane.at(cx, near_y)
                        + plane.at(near_x, near_y)
                        + 8)
                        >> 4
                };
                let u = interpolate(&self.u);
                let v = interpolate(&self.v);
                let rgb = rgb(self.y.at(x, y), u, v);
                let a = alpha.map_or(255, |samples| samples[y * self.width + x]);
                pixels.extend([rgb[0], rgb[1], rgb[2], a]);
            }
        }
        Some(pixels)
    }
}

pub(super) fn chroma_position(pixel: usize, extent: usize) -> (usize, usize) {
    let primary = pixel / 2;
    let neighbor = if pixel % 2 == 0 {
        primary.saturating_sub(1)
    } else {
        (primary + 1).min(extent - 1)
    };
    (primary, neighbor)
}

pub(super) fn rgb(y: i32, u: i32, v: i32) -> [u8; 3] {
    let y = mul_hi(y, 19077);
    [
        clip((y + mul_hi(v, 26149) - 14234) >> 6),
        clip((y - mul_hi(u, 6419) - mul_hi(v, 13320) + 8708) >> 6),
        clip((y + mul_hi(u, 33050) - 17685) >> 6),
    ]
}

fn mul_hi(sample: i32, coefficient: i32) -> i32 {
    (sample * coefficient) >> 8
}
