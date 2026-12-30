//! HEVC intra sample prediction and most-probable mode derivation.

const ANGLES: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

pub(super) fn strong_intra_smoothing() -> bool {
    cfg!(r172_strong_intra) && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R172_STRONG_SMOOTH").as_deref() == Ok("1")
    })
}

fn linear_edges(left: &[i32; 65], top: &[i32; 65], depth: u8) -> Option<[[i32; 65]; 2]> {
    let threshold = 1 << (depth - 5);
    let flat = |edge: &[i32; 65]| (edge[0] + edge[64] - 2 * edge[32]).abs() < threshold;
    (flat(left) && flat(top)).then(|| {
        [left, top].map(|edge| {
            let [first, last] = [edge[0], edge[64]];
            std::array::from_fn(|i| (64 * first + i as i32 * (last - first) + 32) >> 6)
        })
    })
}

pub(super) struct References {
    left: [i32; 65],
    top: [i32; 65],
    smoothed_left: [i32; 65],
    smoothed_top: [i32; 65],
    side: usize,
    dc: i32,
}

impl References {
    pub fn new(side: usize, depth: u8, get: impl FnMut(isize, isize) -> Option<i32>) -> Self {
        Self::new_with_smoothing(side, depth, strong_intra_smoothing(), get)
    }

    pub fn new_with_smoothing(
        side: usize,
        depth: u8,
        strong_smooth: bool,
        mut get: impl FnMut(isize, isize) -> Option<i32>,
    ) -> Self {
        let end = side * 2;
        let mut left = [0; 65];
        let mut top = [0; 65];
        // Walk the boundary in substitution order. Negative entries mark
        // the leading gap before the first reconstructed sample.
        let mut value = -1;
        for i in (1..=end).rev() {
            value = get(-1, i as isize - 1).unwrap_or(value);
            left[i] = value;
        }
        value = get(-1, -1).unwrap_or(value);
        left[0] = value;
        top[0] = value;
        for (i, sample) in top[1..=end].iter_mut().enumerate() {
            value = get(i as isize, -1).unwrap_or(value);
            *sample = value;
        }
        if left[end] < 0 {
            let first = left[..=end]
                .iter()
                .rev()
                .chain(&top[1..=end])
                .find(|&&sample| sample >= 0)
                .copied()
                .unwrap_or(1 << (depth - 1));
            for sample in left[..=end]
                .iter_mut()
                .rev()
                .take_while(|sample| **sample < 0)
            {
                *sample = first;
            }
            for sample in top[..=end].iter_mut().take_while(|sample| **sample < 0) {
                *sample = first;
            }
        }
        let dc = (left[1..=side].iter().chain(&top[1..=side]).sum::<i32>() + side as i32)
            / (2 * side as i32);
        let mut smoothed_left = left;
        let mut smoothed_top = top;
        if let Some([l, t]) = (side == 32 && strong_smooth)
            .then(|| linear_edges(&left, &top, depth))
            .flatten()
        {
            smoothed_left = l;
            smoothed_top = t;
        } else if side > 4 {
            let corner = (left[1] + 2 * left[0] + top[1] + 2) >> 2;
            smoothed_left[0] = corner;
            smoothed_top[0] = corner;
            for i in 1..end {
                smoothed_left[i] = (left[i - 1] + 2 * left[i] + left[i + 1] + 2) >> 2;
                smoothed_top[i] = (top[i - 1] + 2 * top[i] + top[i + 1] + 2) >> 2;
            }
        }
        Self {
            left,
            top,
            smoothed_left,
            smoothed_top,
            side,
            dc,
        }
    }

    pub fn is_constant(&self) -> bool {
        let value = self.top[0];
        self.top[1..=2 * self.side].iter().all(|&x| x == value)
            && self.left[1..=2 * self.side].iter().all(|&x| x == value)
    }

    pub fn prediction(&self, mode: u8, luma: bool, depth: u8) -> Prediction<'_> {
        let n = self.side;
        let threshold = match n {
            4 => u8::MAX,
            8 => 7,
            16 => 1,
            _ => 0,
        };
        let (left, top) =
            if luma && mode != 1 && mode.abs_diff(10).min(mode.abs_diff(26)) > threshold {
                (&self.smoothed_left, &self.smoothed_top)
            } else {
                (&self.left, &self.top)
            };
        let vertical = mode >= 18;
        let (main, side) = if vertical { (top, left) } else { (left, top) };
        let angle = if mode > 1 {
            ANGLES[usize::from(mode - 2)]
        } else {
            0
        };
        // A nonnegative angle reads the existing edge directly. Negative
        // angles need samples projected from the perpendicular edge.
        let mut extended = [0; 65];
        if angle < 0 {
            let inverse = (8192 + (-angle / 2)) / -angle;
            extended[n..=2 * n].copy_from_slice(&main[..=n]);
            for index in 1..(n * angle.unsigned_abs() as usize).div_ceil(32) {
                let position = ((index as i32 * inverse + 128) >> 8) as usize;
                extended[n - index] = side[position.min(2 * n)];
            }
        }
        Prediction {
            left,
            top,
            main,
            extended,
            n,
            vertical,
            angle,
            mode,
            dc: self.dc,
            filter: luma && n < 32,
            max: (1 << depth) - 1,
        }
    }
}

#[cfg(test)]
#[test]
fn linear_edges_obey_the_bit_depth_threshold() {
    let mut left = [32; 65];
    let mut top = [32; 65];
    left[32] = 50;
    left[64] = 64;
    top[32] = 51;
    top[64] = 64;
    let [a, b] = linear_edges(&left, &top, 8).unwrap();
    assert_eq!(a, b);
    assert_eq!([a[0], a[1], a[32], a[64]], [32, 33, 48, 64]);
    top[32] = 52;
    assert!(linear_edges(&left, &top, 8).is_none());
    assert!(linear_edges(&left, &top, 10).is_some());
}

pub(super) struct Prediction<'a> {
    left: &'a [i32; 65],
    top: &'a [i32; 65],
    main: &'a [i32; 65],
    extended: [i32; 65],
    n: usize,
    vertical: bool,
    angle: i32,
    mode: u8,
    dc: i32,
    filter: bool,
    max: i32,
}

impl Prediction<'_> {
    #[inline]
    fn angular_edge(&self) -> (&[i32; 65], i32) {
        if self.angle < 0 {
            (&self.extended, self.n as i32 + 1)
        } else {
            (self.main, 1)
        }
    }

    /// Fill a 4 × 4 prediction on the grid used for subsampled SATD.
    pub fn subsampled(&self, x: usize, y: usize) -> [[i32; 4]; 4] {
        match self.mode {
            0 => {
                let n = self.n as i32;
                let shift = self.n.ilog2() + 1;
                let right = self.top[self.n + 1];
                let bottom = self.left[self.n + 1];
                let top_x = [
                    self.top[x + 1],
                    self.top[x + 3],
                    self.top[x + 5],
                    self.top[x + 7],
                ];
                let x_plus_1 = [
                    x as i32 + 1,
                    x as i32 + 3,
                    x as i32 + 5,
                    x as i32 + 7,
                ];
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                unsafe {
                    use std::arch::aarch64::*;
                    let vtop = vld1q_s32(top_x.as_ptr());
                    let vx1 = vld1q_s32(x_plus_1.as_ptr());
                    let vshift = vdupq_n_s32(-(shift as i32));
                    let mut out = [[0i32; 4]; 4];
                    for row in 0..4 {
                        let py = y + 2 * row;
                        let left = self.left[py + 1];
                        let base = n * left + (py as i32 + 1) * bottom + n;
                        let dx = right - left;
                        let tw = n - 1 - py as i32;
                        let acc = vmlaq_n_s32(vmlaq_n_s32(vdupq_n_s32(base), vx1, dx), vtop, tw);
                        vst1q_s32(out[row].as_mut_ptr(), vshlq_s32(acc, vshift));
                    }
                    return out;
                }
                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                {
                    std::array::from_fn(|row| {
                        let py = y + 2 * row;
                        let left = self.left[py + 1];
                        let base = n * left + (py as i32 + 1) * bottom + n;
                        let dx = right - left;
                        let tw = n - 1 - py as i32;
                        std::array::from_fn(|col| (base + x_plus_1[col] * dx + tw * top_x[col]) >> shift)
                    })
                }
            }
            1 => {
                let mut out = [[self.dc; 4]; 4];
                if self.filter {
                    if y == 0 {
                        for col in 0..4 {
                            let px = x + 2 * col;
                            out[0][col] = if px == 0 {
                                (self.left[1] + 2 * self.dc + self.top[1] + 2) >> 2
                            } else {
                                (self.top[px + 1] + 3 * self.dc + 2) >> 2
                            };
                        }
                    }
                    if x == 0 {
                        for row in usize::from(y == 0)..4 {
                            let py = y + 2 * row;
                            out[row][0] = (self.left[py + 1] + 3 * self.dc + 2) >> 2;
                        }
                    }
                }
                out
            }
            10 | 26 => std::array::from_fn(|row| {
                std::array::from_fn(|col| self.sample(x + 2 * col, y + 2 * row))
            }),
            _ => {
                let (along, across) = if self.vertical { (x, y) } else { (y, x) };
                let (edge, origin) = self.angular_edge();
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                unsafe {
                    use std::arch::aarch64::*;
                    let v16 = vdupq_n_s32(16);
                    let mut rows = [vdupq_n_s32(0); 4];
                    for line in 0..4 {
                        let offset = ((across + 2 * line) as i32 + 1) * self.angle;
                        let index = (origin + along as i32 + (offset >> 5)) as usize;
                        let fraction = offset & 31;
                        if index + 8 <= edge.len() {
                            let pair = vld2q_s32(edge.as_ptr().add(index));
                            rows[line] = if fraction == 0 {
                                pair.0
                            } else {
                                let acc = vmlaq_n_s32(
                                    vmlaq_n_s32(v16, pair.0, 32 - fraction),
                                    pair.1,
                                    fraction,
                                );
                                vshrq_n_s32::<5>(acc)
                            };
                        } else {
                            let mut tmp = [0i32; 4];
                            for sample in 0..4 {
                                let idx = index + sample * 2;
                                let a = edge[idx];
                                tmp[sample] = if fraction == 0 {
                                    a
                                } else {
                                    ((32 - fraction) * a + fraction * edge[idx + 1] + 16) >> 5
                                };
                            }
                            rows[line] = vld1q_s32(tmp.as_ptr());
                        }
                    }
                    let mut out = [[0i32; 4]; 4];
                    if self.vertical {
                        for row in 0..4 {
                            vst1q_s32(out[row].as_mut_ptr(), rows[row]);
                        }
                    } else {
                        let t0 = vtrnq_s32(rows[0], rows[1]);
                        let t1 = vtrnq_s32(rows[2], rows[3]);
                        vst1q_s32(out[0].as_mut_ptr(), vcombine_s32(vget_low_s32(t0.0), vget_low_s32(t1.0)));
                        vst1q_s32(out[1].as_mut_ptr(), vcombine_s32(vget_low_s32(t0.1), vget_low_s32(t1.1)));
                        vst1q_s32(out[2].as_mut_ptr(), vcombine_s32(vget_high_s32(t0.0), vget_high_s32(t1.0)));
                        vst1q_s32(out[3].as_mut_ptr(), vcombine_s32(vget_high_s32(t0.1), vget_high_s32(t1.1)));
                    }
                    return out;
                }
                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                {
                    let lines: [[i32; 4]; 4] = std::array::from_fn(|line| {
                        let offset = ((across + 2 * line) as i32 + 1) * self.angle;
                        let index = (origin + along as i32 + (offset >> 5)) as usize;
                        let fraction = offset & 31;
                        std::array::from_fn(|sample| {
                            let index = index + sample * 2;
                            let a = edge[index];
                            if fraction == 0 {
                                a
                            } else {
                                ((32 - fraction) * a + fraction * edge[index + 1] + 16) >> 5
                            }
                        })
                    });
                    if self.vertical {
                        lines
                    } else {
                        std::array::from_fn(|row| std::array::from_fn(|col| lines[col][row]))
                    }
                }
            }
        }
    }

    /// Generate the full predictor once the search selects this mode.
    pub fn block<const N: usize>(&self) -> [[i32; N]; N] {
        debug_assert_eq!(N, self.n);
        match self.mode {
            0 => {
                let n = N as i32;
                let shift = N.ilog2() + 1;
                let right = self.top[N + 1];
                let bottom = self.left[N + 1];
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                if N.is_multiple_of(4) {
                    use std::arch::aarch64::*;
                    let mut out = [[0i32; N]; N];
                    unsafe {
                        let vshift = vdupq_n_s32(-(shift as i32));
                        let ramp_init: [i32; 4] = [1, 2, 3, 4];
                        let vramp0 = vld1q_s32(ramp_init.as_ptr());
                        let vstep4 = vdupq_n_s32(4);
                        for y in 0..N {
                            let left = self.left[y + 1];
                            let vbase = vdupq_n_s32(n * left + (y as i32 + 1) * bottom + n);
                            let dx = right - left;
                            let top_weight = n - 1 - y as i32;
                            let mut vx = vramp0;
                            let mut x = 0usize;
                            while x < N {
                                let vtop = vld1q_s32(self.top.as_ptr().add(x + 1));
                                let acc = vmlaq_n_s32(vmlaq_n_s32(vbase, vx, dx), vtop, top_weight);
                                vst1q_s32(out[y].as_mut_ptr().add(x), vshlq_s32(acc, vshift));
                                vx = vaddq_s32(vx, vstep4);
                                x += 4;
                            }
                        }
                    }
                    return out;
                }
                std::array::from_fn(|y| {
                    let left = self.left[y + 1];
                    let base = n * left + (y as i32 + 1) * bottom + n;
                    let dx = right - left;
                    let top_weight = n - 1 - y as i32;
                    std::array::from_fn(|x| {
                        (base + (x as i32 + 1) * dx + top_weight * self.top[x + 1]) >> shift
                    })
                })
            }
            1 => {
                let mut block = [[self.dc; N]; N];
                if self.filter {
                    for (x, sample) in block[0].iter_mut().enumerate().skip(1) {
                        *sample = (self.top[x + 1] + 3 * self.dc + 2) >> 2;
                    }
                    for (y, row) in block.iter_mut().enumerate().skip(1) {
                        row[0] = (self.left[y + 1] + 3 * self.dc + 2) >> 2;
                    }
                    block[0][0] = (self.left[1] + 2 * self.dc + self.top[1] + 2) >> 2;
                }
                block
            }
            _ => {
                // Rows for vertical modes, columns for horizontal modes. The fractional
                // phase and base index are constant along each line.
                let (edge, origin) = self.angular_edge();
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                let mut lines: [[i32; N]; N] = if N.is_multiple_of(4) {
                    use std::arch::aarch64::*;
                    let mut buf = [[0i32; N]; N];
                    unsafe {
                        let v16 = vdupq_n_s32(16);
                        for line in 0..N {
                            let offset = (line as i32 + 1) * self.angle;
                            let base = (origin + (offset >> 5)) as usize;
                            let fraction = offset & 31;
                            if fraction == 0 {
                                buf[line].copy_from_slice(&edge[base..base + N]);
                            } else {
                                let mut i = 0usize;
                                while i < N {
                                    let va = vld1q_s32(edge.as_ptr().add(base + i));
                                    let vb = vld1q_s32(edge.as_ptr().add(base + i + 1));
                                    let diff = vsubq_s32(vb, va);
                                    let interp = vaddq_s32(
                                        va,
                                        vshrq_n_s32::<5>(vmlaq_n_s32(v16, diff, fraction)),
                                    );
                                    vst1q_s32(buf[line].as_mut_ptr().add(i), interp);
                                    i += 4;
                                }
                            }
                        }
                    }
                    buf
                } else {
                    std::array::from_fn(|line| {
                        let offset = (line as i32 + 1) * self.angle;
                        let base = (origin + (offset >> 5)) as usize;
                        let fraction = offset & 31;
                        let a: &[i32; N] = edge[base..base + N].try_into().unwrap();
                        if fraction == 0 {
                            *a
                        } else {
                            let b: &[i32; N] = edge[base + 1..base + N + 1].try_into().unwrap();
                            std::array::from_fn(|i| a[i] + ((fraction * (b[i] - a[i]) + 16) >> 5))
                        }
                    })
                };
                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                let mut lines: [[i32; N]; N] = std::array::from_fn(|line| {
                    let offset = (line as i32 + 1) * self.angle;
                    let base = (origin + (offset >> 5)) as usize;
                    let fraction = offset & 31;
                    let a: &[i32; N] = edge[base..base + N].try_into().unwrap();
                    if fraction == 0 {
                        *a
                    } else {
                        let b: &[i32; N] = edge[base + 1..base + N + 1].try_into().unwrap();
                        std::array::from_fn(|i| a[i] + ((fraction * (b[i] - a[i]) + 16) >> 5))
                    }
                });
                if self.filter && matches!(self.mode, 10 | 26) {
                    let side = if self.vertical { self.left } else { self.top };
                    for (i, line) in lines.iter_mut().enumerate() {
                        line[0] = (line[0] + ((side[i + 1] - side[0]) >> 1)).clamp(0, self.max);
                    }
                }
                if self.vertical {
                    lines
                } else {
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    if N.is_multiple_of(4) {
                        use std::arch::aarch64::*;
                        let mut out = [[0i32; N]; N];
                        unsafe {
                            let mut by = 0usize;
                            while by < N {
                                let mut bx = 0usize;
                                while bx < N {
                                    let r0 = vld1q_s32(lines[bx].as_ptr().add(by));
                                    let r1 = vld1q_s32(lines[bx + 1].as_ptr().add(by));
                                    let r2 = vld1q_s32(lines[bx + 2].as_ptr().add(by));
                                    let r3 = vld1q_s32(lines[bx + 3].as_ptr().add(by));
                                    let t0 = vtrnq_s32(r0, r1);
                                    let t1 = vtrnq_s32(r2, r3);
                                    vst1q_s32(
                                        out[by].as_mut_ptr().add(bx),
                                        vcombine_s32(vget_low_s32(t0.0), vget_low_s32(t1.0)),
                                    );
                                    vst1q_s32(
                                        out[by + 1].as_mut_ptr().add(bx),
                                        vcombine_s32(vget_low_s32(t0.1), vget_low_s32(t1.1)),
                                    );
                                    vst1q_s32(
                                        out[by + 2].as_mut_ptr().add(bx),
                                        vcombine_s32(vget_high_s32(t0.0), vget_high_s32(t1.0)),
                                    );
                                    vst1q_s32(
                                        out[by + 3].as_mut_ptr().add(bx),
                                        vcombine_s32(vget_high_s32(t0.1), vget_high_s32(t1.1)),
                                    );
                                    bx += 4;
                                }
                                by += 4;
                            }
                        }
                        return out;
                    }
                    std::array::from_fn(|y| std::array::from_fn(|x| lines[x][y]))
                }
            }
        }
    }

    pub fn sample(&self, x: usize, y: usize) -> i32 {
        let n = self.n;
        let left = self.left[y + 1];
        let top = self.top[x + 1];
        match self.mode {
            0 => {
                let value = (n - 1 - x) as i32 * left
                    + (x + 1) as i32 * self.top[n + 1]
                    + (n - 1 - y) as i32 * top
                    + (y + 1) as i32 * self.left[n + 1];
                (value + n as i32) >> (n.ilog2() + 1)
            }
            1 if self.filter && x == 0 && y == 0 => (left + 2 * self.dc + top + 2) >> 2,
            1 if self.filter && x == 0 => (left + 3 * self.dc + 2) >> 2,
            1 if self.filter && y == 0 => (top + 3 * self.dc + 2) >> 2,
            1 => self.dc,
            26 if self.filter && x == 0 => (top + ((left - self.left[0]) >> 1)).clamp(0, self.max),
            10 if self.filter && y == 0 => (left + ((top - self.top[0]) >> 1)).clamp(0, self.max),
            _ => {
                let (along, across) = if self.vertical { (x, y) } else { (y, x) };
                let offset = (across as i32 + 1) * self.angle;
                let (edge, origin) = self.angular_edge();
                let index = (origin + along as i32 + (offset >> 5)) as usize;
                let fraction = offset & 31;
                let a = edge[index];
                if fraction == 0 {
                    a
                } else {
                    ((32 - fraction) * a + fraction * edge[index + 1] + 16) >> 5
                }
            }
        }
    }
}

pub(super) fn most_probable(left: u8, top: u8) -> [u8; 3] {
    if left == top {
        if left < 2 {
            [0, 1, 26]
        } else {
            [left, 2 + (left + 29) % 32, 2 + (left - 1) % 32]
        }
    } else {
        let third = [0, 1, 26]
            .into_iter()
            .find(|mode| *mode != left && *mode != top)
            .unwrap();
        [left, top, third]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_block_predictions<const N: usize>() {
        for depth in [8, 10] {
            let mask = (1 << depth) - 1;
            for available in 0..16 {
                let refs = References::new(N, depth, |x, y| {
                    if x.max(y) >= N as isize && available & 8 == 0 {
                        return None;
                    }
                    let edge = match (x, y) {
                        (-1, -1) => 1,
                        (-1, _) => 2,
                        (_, -1) => 4,
                        _ => unreachable!(),
                    };
                    (available & edge != 0)
                        .then_some(((x * 173 + y * 211 + x * y * 53) as i32) & mask)
                });
                for luma in [false, true] {
                    for mode in 0..=34 {
                        let prediction = refs.prediction(mode, luma, depth);
                        let expected = std::array::from_fn(|y| {
                            std::array::from_fn(|x| prediction.sample(x, y))
                        });
                        assert_eq!(prediction.block::<N>(), expected,
                            "size={N}, depth={depth}, luma={luma}, mode={mode}, available={available}");
                    }
                }
            }
        }
    }

    #[test]
    fn available_intra_samples_fill_boundary_gaps_in_scan_order() {
        let refs = References::new(4, 8, |x, y| match (x, y) {
            (-1, 4) => Some(20),
            (-1, 1) => Some(30),
            (2, -1) => Some(50),
            _ => None,
        });
        assert_eq!(refs.left[..9], [30, 30, 30, 20, 20, 20, 20, 20, 20]);
        assert_eq!(refs.top[..9], [30, 30, 30, 50, 50, 50, 50, 50, 50]);
        let refs = References::new(4, 10, |x, y| ((x, y) == (2, -1)).then_some(1023));
        assert!(refs.is_constant());
        assert_eq!(refs.dc, 1023);
        let refs = References::new(4, 10, |_, _| None);
        assert!(refs.is_constant());
        assert_eq!(refs.dc, 512);
    }

    #[test]
    fn full_predictor_matches_individual_samples() {
        check_block_predictions::<4>();
        check_block_predictions::<8>();
        check_block_predictions::<16>();
        check_block_predictions::<32>();
    }

    #[test]
    fn subsampled_predictor_matches_individual_samples() {
        for n in [8usize, 16, 32] {
            for depth in [8u8, 10] {
                let mask = (1 << depth) - 1;
                let refs = References::new(n, depth, |x, y| {
                    Some(((x * 173 + y * 211 + x * y * 53) as i32) & mask)
                });
                for luma in [false, true] {
                    for mode in 0..=34 {
                        let pred = refs.prediction(mode, luma, depth);
                        for y in (0..n).step_by(8) {
                            for x in (0..n).step_by(8) {
                                let expected = std::array::from_fn(|row| {
                                    std::array::from_fn(|col| pred.sample(x + 2 * col, y + 2 * row))
                                });
                                assert_eq!(
                                    pred.subsampled(x, y),
                                    expected,
                                    "n={n}, depth={depth}, luma={luma}, mode={mode}, xy=({x},{y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
