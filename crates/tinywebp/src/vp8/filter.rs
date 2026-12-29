use super::pixels::{clip, Plane, Yuv};

#[derive(Clone, Copy)]
pub(super) struct Filter {
    pub(super) enabled: bool,
    pub(super) simple: bool,
    pub(super) sharpness: i32,
    pub(super) levels: [i32; 4],
    pub(super) reference_delta: i32,
    pub(super) b_mode_delta: i32,
}

pub(super) struct MacroblockFilter {
    pub(super) segment: usize,
    pub(super) small_luma: bool,
    pub(super) has_residual: bool,
}

struct FilterStrength {
    limit: i32,
    interior_limit: i32,
    hev: i32,
    simple: bool,
}

impl Filter {
    pub(super) fn apply(self, frame: &mut Yuv, cols: usize, blocks: &[MacroblockFilter]) {
        for (
            index,
            &MacroblockFilter {
                segment,
                small_luma,
                has_residual,
            },
        ) in blocks.iter().enumerate()
        {
            let delta = self.reference_delta + if small_luma { self.b_mode_delta } else { 0 };
            let level = (self.levels[segment] + delta).clamp(0, 63);
            if level == 0 {
                continue;
            }
            let mut interior_limit = level;
            if self.sharpness > 0 {
                interior_limit >>= 1 + i32::from(self.sharpness > 4);
                interior_limit = interior_limit.min(9 - self.sharpness);
            }
            let interior_limit = interior_limit.max(1);
            let strength = FilterStrength {
                limit: 2 * level + interior_limit,
                interior_limit,
                hev: i32::from(level >= 15) + i32::from(level >= 40),
                simple: self.simple,
            };
            let (x, y) = (index % cols, index / cols);
            let inner = small_luma || has_residual;
            strength.macroblock(&mut frame.y, x, y, 16, inner);
            if !self.simple {
                strength.macroblock(&mut frame.u, x, y, 8, inner);
                strength.macroblock(&mut frame.v, x, y, 8, inner);
            }
        }
    }
}

impl FilterStrength {
    fn macroblock(&self, plane: &mut Plane, x: usize, y: usize, side: usize, inner: bool) {
        let stride = plane.stride;
        let start = (y * stride + x) * side;
        let mut apply = |x_axis: bool, have_neighbor: bool| {
            let (across, along) = if x_axis { (1, stride) } else { (stride, 1) };
            if have_neighbor {
                self.edge(&mut plane.pixels, start, across, along, side, true);
            }
            if inner {
                for offset in (4..side).step_by(4) {
                    self.edge(
                        &mut plane.pixels,
                        start + offset * across,
                        across,
                        along,
                        side,
                        false,
                    );
                }
            }
        };
        apply(true, x > 0);
        apply(false, y > 0);
    }

    fn edge(
        &self,
        plane: &mut [u8],
        start: usize,
        across: usize,
        along: usize,
        size: usize,
        boundary: bool,
    ) {
        let limit = 2 * (self.limit + 4 * i32::from(boundary)) + 1;
        for i in 0..size {
            let q0_offset = start + i * along;
            let get =
                |i: isize| i32::from(plane[(q0_offset as isize + i * across as isize) as usize]);
            let [p1, p0, q0, q1] = [get(-2), get(-1), get(0), get(1)];
            if 4 * (p0 - q0).abs() + (p1 - q1).abs() > limit {
                continue;
            }
            let p_change = (p1 - p0).abs();
            let q_change = (q1 - q0).abs();
            let hev = p_change > self.hev || q_change > self.hev;
            let difference = 3 * (q0 - p0);
            let mut delta = 0;
            if !self.simple {
                let [p3, p2, q2, q3] = [get(-4), get(-3), get(2), get(3)];
                if [p3 - p2, p2 - p1, q2 - q1, q3 - q2, p_change, q_change]
                    .into_iter()
                    .any(|v| v.abs() > self.interior_limit)
                {
                    continue;
                }
                if !hev && boundary {
                    let sum = (difference + (p1 - q1).clamp(-128, 127)).clamp(-128, 127);
                    for (i, (p, q)) in [(p0, q0), (p1, q1), (p2, q2)].into_iter().enumerate() {
                        let weight = 9 * (3 - i as i32);
                        let offset = (weight * sum + 63) >> 7;
                        plane[q0_offset - (i + 1) * across] = clip(p + offset);
                        plane[q0_offset + i * across] = clip(q - offset);
                    }
                    continue;
                }
            }
            if self.simple || hev {
                delta = (p1 - q1).clamp(-128, 127);
            }
            let q_delta = ((difference + delta + 4) >> 3).clamp(-16, 15);
            let p_delta = ((difference + delta + 3) >> 3).clamp(-16, 15);
            if !self.simple && !hev {
                let shift = (q_delta + 1) >> 1;
                plane[q0_offset - 2 * across] = clip(p1 + shift);
                plane[q0_offset + across] = clip(q1 - shift);
            }
            plane[q0_offset - across] = clip(p0 + p_delta);
            plane[q0_offset] = clip(q0 - q_delta);
        }
    }
}
