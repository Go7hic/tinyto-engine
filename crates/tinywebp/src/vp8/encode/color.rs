use super::super::pixels::{chroma_position, clip, rgb};

pub(super) struct Source {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) y: Vec<u8>,
    pub(super) u: Vec<u8>,
    pub(super) v: Vec<u8>,
    pub(super) alpha: Vec<u8>,
    pub(super) uv_weight: Vec<f32>,
}

impl Source {
    pub(super) fn new(
        rgba: &[u8],
        width: usize,
        height: usize,
        sharp_passes: u8,
        lightness: u8,
    ) -> Self {
        let count = width * height;
        let alpha: Vec<_> = rgba.chunks_exact(4).map(|p| p[3]).collect();
        let colors = extend(rgba, &alpha, width, height);
        let mut y = Vec::with_capacity(count);
        let mut cb = Vec::with_capacity(count);
        let mut cr = Vec::with_capacity(count);
        for [r, g, b] in colors.map_pixels(rgba) {
            y.push(clip(
                16 + ((16829 * r + 33039 * g + 6416 * b + 32768) >> 16),
            ));
            cb.push(
                (128.0 + (-9714 * r - 19071 * g + 28784 * b) as f32 / 65536.0).clamp(0.0, 255.0),
            );
            cr.push(
                (128.0 + (28784 * r - 24103 * g - 4681 * b) as f32 / 65536.0).clamp(0.0, 255.0),
            );
        }
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let samples = |image: &[f32], y: usize, x: usize| {
            let a = y * width + x;
            [
                image[a],
                image[y * width + (x + 1).min(width - 1)],
                image[(y + 1).min(height - 1) * width + x],
                image[(y + 1).min(height - 1) * width + (x + 1).min(width - 1)],
            ]
        };
        let mut uv_weight = Vec::with_capacity(cw * ch);
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let a = |x, y| i32::from(alpha[y * width + x]);
                let right = (x + 1).min(width - 1);
                let bottom = (y + 1).min(height - 1);
                let alpha_sum = a(x, y) + a(right, y) + a(x, bottom) + a(right, bottom);
                uv_weight.push(0.02 + 0.98 * (alpha_sum as f32 / 1020.0).powi(2));
                u.push(samples(&cb, y, x).into_iter().sum::<f32>() / 4.0);
                v.push(samples(&cr, y, x).into_iter().sum::<f32>() / 4.0);
            }
        }
        if sharp_passes != 0 {
            refine_chroma(
                &mut u,
                &mut v,
                &cb,
                &cr,
                &alpha,
                width,
                height,
                sharp_passes,
            );
        }
        let u: Vec<_> = u.into_iter().map(|s| clip(s.round() as i32)).collect();
        let v: Vec<_> = v.into_iter().map(|s| clip(s.round() as i32)).collect();
        if lightness != 0 {
            match_lightness(
                &mut y,
                &u,
                &v,
                colors.map_pixels(rgba),
                width,
                height,
                lightness,
            );
        }
        Self {
            width,
            height,
            y,
            u,
            v,
            alpha,
            uv_weight,
        }
    }
}

enum SourceColors {
    Original,
    Nearest(Vec<usize>),
}

impl SourceColors {
    fn map_pixels<'a>(&'a self, rgba: &'a [u8]) -> impl Iterator<Item = [i32; 3]> + 'a {
        (0..rgba.len() / 4).map(move |i| {
            let at = 4 * match self {
                Self::Original => i,
                Self::Nearest(indices) => indices[i],
            };
            [rgba[at], rgba[at + 1], rgba[at + 2]].map(i32::from)
        })
    }
}

fn extend(rgba: &[u8], alpha: &[u8], width: usize, height: usize) -> SourceColors {
    if alpha.iter().all(|&a| a != 0) || alpha.iter().all(|&a| a == 0) {
        return SourceColors::Original;
    }
    let mut distance: Vec<_> = rgba
        .chunks_exact(4)
        .map(|p| if p[3] == 0 { u16::MAX } else { 0 })
        .collect();
    let mut indices: Vec<_> = (0..alpha.len()).collect();
    let mut copy = |at: usize, from: usize| {
        let candidate = distance[from].saturating_add(1);
        if candidate < distance[at] {
            distance[at] = candidate;
            indices[at] = indices[from];
        }
    };
    for y in 0..height {
        for x in 0..width {
            let at = y * width + x;
            if x > 0 {
                copy(at, at - 1);
            }
            if y > 0 {
                copy(at, at - width);
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let at = y * width + x;
            if x + 1 < width {
                copy(at, at + 1);
            }
            if y + 1 < height {
                copy(at, at + width);
            }
        }
    }
    SourceColors::Nearest(indices)
}

fn refine_chroma(
    u: &mut [f32],
    v: &mut [f32],
    wanted_u: &[f32],
    wanted_v: &[f32],
    alpha: &[u8],
    width: usize,
    height: usize,
    passes: u8,
) {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut change = vec![[0.0; 3]; cw * ch];
    let neighbor = |x: usize, extent: usize| {
        if x % 2 == 0 {
            (x / 2).saturating_sub(1)
        } else {
            (x / 2 + 1).min(extent - 1)
        }
    };
    for _ in 0..passes {
        change.fill([0.0; 3]);
        for y in 0..height {
            let (y0, y1) = (y / 2, neighbor(y, ch));
            for x in 0..width {
                let (x0, x1) = (x / 2, neighbor(x, cw));
                let at = y * width + x;
                let weights = [
                    (y0 * cw + x0, 0.5625),
                    (y0 * cw + x1, 0.1875),
                    (y1 * cw + x0, 0.1875),
                    (y1 * cw + x1, 0.0625),
                ];
                let [a, b] = weights
                    .iter()
                    .fold([0.0, 0.0], |[a, b], &(i, w)| [a + w * u[i], b + w * v[i]]);
                let cost = 0.10 + 0.9 * (f32::from(alpha[at]) / 255.0).powi(2);
                let (du, dv) = (cost * (wanted_u[at] - a), cost * (wanted_v[at] - b));
                for (i, w) in weights {
                    change[i][0] += w * du;
                    change[i][1] += w * dv;
                    change[i][2] += w * cost;
                }
            }
        }
        for (i, [a, b, w]) in change.iter().copied().enumerate() {
            u[i] = (u[i] + a / w).clamp(0.0, 255.0);
            v[i] = (v[i] + b / w).clamp(0.0, 255.0);
        }
    }
}

fn match_lightness(
    y: &mut [u8],
    u: &[u8],
    v: &[u8],
    colors: impl Iterator<Item = [i32; 3]>,
    width: usize,
    height: usize,
    strength: u8,
) {
    let linear: [f32; 256] = std::array::from_fn(|i| {
        let s = i as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    });
    let luma = |[r, g, b]: [i32; 3]| {
        0.2126 * linear[r as usize] + 0.7152 * linear[g as usize] + 0.0722 * linear[b as usize]
    };
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    for (index, (y, source)) in y.iter_mut().zip(colors).enumerate() {
        let (cx, nx) = chroma_position(index % width, cw);
        let (cy, ny) = chroma_position(index / width, ch);
        let interpolate = |plane: &[u8]| {
            let get = |x, y| i32::from(plane[y * cw + x]);
            (9 * get(cx, cy) + 3 * get(nx, cy) + 3 * get(cx, ny) + get(nx, ny) + 8) >> 4
        };
        let (u, v) = (interpolate(u), interpolate(v));
        let target = luma(source);
        let value = |level| luma(rgb(level, u, v).map(i32::from));
        let original = i32::from(*y);
        let mut low = (original - 24).max(0);
        let mut high = (original + 24).min(255);
        while high - low > 1 {
            let mid = (low + high) / 2;
            if value(mid) < target {
                low = mid;
            } else {
                high = mid;
            }
        }
        let found = if (value(low) - target).abs() < (value(high) - target).abs() {
            low
        } else {
            high
        };
        *y = clip(original + ((found - original) * i32::from(strength)) / 100);
    }
}
