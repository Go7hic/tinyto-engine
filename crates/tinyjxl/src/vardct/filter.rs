//! The JPEG XL default Gaborish stage and its encoder prefilter.

// ISO/IEC 18181-1 default axial and diagonal weights.
const AXIAL: f32 = 1.1 * 0.104_699_57;
const DIAGONAL: f32 = 1.1 * 0.055_680_54;
const NORMALIZE: f32 = 1.0 / (1.0 + 4.0 * (AXIAL + DIAGONAL));

pub(super) fn extend_transparent_colors(input: &mut [[f32; 3]], rgba: &[u8], width: usize) {
    let alpha = || rgba[3..].iter().step_by(4);
    if alpha().all(|&a| a != 0) {
        return;
    }
    if alpha().all(|&a| a == 0) {
        input.fill([0.0; 3]);
        return;
    }
    // Give spatial filtering consistent colors on both sides of transparent edges.
    let mut distance: Vec<_> = alpha()
        .map(|&a| if a == 0 { u16::MAX } else { 0 })
        .collect();
    let mut propagate = |target: usize, from: usize| {
        let candidate = distance[from].saturating_add(1);
        if candidate < distance[target] {
            distance[target] = candidate;
            input[target] = input[from];
        }
    };
    let height = rgba.len() / (4 * width);
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if x != 0 {
                propagate(index, index - 1);
            }
            if y != 0 {
                propagate(index, index - width);
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let index = y * width + x;
            if x + 1 < width {
                propagate(index, index + 1);
            }
            if y + 1 < height {
                propagate(index, index + width);
            }
        }
    }
}

#[inline(always)]
fn gaborish_at(
    above: &[[f32; 3]],
    middle: &[[f32; 3]],
    below: &[[f32; 3]],
    left: usize,
    x: usize,
    right: usize,
) -> [f32; 3] {
    const W_AXIAL: f32 = AXIAL * NORMALIZE;
    const W_DIAG: f32 = DIAGONAL * NORMALIZE;
    let ml = middle[left];
    let mc = middle[x];
    let mr = middle[right];
    let al = above[left];
    let ac = above[x];
    let ar = above[right];
    let bl = below[left];
    let bc = below[x];
    let br = below[right];
    std::array::from_fn(|c| {
        let axial = (ml[c] + mr[c]) + (ac[c] + bc[c]);
        let diagonal = (al[c] + ar[c]) + (bl[c] + br[c]);
        W_DIAG.mul_add(diagonal, W_AXIAL.mul_add(axial, NORMALIZE * mc[c]))
    })
}

fn gaborish_row(
    samples: &[[f32; 3]],
    width: usize,
    height: usize,
    y: usize,
    out: &mut [[f32; 3]],
) {
    let above = &samples[y.saturating_sub(1) * width..][..width];
    let middle = &samples[y * width..][..width];
    let below = &samples[(y + 1).min(height - 1) * width..][..width];
    if width == 1 {
        out[0] = gaborish_at(above, middle, below, 0, 0, 0);
        return;
    }
    out[0] = gaborish_at(above, middle, below, 0, 0, 1);
    for x in 1..width - 1 {
        out[x] = gaborish_at(above, middle, below, x - 1, x, x + 1);
    }
    out[width - 1] = gaborish_at(above, middle, below, width - 2, width - 1, width - 1);
}

pub(crate) fn apply_gaborish(
    samples: &[[f32; 3]],
    (width, height): (usize, usize),
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0; 3]; samples.len()];
    #[cfg(feature = "parallel")]
    if samples.len() >= 16_384 && height > 1 {
        use rayon::prelude::*;
        out.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(y, row)| gaborish_row(samples, width, height, y, row));
        return out;
    }
    for (y, row) in out.chunks_exact_mut(width).enumerate() {
        gaborish_row(samples, width, height, y, row);
    }
    out
}

pub(super) fn prefilter(
    mut samples: Vec<[f32; 3]>,
    (width, height): (usize, usize),
    amount: u8,
) -> Vec<[f32; 3]> {
    if amount == 0 {
        return samples;
    }
    let iterations = if amount >= 90 { 8 } else { 3 };
    let scale = if amount == 100 {
        1.15
    } else {
        f32::from(amount) * 0.01
    };
    let reference = samples.clone();
    let mut next = vec![[0.0; 3]; samples.len()];
    for _ in 0..iterations {
        let process_row = |y: usize, out: &mut [[f32; 3]]| {
            let above = &samples[y.saturating_sub(1) * width..][..width];
            let middle = &samples[y * width..][..width];
            let below = &samples[(y + 1).min(height - 1) * width..][..width];
            let ref_row = &reference[y * width..][..width];
            for x in 0..width {
                let left = x.saturating_sub(1);
                let right = (x + 1).min(width - 1);
                let filtered = gaborish_at(above, middle, below, left, x, right);
                let r = ref_row[x];
                let s = middle[x];
                out[x] = [
                    (r[0] - filtered[0]).mul_add(scale, s[0]),
                    (r[1] - filtered[1]).mul_add(scale, s[1]),
                    (r[2] - filtered[2]).mul_add(scale, s[2]),
                ];
            }
        };
        #[cfg(feature = "parallel")]
        if samples.len() >= 16_384 && height > 1 {
            use rayon::prelude::*;
            next.par_chunks_exact_mut(width)
                .enumerate()
                .for_each(|(y, row)| process_row(y, row));
        } else {
            for (y, row) in next.chunks_exact_mut(width).enumerate() {
                process_row(y, row);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (y, row) in next.chunks_exact_mut(width).enumerate() {
            process_row(y, row);
        }
        std::mem::swap(&mut samples, &mut next);
    }
    samples
}

pub(crate) fn apply_epf(
    mut samples: Vec<[f32; 3]>,
    (width, height): (usize, usize),
    block_stride: usize,
    inv_sigma: &[f32],
    iterations: u8,
) -> Vec<[f32; 3]> {
    let mut next = vec![[0.0; 3]; samples.len()];
    let passes: &[EpfPass] = match iterations {
        1 => &[EpfPass::One],
        2 => &[EpfPass::One, EpfPass::Two],
        _ => &[EpfPass::Zero, EpfPass::One, EpfPass::Two],
    };
    for &pass in passes {
        let process_row = |y: usize, out: &mut [[f32; 3]]| {
            let sigma_row = &inv_sigma[y / 8 * block_stride..];
            let interior_y = y >= 3 && y + 3 < height;
            let row_offset = y * width;
            for (x, pixel) in out.iter_mut().enumerate() {
                let sigma = sigma_row[x / 8];
                *pixel = if sigma < -3.905_243 {
                    samples[row_offset + x]
                } else if interior_y && x >= 3 && x + 3 < width {
                    filter_pixel::<false>(&samples, (width, height), (x, y), sigma, pass)
                } else {
                    filter_pixel::<true>(&samples, (width, height), (x, y), sigma, pass)
                };
            }
        };
        #[cfg(feature = "parallel")]
        if samples.len() >= 8_192 && height > 1 {
            use rayon::prelude::*;
            next.par_chunks_exact_mut(width)
                .enumerate()
                .for_each(|(y, row)| process_row(y, row));
        } else {
            for (y, row) in next.chunks_exact_mut(width).enumerate() {
                process_row(y, row);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (y, row) in next.chunks_exact_mut(width).enumerate() {
            process_row(y, row);
        }
        std::mem::swap(&mut samples, &mut next);
    }
    samples
}

pub(crate) fn epf_sigma(quant: f32, sharpness: i16) -> f32 {
    // Default JPEG XL quantization factor and eight sharpness entries.
    let inverse = -0.46 * (f32::from(sharpness) / 7.0) / (quant * 1.171_572_9);
    inverse.min(-0.0001).recip()
}

#[derive(Clone, Copy)]
enum EpfPass {
    Zero,
    One,
    Two,
}

fn filter_pixel<const MIRROR: bool>(
    samples: &[[f32; 3]],
    (width, height): (usize, usize),
    (x, y): (usize, usize),
    sigma: f32,
    pass: EpfPass,
) -> [f32; 3] {
    const CROSS: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
    const WIDE: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const PATCH: [(isize, isize); 5] = [(0, 0), (0, -1), (-1, 0), (0, 1), (1, 0)];
    const WEIGHTS: [f32; 3] = [40.0, 5.0, 3.5];
    let (neighbors, positions, scale): (&[_], &[_], f32) = match pass {
        EpfPass::Zero => (&WIDE, &PATCH, 0.9),
        EpfPass::One => (&CROSS, &PATCH, 1.0),
        EpfPass::Two => (&CROSS, &PATCH[..1], 6.5),
    };
    let edge = matches!(x % 8, 0 | 7) || matches!(y % 8, 0 | 7);
    let sigma = sigma * (1.65 * scale) * if edge { 2.0 / 3.0 } else { 1.0 };
    let center = (y * width + x) as isize;
    let sample = |dx: isize, dy: isize| {
        let index = if MIRROR {
            mirror(y as isize + dy, height) * width + mirror(x as isize + dx, width)
        } else {
            (center + dy * width as isize + dx) as usize
        };
        samples[index]
    };
    let mut average = sample(0, 0);
    let mut used = 1.0;
    let patch: [[f32; 3]; 5] = std::array::from_fn(|i| sample(PATCH[i].0, PATCH[i].1));
    for &(dx, dy) in neighbors {
        let mut differences = [0.0f32; 3];
        for (&(px, py), &original) in positions.iter().zip(&patch) {
            let compared = sample(dx + px, dy + py);
            for c in 0..3 {
                differences[c] += (compared[c] - original[c]).abs();
            }
        }
        let sad = WEIGHTS
            .into_iter()
            .zip(differences)
            .fold(0.0, |sum, (w, d)| w.mul_add(d, sum));
        let weight = sad.mul_add(sigma, 1.0).max(0.0);
        used += weight;
        let candidate = sample(dx, dy);
        for c in 0..3 {
            average[c] = weight.mul_add(candidate[c], average[c]);
        }
    }
    average.map(|value| value / used)
}

fn mirror(at: isize, size: usize) -> usize {
    let period = 2 * size as isize;
    let index = at.rem_euclid(period);
    index.min(period - index - 1) as usize
}

pub(crate) fn smooth_dc(
    samples: &mut [[f32; 3]],
    (width, height): (usize, usize),
    steps: [f32; 3],
) {
    if width < 3 || height < 3 {
        return;
    }
    const AXIAL_DC: f32 = 0.203_451_4;
    const DIAG_DC: f32 = 0.033_482_92;
    const CENTER: f32 = 1.0 - 4.0 * (AXIAL_DC + DIAG_DC);
    let original = samples.to_vec();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = y * width + x;
            let c = original[index];
            let delta: [f32; 3] = std::array::from_fn(|k| {
                let axial = (original[index - 1][k] + original[index + 1][k])
                    + (original[index - width][k] + original[index + width][k]);
                let diagonals = (original[index - width - 1][k] + original[index - width + 1][k])
                    + (original[index + width - 1][k] + original[index + width + 1][k]);
                DIAG_DC.mul_add(diagonals, AXIAL_DC.mul_add(axial, CENTER * c[k])) - c[k]
            });
            let gap = delta
                .iter()
                .zip(steps)
                .fold(0.5f32, |max, (&delta, step)| max.max(delta.abs() / step));
            let blend = (3.0 - 4.0 * gap).max(0.0);
            samples[index] = std::array::from_fn(|k| delta[k].mul_add(blend, c[k]));
        }
    }
}
