//! Sparse intra prediction estimates for all 48 nonzero AV1 directional angle deltas (Zones 1, 2, 3).
use super::Mode;

#[derive(Clone, Copy)]
pub(super) struct IntraAngle {
    pub(super) mode: Mode,
    pub(super) delta: i8,
    /// Raw AV1 prediction angle in degrees (36..=212, excluding 90 and 180).
    pub(super) angle: u16,
    /// `[dx, dy]`: Zone 1 uses `dx`, Zone 2 uses `[dx, dy]`, Zone 3 uses `dy`.
    pub(super) slope: [i32; 2],
}

#[derive(Clone, Copy)]
struct Probe {
    /// Index into unified edge buffer:
    /// - `0..2*SIDE`: `top_ext[0..2*SIDE]` (indices `0..2*SIDE`)
    /// - `2*SIDE`: `corner`
    /// - `2*SIDE+1..4*SIDE+1`: `left_ext[0..2*SIDE]`
    index_a: u8,
    index_b: u8,
    weight: u8,
}

const SAMPLES: usize = 16;
const CANDIDATES: usize = 48;

// AV1 directional intra prediction derivative values, indexed by angle / 2.
pub(super) const DERIVATIVE: [i32; 44] = [
    0, 1023, 0, 547, 372, 0, 0, 273, 215, 0, 178, 151, 0, 132, 116, 0, 102, 0, 90, 80, 0, 71, 64,
    0, 57, 51, 0, 45, 0, 40, 35, 0, 31, 27, 0, 23, 19, 0, 15, 0, 11, 0, 7, 3,
];

pub(super) const fn mode_angle(mode: Mode) -> Option<i32> {
    Some(match mode {
        Mode::Vertical => 90,
        Mode::Horizontal => 180,
        Mode::D45 => 45,
        Mode::D135 => 135,
        Mode::D113 => 113,
        Mode::D157 => 157,
        Mode::D203 => 203,
        Mode::D67 => 67,
        _ => return None,
    })
}

pub(super) fn angle_params(mode: Mode, delta: i8) -> Option<(u16, [i32; 2])> {
    let base = mode_angle(mode)?;
    let angle = base + 3 * i32::from(delta);
    if angle < 36 || angle > 212 || angle == 90 || angle == 180 {
        return None;
    }
    let slope = if angle < 90 {
        [DERIVATIVE[(angle / 2) as usize], 0]
    } else if angle < 180 {
        [
            DERIVATIVE[((180 - angle) / 2) as usize],
            DERIVATIVE[((angle - 90) / 2) as usize],
        ]
    } else {
        [0, DERIVATIVE[((270 - angle) / 2) as usize]]
    };
    Some((angle as u16, slope))
}

pub(super) const fn sample_positions<const SIDE: usize>() -> [usize; SAMPLES] {
    let mut result = [0; SAMPLES];
    let mut i = 0;
    while i < SAMPLES {
        result[i] = ((i / 4) * SIDE / 4 + SIDE / 8) * SIDE + (i % 4) * SIDE / 4 + SIDE / 8;
        i += 1;
    }
    result
}

const fn project<const SIDE: usize>() -> [(IntraAngle, [Probe; SAMPLES]); CANDIDATES] {
    let mut projected = [(
        IntraAngle {
            mode: Mode::Dc,
            delta: 0,
            angle: 0,
            slope: [0; 2],
        },
        [Probe {
            index_a: 0,
            index_b: 0,
            weight: 0,
        }; SAMPLES],
    ); CANDIDATES];
    let modes = [
        (Mode::Vertical, 90),
        (Mode::Horizontal, 180),
        (Mode::D45, 45),
        (Mode::D135, 135),
        (Mode::D113, 113),
        (Mode::D157, 157),
        (Mode::D203, 203),
        (Mode::D67, 67),
    ];
    let positions = sample_positions::<SIDE>();
    let corner_idx = (2 * SIDE) as u8;
    let left_base = (2 * SIDE + 1) as i32;
    let max_ext = (2 * SIDE - 1) as i32;
    let (mut m, mut n) = (0, 0);
    while m < modes.len() {
        let (mode, center) = modes[m];
        let mut delta = -3i8;
        while delta <= 3 {
            let angle = center + 3 * delta as i32;
            if delta != 0 {
                let slope = if angle < 90 {
                    [DERIVATIVE[(angle / 2) as usize], 0]
                } else if angle < 180 {
                    [
                        DERIVATIVE[((180 - angle) / 2) as usize],
                        DERIVATIVE[((angle - 90) / 2) as usize],
                    ]
                } else {
                    [0, DERIVATIVE[((270 - angle) / 2) as usize]]
                };
                projected[n].0 = IntraAngle {
                    mode,
                    delta,
                    angle: angle as u16,
                    slope,
                };
                let mut i = 0;
                while i < SAMPLES {
                    let x = (positions[i] % SIDE) as i32;
                    let y = (positions[i] / SIDE) as i32;
                    let probe = if angle < 90 {
                        let idx = (y + 1) * slope[0];
                        let base = (idx >> 6) + x;
                        let shift = ((idx >> 1) & 31) as u8;
                        if base < max_ext {
                            Probe {
                                index_a: base as u8,
                                index_b: (base + 1) as u8,
                                weight: shift,
                            }
                        } else {
                            Probe {
                                index_a: max_ext as u8,
                                index_b: max_ext as u8,
                                weight: 0,
                            }
                        }
                    } else if angle < 180 {
                        let above = (x << 6) - (y + 1) * slope[0];
                        if above >= -64 {
                            let base = above >> 6;
                            let shift = ((above >> 1) & 31) as u8;
                            Probe {
                                index_a: if base < 0 { corner_idx } else { base as u8 },
                                index_b: (base + 1) as u8,
                                weight: shift,
                            }
                        } else {
                            let pos = (y << 6) - (x + 1) * slope[1];
                            let base = pos >> 6;
                            let shift = ((pos >> 1) & 31) as u8;
                            Probe {
                                index_a: if base < 0 {
                                    corner_idx
                                } else {
                                    (left_base + base) as u8
                                },
                                index_b: (left_base + base + 1) as u8,
                                weight: shift,
                            }
                        }
                    } else {
                        let idx = (x + 1) * slope[1];
                        let base = (idx >> 6) + y;
                        let shift = ((idx >> 1) & 31) as u8;
                        if base < max_ext {
                            Probe {
                                index_a: (left_base + base) as u8,
                                index_b: (left_base + base + 1) as u8,
                                weight: shift,
                            }
                        } else {
                            Probe {
                                index_a: (left_base + max_ext) as u8,
                                index_b: (left_base + max_ext) as u8,
                                weight: 0,
                            }
                        }
                    };
                    projected[n].1[i] = probe;
                    i += 1;
                }
                n += 1;
            }
            delta += 1;
        }
        m += 1;
    }
    assert!(n == CANDIDATES);
    projected
}

/// Keep the four most promising angles across all 3 zones on a fixed 4×4 grid.
pub(super) fn luma_shortlist<const SIDE: usize, const COUNT: usize>(
    pixels: &[[i32; 3]; COUNT],
    top: &[i32; SIDE],
    top_right: &[i32; SIDE],
    left: &[i32; SIDE],
    bottom_left: &[i32; SIDE],
    corner: i32,
) -> [IntraAngle; 4] {
    // Unified edge array: [top(SIDE), top_right(SIDE), corner(1), left(SIDE), bottom_left(SIDE)]
    let mut edges = [0i32; 129];
    edges[0..SIDE].copy_from_slice(top);
    edges[SIDE..2 * SIDE].copy_from_slice(top_right);
    edges[2 * SIDE] = corner;
    edges[2 * SIDE + 1..3 * SIDE + 1].copy_from_slice(left);
    edges[3 * SIDE + 1..4 * SIDE + 1].copy_from_slice(bottom_left);

    let samples = const { sample_positions::<SIDE>() }.map(|i| pixels[i][0]);
    let projected = &const { project::<SIDE>() };
    let mut chosen = [projected[0].0; 4];
    let mut best = [i32::MAX; 4];
    for &(angle, probes) in projected {
        let (mut squares, mut total) = (0, 0);
        let mut measure = |range: std::ops::Range<usize>| {
            for i in range {
                let probe = probes[i];
                let a = edges[usize::from(probe.index_a)];
                let b = edges[usize::from(probe.index_b)];
                let w = i32::from(probe.weight);
                let predicted = a + (((b - a) * w + 16) >> 5);
                let residual = samples[i] - predicted;
                squares += residual * residual;
                total += residual;
            }
            squares
        };
        if 16 * measure(0..8) >= best[3] {
            continue;
        }
        measure(8..SAMPLES);
        let cost = 32 * squares - total * total;
        if cost < best[3] {
            let mut pos = 3;
            while pos > 0 && cost < best[pos - 1] {
                best[pos] = best[pos - 1];
                chosen[pos] = chosen[pos - 1];
                pos -= 1;
            }
            best[pos] = cost;
            chosen[pos] = angle;
        }
    }
    chosen
}

/// Fill the chroma shortlist with angles across all 3 zones that improve both planes' error.
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma_shortlist<const SIDE: usize, const COUNT: usize>(
    pixels: &[[i32; 3]; COUNT],
    top: [&[i32; SIDE]; 2],
    top_right: [&[i32; SIDE]; 2],
    left: [&[i32; SIDE]; 2],
    bottom_left: [&[i32; SIDE]; 2],
    corners: [i32; 2],
    limit: i32,
) -> [Option<(IntraAngle, i32)>; 2] {
    let mut chosen = [None; 2];
    if limit == 0 {
        return chosen;
    }
    let mut edges = [[0i32; 2]; 129];
    for i in 0..SIDE {
        edges[i] = [top[0][i], top[1][i]];
        edges[SIDE + i] = [top_right[0][i], top_right[1][i]];
        edges[2 * SIDE + 1 + i] = [left[0][i], left[1][i]];
        edges[3 * SIDE + 1 + i] = [bottom_left[0][i], bottom_left[1][i]];
    }
    edges[2 * SIDE] = corners;

    let samples = const { sample_positions::<SIDE>() }.map(|i| [pixels[i][1], pixels[i][2]]);
    let mut best = [limit; 2];
    for &(angle, probes) in &const { project::<SIDE>() } {
        let mut error = 0;
        let mut measure = |range: std::ops::Range<usize>| {
            for i in range {
                let probe = probes[i];
                let [au, av] = edges[usize::from(probe.index_a)];
                let [bu, bv] = edges[usize::from(probe.index_b)];
                let w = i32::from(probe.weight);
                let du = samples[i][0] - (au + (((bu - au) * w + 16) >> 5));
                let dv = samples[i][1] - (av + (((bv - av) * w + 16) >> 5));
                error += du * du + dv * dv;
            }
            error
        };
        if measure(0..8) >= best[1] {
            continue;
        }
        let full = measure(8..SAMPLES);
        if full < best[0] {
            best = [full, best[0]];
            chosen = [Some((angle, full)), chosen[0]];
        } else if full < best[1] {
            best[1] = full;
            chosen[1] = Some((angle, full));
        }
    }
    chosen
}
