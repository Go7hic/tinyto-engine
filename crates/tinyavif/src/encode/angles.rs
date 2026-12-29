//! Sparse intra prediction estimates for nonzero AV1 zone-2 angle deltas.
use super::Mode;

#[derive(Clone, Copy)]
pub(super) struct IntraAngle {
    pub(super) mode: Mode,
    pub(super) delta: i8,
    pub(super) slope: [i32; 2],
}

#[derive(Clone, Copy)]
struct Probe {
    index: u8,
    weight: u8,
}

const SAMPLES: usize = 16;
const CANDIDATES: usize = 24;

// AV1 directional intra prediction derivative values, indexed by angle / 2.
const DERIVATIVE: [i32; 44] = [
    0, 1023, 0, 547, 372, 0, 0, 273, 215, 0, 178, 151, 0, 132, 116, 0, 102, 0, 90, 80, 0, 71, 64,
    0, 57, 51, 0, 45, 0, 40, 35, 0, 31, 27, 0, 23, 19, 0, 15, 0, 11, 0, 7, 3,
];

pub(super) fn slope(mode: Mode, delta: i8) -> Option<[i32; 2]> {
    let angle = match mode {
        Mode::Vertical => 90,
        Mode::Horizontal => 180,
        Mode::D113 => 113,
        Mode::D135 => 135,
        Mode::D157 => 157,
        _ => return None,
    } + 3 * i32::from(delta);
    if !(91..180).contains(&angle) {
        return None;
    }
    Some([
        DERIVATIVE[((180 - angle) / 2) as usize],
        DERIVATIVE[((angle - 90) / 2) as usize],
    ])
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
            slope: [0; 2],
        },
        [Probe {
            index: 0,
            weight: 0,
        }; SAMPLES],
    ); CANDIDATES];
    let modes = [
        (Mode::Vertical, 90),
        (Mode::Horizontal, 180),
        (Mode::D113, 113),
        (Mode::D135, 135),
        (Mode::D157, 157),
    ];
    let positions = sample_positions::<SIDE>();
    let (mut m, mut n) = (0, 0);
    while m < modes.len() {
        let (mode, center) = modes[m];
        let mut delta = -3i8;
        while delta <= 3 {
            let angle = center + 3 * delta as i32;
            if delta != 0 && angle > 90 && angle < 180 {
                let dx = DERIVATIVE[((180 - angle) / 2) as usize];
                let dy = DERIVATIVE[((angle - 90) / 2) as usize];
                let mut i = 0;
                projected[n].0 = IntraAngle {
                    mode,
                    delta,
                    slope: [dx, dy],
                };
                while i < SAMPLES {
                    let (x, y) = ((positions[i] % SIDE) as i32, (positions[i] / SIDE) as i32);
                    let above = (x << 6) - (y + 1) * dx;
                    let (position, offset) = if above >= -64 {
                        (above, 1)
                    } else {
                        ((y << 6) - (x + 1) * dy, SIDE as i32 + 2)
                    };
                    let base = position >> 6;
                    assert!(base >= -1 && base + 1 < SIDE as i32);
                    projected[n].1[i] = Probe {
                        index: (base + offset) as u8,
                        weight: ((position >> 1) & 31) as u8,
                    };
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

/// Keep the two most promising angles on a fixed 4×4 grid.
pub(super) fn luma_shortlist<const SIDE: usize, const COUNT: usize>(
    pixels: &[[i32; 3]; COUNT],
    top: &[i32; SIDE],
    left: &[i32; SIDE],
    corner: i32,
) -> [IntraAngle; 2] {
    let mut edges = [corner; 66];
    edges[1..SIDE + 1].copy_from_slice(top);
    edges[SIDE + 2..2 * SIDE + 2].copy_from_slice(left);
    let samples = const { sample_positions::<SIDE>() }.map(|i| pixels[i][0]);
    let projected = &const { project::<SIDE>() };
    let mut chosen = [projected[0].0; 2];
    let mut best = [i32::MAX; 2];
    for &(angle, probes) in projected {
        let (mut squares, mut total) = (0, 0);
        let mut measure = |range: std::ops::Range<usize>| {
            for i in range {
                let probe = probes[i];
                let idx = usize::from(probe.index);
                let w = i32::from(probe.weight);
                let first = edges[idx];
                let predicted = first + (((edges[idx + 1] - first) * w + 16) >> 5);
                let residual = samples[i] - predicted;
                squares += residual * residual;
                total += residual;
            }
            squares
        };
        // By Cauchy-Schwarz the final cost is at least 16 times the total sum of squares.
        if 16 * measure(0..8) >= best[1] {
            continue;
        }
        measure(8..SAMPLES);
        // Discount the mean error to favor smooth residuals that need fewer AC terms.
        let cost = 32 * squares - total * total;
        if cost < best[0] {
            best = [cost, best[0]];
            chosen = [angle, chosen[0]];
        } else if cost < best[1] {
            best[1] = cost;
            chosen[1] = angle;
        }
    }
    chosen
}

/// Fill the chroma shortlist with angles that improve both planes' combined error.
pub(super) fn chroma_shortlist<const SIDE: usize, const COUNT: usize>(
    pixels: &[[i32; 3]; COUNT],
    top: [&[i32; SIDE]; 2],
    left: [&[i32; SIDE]; 2],
    corners: [i32; 2],
    limit: i32,
) -> [Option<(IntraAngle, i32)>; 2] {
    let mut chosen = [None; 2];
    if limit == 0 {
        return chosen;
    }
    // Interleave the two planes so each projection loads both reference samples.
    let mut edges = [corners; 66];
    for i in 0..SIDE {
        edges[1 + i] = [top[0][i], top[1][i]];
        edges[SIDE + 2 + i] = [left[0][i], left[1][i]];
    }
    let samples = const { sample_positions::<SIDE>() }.map(|i| [pixels[i][1], pixels[i][2]]);
    let mut best = [limit; 2];
    for &(angle, probes) in &const { project::<SIDE>() } {
        let mut error = 0;
        let mut measure = |range: std::ops::Range<usize>| {
            for i in range {
                let idx = usize::from(probes[i].index);
                let w = i32::from(probes[i].weight);
                let [u, v] = edges[idx];
                let [next_u, next_v] = edges[idx + 1];
                let du = samples[i][0] - u - (((next_u - u) * w + 16) >> 5);
                let dv = samples[i][1] - v - (((next_v - v) * w + 16) >> 5);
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
