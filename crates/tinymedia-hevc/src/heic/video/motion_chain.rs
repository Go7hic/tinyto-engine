use super::*;

pub(super) const FLOW_FRACTION: i32 = 4;
pub(super) const FLOW_UNIT: i32 = PROXY_SCALE as i32 * 4 / FLOW_FRACTION;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FlowSearch {
    Direct,
    Chain,
    Combined,
}

#[derive(Clone, Copy)]
pub(super) struct MotionChainSettings {
    pub(super) roles: u8,
    pub(super) hop: usize,
    pub(super) tile: usize,
    pub(super) radius: i32,
    pub(super) minimum_span: usize,
    pub(super) search: FlowSearch,
    pub(super) reuse_hop: bool,
}

impl MotionChainSettings {
    pub(super) fn read() -> Option<Self> {
        (&crate::scoped_once!(Option<MotionChainSettings>, || {
                let value = crate::preset::tuning_var("R154_FLOW").ok()?;
                let mut fields = value.split(',');
                Some(Self {
                    roles: fields.next()?.parse::<u8>().ok()? & 14,
                    hop: fields.next()?.parse::<usize>().ok()?.clamp(1, 8),
                    tile: fields
                        .next()?
                        .parse::<usize>()
                        .ok()?
                        .clamp(16, 64)
                        .next_multiple_of(PROXY_SCALE),
                    radius: fields.next()?.parse::<i32>().ok()?.clamp(2, 12),
                    minimum_span: fields.next()?.parse::<usize>().ok()?.clamp(1, 32),
                    search: match fields.next() {
                        Some("direct") => FlowSearch::Direct,
                        Some("combined") => FlowSearch::Combined,
                        _ => FlowSearch::Chain,
                    },
                    reuse_hop: crate::preset::tuning_var("R154_REUSE_HOP").as_deref() == Ok("1"),
                })
            }))
            .filter(|settings| settings.roles != 0)
    }
}

pub(in crate::heic) struct MotionFlowField {
    pub(super) tile: usize,
    pub(super) columns: usize,
    pub(super) rows: usize,
    pub(super) vectors: Vec<Vector>,
}

impl MotionFlowField {
    pub(super) fn from_pixels(
        size: [usize; 2],
        tile: usize,
        mut vector: impl FnMut([usize; 2]) -> Vector,
    ) -> Self {
        let [columns, rows] = size.map(|n| n.div_ceil(tile));
        let mut vectors = Vec::with_capacity(columns * rows);
        for y in 0..rows {
            for x in 0..columns {
                vectors.push(vector([
                    (x * tile + tile / 2).min(size[0] - 1),
                    (y * tile + tile / 2).min(size[1] - 1),
                ]));
            }
        }
        Self {
            tile,
            columns,
            rows,
            vectors,
        }
    }

    pub(in crate::heic) fn at(&self, [x, y]: [usize; 2]) -> Vector {
        self.vectors[(x / self.tile).min(self.columns - 1)
            + (y / self.tile).min(self.rows - 1) * self.columns]
    }

    pub(super) fn displaced(&self, [x, y]: [usize; 2], vector: [i32; 2]) -> Vector {
        self.at(std::array::from_fn(|i| {
            [x, y][i].saturating_add_signed(((vector[i] + 2).div_euclid(4)) as isize)
        }))
    }

    pub(super) fn dump(&self, folder: &std::path::Path, poc: u8, reference: u8) {
        let mut output = Vec::with_capacity(16 + 4 * self.vectors.len());
        output.extend_from_slice(b"R154FLOW");
        for value in [self.tile, self.columns, self.rows, usize::from(reference)] {
            output.extend_from_slice(&u16::try_from(value).unwrap().to_le_bytes());
        }
        for vector in &self.vectors {
            output.extend_from_slice(&vector.x.to_le_bytes());
            output.extend_from_slice(&vector.y.to_le_bytes());
        }
        std::fs::write(folder.join(format!("p{poc}.flow")), output).expect("write flow trace");
    }
}

pub(super) struct GroupMotionChain<'a> {
    pub(super) images: &'a [ProxyPicture],
    pub(super) size: [usize; 2],
    pub(super) settings: MotionChainSettings,
    pub(super) edges: Vec<OnceLock<MotionFlowField>>,
    pub(super) paths: Vec<OnceLock<MotionFlowField>>,
}

impl<'a> GroupMotionChain<'a> {
    pub(super) fn new(images: &'a [ProxyPicture], size: [usize; 2], settings: MotionChainSettings) -> Self {
        let table = || (0..images.len().pow(2)).map(|_| OnceLock::new()).collect();
        Self {
            images,
            size,
            settings,
            edges: table(),
            paths: table(),
        }
    }

    pub(super) fn edge(&self, from: usize, to: usize) -> &MotionFlowField {
        self.edges[from * self.images.len() + to].get_or_init(|| {
            let radius = self.settings.radius.min((from.abs_diff(to) * 2 + 1) as i32);
            MotionFlowField::from_pixels(self.size, self.settings.tile, |position| {
                proxy_flow(
                    &self.images[from],
                    &self.images[to],
                    position,
                    [0; 2],
                    radius,
                    true,
                )
            })
        })
    }

    pub(super) fn hint(&self, from: usize, to: usize, role: u8) -> Option<&MotionFlowField> {
        if role & self.settings.roles == 0
            || from.abs_diff(to) < self.settings.minimum_span
            || from >= self.images.len()
            || to >= self.images.len()
        {
            return None;
        }
        if self.settings.reuse_hop
            && self.settings.search == FlowSearch::Chain
            && from.abs_diff(to) <= self.settings.hop
        {
            return Some(self.edge(from, to));
        }
        Some(self.paths[from * self.images.len() + to].get_or_init(|| {
            let radius = self.settings.radius;
            let direct = self.settings.search == FlowSearch::Direct;
            let mut path = Vec::new();
            let mut current = from;
            while !direct && current != to {
                let next = if current > to {
                    current.saturating_sub(self.settings.hop).max(to)
                } else {
                    (current + self.settings.hop).min(to)
                };
                path.push(self.edge(current, next));
                current = next;
            }
            MotionFlowField::from_pixels(self.size, self.settings.tile, |position| {
                let mut movement = [0i32; 2];
                for field in &path {
                    let vector = field.displaced(position, movement);
                    movement[0] += i32::from(vector.x);
                    movement[1] += i32::from(vector.y);
                }
                let wide = self.settings.search != FlowSearch::Chain;
                proxy_flow(
                    &self.images[from],
                    &self.images[to],
                    position,
                    movement.map(|v| v / FLOW_UNIT),
                    radius,
                    wide,
                )
            })
        }))
    }
}

pub(super) fn flow_observe() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R154_FLOW_OBSERVE").as_deref() == Ok("1"))
}

pub(super) fn flow_extra_roles() -> u8 {
    crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R154_EXTRA_FLOW")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    })
}

pub(super) fn flow_dump_directory() -> Option<&'static std::path::Path> {
    static DIRECTORY: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIRECTORY
        .get_or_init(|| crate::preset::tuning_var_os("R154_FLOW_DUMP").map(Into::into))
        .as_deref()
}

#[cfg(all(target_arch = "aarch64", r155_flow_neon))]
pub(super) fn proxy_bilinear_sad(
    source: &[u8; 16],
    reference: &ProxyPicture,
    [x, y]: [i32; 2],
    [a, b]: [u32; 2],
) -> u32 {
    use std::arch::aarch64::*;

    unsafe {
        let load = |block: &[u8; 16]| vld1q_u8(block.as_ptr());
        let difference = |prediction| u32::from(vaddlvq_u8(vabdq_u8(load(source), prediction)));
        let first = load(&reference.block(x, y));
        if a == 0 || b == 0 {
            let second = load(&reference.block(x + i32::from(a != 0), y + i32::from(b != 0)));
            let weight = (a + b) as u8;
            let interpolate = |start, end| {
                let sum = vmull_u8(start, vdup_n_u8(4 - weight));
                vrshrn_n_u16::<2>(vmlal_u8(sum, end, vdup_n_u8(weight)))
            };
            return difference(vcombine_u8(
                interpolate(vget_low_u8(first), vget_low_u8(second)),
                interpolate(vget_high_u8(first), vget_high_u8(second)),
            ));
        }
        let blocks = [
            first,
            load(&reference.block(x + 1, y)),
            load(&reference.block(x, y + 1)),
            load(&reference.block(x + 1, y + 1)),
        ];
        let weights = [(4 - a) * (4 - b), a * (4 - b), (4 - a) * b, a * b]
            .map(|weight| vdup_n_u8(weight as u8));
        let predict = |values: [uint8x8_t; 4]| {
            let mut sum = vmull_u8(values[0], weights[0]);
            for i in 1..4 {
                sum = vmlal_u8(sum, values[i], weights[i]);
            }
            vrshrn_n_u16::<4>(sum)
        };
        difference(vcombine_u8(
            predict(blocks.map(|block| vget_low_u8(block))),
            predict(blocks.map(|block| vget_high_u8(block))),
        ))
    }
}

pub(super) fn proxy_flow(
    source: &ProxyPicture,
    reference: &ProxyPicture,
    position: [usize; 2],
    seed: [i32; 2],
    radius: i32,
    broad: bool,
) -> Vector {
    let maximum = [source.width, source.height].map(|n| n.saturating_sub(PROXY_SIDE) as i32);
    if source.width < PROXY_SIDE || source.height < PROXY_SIDE {
        return Vector::ZERO;
    }
    let [x, y] = std::array::from_fn(|i| {
        (position[i] / PROXY_SCALE)
            .saturating_sub(PROXY_SIDE / 2)
            .min(maximum[i] as usize) as i32
    });
    let patch = source.block(x, y);
    let score = |[dx, dy]: [i32; 2], cutoff: u32| {
        let [px, py] = [x * FLOW_FRACTION + dx, y * FLOW_FRACTION + dy];
        if px < 0 || py < 0 || px > maximum[0] * FLOW_FRACTION || py > maximum[1] * FLOW_FRACTION {
            return None;
        }
        let mut sum = (dx.unsigned_abs() + dy.unsigned_abs()).div_ceil(FLOW_FRACTION as u32);
        if sum >= cutoff {
            return None;
        }
        let [i, j] = [px / FLOW_FRACTION, py / FLOW_FRACTION];
        let [a, b] = [(px % FLOW_FRACTION) as u32, (py % FLOW_FRACTION) as u32];
        if a == 0 && b == 0 {
            let score = sum + proxy_sad(&patch, reference.block(i, j));
            return (score < cutoff).then_some(score);
        }
        #[cfg(all(target_arch = "aarch64", r155_flow_neon))]
        {
            sum += proxy_bilinear_sad(&patch, reference, [i, j], [a, b]);
            (sum < cutoff).then_some(sum)
        }
        #[cfg(not(all(target_arch = "aarch64", r155_flow_neon)))]
        {
            let [right, below] = [usize::from(a != 0), usize::from(b != 0) * reference.width];
            let weights = [(4 - a) * (4 - b), a * (4 - b), (4 - a) * b, a * b];
            for (dy, row) in patch.chunks_exact(PROXY_SIDE).enumerate() {
                let at = (j as usize + dy) * reference.width + i as usize;
                for (dx, &value) in row.iter().enumerate() {
                    let p = at + dx;
                    let [a, b, c, d] = [p, p + right, p + below, p + right + below]
                        .map(|n| u32::from(reference.samples[n]));
                    let prediction =
                        ((a * weights[0] + b * weights[1] + c * weights[2] + d * weights[3] + 8)
                            >> 4) as u8;
                    sum += u32::from(value.abs_diff(prediction));
                }
                if sum >= cutoff {
                    return None;
                }
            }
            Some(sum)
        }
    };
    let mut best = (score([0; 2], u32::MAX).unwrap(), [0, 0]);
    if best.0 <= 1 {
        // Every nonzero vector pays at least one rate unit.
        return Vector::ZERO;
    }
    #[cfg(r155_flow_visit)]
    let mut nearby = [0u64; 64];
    #[cfg(not(r155_flow_visit))]
    let mut visited = [[i32::MIN; 2]; 96];
    #[cfg(not(r155_flow_visit))]
    let mut tried = 0;
    let mut offer = |motion: [i32; 2], best: &mut (u32, [i32; 2])| {
        if motion == [0; 2] {
            return;
        }
        #[cfg(r155_flow_visit)]
        {
            // The frequent single-hop searches stay near zero. Outside
            // this table a repeated score still cannot beat a tighter bound.
            let [x, y] = motion.map(|coordinate| (coordinate + 32) as usize);
            if x < 64 {
                if let Some(row) = nearby.get_mut(y) {
                    let bit = 1 << x;
                    if *row & bit != 0 {
                        return;
                    }
                    *row |= bit;
                }
            }
        }
        #[cfg(not(r155_flow_visit))]
        {
            if visited[..tried].contains(&motion) {
                return;
            }
            if let Some(slot) = visited.get_mut(tried) {
                *slot = motion;
                tried += 1;
            }
        }
        if let Some(new) = score(motion, best.0) {
            *best = (new, motion);
        }
    };
    offer(seed, &mut best);
    if broad {
        let step = (radius / 2).max(1);
        for dy in (-radius..=radius).step_by(step as usize) {
            for dx in (-radius..=radius).step_by(step as usize) {
                offer([dx * FLOW_FRACTION, dy * FLOW_FRACTION], &mut best);
            }
        }
    }
    // Check the traced neighbourhood on the true endpoint before any
    // full-resolution candidate can affect a coding decision.
    let compass = [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
        [-1, -1],
        [1, -1],
        [-1, 1],
        [1, 1],
    ];
    for distance in [8, 4, 2, 1] {
        let center = best.1;
        for [dx, dy] in compass {
            offer(
                [center[0] + dx * distance, center[1] + dy * distance],
                &mut best,
            );
        }
    }
    let [x, y] = best
        .1
        .map(|value| (value * FLOW_UNIT).clamp(-512, 512) as i16);
    Vector { x, y }
}

#[cfg(test)]
mod chain_tests {
    use super::*;

    #[test]
    fn displaced_lookup_follows_the_current_path_position() {
        let field = MotionFlowField::from_pixels([64, 48], 16, |[x, y]| Vector {
            x: x as i16,
            y: y as i16,
        });
        let moved = field.displaced([28, 25], [32, -48]);
        assert_eq!([moved.x, moved.y], [40, 8]);
        let clamped = field.displaced([1, 1], [-40, -40]);
        assert_eq!([clamped.x, clamped.y], [8, 8]);
    }

    #[cfg(all(target_arch = "aarch64", r155_flow_neon))]
    #[test]
    fn fractional_proxy_cost_matches_scalar_for_all_phases() {
        let [width, height] = [19, 13];
        let reference = ProxyPicture {
            width,
            height,
            samples: (0..width * height)
                .map(|i| ((i * 97 + (i / width) * 79) & 255) as u8)
                .collect(),
        };
        for (a, b) in (0..4).flat_map(|a| (0..4).map(move |b| (a, b))).skip(1) {
            for y in 0..=height - PROXY_SIDE - usize::from(b != 0) {
                for x in 0..=width - PROXY_SIDE - usize::from(a != 0) {
                    let source = reference.block((x as i32 - 2).max(0), y as i32);
                    let right = usize::from(a != 0);
                    let below = usize::from(b != 0) * width;
                    let expected = (0..16)
                        .map(|i| {
                            let p = (y + i / 4) * width + x + i % 4;
                            let [p, q, r, s] = [p, p + right, p + below, p + right + below]
                                .map(|n| u32::from(reference.samples[n]));
                            let value = ((p * (4 - a) * (4 - b)
                                + q * a * (4 - b)
                                + r * (4 - a) * b
                                + s * a * b
                                + 8)
                                >> 4) as u8;
                            u32::from(source[i].abs_diff(value))
                        })
                        .sum::<u32>();
                    assert_eq!(
                        proxy_bilinear_sad(&source, &reference, [x as i32, y as i32], [a, b]),
                        expected
                    );
                }
            }
        }
    }
}
