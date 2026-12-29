use super::adaptive::CTU;
use super::{
    cabac::Cabac,
    residual::{ResidualContexts, Scan},
    transform,
};

pub(super) const DEPENDENT_SIDE: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct DependentRate {
    pub step: i64,
    contexts: ResidualContexts,
}

impl DependentRate {
    pub(super) fn new(qp: u8) -> Self {
        let scale = [40, 45, 51, 57, 64, 72][usize::from(qp % 6)] << (qp / 6);
        Self {
            step: 256 * scale,
            contexts: ResidualContexts::new(qp, false, true),
        }
    }

    // Use the encoder's integer DCT and a fresh inter residual context to
    // price a small area without searching a descendant coding tree.
    pub(super) fn levels(
        &self,
        residual: [[i32; DEPENDENT_SIDE]; DEPENDENT_SIDE],
    ) -> [[i32; DEPENDENT_SIDE]; DEPENDENT_SIDE] {
        let transformed = transform::forward_inter_dct(residual);
        std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let value = transformed[y][x];
                let rounding = if x + y == 0 {
                    self.step / 2
                } else {
                    self.step * 171 / 512
                };
                (((value.abs() + rounding) / self.step) * value.signum()) as i32
            })
        })
    }

    pub(super) fn bits_q8(&self, levels: &[[i32; DEPENDENT_SIDE]; DEPENDENT_SIDE]) -> i64 {
        const RANGE: u16 = 510;
        if levels.iter().flatten().all(|&level| level == 0) {
            return 0;
        }
        let mut contexts = self.contexts;
        let mut cabac = Cabac::counter(RANGE);
        contexts.write_block(&mut cabac, levels, true, Scan::Diagonal, None, false);
        256 + cabac.bits_q8(RANGE)
    }

    pub(super) fn cost(
        &self,
        residual: [[i32; DEPENDENT_SIDE]; DEPENDENT_SIDE],
        exact: bool,
    ) -> i64 {
        let levels = self.levels(residual);
        if exact {
            self.bits_q8(&levels)
        } else {
            256 * levels
                .iter()
                .flatten()
                .filter_map(|v| v.unsigned_abs().checked_ilog2())
                .map(|bits| i64::from(bits + 3))
                .sum::<i64>()
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DependentPolicy {
    pub weight: i64,
    pub maximum_proxy_error: u32,
    pub checks: usize,
    pub closing_only: bool,
    metric: DependenceMetric,
    prior: i32,
    full_sample_limit: i32,
    veto_only: bool,
}

#[derive(Clone, Copy)]
enum DependenceMetric {
    Levels,
    Cabac,
    SquaredError,
    None,
}

impl DependentPolicy {
    pub(super) fn get() -> Option<Self> {
        use std::sync::OnceLock;
        crate::scoped_once!(Option<DependentPolicy>, || {
            let (value, closing_only) = match crate::preset::tuning_var("R151_DEPENDENT_RATE") {
                Ok(value) => (value, false),
                Err(_) => (crate::preset::tuning_var("R280_INTRA_DEPENDENTS").ok()?, true),
            };
            let mut args = value.split(',');
            let weight = args.next()?.parse::<i64>().ok()?.clamp(1, 400);
            let maximum_proxy_error = args.next()?.parse::<u32>().ok()?.clamp(1, 256);
            let checks = args.next()?.parse::<usize>().ok()?.clamp(1, 16);
            let metric = match args.next() {
                Some("exact") => DependenceMetric::Cabac,
                Some("sse") => DependenceMetric::SquaredError,
                Some("target") => DependenceMetric::None,
                _ => DependenceMetric::Levels,
            };
            let prior = args
                .next()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0)
                .clamp(0, 64);
            let full_sample_limit = args
                .next()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(255)
                .clamp(1, 255);
            let veto_only = args.next() == Some("veto");
            Some(Self {
                weight,
                maximum_proxy_error,
                checks,
                closing_only,
                metric,
                prior,
                full_sample_limit,
                veto_only,
            })
        })
    }
}

pub(super) type DependencyPatch = [[u8; 4]; 4];

struct DependentPatch {
    xy: [u8; 2],
    source: DependencyPatch,
    other: Option<DependencyPatch>,
}

impl DependentPatch {
    fn inside<const N: usize>(&self, [x, y]: [usize; 2]) -> Option<[usize; 2]> {
        let [rx, ry] = self.xy.map(usize::from);
        let [dx, dy] = [rx.checked_sub(x % CTU)?, ry.checked_sub(y % CTU)?];
        (dx + 4 <= N && dy + 4 <= N).then_some([dx, dy])
    }

    fn remaining<const N: usize>(
        &self,
        pixels: &[[i32; N]; N],
        [dx, dy]: [usize; 2],
    ) -> [[i32; 4]; 4] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let own = pixels[dy + r][dx + c];
                let v = self
                    .other
                    .as_ref()
                    .map_or(own, |other| (own + i32::from(other[r][c]) + 1) / 2);
                i32::from(self.source[r][c]) - v
            })
        })
    }
}

pub(super) struct DependentTiles {
    columns: usize,
    tiles: Vec<Vec<DependentPatch>>,
    policy: DependentPolicy,
    coder: DependentRate,
}

impl DependentTiles {
    pub(super) fn new(size: [usize; 2], policy: DependentPolicy, qp: u8) -> Self {
        let [columns, rows] = size.map(|n| n.div_ceil(CTU));
        let tiles = (0..columns * rows).map(|_| Vec::new()).collect();
        Self {
            columns,
            tiles,
            policy,
            coder: DependentRate::new(qp),
        }
    }

    pub(super) fn add(
        &mut self,
        [x, y]: [usize; 2],
        source: DependencyPatch,
        other: Option<DependencyPatch>,
    ) {
        assert!(x % CTU <= CTU - 4 && y % CTU <= CTU - 4);
        let tile = &mut self.tiles[(y / CTU) * self.columns + x / CTU];
        tile.push(DependentPatch {
            xy: [(x % CTU) as u8, (y % CTU) as u8],
            source,
            other,
        });
    }

    pub(super) fn has_checks(&self, [x, y]: [usize; 2]) -> bool {
        !self.tiles[(y / CTU) * self.columns + x / CTU].is_empty()
    }

    pub(super) fn closing_only(&self) -> bool {
        self.policy.closing_only
    }

    pub(super) fn projected<const N: usize>(
        &self,
        [x, y]: [usize; 2],
        source: &[[i32; N]; N],
    ) -> Option<[[i32; N]; N]> {
        if self.policy.prior == 0 {
            return None;
        }
        let mut gradient = [[[0i32; 2]; N]; N];
        let tile = &self.tiles[(y / CTU) * self.columns + x / CTU];
        for sample in tile {
            let Some([dx, dy]) = sample.inside::<N>([x, y]) else {
                continue;
            };
            let residual = sample.remaining(source, [dx, dy]);
            if residual.iter().flatten().map(|v| v.abs()).sum::<i32>()
                > 16 * self.policy.full_sample_limit
            {
                continue;
            }
            let weight = if sample.other.is_some() { 1 } else { 2 };
            for (r, row) in residual.into_iter().enumerate() {
                for (c, error) in row.into_iter().enumerate() {
                    let [bias, votes] = &mut gradient[dy + r][dx + c];
                    *bias += weight * error.clamp(-4, 4);
                    *votes += weight * weight;
                }
            }
        }
        let mut changed = false;
        let adjusted = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let [bias, votes] = gradient[r][c];
                let delta = if 4 * bias.abs() >= votes + self.policy.prior {
                    bias.signum()
                } else {
                    0
                };
                changed |= delta != 0;
                (source[r][c] + delta).clamp(0, 255)
            })
        });
        changed.then_some(adjusted)
    }

    pub(super) fn savings<const N: usize>(
        &self,
        [x, y]: [usize; 2],
        before: &[[i32; N]; N],
        after: &[[i32; N]; N],
    ) -> i64 {
        if matches!(self.policy.metric, DependenceMetric::None) {
            return 0;
        }
        let mut total = 0;
        let price = ((self.coder.step / 256).pow(2) / (32 * 64)).max(1);
        let tile = &self.tiles[(y / CTU) * self.columns + x / CTU];
        for sample in tile {
            let Some(at) = sample.inside::<N>([x, y]) else {
                continue;
            };
            let previous = sample.remaining(before, at);
            if previous.iter().flatten().map(|v| v.abs()).sum::<i32>()
                > 16 * self.policy.full_sample_limit
            {
                continue;
            }
            let next = sample.remaining(after, at);
            if previous != next {
                total += match self.policy.metric {
                    DependenceMetric::SquaredError => {
                        let gain = previous
                            .iter()
                            .flatten()
                            .zip(next.iter().flatten())
                            .map(|(a, b)| i64::from(a * a - b * b))
                            .sum::<i64>();
                        3 * 256 * gain / price
                    }
                    DependenceMetric::Levels => {
                        self.coder.cost(previous, false) - self.coder.cost(next, false)
                    }
                    DependenceMetric::Cabac => {
                        self.coder.cost(previous, true) - self.coder.cost(next, true)
                    }
                    DependenceMetric::None => 0,
                };
            }
        }
        if self.policy.veto_only {
            total = total.min(0);
        }
        total * self.policy.weight * 16 / (100 * self.policy.checks as i64)
    }
}
