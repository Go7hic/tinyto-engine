use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct ChromaResidualPolicy {
    pub(super) scope: u8,
    pub(super) rate_percent: i64,
    pub(super) loss_milli: i64,
    pub(super) bias_q8: i64,
    pub(super) minimum_side: usize,
    pub(super) shapes: u8,
    pub(super) late: bool,
}

impl ChromaResidualPolicy {
    pub(super) fn read(fields: &mut std::str::Split<'_, char>) -> Option<(u8, Self)> {
        let roles = fields.next()?.parse::<u8>().ok()?;
        let scope = match fields.next()? {
            "inter" => 1,
            "intra" => 2,
            "both" => 3,
            _ => return None,
        };
        let rate_percent = fields.next()?.parse::<i64>().ok()?.clamp(20, 400);
        let loss_milli = fields.next()?.parse::<i64>().ok()?.clamp(0, 8_000);
        let bias_q8 = fields.next()?.parse::<i64>().ok()?.clamp(0, 1_024);
        let minimum_side = match fields.next()? {
            "4" => 4,
            "8" => 8,
            "16" => 16,
            _ => return None,
        };
        let shapes = fields.next()?.parse::<u8>().ok()? & 15;
        let late = fields.next() == Some("late");
        (shapes != 0).then_some((roles, Self {
            scope, rate_percent, loss_milli, bias_q8, minimum_side, shapes, late,
        }))
    }

    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, ChromaResidualPolicy)>, || {
            let value = crate::preset::tuning_var("R236_CHROMA_RD").ok()?;
            Self::read(&mut value.split(','))
        }))?;
        (roles & role != 0).then_some(policy)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ChromaRefitPolicy {
    pub(super) solver: ChromaResidualPolicy,
    pub(super) planes: u8,
    pub(super) whole: bool,
    pub(super) split: bool,
    pub(super) picture_loss: i64,
}

impl ChromaRefitPolicy {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let experimental = (&crate::scoped_once!(Option<(u8, ChromaRefitPolicy, Option<Vec<u8>>)>, || {
            let raw = crate::preset::tuning_var("R277_CHROMA_POST").ok()?;
            let mut fields = raw.split(',');
            let (roles, solver) = ChromaResidualPolicy::read(&mut fields)?;
            let planes = fields.next()?.parse::<u8>().ok()? & 3;
            let (whole, split) = match fields.next()? {
                "both" => (true, true),
                "whole" => (true, false),
                "split" => (false, true),
                _ => return None,
            };
            let picture_loss = fields.next()?.parse::<i64>().ok()?.clamp(0, 2_000);
            let pictures = crate::preset::tuning_var("R277_CHROMA_PICTURES").ok()
                .map(|value| value.split(',').map(str::parse::<u8>).collect::<Result<Vec<_>, _>>())
                .transpose().ok()?;
            (solver.late && solver.scope & 1 != 0 && planes != 0 && fields.next().is_none())
                .then_some((roles, Self { solver, planes, whole, split, picture_loss }, pictures))
        }));
        if let Some((roles, policy, pictures)) = experimental {
            if roles & role != 0 && pictures.as_ref().is_none_or(|values| values.contains(&poc)) {
                return Some(*policy);
            }
        }
        let solver = ChromaResidualPolicy::for_role(role)
            .filter(|p| p.late && p.scope & 1 != 0 && chroma_rd_picture_allowed(poc))?;
        Some(Self {
            solver, planes: 3, whole: true, split: false, picture_loss: chroma_rd_picture_loss(),
        })
    }

    pub(super) fn includes(self, component: usize) -> bool {
        self.planes & (1 << (component - 1)) != 0
    }
}

pub(super) fn chroma_rd_picture_allowed(poc: u8) -> bool {
    (&crate::scoped_once!(Option<Vec<u8>>, || {
        crate::preset::tuning_var("R236_CHROMA_PICTURES").ok().map(|value| {
            value.split(',').map(|field| field.parse().expect("chroma picture position")).collect()
        })
    })).as_ref().is_none_or(|positions| positions.contains(&poc))
}

pub(super) fn chroma_rd_picture_loss() -> i64 {
    crate::scoped_once!(i64, || {
        crate::preset::tuning_var("R236_CHROMA_BUDGET").ok().and_then(|value| value.parse::<i64>().ok())
            .unwrap_or(18).clamp(0, 600)
    })
}

pub(super) fn chroma_bias_permits<const N: usize>(
    source: &[[i32; N]; N], before: &[[i32; N]; N], after: &[[i32; N]; N], allowance_q8: i64,
) -> bool {
    for top in (0..N).step_by(4) {
        for left in (0..N).step_by(4) {
            let mut bias = [0i32; 2];
            for y in top..top+4 {
                for x in left..left+4 {
                    bias[0] += source[y][x] - before[y][x];
                    bias[1] += source[y][x] - after[y][x];
                }
            }
            if i64::from(bias[1].abs() - bias[0].abs()) * 256 > 16 * allowance_q8 {
                return false;
            }
        }
    }
    true
}

#[inline(never)]
pub(super) fn search_chroma_residual<const N: usize>(
    source: &[[i32; N]; N], predicted: &[[i32; N]; N], residual: &[[i32; N]; N],
    original: &[[i32; N]; N], solved: &SolvedBlock<N>,
    options: AdaptiveOptions, scale: i32, lambda: i64, ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    policy: ChromaResidualPolicy,
    seed: Option<(ResidualContexts, u16)>,
) -> Option<SolvedBlock<N>> {
    let (contexts, range) = seed.or_else(|| live_residual_seed(true))?;
    let scan = solved.block.scan;
    let skip = (N == 4 && options.transform_skip).then_some(false);
    let rate = |levels: &[[i32; N]; N], active: i64| {
        if active == 0 {
            return 0;
        }
        let mut counter = Cabac::counter(range);
        let mut ctx = contexts;
        ctx.write_block(&mut counter, levels, false, scan, skip, false);
        counter.bits_q8(range)
    };
    let initial = approximate_coefficient_bits(original);
    let initial_rate = rate(original, initial);
    let max_error = solved.distortion + (N * N) as i64 * policy.loss_milli / 1000;
    let mut winner = None;
    let mut best_gain = 0;
    let mut try_levels = |levels: &[[i32; N]; N]| {
        if levels == original { return; }
        let active = approximate_coefficient_bits(levels);
        let bits = rate(levels, active);
        let saved = initial_rate - bits;
        if saved <= 0 { return; }
        let mut pixels = if active == 0 {
            [[0; N]; N]
        } else if levels[0][0].unsigned_abs().checked_ilog2()
            .is_some_and(|log| active == i64::from(log + 3))
        {
            [[transform::inverse_dc::<N>(levels[0][0], scale, 8); N]; N]
        } else {
            transform::inverse_candidate(
                levels, scale, Kind::Dct, 8, options.scaling, active, options.inverse_search,
            )
        };
        let distortion = reconstruct_distortion(&mut pixels, predicted, source, 8);
        let gain = saved * lambda * policy.rate_percent - (distortion - solved.distortion) * 25_600;
        let cost = distortion + lambda * (1 + (bits + 128) / 256);
        if gain > best_gain && distortion <= max_error && cost < ceiling
            && chroma_bias_permits(source, &solved.reconstructed, &pixels, policy.bias_q8)
        {
            best_gain = gain;
            winner = Some(SolvedBlock {
                cost, distortion, reconstructed: pixels,
                block: Block {
                    coefficients: (active != 0).then(|| wrap(CoeffBuf::from_ref(levels))),
                    scan, skip: false,
                },
            });
        }
    };

    if policy.shapes & 1 != 0 {
        try_levels(&[[0; N]; N]);
    }
    if policy.shapes & 2 != 0 && original[0][0] != 0 {
        let mut dc = [[0; N]; N];
        dc[0][0] = original[0][0];
        try_levels(&dc);
    }
    if policy.shapes & 4 != 0 && N > 4 {
        // Retaining a complete coefficient group preserves its sign parity.
        let mut levels = [[0; N]; N];
        for y in 0..4 {
            levels[y][..4].copy_from_slice(&original[y][..4]);
        }
        try_levels(&levels);
    }
    if policy.shapes & 8 != 0 && N <= 16
        && original.iter().flatten().filter(|&&value| value != 0).take(2).count() == 2
    {
        let values = transform::forward_inter_dct(*residual);
        let step = 64 * N as i64 * i64::from(scale);
        let search = crate::heic::residual::ResidualGroupSearch {
            contexts, range, luma: false, strength: policy.rate_percent, lambda,
        };
        if let Some(levels) = search.live_trellis(
            &values, original, step, options.scaling, scan, crate::heic::residual::LiveTrellis::chroma(),
        ) {
            try_levels(&levels);
        }
    }
    winner
}

#[cfg(test)]
#[test]
fn chroma_guard_detects_color_drift_even_with_equal_sse() {
    let src = [[100; 4]; 4];
    let old = std::array::from_fn(|y| std::array::from_fn(|x| 99 + 2 * ((x + y) % 2) as i32));
    let shifted = [[101; 4]; 4];
    assert!(!chroma_bias_permits(&src, &old, &shifted, 128));
    assert!(chroma_bias_permits(&src, &old, &shifted, 256));
    assert!(chroma_bias_permits(&src, &shifted, &old, 0));
}
