use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct ResidualRate {
    pub(super) qp: u8,
    pub(super) weight: i64,
    pub(super) temporal_price: [i64; 2],
    pub(super) predicted: bool,
    pub(super) chroma: bool,
    pub(super) chroma_intra: bool,
    pub(super) chroma_rd: Option<ChromaResidualPolicy>,
    pub(super) min_side: usize,
    pub(super) planes: u8,
    pub(super) fast: bool,
    pub(super) short_table: bool,
    pub(super) prefix_table: bool,
    pub(super) live_mix: u8,
    pub(super) chroma_pruning: bool,
    pub(super) group_search: Option<ResidualGroupPolicy>,
    pub(super) suffix_rate_percent: i64,
    pub(super) shrink_rate_percent: i64,
    pub(super) group_refinement: Option<transform::GroupRefinement>,
    pub(super) low_frequency_trial: Option<(usize, usize)>,
    pub(super) nearest_chroma: bool,
    pub(super) zero: Option<ZeroResidual>,
    pub(super) early_zero: Option<EarlyZero>,
    pub(super) cache: RateCacheSettings,
}

pub(super) fn temporal_residual_price(role: u8) -> [i64; 2] {
    (&crate::scoped_once!(Option<(u8, [i64; 2])>, || {
        let input = crate::preset::tuning_var("R313_INTER_RESIDUAL_PRICE").ok()?;
        let mut parts = input.split(',');
        let roles = parts.next()?.parse::<u8>().ok()?;
        let luma = parts.next()?.parse::<i64>().ok()?.clamp(25, 400);
        let chroma = parts.next()?.parse::<i64>().ok()?.clamp(25, 400);
        parts.next().is_none().then_some((roles, [luma, chroma]))
    })).as_ref().filter(|(roles, _)| roles & role != 0)
        .map_or([100; 2], |(_, prices)| *prices)
}

pub(super) fn residual_rate(role: u8, qp: u8, picture: u8, anchor_span: Option<u8>) -> Option<ResidualRate> {
    let (base, roles) = (crate::scoped_once!(Option<(ResidualRate, u8)>, || {
        let raw = crate::preset::tuning_var("R120_RESIDUAL_RATE").ok()?;
        let mut fields = raw.split(',');
        let weight = fields.next()?.parse::<i64>().ok()?.clamp(0, 100);
        let roles = fields.next()?.parse::<u8>().ok()?;
        Some((ResidualRate {
            qp: 0, weight, temporal_price: [100; 2], predicted: false, chroma: false, chroma_intra: false, chroma_rd: None,
            min_side: fields.next().and_then(|value| value.parse().ok()).unwrap_or(4),
            planes: fields.next().and_then(|value| value.parse().ok()).unwrap_or(3),
            fast: fields.next() == Some("fast"),
            short_table: crate::preset::tuning_var("R125_SHORT_RATE").as_deref() == Ok("1"),
            prefix_table: crate::preset::tuning_var("R125_RATE_PREFIX").as_deref() == Ok("1"),
            live_mix: 0,
            chroma_pruning: false,
            group_search: None,
            suffix_rate_percent: 0,
            shrink_rate_percent: 0,
            group_refinement: None,
            low_frequency_trial: None,
            nearest_chroma: false,
            zero: None,
            early_zero: None,
            cache: rate_cache_settings(),
        }, roles))
    }))?;
    (base.weight > 0 && role & roles != 0).then_some(ResidualRate {
        qp,
        predicted: role != 1,
        temporal_price: temporal_residual_price(role),
        chroma_rd: ChromaResidualPolicy::for_role(role),
        live_mix: if residual_confidence_mix(role) > 0 { 100 } else { live_residual_mix(role) },
        group_search: residual_group_policy(role),
        suffix_rate_percent: b_suffix_rate_percent(role),
        shrink_rate_percent: b_shrink_rate_percent(role),
        group_refinement: group_refinement(role, qp),
        low_frequency_trial: low_frequency_trial(role),
        nearest_chroma: nearest_chroma_roles() & role != 0,
        zero: zero_residual_for_picture(role, picture, anchor_span),
        early_zero: early_zero_setting(role),
        ..base
    })
}

pub(super) fn low_frequency_trial(role: u8) -> Option<(usize, usize)> {
    let (min_side, side, roles) = (crate::scoped_once!(Option<(usize, usize, u8)>, || {
        let value = crate::preset::tuning_var("R133_LOW_FREQUENCY").ok()?;
        let mut fields = value.split(',');
        let min_side = match fields.next()?.parse::<usize>().ok()? { 32 => 32, _ => 16 };
        let side = fields.next()?.parse::<usize>().ok()?.clamp(1, 4);
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        Some((min_side, side, roles))
    }))?;
    (roles & role != 0).then_some((min_side, side))
}

pub(super) fn low_frequency_guard() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R133_LOW_FREQUENCY_GUARD").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(i64::MAX).clamp(1, i64::MAX))
}

pub(super) fn nearest_chroma_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R131_NEAREST_CHROMA").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0) & 12)
}

pub(super) fn group_refinement(role: u8, qp: u8) -> Option<transform::GroupRefinement> {
    let (setting, roles) = (crate::scoped_once!(Option<(transform::GroupRefinement, u8)>, || {
        let anchor_trial = crate::preset::tuning_var("R135_P_GROUP_RDO").ok();
        let raw = anchor_trial.clone().or_else(|| crate::preset::tuning_var("R131_GROUP_RDO").ok())?;
        let mut fields = raw.split(',');
        let strength = fields.next()?.parse::<u16>().ok()?.clamp(1, 400);
        let roles = fields.next()?.parse::<u8>().ok()? & if anchor_trial.is_some() { 14 } else { 12 };
        let min_side = match fields.next()?.parse::<u8>().ok()? { 8 => 8, 32 => 32, _ => 16 };
        let alternatives = fields.next()?.parse::<u8>().ok()?.clamp(1, 4);
        let modes = fields.next()?.parse::<u8>().ok()? & 7;
        Some((transform::GroupRefinement { qp: 0, strength, min_side, alternatives, modes }, roles))
    }))?;
    (roles & role != 0 && setting.modes & 3 != 0).then_some(transform::GroupRefinement { qp, ..setting })
}

pub(super) fn b_shrink_rate_percent(role: u8) -> i64 {
    let (percent, mask) = crate::scoped_once!((i64, u8), || {
        let raw = crate::preset::tuning_var("R128_B_SHRINK").unwrap_or_default();
        let (percent, roles) = raw.split_once(',').unwrap_or((&raw, "12"));
        (percent.parse::<i64>().unwrap_or(0).clamp(0, 500), roles.parse::<u8>().unwrap_or(0) & 12)
    });
    if role & mask != 0 { percent } else { 0 }
}

pub(super) fn b_suffix_rate_percent(role: u8) -> i64 {
    let (rate, roles) = crate::scoped_once!((i64, u8), || {
        let raw = crate::preset::tuning_var("R127_B_SUFFIX").unwrap_or_default();
        let (rate, roles) = raw.split_once(',').unwrap_or((&raw, "12"));
        let rate = rate.parse::<i64>().unwrap_or(0).clamp(0, 400);
        let roles = roles.parse::<u8>().unwrap_or(0) & 12;
        (rate, roles)
    });
    if role & roles != 0 { rate } else { 0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ZeroResidual {
    pub(super) allowance: [i64; 2],
    pub(super) roles: u8,
    pub(super) luma_structure: i64,
    pub(super) local_mean_milli: Option<i64>,
    pub(super) chroma_mean_milli: Option<i64>,
}

impl ZeroResidual {
    pub(super) fn mean_limit(self, chroma: bool) -> Option<i64> {
        if chroma { self.chroma_mean_milli } else { self.local_mean_milli }
    }
}

pub(super) fn shared_chroma_omission_limit() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R382_CHROMA_OMIT_MEAN").ok()?
        .parse::<i64>().ok().filter(|milli| (0..=3000).contains(milli)))
}

pub(super) fn scoped_zero_fields(raw: &str, roles: u8) -> Option<ZeroResidual> {
    let mut fields = raw.split(':');
    let mut value = |min, max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(min, max));
    Some(ZeroResidual {
        allowance: [value(0, 60)?, value(0, 60)?],
        roles,
        luma_structure: value(0, 32)?,
        local_mean_milli: Some(value(-1, 3000)?).filter(|&n| n >= 0),
        chroma_mean_milli: shared_chroma_omission_limit(),
    })
}

pub(super) fn zero_residual_for_picture(role: u8, picture: u8, anchor_span: Option<u8>) -> Option<ZeroResidual> {
    let baseline = || zero_residual_settings().filter(|settings| settings.roles & role != 0);
    if role == 2 {
        let policies = (&crate::scoped_once!(Vec<(u8, ZeroResidual)>, || {
            let raw = crate::preset::tuning_var("R319_ANCHOR_ZERO_BY_PICTURE").unwrap_or_default();
            raw.split(',').filter_map(|value| {
                let (poc, fields) = value.split_once(':')?;
                Some((poc.parse().ok()?, scoped_zero_fields(fields, 2)?))
            }).collect()
        }));
        if let Some((_, policy)) = policies.iter().find(|(poc, _)| *poc == picture) {
            return Some(*policy);
        }
        return (crate::scoped_once!(Option<(ZeroResidual, Option<u8>)>, || {
            let policy = scoped_zero_fields(&crate::preset::tuning_var("R318_ANCHOR_ZERO").ok()?, 2)?;
            let maximum = crate::preset::tuning_var("R318_ANCHOR_ZERO_MAX").ok()
                .and_then(|value| value.parse::<u8>().ok());
            Some((policy, maximum))
        })).filter(|(_, limit)| limit.is_none_or(|max| anchor_span.is_some_and(|span| span <= max)))
            .map(|(policy, _)| policy).or_else(baseline);
    }
    if role == 8 {
        let override_policy = (&crate::scoped_once!(Vec<(u8, ZeroResidual)>, || {
            let raw = crate::preset::tuning_var("R318_ZERO_BY_PICTURE").unwrap_or_default();
            raw.split(',').filter_map(|value| {
                let (picture, fields) = value.split_once(':')?;
                Some((picture.parse().ok()?, scoped_zero_fields(fields, 8)?))
            }).collect()
        })).iter().find_map(|&(poc, settings)| (poc == picture).then_some(settings));
        return override_policy.or_else(baseline);
    }
    baseline()
}

pub(super) fn zero_residual_settings() -> Option<ZeroResidual> {
    crate::scoped_once!(Option<ZeroResidual>, || {
        let value = crate::preset::tuning_var("R122_ZERO_RESIDUAL").ok()?;
        let mut fields = value.split(',');
        let luma = fields.next()?.parse::<i64>().ok()?.clamp(0, 60);
        let chroma = fields.next()?.parse::<i64>().ok()?.clamp(0, 60);
        let roles = fields.next()?.parse::<u8>().ok()? & 12;
        let luma_structure = fields.next().and_then(|value| value.parse::<i64>().ok()).unwrap_or(8).clamp(0, 32);
        (roles != 0 && (luma != 0 || chroma != 0)).then_some(ZeroResidual {
            allowance: [luma, chroma],
            roles,
            luma_structure,
            local_mean_milli: local_omission_milli(),
            chroma_mean_milli: shared_chroma_omission_limit().or_else(|| {
                crate::preset::tuning_var("R375_COLOR_LOCAL").ok()
                    .and_then(|value| value.parse::<i64>().ok())
                    .map(|value| value.clamp(0, 3000))
            }),
        })
    })
}

impl ResidualRate {
    pub(super) fn for_plane(self, chroma: bool) -> Self {
        Self { chroma, ..self }
    }

    pub(super) fn group_candidate(self, side: usize, lambda: i64, hide_signs: bool) -> Option<crate::heic::residual::ResidualGroupSearch> {
        let policy = self.group_search
            .filter(|p| side >= p.min_side && p.planes & (1 << usize::from(self.chroma)) != 0)?;
        let (contexts, range) = live_residual_seed(self.chroma).unwrap_or_else(
            || (ResidualContexts::new(self.qp, hide_signs, self.predicted), 384),
        );
        Some(crate::heic::residual::ResidualGroupSearch {
            contexts, range, luma: !self.chroma, strength: policy.strength, lambda,
        })
    }

    pub(super) fn bits<const N: usize>(
        self, levels: &[[i32; N]; N], scan: Scan, skip: Option<bool>, hide_signs: bool,
        previous: i64, stats: CoefficientStats, only_dc: bool,
    ) -> i64 {
        let active = stats.bits;
        if N < self.min_side || self.planes & (1 << usize::from(self.chroma)) == 0 {
            return previous;
        }
        let bits = if self.live_mix != 0 {
            #[cfg(r358_live_dc)]
            let current = live_count_residual(levels, self.chroma, scan, skip, only_dc);
            #[cfg(not(r358_live_dc))]
            let current = live_residual_seed(self.chroma).map(|(contexts, range)| {
                count_residual(contexts, range, levels, !self.chroma, scan, skip, only_dc)
            });
            match current {
                Some(bits) if self.live_mix == 100 => bits,
                Some(bits) => {
                    let cold = self.syntax_bits(levels, scan, skip, hide_signs, only_dc, stats.groups);
                    let mix = i64::from(self.live_mix);
                    ((100 - mix) * cold + mix * bits + 50) / 100
                }
                None => self.syntax_bits(levels, scan, skip, hide_signs, only_dc, stats.groups),
            }
        } else if self.fast {
            coefficient_grid_rate(levels, scan, hide_signs) + i64::from(skip.is_some())
        } else if self.cache.levels != 0 || self.cache.report {
            self.cached_syntax_bits(levels, scan, skip, hide_signs, stats, only_dc)
        } else if self.short_table {
            self.short_residual_bits(levels, scan, skip, active, only_dc)
                .unwrap_or_else(|| self.syntax_bits(levels, scan, skip, hide_signs, only_dc, stats.groups))
        } else {
            self.syntax_bits(levels, scan, skip, hide_signs, only_dc, stats.groups)
        };
        ((previous * (100 - self.weight) + bits * self.weight + 50) / 100).max(1)
    }

    pub(super) fn syntax_bits<const N: usize>(
        self, levels: &[[i32; N]; N], scan: Scan, skip: Option<bool>, hide_signs: bool, only_dc: bool,
        groups: Option<std::num::NonZeroU64>,
    ) -> i64 {
        let prefixes = self.prefix_table.then(|| {
            residual_prefixes::<N>(self.qp, self.predicted, self.chroma, skip)
        }).flatten();
        if only_dc && let Some(row) = prefixes
            && let Some(&bits) = row.dc.get(levels[0][0].unsigned_abs() as usize)
        {
            return i64::from(bits);
        }
        static START: std::sync::OnceLock<[[[ResidualContexts; 52]; 2]; 2]> = std::sync::OnceLock::new();
        let state = START.get_or_init(|| std::array::from_fn(|predicted| {
            std::array::from_fn(|hiding| {
                std::array::from_fn(|qp| ResidualContexts::new(qp as u8, hiding != 0, predicted != 0))
            })
        }));
        let mut contexts = state[usize::from(self.predicted)][usize::from(hide_signs)][usize::from(self.qp)];
        let mut counter = Cabac::counter(SHORT_RANGE);
        contexts.write_block_with_prefix(&mut counter, levels, !self.chroma, scan, skip, only_dc,
            prefixes.map(|row| &*row.last), groups);
        counter.rounded_bits(SHORT_RANGE)
    }
}

pub(super) fn coefficient_grid_rate<const N: usize>(levels: &[[i32; N]; N], scan: Scan, hide_signs: bool) -> i64 {
    static ENTROPY: std::sync::OnceLock<[[i64; 17]; 17]> = std::sync::OnceLock::new();
    let map = ENTROPY.get_or_init(|| std::array::from_fn(|n| {
        std::array::from_fn(|k| {
            if k == 0 || k >= n { return 0; }
            let n = n as f64;
            let k = k as f64;
            (-8.0 * (k * (k / n).log2() + (n - k) * ((n - k) / n).log2())).round() as i64
        })
    }));
    let order = scan.groups(N / 4);
    let points = scan.points();
    let mut rate = 0i64;
    let mut found = false;
    for (group_index, &(gx, gy)) in order.iter().enumerate().rev() {
        let mut count = 0;
        let mut first = 16;
        let mut last = 0;
        for (index, (dx, dy)) in points.iter().copied().enumerate() {
            let level = levels[4 * gy + dy][4 * gx + dx].unsigned_abs();
            if level == 0 { continue; }
            first = first.min(index);
            last = index;
            count += 1;
            rate += 12 + 8 * i64::from(level.ilog2());
        }
        if count == 0 { continue; }
        let hidden = hide_signs && last - first >= 4;
        rate -= 8 * i64::from(hidden);
        if !found {
            let (last_x, last_y) = points[last];
            let pos_bits = |p: usize| if p < 3 { p + 1 } else { 2 * p.ilog2() as usize + 1 };
            rate += 8 * (pos_bits(last_x + 4 * gx) + pos_bits(last_y + 4 * gy)) as i64;
            rate += 5 * group_index as i64;
            rate += map[last][count - 1];
            found = true;
        } else {
            rate += map[16][count];
        }
    }
    ((rate + 4) / 8).max(1)
}
