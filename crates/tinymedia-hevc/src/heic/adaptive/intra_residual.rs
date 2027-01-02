use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct IntraResidualPolicy {
    pub(super) planes: u8,
    pub(super) minimum_side: usize,
    pub(super) trim: i64,
    pub(super) shrink: i64,
    pub(super) weight: i64,
    pub(super) guard: i64,
    pub(super) group_strength: Option<i64>,
}

impl IntraResidualPolicy {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, IntraResidualPolicy)>, || {
            let value = crate::preset::tuning_var("R158_INTRA_RESIDUAL").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 15;
            Some((roles, Self::read(&mut fields)?))
        }))?;
        (roles & role != 0).then_some(policy)
    }

    pub(super) fn read(fields: &mut std::str::Split<'_, char>) -> Option<Self> {
        let planes = fields.next()?.parse::<u8>().ok()? & 7;
        let minimum_side = fields.next()?.parse::<usize>().ok()?;
        if !matches!(minimum_side, 4 | 8 | 16 | 32) || planes == 0 {
            return None;
        }
        let mut number = |minimum, maximum| {
            fields.next()?.parse::<i64>().ok().map(|v| v.clamp(minimum, maximum))
        };
        Some(Self {
            planes, minimum_side,
            trim: number(0, 400)?, shrink: number(0, 400)?,
            weight: number(100, 350)?, guard: number(1, 40)?,
            group_strength: number(1, 250),
        })
    }
}

#[cfg(r364_intra_size_policy)]
#[derive(Clone, Copy)]
pub(super) enum IntraLumaSizePolicy {
    Default,
    Disabled,
    Override(IntraResidualPolicy),
}

#[cfg(r364_intra_size_policy)]
pub(super) fn intra_luma_size_policy(
    normal: Option<IntraResidualPolicy>, side: usize,
) -> Option<IntraResidualPolicy> {
    let normal = normal?;
    let index = match side {
        16 => 0,
        32 => 1,
        _ => return Some(normal),
    };
    let policies = (&crate::scoped_once!([IntraLumaSizePolicy; 2], || ["R364_INTRA_LUMA16", "R364_INTRA_LUMA32"].map(|key| {
        let Ok(raw) = crate::preset::tuning_var(key) else { return IntraLumaSizePolicy::Default };
        if raw == "off" {
            return IntraLumaSizePolicy::Disabled;
        }
        IntraResidualPolicy::read(&mut raw.split(','))
            .filter(|policy| policy.planes == 1 && policy.minimum_side <= 16)
            .map_or(IntraLumaSizePolicy::Default, IntraLumaSizePolicy::Override)
    })));
    match policies[index] {
        IntraLumaSizePolicy::Default => Some(normal),
        IntraLumaSizePolicy::Disabled => None,
        IntraLumaSizePolicy::Override(policy) => Some(policy),
    }
}

#[cfg(r364_intra_rank)]
pub(super) fn intra32_ranking() -> u8 {
    crate::scoped_once!(u8, || match crate::preset::tuning_var("R364_INTRA32_RANK").as_deref() {
        Ok("staggered") => 1,
        Ok("two-phase") => 2,
        Ok("full-four") => 3,
        _ => 0,
    })
}
