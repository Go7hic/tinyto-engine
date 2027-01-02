use super::*;

#[derive(Clone, Copy)]
pub(super) struct KeyTransformSearch {
    pub(super) depth: u8,
    pub(super) modes: usize,
    pub(super) minimum_side: usize,
    pub(super) allowance: i64,
}

impl KeyTransformSearch {
    pub(super) fn configured() -> Option<Self> {
        crate::scoped_once!(Option<KeyTransformSearch>, || {
            let setting = crate::preset::tuning_var("R252_KEY_TU").ok()?;
            Self::read(setting.split(','))
        })
    }

    pub(super) fn read(mut fields: std::str::Split<'_, char>) -> Option<Self> {
        let depth = fields.next()?.parse::<u8>().ok()?.clamp(1, 2);
        let modes = fields.next()?.parse::<usize>().ok()?.clamp(1, 4);
        let minimum_side = fields.next()?.parse::<usize>().ok()?;
        let allowance = fields.next()?.parse::<i64>().ok()?.clamp(0, 2_000);
        (matches!(minimum_side, 8 | 16 | 32) && fields.next().is_none())
            .then_some(Self { depth, modes, minimum_side, allowance })
    }

    pub(super) fn inter() -> Option<(u8, Self)> {
        crate::scoped_once!(Option<(u8, KeyTransformSearch)>, || {
            let setting = crate::preset::tuning_var("R271_INTER_INTRA_TU").ok()?;
            let mut fields = setting.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            Some((roles, Self::read(fields)?))
        })
    }

    pub(super) fn for_inter_picture(role: u8, poc: u8) -> Option<Self> {
        let (roles, policy) = Self::inter()?;
        if roles & role == 0 {
            return None;
        }
        let pictures = (&crate::scoped_once!(Option<[bool; 256]>, || {
            let value = crate::preset::tuning_var("R271_INTER_INTRA_PICTURES").ok()?;
            let mut selected = [false; 256];
            for item in value.split(',') {
                selected[usize::from(item.parse::<u8>().expect("inter intra picture number"))] = true;
            }
            Some(selected)
        }));
        pictures.as_ref().is_none_or(|selected| selected[usize::from(poc)]).then_some(policy)
    }
}

pub(super) fn video_intra_transform_depth() -> u8 {
    let key = KeyTransformSearch::configured().map_or(1, |policy| policy.depth);
    let inter = KeyTransformSearch::inter().map_or(1, |(_, policy)| policy.depth);
    key.max(inter)
}

pub(super) fn deep_key_finalists() -> Option<u32> {
    crate::scoped_once!(Option<u32>, || {
        crate::preset::tuning_var("R255_KEY_FINALISTS").ok()?.parse::<u32>().ok()
            .filter(|count| (1..=3).contains(count))
    })
}

pub(super) fn sao_role_allowed(role: u8) -> bool {
    let roles = (&crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R252_SAO_ROLES").ok().and_then(|value| value.parse().ok()).unwrap_or(15)
    }));
    roles & role != 0
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn choose_key_transform(
        &mut self, [x, y]: [usize; 2], side: usize, q: Quantization, mpm: [u8; 3],
        modes: &[u8], policy: KeyTransformSearch, best: &mut CodingUnit, saved: &mut [Vec<i16>; 3],
    ) {
        if best.cost <= q.lambda * (side * side) as i64 / 3 {
            return;
        }
        let finalists = (policy.depth > 1).then(deep_key_finalists).flatten();
        if finalists.is_some() {
            let shallow = KeyTransformSearch { depth: 1, ..policy };
            self.choose_key_transform([x, y], side, q, mpm, modes, shallow, best, saved);
        }
        self.save(x, y, side, saved);
        let previous_mode = best.luma.first();
        let mut tried = 0u64;
        let mut rejected = false;
        let mode_count = policy.modes.min(modes.len());
        for mode in std::iter::once(previous_mode).chain(modes[..mode_count].iter().copied()) {
            if finalists.is_some_and(|count| tried.count_ones() >= count) {
                break;
            }
            let mask = 1 << mode;
            if tried & mask != 0 || policy.depth == 1 && best.luma.first() == mode
                && matches!(best.transform, TransformTree::Split { .. })
            {
                continue;
            }
            tried |= mask;
            let explicit = self.choose_chroma_mode(x / 2, y / 2, side / 2, mode);
            let chroma = chroma_mode(mode, explicit);
            let luma = IntraMode { value: mode, predicted: mpm };
            let initial_cost = q.lambda * (4 + luma.bits() + 2 * i64::from(explicit.is_some()));
            let max_errors = (policy.allowance > 0).then(|| std::array::from_fn(|i| {
                let plane_side = side >> usize::from(i != 0);
                best.errors[i] + (plane_side * plane_side) as i64 * policy.allowance / 1000
            }));
            if let Some(trial) = self.split_transform_to_depth(
                [x, y], side, [mode, chroma], q, initial_cost, best.cost, max_errors, policy.depth,
            ) {
                *best = CodingUnit {
                    luma: LumaModes::Whole(luma), explicit_chroma: explicit, transform: trial.tree,
                    cost: trial.cost, errors: trial.errors,
                };
                self.save(x, y, side, saved);
                rejected = false;
            } else if cfg!(r255_intra_search) {
                // Every new split clears this unit. Chroma direction scoring
                // reads only the neighbours outside the unit.
                rejected = true;
            } else {
                self.restore(x, y, side, saved);
            }
        }
        if rejected {
            self.restore(x, y, side, saved);
        }
    }
}
