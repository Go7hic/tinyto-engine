use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct BSkipPolicy {
    pub(super) second: bool,
    pub(super) late: bool,
    pub(super) strict: bool,
    pub(super) luma_limit: Option<i64>,
    pub(super) protect_low_pass: bool,
}

impl BSkipPolicy {
    pub(super) fn for_picture(poc: u8, role: u8, depth: u8, distances: Option<[[i32; 2]; 2]>) -> Self {
        type Scope = (BSkipPolicy, u8, Option<u8>, Option<u32>, Option<Vec<u8>>);
        let (policy, roles, picture, maximum_span, pictures) = (&crate::scoped_once!(Scope, || {
            let mode = crate::preset::tuning_var("R345_B_SKIP").unwrap_or_default();
            let policy = Self {
                second: matches!(mode.as_str(), "second" | "both"),
                late: matches!(mode.as_str(), "strict" | "guarded" | "both"),
                strict: mode == "strict",
                luma_limit: crate::preset::tuning_var("R345_B_SKIP_LUMA").ok()
                    .and_then(|v| v.parse::<i64>().ok()).map(|v| v.clamp(0, 35)),
                protect_low_pass: crate::preset::tuning_var("R345_B_SKIP_LOW_PASS").as_deref() == Ok("1"),
            };
            let roles = crate::preset::tuning_var("R345_B_SKIP_ROLES").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
            let picture = crate::preset::tuning_var("R345_B_SKIP_PICTURE").ok().and_then(|v| v.parse().ok());
            let maximum_span = crate::preset::tuning_var("R346_B_SKIP_MAX_SPAN").ok().and_then(|v| v.parse().ok());
            let pictures = crate::preset::tuning_var("R346_B_SKIP_PICTURES").ok().map(|v| {
                v.split(',').map(|p| p.parse().expect("B skip picture position")).collect()
            });
            (policy, roles, picture, maximum_span, pictures)
        }));
        let within_span = maximum_span.is_none_or(|maximum| {
            distances.is_some_and(|[[past, _], [other, _]]| {
                let span = if other > 0 { past.unsigned_abs().max(other as u32) } else { past.abs_diff(other) };
                span <= maximum
            })
        });
        if depth == 8 && role & roles != 0 && within_span && picture.is_none_or(|position| position == poc)
            && pictures.as_ref().is_none_or(|list| list.contains(&poc))
        {
            *policy
        } else {
            Self::default()
        }
    }
}

#[repr(usize)]
pub(super) enum BSkipEvent {
    Early,
    EarlyWon,
    Second,
    SecondWon,
    Late,
    LateWon,
}

pub(super) struct BSkipTrace {
    pub(super) poc: u8,
    pub(super) role: u8,
    pub(super) preview: bool,
}

std::thread_local! {
    static B_SKIP_COUNTS: std::cell::Cell<[[u32; 6]; 3]> = const { std::cell::Cell::new([[0; 6]; 3]) };
}

impl BSkipTrace {
    pub(super) fn enabled() -> bool {
        crate::scoped_once!(bool, || crate::preset::tuning_var("R345_B_SKIP_TRACE").as_deref() == Ok("1"))
    }

    pub(super) fn begin(poc: u8, role: u8, preview: bool) -> Option<Self> {
        Self::enabled().then(|| {
            B_SKIP_COUNTS.set([[0; 6]; 3]);
            Self { poc, role, preview }
        })
    }

    pub(super) fn note(side: usize, event: BSkipEvent) {
        if Self::enabled() && matches!(side, 8 | 16 | 32) {
            let index = (side.ilog2() - 3) as usize;
            let mut counts = B_SKIP_COUNTS.get();
            counts[index][event as usize] += 1;
            B_SKIP_COUNTS.set(counts);
        }
    }
}

impl Drop for BSkipTrace {
    fn drop(&mut self) {
        eprintln!("R345_SKIP\t{}\t{}\t{}\t{:?}", self.poc, self.role, u8::from(self.preview), B_SKIP_COUNTS.get());
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn skip_preserves_low_pass<const N: usize>(&self, [x, y]: [usize; 2], old: &[u8], new: &[u8]) -> bool {
        luma_low_pass_loss(&self.planes[0].source_block::<N>(x,y), old, new) <= 0
    }

    pub(super) fn try_b_skip_against_coded(&self, xy: [usize; 2], side: usize, q: Quantization,
                                old: &TemporalUnit) -> Option<TemporalUnit> {
        if !self.b_skip_policy.late || !self.bidirectional || self.b_weight != 8
            || !old.coded() || !matches!(side, 8 | 16 | 32)
        {
            return None;
        }
        let motions = self.b_spatial_merge(xy, side)?;
        let mut policy = same_motion_policy();
        if self.b_skip_policy.strict {
            policy.luma = 0;
            policy.chroma = 0;
            policy.chroma_bias = 0;
        }
        if let Some(limit) = self.b_skip_policy.luma_limit {
            policy.luma = policy.luma.min(limit);
        }
        BSkipTrace::note(side, BSkipEvent::Late);
        let prior_rate_cost = old.cost - old.errors.iter().sum::<i64>();
        let mut best: Option<TemporalUnit> = None;
        for (index, between) in motions.into_iter().take(self.b_merge_count).enumerate() {
            if index > 0 && between == motions[0] {
                continue;
            }
            let rate_units = 1 + index as i64;
            let rate_gain = prior_rate_cost - rate_units * q.lambda;
            if rate_gain <= 0 {
                continue;
            }
            let past = PastMotion::default();
            let Some((reference, predictions)) = self.inter_prediction_for_motion(xy, side, past, between) else {
                continue;
            };
            let decision = SameMotionDecision {
                policy, old, predictions, rate_units, rate_gain,
                cost_ceiling: best.as_ref().map_or(old.cost, |unit| unit.cost),
            };
            if let Some((samples, errors, cost)) = self.guard_skip_samples(reference, xy, side, q, decision) {
                if self.b_skip_policy.protect_low_pass {
                    let old = &old.samples[0];
                    let new = &samples[0];
                    let retained = match side {
                        8 => self.skip_preserves_low_pass::<8>(xy, old, new),
                        16 => self.skip_preserves_low_pass::<16>(xy, old, new),
                        32 => self.skip_preserves_low_pass::<32>(xy, old, new),
                        _ => unreachable!(),
                    };
                    if !retained {
                        continue;
                    }
                }
                let mut unit = past_skip(past, samples, errors, cost);
                unit.vector = between.vectors[0];
                unit.future = between.vectors[1];
                unit.lists = between.lists;
                unit.b_indices = between.indices;
                best = Some(unit);
            }
        }
        if best.is_some() {
            BSkipTrace::note(side, BSkipEvent::LateWon);
        }
        best
    }
}
