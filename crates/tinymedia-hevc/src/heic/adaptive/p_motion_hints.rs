use super::*;

pub(super) fn p_motion_hints(poc: u8, size: [usize; 2]) -> Option<&'static PartitionReplayFrame> {
    static FIELDS: OnceLock<Vec<PartitionReplayFrame>> = OnceLock::new();
    FIELDS.get_or_init(|| read_p_motion("R304_P_HINT_FIELD")).iter()
        .find(|field| field.poc == i32::from(poc) && [field.width, field.height] == size)
}

#[derive(Clone, Copy)]
pub(super) struct PastHintPolicy {
    pub(super) shadow: bool,
    pub(super) report: bool,
    pub(super) allowance: i64,
    pub(super) minimum_side: usize,
}

pub(super) fn past_hint_policy() -> PastHintPolicy {
    crate::scoped_once!(PastHintPolicy, || PastHintPolicy {
        shadow: crate::preset::tuning_var("R304_P_HINT_MODE").as_deref() == Ok("observe"),
        report: crate::preset::tuning_var_os("R304_P_HINT_STATS").is_some(),
        allowance: crate::preset::tuning_var("R304_P_HINT_GUARD").ok()
            .and_then(|value| value.parse::<i64>().ok()).unwrap_or(0).clamp(0, 15),
        minimum_side: match crate::preset::tuning_var("R304_P_HINT_MIN").as_deref() {
            Ok("16") => 16,
            Ok("32") => 32,
            _ => 8,
        },
    })
}

pub(super) static P_HINT_COUNTS: [[AtomicU64; 4]; 3] =
    [const { [const { AtomicU64::new(0) }; 4] }; 3];
pub(super) static P_HINT_CHANGE: [[std::sync::atomic::AtomicI64; 4]; 3] =
    [const { [const { std::sync::atomic::AtomicI64::new(0) }; 4] }; 3];

pub(super) fn shadow_p_motion_stats() -> bool {
    past_hint_policy().report
}

pub(super) fn print_p_motion_hint_stats() {
    for (i, (counts, gains)) in P_HINT_COUNTS.iter().zip(&P_HINT_CHANGE).enumerate() {
        let counts = counts.each_ref().map(|value| value.load(Ordering::Relaxed));
        let gains = gains.each_ref().map(|value| value.load(Ordering::Relaxed));
        eprintln!("R304_P_HINTS\t{}\t{counts:?}\t{gains:?}", 8 << i);
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn try_p_motion_hints(
        &self, xy: [usize; 2], side: usize, q: Quantization, old: TemporalUnit,
    ) -> TemporalUnit {
        let Some(field) = self.p_motion_hints else { return old; };
        let policy = past_hint_policy();
        if side < policy.minimum_side || side > CTU || old.b_rectangles.is_some()
            || old.partition.as_ref().is_some_and(|part| part.motion_partition)
            || xy[0] + side > field.width || xy[1] + side > field.height
        {
            return old;
        }
        let past = PastMotion { older: old.older, vector: old.vector };
        let index = usize::from(past.older);
        let distance = self.p_distances[index];
        if distance <= 0 {
            return old;
        }
        let Some(reference) = self.past_reference(past) else { return old; };
        let display = replay_reference_position(2, field.poc, field.poc - distance);
        let vectors = field.matching_vectors(xy, side, display);
        let slot = (side.ilog2() - 3) as usize;
        let counts = &P_HINT_COUNTS[slot];
        let count = |i: usize| {
            if policy.report {
                counts[i].fetch_add(1, Ordering::Relaxed);
            }
        };
        count(0);
        let weighted = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
        let mut winner: Option<TemporalUnit> = None;
        for vector in vectors.into_iter().filter(|&v| v != past.vector) {
            count(1);
            let Some(mut trial) = self.make_temporal(reference, xy, side, vector, q) else { continue; };
            count(2);
            trial.older = past.older;
            let limit = winner.as_ref().map_or(old.cost, |current| current.cost);
            if trial.cost < limit
                && trial.errors[0] * 100 <= old.errors[0] * (100 + policy.allowance)
                && weighted(trial.errors) <= weighted(old.errors)
            {
                winner = Some(trial);
            }
        }
        let Some(trial) = winner else { return old; };
        count(3);
        if policy.report {
            let rate = |unit: &TemporalUnit| unit.cost - unit.errors.iter().sum::<i64>();
            let changes = [
                (rate(&old) - rate(&trial)) / q.lambda,
                trial.errors[0] - old.errors[0],
                trial.errors[1] - old.errors[1],
                trial.errors[2] - old.errors[2],
            ];
            for (total, value) in P_HINT_CHANGE[slot].iter().zip(changes) {
                total.fetch_add(value, Ordering::Relaxed);
            }
        }
        if policy.shadow { old } else { trial }
    }
}
