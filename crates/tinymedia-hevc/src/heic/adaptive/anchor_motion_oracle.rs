use super::*;

pub(super) fn anchor_motion_oracle(poc: u8) -> Option<&'static PartitionReplayFrame> {
    static FIELDS: std::sync::OnceLock<Vec<PartitionReplayFrame>> = std::sync::OnceLock::new();
    FIELDS
        .get_or_init(|| read_p_motion("R164_P_ORACLE"))
        .iter()
        .find(|field| field.poc == i32::from(poc))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn trace_anchor_motion(
        &self,
        tree: &mut Tree,
        [x, y]: [usize; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        delta: Option<i32>,
        field: &PartitionReplayFrame,
    ) {
        if x + CTU > field.width || y + CTU > field.height {
            return;
        }
        let (kind, incumbent, was_split, errors) = match tree {
            Tree::Temporal(unit) if unit.partition.is_none() => (
                "inter",
                Some(PastMotion {
                    vector: unit.vector,
                    older: unit.older,
                }),
                unit.transform.is_some(),
                unit.errors,
            ),
            Tree::Leaf(unit) => ("intra", None, false, unit.errors),
            _ => return,
        };
        let pos = [x, y];
        let mut baseline = None;
        for (index, reference) in [self.reference, self.older_reference]
            .into_iter()
            .enumerate()
        {
            let Some(reference) = reference else {
                continue;
            };
            let native_poc = field.poc - self.p_distances[index];
            let reference_poc = replay_reference_position(2, field.poc, native_poc);
            let older = index != 0;
            let matching = field.matching_vectors(pos, CTU, reference_poc);
            for vector in matching {
                let same_reference = incumbent.is_some_and(|m| m.older == older);
                if incumbent.is_some_and(|m| same_reference && m.vector == vector) {
                    continue;
                }
                let Some(mut unit) = self.p_fixed_motion(reference, pos, CTU, q, vector) else {
                    continue;
                };
                if was_split && !self.p_fixed_split(&mut unit, reference, pos, CTU, q, false) {
                    continue;
                }
                unit.older = older;
                let change: [i64; 3] = std::array::from_fn(|c| unit.errors[c] - errors[c]);
                let before = *baseline.get_or_insert_with(|| {
                    contexts.count_inter_tree(range, self, pos, CTU, tree, delta)
                });
                let mut candidate = Tree::Temporal(Box::new(unit));
                let after = contexts.count_inter_tree(range, self, pos, CTU, &mut candidate, delta);
                eprintln!(
                    "R164_P_ORACLE\t{}\t{x}\t{y}\t{kind}\t{}\t{before}\t{}\t{}\t{}\t{}",
                    field.poc,
                    u8::from(same_reference),
                    before - after,
                    change[0],
                    change[1],
                    change[2],
                );
            }
        }
    }
}
