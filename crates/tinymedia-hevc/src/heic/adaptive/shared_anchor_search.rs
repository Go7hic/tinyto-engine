use super::*;

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn reuse_anchor_vectors(
        &self,
        primary: [&Reference; 2],
        position: [usize; 2],
        side: usize,
        q: Quantization,
        base: &TemporalUnit,
        unidirectional: [[Option<Vector>; 2]; 2],
        audit: Option<&BSearchAudit>,
    ) -> Option<TemporalUnit> {
        if side < 16 || !base.coded() {
            return None;
        }
        let [Some(a), Some(b)] = unidirectional.map(|row| row[0]) else {
            return None;
        };
        let mut candidates = [BMotion::COLOCATED; 13];
        let mut len = 0;
        let mut add = |indices, vectors: [Vector; 2]| {
            if vectors[0] == vectors[1] && indices != [1, 1] {
                return;
            }
            candidates[len] = BMotion {
                lists: 3,
                indices,
                vectors,
            };
            len += 1;
        };
        add([1, 1], [b, a]);
        for (list, center) in [a, b].into_iter().enumerate() {
            let indices = if list == 0 { [0, 1] } else { [1, 0] };
            if let Some(other) = unidirectional[list][1] {
                add(indices, [center, other]);
                add(indices, [other, center]);
            }
            for [dx, dy] in [[-4, 0], [4, 0], [0, -4], [0, 4]] {
                let offset = Vector {
                    x: center.x.saturating_add(dx),
                    y: center.y.saturating_add(dy),
                };
                add(indices, [center, offset]);
            }
        }
        self.choose_b_motion_seed::<4>(
            primary,
            position,
            side,
            q,
            base,
            candidates.into_iter().take(len),
            0,
            audit,
        )
    }
}
