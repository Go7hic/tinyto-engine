use super::*;

pub(super) struct PartitionReplayFrame {
    pub(super) poc: i32,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) cells: Vec<[i16; 4]>,
}

pub(super) fn partition_replay(poc: u8) -> Option<&'static PartitionReplayFrame> {
    static FRAMES: std::sync::OnceLock<Vec<PartitionReplayFrame>> = std::sync::OnceLock::new();
    FRAMES.get_or_init(|| read_p_motion("R142_REPLAY_P"))
        .iter().find(|frame| frame.poc == i32::from(poc))
}

pub(super) fn read_p_motion(key: &str) -> Vec<PartitionReplayFrame> {
        let Some(file) = crate::preset::tuning_var_os(key) else { return Vec::new(); };
        let data = std::fs::read(file).expect("read captured P motion");
        let mut frames = Vec::new();
        let mut tail = data.as_slice();
        while !tail.is_empty() {
            let word = |i: usize| i32::from_le_bytes(tail[i..i + 4].try_into().unwrap());
            let (width, height, poc) = (word(0) as usize, word(4) as usize, word(8));
            assert_eq!(width % 4 + height % 4, 0);
            let (field, rest) = tail[12..].split_at(width / 4 * (height / 4) * 8);
            let cells = field.chunks_exact(8).map(|cell| {
                std::array::from_fn(|i| i16::from_le_bytes([cell[2 * i], cell[2 * i + 1]]))
            }).collect();
            frames.push(PartitionReplayFrame { poc, width, height, cells });
            tail = rest;
        }
        frames
}

impl PartitionReplayFrame {
    pub(super) fn matching_vectors(&self, [x, y]: [usize; 2], side: usize, past: i32) -> Vec<Vector> {
        let mut counts = Vec::<(Vector, usize)>::new();
        let mut covered = 0;
        for row in (y..y + side).step_by(4) {
            for column in (x..x + side).step_by(4) {
                let [flags, reference, x, y] = self.cells[row / 4 * (self.width / 4) + column / 4];
                if flags & 1 == 0 || i32::from(reference) != past {
                    continue;
                }
                covered += 1;
                let vector = Vector { x, y };
                if let Some((_, count)) = counts.iter_mut().find(|(v, _)| *v == vector) {
                    *count += 1;
                } else {
                    counts.push((vector, 1));
                }
            }
        }
        if covered * 32 < side * side {
            return Vec::new();
        }
        counts.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        counts.into_iter().take(3).map(|(vector, _)| vector).collect()
    }
}

impl Contexts {
    pub(super) fn snapshot_inter_tree(&self, xy: [usize; 2], side: usize) -> Self {
        let mut contexts = self.residual_snapshot();
        contexts.predicted = self.predicted.as_ref().map(|context| PredictedContexts {
            skip: context.skip, mode: context.mode, horizontal_partition: context.horizontal_partition,
            equal_partition: context.equal_partition,
            motion: context.motion.as_ref().map(|motion| motion.for_count(xy, side)),
        });
        contexts
    }

    pub(super) fn count_inter_tree<T: Copy + Into<i32>>(
        &self,
        range: u16,
        picture: &Picture<'_, T>,
        xy: [usize; 2],
        side: usize,
        tree: &mut Tree,
        mut delta: Option<i32>,
    ) -> i64 {
        let mut contexts = self.snapshot_inter_tree(xy, side);
        let mut counter = Cabac::counter(range);
        contexts.tree(&mut counter, picture, xy[0], xy[1], side, tree, &mut delta);
        counter.rounded_bits(range)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn build_replay_partition(
        &self,
        reference: &Reference,
        parent: PastMotion,
        xy: [usize; 2],
        side: usize,
        min_side: usize,
        q: Quantization,
        from: Option<&PartitionReplayFrame>,
    ) -> Option<Tree> {
        if side == min_side {
            let mut best = self.make_temporal(reference, xy, side, parent.vector, q)?;
            if let Some(field) = from {
                let past = field.poc - self.p_distances[usize::from(parent.older)];
                for vector in field.matching_vectors(xy, side, past) {
                    if vector == parent.vector { continue; }
                    let Some(trial) = self.make_temporal(reference, xy, side, vector, q) else {
                        continue;
                    };
                    if trial.cost < best.cost {
                        best = trial;
                    }
                }
            }
            best.older = parent.older;
            return Some(Tree::Temporal(Box::new(best)));
        }
        let half = side / 2;
        let mut children = [None, None, None, None];
        for ((dx, dy), child) in CHILDREN.into_iter().zip(&mut children) {
            let child_xy = [xy[0] + dx * half, xy[1] + dy * half];
            *child = Some(Box::new(self.build_replay_partition(reference, parent, child_xy, half, min_side, q, from)?));
        }
        Some(Tree::Split(children))
    }

    pub(super) fn trace_inter_partitions(
        &mut self,
        tree: &mut Tree,
        [x, y]: [usize; 2],
        q: Quantization,
        contexts: &Contexts,
        range: u16,
        delta: Option<i32>,
        field: &PartitionReplayFrame,
    ) {
        let Tree::Temporal(unit) = tree else { return; };
        if !unit.coded() || unit.partition.is_some() || x + CTU > field.width || y + CTU > field.height {
            return;
        }
        debug_assert_eq!([field.width, field.height], [self.planes[0].width, self.planes[0].height]);
        let parent = PastMotion { vector: unit.vector, older: unit.older };
        let reference = if parent.older { self.older_reference } else { self.reference };
        let Some(reference) = reference else { return; };
        let errors = unit.errors;
        let expected = contexts.count_inter_tree(range, self, [x, y], CTU, tree, delta);
        let choices = [(CTU, true), (16, false), (16, true), (8, true)];
        let trials = choices.map(|(side, hardware)| {
            let mut trial = self.build_replay_partition(reference, parent, [x, y], CTU, side, q,
                hardware.then_some(field))?;
            // These trials contain only inter units and use uniform leaf depth.
            self.mark(x, y, CTU, [1; 4], (CTU / side).ilog2() as u8);
            let bits = contexts.count_inter_tree(range, self, [x, y], CTU, &mut trial, delta);
            self.mark(x, y, CTU, [1; 4], 0);
            Some((bits, partition_errors(&trial)))
        });
        eprintln!("P_PARTITION\t{:?}", (field.poc, x, y, expected, errors, trials));
    }
}

pub(super) fn partition_errors(tree: &Tree) -> [i64; 3] {
    match tree {
        Tree::Temporal(unit) => unit.errors,
        Tree::Leaf(unit) => unit.errors,
        Tree::Split(children) => children.iter().flatten().map(|child| partition_errors(child))
            .fold([0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i])),
        _ => unreachable!("expected coded partition candidate"),
    }
}
