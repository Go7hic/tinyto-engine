use super::*;

use std::cell::Cell;

pub(super) type ReplayCell = [i16; 7];

pub(super) struct BMotionField {
    pub(super) size: [usize; 2],
    pub(super) frames: std::collections::BTreeMap<u8, Vec<ReplayCell>>,
}

impl BMotionField {
    pub(super) fn load() -> Option<Self> {
        let path = crate::preset::tuning_var_os("R152_MOTION_FIELD")?;
        let data = std::fs::read(path).expect("read B motion replay field");
        let word = |frame: &[u8], at| u32::from_le_bytes(frame[at..at + 4].try_into().unwrap());
        let size = [word(&data, 0) as usize, word(&data, 4) as usize];
        let cells = size.map(|n| n.div_ceil(4)).into_iter().product::<usize>();
        let span = 12 + cells * 14;
        assert_eq!(data.len() % span, 0);
        let frames = data
            .chunks_exact(span)
            .map(|frame| {
                assert_eq!([word(frame, 0) as usize, word(frame, 4) as usize], size);
                let poc = u8::try_from(word(frame, 8)).unwrap();
                let cells = frame[12..]
                    .chunks_exact(14)
                    .map(|v| std::array::from_fn(|i| i16::from_le_bytes([v[2 * i], v[2 * i + 1]])))
                    .collect::<Vec<_>>();
                (poc, cells)
            })
            .collect();
        Some(Self { size, frames })
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReplayPolicy {
    pub(super) commit: bool,
    pub(super) coverage: usize,
    pub(super) limit: usize,
    pub(super) roles: u8,
    pub(super) strict: bool,
    pub(super) detail: bool,
}

impl ReplayPolicy {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<ReplayPolicy>, || {
            let value = crate::preset::tuning_var("R152_MOTION_AUDIT").ok()?;
            let mut args = value.split(',');
            let commit = args.next()? == "commit";
            let coverage = args.next()?.parse::<usize>().ok()?.clamp(5, 100);
            let limit = args.next()?.parse::<usize>().ok()?.clamp(1, 4);
            let roles = args.next()?.parse::<u8>().ok()?;
            let strict = args.next() == Some("strict");
            let detail = crate::preset::tuning_var("R152_MOTION_DETAIL").as_deref() == Ok("1");
            Some(Self {
                commit,
                coverage,
                limit,
                roles,
                strict,
                detail,
            })
        })
    }
}

pub(super) fn motion_study_blocks() -> Option<&'static [[usize; 3]]> {
    static BLOCKS: std::sync::OnceLock<Option<Vec<[usize; 3]>>> = std::sync::OnceLock::new();
    BLOCKS.get_or_init(|| {
        let path = crate::preset::tuning_var_os("R180_MOTION_CUS")?;
        let raw = std::fs::read_to_string(path).expect("read B motion study blocks");
        let mut blocks = raw.lines().map(|line| {
            let mut values = line.split_ascii_whitespace();
            let block = std::array::from_fn(|_| values.next().unwrap().parse().unwrap());
            assert!(values.next().is_none());
            block
        }).collect::<Vec<[usize; 3]>>();
        blocks.sort_unstable();
        blocks.dedup();
        Some(blocks)
    }).as_deref()
}

pub(super) struct BReplayPicture {
    pub(super) poc: u8,
    pub(super) policy: ReplayPolicy,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) cells: &'static [ReplayCell],
    pub(super) stats: std::cell::RefCell<[[ReplayStats; 2]; 3]>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct ReplayStats {
    pub(super) regions: u64,
    pub(super) matches: u64,
    pub(super) same: u64,
    pub(super) offered: [u64; 3],
    pub(super) wins: [u64; 3],
    pub(super) saving: [i64; 3],
    pub(super) y_delta: [i64; 3],
    pub(super) capped: u64,
    pub(super) costs_exceed_incumbent: [u64; 3],
    pub(super) fails_native_distortion_limit: [u64; 3],
}

#[derive(Clone, Copy)]
pub(super) struct ReplayMotion {
    pub(super) motion: BMotion,
    pub(super) stage: u8,
}

pub(super) struct BSearchAudit {
    pub(super) candidates: [Cell<Option<ReplayMotion>>; 4],
}

pub(super) fn mark_b_search(audit: Option<&BSearchAudit>, motion: BMotion, stage: u8) {
    if !cfg!(r152_motion_audit) {
        return;
    }
    let Some(audit) = audit else {
        return;
    };
    for item in &audit.candidates {
        if let Some(mut value) = item.get() {
            if value.stage < stage && same_replay_motion(value.motion, motion) {
                value.stage = stage;
                item.set(Some(value));
            }
        }
    }
}

pub(super) fn same_replay_motion(a: BMotion, b: BMotion) -> bool {
    a.lists == b.lists
        && (0..2)
            .all(|l| !a.uses(l) || a.indices[l] == b.indices[l] && a.vectors[l] == b.vectors[l])
}

#[cfg(r355_reference_motion)]
pub(super) fn use_reference_lists() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R355_REFERENCE_LISTS").as_deref() == Ok("1"))
}

#[cfg(r355_reference_motion)]
pub(super) fn replay_reference_lists(cell: ReplayCell, poc: u8, distances: [[i32; 2]; 2]) -> Option<BMotion> {
    let [flags, first, second, ax, ay, bx, by] = cell;
    let pictures = [first, second];
    let vectors = [Vector { x: ax, y: ay }, Vector { x: bx, y: by }];
    for order in [[0, 1], [1, 0]] {
        let mut motion = BMotion { lists: 0, indices: [0; 2], vectors: [Vector::ZERO; 2] };
        let mut valid = true;
        for (entry, list) in order.into_iter().enumerate() {
            if flags & (1 << entry) == 0 { continue; }
            let distance = i32::from(poc) - i32::from(pictures[entry]);
            let slot = distances[list].iter().position(|&candidate| candidate != 0 && candidate == distance);
            let Some(index) = slot else { valid = false; break; };
            motion.lists |= 1 << list;
            motion.indices[list] = index as u8;
            motion.vectors[list] = vectors[entry];
        }
        if valid && motion.lists != 0 { return Some(motion); }
    }
    None
}

#[cfg(all(test, r355_reference_motion))]
#[test]
fn replay_keeps_two_past_references_in_their_active_lists() {
    let cell = [7, 48, 46, 2, -1, 5, 1];
    let motion = replay_reference_lists(cell, 56, [[8, 0], [10, 0]]).unwrap();
    assert_eq!(motion.lists, 3);
    assert_eq!(motion.vectors, [Vector { x: 2, y: -1 }, Vector { x: 5, y: 1 }]);
    let reversed = replay_reference_lists(cell, 56, [[10, 0], [8, 0]]).unwrap();
    assert_eq!(reversed.vectors, [motion.vectors[1], motion.vectors[0]]);
    assert!(replay_reference_lists(cell, 56, [[8, 10], [0, 0]]).is_none());
    let single = replay_reference_lists([1, 48, 0, 3, 1, 0, 0], 56, [[0, 0], [10, 8]]).unwrap();
    assert_eq!((single.lists, single.indices), (2, [0, 1]));
}

impl BReplayPicture {
    pub(super) fn new(poc: u8, size: [usize; 2], role: u8) -> Option<Self> {
        static FIELD: std::sync::OnceLock<Option<BMotionField>> = std::sync::OnceLock::new();
        let policy = ReplayPolicy::get().filter(|p| p.roles & role != 0)?;
        let field = FIELD
            .get_or_init(BMotionField::load)
            .as_ref()
            .filter(|f| f.size == size)?;
        let cells = field.frames.get(&poc)?;
        Some(Self {
            poc,
            policy,
            width: size[0],
            height: size[1],
            cells,
            stats: std::cell::RefCell::default(),
        })
    }

    pub(super) fn motion(&self, cell: ReplayCell, distances: [[i32; 2]; 2]) -> Option<BMotion> {
        #[cfg(r355_reference_motion)]
        if use_reference_lists() {
            return replay_reference_lists(cell, self.poc, distances);
        }
        let [flags, past, future, ax, ay, bx, by] = cell;
        let mut candidate = BMotion {
            lists: 0,
            indices: [0; 2],
            vectors: [Vector::ZERO; 2],
        };
        for (entry, (reference, vector)) in [
            (past, Vector { x: ax, y: ay }),
            (future, Vector { x: bx, y: by }),
        ]
        .into_iter()
        .enumerate()
        {
            if flags & (1 << entry) == 0 {
                continue;
            }
            let distance = i32::from(self.poc) - i32::from(reference);
            if distance == 0 {
                return None;
            }
            let list = usize::from(distance < 0);
            let index = distances[list].iter().position(|&v| v == distance)?;
            if candidate.uses(list) {
                return None;
            }
            candidate.lists |= 1 << list;
            candidate.indices[list] = index as u8;
            candidate.vectors[list] = vector;
        }
        (candidate.lists != 0).then_some(candidate)
    }

    pub(super) fn candidates(
        &self,
        [x, y]: [usize; 2],
        side: usize,
        distances: [[i32; 2]; 2],
        search: bool,
    ) -> Option<BSearchAudit> {
        let bin = side.ilog2() as usize - 3;
        self.stats.borrow_mut()[bin][usize::from(search)].regions += 1;
        if motion_study_blocks().is_some_and(|blocks| {
            side != 16 || blocks.binary_search(&[usize::from(self.poc), x, y]).is_err()
        }) || x + side > self.width || y + side > self.height {
            return None;
        }
        let mut counts: Vec<(BMotion, usize)> = Vec::with_capacity(4);
        for row in (y..y + side).step_by(4) {
            let start = (row / 4) * self.width.div_ceil(4);
            for col in (x..x + side).step_by(4) {
                let Some(motion) = self.motion(self.cells[start + col / 4], distances) else {
                    continue;
                };
                if let Some(entry) = counts.iter_mut().find(|entry| entry.0 == motion) {
                    entry.1 += 1;
                } else {
                    counts.push((motion, 1));
                }
            }
        }
        counts.retain(|(_, n)| 1600 * *n >= self.policy.coverage * side * side);
        if counts.is_empty() {
            return None;
        }
        counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        self.stats.borrow_mut()[bin][usize::from(search)].matches += 1;
        Some(BSearchAudit {
            candidates: std::array::from_fn(|i| {
                Cell::new(
                    counts
                        .get(i)
                        .filter(|_| i < self.policy.limit)
                        .map(|&(motion, _)| ReplayMotion { motion, stage: 0 }),
                )
            }),
        })
    }

    pub(super) fn report(&self) {
        for (side, classes) in [8, 16, 32].into_iter().zip(self.stats.borrow().iter()) {
            for (searched, s) in classes.iter().enumerate() {
                eprintln!(
                    "R152_AUDIT\t{}\t{side}\t{searched}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}\t{:?}\t{}",
                    self.poc,
                    s.regions,
                    s.matches,
                    s.same,
                    s.offered,
                    s.wins,
                    s.saving,
                    s.y_delta,
                    s.capped
                );
                if motion_study_blocks().is_some() {
                    eprintln!(
                        "R180_RATE\t{}\t{side}\t{searched}\t{:?}\t{:?}",
                        self.poc, s.costs_exceed_incumbent, s.fails_native_distortion_limit,
                    );
                }
            }
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn test_b_replay(
        &self,
        primary: [&Reference; 2],
        xy: [usize; 2],
        side: usize,
        q: Quantization,
        old: &TemporalUnit,
        searched: bool,
        audit: &BSearchAudit,
    ) -> Option<TemporalUnit> {
        let replay = self.b_replay.as_ref().unwrap();
        let mut stats = replay.stats.borrow_mut();
        let stats = &mut stats[side.ilog2() as usize - 3][usize::from(searched)];
        let mut winner = None;
        let mut ceiling = old.cost;
        for item in audit.candidates.iter().filter_map(Cell::get) {
            let motion = item.motion;
            if same_replay_motion(motion, old.b_motion()) {
                stats.same += 1;
                continue;
            }
            let stage = usize::from(item.stage);
            stats.offered[stage] += 1;
            let refs = self.selected_b_references(primary, motion.indices);
            let Some(candidate) =
                self.solve_b_motion(refs, xy, side, q, old, motion, false, old.cost)
            else {
                if motion_study_blocks().is_some() {
                    // Retry only rejected diagnostic candidates with the same
                    // rate ceiling. This distinguishes its distortion guard
                    // from its prediction, transform and rate feasibility.
                    let mut relaxed = old.clone();
                    relaxed.errors = [1_000_000_000; 3];
                    if self.solve_b_motion(refs, xy, side, q, &relaxed, motion, false, old.cost).is_some() {
                        stats.fails_native_distortion_limit[stage] += 1;
                    } else {
                        stats.costs_exceed_incumbent[stage] += 1;
                    }
                }
                continue;
            };
            if replay.policy.strict && candidate.errors.iter().zip(old.errors).any(|(&x, y)| x > y)
            {
                stats.capped += 1;
                continue;
            }
            stats.wins[stage] += 1;
            stats.saving[stage] += old.cost - candidate.cost;
            stats.y_delta[stage] += candidate.errors[0] - old.errors[0];
            if replay.policy.detail {
                let args = |value: BMotion| {
                    let [a, b] = value.vectors;
                    [
                        i32::from(value.lists),
                        i32::from(value.indices[0]),
                        i32::from(value.indices[1]),
                        i32::from(a.x),
                        i32::from(a.y),
                        i32::from(b.x),
                        i32::from(b.y),
                    ]
                };
                eprintln!(
                    "R152_WIN\t{}\t{}\t{}\t{side}\t{stage}\t{:?}\t{:?}\t{}\t{}",
                    replay.poc,
                    xy[0],
                    xy[1],
                    args(old.b_motion()),
                    args(motion),
                    old.cost - candidate.cost,
                    candidate.errors[0] - old.errors[0]
                );
            }
            if candidate.cost < ceiling {
                ceiling = candidate.cost;
                winner = Some(candidate);
            }
        }
        if replay.policy.commit { winner } else { None }
    }
}
