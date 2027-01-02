use super::*;

pub(super) type BShortlists = [[Option<(u32, [Vector; 2])>; 3]; 3];

#[derive(Clone, Copy)]
pub(super) struct BSearchEntry {
    pub(super) generation: u64,
    pub(super) seed: Option<BMotion>,
    pub(super) curves: BShortlists,
}

#[derive(Default)]
pub(super) struct BRetrySearch {
    pub(super) slots: [Vec<std::cell::Cell<Option<BSearchEntry>>>; 3],
    pub(super) generation: u64,
    pub(super) active: bool,
    pub(super) retry: bool,
}

impl BRetrySearch {
    pub(super) fn begin(&mut self, possible_retry: bool) {
        self.active = possible_retry && crate::scoped_once!(bool, || {
            crate::preset::tuning_var("R121_LEAF_CACHE").as_deref() == Ok("1")
        });
        self.retry = false;
        if self.active {
            self.generation = self.generation.wrapping_add(1);
            if self.generation == 0 {
                for slots in &mut self.slots {
                    slots.clear();
                }
            }
        }
    }

    pub(super) fn prepare(&mut self, stride: usize, rows: usize) {
        if !self.active { return; }
        for (i, slots) in self.slots.iter_mut().enumerate() {
            let side = 8 << i;
            slots.resize_with(stride.div_ceil(side) * rows.div_ceil(side), || std::cell::Cell::new(None));
        }
    }

    pub(super) fn shortlist(
        &self, x: usize, y: usize, side: usize, stride: usize,
        seed: Option<BMotion>, search: impl FnOnce() -> BShortlists,
    ) -> BShortlists {
        let index = y / side * stride.div_ceil(side) + x / side;
        let slot = &self.slots[(side.ilog2() - 3) as usize][index];
        if self.retry {
            if let Some(entry) = slot.get().filter(|item| item.generation == self.generation && item.seed == seed) {
                return entry.curves;
            }
        }
        let curves = search();
        slot.set(Some(BSearchEntry { generation: self.generation, seed, curves }));
        curves
    }
}
