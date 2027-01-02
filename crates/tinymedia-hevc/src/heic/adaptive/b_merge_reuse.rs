use super::*;

pub(super) fn reuse_b_merge_solve() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R331_MERGE_REUSE").as_deref() == Ok("1"))
}

pub(super) struct BMergeTrace {
    pub(super) poc: u8,
    pub(super) preview: bool,
}

std::thread_local! {
    static B_MERGE_COUNTS: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) fn trace_b_merge() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R331_MERGE_TRACE").as_deref() == Ok("1"))
}

impl BMergeTrace {
    pub(super) fn begin(poc: u8, preview: bool) -> Option<Self> {
        trace_b_merge().then(|| {
            B_MERGE_COUNTS.set([0; 2]);
            Self { poc, preview }
        })
    }

    pub(super) fn note(index: usize) {
        if trace_b_merge() {
            B_MERGE_COUNTS.with(|counts| {
                let mut values = counts.get();
                values[index] += 1;
                counts.set(values);
            });
        }
    }
}

impl Drop for BMergeTrace {
    fn drop(&mut self) {
        let [solved, reused] = B_MERGE_COUNTS.get();
        eprintln!("R331_MERGE\t{}\t{}\t{solved}\t{reused}", self.poc, u8::from(self.preview));
    }
}
