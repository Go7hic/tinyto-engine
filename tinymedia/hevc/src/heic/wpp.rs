//! HEVC Wavefront Parallel Processing (WPP) row buffer and atomic wavefront scheduler.

use std::{
    cell::UnsafeCell,
    mem::{ManuallyDrop, MaybeUninit},
    ops::{Index, IndexMut, Range, RangeFrom, RangeTo},
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Condvar, Mutex,
    },
};

/// Row-disjoint backing buffer that either owns a `Vec<T>` (`cap > 0`) or acts as a
/// non-owning shared view (`cap == 0`) during parallel WPP row execution.
///
/// Indexing creates references strictly to the accessed element or subrange, never to
/// the entire backing allocation, preserving aliasing soundness when concurrent WPP
/// workers write disjoint CTU rows and read completed upper rows via Acquire/Release.
pub(super) struct FrameBuf<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: `FrameBuf` transfers or shares raw backing memory across WPP threads under
// strict row-disjoint write and Acquire/Release cross-row read synchronization.
unsafe impl<T: Send> Send for FrameBuf<T> {}
unsafe impl<T: Sync> Sync for FrameBuf<T> {}

impl<T> Default for FrameBuf<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FrameBuf<T> {
    #[inline]
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling().as_ptr(),
            len: 0,
            cap: 0,
        }
    }

    #[inline]
    pub fn from_vec(vec: Vec<T>) -> Self {
        let mut vec = ManuallyDrop::new(vec);
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        Self { ptr, len, cap }
    }

    #[inline]
    pub fn into_vec(self) -> Vec<T> {
        let me = ManuallyDrop::new(self);
        if me.cap == 0 {
            debug_assert_eq!(me.len, 0, "cannot convert non-owning FrameBuf view into Vec");
            Vec::new()
        } else {
            // SAFETY: `ptr`, `len`, `cap` originated from `Vec::from_raw_parts` invariant in `from_vec`.
            unsafe { Vec::from_raw_parts(me.ptr, me.len, me.cap) }
        }
    }

    /// Create a non-owning view aliasing the same backing memory for a WPP worker.
    ///
    /// # Safety
    /// The owner must outlive all views, must not reallocate/drop while views exist,
    /// and concurrent accesses must be synchronized on disjoint elements.
    #[inline]
    pub unsafe fn borrow_shared(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            cap: 0,
        }
    }

    /// Create a non-owning view aliasing a `Vec<T>`'s backing memory for a WPP worker.
    ///
    /// # Safety
    /// The `Vec<T>` must not be moved, reallocated, read, or dropped while views exist,
    /// and concurrent writes through views must target disjoint elements.
    #[inline]
    pub unsafe fn borrow_vec(vec: &mut Vec<T>) -> Self {
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
            cap: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index < self.len {
            // SAFETY: `index < self.len` and element is initialized and synchronized.
            Some(unsafe { &*self.ptr.add(index) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: caller ensures no concurrent mutable access to overlapping elements.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: caller ensures exclusive access to the full buffer.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    #[inline]
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.as_mut_slice().fill(value);
    }
}

impl<T> FromIterator<T> for FrameBuf<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

impl<T> From<Vec<T>> for FrameBuf<T> {
    #[inline]
    fn from(vec: Vec<T>) -> Self {
        Self::from_vec(vec)
    }
}

impl<T: Clone> Clone for FrameBuf<T> {
    fn clone(&self) -> Self {
        Self::from_vec(self.as_slice().to_vec())
    }
}

impl<T> Drop for FrameBuf<T> {
    fn drop(&mut self) {
        if self.cap != 0 {
            // SAFETY: owned buffer created via `from_vec`.
            unsafe {
                drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
            }
        }
    }
}

impl<T> Index<usize> for FrameBuf<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.len);
        // SAFETY: bounds checked; creates reference strictly to element `index`.
        unsafe { &*self.ptr.add(index) }
    }
}

impl<T> IndexMut<usize> for FrameBuf<T> {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.len);
        // SAFETY: bounds checked; creates mutable reference strictly to element `index`.
        unsafe { &mut *self.ptr.add(index) }
    }
}

impl<T> Index<Range<usize>> for FrameBuf<T> {
    type Output = [T];
    #[inline(always)]
    fn index(&self, range: Range<usize>) -> &Self::Output {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: bounds checked; creates slice strictly for `range`.
        unsafe { std::slice::from_raw_parts(self.ptr.add(range.start), range.end - range.start) }
    }
}

impl<T> IndexMut<Range<usize>> for FrameBuf<T> {
    #[inline(always)]
    fn index_mut(&mut self, range: Range<usize>) -> &mut Self::Output {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: bounds checked; creates mutable slice strictly for `range`.
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(range.start), range.end - range.start)
        }
    }
}

impl<T> Index<RangeFrom<usize>> for FrameBuf<T> {
    type Output = [T];
    #[inline(always)]
    fn index(&self, range: RangeFrom<usize>) -> &Self::Output {
        assert!(range.start <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(range.start), self.len - range.start) }
    }
}

impl<T> Index<RangeTo<usize>> for FrameBuf<T> {
    type Output = [T];
    #[inline(always)]
    fn index(&self, range: RangeTo<usize>) -> &Self::Output {
        assert!(range.end <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr, range.end) }
    }
}

struct RowWaiter {
    waiting: AtomicUsize,
    mutex: Mutex<()>,
    cv: Condvar,
}

/// Lock-free atomic wavefront state for HEVC WPP CTU rows with zero-busy-wait Condvar fallback.
pub(super) struct WppSync<S: Copy> {
    rows: usize,
    cols: usize,
    initial: S,
    aborted: AtomicBool,
    row_done: Vec<AtomicUsize>,
    row_state_init: Vec<AtomicBool>,
    row_waiters: Vec<RowWaiter>,
    row_state: Vec<UnsafeCell<MaybeUninit<S>>>,
}

// SAFETY: `row_state[r]` is written once by row `r` before `row_state_init[r]` and `row_done[r]`
// publish with Release/SeqCst ordering, and only read by row `r + 1` after acquiring both.
unsafe impl<S: Copy + Send> Sync for WppSync<S> {}

impl<S: Copy> WppSync<S> {
    pub fn new(rows: usize, cols: usize, initial: S) -> Self {
        Self {
            rows,
            cols,
            initial,
            aborted: AtomicBool::new(false),
            row_done: (0..rows).map(|_| AtomicUsize::new(0)).collect(),
            row_state_init: (0..rows).map(|_| AtomicBool::new(false)).collect(),
            row_waiters: (0..rows)
                .map(|_| RowWaiter {
                    waiting: AtomicUsize::new(0),
                    mutex: Mutex::new(()),
                    cv: Condvar::new(),
                })
                .collect(),
            row_state: (0..rows)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
        }
    }

    pub fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        for waiter in &self.row_waiters {
            let _guard = waiter.mutex.lock().unwrap_or_else(|e| e.into_inner());
            waiter.cv.notify_all();
        }
    }

    #[inline]
    pub fn wait_above(&self, row: usize, col: usize) {
        if row == 0 {
            return;
        }
        let needed = (col + 2).min(self.cols);
        let above = &self.row_done[row - 1];
        if above.load(Ordering::Acquire) >= needed || self.aborted.load(Ordering::Acquire) {
            return;
        }
        for _ in 0..16 {
            std::hint::spin_loop();
            if above.load(Ordering::Acquire) >= needed || self.aborted.load(Ordering::Acquire) {
                return;
            }
        }
        let waiter = &self.row_waiters[row - 1];
        waiter.waiting.fetch_add(1, Ordering::SeqCst);
        let mut guard = waiter.mutex.lock().unwrap_or_else(|e| e.into_inner());
        while above.load(Ordering::Acquire) < needed && !self.aborted.load(Ordering::SeqCst) {
            guard = waiter.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        waiter.waiting.fetch_sub(1, Ordering::Release);
    }

    #[inline]
    pub fn load_row_start_state(&self, row: usize) -> S {
        if row == 0 || self.cols < 2 {
            return self.initial;
        }
        self.wait_above(row, 0);
        if self.aborted.load(Ordering::Acquire)
            || !self.row_state_init[row - 1].load(Ordering::Acquire)
        {
            return self.initial;
        }
        // SAFETY: `row_state_init[row - 1]` acquired true, which happened-after row `row - 1`
        // wrote `row_state[row - 1]`.
        unsafe { (*self.row_state[row - 1].get()).assume_init() }
    }

    #[inline]
    pub fn publish_ctu(&self, row: usize, col: usize, col1_state: Option<S>) {
        if col == 1 {
            if let Some(state) = col1_state {
                // SAFETY: exclusive writer for row `row`; visible to row `row + 1` after Release store below.
                unsafe {
                    (*self.row_state[row].get()).write(state);
                }
                self.row_state_init[row].store(true, Ordering::Release);
            }
        }
        self.row_done[row].store(col + 1, Ordering::SeqCst);
        let waiter = &self.row_waiters[row];
        if waiter.waiting.load(Ordering::SeqCst) != 0 {
            let _guard = waiter.mutex.lock().unwrap_or_else(|e| e.into_inner());
            waiter.cv.notify_all();
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
}

struct SyncOutputs<R>(Vec<UnsafeCell<MaybeUninit<R>>>);

// SAFETY: each index `row` is written exclusively by the single worker that claims `row`,
// and only read after all workers have joined.
unsafe impl<R: Send> Sync for SyncOutputs<R> {}

/// Execute `rows` WPP CTU rows with up to `workers` threads in wavefront order.
/// When `workers <= 1`, executes serially on the calling thread with zero spawning overhead.
pub(super) fn run_wpp_wavefront<S, R, W, Init, Run>(
    rows: usize,
    cols: usize,
    workers: usize,
    initial_state: S,
    init_worker: Init,
    run_row: Run,
) -> Vec<R>
where
    S: Copy + Send,
    R: Send,
    Init: Fn() -> W + Sync,
    Run: Fn(usize, &WppSync<S>, &mut W) -> R + Sync,
{
    let sync = WppSync::new(rows, cols, initial_state);
    let active_workers = workers.clamp(1, rows.max(1));
    if active_workers <= 1 {
        let mut worker = init_worker();
        return (0..rows).map(|row| run_row(row, &sync, &mut worker)).collect();
    }

    let next_row = AtomicUsize::new(0);
    let outputs = SyncOutputs(
        (0..rows)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
    );
    let tuning = crate::preset::current_tuning();
    let sync_ref = &sync;
    let next_ref = &next_row;
    let outputs_ref = &outputs;
    let init_ref = &init_worker;
    let run_ref = &run_row;

    struct RowAbortGuard<'a, S: Copy> {
        sync: &'a WppSync<S>,
        row: usize,
    }
    impl<S: Copy> Drop for RowAbortGuard<'_, S> {
        fn drop(&mut self) {
            if self.sync.row_done[self.row].load(Ordering::Acquire) < self.sync.cols {
                self.sync.abort();
            }
        }
    }

    std::thread::scope(|scope| {
        for _ in 1..active_workers {
            let tuning = tuning.clone();
            scope.spawn(move || {
                let _guard = crate::preset::enter_tuning_scope(tuning);
                let mut worker = init_ref();
                loop {
                    let row = next_ref.fetch_add(1, Ordering::AcqRel);
                    if row >= rows {
                        break;
                    }
                    let _row_guard = RowAbortGuard { sync: sync_ref, row };
                    let result = run_ref(row, sync_ref, &mut worker);
                    // SAFETY: `row` is uniquely claimed by this worker.
                    unsafe {
                        (*outputs_ref.0[row].get()).write(result);
                    }
                }
            });
        }
        // Run worker 0 on the calling thread (already in the active TuningScope).
        let mut worker = init_ref();
        loop {
            let row = next_ref.fetch_add(1, Ordering::AcqRel);
            if row >= rows {
                break;
            }
            let _row_guard = RowAbortGuard { sync: sync_ref, row };
            let result = run_ref(row, sync_ref, &mut worker);
            unsafe {
                (*outputs_ref.0[row].get()).write(result);
            }
        }
    });

    outputs
        .0
        .into_iter()
        .map(|cell| {
            // SAFETY: every row `0..rows` was claimed and initialized before scope exit.
            unsafe { cell.into_inner().assume_init() }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavefront_matches_serial_dependencies_across_worker_counts() {
        let rows = 17usize;
        let cols = 23usize;
        let run = |workers: usize| {
            let grid = FrameBuf::from_vec(vec![0u64; rows * cols]);
            let grid_ref = &grid;
            let row_sums = run_wpp_wavefront(
                rows,
                cols,
                workers,
                13u64,
                || unsafe { grid_ref.borrow_shared() },
                |row, sync, buf| {
                    let mut state = sync.load_row_start_state(row);
                    let mut sum = 0u64;
                    for col in 0..cols {
                        if col > 0 {
                            sync.wait_above(row, col);
                        }
                        let left = if col > 0 { buf[row * cols + col - 1] } else { 0 };
                        let above = if row > 0 { buf[(row - 1) * cols + col] } else { 0 };
                        let above_right = if row > 0 && col + 1 < cols {
                            buf[(row - 1) * cols + col + 1]
                        } else {
                            0
                        };
                        let val = state
                            .wrapping_mul(31)
                            .wrapping_add(left)
                            .wrapping_add(above)
                            .wrapping_add(above_right)
                            .wrapping_add((row * 97 + col * 13 + 7) as u64);
                        buf[row * cols + col] = val;
                        state = val ^ (state >> 3);
                        sum = sum.wrapping_add(val);
                        sync.publish_ctu(row, col, (col == 1).then_some(state));
                    }
                    sum
                },
            );
            (grid.into_vec(), row_sums)
        };
        let expected = run(1);
        for workers in [2, 4, 6] {
            assert_eq!(run(workers), expected, "mismatch with {workers} workers");
        }
    }
}
