use super::*;

#[derive(Clone, Copy, Default)]
pub(in crate::heic) struct BlockCopies {
    pub still: u16,
    pub shifted: u16,
}

impl BlockCopies {
    pub fn mask(self) -> u16 {
        self.still | self.shifted
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScrollReference {
    None,
    Seeded,
    Tracking { seeded: bool },
}

pub(super) struct BWorkerPool {
    pub(super) free: AtomicI16,
    pub(super) workers: u8,
    pub(super) caller_largest: bool,
    pub(super) trace: bool,
    pub(super) forks: AtomicU8,
    pub(super) denied: AtomicU8,
    pub(super) peak: AtomicU8,
}

impl BWorkerPool {
    pub(super) fn new(workers: u8) -> Self {
        Self::with_callers(workers, 1)
    }

    pub(super) fn with_callers(workers: u8, callers: u8) -> Self {
        assert!(callers <= workers && workers >= 1);
        Self {
            free: AtomicI16::new(i16::from(workers) - i16::from(callers)),
            workers,
            caller_largest: crate::preset::tuning_var_os("R213_B_CALLER_LARGEST").is_some(),
            trace: crate::preset::tuning_var_os("R213_B_TRACE").is_some(),
            forks: AtomicU8::new(0),
            denied: AtomicU8::new(0),
            peak: AtomicU8::new(callers),
        }
    }

    pub(super) fn acquire_caller(&self) -> StageCaller<'_> {
        let prev = self.free.fetch_sub(1, Relaxed);
        if self.trace {
            let used = (i16::from(self.workers) - prev + 1).clamp(0, i16::from(u8::MAX)) as u8;
            self.peak.fetch_max(used, Relaxed);
        }
        StageCaller(self)
    }

    pub(super) fn release_caller_while<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Reacquire<'a>(&'a BWorkerPool);
        impl Drop for Reacquire<'_> {
            fn drop(&mut self) {
                self.0.free.fetch_sub(1, Relaxed);
            }
        }
        self.free.fetch_add(1, Relaxed);
        let _reacquire = Reacquire(self);
        f()
    }

    pub(super) fn try_borrow_worker(&self) -> Option<BWorker<'_>> {
        match self
            .free
            .fetch_update(Relaxed, Relaxed, |available| (available > 0).then_some(available - 1))
        {
            Ok(available) => {
                if self.trace {
                    self.forks.fetch_add(1, Relaxed);
                    let used =
                        (i16::from(self.workers) - available + 1).clamp(0, i16::from(u8::MAX)) as u8;
                    self.peak.fetch_max(used, Relaxed);
                }
                Some(BWorker(self))
            }
            Err(_) => {
                if self.trace {
                    self.denied.fetch_add(1, Relaxed);
                }
                None
            }
        }
    }

    pub(super) fn report(&self, first: u8, last: u8) {
        if self.trace {
            eprintln!("B_WORKERS {first} {last} {} {} {}",
                self.forks.load(Relaxed), self.denied.load(Relaxed), self.peak.load(Relaxed));
        }
    }
}

pub(super) struct StageCaller<'a>(pub(super) &'a BWorkerPool);

impl Drop for StageCaller<'_> {
    fn drop(&mut self) {
        self.0.free.fetch_add(1, Relaxed);
    }
}

pub(super) struct BWorker<'a>(pub(super) &'a BWorkerPool);

impl Drop for BWorker<'_> {
    fn drop(&mut self) {
        self.0.free.fetch_add(1, Relaxed);
    }
}

/// Deadlock-free idle-thread cache for recursive `encode_b_range` forks.
/// Keeps each thread's `ScopedTuningCache` TLS entries warm across frames and GOPs
/// without ever capping concurrency or blocking when all cached threads are busy.
pub(super) mod b_fork_pool {
    use std::cell::UnsafeCell;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    const MAX_IDLE_THREADS: usize = 8;

    struct Job {
        invoke: unsafe fn(*const ()),
        ctx: *const (),
        tuning: Option<Arc<crate::preset::TuningTable>>,
        done: Arc<(Mutex<bool>, Condvar)>,
    }

    // SAFETY: `join` blocks in `JoinGuard::drop` until `done` is set, so `ctx`
    // outlives every access on the worker thread even if the local branch panics.
    unsafe impl Send for Job {}

    struct WorkerSlot {
        state: Mutex<Option<Job>>,
        cv: Condvar,
    }

    static IDLE: OnceLock<Mutex<Vec<Arc<WorkerSlot>>>> = OnceLock::new();

    fn idle_pool() -> &'static Mutex<Vec<Arc<WorkerSlot>>> {
        IDLE.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_IDLE_THREADS)))
    }

    fn worker_loop(slot: Arc<WorkerSlot>) {
        loop {
            let job = {
                let mut guard = slot.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = guard.take() {
                        break job;
                    }
                    guard = slot.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            };
            {
                let _tuning_scope = crate::preset::enter_tuning_scope(job.tuning);
                // SAFETY: `job.ctx` stays live until `job.done` is signaled below.
                unsafe { (job.invoke)(job.ctx) };
            }
            {
                let (lock, cv) = &*job.done;
                let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
                *finished = true;
                cv.notify_one();
            }
            let mut idle = idle_pool().lock().unwrap_or_else(|e| e.into_inner());
            if idle.len() < MAX_IDLE_THREADS {
                idle.push(Arc::clone(&slot));
            } else {
                return;
            }
        }
    }

    struct TaskBox<F, T> {
        func: UnsafeCell<Option<F>>,
        out: UnsafeCell<Option<std::thread::Result<T>>>,
    }

    struct JoinGuard {
        done: Arc<(Mutex<bool>, Condvar)>,
    }

    impl Drop for JoinGuard {
        fn drop(&mut self) {
            let (lock, cv) = &*self.done;
            let mut finished = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*finished {
                finished = cv.wait(finished).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    /// Execute `remote` on a cached worker thread (inheriting `current_tuning()`)
    /// concurrently with `local` on the calling thread, joining before return.
    pub(in crate::heic::video) fn join<A, B, FA, FB>(remote: FA, local: FB) -> (A, B)
    where
        FA: FnOnce() -> A + Send,
        A: Send,
        FB: FnOnce() -> B,
    {
        unsafe fn run_box<F, T>(ptr: *const ())
        where
            F: FnOnce() -> T,
        {
            // SAFETY: `TaskBox` is exclusively accessed by the worker between dispatch
            // and signaling `done`.
            let bx = unsafe { &*ptr.cast::<TaskBox<F, T>>() };
            let f = unsafe { (*bx.func.get()).take().unwrap() };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            unsafe { *bx.out.get() = Some(res) };
        }

        let task_box = TaskBox {
            func: UnsafeCell::new(Some(remote)),
            out: UnsafeCell::new(None),
        };
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let job = Job {
            invoke: run_box::<FA, A>,
            ctx: std::ptr::from_ref(&task_box).cast::<()>(),
            tuning: crate::preset::current_tuning(),
            done: Arc::clone(&done),
        };

        let existing = {
            let mut idle = idle_pool().lock().unwrap_or_else(|e| e.into_inner());
            idle.pop()
        };
        if let Some(slot) = existing {
            let mut state = slot.state.lock().unwrap_or_else(|e| e.into_inner());
            *state = Some(job);
            slot.cv.notify_one();
        } else {
            let slot = Arc::new(WorkerSlot {
                state: Mutex::new(Some(job)),
                cv: Condvar::new(),
            });
            let worker_slot = Arc::clone(&slot);
            std::thread::spawn(move || worker_loop(worker_slot));
        }

        let join_guard = JoinGuard { done };
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(local));
        drop(join_guard);

        // SAFETY: Worker has signaled `done == true` under the mutex, so it will never
        // touch `task_box` again.
        let remote_res = unsafe { (*task_box.out.get()).take().expect("worker produced outcome") };
        match (remote_res, local_res) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(p), _) => std::panic::resume_unwind(p),
            (_, Err(p)) => std::panic::resume_unwind(p),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum BParallelism<'a> {
    Depth(u8),
    Workers(u8),
    Shared(&'a BWorkerPool),
}

impl<'a> BParallelism<'a> {
    pub(super) const SERIAL: Self = Self::Workers(1);

    pub(super) fn split(self, left: usize, right: usize) -> Option<[Self;2]> {
        if left <= 1 || right <= 1 { return None; }
        match self {
            Self::Depth(n) if n > 0 => Some([Self::Depth(n - 1); 2]),
            Self::Workers(n) if n > 1 => {
                let [l,r] = [left-1,right-1];
                let slots = usize::from(n).min(l+r);
                let lower = slots.saturating_sub(r).max(1);
                let upper = l.min(slots - 1);
                let for_left = ((slots*l + (l+r)/2) / (l+r)).clamp(lower,upper);
                Some([Self::Workers(for_left as u8), Self::Workers((slots-for_left) as u8)])
            }
            Self::Shared(_) => Some([self; 2]),
            _ => None,
        }
    }

    pub(super) fn fork(self, left: usize, right: usize) -> Option<([Self; 2], Option<BWorker<'a>>)> {
        let children = self.split(left, right)?;
        let permit = match self {
            Self::Shared(pool) => Some(pool.try_borrow_worker()?),
            _ => None,
        };
        Some((children, permit))
    }
}

#[cfg(test)]
#[test]
fn b_parallel_worker_division_respects_scratch_and_frame_limits() {
    for slots in 1..=8 {
        for left in 1..=16 {
            for right in 1..=16 {
                match BParallelism::Workers(slots).split(left,right) {
                    Some([BParallelism::Workers(a),BParallelism::Workers(b)]) => {
                        assert!(a > 0 && b > 0);
                        assert!(usize::from(a) < left && usize::from(b) < right);
                        assert_eq!(usize::from(a+b),usize::from(slots).min(left+right-2));
                    }
                    None => assert!(slots == 1 || left == 1 || right == 1),
                    _ => panic!("worker schedule became a depth schedule"),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BAncestors<'a> {
    pub(super) pictures: [Option<(u8, &'a Reference)>; MAX_B_ANCESTORS],
}

impl<'a> BAncestors<'a> {
    pub(super) fn with(mut self, poc: u8, picture: &'a Reference) -> Self {
        *self.pictures.iter_mut().find(|entry| entry.is_none()).unwrap() = Some((poc, picture));
        self
    }

    pub(super) fn advance_forward(self, root: u8, poc: u8, picture: &'a Reference) -> Self {
        let most_recent = self.pictures.iter().flatten().map(|&(at, _)| at)
            .filter(|&at| at < poc && at >= root).max();
        let mut remaining = Self::default();
        for (at, decoded) in self.pictures.into_iter().flatten() {
            // The root may be needed by the next interval. The immediately
            // preceding B and the new B are the two nearest past candidates.
            if at == root || at > poc || Some(at) == most_recent {
                remaining = remaining.with(at, decoded);
            }
        }
        remaining.with(poc, picture)
    }

    pub(super) fn around(self, current: u8) -> (BReferenceSet, [Option<&'a Reference>; 2]) {
        let mut pictures = [[None; MAX_B_ANCESTORS]; 2];
        let mut counts = [0; 2];
        for (poc, picture) in self.pictures.into_iter().flatten() {
            assert_ne!(poc, current);
            let list = usize::from(poc > current);
            pictures[list][counts[list]] = Some((poc.abs_diff(current), picture));
            counts[list] += 1;
        }
        for (list, count) in pictures.iter_mut().zip(counts) {
            list[..count].sort_by_key(|entry| entry.unwrap().0);
        }
        (BReferenceSet {
            distances: pictures.map(|list| list.map(|entry| entry.map_or(0, |pair| pair.0))),
            active: counts.map(|n| n.min(2) as u8),
            second_is_past: false,
        }, pictures.map(|list| list[1].map(|pair| pair.1)))
    }
}

pub(super) type ReorderedSamples = Vec<(usize, Vec<u8>)>;

/// Relative Y, Cb and Cr quantization changes for the three inter picture roles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupQuantization {
    pub anchor: [i8; 3],
    pub retained: [i8; 3],
    pub disposable: [i8; 3],
}

impl GroupQuantization {
    pub(crate) fn valid(self) -> bool {
        [self.anchor, self.retained, self.disposable].into_iter().flatten()
            .all(|offset| (-4..=4).contains(&offset))
    }

    pub(super) fn for_b(self, reference: bool) -> [i8; 3] {
        if reference { self.retained } else { self.disposable }
    }

    pub(super) fn changes_chroma(self) -> bool {
        [self.anchor, self.retained, self.disposable].iter().any(|offsets| offsets[1..] != [0; 2])
    }
}

impl std::str::FromStr for GroupQuantization {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let error = "expected bounded Y:Cb:Cr/Y:Cb:Cr/Y:Cb:Cr group offsets";
        let mut roles = value.split('/');
        let mut offsets = || {
            let mut fields = roles.next().ok_or(error)?.split(':');
            let mut result = [0; 3];
            for offset in &mut result {
                *offset = fields.next().and_then(|field| field.parse::<i8>().ok()).ok_or(error)?;
            }
            if fields.next().is_some() { return Err(error); }
            Ok(result)
        };
        let result = Self { anchor: offsets()?, retained: offsets()?, disposable: offsets()? };
        if roles.next().is_some() || !result.valid() { return Err(error); }
        Ok(result)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReorderedGroup<'a> {
    pub frames: &'a [&'a [u8]],
    pub following: &'a [&'a [u8]],
    pub filter_following: Option<&'a [u8]>,
    pub previous_poc: u8,
    pub depth: u8,
    pub sizes: [i8; 2],
    pub hierarchy: bool,
    pub planned_span: bool,
    pub quantizer_span: Option<u8>,
    pub anchor_qp_offset: Option<i8>,
    pub group_quantization: GroupQuantization,
    pub nominal_span: u8,
    pub estimate_at_anchor_qp: bool,
    pub terminal_disposable_qp: i8,
    pub previous_luma: Option<&'a [u8]>,
    pub end_of_input: bool,
}

pub(super) struct GroupReferences {
    pub(super) recent: Reference,
    pub(super) older: Option<(u8, Reference)>,
    pub(super) carried_b: bool,
}

#[derive(Clone, Copy)]
pub(super) struct AnchorQuantization {
    pub(super) span: u8,
    pub(super) short: bool,
    pub(super) qp: u8,
    pub(super) nominal_qp: u8,
    pub(super) low_delay: Option<LowDelayAnchor>,
    pub(super) use_p: bool,
    pub(super) compound: bool,
    pub(super) planned_short_delta: i8,
}

#[derive(Clone, Copy)]
pub(super) struct BGroupQuantization {
    pub(super) picture_base: u8,
    pub(super) base: u8,
    pub(super) disposable_step: i8,
    pub(super) group: GroupQuantization,
}

impl BGroupQuantization {
    pub(super) fn new(base: u8, delta: i8, terminal: bool, terminal_step: i8, group: GroupQuantization) -> Self {
        Self {
            picture_base: base,
            base: base.saturating_add_signed(delta).min(51),
            disposable_step: if terminal { terminal_step } else { 0 },
            group,
        }
    }

    pub(super) fn for_picture(self, retained_or_carried: bool) -> u8 {
        if retained_or_carried {
            self.base
        } else {
            self.base.saturating_add_signed(self.disposable_step).min(51)
        }
    }

    pub(super) fn for_pyramid(self, retained_or_carried: bool) -> u8 {
        if retained_or_carried {
            self.picture_base
        } else {
            self.picture_base.saturating_add_signed(self.disposable_step).min(51)
        }
    }
}
