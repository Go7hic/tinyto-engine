//! HEVC video pictures with one short-term reference.

use std::{
    num::NonZeroU8,
    sync::{
        atomic::{AtomicBool, AtomicI16, AtomicU8, Ordering::Relaxed},
        Arc, Condvar, Mutex, OnceLock,
    },
};

use super::{
    adaptive::{
        self, cell_shift, AdaptiveOptions, KeyframeRefinement, PictureScratch, Reference,
        BReferenceSet, ReferenceSearch, ReferenceSet, ReferenceTracking, SliceMode, CHILDREN, CTU,
        MAX_B_ANCESTORS, MIN_CU,
    },
    bits::Bits,
    cabac::{Cabac, Context},
    encode::{
        configuration, finish_slice_header, level_picture_slots, picture_sample,
        picture_sample_wpp, validate, EncodeOptions, VIDEO_POC_BITS,
    },
    motion::{p_merge_limit, vertical_shift},
    Color, WriteError,
};

// H.265 Tables 9-7 and 9-9, initType 1 (P slice).
pub(super) const P_SPLIT_CU: [u8; 3] = [107, 139, 126];
pub(super) const P_CU_SKIP: [u8; 3] = [197, 185, 201];
const MOTION_QP_REDUCTION: u8 = 8;
const SCROLL_START_QP_REDUCTION: u8 = MOTION_QP_REDUCTION + 7;
const SCROLL_SEED_QP_REDUCTION: u8 = 13;
const SCROLL_PREVIEW_MIN_QP: u8 = 27;
const SCROLL_ROW_CAP_MIN_QP: u8 = 30;
const SCROLL_EDGE_TAPER_QP: u8 = 34;
const COLOR_SCROLL_MAX_QP: u8 = 38;
const COLOR_SCROLL_DETAIL_GATE_QP: u8 = 33;
const COLOR_SCROLL_VERTICAL_DETAIL_LIMIT: usize = 80;
const SCROLL_EDGE_QP_LIMIT: u8 = 24;

#[derive(Clone, Copy, Default)]
pub(super) struct BlockCopies {
    pub still: u16,
    pub shifted: u16,
}

impl BlockCopies {
    pub fn mask(self) -> u16 {
        self.still | self.shifted
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScrollReference {
    None,
    Seeded,
    Tracking { seeded: bool },
}

struct BWorkerPool {
    free: AtomicI16,
    workers: u8,
    caller_largest: bool,
    trace: bool,
    forks: AtomicU8,
    denied: AtomicU8,
    peak: AtomicU8,
}

impl BWorkerPool {
    fn new(workers: u8) -> Self {
        Self::with_callers(workers, 1)
    }

    fn with_callers(workers: u8, callers: u8) -> Self {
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

    fn acquire_caller(&self) -> StageCaller<'_> {
        let prev = self.free.fetch_sub(1, Relaxed);
        if self.trace {
            let used = (i16::from(self.workers) - prev + 1).clamp(0, i16::from(u8::MAX)) as u8;
            self.peak.fetch_max(used, Relaxed);
        }
        StageCaller(self)
    }

    fn release_caller_while<R>(&self, f: impl FnOnce() -> R) -> R {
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

    fn try_borrow_worker(&self) -> Option<BWorker<'_>> {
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

    fn report(&self, first: u8, last: u8) {
        if self.trace {
            eprintln!("B_WORKERS {first} {last} {} {} {}",
                self.forks.load(Relaxed), self.denied.load(Relaxed), self.peak.load(Relaxed));
        }
    }
}

struct StageCaller<'a>(&'a BWorkerPool);

impl Drop for StageCaller<'_> {
    fn drop(&mut self) {
        self.0.free.fetch_add(1, Relaxed);
    }
}

struct BWorker<'a>(&'a BWorkerPool);

impl Drop for BWorker<'_> {
    fn drop(&mut self) {
        self.0.free.fetch_add(1, Relaxed);
    }
}

/// Deadlock-free idle-thread cache for recursive `encode_b_range` forks.
/// Keeps each thread's `ScopedTuningCache` TLS entries warm across frames and GOPs
/// without ever capping concurrency or blocking when all cached threads are busy.
mod b_fork_pool {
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
    pub(super) fn join<A, B, FA, FB>(remote: FA, local: FB) -> (A, B)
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
enum BParallelism<'a> {
    Depth(u8),
    Workers(u8),
    Shared(&'a BWorkerPool),
}

impl<'a> BParallelism<'a> {
    const SERIAL: Self = Self::Workers(1);

    fn split(self, left: usize, right: usize) -> Option<[Self;2]> {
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

    fn fork(self, left: usize, right: usize) -> Option<([Self; 2], Option<BWorker<'a>>)> {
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
struct BAncestors<'a> {
    pictures: [Option<(u8, &'a Reference)>; MAX_B_ANCESTORS],
}

impl<'a> BAncestors<'a> {
    fn with(mut self, poc: u8, picture: &'a Reference) -> Self {
        *self.pictures.iter_mut().find(|entry| entry.is_none()).unwrap() = Some((poc, picture));
        self
    }

    fn advance_forward(self, root: u8, poc: u8, picture: &'a Reference) -> Self {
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

    fn around(self, current: u8) -> (BReferenceSet, [Option<&'a Reference>; 2]) {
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

type ReorderedSamples = Vec<(usize, Vec<u8>)>;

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

    fn for_b(self, reference: bool) -> [i8; 3] {
        if reference { self.retained } else { self.disposable }
    }

    fn changes_chroma(self) -> bool {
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

struct GroupReferences {
    recent: Reference,
    older: Option<(u8, Reference)>,
    carried_b: bool,
}

#[derive(Clone, Copy)]
struct AnchorQuantization {
    span: u8,
    short: bool,
    qp: u8,
    nominal_qp: u8,
    low_delay: Option<LowDelayAnchor>,
    use_p: bool,
    compound: bool,
    planned_short_delta: i8,
}

#[derive(Clone, Copy)]
struct BGroupQuantization {
    picture_base: u8,
    base: u8,
    disposable_step: i8,
    group: GroupQuantization,
}

impl BGroupQuantization {
    fn new(base: u8, delta: i8, terminal: bool, terminal_step: i8, group: GroupQuantization) -> Self {
        Self {
            picture_base: base,
            base: base.saturating_add_signed(delta).min(51),
            disposable_step: if terminal { terminal_step } else { 0 },
            group,
        }
    }

    fn for_picture(self, retained_or_carried: bool) -> u8 {
        if retained_or_carried {
            self.base
        } else {
            self.base.saturating_add_signed(self.disposable_step).min(51)
        }
    }

    fn for_pyramid(self, retained_or_carried: bool) -> u8 {
        if retained_or_carried {
            self.picture_base
        } else {
            self.picture_base.saturating_add_signed(self.disposable_step).min(51)
        }
    }
}

/// In-encoder reconstructed quality summary computed directly from the
/// bit-exact decoded reference planes (zero external decoder required).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QualityStats {
    pub frames: u32,
    pub psnr_y: f64,
    pub psnr_cb: f64,
    pub psnr_cr: f64,
    pub min_psnr_y: f64,
    pub min_psnr_cb: f64,
    pub min_psnr_cr: f64,
    pub idr_psnr_y: f64,
    pub ssim_y: f64,
    pub min_ssim_y: f64,
    /// Mean SSIMULACRA2 score across sampled non-IDR frames (Tinyto's perceptual metric).
    pub ssimulacra2: Option<f64>,
    /// Minimum SSIMULACRA2 score across sampled non-IDR frames.
    pub min_ssimulacra2: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct FrameQuality {
    psnr_y: f64,
    psnr_cb: f64,
    psnr_cr: f64,
    ssim_y: f64,
    ssimulacra2: Option<f64>,
    is_idr: bool,
}

#[derive(Default)]
struct QualityAccumulator {
    totals: QualityTotals,
    frames: std::collections::BTreeMap<(u32, u8), FrameQuality>,
    gop: u32,
    measure_ssimulacra2: bool,
    cache: Option<Arc<super::ScoreCache>>,
    submitted_s2: u32,
    completed_s2: u32,
}

struct S2Job {
    gop: u32,
    poc: u8,
    src_y: Vec<u8>,
    src_cb: Vec<u8>,
    src_cr: Vec<u8>,
    rec_y: Vec<u8>,
    rec_cb: Vec<u8>,
    rec_cr: Vec<u8>,
    w: usize,
    h: usize,
}

struct QualityState {
    acc: Mutex<QualityAccumulator>,
    s2_done_cv: Condvar,
    cancelled: AtomicBool,
}

struct S2Worker {
    tx: Option<std::sync::mpsc::SyncSender<S2Job>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Bounded asynchronous SSIMULACRA2 tracker (`sync_channel(1)`, single background thread).
/// Overlaps expensive perceptual scoring with subsequent encoding while strictly capping
/// in-flight frame buffers (<= 2 compact YUV420 frames, ~12 MiB max at 1080p) and
/// preventing concurrent duplicate SSIMULACRA2 working sets on GOP 1.
struct QualityTracker {
    state: Arc<QualityState>,
    worker: Mutex<Option<S2Worker>>,
}

impl Drop for QualityTracker {
    fn drop(&mut self) {
        self.state.cancelled.store(true, Relaxed);
        if let Some(mut worker) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            drop(worker.tx.take());
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

fn copy_plane_compact(src: &[u8], w: usize, h: usize, stride: usize) -> Vec<u8> {
    if stride == w {
        src[..w * h].to_vec()
    } else {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            out.extend_from_slice(&src[y * stride..y * stride + w]);
        }
        out
    }
}

impl QualityTracker {
    fn new(measure_ssimulacra2: bool, cache: Option<Arc<super::ScoreCache>>) -> Self {
        Self {
            state: Arc::new(QualityState {
                acc: Mutex::new(QualityAccumulator {
                    measure_ssimulacra2,
                    cache,
                    ..QualityAccumulator::default()
                }),
                s2_done_cv: Condvar::new(),
                cancelled: AtomicBool::new(false),
            }),
            worker: Mutex::new(None),
        }
    }

    fn next_gop(&self) -> u32 {
        let mut guard = self.state.acc.lock().unwrap();
        // No more frames can arrive for the previous GOP. If an async
        // sample is still pending, leave its entry for the next barrier.
        guard.fold_completed();
        guard.gop += 1;
        guard.gop
    }

    fn record_frame(
        &self,
        gop: u32,
        poc: u8,
        source: [&[u8]; 3],
        recon: &Reference,
        [w, h]: [usize; 2],
        stride: usize,
        is_idr: bool,
    ) {
        let fq = measure_frame_psnr_ssim(source, recon, [w, h], stride, is_idr);
        let (sample_s2, cache) = {
            let mut guard = self.state.acc.lock().unwrap();
            let sample_s2 = guard.measure_ssimulacra2
                && !is_idr
                && w >= 8
                && h >= 8
                && (poc % 8 == 5 || (gop == 1 && poc == 3));
            guard.insert(gop, poc, fq);
            if sample_s2 {
                guard.submitted_s2 += 1;
            }
            (sample_s2, sample_s2.then(|| guard.cache.clone()).flatten())
        };
        if !sample_s2 {
            return;
        }
        let [rec_y, rec_cb, rec_cr] = recon.planes();
        let cw = w >> 1;
        let ch = h >> 1;
        let c_stride = stride >> 1;
        let job = S2Job {
            gop,
            poc,
            src_y: source[0][..w * h].to_vec(),
            src_cb: source[1][..cw * ch].to_vec(),
            src_cr: source[2][..cw * ch].to_vec(),
            rec_y: copy_plane_compact(rec_y, w, h, stride),
            rec_cb: copy_plane_compact(rec_cb, cw, ch, c_stride),
            rec_cr: copy_plane_compact(rec_cr, cw, ch, c_stride),
            w,
            h,
        };
        let tx = {
            let mut worker_guard = self.worker.lock().unwrap();
            let worker = worker_guard.get_or_insert_with(|| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<S2Job>(1);
                let state = Arc::clone(&self.state);
                let worker_cache = cache.clone();
                let handle = std::thread::spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let gop = job.gop;
                        let poc = job.poc;
                        let s2 = if state.cancelled.load(Relaxed) {
                            drop(job);
                            None
                        } else {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let score = frame_ssimulacra2_yuv420(
                                    [&job.src_y, &job.src_cb, &job.src_cr],
                                    [&job.rec_y, &job.rec_cb, &job.rec_cr],
                                    job.w,
                                    job.h,
                                    job.w,
                                    worker_cache.as_deref(),
                                );
                                drop(job);
                                score
                            }))
                            .ok()
                            .flatten()
                        };
                        let mut guard = state.acc.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = guard.frames.get_mut(&(gop, poc)) {
                            entry.ssimulacra2 = s2;
                        }
                        guard.completed_s2 += 1;
                        state.s2_done_cv.notify_all();
                    }
                });
                S2Worker {
                    tx: Some(tx),
                    handle: Some(handle),
                }
            });
            worker.tx.clone()
        };
        if let Some(tx) = tx {
            if let Err(std::sync::mpsc::SendError(job)) = tx.send(job) {
                let s2 = frame_ssimulacra2_yuv420(
                    [&job.src_y, &job.src_cb, &job.src_cr],
                    [&job.rec_y, &job.rec_cb, &job.rec_cr],
                    job.w,
                    job.h,
                    job.w,
                    cache.as_deref(),
                );
                let mut guard = self.state.acc.lock().unwrap();
                if let Some(entry) = guard.frames.get_mut(&(gop, poc)) {
                    entry.ssimulacra2 = s2;
                }
                guard.completed_s2 += 1;
                self.state.s2_done_cv.notify_all();
            }
        }
    }

    fn summary(&self) -> QualityStats {
        let mut guard = self.state.acc.lock().unwrap();
        while guard.completed_s2 < guard.submitted_s2 {
            guard = self.state.s2_done_cv.wait(guard).unwrap();
        }
        guard.summary()
    }

    fn s2_progress(&self) -> (u32, f64) {
        let mut guard = self.state.acc.lock().unwrap();
        // Pass-abort checks in y4m.rs only trigger once `s2_count >= 4`.
        // Skip blocking while fewer than 4 S2 frames have been submitted so
        // early GOPs overlap scoring completely; once >= 4 are submitted,
        // flush so every abort decision is 100% bit-exact identical.
        if guard.submitted_s2 >= 4 {
            while guard.completed_s2 < guard.submitted_s2 {
                guard = self.state.s2_done_cv.wait(guard).unwrap();
            }
        }
        // A progress check is only made after the whole reordered group
        // has joined. No later group has an earlier display position.
        guard.fold_completed();
        let mut sum = guard.totals.s2_sum;
        let mut count = guard.totals.s2_count;
        for f in guard.frames.values() {
            if let Some(s2) = f.ssimulacra2 {
                sum += s2;
                count += 1;
            }
        }
        if count == 0 {
            (0, 0.0)
        } else {
            (count, sum / f64::from(count))
        }
    }
}

fn plane_sse(src: &[u8], rec: &[u8], pw: usize, ph: usize, pstride: usize) -> u64 {
    let mut sse = 0u64;
    for y in 0..ph {
        let srow = &src[y * pw..(y + 1) * pw];
        let rrow = &rec[y * pstride..y * pstride + pw];
        let mut x = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let sp = srow.as_ptr();
            let rp = rrow.as_ptr();
            // SAFETY: NEON is always available on aarch64; `x + 16 <= pw` stays within
            // both `srow` and `rrow`. Flushing `acc32` every 4096 pixels (256 iterations)
            // keeps each `u32` lane <= 256 * 4 * 255^2 = 66,585,600 << u32::MAX.
            unsafe {
                while x + 16 <= pw {
                    let mut acc32 = vdupq_n_u32(0);
                    let limit = x.saturating_add(4096).min(pw & !15);
                    while x < limit {
                        let d = vabdq_u8(vld1q_u8(sp.add(x)), vld1q_u8(rp.add(x)));
                        let lo = vmull_u8(vget_low_u8(d), vget_low_u8(d));
                        let hi = vmull_u8(vget_high_u8(d), vget_high_u8(d));
                        acc32 = vpadalq_u16(acc32, lo);
                        acc32 = vpadalq_u16(acc32, hi);
                        x += 16;
                    }
                    sse += vaddlvq_u32(acc32);
                }
            }
        }
        while x < pw {
            let d = i32::from(srow[x]) - i32::from(rrow[x]);
            sse += (d * d) as u64;
            x += 1;
        }
    }
    sse
}

fn measure_frame_psnr_ssim(
    source: [&[u8]; 3],
    recon: &Reference,
    [w, h]: [usize; 2],
    stride: usize,
    is_idr: bool,
) -> FrameQuality {
    let mse_plane = |src: &[u8], rec: &[u8], pw: usize, ph: usize, pstride: usize| -> f64 {
        plane_sse(src, rec, pw, ph, pstride) as f64 / (pw * ph).max(1) as f64
    };
    let to_psnr = |mse: f64| -> f64 {
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0f64 * 255.0 / mse).log10()
        }
    };
    let [rec_y, rec_cb, rec_cr] = recon.planes();
    let mse_y = mse_plane(source[0], rec_y, w, h, stride);
    let mse_cb = mse_plane(source[1], rec_cb, w / 2, h / 2, stride / 2);
    let mse_cr = mse_plane(source[2], rec_cr, w / 2, h / 2, stride / 2);
    // Fast 8x8 block SSIM on luma (stride 16 for sub-millisecond speed).
    let ssim_y = block_ssim_y(source[0], rec_y, w, h, stride);
    FrameQuality {
        psnr_y: to_psnr(mse_y),
        psnr_cb: to_psnr(mse_cb),
        psnr_cr: to_psnr(mse_cr),
        ssim_y,
        ssimulacra2: None,
        is_idr,
    }
}

#[cfg(test)]
fn measure_frame_quality(
    gop: u32,
    poc: u8,
    source: [&[u8]; 3],
    recon: &Reference,
    [w, h]: [usize; 2],
    stride: usize,
    is_idr: bool,
    measure_ssimulacra2: bool,
    cache: Option<&super::ScoreCache>,
) -> FrameQuality {
    let mut fq = measure_frame_psnr_ssim(source, recon, [w, h], stride, is_idr);
    let sample_s2 = measure_ssimulacra2
        && !is_idr
        && w >= 8
        && h >= 8
        && (poc % 8 == 5 || (gop == 1 && poc == 3));
    if sample_s2 {
        let [rec_y, rec_cb, rec_cr] = recon.planes();
        fq.ssimulacra2 = frame_ssimulacra2_yuv420(source, [rec_y, rec_cb, rec_cr], w, h, stride, cache);
    }
    fq
}

fn frame_ssimulacra2_yuv420(
    src: [&[u8]; 3],
    rec: [&[u8]; 3],
    w: usize,
    h: usize,
    rec_stride: usize,
    cache: Option<&super::ScoreCache>,
) -> Option<f64> {
    let src_frame = super::score::Yuv420Frame {
        planes: src,
        width: w,
        height: h,
        y_stride: w,
        c_stride: w >> 1,
    };
    let rec_frame = super::score::Yuv420Frame {
        planes: rec,
        width: w,
        height: h,
        y_stride: rec_stride,
        c_stride: rec_stride >> 1,
    };
    if super::metal::metal_me_mode().uses_ssim2() {
        if let Some(score) = super::score::score_yuv420_pair_metal(src_frame, rec_frame) {
            return Some(score);
        }
    }
    match cache {
        Some(cache) => cache.score_yuv420(src_frame, rec_frame),
        None => super::score::score_yuv420_pair(src_frame, rec_frame),
    }
}

impl QualityAccumulator {
    fn insert(&mut self, gop: u32, poc: u8, fq: FrameQuality) {
        self.frames.insert((gop, poc), fq);
    }

    fn fold_completed(&mut self) {
        if self.completed_s2 == self.submitted_s2 {
            self.totals.extend(self.frames.values());
            self.frames.clear();
        }
    }

    fn summary(&self) -> QualityStats {
        let mut totals = self.totals;
        totals.extend(self.frames.values());
        totals.summary()
    }
}

// Never average per-group means. Continuing the sorted display-order sum
// preserves the exact floating-point result across parallel submissions.
#[derive(Clone, Copy, Default)]
struct QualityTotals {
    sums: QualityStats,
    idr_count: u32,
    s2_sum: f64,
    s2_count: u32,
}

impl QualityTotals {
    fn extend<'a>(&mut self, frames: impl Iterator<Item = &'a FrameQuality>) {
        let s = &mut self.sums;
        for f in frames {
            if s.frames == 0 {
                s.min_psnr_y = f64::INFINITY;
                s.min_psnr_cb = f64::INFINITY;
                s.min_psnr_cr = f64::INFINITY;
                s.min_ssim_y = f64::INFINITY;
            }
            s.frames += 1;
            s.psnr_y += f.psnr_y;
            s.psnr_cb += f.psnr_cb;
            s.psnr_cr += f.psnr_cr;
            s.ssim_y += f.ssim_y;
            s.min_psnr_y = s.min_psnr_y.min(f.psnr_y);
            s.min_psnr_cb = s.min_psnr_cb.min(f.psnr_cb);
            s.min_psnr_cr = s.min_psnr_cr.min(f.psnr_cr);
            s.min_ssim_y = s.min_ssim_y.min(f.ssim_y);
            if f.is_idr {
                s.idr_psnr_y += f.psnr_y;
                self.idr_count += 1;
            }
            if let Some(s2) = f.ssimulacra2 {
                self.s2_sum += s2;
                self.s2_count += 1;
                s.min_ssimulacra2 = Some(s.min_ssimulacra2.unwrap_or(f64::INFINITY).min(s2));
            }
        }
    }

    fn summary(self) -> QualityStats {
        let mut s = self.sums;
        if s.frames == 0 { return s; }
        let n = f64::from(s.frames);
        s.psnr_y /= n;
        s.psnr_cb /= n;
        s.psnr_cr /= n;
        s.ssim_y /= n;
        s.idr_psnr_y = if self.idr_count > 0 { s.idr_psnr_y / f64::from(self.idr_count) } else { s.psnr_y };
        s.ssimulacra2 = (self.s2_count > 0).then(|| self.s2_sum / f64::from(self.s2_count));
        s
    }
}

#[cfg(test)]
#[test]
fn completed_quality_groups_preserve_display_order() {
    let mut full = QualityAccumulator::default();
    let mut partial = QualityAccumulator::default();
    for gop in 1..=4 {
        for base in [0, 4, 8, 12] {
            for i in [3, 0, 2, 1] {
                let poc = base + i;
                let x = f64::from(poc + 1) / f64::from(gop);
                let frame = FrameQuality {
                    psnr_y: x, psnr_cb: 0.1 * x, psnr_cr: 0.07 * x, ssim_y: x / 16.0,
                    ssimulacra2: (i % 2 == 0).then_some(x * 1.15), is_idr: poc == 0,
                };
                full.insert(gop, poc, frame);
                partial.insert(gop, poc, frame);
            }
            partial.submitted_s2 += 1;
            partial.fold_completed();
            assert_eq!(partial.frames.len(), 4);
            partial.completed_s2 += 1;
            partial.fold_completed();
            assert!(partial.frames.is_empty());
            assert_eq!(partial.summary(), full.summary());
        }
    }
}

#[inline(always)]
fn block_ssim_moments_8x8(
    src: &[u8],
    rec: &[u8],
    x: usize,
    y: usize,
    w: usize,
    stride: usize,
) -> (u64, u64, u64, u64, u64) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        debug_assert!(x + 8 <= w);
        let sp = src.as_ptr();
        let rp = rec.as_ptr();
        // SAFETY: NEON is always available on aarch64; `block_ssim_y` checks that
        // `w <= stride`, `src.len() >= h * w`, `rec.len() >= (h - 1) * stride + w`,
        // `y + 8 <= h`, and `x + 8 <= w`. Over 8 rows, each `u16` lane in `va`/`vb`
        // is <= 8 * 2 * 255 = 4,080 and each `u32` lane in `vxx`/`vyy`/`vxy` is
        // <= 8 * 2 * 255^2 = 1,040,400 (no overflow possible).
        unsafe {
            let mut va = vdup_n_u16(0);
            let mut vb = vdup_n_u16(0);
            let mut vxx = vdupq_n_u32(0);
            let mut vyy = vdupq_n_u32(0);
            let mut vxy = vdupq_n_u32(0);
            for dy in 0..8 {
                let a = vld1_u8(sp.add((y + dy) * w + x));
                let b = vld1_u8(rp.add((y + dy) * stride + x));
                va = vpadal_u8(va, a);
                vb = vpadal_u8(vb, b);
                vxx = vpadalq_u16(vxx, vmull_u8(a, a));
                vyy = vpadalq_u16(vyy, vmull_u8(b, b));
                vxy = vpadalq_u16(vxy, vmull_u8(a, b));
            }
            (
                u64::from(vaddlv_u16(va)),
                u64::from(vaddlv_u16(vb)),
                vaddlvq_u32(vxx),
                vaddlvq_u32(vyy),
                vaddlvq_u32(vxy),
            )
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sx = 0u64;
        let mut sy = 0u64;
        let mut sxx = 0u64;
        let mut syy = 0u64;
        let mut sxy = 0u64;
        for dy in 0..8 {
            let srow = &src[(y + dy) * w + x..(y + dy) * w + x + 8];
            let rrow = &rec[(y + dy) * stride + x..(y + dy) * stride + x + 8];
            for (&a, &b) in srow.iter().zip(rrow) {
                let a = u64::from(a);
                let b = u64::from(b);
                sx += a;
                sy += b;
                sxx += a * a;
                syy += b * b;
                sxy += a * b;
            }
        }
        (sx, sy, sxx, syy, sxy)
    }
}

fn block_ssim_y(src: &[u8], rec: &[u8], w: usize, h: usize, stride: usize) -> f64 {
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    if w < 8 || h < 8 {
        return 1.0;
    }
    assert!(w <= stride);
    assert!(src.len() >= h * w);
    assert!(rec.len() >= (h - 1) * stride + w);
    let mut sum = 0.0f64;
    let mut blocks = 0u64;
    let step = if w * h >= 1_500_000 { 16 } else { 8 };
    let mut y = 0usize;
    while y + 8 <= h {
        let mut x = 0usize;
        while x + 8 <= w {
            let (sx, sy, sxx, syy, sxy) = block_ssim_moments_8x8(src, rec, x, y, w, stride);
            let mu_x = sx as f64 / 64.0;
            let mu_y = sy as f64 / 64.0;
            let var_x = (sxx as f64 / 64.0 - mu_x * mu_x).max(0.0);
            let var_y = (syy as f64 / 64.0 - mu_y * mu_y).max(0.0);
            let cov = sxy as f64 / 64.0 - mu_x * mu_y;
            let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2);
            let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            sum += num / den;
            blocks += 1;
            x += step;
        }
        y += step;
    }
    if blocks == 0 { 1.0 } else { sum / blocks as f64 }
}

#[cfg(test)]
#[test]
fn quality_metrics_match_scalar_reference_bits() {
    for &(w, h, stride) in &[(16usize, 16usize, 16usize), (19, 17, 32), (64, 36, 80)] {
        let src_y: Vec<u8> = (0..w * h).map(|i| ((i * 29 + 7) % 256) as u8).collect();
        let mut rec_y = vec![0xAAu8; h * stride];
        for y in 0..h {
            for x in 0..w {
                rec_y[y * stride + x] = ((y * 41 + x * 13 + 5) % 256) as u8;
            }
        }
        let mut ref_sse = 0u64;
        for y in 0..h {
            for x in 0..w {
                let d = i32::from(src_y[y * w + x]) - i32::from(rec_y[y * stride + x]);
                ref_sse += (d * d) as u64;
            }
        }
        assert_eq!(plane_sse(&src_y, &rec_y, w, h, stride), ref_sse, "sse {w}x{h}");

        let c1 = (0.01 * 255.0) * (0.01 * 255.0);
        let c2 = (0.03 * 255.0) * (0.03 * 255.0);
        let mut ref_sum = 0.0f64;
        let mut ref_blocks = 0u64;
        let mut by = 0usize;
        while by + 8 <= h {
            let mut bx = 0usize;
            while bx + 8 <= w {
                let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0u64, 0u64, 0u64, 0u64, 0u64);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let a = u64::from(src_y[(by + dy) * w + bx + dx]);
                        let b = u64::from(rec_y[(by + dy) * stride + bx + dx]);
                        sx += a;
                        sy += b;
                        sxx += a * a;
                        syy += b * b;
                        sxy += a * b;
                    }
                }
                let mu_x = sx as f64 / 64.0;
                let mu_y = sy as f64 / 64.0;
                let var_x = (sxx as f64 / 64.0 - mu_x * mu_x).max(0.0);
                let var_y = (syy as f64 / 64.0 - mu_y * mu_y).max(0.0);
                let cov = sxy as f64 / 64.0 - mu_x * mu_y;
                ref_sum += ((2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2))
                    / ((mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2));
                ref_blocks += 1;
                bx += 8;
            }
            by += 8;
        }
        let ref_ssim = if ref_blocks == 0 { 1.0 } else { ref_sum / ref_blocks as f64 };
        assert_eq!(
            block_ssim_y(&src_y, &rec_y, w, h, stride).to_bits(),
            ref_ssim.to_bits(),
            "block_ssim_y {w}x{h}"
        );

        let cw = w >> 1;
        let ch = h >> 1;
        let c_stride = stride >> 1;
        let src_cb: Vec<u8> = (0..cw * ch).map(|i| ((i * 53 + 11) % 256) as u8).collect();
        let src_cr: Vec<u8> = (0..cw * ch).map(|i| ((i * 71 + 19) % 256) as u8).collect();
        let mut rec_cb = vec![0x55u8; ch * c_stride];
        let mut rec_cr = vec![0x33u8; ch * c_stride];
        for y in 0..ch {
            for x in 0..cw {
                rec_cb[y * c_stride + x] = ((y * 17 + x * 31 + 13) % 256) as u8;
                rec_cr[y * c_stride + x] = ((y * 23 + x * 43 + 29) % 256) as u8;
            }
        }
        let cache = super::ScoreCache::default();
        let uncached = frame_ssimulacra2_yuv420(
            [&src_y, &src_cb, &src_cr],
            [&rec_y, &rec_cb, &rec_cr],
            w,
            h,
            stride,
            None,
        )
        .unwrap();
        let cached_miss = frame_ssimulacra2_yuv420(
            [&src_y, &src_cb, &src_cr],
            [&rec_y, &rec_cb, &rec_cr],
            w,
            h,
            stride,
            Some(&cache),
        )
        .unwrap();
        let cached_hit = frame_ssimulacra2_yuv420(
            [&src_y, &src_cb, &src_cr],
            [&rec_y, &rec_cb, &rec_cr],
            w,
            h,
            stride,
            Some(&cache),
        )
        .unwrap();
        assert_eq!(uncached.to_bits(), cached_miss.to_bits(), "s2 miss {w}x{h}");
        assert_eq!(uncached.to_bits(), cached_hit.to_bits(), "s2 hit {w}x{h}");
    }
}

/// Shared HEVC headers and picture settings for an 8-bit 4:2:0 video track.
pub struct VideoPictures {
    size: [usize; 2],
    padded: [usize; 2],
    lengths: [usize; 3],
    qp: u8,
    idr_qp_offset: Option<i8>,
    options: AdaptiveOptions,
    color: Color,
    unconstrained_pps: bool,
    configuration: Vec<u8>,
    reference: Option<Reference>,
    older_anchor: Option<(u8, Reference)>,
    older_is_b: bool,
    scratch: PictureScratch,
    b_scratch: Option<PictureScratch>,
    scroll: ScrollReference,
    repeat_payload: OnceLock<Bits>,
    repeat_wpp_payload: OnceLock<Vec<Vec<u8>>>,
    reference_budget: Option<ReferenceBudgetModel>,
    quality: Option<Arc<QualityTracker>>,
    quality_gop: u32,
}

/// Result of choosing a coding mode for a changed picture.
pub enum ChangedPicture {
    Predicted {
        sample: Vec<u8>,
        motion_reference: bool,
    },
    MotionReference(Vec<u8>),
}

impl VideoPictures {
    pub fn new(
        width: u32,
        height: u32,
        color: Color,
        qp: u8,
        options: AdaptiveOptions,
    ) -> Result<Self, WriteError> {
        let mut options = options;
        if adaptive::suppress_video_sao() { options.sao = false; }
        let size = [width as usize, height as usize];
        let pixels = size[0].checked_mul(size[1]).ok_or(WriteError::Dimensions)?;
        let lengths = [pixels, pixels / 4, pixels / 4];
        let (w, h, color) = validate(
            width,
            height,
            lengths,
            qp,
            options.picture,
            Some(color),
            MIN_CU,
        )?;
        let padded = [w, h];
        let configuration = configuration(
            size,
            padded,
            color,
            options.picture,
            adaptive::syntax(8, options, true),
        );
        Ok(Self {
            size,
            padded,
            lengths,
            qp,
            idr_qp_offset: None,
            options,
            color,
            unconstrained_pps: false,
            configuration,
            reference: None,
            older_anchor: None,
            older_is_b: false,
            scratch: PictureScratch::default(),
            b_scratch: None,
            scroll: ScrollReference::None,
            repeat_payload: OnceLock::new(),
            repeat_wpp_payload: OnceLock::new(),
            reference_budget: None,
            quality: None,
            quality_gop: 0,
        })
    }

    pub(crate) fn enable_reference_budget(&mut self, model: ReferenceBudgetModel) {
        self.reference_budget = Some(model);
    }

    pub(crate) fn set_idr_qp_offset(&mut self, offset: Option<i8>) {
        self.idr_qp_offset = offset;
    }

    pub(crate) fn enable_quality_tracking(&mut self, measure_ssimulacra2: bool, cache: Option<std::sync::Arc<super::ScoreCache>>) {
        self.quality = Some(Arc::new(QualityTracker::new(measure_ssimulacra2, cache)));
    }

    pub(crate) fn quality_stats(&self) -> Option<QualityStats> {
        self.quality.as_ref().map(|q| q.summary())
    }

    pub(crate) fn s2_progress(&self) -> (u32, f64) {
        self.quality.as_ref().map_or((0, 0.0), |q| q.s2_progress())
    }

    /// The HEVCDecoderConfigurationRecord covering the pictures encoded so far.
    pub fn configuration(&self) -> &[u8] {
        &self.configuration
    }

    /// Start a new reference chain at picture order count zero.
    pub fn encode_idr(&mut self, planes: [&[u8]; 3]) -> Result<Vec<u8>, WriteError> {
        self.encode_idr_at(planes, self.qp, KeyframeRefinement::None, None)
    }

    pub(crate) fn uses_key_reference_budget() -> bool {
        KeyReferenceBudget::configured().is_some()
    }

    pub(crate) fn encode_idr_with_reference_budget(
        &mut self, planes: [&[u8]; 3], donors: [&[u8]; 2], span: usize,
    ) -> Result<Vec<u8>, WriteError> {
        if planes.map(<[u8]>::len) != self.lengths
            || donors.map(<[u8]>::len) != [self.lengths[0]; 2]
        {
            return Err(WriteError::Raster);
        }
        let Some(policy) = KeyReferenceBudget::configured() else {
            return self.encode_idr(planes);
        };
        let offsets = policy.offsets([planes[0], donors[0], donors[1]], self.size, [span.div_ceil(2), span]);
        let budget = offsets.as_deref().map(|offsets| QpMap { offsets, adjustment: policy.adjustment });
        self.encode_idr_at(planes, self.qp, KeyframeRefinement::None, budget)
    }

    pub(crate) fn uses_idr_source_filter() -> bool {
        TemporalSourceFilter::for_key().is_some()
    }

    /// Align the two following source pictures before encoding the IDR.
    pub(crate) fn encode_idr_with_source_filter(
        &mut self, source: [[&[u8]; 3]; 3],
    ) -> Result<Vec<u8>, WriteError> {
        let Some(filter) = TemporalSourceFilter::for_key() else {
            return self.encode_idr(source[0]);
        };
        if source.iter().any(|planes| planes.map(<[u8]>::len) != self.lengths) {
            return Err(WriteError::Raster);
        }
        let filtered = filter.apply(source, self.size, 0, 1, true, None);
        self.encode_idr(std::array::from_fn(|c| filtered[c].as_deref().unwrap_or(source[0][c])))
    }

    /// Encode a keyframe for a raster known to be held across multiple frames.
    pub fn encode_held_idr(&mut self, planes: [&[u8]; 3]) -> Result<Vec<u8>, WriteError> {
        self.encode_idr_at(planes, self.qp, KeyframeRefinement::Held, None)
    }

    /// Refresh a reference for integer motion at a lower quantizer.
    pub fn encode_motion_reference(&mut self, planes: [&[u8]; 3]) -> Result<Vec<u8>, WriteError> {
        self.encode_idr_at(
            planes,
            self.qp.saturating_sub(MOTION_QP_REDUCTION),
            KeyframeRefinement::None,
            None,
        )
    }

    /// Whether the buffered input should look ahead before writing an IDR.
    pub fn can_preview_scroll_seed(&self, planes: [&[u8]; 3]) -> bool {
        self.qp >= SCROLL_PREVIEW_MIN_QP
            && (self.qp <= COLOR_SCROLL_MAX_QP || has_neutral_chroma(planes))
    }

    /// Start a sharper reference if the next changed frame can copy most of
    /// its samples by scrolling. `None` leaves the existing reference untouched.
    pub fn encode_scroll_seed(
        &mut self,
        planes: [&[u8]; 3],
        next: [&[u8]; 3],
    ) -> Result<Option<Vec<u8>>, WriteError> {
        if planes.map(<[u8]>::len) != self.lengths || next.map(<[u8]>::len) != self.lengths {
            return Err(WriteError::Raster);
        }
        if self.qp < SCROLL_PREVIEW_MIN_QP {
            return Ok(None);
        }
        let Some(shift) = vertical_shift(next[0], planes[0], self.size) else {
            return Ok(None);
        };
        let neutral_chroma = self.qp >= SCROLL_ROW_CAP_MIN_QP
            && has_neutral_chroma(planes)
            && has_neutral_chroma(next);
        if self.qp > COLOR_SCROLL_MAX_QP && !neutral_chroma {
            return Ok(None);
        }
        let [width, height] = self.size;
        let mut copies = vec![BlockCopies::default(); width.div_ceil(CTU) * height.div_ceil(CTU)];
        let input = CopyInputs {
            current: next,
            previous: planes,
            neutral_chroma,
        };
        let still = find_copies(input, self.size, 0, false, &mut copies);
        if use_static_copies(next[0], self.size, still, &copies)
            || !find_scroll_copies(input, self.size, shift, still, true, &mut copies)
        {
            return Ok(None);
        }
        // Sharper newly exposed rows are worthwhile on scrolls with reusable
        // detail. Dense vertical texture can spend that saving again on every
        // following row. Probe both sides of the first transition at higher QPs.
        if !neutral_chroma
            && self.qp >= COLOR_SCROLL_DETAIL_GATE_QP
            && [planes[0], next[0]]
                .into_iter()
                .any(|luma| dense_scroll_rows(luma, self.size))
        {
            return Ok(None);
        }
        let seed_qp = self.qp.saturating_sub(SCROLL_SEED_QP_REDUCTION);
        let refinement = if neutral_chroma {
            KeyframeRefinement::Scroll
        } else {
            KeyframeRefinement::None
        };
        let sample = self.encode_idr_at(planes, seed_qp, refinement, None)?;
        self.scroll = ScrollReference::Seeded;
        Ok(Some(sample))
    }

    fn encode_idr_at(
        &mut self,
        planes: [&[u8]; 3],
        qp: u8,
        refinement: KeyframeRefinement,
        key_offsets: Option<QpMap<'_>>,
    ) -> Result<Vec<u8>, WriteError> {
        if planes.map(<[u8]>::len) != self.lengths {
            return Err(WriteError::Raster);
        }
        let key_delta = self.idr_qp_offset.unwrap_or_else(|| {
            crate::preset::tuning_var("R112_I").ok().and_then(|s| s.parse::<i8>().ok()).unwrap_or(0)
        });
        let qp = qp.saturating_add_signed(key_delta).min(51);
        let picture = adaptive::encode_picture(
            self.size,
            self.padded,
            planes,
            qp,
            8,
            self.options,
            SliceMode::Idr {
                neutral_chroma: has_neutral_chroma(planes),
                refinement,
                key_offsets,
            },
            &mut self.scratch,
        )?;
        if let (Some(tracker), Some(recon)) = (&self.quality, picture.reference.as_ref()) {
            let gop = tracker.next_gop();
            self.quality_gop = gop;
            tracker.record_frame(gop, 0, planes, recon, self.size, self.padded[0], true);
        }
        self.scratch
            .recycle_reference(std::mem::replace(&mut self.reference, picture.reference));
        self.older_anchor = None;
        self.older_is_b = false;
        self.scroll = ScrollReference::None;
        Ok(picture.sample)
    }

    /// Reuse the preceding frame through exact copies and coded residuals.
    /// `previous` is the source for the immediately preceding decoded picture.
    /// Returning `None` asks the caller to write an independent IDR.
    pub fn encode_changed(
        &mut self,
        planes: [&[u8]; 3],
        previous: [&[u8]; 3],
        poc: NonZeroU8,
        motion_reference: bool,
    ) -> Result<Option<ChangedPicture>, WriteError> {
        if planes.map(<[u8]>::len) != self.lengths || previous.map(<[u8]>::len) != self.lengths {
            return Err(WriteError::Raster);
        }
        let [width, height] = self.size;
        let mut copies = vec![BlockCopies::default(); width.div_ceil(CTU) * height.div_ceil(CTU)];
        let neutral_input = has_neutral_chroma(planes);
        let input = CopyInputs {
            current: planes,
            previous,
            neutral_chroma: neutral_input && has_neutral_chroma(previous),
        };
        let still = find_copies(input, self.size, 0, false, &mut copies);
        let area = width * height;
        // A large flat background can be cheap to intra-code even when it
        // covers most of the frame. Search for motion if moving detail dominates.
        let mut moving = false;
        let shift = if use_static_copies(planes[0], self.size, still, &copies) {
            0
        } else {
            let scroll = vertical_shift(planes[0], previous[0], self.size).filter(|&shift| {
                // With a sharp reference, keep both exact copy choices in
                // partially stationary blocks.
                find_scroll_copies(
                    input,
                    self.size,
                    shift,
                    still,
                    motion_reference || self.scroll == ScrollReference::Seeded,
                    &mut copies,
                )
            });
            match scroll {
                Some(shift) => shift,
                None if similar_scene(planes, previous, self.size) => {
                    for copy in &mut copies {
                        copy.shifted = 0;
                    }
                    moving = true;
                    0
                }
                None => return Ok(None),
            }
        };
        let seed = moving && self.reference.is_none();
        let track_scroll = shift != 0
            && match self.scroll {
                ScrollReference::None => false,
                ScrollReference::Seeded => true,
                ScrollReference::Tracking { .. } => motion_reference,
            };
        let seeded_scroll = (input.neutral_chroma || self.qp <= COLOR_SCROLL_MAX_QP)
            && matches!(
                self.scroll,
                ScrollReference::Seeded | ScrollReference::Tracking { seeded: true }
            );
        let start_scroll = shift != 0 && !motion_reference && !track_scroll;
        let repair_scroll =
            start_scroll && self.reference.as_ref().is_some_and(Reference::is_complete);
        let qp = if shift == 0 {
            self.qp.saturating_sub(if seed { 2 } else { 0 })
        } else if repair_scroll {
            // Repair inherited error before later pictures copy the scrolling region.
            self.qp.saturating_sub(SCROLL_START_QP_REDUCTION)
        } else if start_scroll {
            // Reused detail inherits its decoded error from the reference.
            // Refresh once at the start of a scroll, then keep new strips sharp.
            return self
                .encode_motion_reference(planes)
                .map(|sample| Some(ChangedPicture::MotionReference(sample)));
        } else {
            let qp = self.qp.saturating_sub(MOTION_QP_REDUCTION);
            if track_scroll && seeded_scroll && self.qp >= SCROLL_ROW_CAP_MIN_QP {
                // New rows become references. Relax their cap gradually
                // instead of dropping back to the ordinary P-picture QP.
                let relaxed = self.qp.saturating_sub(SCROLL_EDGE_TAPER_QP);
                qp.min(SCROLL_EDGE_QP_LIMIT + relaxed)
            } else {
                qp
            }
        };
        // Start tracking on substantial edits and retain an established reference chain.
        let capture = repair_scroll
            || track_scroll
            || shift == 0 && (moving || still * 16 < area * 15 || self.reference.is_some());
        let search = if repair_scroll {
            ReferenceSearch::ScrollStart
        } else if track_scroll {
            ReferenceSearch::TrackedScroll
        } else if moving {
            ReferenceSearch::LocalMotion
        } else if shift == 0
            && still * 16 < area * 15
            && self.reference.is_some()
            && similar_scene(planes, previous, self.size)
        {
            ReferenceSearch::FineMotion
        } else {
            ReferenceSearch::CoLocated
        };
        // The continuous color path can expose inter neighbours to the
        // intra predictor only when every copy source is reconstructed.
        let use_inter_neighbours = !neutral_input
            && matches!(
                search,
                ReferenceSearch::LocalMotion | ReferenceSearch::FineMotion
            )
            && self.reference.as_ref().is_some_and(Reference::is_complete);
        // Short transforms can keep sharp edges within a smaller residual.
        // The luma-only decision is limited to neutral input pairs.
        let split_scroll_edge = track_scroll && input.neutral_chroma;
        // Search only when exactly one half-block is exposed at a coded
        // boundary, and enough of the entering strip differs from the edge.
        let allow_edge_search = split_scroll_edge
            && usize::from(shift.unsigned_abs()) == MIN_CU / 2
            && height % MIN_CU == 0
            && exposed_details(planes[0], previous[0], self.size, shift);
        // Spend some of the rate saved by inter decisions on a finer reconstruction.
        let qp = qp.saturating_sub(u8::from(use_inter_neighbours));
        let picture = adaptive::encode_picture(
            self.size,
            self.padded,
            planes,
            qp,
            8,
            self.options,
            SliceMode::Predicted {
                poc,
                references: ReferenceSet::Previous,
                copies: &copies,
                shift,
                split_scroll_edge,
                allow_edge_search,
                neutral_input,
                use_inter_neighbours,
                tracking: capture.then_some(ReferenceTracking {
                    older: None,
                    extra_b: [None; 2],
                    qp_map: None,
                    coarse_source: None,
                    motion_flow: [None; 2],
                    extra_motion_flow: [None; 2],
                    projected_luma: None,
                    dependents: None,
                    refit_target: None,
                    previous: self.reference.as_ref(),
                    bi: None,
                    search,
                }),
            },
            &mut self.scratch,
        )?;
        self.scratch
            .recycle_reference(std::mem::replace(&mut self.reference, picture.reference));
        if use_inter_neighbours && !self.unconstrained_pps {
            // The sample entry is written when the track is finalized.
            let mut syntax = adaptive::syntax(8, self.options, true);
            syntax.unconstrained_pps = true;
            self.configuration = configuration(
                self.size,
                self.padded,
                self.color,
                self.options.picture,
                syntax,
            );
            self.unconstrained_pps = true;
        }
        self.scroll = if track_scroll {
            ScrollReference::Tracking {
                seeded: seeded_scroll,
            }
        } else {
            ScrollReference::None
        };
        Ok(Some(ChangedPicture::Predicted {
            sample: picture.sample,
            motion_reference: shift != 0,
        }))
    }

    /// Configure and encode a bounded group with one future anchor.
    pub(crate) fn encode_reordered_group(&mut self, group: ReorderedGroup<'_>) -> Result<ReorderedSamples, WriteError> {
        self.encode_group(group, None, None, None)
    }

    pub(crate) fn fork_reordered(&self) -> Result<Self, WriteError> {
        let mut branch = Self::new(self.size[0] as u32, self.size[1] as u32, self.color, self.qp, self.options)?;
        branch.configuration.clone_from(&self.configuration);
        branch.unconstrained_pps = self.unconstrained_pps;
        branch.reference_budget = self.reference_budget;
        branch.reference = self.reference.clone();
        branch.older_anchor = self.older_anchor.clone();
        branch.older_is_b = self.older_is_b;
        Ok(branch)
    }

    pub(crate) fn release_group_scratch(&mut self) {
        self.scratch = PictureScratch::default();
        self.b_scratch = None;
    }

    /// Compare the handoff within one encode configuration and source window.
    pub(crate) fn same_group_handoff(&self, other: &Self) -> bool {
        self.configuration == other.configuration
            && self.unconstrained_pps == other.unconstrained_pps
            && self.reference_budget == other.reference_budget
            && self.older_is_b == other.older_is_b
            && match (&self.reference, &other.reference) {
                (Some(left), Some(right)) => left.same_group_state(right),
                (None, None) => true,
                _ => false,
            }
            && match (&self.older_anchor, &other.older_anchor) {
                (Some((a, left)), Some((b, right))) => a == b && left.same_group_state(right),
                (None, None) => true,
                _ => false,
            }
    }

    fn shared_pair_workers() -> Option<u8> {
        if !parallel_b_search() || crate::preset::tuning_var_os("R213_B_SHARED").is_none() {
            return None;
        }
        match b_parallelism() {
            BParallelism::Workers(workers) if workers > 1 => Some(workers),
            _ => None,
        }
    }

    pub(crate) fn can_pair_groups() -> bool {
        Self::shared_pair_workers().is_some()
    }

    pub(crate) fn temporal_filter_needs_next(span: usize) -> bool {
        TemporalSourceFilter::read().is_some_and(|filter| !filter.past_only && filter.applies(2, span as u8))
    }

    pub(crate) fn encode_reordered_chain(
        &mut self, groups: Vec<ReorderedGroup<'_>>,
    ) -> Result<Vec<ReorderedSamples>, WriteError> {
        let workers = Self::shared_pair_workers().ok_or(WriteError::Configuration)?;
        self.encode_reordered_chain_with_workers(groups, workers)
    }

    fn encode_reordered_chain_with_workers(
        &mut self, groups: Vec<ReorderedGroup<'_>>, workers: u8,
    ) -> Result<Vec<ReorderedSamples>, WriteError> {
        let count = groups.len();
        if count <= 1 {
            return groups.into_iter().map(|g| self.encode_reordered_group(g)).collect();
        }
        // Start with 0 static callers; each chain stage dynamically acquires 1 caller
        // slot only while awake (releasing it while blocked on `rx.recv()` or `wait_before_b`)
        // so the active B-tree gets all `workers` cores whenever no other stage is running.
        let pool = BWorkerPool::with_callers(workers, 0);
        let mut states: Vec<VideoPictures> = Vec::with_capacity(count - 1);
        for _ in 1..count {
            let mut state = Self::new(self.size[0] as u32, self.size[1] as u32, self.color, self.qp, self.options)?;
            state.reference_budget = self.reference_budget;
            state.idr_qp_offset = self.idr_qp_offset;
            state.quality = self.quality.clone();
            state.quality_gop = self.quality_gop;
            states.push(state);
        }
        let anchor_only = crate::preset::tuning_var("R224_ANCHOR_ONLY").as_deref() == Ok("1");
        let trace = crate::preset::tuning_var_os("R224_PAIR_TRACE").is_some();
        let started = std::time::Instant::now();
        let first_poc = groups[0].previous_poc;
        let last_poc = groups[count - 1].previous_poc + groups[count - 1].frames.len() as u8;
        let mut ref_senders = Vec::with_capacity(count - 1);
        let mut ref_receivers = Vec::with_capacity(count - 1);
        let mut done_senders = Vec::with_capacity(count - 1);
        let mut done_receivers = Vec::with_capacity(count - 1);
        for _ in 0..count - 1 {
            let (tx, rx) = std::sync::mpsc::channel::<GroupReferences>();
            ref_senders.push(Some(tx));
            ref_receivers.push(rx);
            let (dtx, drx) = std::sync::mpsc::channel::<()>();
            done_senders.push(Some(dtx));
            done_receivers.push(drx);
        }
        let mut iter = groups.into_iter();
        let first_group = iter.next().unwrap();
        let tail_groups: Vec<_> = iter.collect();
        let first_send = ref_senders[0].take();
        let first_done = done_senders[0].take();

        let tuning = crate::preset::current_tuning();
        let outputs: Vec<ReorderedSamples> = std::thread::scope(|scope| -> Result<_, WriteError> {
            let worker_pool = &pool;
            let mut handles = Vec::with_capacity(count - 1);
            for (idx, (((state, group), rx), drx)) in states
                .iter_mut()
                .zip(tail_groups)
                .zip(ref_receivers)
                .zip(done_receivers)
                .enumerate()
            {
                let next_send = ref_senders.get_mut(idx + 1).and_then(Option::take);
                let next_done = done_senders.get_mut(idx + 1).and_then(Option::take);
                let group_poc = group.previous_poc;
                let wait_before_b = anchor_only.then_some(drx);
                let worker_tuning = tuning.clone();
                handles.push(scope.spawn(move || {
                    let _tuning_scope = crate::preset::enter_tuning_scope(worker_tuning);
                    let available = rx.recv().map_err(|_| WriteError::Raster)?;
                    let _stage_caller = worker_pool.acquire_caller();
                    state.reference = Some(available.recent);
                    state.older_anchor = available.older;
                    state.older_is_b = available.carried_b;
                    if trace {
                        eprintln!("R224_PAIR {first_poc} {group_poc} begin-stage-{} {}",
                            idx + 1, started.elapsed().as_micros());
                    }
                    let samples = state.encode_group(group, next_send.as_ref(), Some(worker_pool), wait_before_b);
                    drop(next_send);
                    if idx + 1 < count - 1 && samples.is_ok() {
                        state.scratch = PictureScratch::default();
                        state.b_scratch = None;
                        state.reference = None;
                        state.older_anchor = None;
                        drop(_stage_caller);
                        if let Some(done) = next_done {
                            let _ = done.send(());
                        }
                    } else {
                        drop(_stage_caller);
                        drop(next_done);
                    }
                    if trace {
                        eprintln!("R224_PAIR {first_poc} {group_poc} finish-stage-{} {}",
                            idx + 1, started.elapsed().as_micros());
                    }
                    samples
                }));
            }
            let first = {
                let _stage0_caller = pool.acquire_caller();
                let res = self.encode_group(first_group, first_send.as_ref(), Some(&pool), None);
                drop(first_send);
                if res.is_ok() {
                    self.scratch = PictureScratch::default();
                    self.b_scratch = None;
                    self.reference = None;
                    self.older_anchor = None;
                }
                res
            };
            if first.is_ok() {
                if let Some(done) = first_done {
                    let _ = done.send(());
                }
            } else {
                drop(first_done);
            }
            if trace {
                eprintln!("R224_PAIR {first_poc} {first_poc} finish-stage-0 {}",
                    started.elapsed().as_micros());
            }
            let mut results = Vec::with_capacity(count);
            results.push(first?);
            for handle in handles {
                results.push(handle.join().expect("reordered group worker panicked")?);
            }
            Ok(results)
        })?;
        let last_state = states.pop().unwrap();
        if last_state.configuration != self.configuration {
            return Err(WriteError::Configuration);
        }
        pool.report(first_poc, last_poc);
        *self = last_state;
        Ok(outputs)
    }

    #[allow(dead_code)]
    pub(crate) fn encode_reordered_pair(
        &mut self, [first, next]: [ReorderedGroup<'_>; 2],
    ) -> Result<[ReorderedSamples; 2], WriteError> {
        let mut out = self.encode_reordered_chain(vec![first, next])?;
        let second = out.pop().unwrap();
        let one = out.pop().unwrap();
        Ok([one, second])
    }

    fn encode_group(
        &mut self,
        group: ReorderedGroup<'_>,
        handoff: Option<&std::sync::mpsc::Sender<GroupReferences>>,
        shared_workers: Option<&BWorkerPool>,
        wait_before_b: Option<std::sync::mpsc::Receiver<()>>,
    ) -> Result<ReorderedSamples, WriteError> {
        let ReorderedGroup {
            frames, following, filter_following, previous_poc, depth, sizes, hierarchy,
            planned_span, estimate_at_anchor_qp,
            terminal_disposable_qp, previous_luma, end_of_input, ..
        } = group;
        let [_, b_delta] = sizes;
        let distance = frames.len() as u8;
        let past = self.reference.take().ok_or(WriteError::Raster)?;
        debug_assert!(past.is_complete() && distance != 0);
        let history = older_anchor_policy();
        let retain_older = depth > 0 && history != OlderAnchor::Off;
        // Only an older anchor still present in the B-picture RPS consumes
        // a slot at the maximum depth. The new anchor itself uses at most
        // two past pictures and the current picture.
        let older_in_tree = retain_older && history == OlderAnchor::Full;
        let older = self.older_anchor.as_ref().filter(|_| retain_older);
        let previous_tail = older.is_some() && self.older_is_b;
        let plan_policy = BHierarchyPolicy::read().filter(|_| hierarchy && b_reference_mode() != 0);
        // The deeper branch adds one live ancestor and one decoder buffer slot, where the level
        // has one to spare.
        let extra = plan_policy.map_or(0, |policy| policy.extra_depth);
        let spare = 3 + u32::from(depth + extra) + u32::from(older_in_tree)
            <= level_picture_slots(self.padded[0] * self.padded[1]);
        let planned_depth = if depth != 0 && spare { depth + extra } else { depth };
        let mut syntax = adaptive::syntax(8, self.options, true);
        syntax.unconstrained_pps = true;
        syntax.reorder = planned_depth;
        syntax.older_reference = older_in_tree;
        let knob = |name| crate::preset::tuning_var(name).ok().and_then(|s| s.parse::<i8>().ok())
            .unwrap_or(0).clamp(-12,12);
        let chroma_offsets = |common: i8, cb: i8, cr: i8| [common + cb, common + cr];
        let p_chroma = chroma_offsets(knob("R108_P_CHROMA"), knob("R116_P_CB"), knob("R116_P_CR"));
        let b_chroma = chroma_offsets(knob("R108_B_CHROMA"), knob("R116_B_CB"), knob("R116_B_CR"));
        syntax.p_chroma = p_chroma;
        syntax.b_chroma = b_chroma;
        let signal_chroma_offsets = slice_chroma_repair();
        if group.group_quantization.changes_chroma() && !signal_chroma_offsets {
            return Err(WriteError::Configuration);
        }
        syntax.b_slice_chroma = signal_chroma_offsets;
        if !self.unconstrained_pps {
            self.configuration = configuration(self.size, self.padded, self.color, self.options.picture, syntax);
            self.unconstrained_pps = true;
        }
        let [width, height] = self.size;
        let copies = vec![BlockCopies::default(); width.div_ceil(CTU) * height.div_ceil(CTU)];
        let AnchorQuantization {
            span: quantizer_span, short: short_anchor, qp: anchor_qp,
            nominal_qp: nominal_anchor_qp, low_delay, use_p, compound, planned_short_delta,
        } = self.anchor_quantization(&group, older.is_some());
        let short_p_chroma = (short_anchor && quantizer_span > 1)
            .then(short_p_chroma_offsets).flatten();
        let planned_repair_span = knob("R181_PLANNED_REPAIR_SPAN").max(0) as u8;
        let short_repair = short_anchor || planned_span && distance <= planned_repair_span;
        let anchor_poc = previous_poc + distance;
        let b_quantization = BGroupQuantization::new(self.qp, b_delta, end_of_input,
            terminal_disposable_qp, group.group_quantization);
        let temporal_qp = temporal_qp(distance, short_anchor && quantizer_span > 1 && distance > 1);
        let trace_temporal_qp = trace_temporal_qp();
        let planning = plan_policy.filter(|policy| (3..=policy.max_span).contains(&frames.len()));
        let proxy_images = || {
            let workers = forecast_workers();
            let past_luma = past.luma();
            let padded_stride = self.padded[0];
            let size = self.size;
            if workers > 1 && !frames.is_empty() {
                let mut slots: Vec<Option<ProxyPicture>> = (0..=frames.len()).map(|_| None).collect();
                fill_forecast_slices(&mut slots, 1, workers, &|base, chunk| {
                    for (i, slot) in chunk.iter_mut().enumerate() {
                        let idx = base + i;
                        *slot = Some(if idx == 0 {
                            ProxyPicture::new(past_luma, padded_stride, size)
                        } else {
                            ProxyPicture::new(frames[idx - 1], width, size)
                        });
                    }
                });
                slots.into_iter().map(|s| s.unwrap()).collect::<Vec<_>>()
            } else {
                std::iter::once(ProxyPicture::new(past_luma, padded_stride, size))
                    .chain(frames.iter().map(|frame| ProxyPicture::new(frame, width, size)))
                    .collect::<Vec<_>>()
            }
        };
        let mut planned_images = planning.map(|_| proxy_images());
        let spectral = planning.and_then(|_| SpectralHierarchyCost::for_span(frames.len()));
        let chroma_images = spectral.filter(|cost| cost.chroma_weight != 0).map(|_| {
            let chroma_size = self.size.map(|side| side / 2);
            let past_chroma = past.planes();
            let padded_chroma = self.padded[0] / 2;
            let lengths = self.lengths;
            let workers = forecast_workers();
            if workers > 1 && !frames.is_empty() {
                let mut slots: Vec<Option<[ProxyPicture; 2]>> = (0..=frames.len()).map(|_| None).collect();
                fill_forecast_slices(&mut slots, 1, workers, &|base, chunk| {
                    for (i, slot) in chunk.iter_mut().enumerate() {
                        let idx = base + i;
                        *slot = Some(if idx == 0 {
                            [past_chroma[1], past_chroma[2]]
                                .map(|plane| proxy_chroma_plane(plane, padded_chroma, chroma_size))
                        } else {
                            let [_, cb, cr] = anchor_source_planes(frames[idx - 1], lengths);
                            [cb, cr].map(|plane| proxy_chroma_plane(plane, chroma_size[0], chroma_size))
                        });
                    }
                });
                slots.into_iter().map(|s| s.unwrap()).collect::<Vec<_>>()
            } else {
                let first = [past_chroma[1], past_chroma[2]]
                    .map(|plane| proxy_chroma_plane(plane, padded_chroma, chroma_size));
                std::iter::once(first).chain(frames.iter().map(|frame| {
                    let [_, cb, cr] = anchor_source_planes(frame, lengths);
                    [cb, cr].map(|plane| proxy_chroma_plane(plane, chroma_size[0], chroma_size))
                })).collect::<Vec<_>>()
            }
        });
        let mut b_plan = planning.zip(planned_images.as_deref()).and_then(|(policy, images)| {
            let spectral = spectral.map(|cost| (cost, chroma_images.as_deref().unwrap_or(&[])));
            estimate_b_hierarchy(images, policy, planned_depth, previous_poc, spectral)
        });
        if hierarchy && frames.len() > 2 {
            if let Some(override_plan) = experimental_b_splits(
                frames.len() + 1, planned_depth, previous_poc,
                planning.is_some_and(|policy| policy.preserve_quantizers), b_plan.as_ref(),
            ) {
                b_plan = Some(override_plan);
            }
        }
        let forward = hierarchy && b_reference_mode() != 0
            && forward_b_minimum().is_some_and(|minimum| distance >= minimum);
        if forward {
            b_plan = Some(forward_b_plan(frames.len() + 1, b_plan.as_ref()));
        }
        if hierarchy && !forward && let Some((flat, nominal)) = shallow_b_layout(frames.len()) {
            let pictures = frames.len() + 1;
            let plan = b_plan.get_or_insert_with(|| rebuild_b_tree(pictures, planned_depth, false, None, Vec::new()));
            plan.flat_branches = flat;
            if nominal && plan.nominal_spans.is_none() {
                plan.nominal_spans = Some(nominal_b_spans(pictures));
            }
        }
        let lookahead_plan = b_plan.as_ref().filter(|_| !planning.is_some_and(|policy| policy.preserve_lookahead));
        let projection = reference_projection();
        let projection_guard = adaptive::projection_guard();
        let fine = projection.zip(refined_projection()).filter(|_| hierarchy && frames.len() > 1)
            .map(|(projection, options)| RefinedProjectionPlan::new(
                options, projection, frames, following, reconstructed_luma(&past,self.padded[0],self.size),
                b_reference_mode() != 0, retain_older, lookahead_plan));
        let coarse_projection = projection.filter(|_| fine.as_ref().is_none_or(|plan| plan.options.bands_only));
        let dependence = DependentPolicy::get().map(|policy| {
            let qp = b_quantization.base.saturating_add_signed(knob("R110_LEAF_QP")).min(51);
            (policy, qp)
        });
        let terminal_cr = if end_of_input { terminal_anchor_cr_offset() } else { 0 };
        let anchor_chroma_target = |poc, span| {
            let mut desired = self.options.picture;
            desired.add_chroma_offsets(p_chroma);
            if let Some(offsets) = short_p_chroma {
                desired.add_chroma_offsets(offsets);
            }
            desired.add_chroma_offsets([0, terminal_cr]);
            desired.add_chroma_offsets(anchor_chroma_step(span));
            if end_of_input && poc == anchor_poc && planned_short_delta != 0 {
                desired.add_chroma_offsets([-planned_short_delta, 0]);
            }
            desired
        };
        let anchor_slice_offsets = |mut desired: EncodeOptions, chroma, poc, base: [i8; 2]| {
            desired.add_chroma_offsets(chroma);
            if poc == anchor_poc {
                let [_, cb, cr] = group.group_quantization.anchor;
                desired.add_chroma_offsets([cb, cr]);
            }
            std::array::from_fn(|i| (desired.chroma_qp_offsets[i] - base[i]).clamp(-12, 12))
        };
        let regional_qp = self.reference_budget.map(|model| {
            let anchor_uses_b = !(use_p && low_delay.is_some()) && (compound || low_delay.is_some() && older.is_some());
            let mut anchor = self.options.picture;
            anchor.add_chroma_offsets(p_chroma);
            if let Some(offsets) = short_p_chroma {
                anchor.add_chroma_offsets(offsets);
            }
            let mut retained = self.options.picture;
            retained.add_chroma_offsets(b_chroma);
            if signal_chroma_offsets {
                retained.add_chroma_offsets(retained_chroma_offsets(distance));
            }
            let reference = if model == ReferenceBudgetModel::Propagated {
                if anchor_uses_b {
                    anchor = self.options.picture;
                    anchor.add_chroma_offsets(b_chroma);
                    if signal_chroma_offsets {
                        let desired = anchor_chroma_target(anchor_poc, distance);
                        let steps = anchor_slice_offsets(desired, anchor_picture_chroma(anchor_poc),
                            anchor_poc, anchor.chroma_qp_offsets);
                        anchor.add_chroma_offsets(steps);
                    }
                }
                if compound && anchor_uses_b {
                    AnchorBudgetPrediction::Compound
                } else if let Some((poc, pixels)) = older {
                    AnchorBudgetPrediction::Earlier {
                        distance: usize::from(anchor_poc - *poc),
                        raster: ForecastRaster::live(pixels, self.padded[0])
                            .for_anchor(anchor_poc, *poc, self.size),
                        compound: anchor_uses_b,
                    }
                } else {
                    AnchorBudgetPrediction::Single
                }
            } else {
                AnchorBudgetPrediction::Single
            };
            let forecast_qp = if estimate_at_anchor_qp || model == ReferenceBudgetModel::Propagated {
                anchor_qp
            } else {
                nominal_anchor_qp
            };
            RegionalBudgetPlan {
                model,
                anchor_prediction: reference,
                qp: [forecast_qp, b_quantization.base],
                chroma: [anchor.chroma_qp_offsets, retained.chroma_qp_offsets],
            }
        });
        let forecast = (hierarchy && frames.len() > 1 && (temporal_qp.iter().any(Option::is_some)
            || trace_temporal_qp || coarse_projection.is_some() || dependence.is_some() || regional_qp.is_some()))
            .then(|| {
                let previous = ForecastRaster::live(&past, self.padded[0]);
                let previous = if regional_qp.is_some() {
                    previous.for_anchor(anchor_poc, previous_poc, self.size)
                } else {
                    previous
                };
                temporal_forecast(frames, following, previous, self.size, previous_poc,
                    b_reference_mode(), retain_older, temporal_qp, trace_temporal_qp,
                    coarse_projection, dependence, lookahead_plan, planned_images.take(), regional_qp)
            });
        if coarse_projection.is_some() {
            if let Some(plan) = &forecast {
                trace_projection_targets(plan, self.size, previous_poc);
            }
        }
        // Only compute `anchor_quality_map` when `temporal_forecast` did not already produce
        // an anchor QP offset map (saves dead full-frame CTU search on kitchen & street).
        let anchor_has_temporal_qp = forecast
            .as_ref()
            .and_then(|plan| plan.offsets.get(frames.len()))
            .is_some_and(Option::is_some);
        let anchor_qp_offsets = (!anchor_has_temporal_qp)
            .then(anchor_quality)
            .flatten()
            .and_then(|setting| {
                anchor_quality_map(frames, following, self.size, (past.luma(), self.padded[0]), setting)
            });
        let flow_settings = MotionChainSettings::read();
        let cached_flow_images = forecast.as_ref().and_then(|plan| plan.source_planes.as_deref());
        let flow_images = (flow_settings.is_some() && cached_flow_images.is_none())
            .then(|| planned_images.unwrap_or_else(proxy_images));
        let motion_flow = flow_settings.zip(cached_flow_images.or(flow_images.as_deref()))
            .map(|(settings, images)| GroupMotionChain::new(images, self.size, settings));
        let anchor_source_filter = AnchorSourceFilter::read();
        let temporal_source_filter = TemporalSourceFilter::read();
        let temporal_leaf_cache = temporal_source_filter.filter(|filter| filter.applies(8, distance))
            .map(|_| frames.iter().map(|_| OnceLock::new()).collect::<Vec<_>>());
        let terminal_budget = KeyReferenceBudget::final_anchor()
            .filter(|_| end_of_input && hierarchy && frames.len() >= 3)
            .and_then(|policy| {
                let span = frames.len();
                let middle = selected_b_midpoint(0, span, b_plan.as_ref());
                if middle == 0 || middle >= span {
                    return None;
                }
                let samples = [span - 1, middle - 1, span - 2]
                    .map(|i| &frames[i][..self.lengths[0]]);
                policy.offsets(samples, self.size, [span - middle, 1])
            });
        let trailing_position = (retain_older && hierarchy && carry_trailing_b() && carry_after_anchor(anchor_poc))
            .then(|| {
                let span = usize::from(distance);
                let flat = b_plan.as_ref().map_or([false; 2], |p| p.flat_branches);
                let middle = if span > 1 { selected_b_midpoint(0, span, b_plan.as_ref()) } else { 0 };
                if middle != 0 && carry_b_midpoint(anchor_poc) {
                    Some(middle)
                } else if carry_final_leaf(anchor_poc) {
                    let right_has_leaf = span - middle > 1 && middle != 0;
                    let leaf = if right_has_leaf { span } else { middle };
                    if flat[usize::from(right_has_leaf)] && leaf > 1 {
                        Some(leaf - 1)
                    } else {
                        final_decoded_b_leaf(0, span, b_plan.as_ref())
                    }
                } else if flat[1] {
                    Some(middle)
                } else {
                    trailing_b_reference(0, span, b_plan.as_ref())
                }
            })
            .flatten()
            .map(|offset| previous_poc + offset as u8);
        let encode = |scratch: &mut PictureScratch, data: &[u8], qp: u8, poc: u8,
                      set: ReferenceSet, reference: &Reference, bi: Option<[&Reference; 2]>,
                      extra_b: [Option<&Reference>; 2],
                      copies: &[BlockCopies], local_chroma: [i8; 2],
                      leaf_trial: Option<&LeafSourceTrial>| {
            let (y, c) = data.split_at(self.lengths[0]);
            let (cb, cr) = c.split_at(self.lengths[1]);
            let low_delay = matches!(set, ReferenceSet::Between { refs, .. } if refs.second_is_past);
            if poc == anchor_poc && !low_delay && group.group_quantization.anchor[1..] != [0; 2] {
                return Err(WriteError::Configuration);
            }
            let role = match set {
                ReferenceSet::Between { retained, .. } if !low_delay => if retained {4} else {8},
                _ => 2,
            };
            if role == 2 {
                let mut offsets = replay_picture_map(poc, self.size, 2);
                if poc == anchor_poc && let Some(budget) = &terminal_budget {
                    if let Some(existing) = &mut offsets {
                        for (value, change) in existing.iter_mut().zip(budget) {
                            *value = (*value + *change).clamp(-3, 3);
                        }
                    } else {
                        offsets = Some(budget.clone());
                    }
                }
                if let Some(offsets) = offsets {
                    scratch.repair_b_ctus(offsets);
                }
            }
            let between_anchors = (bi.is_some() && !low_delay) || matches!(set, ReferenceSet::Pivot { .. });
            let bank = adaptive::reference_luma_target(poc, self.size, role);
            let target_refit = crate::scoped_once!(bool, ||
                crate::preset::tuning_var("R151_TARGET_REFIT").as_deref() == Ok("1"));
            let refit_target = bank.filter(|_| target_refit);
            let id = usize::from(poc - previous_poc);
            if role & 6 != 0 && bank.is_none() {
                if let Some(offsets) = forecast.as_ref().and_then(|plan| {
                    plan.regional_offsets.get(id).and_then(Option::as_deref)
                }) {
                    scratch.apply_reference_budget(offsets);
                }
            }
            let temporal_filter = temporal_source_filter.filter(|p| p.applies(role, distance) && bank.is_none())
                .and_then(|filter| {
                    if role != 8 {
                        Some(filter)
                    } else if Some(poc) != trailing_position {
                        if let Some(trial) = leaf_trial {
                            Some(filter.with_leaf_parameters(trial.parameters))
                        } else {
                            filter.for_leaf(poc)
                        }
                    } else {
                        None
                    }
                });
            let source_filter = || if let Some(filter) = temporal_filter {
                (|| {
                    let before = frames.get(id.checked_sub(2)?)?;
                    let previous = id.checked_sub(3).and_then(|n| frames.get(n)).copied();
                    let next = (!filter.past_only).then(|| {
                        frames.get(id).copied().or(filter_following).or_else(|| following.first().copied())
                    }).flatten();
                    let other = next.or(previous)?;
                    let predictor = filter.predictor_limit.filter(|_| role == 2).map(|limit| {
                        if let Some(planes) = adaptive::replay_filter_planes(poc, previous_poc, self.size, role) {
                            FilterPredictor { planes, stride: self.size[0], limit }
                        } else {
                            let primary = bi.map_or(reference, |pictures| pictures[0]);
                            FilterPredictor { planes: primary.planes(), stride: self.padded[0], limit }
                        }
                    });
                    Some(filter.apply([[y,cb,cr], anchor_source_planes(before, self.lengths),
                                       anchor_source_planes(other, self.lengths)], self.size,
                                      poc, role, next.is_some(), predictor))
                })()
            } else {
                anchor_source_filter.filter(|p| p.roles & role != 0 && bank.is_none()).and_then(|p| {
                    let before = frames.get(id.checked_sub(2)?)?;
                    let other = frames.get(id).or_else(|| following.first())
                        .or_else(|| id.checked_sub(3).and_then(|n| frames.get(n)))?;
                    Some(p.apply([[y,cb,cr], anchor_source_planes(before, self.lengths), anchor_source_planes(other, self.lengths)], self.size))
                })
            };
            let cache = temporal_leaf_cache.as_ref().filter(|_| role == 8 && temporal_filter.is_some());
            let owned = (leaf_trial.is_none() && cache.is_none()).then(&source_filter).flatten();
            let anchor_filtered = if let Some(trial) = leaf_trial {
                trial.filtered.get_or_init(source_filter).as_ref()
            } else {
                cache.map(|cache| &cache[id-1]).and_then(|entry|
                    entry.get_or_init(source_filter).as_ref()).or(owned.as_ref())
            };
            let use_temporal_guide = temporal_filter.is_some() && temporal_source_guide();
            let use_direct_filter = !use_temporal_guide
                && (temporal_filter.is_none() || !temporal_source_probe_only());
            let refit_target = refit_target.or_else(|| {
                anchor_filtered.filter(|_| use_temporal_guide).and_then(|planes| planes[0].as_deref())
            });
            let replaced_leaf_luma = role == 8 && use_direct_filter
                && anchor_filtered.is_some_and(|planes| planes[0].is_some());
            let [y, cb, cr] = if let Some(filtered) = anchor_filtered.filter(|_| use_direct_filter) {
                std::array::from_fn(|i| filtered[i].as_deref().unwrap_or([y,cb,cr][i]))
            } else { [y, cb, cr] };
            let (motion_hints, extra_motion_hints) = motion_flow.as_ref().map_or(([None; 2], [None; 2]), |flow| {
                let target = |list: usize, distance: u8| {
                    if distance == 0 { None }
                    else if list == 0 { id.checked_sub(usize::from(distance)) }
                    else { id.checked_add(usize::from(distance)) }
                };
                let targets = match set {
                    ReferenceSet::Between { refs, .. } => std::array::from_fn(|list| {
                        target(if low_delay { 0 } else { list }, refs.distances[list][0])
                    }),
                    ReferenceSet::Pivot { refs } => refs.pivot_distances().map(|distance| {
                        (distance != 0).then(|| id.checked_add_signed(-distance as isize)).flatten()
                    }),
                    _ => [Some(0), None],
                };
                let hints = targets.map(|target| target.and_then(|target| flow.hint(id, target, role)));
                if role == 2 {
                    if let (Some(field), Some(folder)) = (hints[0], flow_dump_directory()) {
                        field.dump(folder, poc, previous_poc);
                    }
                }
                if flow_observe() {
                    return ([None; 2], [None; 2]);
                }
                let extras = match set {
                    ReferenceSet::Between { refs, .. } if role & flow_extra_roles() != 0 =>
                        std::array::from_fn(|list| {
                            extra_b[list]?;
                            flow.hint(id, target(list, refs.distances[list][1])?, role)
                        }),
                    _ => [None; 2],
                };
                (hints, extras)
            });
            let refined = fine.as_ref().and_then(|plan| {
                let mut known = Vec::with_capacity(4);
                if !low_delay && let (ReferenceSet::Between { refs,.. }, Some([left,right])) = (set,bi) {
                    for (list,images) in [[Some(left),extra_b[0]], [Some(right),extra_b[1]]].into_iter().enumerate() {
                        for (i,image) in images.into_iter().enumerate() {
                            let Some(image) = image else { continue; };
                            let distance = usize::from(refs.distances[list][i]);
                            let reference = if list == 0 { id.checked_sub(distance) } else { Some(id+distance) };
                            if let Some(reference) = reference.filter(|n| *n != 0 && distance != 0) {
                                known.push((reference, reconstructed_luma(image,self.padded[0],self.size)));
                            }
                        }
                    }
                }
                plan.map(id,role,&known)
            });
            let coarse = forecast.as_ref().and_then(|plan| plan.reference_targets.as_ref())
                .and_then(|targets| targets[id].as_deref());
            let refined_map = refined.as_ref().and_then(|targets| targets.map.as_deref());
            let scale = if refined_map.is_some() {fine.as_ref().unwrap().options.scale} else {PROXY_SCALE};
            let map = refined_map.or(coarse);
            let refined_qp = refined.as_ref().and_then(|targets| targets.offsets.as_deref()).map(|offsets| QpMap {
                offsets,
                adjustment: fine.as_ref().unwrap().options.bands.unwrap().adjustment,
            });
            let weighted = projection.is_some_and(|settings| settings.usage.is_some());
            let filtered = previous_luma.filter(|_| role == 8 && bank.is_none() && !replaced_leaf_luma).map(|previous| {
                let plane = |offset: usize| &frames[offset][..self.lengths[0]];
                let past = if id == 1 { previous } else { plane(id - 2) };
                let next = plane(id);
                filter_leaf_luma(past, y, next)
            });
            let corrected = (bank.is_none() && filtered.is_none()
                && projection_guard.is_none() && !weighted).then(|| {
                let map = map?;
                if projection.is_some_and(|settings| settings.trace) {
                    eprintln!("R146_PROXY_TARGET\t{poc}\t{role}\t{}", map.iter().filter(|v| **v != 0).count());
                }
                Some(corrected_reference_luma(y, self.size, map, scale))
            }).flatten();
            let y = bank.filter(|_| !target_refit)
                .or(filtered.as_deref()).or(corrected.as_deref()).unwrap_or(y);
            let mut options = self.options;
            let c = if matches!(set, ReferenceSet::Between { .. }) {
                b_chroma
            } else {
                p_chroma
            };
            options.picture.add_chroma_offsets(c);
            let slice_offsets = if low_delay {
                signal_chroma_offsets.then(|| {
                    let ReferenceSet::Between { refs, .. } = set else { unreachable!() };
                    let desired = anchor_chroma_target(poc, refs.distances[0][0]);
                    let mut chroma = anchor_picture_chroma(poc);
                    if self.options.reference_chroma_budget && !end_of_input
                        && chroma == [0; 2]
                        && let ReferenceSet::Between { refs, .. } = set
                        && refs.distances[0][0] <= 8 && refs.distances[0][0] != refs.distances[1][0]
                    {
                        chroma = reference_chroma_offsets(
                            [cb, cr], reference, self.size, self.padded[0], qp, self.qp,
                            desired.chroma_qp_offsets,
                        );
                    }
                    anchor_slice_offsets(desired, chroma, poc, options.picture.chroma_qp_offsets)
                })
            } else if between_anchors {
                (signal_chroma_offsets && matches!(set, ReferenceSet::Between { .. }))
                    .then_some(local_chroma)
            } else {
                short_p_chroma
            };
            if let Some(offsets) = slice_offsets {
                let base = options.picture.chroma_qp_offsets;
                options.picture.add_chroma_offsets(offsets);
                options.slice_chroma = Some(std::array::from_fn(|i| options.picture.chroma_qp_offsets[i] - base[i]));
            }
            let orig_y = &data[..self.lengths[0]];
            let coded = adaptive::encode_picture(
                self.size, self.padded, [y, cb, cr], qp, 8, options,
                SliceMode::Predicted {
                    poc: NonZeroU8::new(poc).unwrap(),
                    references: set,
                    copies,
                    shift: 0,
                    split_scroll_edge: false,
                    allow_edge_search: false,
                    neutral_input: has_neutral_chroma([y, cb, cr]),
                    use_inter_neighbours: true,
                    tracking: Some(ReferenceTracking {
                        previous: Some(reference),
                        older: match set {
                            ReferenceSet::TwoPast { .. } => older.map(|(_, anchor)| anchor),
                            ReferenceSet::Pivot { .. } => extra_b[0],
                            _ => None,
                        },
                        bi,
                        extra_b: if between_anchors && bi.is_none() { [None; 2] } else { extra_b },
                        qp_map: refined_qp.or_else(|| forecast.as_ref()
                            .and_then(|plan| plan.offsets[usize::from(poc - previous_poc)].as_deref())
                            .map(|offsets| QpMap { offsets, adjustment: temporal_qp[usize::from(between_anchors)].unwrap().adjustment }))
                            .or_else(|| {
                                let offsets = if between_anchors { None } else { anchor_qp_offsets.as_deref() };
                                offsets.map(|offsets| QpMap { offsets, adjustment: QpAdjustment::Quantizer })
                            }),
                        coarse_source: forecast.as_ref()
                            .and_then(|plan| plan.source_planes.as_ref())
                            .map(|planes| planes[usize::from(poc - previous_poc)].samples.as_slice()),
                        motion_flow: motion_hints,
                        extra_motion_flow: extra_motion_hints,
                        projected_luma: projection_guard.zip(map).map(|(guard, map)| adaptive::ProjectedLuma {
                            guard, map, stride: self.size[0].div_ceil(scale), scale, poc, weighted,
                        }),
                        dependents: forecast.as_ref().and_then(|plan| plan.dependent_tiles.as_ref())
                            .and_then(|tiles| tiles[id].as_ref()),
                        refit_target,
                        search: ReferenceSearch::FineMotion,
                    }),
                },
                scratch,
            )?;
            if coded.leaf_preview.is_none()
                && let (Some(tracker), Some(recon)) = (&self.quality, coded.reference.as_ref())
            {
                tracker.record_frame(
                    self.quality_gop,
                    poc,
                    [orig_y, cb, cr],
                    recon,
                    self.size,
                    self.padded[0],
                    false,
                );
            }
            Ok(coded)
        };
        let references = older.map_or(ReferenceSet::Past(distance), |(poc, _)| {
            ReferenceSet::TwoPast { recent: distance, older: anchor_poc - poc }
        });
        let anchor = if use_p && low_delay.is_some() {
            encode(&mut self.scratch, frames.last().unwrap(), anchor_qp,
                anchor_poc, references, &past, None, [None; 2], &copies, [0; 2], None)?
        } else if compound {
            // Both motion hypotheses interpolate the same decoded reference.
            let mut refs = BReferenceSet::past_pair(distance, distance);
            if let Some((older_poc, _)) = older {
                // This anchor uses only the recent picture. Its interval may
                // still refer to the older picture and needs it in the DPB.
                refs.distances[0][1] = anchor_poc - older_poc;
            }
            encode(&mut self.scratch, frames.last().unwrap(),
                anchor_qp, anchor_poc,
                ReferenceSet::Between { refs, retained: true, weight: 8 }, &past,
                Some([&past; 2]), [None; 2], &copies, [0; 2], None)?
        } else if let Some((_, (older_poc, earlier))) = low_delay.zip(older) {
            let newer = distance;
            let older = anchor_poc - older_poc;
            let mut refs = BReferenceSet::past_pair(newer, older);
            let mut extra = [None; 2];
            let mut secondary = if shared_past_search().is_some_and(|(span, _)| distance >= span) { 3 } else { 0 };
            #[cfg(r292_reference_lists)]
            if let Some(mask) = secondary_reference_mask("R292_ANCHOR_SECONDARY", anchor_poc) {
                secondary = mask;
            }
            for (list, (distance, picture)) in [(older, earlier), (newer, &past)].into_iter().enumerate() {
                if secondary & (1 << list) != 0 {
                    refs.distances[list][1] = distance;
                    refs.active[list] = 2;
                    extra[list] = Some(picture);
                }
            }
            #[cfg(r352_anchor_weight)]
            let weight = low_delay_luma_weight(anchor_poc, &past, earlier,
                frames.last().unwrap(), self.size, self.padded[0]);
            #[cfg(not(r352_anchor_weight))]
            let weight = 8;
            let average = self.scratch.take_b_blend(&past, earlier, weight);
            let trial = encode(&mut self.scratch, frames.last().unwrap(),
                anchor_qp, anchor_poc,
                ReferenceSet::Between { refs, retained: true, weight }, &average,
                Some([&past, earlier]), extra, &copies, [0; 2], None)?;
            self.scratch.recycle_b_blend(average);
            trial
        } else {
            encode(&mut self.scratch, frames.last().unwrap(), anchor_qp, anchor_poc,
                references, &past, None, [None; 2], &copies, [0; 2], None)?
        };
        let next = anchor.reference.ok_or(WriteError::Raster)?;
        let mut samples = Vec::with_capacity(frames.len());
        samples.push((frames.len()-1, anchor.sample));
        let trailing = trailing_position.map(|poc| (poc, OnceLock::new()));
        if let Some(send) = handoff.filter(|_| trailing.is_none()) {
            let _ = send.send(GroupReferences {
                recent: next.clone(),
                older: retain_older.then(|| (previous_poc, past.clone())),
                carried_b: false,
            });
        }
        let share_carried = |poc, carried: &Reference| {
            if let Some(send) = handoff {
                let _ = send.send(GroupReferences {
                    recent: next.clone(), older: Some((poc, carried.clone())), carried_b: true,
                });
            }
        };
        let announce = (handoff.is_some() && trailing.is_some())
            .then_some(&share_carried as &(dyn Fn(u8, &Reference) + Sync));
        if let Some(first_done) = wait_before_b {
            let waited = match shared_workers {
                Some(pool) => pool.release_caller_while(|| first_done.recv()),
                None => first_done.recv(),
            };
            waited.map_err(|_| WriteError::Raster)?;
        }
        if hierarchy {
            let b_mode = b_reference_mode();
            let ancestors = (b_mode > 0).then(|| {
                let mut ancestors = BAncestors::default().with(previous_poc, &past).with(anchor_poc, &next);
                if b_mode == 2 {
                    if let Some((poc, picture)) = older {
                        ancestors = ancestors.with(*poc, picture);
                    }
                }
                ancestors
            });
            let schedule = if parallel_b_search() {
                b_parallelism()
            } else {
                BParallelism::SERIAL
            };
            let pool = match schedule {
                BParallelism::Workers(workers) if workers > 1 && shared_workers.is_none()
                    && crate::preset::tuning_var_os("R213_B_SHARED").is_some() => Some(BWorkerPool::new(workers)),
                _ => None,
            };
            let schedule = shared_workers.or(pool.as_ref()).map_or(schedule, BParallelism::Shared);
            let middle = if distance > 1 {
                selected_b_midpoint(0, usize::from(distance), b_plan.as_ref())
            } else { 0 };
            let worker = if matches!(schedule, BParallelism::Shared(_))
                || schedule.split(middle, distance as usize - middle).is_some() {
                Some(self.b_scratch.get_or_insert_with(PictureScratch::default))
            } else {
                None
            };
            Self::encode_b_range(
                frames, &mut self.scratch, previous_poc, previous_poc, [&past, &next],
                [0; 4], retain_older, ancestors, b_quantization, &mut samples, &encode, &copies, self.size,
                self.padded[0], worker, schedule, b_plan.as_ref(),
                short_repair.then_some(anchor_poc), anchor_poc, trailing.as_ref(), previous_tail, announce, None,
                branch_carry_capacity(planned_depth),
            )?;
            if let Some(pool) = &pool {
                pool.report(previous_poc, anchor_poc);
            }
        } else if distance > 1 {
            let average = self.scratch.take_b_blend(&past, &next, 8);
            for (i, frame) in frames[..frames.len()-1].iter().enumerate() {
                let back = (i + 1) as u8;
                let coded = encode(&mut self.scratch, frame, b_quantization.base, previous_poc + back,
                    ReferenceSet::Between { refs: BReferenceSet::bracket(back, distance - back, [0; 4], None),
                        retained: false, weight: 8 },
                    &average, Some([&past, &next]), [None; 2], &copies, [0; 2], None)?;
                samples.push((i, coded.sample));
                self.scratch.recycle_reference(coded.reference);
            }
            self.scratch.recycle_b_blend(average);
        }
        self.older_is_b = trailing.is_some();
        if retain_older {
            let kept = if let Some((position, hold)) = trailing {
                let carried = hold.into_inner().ok_or(WriteError::Raster)?;
                if carry_final_leaf(anchor_poc) {
                    // The promoted leaf is last in decode order. No other
                    // picture in this group has to keep it in its RPS.
                    let Some((index, sample)) = samples.last_mut() else { return Err(WriteError::Raster); };
                    if usize::from(position - previous_poc) != *index + 1
                        || sample.get(4) != Some(&0)
                    {
                        return Err(WriteError::Raster);
                    }
                    sample[4] = 1 << 1; // TRAIL_R, same POC and slice payload.
                }
                if crate::preset::tuning_var_os("R172_CARRY_TRACE").is_some() {
                    eprintln!("R172_CARRY\t{previous_poc}\t{anchor_poc}\t{position}");
                }
                self.scratch.recycle_reference(Some(past));
                (position, carried)
            } else {
                (previous_poc, past)
            };
            let previous = self.older_anchor.replace(kept);
            self.scratch.recycle_reference(previous.map(|(_, anchor)| anchor));
        } else {
            self.scratch.recycle_reference(Some(past));
        }
        self.reference = Some(next);
        Ok(samples)
    }

    fn anchor_quantization(&self, group: &ReorderedGroup<'_>, has_older: bool) -> AnchorQuantization {
        let ReorderedGroup {
            frames, previous_poc, sizes: [p_delta, _], hierarchy, planned_span,
            quantizer_span, anchor_qp_offset, nominal_span, end_of_input, ..
        } = *group;
        let distance = frames.len() as u8;
        let knob = |name| crate::preset::tuning_var(name).ok().and_then(|value| value.parse::<i8>().ok())
            .unwrap_or(0).clamp(-12, 12);
        let quantizer_span = quantizer_span.unwrap_or(distance);
        let short_anchor = quantizer_span < nominal_span
            && (!planned_span || knob("R153_NORMAL_SPAN_QP") == 0);
        let tail_q = if quantizer_span == 1 && crate::preset::tuning_var_os("R119_SINGLE_P_DELTA").is_some() {
            knob("R119_SINGLE_P_DELTA")
        } else if short_anchor {
            knob("R108_TAIL")
        } else { 0 };
        let anchor_poc = previous_poc + distance;
        let low_delay = low_delay_anchor_settings().filter(|policy| {
            hierarchy && (policy.minimum_span..=policy.maximum_span).contains(&distance)
        });
        let use_p = long_anchor_as_p(anchor_poc);
        let planned_short_delta = if planned_span && short_anchor && slice_chroma_repair()
            && low_delay.is_some() && has_older && !use_p
        {
            planned_short_anchor_qp(distance)
        } else {
            0
        };
        let opening_qp = if anchor_poc <= nominal_span { opening_anchor_qp_step(distance) } else { 0 };
        let terminal_delta = if end_of_input { knob("R239_TERMINAL_QP").clamp(-2, 3) } else { 0 };
        let detail_delta = if previous_poc != 0 && !end_of_input && distance >= nominal_span.max(4) {
            anchor_detail_step(frames, self.size)
        } else {
            0
        };
        let nominal_delta = p_delta.saturating_add(tail_q);
        let anchor_delta = nominal_delta.saturating_add(opening_qp)
            .saturating_add(terminal_delta)
            .saturating_add(planned_short_delta)
            .saturating_add(detail_delta)
            .saturating_add(anchor_qp_offset.unwrap_or_else(|| anchor_qp_experiment(anchor_poc)))
            .saturating_add(group.group_quantization.anchor[0]);
        let compound_qp = low_delay.and_then(|policy| {
            if !has_older {
                opening_compound_qp(distance)
            } else {
                repeated_anchor_reference(distance).then(|| policy.qp_delta(distance))
            }
        });
        let anchor_adjustment = low_delay.filter(|_| has_older)
            .map_or_else(|| compound_qp.unwrap_or(0), |policy| policy.qp_delta(distance));
        let anchor_qp = self.qp.saturating_add_signed(anchor_delta).min(51)
            .saturating_add_signed(anchor_adjustment).min(51);
        AnchorQuantization {
            span: quantizer_span, short: short_anchor, qp: anchor_qp,
            nominal_qp: self.qp.saturating_add_signed(nominal_delta).min(51),
            low_delay, use_p, compound: compound_qp.is_some(), planned_short_delta,
        }
    }

    fn encode_b_range(
        frames: &[&[u8]],
        scratch: &mut PictureScratch,
        root_poc: u8,
        previous_poc: u8,
        [past, future]: [&Reference; 2],
        hold: [u8; 4],
        retain_older: bool,
        ancestors: Option<BAncestors<'_>>,
        group_quantization: BGroupQuantization,
        samples: &mut Vec<(usize, Vec<u8>)>,
        encode: &(impl Fn(&mut PictureScratch, &[u8], u8, u8, ReferenceSet, &Reference,
                          Option<[&Reference; 2]>, [Option<&Reference>; 2], &[BlockCopies], [i8; 2],
                          Option<&LeafSourceTrial>)
            -> Result<adaptive::EncodedPicture, WriteError> + Sync),
        copies: &[BlockCopies],
        size: [usize; 2],
        stride: usize,
        mut worker: Option<&mut PictureScratch>,
        parallelism: BParallelism<'_>,
        plan: Option<&BHierarchyPlan>,
        short_anchor_poc: Option<u8>,
        group_end: u8,
        trailing: Option<&(u8, OnceLock<Reference>)>,
        previous_tail: bool,
        announce: Option<&(dyn Fn(u8, &Reference) + Sync)>,
        flat_position: Option<u8>,
        carry_capacity: usize,
    ) -> Result<(), WriteError> {
        let distance = frames.len() as u8;
        if distance < 2 { return Ok(()); }
        let from = usize::from(previous_poc - root_poc);
        let middle = flat_position.unwrap_or_else(|| selected_b_midpoint(from, from + usize::from(distance), plan) as u8);
        let poc = previous_poc + middle;
        let keep = hold.map(|p| if p == 0 { 0 } else { p - poc });
        let retained = flat_position.is_none() && distance > 2;
        let pivot = if retained { pivot_anchor(poc) } else { None };
        let source = frames[usize::from(middle)-1];
        let weight = long_b_weight(distance).unwrap_or_else(|| match crate::preset::tuning_var("R108_WEIGHT").ok().and_then(|s|s.parse::<u8>().ok()).unwrap_or(0) {
            1 => ((u16::from(distance - middle) * 16 + u16::from(distance) / 2) / u16::from(distance)) as u8,
            2 => Reference::select_weight(past, future, source, size, stride),
            _ => 8,
        });
        // The right subtree uses an inner B picture as its past reference.
        // Keep the root past anchor available for the next P picture.
        let past_keep = (retain_older && previous_poc != root_poc).then_some(poc - root_poc);
        let (mut refs, mut extra_b) = ancestors.map_or_else(
            || (BReferenceSet::bracket(middle, distance - middle, keep, past_keep), [None; 2]),
            |pictures| pictures.around(poc),
        );
        if primary_b_references_only() || !short_secondary_scope(retained) {
            refs.active = [1; 2];
            extra_b = [None; 2];
        }
        #[cfg(r292_reference_lists)]
        if let Some(mask) = secondary_reference_mask("R292_INTERIOR_SECONDARY", poc).or_else(||
            preview_secondary_lists(source, [past, future], extra_b, size, stride, retained, weight, poc))
        {
            for (list, picture) in extra_b.iter_mut().enumerate() {
                if mask & (1 << list) == 0 && refs.active[list] > 1 {
                    refs.active[list] = 1;
                    *picture = None;
                }
            }
        }
        debug_assert_eq!(refs.distances.map(|list| list[0]), [middle, distance - middle]);
        let set = ReferenceSet::Between { refs, retained, weight };
        let average = scratch.take_b_blend(past, future, weight);
        let carried = trailing.is_some_and(|(position, _)| *position == poc);
        let quantizer_span = plan.and_then(|choice| choice.nominal_spans.as_ref())
            .map_or(if retained { distance } else { 2 }, |spans| spans[usize::from(poc - root_poc)]);
        let encode_picture = |scratch: &mut PictureScratch, leaf_trial: Option<&LeafSourceTrial>|
            -> Result<adaptive::EncodedPicture, WriteError>
        {
            let position = BPicturePosition { poc, quantizer_span, retained, carried };
            let quantization = b_picture_quantization(group_quantization, position, source, size, || {
                Some(Reference::leaf_features([past, future, &average], source, size, stride))
            });
            let nominal_qp = quantization.nominal;
            let middle_qp = quantization.before_texture;
            let mut trial_qp = quantization.target;
            #[cfg(r372_leaf_texture)]
            let texture_chroma = quantization.chroma;
            let budget = if !retained { leaf_budget() } else {[0;5]};
            let repair = (!retained).then(leaf_reconstruction_repair).flatten();
            let leaf_preview = repair.and_then(|_| leaf_preview_settings());
            let full_repair = repair.filter(|_| leaf_preview.is_none_or(|plan| !plan.one_pass));
            let extra_cr = (!retained).then(|| extra_cr_repair(group_end - root_poc)).flatten();
            let chroma_limits = chroma_preview_limits(retained, distance)
                .or_else(|| extra_cr.map(|_| ([0; 2], 1)));
            let preview = if retained {
                (distance >= retained_preview_minimum_span()).then(retained_preview_settings).flatten()
            } else {
                leaf_preview.zip(repair.map(|(_, step, _)| step))
            };
            let preview = preview.or_else(|| chroma_limits.map(|_| {
                (LeafPreviewSettings { sample_step: 8, thresholds: None, one_pass: true }, 1)
            })).filter(|_| pivot.is_none());
            let mut repaired = false;
            let chroma_offsets = if slice_chroma_repair() {
                let nominal = if retained {
                    retained_chroma_offsets(distance)
                } else {
                    disposable_chroma_offsets()
                };
                let extra = b_picture_chroma_adjustment(poc, retained);
                let [_, cb, cr] = group_quantization.group.for_b(retained || carried);
                let group_offsets = [cb, cr];
                let mut offsets = std::array::from_fn(|i| {
                    let offset = nominal[i] + extra[i] + group_offsets[i];
                    #[cfg(r372_leaf_texture)]
                    let offset = offset + texture_chroma[i];
                    offset
                });
                let opening_span = (group_end - root_poc).saturating_mul(opening_leaf_cr_groups());
                if !retained && root_poc < opening_span {
                    offsets[1] = offsets[1].min(0);
                }
                if !retained {
                    let luma_step = adaptive::fixed_leaf_chroma_step(poc);
                    offsets = offsets.map(|offset| offset - luma_step);
                }
                offsets
            } else {
                [0; 2]
            };
            let mut local_chroma = chroma_offsets;
            let mut local_repair = pivot.is_none().then(|| replay_repair_map(poc, size, retained)).flatten();
            let coarse_area = (!retained).then(|| leaf_coarse_regions(poc)).flatten();
            let coarse = coarse_area.and_then(|_| PreviewRepair::for_coarsening(poc));
            let automatic_coarse = (!retained && coarse_area.is_none())
                .then(|| PreviewCoarsening::for_span(group_end - root_poc)).flatten();
            let near_repair = (!retained).then(PreviewNearRepair::read).flatten();
            let mut automatic_area = None;
            let mut coarse_weights = None;
            let contrast_mse_limit = (!retained).then(adaptive::leaf_contrast_mse_limit).flatten();
            let mut restrict_leaf_contrast = contrast_mse_limit.is_some();
            let texture_mse_limit = retained.then(adaptive::retained_texture_mse_limit).flatten();
            let mut allow_retained_texture_step = false;
            if let Some((plan, step)) = preview {
                #[cfg(r373_retained_budget)]
                let region_budget = (retained && local_repair.is_none())
                    .then(RetainedRegionBudget::read).flatten();
                let regional = PreviewRepair::for_picture(retained);
                let collect = coarse.is_some() || automatic_coarse.is_some() || near_repair.is_some()
                    || regional.is_some_and(|policy| policy.influence != 0);
                #[cfg(r294_preview_allocation)]
                let local_preview = (!retained && local_repair.is_none() && plan.thresholds.is_some())
                    .then(|| LocalPreviewRepair::for_picture(poc)).flatten();
                #[cfg(r294_preview_allocation)]
                let collect = collect || local_preview.is_some_and(|policy| policy.weights.influence != 0);
                #[cfg(r373_retained_budget)]
                let collect = collect || region_budget.is_some();
                scratch.begin_b_preview(plan.sample_step, chroma_limits.is_some(), collect);
                let probe = encode(scratch, source, trial_qp, poc, set, &average, Some([past, future]), extra_b, copies, chroma_offsets, leaf_trial)?;
                let measurements = probe.leaf_preview.ok_or(WriteError::Raster)?;
                let [mse, structure, cb, cr] = measurements.scores;
                if let Some(limit) = contrast_mse_limit {
                    restrict_leaf_contrast = mse > limit;
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("R379_LEAF\t{poc}\t{mse}\t{}", u8::from(restrict_leaf_contrast));
                    }
                }
                #[cfg(r373_retained_budget)]
                let plan = if let Some(policy) = region_budget.filter(|_| !measurements.regions.is_empty()) {
                    if let Some((map, pressure, count, delta)) = policy.allocate(size, &measurements) {
                        if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                            eprintln!("R373_REFERENCE\t{poc}\t{pressure}\t{count}\t{delta}");
                        }
                        local_repair = Some(map);
                    }
                    LeafPreviewSettings { thresholds: None, ..plan }
                } else {
                    plan
                };
                scratch.recycle_reference(probe.reference);
                coarse_weights = coarse.and_then(|policy| policy.weights(size, &measurements));
                if coarse_area.is_some_and(|area| area > 0) {
                    // A large curvature score selects a textured region for
                    // coarsening. Measured error lowers its priority.
                    if let Some(weights) = &mut coarse_weights {
                        for weight in weights {
                            *weight = 1024 * 1024 / *weight;
                        }
                    }
                }
                let refine = |policy: BRepairRegions, step| {
                    let weights = regional.and_then(|config| config.weights(size, &measurements));
                    if crate::preset::tuning_var_os("R262_PREVIEW_TRACE").is_some() {
                        eprintln!("R262_PREVIEW\t{poc}\t{retained}\t{mse}\t{structure}\t{}\t{}",
                            policy.percent, measurements.regions.len());
                    }
                    policy.select(source, [past, future], size, stride, step, weights.as_deref())
                };
                if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                    let label = if retained { "RETAINED_PREVIEW" } else { "LEAF_PREVIEW" };
                    eprintln!("{label} {poc} {mse} {structure}");
                    if chroma_limits.is_some() {
                        eprintln!("CHROMA_PREVIEW {poc} {cb} {cr}");
                    }
                }
                let mut chroma_steps = chroma_limits.map_or([0; 2], |(limits, step)| {
                    let errors = [cb, cr];
                    std::array::from_fn(|i| if limits[i] != 0 && errors[i] >= limits[i] { step } else { 0 })
                });
                if let Some((_, step)) = extra_cr.filter(|&(threshold, _)| cr >= threshold) {
                    chroma_steps[1] = chroma_steps[1].max(step);
                }
                let local_budget = regional.zip(plan.thresholds).and_then(|(config, (error, loss))| {
                    let default = BRepairRegions::read(retained).unwrap_or(BRepairRegions {
                        percent: 100,
                        ranking: RepairRanking::Curvature,
                    });
                    let cap = config.cap_regions(Some(default))?.percent;
                    let percent = config.transition_percent([mse, structure], [error, loss], cap)?;
                    Some(BRepairRegions { percent, ..default })
                });
                if let Some(policy) = local_budget.filter(|policy| policy.percent > 0) {
                    local_repair.get_or_insert_with(|| refine(policy, step));
                }
                let luma_step = if local_budget.is_none()
                    && plan.thresholds.is_some_and(|(error, loss)| mse >= error && structure >= loss)
                {
                    step
                } else { 0 };
                if local_budget.is_none() && luma_step == 0 && retained && root_poc != 0 && local_repair.is_none()
                    && let Some((margin, policy)) = carry_b_repair()
                    && let Some((error, loss)) = plan.thresholds
                    && mse >= error && structure < loss && loss - structure <= margin
                {
                    #[cfg(r294_preview_allocation)]
                    let policy = BRepairRegions {
                        percent: carry_repair_percent(poc, loss - structure, margin, policy.percent), ..policy
                    };
                    if policy.percent != 0 {
                        local_repair = Some(refine(policy, step));
                    }
                    #[cfg(r294_preview_allocation)]
                    if crate::preset::tuning_var_os("R294_TRACE").is_some() {
                        eprintln!("R294_CARRY\t{poc}\t{mse}\t{structure}\t{}\t{}", loss - structure, policy.percent);
                    }
                }
                if local_budget.is_none() && luma_step == 0 && retained && root_poc != 0 && local_repair.is_none()
                    && let Some((error, loss)) = plan.thresholds
                    && let Some(regions) = RetainedPreviewMargin::read().and_then(|margin| {
                        margin.near(distance, [mse, structure], [error, loss])
                    })
                {
                    // Short retained spans can look quiet on the sparse grid
                    // even when their structural loss warrants a local repair.
                    local_repair = Some(refine(regions, step));
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("R175_RETAINED_REPAIR {poc} {distance} {mse} {structure}");
                    }
                }
                #[cfg(r294_preview_allocation)]
                let luma_step = if luma_step != 0
                    && let Some((policy, limits)) = local_preview.zip(plan.thresholds)
                    && let Some(percent) = policy.percent([mse, structure], [limits.0, limits.1])
                {
                    if percent != 0 {
                        let regions = BRepairRegions { percent, ranking: RepairRanking::NormalizedError };
                        let weights = policy.weights.weights(size, &measurements);
                        local_repair = Some(regions.select(source, [past, future], size, stride, luma_step, weights.as_deref()));
                    }
                    if crate::preset::tuning_var_os("R294_TRACE").is_some() {
                        eprintln!("R294_PREVIEW\t{poc}\t{mse}\t{structure}\t{percent}");
                    }
                    0
                } else { luma_step };
                let luma_step = if luma_step != 0 && (retained || local_repair.is_none()) {
                    let policy = BRepairRegions::read(retained).or_else(|| {
                        if retained { return None; }
                        LeafPreviewTransition::read()?.regions([mse, structure], plan.thresholds?)
                    });
                    let policy = regional.map_or(policy, |config| config.cap_regions(policy));
                    if let Some(policy) = policy {
                        local_repair.get_or_insert_with(|| refine(policy, luma_step));
                        if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                            eprintln!("LEAF_LOCAL_REPAIR {poc} {}", policy.percent);
                        }
                    }
                    if local_repair.is_some() { 0 } else { luma_step }
                } else { luma_step };
                let step = if slice_chroma_repair() {
                    local_chroma = std::array::from_fn(|i| chroma_offsets[i] - chroma_steps[i] as i8);
                    luma_step
                } else {
                    luma_step.max(chroma_steps[0]).max(chroma_steps[1])
                };
                if step != 0 {
                    trial_qp = trial_qp.saturating_sub(step);
                    repaired = true;
                }
                #[cfg(r366_retained_budget)]
                if step == 0 && retained && local_repair.is_none() && chroma_steps == [0; 2]
                    && plan.thresholds.is_some() && trial_qp < 51
                    && retained_coarse_limits().is_some_and(|[error, loss]| mse < error && structure < loss)
                {
                    trial_qp += 1;
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("R366_RETAINED_COARSE {poc} {mse} {structure} {trial_qp}");
                    }
                }
                if !repaired && local_repair.is_none()
                    && let Some((policy, (error, loss))) = near_repair.zip(plan.thresholds)
                    && let Some(percent) = policy.coverage([mse, structure], [error, loss])
                {
                    let weights = PreviewRepair { cap: 0, influence: 75, structure: 65, transition: 0 };
                    let offsets = weights.weights(size, &measurements);
                    let regions = BRepairRegions { percent, ranking: policy.ranking };
                    local_repair = Some(regions.select(source, [past, future], size, stride, 1, offsets.as_deref()));
                    if crate::preset::tuning_var_os("R297_COARSE_TRACE").is_some() {
                        eprintln!("R297_NEAR\t{poc}\t{mse}\t{structure}\t{percent}");
                    }
                }
                if !repaired && local_repair.is_none() && chroma_steps == [0; 2]
                    && let Some((policy, (error, loss))) = automatic_coarse.zip(plan.thresholds)
                    && let Some(percent) = policy.coverage([mse, structure], [error, loss])
                {
                    automatic_area = Some(percent);
                    let weights = PreviewRepair { cap: 0, influence: 75, structure: 65, transition: 0 };
                    coarse_weights = weights.weights(size, &measurements).map(|mut weights| {
                        for weight in &mut weights {
                            *weight = 1024 * 1024 / *weight;
                        }
                        weights
                    });
                    if crate::preset::tuning_var_os("R297_COARSE_TRACE").is_some() {
                        eprintln!("R297_COARSEN\t{poc}\t{mse}\t{structure}\t{percent}");
                    }
                }
                #[cfg(r391_leaf_preview_step)]
                if !retained && plan.one_pass && slice_chroma_repair()
                    && trailing.is_none_or(|(position, _)| *position != poc)
                    && trial_qp < 51 && budget[0] == 0
                    && !repaired && local_repair.is_none()
                    && coarse_area.is_none() && automatic_area.is_none()
                    && chroma_steps == [0; 2]
                    && adaptive::matched_video_qp().is_none()
                    && adaptive::fixed_picture_qp(poc, 8).is_none()
                    && leaf_preview_allows_coarser_luma(source, size, [mse, structure], poc)
                {
                    let step = leaf_preview_quantization_step([mse, structure]).min(51 - trial_qp);
                    trial_qp += step;
                    // Counter the luma step in the slice offsets for both chroma planes.
                    local_chroma = local_chroma.map(|offset| offset - step as i8);
                }
                if let Some(limit) = texture_mse_limit {
                    // Use the preview at the original quantizer, before changing textured CTUs.
                    allow_retained_texture_step = plan.one_pass && (1..=limit).contains(&mse)
                        && !repaired && local_repair.is_none() && trial_qp <= middle_qp;
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("R393_RETAINED_TEXTURE\t{poc}\t{mse}\t{}", u8::from(allow_retained_texture_step));
                    }
                }
            }
            if local_repair.is_none()
                && !retained
                && pivot.is_none()
                && refs.active[1] > 1
                && short_anchor_poc.and_then(|end| end.checked_sub(poc)) == Some(refs.distances[1][1])
            {
                if let Some(policy) = BRepairRegions::short_reference() {
                    local_repair = Some(policy.select(source, [past, future], size, stride, 1, None));
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("TAIL_LEAF_REPAIR {poc}");
                    }
                }
            }
            if !retained && root_poc != 0 && local_repair.is_none()
                && previous_tail
                && let Some((max_age, repair)) = carried_leaf_repair()
                && group_end - poc <= max_age
            {
                local_repair = Some(repair.select(source, [past, future], size, stride, 1, None));
            }
            if let Some(area) = coarse_area.or(automatic_area.filter(|_| local_repair.is_none())) {
                coarsen_leaf_regions(area, source, [past, future], size, stride, &mut local_repair,
                    coarse_weights.as_deref());
            }
            if pivot.is_none() && let Some(additional) = replay_picture_map(poc, size, 3) {
                if let Some(current) = &mut local_repair {
                    assert_eq!(current.len(), additional.len());
                    for (value, step) in current.iter_mut().zip(additional) {
                        *value = value.saturating_add(step).clamp(-3, 3);
                    }
                } else {
                    local_repair = Some(additional);
                }
            }
            if let Some(offsets) = local_repair {
                scratch.repair_b_ctus(offsets);
            }
            if retained && pivot.is_none() {
                scratch.prepare_retained_refit(distance);
                if allow_retained_texture_step {
                    scratch.allow_retained_texture_step();
                }
            }
            scratch.begin_b_leaf(!retained && (full_repair.is_some() && !repaired || budget[0] != 0));
            let reconstructed = loop {
                if let Some(pivot) = pivot {
                    let refs = BReferenceSet { active: [u8::from(!pivot.future_only), 1], ..refs };
                    let (first, second) = if pivot.future_only { (future, None) } else { (past, Some(future)) };
                    let qp = trial_qp.saturating_add_signed(pivot.qp_delta).min(51);
                    break encode(scratch, source, qp, poc, ReferenceSet::Pivot { refs },
                        first, None, [second, None], copies, [0; 2], leaf_trial)?;
                }
                scratch.restrict_leaf_contrast(restrict_leaf_contrast);
                let trial = encode(scratch, source, trial_qp, poc, set, &average, Some([past, future]), extra_b, copies, local_chroma, leaf_trial)?;
                if let Some((limit, step, minimum_luma_error)) = full_repair.filter(|_| !repaired && trial_qp != 0) {
                    let score = trial.reference.as_ref().ok_or(WriteError::Raster)?.leaf_distortion(source, size, stride);
                    if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                        eprintln!("LEAF_SCORE {poc} {trial_qp} {} {}", score[0], score[3]);
                    }
                    if score[3] > limit && score[0] >= minimum_luma_error {
                        if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                            eprintln!("REPAIR {poc} {trial_qp} {}", score[3]);
                        }
                        scratch.recycle_reference(trial.reference);
                        scratch.retry_b_leaf();
                        trial_qp = trial_qp.saturating_sub(step);
                        repaired = true;
                        continue;
                    }
                }
                if budget[0] == 0 || trial_qp <= nominal_qp { break trial; }
                let errors = trial.reference.as_ref().ok_or(WriteError::Raster)?.leaf_distortion(source,size,stride);
                let pass = errors.into_iter().zip(budget).all(|(error,limit)| error <= limit);
                if crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some() {
                    eprintln!("BUDGET {poc} {trial_qp} {} {pass}",errors.map(|e|e.to_string()).join(","));
                }
                if pass { break trial; }
                scratch.recycle_reference(trial.reference);
                scratch.retry_b_leaf();
                let reduction = if budget[4] == 0 {
                    let excess = errors.into_iter().zip(budget)
                        .map(|(error,limit)| error.saturating_mul(100)/limit.max(1)).max().unwrap();
                    match excess { 0..=109 => 1, 110..=134 => 2, 135..=164 => 3, _ => 4 }
                } else { budget[4] as u8 };
                trial_qp = trial_qp.saturating_sub(reduction).max(nominal_qp);
            };
            Ok(reconstructed)
        };
        let reconstructed = encode_picture(scratch, None)?;
        if !retained && !carried && let Some(trials) = LeafSourceTrials::read()? {
            for (index, &parameters) in trials.parameters.iter().enumerate() {
                let trial = LeafSourceTrial { parameters, filtered: std::cell::OnceCell::new() };
                let mut trial_scratch = PictureScratch::default();
                let picture = encode_picture(&mut trial_scratch, Some(&trial))?;
                trials.write(index, poc, &picture.sample)?;
            }
        }
        scratch.recycle_b_blend(average);
        samples.push((usize::from(poc - root_poc) - 1, reconstructed.sample));
        if !retained {
            if let Some((_, output)) = trailing.filter(|(position, _)| *position == poc) {
                let carried = reconstructed.reference.ok_or(WriteError::Raster)?;
                if let Some(announce) = announce { announce(poc, &carried); }
                output.set(carried).map_err(|_| WriteError::Raster)?;
            } else {
                scratch.recycle_reference(reconstructed.reference);
            }
            return Ok(());
        }
        let center = reconstructed.reference.ok_or(WriteError::Raster)?;
        if let Some(announce) = announce.filter(|_| trailing.is_some_and(|(position, _)| *position == poc)) {
            announce(poc, &center);
        }
        let ancestors = ancestors.map(|pictures| {
            if plan.is_some_and(|plan| plan.forward) {
                debug_assert_eq!(middle, 1);
                pictures.advance_forward(root_poc, poc, &center)
            } else {
                pictures.with(poc, &center)
            }
        });
        let (left, right) = frames.split_at(usize::from(middle));
        let left_hold = [previous_poc + distance, hold[0], hold[1], hold[2]];
        let branches = [
            (left, previous_poc, [past, &center], left_hold),
            (right, poc, [&center, future], hold),
        ];
        let flat = plan.filter(|_| previous_poc == root_poc && previous_poc + distance == group_end)
            .map_or([false; 2], |p| p.flat_branches);
        let descendant_capacity = if carry_capacity != 0 && branch_carry_level() == 2 {
            carry_capacity
        } else {
            0
        };
        let handoff_branch = if announce.is_some() && descendant_capacity == 0 && prefer_handoff_branch() {
            trailing.and_then(|&(position, _)| {
                (position > previous_poc && position < previous_poc + distance && position != poc)
                    .then_some(usize::from(position > poc))
            })
        } else {
            None
        };
        let run_branch = |branch: usize, scratch: &mut PictureScratch, samples: &mut ReorderedSamples,
                          spare: Option<&mut PictureScratch>, schedule: BParallelism<'_>| {
            let (frames, previous, references, hold) = branches[branch];
            if flat[branch] {
                for position in 1..frames.len() as u8 {
                    Self::encode_b_range(frames, scratch, root_poc, previous, references, hold,
                        retain_older, ancestors, group_quantization, samples, encode, copies, size, stride, None,
                        BParallelism::SERIAL, plan, short_anchor_poc, group_end, trailing,
                        previous_tail, announce, Some(position), 0)?;
                }
                Ok(())
            } else {
                Self::encode_b_range(frames, scratch, root_poc, previous, references, hold,
                    retain_older, ancestors, group_quantization, samples, encode, copies, size, stride, spare,
                    schedule, plan, short_anchor_poc, group_end, trailing, previous_tail, announce, None, descendant_capacity)
            }
        };
        let carry = (carry_capacity != 0 && flat == [false; 2]
            && !plan.is_some_and(|plan| plan.forward)
            && trailing.is_none_or(|(position, _)| *position >= poc)
            && right.len() > 2)
            .then(|| {
                let donor = trailing_b_reference(from, from + usize::from(middle), plan)?;
                let mut right = ancestors?;
                let height = b_range_height(from + usize::from(middle), from + usize::from(distance), plan);
                let base = right.pictures.iter().flatten().count();
                let mut expired = None;
                let replacement = crate::preset::tuning_var("R306_REPLACE_OUTSIDE").ok();
                if base + height > carry_capacity || replacement.as_deref() == Some("only") {
                    if base + height > carry_capacity + 1
                        || previous_poc != root_poc || previous_poc + distance != group_end
                        || replacement.is_none()
                    {
                        return None;
                    }
                    // This older reference belongs to the previous group.
                    // After the right branch the next group receives only
                    // the current group references, so this slot can expire.
                    let slot = right.pictures.iter_mut()
                        .find(|entry| entry.is_some_and(|(position, _)| position < root_poc))?;
                    expired = slot.take().map(|(position, _)| position);
                }
                Some((root_poc + donor as u8, right, expired))
            }).flatten();
        if let Some((donor_poc, right_ancestors, expired)) = carry {
            // Finish the left branch first. Its trailing retained picture
            // is still in the decoder's RPS at the end of that branch.
            let retained_left = (donor_poc, OnceLock::new());
            Self::encode_b_range(left, scratch, root_poc, previous_poc, [past, &center],
                left_hold, retain_older, ancestors, group_quantization, samples, encode, copies, size, stride,
                worker.as_deref_mut(), parallelism, plan, short_anchor_poc, group_end,
                Some(&retained_left), previous_tail, None, None, descendant_capacity)?;
            let donor = retained_left.1.into_inner().ok_or(WriteError::Raster)?;
            let expanded = Some(right_ancestors.with(donor_poc, &donor));
            if crate::preset::tuning_var_os("R306_CARRY_TRACE").is_some() {
                eprintln!("R306_CARRY\t{root_poc}\t{poc}\t{donor_poc}\t{group_end}\t{expired:?}");
            }
            Self::encode_b_range(right, scratch, root_poc, poc, [&center, future],
                hold, retain_older, expanded, group_quantization, samples, encode, copies, size, stride,
                worker, parallelism, plan, short_anchor_poc, group_end, trailing,
                previous_tail, announce, None, descendant_capacity)?;
            scratch.recycle_reference(Some(donor));
        } else if let Some((schedules, permit)) = parallelism.fork(left.len(), right.len()) {
            let caller = handoff_branch.unwrap_or_else(|| {
                if matches!(parallelism, BParallelism::Shared(pool) if pool.caller_largest)
                    && left.len() > right.len() { 0 } else { 1 }
            });
            let run = |branch: usize, scratch: &mut PictureScratch| {
                let mut coded = Vec::with_capacity(branches[branch].0.len());
                run_branch(branch, scratch, &mut coded, None, schedules[branch])?;
                Ok::<_, WriteError>(coded)
            };
            let run = &run;
            let (child, local) = b_fork_pool::join(
                move || {
                    let _permit = permit;
                    let mut local_scratch;
                    let scratch = if let Some(worker) = worker {
                        worker
                    } else {
                        local_scratch = PictureScratch::default();
                        &mut local_scratch
                    };
                    run(1 - caller, scratch)
                },
                || run(caller, scratch),
            );
            // Decode order is independent of completion order.
            let [left, right] = if caller == 0 { [local, child] } else { [child, local] };
            samples.extend(left?);
            samples.extend(right?);
        } else {
            let descendant_schedule = match parallelism {
                BParallelism::Shared(_) => parallelism,
                _ => BParallelism::SERIAL,
            };
            if handoff_branch == Some(1) && left.len() > 1 {
                // Release the next group's reference early. Keep the left
                // subtree first in the bitstream even when it finishes last.
                let mut right_samples = Vec::with_capacity(right.len() - 1);
                run_branch(1, scratch, &mut right_samples, worker.as_deref_mut(), descendant_schedule)?;
                run_branch(0, scratch, samples, worker, descendant_schedule)?;
                samples.extend(right_samples);
            } else {
                run_branch(0, scratch, samples, worker.as_deref_mut(), descendant_schedule)?;
                run_branch(1, scratch, samples, worker, descendant_schedule)?;
            }
        }
        if let Some((_, output)) = trailing.filter(|(position, _)| *position == poc) {
            output.set(center).map_err(|_| WriteError::Raster)?;
        } else {
            scratch.recycle_reference(Some(center));
        }
        Ok(())
    }

    /// Copy the immediately preceding decoded picture. The caller supplies
    /// consecutive picture order counts starting at one after each IDR.
    pub fn encode_repeat(&self, poc: NonZeroU8) -> Result<Vec<u8>, WriteError> {
        if adaptive::wpp_enabled() {
            let header = predicted_header_prefix(self.qp, self.options.sao, [false; 2], poc, false, false, ReferenceSet::Previous, None, false, 1, [0; 2], None, None);
            let substreams = self
                .repeat_wpp_payload
                .get_or_init(|| self.encode_repeat_wpp_payload());
            return picture_sample_wpp(header, substreams, 1); // TRAIL_R.
        }
        let mut slice = predicted_header(self.qp, self.options.sao, [false; 2], poc, false, false, ReferenceSet::Previous, None, false, 1, [0; 2], None, None);
        slice.append_aligned(
            self.repeat_payload
                .get_or_init(|| self.encode_repeat_payload()),
        );
        picture_sample(slice, 1) // TRAIL_R.
    }

    fn encode_repeat_wpp_payload(&self) -> Vec<Vec<u8>> {
        let [width, height] = self.padded;
        let coding_side = adaptive::video_coding_side();
        let cols = width.div_ceil(coding_side);
        let rows = height.div_ceil(coding_side);
        let initial = SkipContexts {
            split: Context::new(P_SPLIT_CU[0], self.qp),
            skip: P_CU_SKIP.map(|init| Context::new(init, self.qp)),
        };
        let mut saved: Option<SkipContexts> = None;
        let mut substreams = Vec::with_capacity(rows);
        for row in 0..rows {
            let y = row * coding_side;
            let mut contexts = if row == 0 || cols < 2 {
                initial
            } else {
                saved.unwrap_or(initial)
            };
            let mut row_bits = Bits::default();
            let mut cabac = Cabac::new(&mut row_bits);
            for col in 0..cols {
                let x = col * coding_side;
                contexts.tree(&mut cabac, self.padded, x, y, coding_side);
                if col == 1 {
                    saved = Some(contexts);
                }
                let last_in_slice = row + 1 == rows && col + 1 == cols;
                cabac.terminate(last_in_slice);
            }
            if row + 1 < rows {
                cabac.terminate(true);
            }
            cabac.finish();
            row_bits.align();
            substreams.push(row_bits.bytes);
        }
        substreams
    }

    fn encode_repeat_payload(&self) -> Bits {
        // The slice header is byte aligned. Only the header depends on POC;
        // the same skip decisions and CABAC initialization follow each time.
        let mut payload = Bits::default();
        let mut cabac = Cabac::new(&mut payload);
        let mut contexts = SkipContexts {
            split: Context::new(P_SPLIT_CU[0], self.qp),
            skip: P_CU_SKIP.map(|init| Context::new(init, self.qp)),
        };
        let [width, height] = self.padded;
        let coding_side = adaptive::video_coding_side();
        for y in (0..height).step_by(coding_side) {
            for x in (0..width).step_by(coding_side) {
                contexts.tree(&mut cabac, self.padded, x, y, coding_side);
                cabac.terminate(x + coding_side >= width && y + coding_side >= height);
            }
        }
        cabac.finish();
        payload
    }
}

include!("anchor_source_filter.rs");
include!("temporal_source.rs");
include!("leaf_source_trials.rs");

#[derive(Clone, Copy)]
pub(super) enum SharedPastSearch {
    Lists,
    Reuse,
    Dense,
}

pub(super) fn shared_past_search() -> Option<(u8, SharedPastSearch)> {
    crate::scoped_once!(Option<(u8, SharedPastSearch)>, || {
        let setting = crate::preset::tuning_var("R181_SHARED_PAST").ok()?;
        let (span, search) = setting.split_once(',')?;
        let search = match search {
            "lists" => SharedPastSearch::Lists,
            "reuse" => SharedPastSearch::Reuse,
            "dense" => SharedPastSearch::Dense,
            _ => return None,
        };
        Some((span.parse::<u8>().ok()?.clamp(2, 32), search))
    })
}

fn opening_compound_qp(distance: u8) -> Option<i8> {
    (&crate::scoped_once!(Option<(u8, i8)>, || {
        let value = crate::preset::tuning_var("R180_OPENING_B").ok()?;
        let (minimum, delta) = value.split_once(',')?;
        Some((minimum.parse::<u8>().ok()?.clamp(2, 32), delta.parse::<i8>().ok()?.clamp(-2, 2)))
    })).filter(|&(minimum, _)| distance >= minimum).map(|(_, delta)| delta)
}

fn repeated_anchor_reference(distance: u8) -> bool {
    (&crate::scoped_once!(Option<u8>, || {
        crate::preset::tuning_var("R402_ANCHOR_REPEAT_REF").ok()
            .and_then(|value| value.parse::<u8>().ok())
            .filter(|n| (2..=32).contains(n))
    })).is_some_and(|minimum| distance >= minimum)
}

fn long_anchor_as_p(picture: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R238_P_ANCHORS") {
            if raw == "all" { return [true; 256]; }
            for position in raw.split(',') {
                let position = position.parse::<u8>().expect("P anchor position");
                assert_ne!(position, 0);
                selected[usize::from(position)] = true;
            }
        }
        selected
    }))[usize::from(picture)]
}

fn anchor_chroma_step(span: u8) -> [i8; 2] {
    (&crate::scoped_once!(Vec<([u8; 2], [i8; 2])>, || {
        crate::preset::tuning_var("R186_ANCHOR_CHROMA").ok()
            .and_then(|value| value.split(';').map(parse_anchor_chroma_span).collect())
            .unwrap_or_default()
    })).iter().find(|(range, _)| (range[0]..=range[1]).contains(&span))
        .copied()
        .map_or([0; 2], |(_, step)| step)
}

fn parse_anchor_chroma_span(value: &str) -> Option<([u8; 2], [i8; 2])> {
    let mut fields = value.split(',');
    let first = fields.next()?.parse::<u8>().ok()?;
    let last = fields.next()?.parse::<u8>().ok()?;
    let cb = fields.next()?.parse::<i8>().ok()?.clamp(-2, 3);
    let cr = fields.next()?.parse::<i8>().ok()?.clamp(-2, 3);
    (fields.next().is_none() && 1 <= first && first <= last && last <= 64)
        .then_some(([first, last], [cb, cr]))
}

fn anchor_picture_chroma(poc: u8) -> [i8; 2] {
    (&crate::scoped_once!([[i8; 2]; 256], || {
        let mut offsets = [[0; 2]; 256];
        if let Ok(raw) = crate::preset::tuning_var("R223_ANCHOR_CHROMA") {
            for entry in raw.split(',').filter(|entry| !entry.is_empty()) {
                let fields: [&str; 3] = entry.split(':').collect::<Vec<_>>().try_into()
                    .expect("anchor chroma requires picture, Cb and Cr offsets");
                let picture = NonZeroU8::new(fields[0].parse().unwrap()).unwrap();
                let adjustment = [fields[1], fields[2]].map(|value| value.parse::<i8>().unwrap());
                assert!(adjustment.iter().all(|value| (-4..=4).contains(value)));
                offsets[usize::from(picture.get())] = adjustment;
            }
        }
        offsets
    }))[usize::from(poc)]
}

fn terminal_anchor_cr_offset() -> i8 {
    crate::scoped_once!(i8, || crate::preset::tuning_var("R180_TERMINAL_CR").ok()
        .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(0, 2))
}

fn filter_leaf_luma(past: &[u8], current: &[u8], future: &[u8]) -> Vec<u8> {
    // A rounded [1, 2, 1] average with a one-level gate moves at
    // most one level. A half-level between two output levels rounds up.
    current.iter().zip(past).zip(future).map(|((&y, &before), &after)| {
        let higher = y.saturating_add(1);
        if before == higher && after == higher { higher } else { y }
    }).collect()
}

fn exposed_details(current: &[u8], previous: &[u8], [w, h]: [usize; 2], shift: i8) -> bool {
    let rows = usize::from(shift.unsigned_abs());
    let (start, previous_row) = if shift > 0 { (h - rows, h - 1) } else { (0, 0) };
    let mut changed = 0;
    for y in start..start + rows {
        for x in (0..w).step_by(4) {
            changed +=
                usize::from(current[y * w + x].abs_diff(previous[previous_row * w + x]) >= 8);
        }
    }
    changed * 100 >= rows * w.div_ceil(4) * 12
}

fn use_static_copies(
    luma: &[u8],
    [width, height]: [usize; 2],
    still: usize,
    copies: &[BlockCopies],
) -> bool {
    let area = width * height;
    still * 4 >= area
        && (still * 16 >= area * 15 || enough_unchanged_detail(luma, [width, height], copies))
}

#[derive(Clone, Copy)]
struct CopyInputs<'a> {
    current: [&'a [u8]; 3],
    previous: [&'a [u8]; 3],
    neutral_chroma: bool,
}

fn find_scroll_copies(
    input: CopyInputs<'_>,
    [width, height]: [usize; 2],
    shift: i8,
    still: usize,
    retain_overlap: bool,
    copies: &mut [BlockCopies],
) -> bool {
    let size = [width, height];
    let area = width * height;
    let shifted = find_copies(input, size, shift, retain_overlap, copies);
    shifted * 32 >= area
        && (still + shifted) * 10 >= area * 9
        && enough_unchanged_detail(input.current[0], size, copies)
}

fn dense_scroll_rows(luma: &[u8], [width, height]: [usize; 2]) -> bool {
    // An odd stride samples both phases of short horizontal patterns.
    let mut samples = 0;
    let mut delta = 0;
    for y in (1..height.saturating_sub(1)).step_by(7) {
        for x in (1..width).step_by(7) {
            let at = y * width + x;
            delta += usize::from(luma[at].abs_diff(luma[at + width]));
            samples += 1;
        }
    }
    samples != 0 && delta >= COLOR_SCROLL_VERTICAL_DETAIL_LIMIT * samples
}

fn has_neutral_chroma([_, cb, cr]: [&[u8]; 3]) -> bool {
    [cb, cr].into_iter().all(|plane| {
        let (chunks, tail) = plane.as_chunks::<32>();
        chunks.iter().all(|chunk| *chunk == [128; 32]) && tail.iter().all(|&sample| sample == 128)
    })
}

fn similar_scene(planes: [&[u8]; 3], previous: [&[u8]; 3], size: [usize; 2]) -> bool {
    for (component, (current, previous)) in planes.into_iter().zip(previous).enumerate() {
        let [width, height] = size.map(|value| value >> usize::from(component != 0));
        let mut count = 0;
        let mut difference = 0;
        let mut large_changes = 0;
        let mut detail = 0;
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let at = y * width + x;
                let sample = current[at];
                let error = sample.abs_diff(previous[at]);
                count += 1;
                difference += usize::from(error);
                large_changes += usize::from(error > 20);
                if x + 1 < width {
                    detail += usize::from(sample.abs_diff(current[at + 1]));
                }
                if y + 1 < height {
                    detail += usize::from(sample.abs_diff(current[at + width]));
                }
            }
        }
        let tolerance = if component == 0 { 6 } else { 4 };
        if difference > count * tolerance
            || large_changes * 16 > count
            || (component == 0 && detail < count * 3)
        {
            return false;
        }
    }
    true
}

fn find_copies(
    CopyInputs {
        current: planes,
        previous,
        neutral_chroma,
    }: CopyInputs<'_>,
    [width, height]: [usize; 2],
    vertical: i8,
    retain_overlap: bool,
    copies: &mut [BlockCopies],
) -> usize {
    let columns = width.div_ceil(CTU);
    let mut matched = 0;
    for y in (0..height).step_by(MIN_CU) {
        let end_y = (y + MIN_CU).min(height);
        let Some(reference_y) = y.checked_add_signed(isize::from(vertical)) else {
            continue;
        };
        if reference_y + end_y - y > height {
            continue;
        }
        for x in (0..width).step_by(MIN_CU) {
            let copy = &mut copies[y / CTU * columns + x / CTU];
            let bit = 1 << cell_shift(x, y);
            let already_still = copy.still & bit != 0;
            // A fully stationary CTU already has the largest possible copy.
            if already_still && (!retain_overlap || copy.still == u16::MAX) {
                continue;
            }
            let end_x = (x + MIN_CU).min(width);
            let same = if end_x - x == MIN_CU && end_y - y == MIN_CU {
                // Most blocks are complete. Fixed row lengths avoid a
                // general slice comparison on every 8-byte or 4-byte row.
                matching_square::<MIN_CU>(planes[0], previous[0], [x, y], reference_y, width)
                    && (neutral_chroma
                        || (1..3).all(|component| {
                            matching_square::<{ MIN_CU / 2 }>(
                                planes[component],
                                previous[component],
                                [x / 2, y / 2],
                                reference_y / 2,
                                width / 2,
                            )
                        }))
            } else {
                (0..if neutral_chroma { 1 } else { 3 }).all(|component| {
                    let shift = usize::from(component != 0);
                    let stride = width >> shift;
                    let column = x >> shift;
                    let length = (end_x - x) >> shift;
                    (0..(end_y - y) >> shift).all(|row| {
                        let a = ((y >> shift) + row) * stride + column;
                        let b = ((reference_y >> shift) + row) * stride + column;
                        planes[component][a..a + length] == previous[component][b..b + length]
                    })
                })
            };
            if same {
                if vertical == 0 {
                    copy.still |= bit;
                } else {
                    copy.shifted |= bit;
                }
                if !already_still {
                    matched += (end_x - x) * (end_y - y);
                }
            }
        }
    }
    matched
}

#[inline]
fn matching_square<const N: usize>(
    current: &[u8],
    previous: &[u8],
    [x, y]: [usize; 2],
    reference_y: usize,
    stride: usize,
) -> bool {
    (0..N).all(|row| {
        let a = (y + row) * stride + x;
        let b = (reference_y + row) * stride + x;
        current[a..a + N] == previous[b..b + N]
    })
}

fn enough_unchanged_detail(
    luma: &[u8],
    [width, height]: [usize; 2],
    copies: &[BlockCopies],
) -> bool {
    let mut unmatched = 0usize;
    let mut reused = 0usize;
    let mut masks = copies.iter();
    for y in (0..height).step_by(CTU) {
        let end_y = (height - y).min(CTU);
        for x in (0..width).step_by(CTU) {
            let end_x = (width - x).min(CTU);
            let mask = masks.next().unwrap().mask();
            if end_x == CTU && end_y == CTU {
                // Each 8×8 cell samples rows and columns 1 and 5, plus their
                // immediate neighbours. A full CTU needs no edge clamping.
                let mut bits = mask;
                for row in (y..y + CTU).step_by(MIN_CU) {
                    let rows = [1, 2, 5, 6].map(|dy| {
                        let start = (row + dy) * width + x;
                        &luma[start..start + CTU]
                    });
                    let [a, b, c, d] = rows;
                    for k in [0, MIN_CU, 2 * MIN_CU, 3 * MIN_CU] {
                        let detail = 1 + [1, 5]
                            .into_iter()
                            .map(|offset| {
                                let j = k + offset;
                                usize::from(a[j].abs_diff(a[j + 1]))
                                    + usize::from(a[j].abs_diff(b[j]))
                                    + usize::from(c[j].abs_diff(c[j + 1]))
                                    + usize::from(c[j].abs_diff(d[j]))
                            })
                            .sum::<usize>();
                        if bits & 1 != 0 {
                            reused += detail;
                        } else {
                            unmatched += detail;
                        }
                        bits >>= 1;
                    }
                }
            } else {
                for dy in (0..end_y).step_by(MIN_CU) {
                    for dx in (0..end_x).step_by(MIN_CU) {
                        let mut detail = 1usize;
                        for row in (y + dy + 1..(y + dy + MIN_CU).min(height)).step_by(4) {
                            let below = (row + 1).min(height - 1) * width;
                            for col in (x + dx + 1..(x + dx + MIN_CU).min(width)).step_by(4) {
                                let value = luma[row * width + col];
                                detail += usize::from(
                                    value.abs_diff(luma[row * width + (col + 1).min(width - 1)]),
                                );
                                detail += usize::from(value.abs_diff(luma[below + col]));
                            }
                        }
                        if mask & (1 << cell_shift(x + dx, y + dy)) != 0 {
                            reused += detail;
                        } else {
                            unmatched += detail;
                        }
                    }
                }
            }
        }
    }
    debug_assert!(masks.next().is_none());
    7 * reused >= unmatched
}

pub(super) fn predicted_header(
    qp: u8,
    sao: bool,
    sao_flags: [bool; 2],
    poc: NonZeroU8,
    use_inter_neighbours: bool,
    deblock_inter: bool,
    references: ReferenceSet,
    slice_chroma: Option<[i8; 2]>,
    b_init: bool,
    b_merge_count: usize,
    deblock_offsets: [i8; 2],
    colocated_list: Option<usize>,
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = predicted_header_prefix(
        qp,
        sao,
        sao_flags,
        poc,
        use_inter_neighbours,
        deblock_inter,
        references,
        slice_chroma,
        b_init,
        b_merge_count,
        deblock_offsets,
        colocated_list,
        segment,
    );
    finish_slice_header(&mut slice, true, None);
    slice
}

pub(super) fn predicted_header_prefix(
    qp: u8,
    sao: bool,
    [sao_luma, sao_chroma]: [bool; 2],
    poc: NonZeroU8,
    use_inter_neighbours: bool,
    deblock_inter: bool,
    references: ReferenceSet,
    slice_chroma: Option<[i8; 2]>,
    b_init: bool,
    b_merge_count: usize,
    deblock_offsets: [i8; 2],
    colocated_list: Option<usize>,
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = Bits::default();
    slice.bit(segment.is_none_or(|(address, _)| address == 0));
    let b = matches!(references, ReferenceSet::Between { .. });
    let parameter_set = match references {
        ReferenceSet::Between { retained, .. } => super::adaptive::b_parameter_set(retained),
        _ => u32::from(use_inter_neighbours),
    };
    slice.unsigned(parameter_set);
    if let Some((address, bits)) = segment.filter(|&(address, _)| address != 0) {
        slice.fixed(bits, address as u64);
    }
    slice.unsigned(if b { 0 } else { 1 });
    slice.fixed(VIDEO_POC_BITS, u64::from(poc.get()));
    match references {
        ReferenceSet::Previous | ReferenceSet::Past(1) => slice.bit(true),
        ReferenceSet::Past(past) => {
            slice.bit(false); // Explicit short-term reference set.
            slice.bit(false); // Do not predict it from the SPS set.
            slice.unsigned(1); // One negative delta.
            slice.unsigned(0); // No positive delta.
            slice.unsigned(u32::from(past - 1));
            slice.bit(true);
        }
        ReferenceSet::TwoPast { recent, older } => {
            slice.bit(false); // Explicit short-term reference set.
            slice.bit(false); // No prediction from the SPS set.
            slice.unsigned(2);
            slice.unsigned(0);
            slice.unsigned(u32::from(recent - 1));
            slice.bit(true);
            slice.unsigned(u32::from(older - recent - 1));
            slice.bit(true);
        }
        ReferenceSet::Between { refs, .. } | ReferenceSet::Pivot { refs } => {
            slice.bit(false);
            slice.bit(false);
            if refs.second_is_past {
                let [recent, older] = refs.distances.map(|list| list[0]);
                let distinct = older != recent;
                let second = distinct.then_some(older).or_else(|| {
                    let retained = refs.distances[0][1];
                    (retained > recent).then_some(retained)
                });
                slice.unsigned(1 + u32::from(second.is_some()));
                slice.unsigned(0);
                slice.unsigned(u32::from(recent - 1));
                slice.bit(true);
                if let Some(second) = second {
                    slice.unsigned(u32::from(second - recent - 1));
                    slice.bit(distinct); // Retained-only pictures stay outside both active lists.
                }
            } else {
                for list in refs.distances {
                    slice.unsigned(list.iter().take_while(|&&poc| poc != 0).count() as u32);
                }
                for (list, active) in refs.distances.into_iter().zip(refs.active) {
                    let mut prior = 0;
                    for (index, distance) in list.into_iter().take_while(|&poc| poc != 0).enumerate() {
                        slice.unsigned(u32::from(distance - prior - 1));
                        slice.bit(index < usize::from(active));
                        prior = distance;
                    }
                }
            }
        }
    }
    if super::temporal_motion::TemporalMotionPolicy::get().is_some() {
        slice.bit(colocated_list.is_some());
    }
    if sao {
        slice.bit(sao_luma);
        slice.bit(sao_chroma);
    }
    let dual_p = matches!(references, ReferenceSet::TwoPast { .. }
        | ReferenceSet::Pivot { refs: BReferenceSet { active: [1, 1], .. } });
    let b_counts = match references { ReferenceSet::Between { refs, .. } => refs.active, _ => [1; 2] };
    slice.bit(dual_p || b_counts != [1; 2]); // Override the PPS default as needed.
    if dual_p {
        slice.unsigned(1); // num_ref_idx_l0_active_minus1.
    } else if b_counts != [1; 2] {
        for count in b_counts {
            slice.unsigned(u32::from(count - 1));
        }
    }
    if let ReferenceSet::Between { refs, weight, .. } = references {
        let one_picture = refs.second_is_past && refs.distances[0][0] == refs.distances[1][0];
        if low_delay_anchor_settings().is_some() && !one_picture {
            slice.bit(false); // L0 uses the default list.
            slice.bit(refs.second_is_past);
            if refs.second_is_past {
                slice.bit(true); // First L1 entry uses the older picture.
                if refs.active[1] == 2 {
                    slice.bit(false); // The second entry uses the newer picture.
                }
            }
        }
        slice.bit(false); // Do not infer zero L1 MVD.
        slice.bit(!b_init); // A B slice can select the P initialization table.
        if let Some(list) = colocated_list {
            slice.bit(list == 0);
            if b_counts[list] > 1 {
                slice.unsigned(0); // The first reference on the chosen list.
            }
        }
        slice.unsigned(3); // Luma weight denominator.
        slice.signed(0); // Equal luma and chroma denominators.
        for (w, count) in [weight, 16 - weight].into_iter().zip(b_counts) {
            for _ in 0..count { slice.bit(w != 8); }
            for _ in 0..count { slice.bit(false); } // Equal weights on both chroma planes.
            if w != 8 {
                for _ in 0..count {
                    slice.signed(i32::from(w) - 8);
                    slice.signed(0); // No luma offset.
                }
            }
        }
    }
    let merge_limit = match references {
        ReferenceSet::Between { .. } => b_merge_count,
        ReferenceSet::Past(_) | ReferenceSet::TwoPast { .. } | ReferenceSet::Pivot { .. }
            if use_inter_neighbours => p_merge_limit(),
        _ => 1,
    };
    slice.unsigned((5 - merge_limit) as u32); // five_minus_max_num_merge_cand.
    slice.signed(i32::from(qp) - 26);
    let p_slice_chroma = parameter_set == 1 && short_p_chroma_offsets().is_some();
    if let Some([cb, cr]) = slice_chroma.or(p_slice_chroma.then_some([0; 2])) {
        debug_assert!(b || p_slice_chroma);
        slice.signed(i32::from(cb));
        slice.signed(i32::from(cr));
    }
    let override_deblock = !deblock_inter || deblock_offsets != [0; 2];
    slice.bit(override_deblock);
    if override_deblock {
        slice.bit(!deblock_inter);
        if deblock_inter {
            for value in deblock_offsets {
                slice.signed(i32::from(value));
            }
        }
    }
    slice
}

/// The longest anchor interval whose B hierarchy (`decoded_picture_slots`) fits the decoded
/// pictures HEVC level 4.1 allows for pictures of `luma_samples`.
pub(crate) fn longest_reordered_interval(luma_samples: usize) -> u8 {
    interval_for_history(luma_samples, older_anchor_policy())
}

fn interval_for_history(luma_samples: usize, history: OlderAnchor) -> u8 {
    let depth = level_picture_slots(luma_samples) - 3 - u32::from(history == OlderAnchor::Full);
    1 << depth.min(6)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OlderAnchor {
    Off,
    AnchorOnly,
    Full,
}

fn older_anchor_policy() -> OlderAnchor {
    crate::scoped_once!(OlderAnchor, || match crate::preset::tuning_var("R117_REFERENCES").as_deref() {
        Ok("1") => OlderAnchor::Full,
        Ok("anchor") => OlderAnchor::AnchorOnly,
        _ => OlderAnchor::Off,
    })
}

#[derive(Clone, Copy)]
pub(super) struct LowDelayAnchor {
    minimum_span: u8,
    maximum_span: u8,
    qp_delta: i8,
    long_qp: Option<(u8, i8)>,
    pub history: bool,
}

impl LowDelayAnchor {
    fn qp_delta(self, span: u8) -> i8 {
        self.long_qp.filter(|&(minimum, _)| span >= minimum)
            .map_or(self.qp_delta, |(_, delta)| delta)
    }
}

pub(super) fn low_delay_anchor_settings() -> Option<LowDelayAnchor> {
    crate::scoped_once!(Option<LowDelayAnchor>, || {
        let value = crate::preset::tuning_var("R168_B_ANCHOR").ok()?;
        let mut fields = value.split(',');
        let minimum_span = fields.next()?.parse::<u8>().ok()?.clamp(1, 32);
        let maximum_span = fields.next()?.parse::<u8>().ok()?.clamp(minimum_span, 64);
        let qp_delta = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        let history = fields.next() == Some("history");
        let long_qp = crate::preset::tuning_var("R171_LONG_ANCHOR_QP").ok().and_then(|range| {
            let (minimum, delta) = range.split_once(',')?;
            let minimum = minimum.parse::<u8>().ok()?.clamp(1, 32);
            let delta = delta.parse::<i8>().ok()?.clamp(-4, 4);
            Some((minimum, delta))
        });
        Some(LowDelayAnchor { minimum_span, maximum_span, qp_delta, long_qp, history })
    })
}

fn opening_anchor_qp_step(span: u8) -> i8 {
    (&crate::scoped_once!(Option<(u8, i8)>, || {
        let value = crate::preset::tuning_var("R156_OPENING_P_QP").ok()?;
        match value.split_once(',') {
            Some((minimum, step)) => Some((minimum.parse().ok()?, step.parse().ok()?)),
            None => Some((1, value.parse().ok()?)),
        }
    })).filter(|(minimum, _)| span >= *minimum).map_or(0, |(_, step)| step)
}

fn planned_short_anchor_qp(span: u8) -> i8 {
    (&crate::scoped_once!(Option<(std::ops::RangeInclusive<u8>, i8)>, || {
        let value = crate::preset::tuning_var("R394_PLANNED_ANCHOR_QP").ok()?;
        let mut fields = value.split(',');
        let min = fields.next()?.parse::<u8>().ok()?;
        let max = fields.next()?.parse::<u8>().ok()?;
        let step = fields.next()?.parse::<i8>().ok()?;
        (min > 1 && min <= max && max <= 32 && (1..=2).contains(&step)
            && fields.next().is_none()).then_some((min..=max, step))
    })).as_ref().filter(|(range, _)| range.contains(&span)).map_or(0, |(_, step)| *step)
}

fn anchor_qp_experiment(picture: u8) -> i8 {
    (&crate::scoped_once!([i8; 256], || {
        let mut offsets = [0; 256];
        if let Ok(raw) = crate::preset::tuning_var("R220_ANCHOR_QP") {
            for entry in raw.split(',') {
                let (position, delta) = entry.split_once(':').expect("anchor QP offset");
                let index = usize::from(position.parse::<u8>().unwrap());
                let delta = delta.parse::<i8>().unwrap();
                assert!(index != 0 && (-4..=4).contains(&delta));
                offsets[index] = delta;
            }
        }
        offsets
    }))[usize::from(picture)]
}

fn b_reference_mode() -> u8 {
    crate::scoped_once!(u8, || {
        // Mode 1 still permits two predictors per list inside this group.
        // Mode 2 additionally inserts the previous group's older anchor.
        let limit = if older_anchor_policy() == OlderAnchor::AnchorOnly { 1 } else { 2 };
        crate::preset::tuning_var("R118_B_REFERENCES").ok()
            .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(limit)
    })
}

fn primary_b_references_only() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R178_PRIMARY_ONLY").as_deref() == Ok("1"))
}

fn short_secondary_scope(retained: bool) -> bool {
    (&crate::scoped_once!(Option<bool>, || match crate::preset::tuning_var("R232_SECONDARY_ROLE").as_deref() {
        Ok("retained") => Some(true),
        Ok("disposable") => Some(false),
        _ => None,
    })).is_none_or(|role| role == retained)
}

#[cfg(r292_reference_lists)]
fn secondary_reference_mask(name: &str, picture: u8) -> Option<u8> {
    static ANCHOR: OnceLock<[Option<u8>; 256]> = OnceLock::new();
    static INTERIOR: OnceLock<[Option<u8>; 256]> = OnceLock::new();
    let cache = if name == "R292_ANCHOR_SECONDARY" { &ANCHOR } else { &INTERIOR };
    cache.get_or_init(|| {
        let mut masks = [None; 256];
        if let Ok(value) = crate::preset::tuning_var(name) {
            for row in value.split(',').filter(|row| !row.is_empty()) {
                let (positions, mask) = row.split_once('=').expect("B reference mask with picture positions");
                let value = mask.parse::<u8>().expect("B reference list mask");
                assert!(value <= 3);
                if positions == "*" {
                    masks.fill(Some(value));
                } else {
                    for position in positions.split('+') {
                        masks[usize::from(position.parse::<u8>().expect("B reference picture"))] = Some(value);
                    }
                }
            }
        }
        masks
    })[usize::from(picture)]
}

#[cfg(r292_reference_lists)]
fn preview_secondary_lists(
    source: &[u8], primary: [&Reference; 2], secondary: [Option<&Reference>; 2],
    size: [usize; 2], stride: usize, retained: bool, weight: u8, poc: u8,
) -> Option<u8> {
    let &(roles, lists, support) = (&crate::scoped_once!(Option<(u8, u8, u32)>, || {
        let value = crate::preset::tuning_var("R292_PREVIEW_SECONDARY").ok()?;
        let mut fields = value.split(',');
        Some((
            fields.next()?.parse::<u8>().ok()? & 3,
            fields.next()?.parse::<u8>().ok()? & 3,
            fields.next()?.parse::<u32>().ok()?.min(1000),
        ))
    })).as_ref()?;
    let eligible = secondary.map(|reference| reference.is_some());
    let role = if retained { 2 } else { 1 };
    if roles & role == 0 || !eligible.iter().enumerate().any(|(i, &present)| present && lists & (1 << i) != 0) {
        return None;
    }
    let source = ProxyPicture::new(source, size[0], size);
    let primary = primary.map(|reference| ProxyPicture::new(reference.luma(), stride, size));
    let secondary = secondary.map(|reference| reference.map(|reference| ProxyPicture::new(reference.luma(), stride, size)));
    let mut wins = [0u32; 2];
    let mut samples = 0;
    for y in (0..source.height).step_by(12) {
        for x in (0..source.width).step_by(12) {
            let x = (x + 4).min(source.width - 1) as i32;
            let y = (y + 4).min(source.height - 1) as i32;
            let block = source.block(x, y);
            let cost = |reference: [u8; 16]| -> u32 {
                block.into_iter().zip(reference).map(|(a, b)| u32::from(a.abs_diff(b))).sum()
            };
            let best = |reference: &ProxyPicture| {
                let mut answer = (u32::MAX, [0; 16]);
                for dy in [0, -2, 2] {
                    for dx in [0, -2, 2] {
                        let prediction = reference.block(x + dx, y + dy);
                        let error = cost(prediction);
                        if error < answer.0 {
                            answer = (error, prediction);
                        }
                    }
                }
                answer
            };
            let blend = |a: [u8; 16], b: [u8; 16]| {
                cost(std::array::from_fn(|i| ((u16::from(a[i]) * u16::from(weight)
                    + u16::from(b[i]) * u16::from(16 - weight) + 8) / 16) as u8))
            };
            let [(left, a), (right, b)] = primary.each_ref().map(best);
            let incumbent = left.min(right).min(blend(a, b));
            for (i, reference) in secondary.iter().enumerate() {
                if let Some(reference) = reference.as_ref().filter(|_| lists & (1 << i) != 0) {
                    let (error, prediction) = best(reference);
                    let paired = if i == 0 { blend(prediction, b) } else { blend(a, prediction) };
                    wins[i] += u32::from(error.min(paired) + 2 < incumbent);
                }
            }
            samples += 1;
        }
    }
    let mut mask = 3;
    for i in 0..2 {
        if eligible[i] && lists & (1 << i) != 0 && wins[i] * 1000 <= samples * support {
            mask &= !(1 << i);
        }
    }
    if crate::preset::tuning_var_os("R292_SECONDARY_TRACE").is_some() {
        eprintln!("R292_SECONDARY\t{poc}\t{samples}\t{}\t{}\t{mask}", wins[0], wins[1]);
    }
    Some(mask)
}

#[derive(Clone, Copy)]
struct AnchorQuality {
    residual_percent: u32,
    unused_delta: i8,
    reused_delta: i8,
    competing_reference_percent: Option<u32>,
    following_count: usize,
}

fn anchor_quality() -> Option<AnchorQuality> {
    crate::scoped_once!(Option<AnchorQuality>, || {
        let value = crate::preset::tuning_var("R129_P_REUSE").ok()?;
        let mut fields = value.split(',');
        Some(AnchorQuality {
            residual_percent: fields.next()?.parse::<u32>().ok()?.clamp(5, 150),
            unused_delta: fields.next()?.parse::<i8>().ok()?.clamp(0, 4),
            reused_delta: fields.next()?.parse::<i8>().ok()?.clamp(-3, 1),
            competing_reference_percent: crate::preset::tuning_var("R132_ANCHOR_COMPETITION").ok()
                .and_then(|value| value.parse::<u32>().ok()).map(|percent| percent.clamp(5, 150)),
            following_count: crate::preset::tuning_var("R405_ANCHOR_REUSE_FOLLOWING").ok()
                .and_then(|value| value.parse::<usize>().ok()).unwrap_or(0).min(4),
        })
    })
}

fn anchor_detail_step(frames: &[&[u8]], size: [usize; 2]) -> i8 {
    let Some(percent) = crate::scoped_once!(Option<u64>, || {
        crate::preset::tuning_var("R413_ANCHOR_DETAIL_PERCENT").ok()?.parse::<u64>().ok()
            .filter(|percent| (1..=40).contains(percent))
    }) else { return 0; };
    let [.., previous, current] = frames else { return 0; };
    i8::from(detail_increased(previous, current, size, percent))
}

fn detail_increased(previous: &[u8], current: &[u8], [width, height]: [usize; 2], percent: u64) -> bool {
    if width < 3 || height < 3 {
        return false;
    }
    let detail = |plane: &[u8], phase: usize| {
        let mut sum = 0u64;
        for y in (1 + phase..height - 1).step_by(4) {
            for x in (1 + phase..width - 1).step_by(4) {
                let p = y * width + x;
                let laplacian = 4 * i32::from(plane[p]) - [p - 1, p + 1, p - width, p + width]
                    .into_iter().map(|index| i32::from(plane[index])).sum::<i32>();
                sum += u64::from(laplacian.unsigned_abs());
            }
        }
        sum
    };
    // A coarse motion grid misses newly visible detail. Require agreement
    // between two disjoint grids of full-resolution second differences.
    [0, 2].into_iter().all(|phase| {
        let before = detail(previous, phase);
        let after = detail(current, phase);
        before != 0 && after * 100 >= before * (100 + percent)
    })
}

#[cfg(test)]
#[test]
fn anchor_detail_change_requires_both_sample_grids() {
    let size = [16, 16];
    let before = std::array::from_fn::<_, 256, _>(|index| if index % 2 == 0 { 90 } else { 110 });
    let after = before.map(|value| if value == 90 { 88 } else { 112 });
    assert!(detail_increased(&before, &after, size, 10));
    assert!(!detail_increased(&before, &before, size, 10));
    let mut phase_only = before;
    for y in (1..16).step_by(4) {
        for x in (1..16).step_by(4) {
            phase_only[y * 16 + x] = 140;
        }
    }
    assert!(!detail_increased(&before, &phase_only, size, 10));
}

fn anchor_quality_map(
    frames: &[&[u8]], following: &[&[u8]], [width, height]: [usize; 2],
    past: (&[u8], usize), setting: AnchorQuality,
) -> Option<Vec<i8>> {
    let (&current, earlier) = frames.split_last()?;
    let (&near, _) = earlier.split_last()?;
    let middle = earlier[(earlier.len() - 1) / 2];
    let columns = width.div_ceil(CTU);
    let rows = height.div_ceil(CTU);
    let mut offsets = Vec::with_capacity(columns * rows);
    let directions = [[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4], [-4, -4], [4, -4], [-4, 4], [4, 4]];
    for y in (0..height).step_by(CTU) {
        for x in (0..width).step_by(CTU) {
            let points = std::array::from_fn::<_, 16, _>(|i| {
                [(x + 4 + 8 * (i % 4)).min(width - 1), (y + 4 + 8 * (i / 4)).min(height - 1)]
            });
            let mut targets = [near, middle].into_iter()
                .chain(following.iter().take(setting.following_count).copied());
            let useful = targets.any(|target| {
                let values = points.map(|[px, py]| target[py * width + px]);
                let mean = ((values.iter().map(|&v| u32::from(v)).sum::<u32>() + 8) / 16) as u8;
                let intra = values.iter().map(|&v| u32::from(v.abs_diff(mean))).sum::<u32>();
                let limit = 8 + intra * setting.residual_percent / 100;
                let sad = |[dx, dy]: [isize; 2], plane: &[u8], stride: usize, limit: u32| {
                    points.iter().zip(values).try_fold(0u32, |error, (&[px, py], value)| {
                        let rx = px.saturating_add_signed(dx).min(width - 1);
                        let ry = py.saturating_add_signed(dy).min(height - 1);
                        let error = error + u32::from(plane[ry * stride + rx].abs_diff(value));
                        (error <= limit).then_some(error)
                    })
                };
                let Some(percent) = setting.competing_reference_percent else {
                    return directions.iter().any(|&offset| sad(offset, current, width, limit).is_some());
                };
                // Preserve the predicted reference wherever the past picture
                // cannot take its place at comparable error on this grid.
                let best = directions.iter().fold(u32::MAX, |best, &offset| {
                    sad(offset, current, width, best).unwrap_or(best)
                });
                if best <= limit { return true; }
                let threshold = best * percent / 100;
                !directions.iter().any(|&offset| sad(offset, past.0, past.1, threshold).is_some())
            });
            offsets.push(if useful { setting.reused_delta } else { setting.unused_delta });
        }
    }
    Some(offsets)
}

include!("temporal_quantization.rs");
include!("b_hierarchy.rs");

fn branch_carry_level() -> u8 {
    #[cfg(r306_branch_carry)]
    {
        crate::scoped_once!(u8, || match crate::preset::tuning_var("R306_BRANCH_CARRY").as_deref() {
            Ok("1") => 1,
            Ok("nested") => 2,
            _ => 0,
        })
    }
    #[cfg(not(r306_branch_carry))]
    { 0 }
}

fn prefer_handoff_branch() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R322_HANDOFF_FIRST").as_deref() != Ok("0"))
}

fn branch_carry_capacity(reorder_depth: u8) -> usize {
    if branch_carry_level() == 0 {
        return 0;
    }
    (usize::from(reorder_depth) + 2).min(MAX_B_ANCESTORS)
}

fn b_range_height(from: usize, to: usize, plan: Option<&BHierarchyPlan>) -> usize {
    if to - from < 2 {
        return 0;
    }
    let split = from + selected_b_midpoint(from, to, plan);
    1 + b_range_height(from, split, plan).max(b_range_height(split, to, plan))
}
include!("pivot_anchor.rs");
include!("anchor_intervals.rs");

#[cfg(r305_anchor_path)]
include!("anchor_path_preview.rs");
include!("key_reference_budget.rs");
include!("ctu_repair.rs");
include!("regional_quantization.rs");
include!("reference_chroma_budget.rs");
#[cfg(r373_retained_budget)]
include!("retained_region_budget.rs");
include!("motion_chain.rs");
include!("camera_motion.rs");
include!("refined_projection.rs");

fn parallel_b_search() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_PARALLEL").as_deref() == Ok("1"))
}

fn carry_trailing_b() -> bool {
    cfg!(r172_carry_b) && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R172_CARRY_B").as_deref() == Ok("1")
    })
}

fn carry_after_anchor(picture: u8) -> bool {
    (&crate::scoped_once!(Option<[bool; 256]>, || {
        let raw = crate::preset::tuning_var("R221_CARRY_AFTER").ok()?;
        let mut selected = [false; 256];
        for entry in raw.split(',') {
            let pic = entry.parse::<u8>().expect("carry anchor picture");
            assert_ne!(pic, 0);
            selected[usize::from(pic)] = true;
        }
        Some(selected)
    })).as_ref().is_none_or(|positions| positions[usize::from(picture)])
}

fn carry_final_leaf(anchor: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R222_CARRY_LEAF_AFTER") {
            for entry in raw.split(',').filter(|value| !value.is_empty()) {
                let position = entry.parse::<u8>().expect("leaf carry anchor picture");
                assert_ne!(position, 0);
                selected[usize::from(position)] = true;
            }
        }
        selected
    }))[usize::from(anchor)]
}

fn carry_b_midpoint(anchor: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R240_CARRY_MIDPOINT") {
            for entry in raw.split(',') {
                let picture = entry.parse::<u8>().expect("midpoint carry anchor picture");
                assert_ne!(picture, 0);
                selected[usize::from(picture)] = true;
            }
        }
        selected
    }))[usize::from(anchor)]
}

fn carried_leaf_repair() -> Option<(u8, BRepairRegions)> {
    crate::scoped_once!(Option<(u8, BRepairRegions)>, || {
        let setting = crate::preset::tuning_var("R221_CARRIED_LEAF_REPAIR").ok()?;
        let (age, rest) = setting.split_once(',')?;
        Some((age.parse::<u8>().ok()?.clamp(1, 16), BRepairRegions::parse(rest)?))
    })
}

fn carry_b_repair() -> Option<(u32, BRepairRegions)> {
    if !carry_trailing_b() {
        return None;
    }
    crate::scoped_once!(Option<(u32, BRepairRegions)>, || {
        let value = crate::preset::tuning_var("R172_CARRY_REPAIR").ok()?;
        let (margin, regions) = value.split_once(',')?;
        Some((margin.parse::<u32>().ok()?.clamp(1, 1000), BRepairRegions::parse(regions)?))
    })
}

#[cfg(r352_anchor_weight)]
fn low_delay_luma_weight(poc: u8, recent: &Reference, older: &Reference, source: &[u8],
                         size: [usize; 2], stride: usize) -> u8 {
    #[derive(Clone)]
    enum Weight {
        Equal,
        Colocated,
        Schedule(Box<[u8; 256]>),
    }
    match (&crate::scoped_once!(Weight, || {
        let Ok(setting) = crate::preset::tuning_var("R352_ANCHOR_WEIGHT") else { return Weight::Equal; };
        if setting == "auto" {
            return Weight::Colocated;
        }
        let mut weights = Box::new([8; 256]);
        for entry in setting.split(',') {
            let (poc, weight) = entry.split_once(':').expect("picture and luma weight");
            let poc = poc.parse::<u8>().expect("anchor picture number");
            weights[usize::from(poc)] = weight.parse::<u8>().expect("anchor weight").clamp(1, 15);
        }
        Weight::Schedule(weights)
    })) {
        Weight::Equal => 8,
        Weight::Colocated => Reference::select_weight(recent, older, source, size, stride),
        Weight::Schedule(weights) => weights[usize::from(poc)],
    }
}

fn long_b_weight(span: u8) -> Option<u8> {
    (&crate::scoped_once!(Option<(u8, u8)>, || {
        let text = crate::preset::tuning_var("R167_B_WEIGHT").ok()?;
        let (minimum, weight) = text.split_once(',')?;
        Some((minimum.parse::<u8>().ok()?.max(3), weight.parse::<u8>().ok()?.clamp(1, 15)))
    })).filter(|(minimum, _)| span >= *minimum).map(|(_, weight)| weight)
}

fn b_parallelism() -> BParallelism<'static> {
    crate::scoped_once!(BParallelism<'static>, || {
        if let Some(workers) = crate::preset::tuning_var("R147_WORKERS").ok().and_then(|s| s.parse::<u8>().ok()) {
            return BParallelism::Workers(workers.clamp(1,8));
        }
        BParallelism::Depth(crate::preset::tuning_var("R119_B_PARALLEL_DEPTH").ok()
            .and_then(|value| value.parse::<u8>().ok()).unwrap_or(1).clamp(1,2))
    })
}

fn b_retained_adjustment(distance: u8) -> i8 {
    (&crate::scoped_once!([i8; 2], || {
        ["R119_B_ROOT_SHIFT", "R119_B_MID_SHIFT"].map(|name| crate::preset::tuning_var(name).ok()
            .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(-4, 4))
    }))[usize::from(distance <= 4)]
}

#[derive(Clone, Copy)]
struct SkipContexts {
    split: Context,
    skip: [Context; 3],
}

impl SkipContexts {
    fn tree(
        &mut self,
        cabac: &mut Cabac<'_>,
        [width, height]: [usize; 2],
        x: usize,
        y: usize,
        side: usize,
    ) {
        if x + side > width || y + side > height {
            // The decoder infers splits at the coded picture boundary.
            let half = side / 2;
            for (dx, dy) in CHILDREN {
                let (x, y) = (x + dx * half, y + dy * half);
                if x < width && y < height {
                    self.tree(cabac, [width, height], x, y, half);
                }
            }
            return;
        }
        if side > MIN_CU {
            // A left or upper neighbour can be at this depth or larger.
            cabac.bin(&mut self.split, false);
        }
        // Available neighbours all skip with the sole zero-motion reference.
        let neighbours = usize::from(x != 0) + usize::from(y != 0);
        cabac.bin(&mut self.skip[neighbours], true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_anchor_is_dropped_from_the_b_tree_only_in_anchor_mode() {
        use crate::preset::{enter_tuning_scope, TuningTable};
        for (policy, active, mode, span) in [
            ("1", OlderAnchor::Full, 2, 4),
            ("anchor", OlderAnchor::AnchorOnly, 1, 8),
            ("0", OlderAnchor::Off, 2, 8),
            ("1", OlderAnchor::Full, 2, 4),
        ] {
            let table = TuningTable::from_map([
                ("R117_REFERENCES".to_owned(), policy.to_owned()),
                ("R118_B_REFERENCES".to_owned(), "2".to_owned()),
            ].into_iter().collect());
            let _scope = enter_tuning_scope(Some(table));
            assert!(older_anchor_policy() == active);
            assert_eq!(b_reference_mode(), mode);
            assert_eq!(longest_reordered_interval(1920 * 1080), span);
        }
    }

    /// A 1080p B hierarchy of sixteen pictures with the older anchor held 8 decoded pictures,
    /// where level 4.1 allows 6 at that size.
    #[test]
    fn the_longest_reordered_interval_fits_the_level_picture_buffer() {
        use super::super::encode::{decoded_picture_slots, Syntax};
        assert_eq!(level_picture_slots(1920 * 1088), 6);
        assert_eq!(level_picture_slots(1440 * 1080), 8);
        assert_eq!(level_picture_slots(1280 * 720), 12);
        assert_eq!(level_picture_slots(640 * 360), 16);
        for area in [1920 * 1088, 1440 * 1080, 1280 * 720, 640 * 360] {
            let group = longest_reordered_interval(area);
            let slots = |group: u8| {
                let depth = (group - 1).checked_ilog2().map_or(0, |depth| depth as u8 + 1);
                let syntax = Syntax {
                    video: true,
                    reorder: depth,
                    older_reference: depth > 0 && older_anchor_policy() == OlderAnchor::Full,
                    ..Default::default()
                };
                decoded_picture_slots(&syntax)
            };
            assert!(slots(group) <= level_picture_slots(area), "{area}: {group}");
            assert!(group == 64 || slots(group + 1) > level_picture_slots(area), "{area}: {group}");
        }
    }

    #[test]
    fn overlapping_scroll_matches_extend_the_mask_without_counting_twice() {
        let size = [16, 16];
        let raster = |offset: usize| {
            [16usize, 8, 8].map(|side| {
                let shift = if side == 16 { offset } else { offset / 2 };
                (0..side * side)
                    .map(|i| {
                        if i % side < side / 2 {
                            0
                        } else {
                            (1 + (i / side + shift).min(side - 1)) as u8
                        }
                    })
                    .collect::<Vec<_>>()
            })
        };
        let previous = raster(0);
        let current = raster(2);
        let input = CopyInputs {
            current: current.each_ref().map(Vec::as_slice),
            previous: previous.each_ref().map(Vec::as_slice),
            neutral_chroma: false,
        };
        for retain_overlap in [false, true] {
            let mut copies = [BlockCopies::default()];
            assert_eq!(find_copies(input, size, 0, false, &mut copies), 128);
            assert_eq!(find_copies(input, size, 2, retain_overlap, &mut copies), 64);
            let shared = 1 << cell_shift(0, 0);
            assert_eq!(copies[0].still & shared, shared);
            assert_eq!(
                copies[0].shifted & shared,
                if retain_overlap { shared } else { 0 }
            );
            assert_eq!(copies[0].mask().count_ones(), 3);
        }
    }

    #[test]
    fn encode_reordered_chain_matches_sequential_groups() {
        let [w, h] = [64usize, 64usize];
        let y_len = w * h;
        let c_len = (w / 2) * (h / 2);
        let make_frame = |t: usize| {
            let mut buf = vec![0u8; y_len + 2 * c_len];
            for y in 0..h {
                for x in 0..w {
                    buf[y * w + x] = ((x * 3 + y * 5 + t * 11) % 220 + 16) as u8;
                }
            }
            for i in 0..c_len {
                buf[y_len + i] = (110 + ((i + t * 7) % 35)) as u8;
                buf[y_len + c_len + i] = (120 + ((i * 2 + t * 5) % 35)) as u8;
            }
            buf
        };
        let frames: Vec<Vec<u8>> = (0..10).map(make_frame).collect();
        let idr_planes = [
            &frames[0][..y_len],
            &frames[0][y_len..y_len + c_len],
            &frames[0][y_len + c_len..],
        ];
        let color = Color { primaries: 1, transfer: 1, matrix: 1, full_range: false };
        let options = AdaptiveOptions::default();
        let mut seq = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        let mut chain = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        seq.set_idr_qp_offset(Some(0));
        chain.set_idr_qp_offset(Some(0));
        assert_eq!(seq.encode_idr(idr_planes).unwrap(), chain.encode_idr(idr_planes).unwrap());

        let g1: Vec<&[u8]> = frames[1..4].iter().map(Vec::as_slice).collect();
        let g2: Vec<&[u8]> = frames[4..7].iter().map(Vec::as_slice).collect();
        let g3: Vec<&[u8]> = frames[7..10].iter().map(Vec::as_slice).collect();
        fn make_group<'a>(slice: &'a [&'a [u8]], prev_poc: u8, end_of_input: bool) -> ReorderedGroup<'a> {
            ReorderedGroup {
                frames: slice,
                following: &[],
                filter_following: None,
                previous_poc: prev_poc,
                depth: 2,
                sizes: [0, 2],
                hierarchy: true,
                planned_span: true,
                quantizer_span: None,
                anchor_qp_offset: None,
                group_quantization: GroupQuantization::default(),
                nominal_span: 3,
                estimate_at_anchor_qp: false,
                terminal_disposable_qp: 0,
                previous_luma: None,
                end_of_input,
            }
        }
        let seq_out = vec![
            seq.encode_reordered_group(make_group(&g1, 0, false)).unwrap(),
            seq.encode_reordered_group(make_group(&g2, 3, false)).unwrap(),
            seq.encode_reordered_group(make_group(&g3, 6, true)).unwrap(),
        ];
        let chain_out = chain
            .encode_reordered_chain_with_workers(
                vec![
                    make_group(&g1, 0, false),
                    make_group(&g2, 3, false),
                    make_group(&g3, 6, true),
                ],
                4,
            )
            .unwrap();
        assert_eq!(seq_out, chain_out);
        assert_eq!(seq.configuration(), chain.configuration());
    }

    #[test]
    fn async_quality_tracker_matches_synchronous_bits() {
        let [w, h] = [64usize, 64usize];
        let y_len = w * h;
        let c_len = (w / 2) * (h / 2);
        let make_frame = |t: usize| {
            let mut buf = vec![0u8; y_len + 2 * c_len];
            for y in 0..h {
                for x in 0..w {
                    buf[y * w + x] = ((x * 5 + y * 3 + t * 13) % 220 + 16) as u8;
                }
            }
            for i in 0..c_len {
                buf[y_len + i] = (108 + ((i + t * 7) % 40)) as u8;
                buf[y_len + c_len + i] = (118 + ((i * 3 + t * 5) % 40)) as u8;
            }
            buf
        };
        let frames: Vec<Vec<u8>> = (0..10).map(make_frame).collect();
        let idr_planes = [
            &frames[0][..y_len],
            &frames[0][y_len..y_len + c_len],
            &frames[0][y_len + c_len..],
        ];
        let color = Color { primaries: 1, transfer: 1, matrix: 1, full_range: false };
        let options = AdaptiveOptions::default();
        let mut pics = VideoPictures::new(w as u32, h as u32, color, 28, options).unwrap();
        pics.set_idr_qp_offset(Some(0));
        pics.enable_quality_tracking(true, None);
        pics.encode_idr(idr_planes).unwrap();
        let g1: Vec<&[u8]> = frames[1..9].iter().map(Vec::as_slice).collect();
        pics.encode_reordered_group(ReorderedGroup {
            frames: &g1,
            following: &[],
            filter_following: None,
            previous_poc: 0,
            depth: 3,
            sizes: [0, 2],
            hierarchy: true,
            planned_span: true,
            quantizer_span: None,
            anchor_qp_offset: None,
            group_quantization: GroupQuantization::default(),
            nominal_span: 8,
            estimate_at_anchor_qp: false,
            terminal_disposable_qp: 0,
            previous_luma: None,
            end_of_input: true,
        })
        .unwrap();
        let stats = pics.quality_stats().unwrap();
        assert_eq!(stats.frames, 9);
        assert!(stats.ssimulacra2.is_some());
        assert!(stats.min_ssimulacra2.is_some());

        // Verify QualityTracker async result equals synchronous measure_frame_quality bit-for-bit.
        let rec = pics.reference.as_ref().unwrap();
        let tracker = QualityTracker::new(true, None);
        let gop = tracker.next_gop();
        let src_planes = [
            &frames[5][..y_len],
            &frames[5][y_len..y_len + c_len],
            &frames[5][y_len + c_len..],
        ];
        tracker.record_frame(gop, 5, src_planes, rec, [w, h], pics.padded[0], false);
        tracker.record_frame(gop, 3, src_planes, rec, [w, h], pics.padded[0], false);
        let async_stats = tracker.summary();

        let mut sync_acc = QualityAccumulator {
            gop: 1,
            measure_ssimulacra2: true,
            ..QualityAccumulator::default()
        };
        for poc in [5u8, 3u8] {
            let fq = measure_frame_quality(1, poc, src_planes, rec, [w, h], pics.padded[0], false, true, None);
            sync_acc.insert(1, poc, fq);
        }
        let sync_stats = sync_acc.summary();
        assert_eq!(async_stats.psnr_y.to_bits(), sync_stats.psnr_y.to_bits());
        assert_eq!(async_stats.ssim_y.to_bits(), sync_stats.ssim_y.to_bits());
        assert_eq!(
            async_stats.ssimulacra2.unwrap().to_bits(),
            sync_stats.ssimulacra2.unwrap().to_bits()
        );
        assert_eq!(
            async_stats.min_ssimulacra2.unwrap().to_bits(),
            sync_stats.min_ssimulacra2.unwrap().to_bits()
        );
    }

    #[test]
    fn b_fork_pool_join_propagates_values_and_nested_calls() {
        let (a, b) = b_fork_pool::join(
            || {
                let (x, y) = b_fork_pool::join(|| 10usize, || 20usize);
                x + y
            },
            || 12usize,
        );
        assert_eq!((a, b), (30, 12));
    }
}

#[cfg(r372_leaf_texture)]
include!("leaf_texture.rs");

#[derive(Clone, Copy)]
struct BPicturePosition {
    poc: u8,
    quantizer_span: u8,
    retained: bool,
    carried: bool,
}

struct BPictureQuantization {
    nominal: u8,
    before_texture: u8,
    target: u8,
    #[cfg(r372_leaf_texture)]
    chroma: [i8; 2],
}

fn b_pyramid_qp_offsets() -> Option<[i8; 4]> {
    crate::scoped_once!(Option<[i8; 4]>, || {
        let raw = crate::preset::tuning_var("R498_B_PYRAMID_QP").ok()?;
        let mut fields = raw.split(',');
        let d1 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let d2 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let d3 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let leaf = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        Some([d1, d2, d3, leaf])
    })
}

fn b_picture_quantization(
    group: BGroupQuantization,
    BPicturePosition { poc, quantizer_span, retained, carried }: BPicturePosition,
    source: &[u8],
    size: [usize; 2],
    leaf_features: impl FnOnce() -> Option<[u32; 18]>,
) -> BPictureQuantization {
    let (nominal_qp, middle_qp) = if let Some(pyr) = b_pyramid_qp_offsets() {
        let base_qp = group.for_pyramid(retained || carried);
        let step = if quantizer_span >= 9 {
            pyr[0]
        } else if quantizer_span >= 5 {
            pyr[1]
        } else if quantizer_span >= 3 {
            pyr[2]
        } else {
            pyr[3]
        };
        let target = base_qp.saturating_add_signed(step).min(51);
        (target, target)
    } else {
        let qp = group.for_picture(retained || carried);
        let internal_delta = crate::preset::tuning_var("R108_INTERNAL").ok().and_then(|s|s.parse::<i8>().ok()).unwrap_or(-1);
        let quantizer_retained = quantizer_span > 2;
        let internal_qp = if quantizer_retained {
            qp.saturating_add_signed(internal_delta.saturating_add(b_retained_adjustment(quantizer_span))).min(51)
        } else { qp };
        let initial_delta = crate::preset::tuning_var("R108_INITIAL").ok().and_then(|s|s.parse().ok()).unwrap_or(0);
        let middle_qp = if poc <= 2 { internal_qp.saturating_add_signed(initial_delta).min(51) } else { internal_qp };
        let nominal_qp = middle_qp;
        let middle_qp = if !quantizer_retained {
            let (uniform, schedule) = crate::scoped_once!((i8, Vec<i8>), || {
                let uniform = crate::preset::tuning_var("R110_LEAF_QP").ok().and_then(|s|s.parse().ok()).unwrap_or(0);
                let schedule = crate::preset::tuning_var("R110_LEAF_SCHEDULE").unwrap_or_default()
                    .split(',').map(|x|x.parse().unwrap_or(uniform)).collect();
                (uniform,schedule)
            });
            let model = crate::preset::tuning_var("R110_LEAF_MODEL").ok().and_then(|s|s.parse::<i8>().ok()).unwrap_or(0);
            let trace = crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some();
            let default = schedule.get(usize::from(poc)).copied().unwrap_or(uniform);
            let observations = if model != 0 || trace { leaf_features() } else { None };
            let delta = if let Some(feature) = observations {
                if trace {
                    eprintln!("LEAF {poc} {}", feature.map(|x| x.to_string()).join(","));
                }
                if model != 0 { leaf_qp_delta(feature, model) } else { default }
            } else {
                default
            };
            middle_qp.saturating_add_signed(delta).min(51)
        } else { middle_qp };
        (nominal_qp, middle_qp)
    };
    let picture_step = experimental_b_qp(poc).saturating_add(group.group.for_b(retained || carried)[0]);
    #[cfg(r372_leaf_texture)]
    let (texture_step, texture_chroma) = {
        if !retained && !carried && slice_chroma_repair() {
            let texture = || leaf_texture_offsets(source, size);
            #[cfg(r374_leaf_balance)]
            let texture = || {
                let qp = middle_qp.saturating_add_signed(picture_step).min(51);
                balanced_leaf_step(qp)
                    .map(|step| (step, [-step; 2]))
                    .or_else(texture)
            };
            texture().unwrap_or((0, [0; 2]))
        } else {
            (0, [0; 2])
        }
    };
    #[cfg(r372_leaf_texture)]
    let picture_step = picture_step.saturating_add(texture_step);
    #[cfg(r289_wide_motion)]
    let picture_step = if !retained && adaptive::video_coding_side() > CTU {
        picture_step + crate::scoped_once!(i8, || crate::preset::tuning_var("R289_WIDE_LEAF_STEP").ok()
            .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(-2, 0))
    } else {
        picture_step
    };
    let target = middle_qp.saturating_add_signed(picture_step).min(51);
    BPictureQuantization {
        nominal: nominal_qp,
        before_texture: middle_qp,
        target,
        #[cfg(r372_leaf_texture)]
        chroma: texture_chroma,
    }
}

fn leaf_qp_delta(features:[u32;18], variant:i8) -> i8 {
    let values=crate::preset::tuning_var("R110_LEAF_RULE").unwrap_or_default();
    let mut delta=6i8;
    for test in values.split(';') {
        let Some((left,right))=test.split_once('=') else {continue};
        let Some((feature,threshold))=left.split_once(':') else {continue};
        let (feature, low_y)=feature.strip_prefix("still-").map_or((feature,false),|f|(f,true));
        if low_y && features[0]>=4000 {continue}
        let (feature, below) = feature.strip_prefix("below-").map_or((feature, false), |f| (f, true));
        let Ok(feature)=feature.parse::<usize>() else {continue};
        let Ok(threshold)=threshold.parse::<u32>() else {continue};
        let Ok(maximum)=right.parse::<i8>() else {continue};
        if features.get(feature).is_some_and(|&value| {
            if below { value <= threshold } else { value >= threshold }
        }) {
            delta = delta.min(maximum);
        }
    }
    delta.saturating_add(variant-1).clamp(-2,6)
}

fn leaf_budget() -> [u32;5] {
    crate::scoped_once!([u32;5], || {
        let mut config=[0;5];
        for (cell,text) in config.iter_mut().zip(crate::preset::tuning_var("R110_LEAF_BUDGET").unwrap_or_default().split(',')) {
            *cell=text.parse().unwrap_or(0);
        }
        config
    })
}

fn leaf_reconstruction_repair() -> Option<(u32, u8, u32)> {
    crate::scoped_once!(Option<(u32, u8, u32)>, || {
        let raw = crate::preset::tuning_var("R120_LEAF_REPAIR").ok()?;
        let mut fields = raw.split(',');
        Some((fields.next()?.parse().ok()?, fields.next()?.parse::<u8>().ok()?.clamp(1, 3),
            fields.next().and_then(|value| value.parse().ok()).unwrap_or(0)))
    })
}

#[derive(Clone, Copy)]
struct LeafPreviewSettings {
    sample_step: usize,
    thresholds: Option<(u32, u32)>,
    one_pass: bool,
}

#[cfg(all(r372_leaf_texture, r374_leaf_balance))]
fn balanced_leaf_step(qp: u8) -> Option<i8> {
    let preferred = (crate::scoped_once!(Option<u8>, || {
        crate::preset::tuning_var("R374_LEAF_BALANCE").ok()?
            .parse::<u8>().ok().filter(|&step| (1..=2).contains(&step))
    }))?;
    let step = preferred.min(51 - qp);
    // Only coarsen when the existing one-pass preview can request finer
    // luma again. Keep both slice chroma QPs at the starting precision.
    (step != 0 && leaf_reconstruction_repair().is_some()
        && leaf_preview_settings().is_some_and(|settings| settings.one_pass))
        .then_some(step as i8)
}

fn leaf_preview_settings() -> Option<LeafPreviewSettings> {
    crate::scoped_once!(Option<LeafPreviewSettings>, || {
        let raw = crate::preset::tuning_var("R121_LEAF_PREVIEW").ok()?;
        let mut fields = raw.split(',');
        let sample_step = fields.next()?.parse::<usize>().ok()?.clamp(2, 64);
        let thresholds: Option<(u32, u32)> = fields.next().and_then(|value| value.parse().ok())
            .zip(fields.next().and_then(|value| value.parse().ok()));
        let one_pass = thresholds.is_some() && fields.next() == Some("once");
        Some(LeafPreviewSettings { sample_step, thresholds, one_pass })
    })
}

fn extra_cr_repair(span: u8) -> Option<(u32, u8)> {
    let (low, high, limit, step) = (crate::scoped_once!(Option<(u8, u8, u32, u8)>, || {
        let input = crate::preset::tuning_var("R185_CR_REPAIR").ok()?;
        let mut fields = input.split(',');
        let low = fields.next()?.parse().ok()?;
        let high = fields.next()?.parse().ok()?;
        let limit = fields.next()?.parse::<u32>().ok()?.clamp(1, 1500);
        let step = fields.next()?.parse::<u8>().ok()?.clamp(1, 2);
        (fields.next().is_none() && 3 <= low && low <= high && high <= 32)
            .then_some((low, high, limit, step))
    }))?;
    (low..=high).contains(&span).then_some((limit, step))
}

fn chroma_preview_limits(retained: bool, distance: u8) -> Option<([u32; 2], u8)> {
    #[derive(Clone, Copy)]
    struct ChromaPreview {
        limits: [u32; 2],
        step: u8,
        minimum_distance: u8,
    }
    (&crate::scoped_once!([Option<ChromaPreview>; 2], || ["R131_CHROMA_REPAIR", "R143_RETAINED_CHROMA"].map(|key| {
        let raw = crate::preset::tuning_var(key).ok()?;
        let mut fields = raw.split(',');
        let limits = [fields.next()?.parse().ok()?, fields.next()?.parse().ok()?];
        let step = fields.next().and_then(|field| field.parse::<u8>().ok()).unwrap_or(1).clamp(1, 2);
        let minimum_distance = fields.next().and_then(|field| field.parse().ok()).unwrap_or(0);
        (limits != [0; 2]).then_some(ChromaPreview { limits, step, minimum_distance })
    })))[usize::from(retained)].as_ref()
        .filter(|plan| distance >= plan.minimum_distance)
        .map(|plan| (plan.limits, plan.step))
}

fn b_picture_chroma_adjustment(poc: u8, retained: bool) -> [i8; 2] {
    (&crate::scoped_once!([[[i8; 2]; 256]; 2], || ["R210_LEAF_CHROMA", "R256_RETAINED_CHROMA"].map(|key| {
        // The disposable-picture offset adds at most two steps before the
        // slice header is written. Permit a wider search inside that range.
        let wide = cfg!(r351_leaf_chroma_offers) && key == "R210_LEAF_CHROMA"
            && crate::preset::tuning_var("R351_LEAF_CHROMA_WIDE").as_deref() == Ok("1");
        let limit = if wide { 10 } else { 4 };
        let mut offsets = [[0; 2]; 256];
        if let Ok(schedule) = crate::preset::tuning_var(key) {
            for entry in schedule.split(',') {
                let mut values = entry.split(':');
                let picture = values.next().and_then(|value| value.parse::<u8>().ok());
                let cb = values.next().and_then(|value| value.parse::<i8>().ok());
                let cr = values.next().and_then(|value| value.parse::<i8>().ok());
                if let (Some(picture), Some(cb), Some(cr), None) = (picture, cb, cr, values.next()) {
                    offsets[usize::from(picture)] = [cb.clamp(-4, limit), cr.clamp(-4, limit)];
                }
            }
        }
        offsets
    })))[usize::from(retained)][usize::from(poc)]
}

fn slice_chroma_repair() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R131_CHROMA_ONLY").as_deref() == Ok("1"))
}

pub(super) fn short_p_chroma_offsets() -> Option<[i8; 2]> {
    crate::scoped_once!(Option<[i8; 2]>, || {
        let value = crate::preset::tuning_var("R165_SHORT_P_CHROMA").ok()?;
        let (cb, cr) = value.split_once(',')?;
        let offsets = [cb, cr].map(|text| text.parse::<i8>().ok().map(|step| -step.clamp(0, 2)));
        let offsets = [offsets[0]?, offsets[1]?];
        (offsets != [0; 2]).then_some(offsets)
    })
}

fn opening_leaf_cr_groups() -> u8 {
    crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R383_KEEP_OPENING_LEAF_CR").ok()
            .and_then(|value| value.parse::<u8>().ok())
            .filter(|&groups| groups <= 2)
            .unwrap_or(0)
    })
}

fn retained_chroma_offsets(span: u8) -> [i8; 2] {
    (&crate::scoped_once!(Option<(u8, [i8; 2])>, || {
        let setting = crate::preset::tuning_var("R404_RETAINED_CHROMA").ok()?;
        let mut fields = setting.split(',');
        let maximum_span = fields.next()?.parse::<u8>().ok()?;
        let cb = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        let cr = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        (fields.next().is_none() && (3..=32).contains(&maximum_span))
            .then_some((maximum_span, [cb, cr]))
    })).filter(|(maximum, _)| span <= *maximum).map_or([0; 2], |(_, offsets)| offsets)
}

fn disposable_chroma_offsets() -> [i8; 2] {
    crate::scoped_once!([i8; 2], || {
        let read = || {
            let value = crate::preset::tuning_var("R162_DISPOSABLE_CHROMA").ok()?;
            let (cb, cr) = value.split_once(',')?;
            Some([cb.parse::<i8>().ok()?.clamp(0, 2), cr.parse::<i8>().ok()?.clamp(0, 2)])
        };
        read().unwrap_or_default()
    })
}

fn retained_preview_settings() -> Option<(LeafPreviewSettings, u8)> {
    crate::scoped_once!(Option<(LeafPreviewSettings, u8)>, || {
        let raw = crate::preset::tuning_var("R130_RETAINED_PREVIEW").ok()?;
        let mut fields = raw.split(',');
        let sample_step = fields.next()?.parse::<usize>().ok()?.clamp(2, 64);
        let thresholds = (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?);
        let step = fields.next().and_then(|value| value.parse::<u8>().ok()).unwrap_or(1).clamp(1, 2);
        Some((LeafPreviewSettings { sample_step, thresholds: Some(thresholds), one_pass: true }, step))
    })
}

#[cfg(r366_retained_budget)]
fn retained_coarse_limits() -> Option<[u32; 2]> {
    crate::scoped_once!(Option<[u32; 2]>, || {
        let setting = crate::preset::tuning_var("R366_RETAINED_COARSEN").ok()?;
        let (error, loss) = setting.split_once(',')?;
        let limits = [error.parse::<u32>().ok()?, loss.parse::<u32>().ok()?];
        (limits[0] != 0 && limits[1] != 0).then_some(limits)
    })
}

fn retained_preview_minimum_span() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R159_RETAINED_PREVIEW_SPAN").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(12).clamp(3, 32))
}
