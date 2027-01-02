use super::*;

// Experimental independent, full-width slices for reference pictures.
#[derive(Clone, Copy)]
pub(super) struct SliceBands {
    pub(super) count: usize,
    pub(super) roles: u8,
    pub(super) serial: bool,
    pub(super) whole_reference: bool,
    pub(super) global_seeds: bool,
    pub(super) crop_control: bool,
    pub(super) trace: bool,
    pub(super) balance: bool,
    pub(super) budget_bands: bool,
}

pub(super) fn choose_slice_bands(
    [width, height]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    depth: u8,
    mode: &SliceMode<'_>,
    scratch: &PictureScratch,
) -> Option<SliceBands> {
    let cols = padded_w.div_ceil(CTU);
    let rows = padded_h.div_ceil(CTU);
    if matches!(mode, SliceMode::Still) {
        // Multi-slice horizontal bands for single-tile still photos (>512x512, i.e. >256 CTUs)
        // with at least 4 CTU rows per band so boundary overhead stays well below 1%.
        // 512x512 grid tiles (256 CTUs) stay single-slice so multi-tile grids never oversubscribe.
        if rows < 8 || rows * cols <= 256 {
            return None;
        }
        let workers = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        let count = (rows / 4).min(workers).min(8);
        if count < 2 {
            return None;
        }
        return Some(SliceBands {
            count,
            roles: 0,
            serial: false,
            whole_reference: false,
            global_seeds: false,
            crop_control: false,
            trace: false,
            balance: false,
            budget_bands: false,
        });
    }
    if wpp_enabled() {
        return None;
    }
    let mut setting = (crate::scoped_once!(Option<SliceBands>, || {
        let env = crate::preset::tuning_var("R388_BANDS").ok()?;
        let (count, roles) = env.split_once(',')?;
        Some(SliceBands {
            count: count.parse::<usize>().ok()?.clamp(2, 8),
            roles: roles.parse().ok()?,
            serial: crate::preset::tuning_var("R388_SERIAL").as_deref() == Ok("1"),
            whole_reference: crate::preset::tuning_var("R389_WHOLE_REFERENCE").as_deref() == Ok("1"),
            global_seeds: crate::preset::tuning_var("R389_GLOBAL_SEEDS").as_deref() == Ok("1"),
            crop_control: crate::preset::tuning_var("R389_CROP_CONTROL").as_deref() == Ok("1"),
            trace: crate::preset::tuning_var("R389_BAND_TRACE").as_deref() == Ok("1"),
            balance: crate::preset::tuning_var("R389_BALANCE").as_deref() == Ok("1"),
            budget_bands: crate::preset::tuning_var("R482_BUDGET_BANDS").as_deref() == Ok("1"),
        })
    }))?;
    match mode {
        SliceMode::Idr { .. } => {
            if depth != 8
                || setting.roles & 1 == 0
                || video_coding_side() != CTU
                || scratch.leaf_probe.is_some()
                || key_quantization_map([width, height]).is_some()
                || KeyShape::read([width, height]).is_some()
            {
                return None;
            }
            let effective = setting.count.min(rows / 3);
            if effective < 2 {
                return None;
            }
            setting.count = effective;
            Some(setting)
        }
        SliceMode::Predicted { references, tracking: Some(_), shift: 0, .. } => {
            let role = match references {
                ReferenceSet::Between { refs, .. } if refs.second_is_past => 2,
                ReferenceSet::Between { retained: true, .. } => 4,
                ReferenceSet::Between { .. } => 8,
                _ => 2,
            };
            // Cap non-reference leaf B-frames to 2 balanced bands so concurrent leaf
            // frames fill spare cores without excessive slice headers or oversubscription.
            let count_cap = if role == 8 { 2 } else { setting.count };
            let effective = count_cap.min(rows / 3);
            if effective < 2 {
                return None;
            }
            setting.count = effective;
            (depth == 8
                && role & setting.roles != 0
                && (!setting.whole_reference || matches!(references, ReferenceSet::Between { .. }))
                && video_coding_side() == CTU
                && scratch.leaf_probe.is_none()
                && !scratch.b_retry.active
                && (scratch.b_repair_offsets.is_none() || setting.budget_bands))
                .then_some(setting)
        }
        _ => None,
    }
}

pub(super) fn encode_slice_bands<T: Copy + Into<i32> + Sync>(
    [width, height]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
    mode: &SliceMode<'_>,
    scratch: &mut PictureScratch,
    setting: SliceBands,
) -> Result<EncodedPicture, WriteError> {
    if matches!(mode, SliceMode::Still | SliceMode::Idr { .. }) {
        let cols = padded_w.div_ceil(CTU);
        let rows = padded_h.div_ceil(CTU);
        let boundaries: Vec<_> = (0..=setting.count).map(|index| rows * index / setting.count).collect();
        let address_bits = usize::BITS - (rows * cols - 1).leading_zeros();
        let band = |index: usize| -> Result<EncodedPicture, WriteError> {
            let first = boundaries[index];
            let last = boundaries[index + 1];
            let y = first * CTU;
            let bottom = (last * CTU).min(padded_h);
            let cropped_h = height.min(bottom) - y;
            let ctu_cells = first * cols..last * cols;
            let cropped_samples = std::array::from_fn(|plane| {
                let shift = usize::from(plane != 0);
                let stride = width >> shift;
                &samples[plane][(y >> shift) * stride..((y + cropped_h) >> shift) * stride]
            });
            let band_mode = match mode {
                SliceMode::Still => SliceMode::Still,
                SliceMode::Idr { neutral_chroma, refinement, key_offsets } => SliceMode::Idr {
                    neutral_chroma: *neutral_chroma,
                    refinement: *refinement,
                    key_offsets: key_offsets
                        .map(|map| QpMap { offsets: &map.offsets[ctu_cells.clone()], ..map }),
                },
                SliceMode::Predicted { .. } => unreachable!(),
            };
            let mut local = PictureScratch::default();
            local.want_reference = scratch.want_reference;
            encode_picture_slice(
                [width, cropped_h],
                [padded_w, bottom - y],
                cropped_samples,
                qp,
                depth,
                options,
                band_mode,
                &mut local,
                Some(PictureSegment { address: (first * cols, address_bits), frame_motion: None }),
            )
        };
        let band_costs: Vec<u32> = (0..setting.count)
            .map(|index| (boundaries[index + 1] - boundaries[index]) as u32)
            .collect();
        let encoded: Vec<_> = if setting.serial {
            (0..setting.count).map(band).collect::<Result<_, _>>()?
        } else {
            run_bands_bounded(setting.count, &band_costs, &band)?
        };
        let has_ref = encoded.first().is_some_and(|output| output.reference.is_some());
        let mut full = has_ref.then(|| {
            let mut r = scratch.take_reference([padded_w, padded_h]);
            r.neutral_chroma = true;
            r
        });
        let mut sample = Vec::with_capacity(encoded.iter().map(|output| output.sample.len()).sum());
        for (index, output) in encoded.into_iter().enumerate() {
            sample.extend(output.sample);
            if let Some(full) = full.as_mut() {
                let band_ref = output.reference.ok_or(WriteError::Raster)?;
                let first = boundaries[index];
                let y = first * CTU;
                for (i, plane) in band_ref.planes.iter().enumerate() {
                    let shift = usize::from(i != 0);
                    let start = (y >> shift) * (padded_w >> shift);
                    full.planes[i][start..start + plane.len()].copy_from_slice(plane);
                }
                let start = first * cols;
                full.known[start..start + band_ref.known.len()].copy_from_slice(&band_ref.known);
                full.neutral_chroma &= band_ref.neutral_chroma;
                full.source_luma_proxy.extend(band_ref.source_luma_proxy);
            }
        }
        if let Some(full) = full.as_mut() {
            #[cfg(r325_reference_coverage)]
            full.mark_coverage(padded_w);
            if matches!(mode, SliceMode::Idr { .. }) {
                capture_reference(full, [width, height], padded_w, 0);
            }
        }
        scratch.preview_motion = None;
        return Ok(EncodedPicture { sample, reference: full, leaf_preview: None });
    }
    let SliceMode::Predicted {
        poc, references, copies, split_scroll_edge, neutral_input, use_inter_neighbours,
        tracking: Some(tracking), ..
    } = mode else { unreachable!() };
    let (poc, references) = (*poc, *references);
    let (split_scroll_edge, neutral_input, use_inter_neighbours) =
        (*split_scroll_edge, *neutral_input, *use_inter_neighbours);
    let role = match references {
        ReferenceSet::Between { refs, .. } if refs.second_is_past => 2,
        ReferenceSet::Between { retained: true, .. } => 4,
        ReferenceSet::Between { .. } => 8,
        _ => 2,
    };
    let neutral = neutral_input
        && tracking.previous.is_some_and(|reference| reference.neutral_chroma)
        && tracking.older.is_none_or(|reference| reference.neutral_chroma)
        && tracking.extra_b.iter().flatten().all(|reference| reference.neutral_chroma);
    let replay = override_reference_rasters(mode, [width, height], [padded_w, padded_h], role, 8, neutral);
    let tracking = ReferenceTracking {
        previous: replay.reference.as_ref().or(tracking.previous),
        older: replay.older.as_ref().or(tracking.older),
        bi: tracking.bi.map(|pair| std::array::from_fn(|i| replay.primary[i].as_ref().unwrap_or(pair[i]))),
        extra_b: std::array::from_fn(|i| replay.extra[i].as_ref().or(tracking.extra_b[i])),
        ..*tracking
    };
    let existing_seeds = scratch.preview_motion.take();
    let whole_reference = setting.whole_reference && !setting.crop_control;
    let shared_seeds = (whole_reference && setting.global_seeds && tracking.bi.is_some()).then(|| {
        let motion = existing_seeds
            .filter(|(saved_poc, _)| *saved_poc == poc.get() && replay.primary.iter().all(Option::is_none))
            .map(|(_, motion)| motion)
            .unwrap_or_else(|| {
                BPreviewMotion::estimate(
                    samples[0],
                    [width, height],
                    tracking.bi,
                    padded_w,
                    tracking.coarse_source,
                    role,
                )
            });
        (poc.get(), motion)
    });
    let cols = padded_w.div_ceil(CTU);
    let rows = padded_h.div_ceil(CTU);
    let mut boundaries: Vec<_> = (0..=setting.count).map(|index| rows * index / setting.count).collect();
    let mut band_costs: Vec<u32> = (0..setting.count)
        .map(|index| (boundaries[index + 1] - boundaries[index]) as u32)
        .collect();
    if setting.balance && let Some(references) = tracking.bi {
        let costs = balanced_slice_row_costs(samples[0], [width, height], padded_w, references, rows);
        if setting.count == 2 {
            boundaries[1] = balanced_slice_row_from_costs(&costs, rows);
        } else {
            boundaries = balanced_slice_rows_from_costs(&costs, rows, setting.count);
        }
        band_costs = (0..setting.count)
            .map(|index| costs[boundaries[index]..boundaries[index + 1]].iter().sum())
            .collect();
    }
    let address_bits = usize::BITS - (rows * cols - 1).leading_zeros();
    let retained_span = std::mem::take(&mut scratch.retained_span);
    let restrict_leaf_contrast = std::mem::take(&mut scratch.restrict_leaf_contrast);
    let allow_retained_texture_step = std::mem::take(&mut scratch.allow_retained_texture_step);
    let b_repair_offsets = std::mem::take(&mut scratch.b_repair_offsets);
    let band = |index: usize| -> Result<EncodedPicture, WriteError> {
        let beginning = setting.trace.then(std::time::Instant::now);
        let first = boundaries[index];
        let last = boundaries[index + 1];
        let y = first * CTU;
        let bottom = (last * CTU).min(padded_h);
        let cropped_h = height.min(bottom) - y;
        let ctu_cells = first * cols..last * cols;
        let cropped_samples = std::array::from_fn(|plane| {
            let shift = usize::from(plane != 0);
            let stride = width >> shift;
            &samples[plane][(y >> shift) * stride..((y + cropped_h) >> shift) * stride]
        });
        let mut references_by_pointer: Vec<(&Reference, Reference)> = Vec::new();
        for source in tracking.previous.into_iter().chain(tracking.older)
            .chain(tracking.bi.into_iter().flatten()).chain(tracking.extra_b.into_iter().flatten())
        {
            if !references_by_pointer.iter().any(|(key, _)| std::ptr::eq(*key, source)) {
                references_by_pointer.push((source, source.slice_rows(padded_w, y, bottom)?));
            }
        }
        let sliced = |source: &Reference| {
            &references_by_pointer.iter().find(|(key, _)| std::ptr::eq(*key, source)).unwrap().1
        };
        let paired_references: Vec<_> = references_by_pointer.iter()
            .map(|(full, local)| (local, *full)).collect();
        let frame_motion = whole_reference.then_some(FrameMotion {
            top: y, height: padded_h, seed_height: shared_seeds.as_ref().map(|_| height),
            references: &paired_references,
        });
        let cropped_tracking = ReferenceTracking {
            previous: tracking.previous.map(sliced),
            older: tracking.older.map(sliced),
            bi: tracking.bi.map(|pair| pair.map(sliced)),
            extra_b: tracking.extra_b.map(|source| source.map(sliced)),
            qp_map: tracking.qp_map.map(|map| QpMap { offsets: &map.offsets[ctu_cells.clone()], ..map }),
            coarse_source: tracking.coarse_source.map(|plane| {
                let stride = width / CoarseBField::SCALE;
                &plane[y / CoarseBField::SCALE * stride..height.min(bottom) / CoarseBField::SCALE * stride]
            }),
            motion_flow: [None; 2],
            extra_motion_flow: [None; 2],
            projected_luma: None,
            dependents: None,
            refit_target: tracking.refit_target.filter(|plane| plane.len() == width * height)
                .map(|plane| &plane[y * width..(y + cropped_h) * width]),
            search: tracking.search,
        };
        let mut local = PictureScratch {
            retained_span, restrict_leaf_contrast, allow_retained_texture_step,
            preview_motion: shared_seeds.clone(),
            b_repair_offsets: b_repair_offsets.as_ref().map(|offsets| offsets[ctu_cells.clone()].to_vec()),
            want_reference: scratch.want_reference,
            ..Default::default()
        };
        let output = encode_picture_slice(
            [width, cropped_h], [padded_w, bottom - y], cropped_samples, qp, 8, options,
            SliceMode::Predicted {
                poc, references, copies: &copies[ctu_cells], shift: 0, split_scroll_edge,
                allow_edge_search: false, neutral_input, use_inter_neighbours,
                tracking: Some(cropped_tracking),
            },
            &mut local, Some(PictureSegment { address: (first * cols, address_bits), frame_motion }),
        )?;
        if let Some(beginning) = beginning {
            eprintln!("R389_SLICE\t{poc}\t{role}\t{y}\t{bottom}\t{}\t{}",
                output.sample.len(), beginning.elapsed().as_micros());
        }
        Ok(output)
    };
    let encoded: Vec<_> = if setting.serial {
        (0..setting.count).map(band).collect::<Result<_, _>>()?
    } else {
        run_bands_bounded(setting.count, &band_costs, &band)?
    };
    let mut full = scratch.take_reference([padded_w, padded_h]);
    full.neutral_chroma = true;
    let mut sample = Vec::with_capacity(encoded.iter().map(|output| output.sample.len()).sum());
    for (index, output) in encoded.into_iter().enumerate() {
        sample.extend(output.sample);
        let band_ref = output.reference.ok_or(WriteError::Raster)?;
        let first = boundaries[index];
        let y = first * CTU;
        for (i, plane) in band_ref.planes.iter().enumerate() {
            let shift = usize::from(i != 0);
            let start = (y >> shift) * (padded_w >> shift);
            full.planes[i][start..start + plane.len()].copy_from_slice(plane);
        }
        let start = first * cols;
        full.known[start..start + band_ref.known.len()].copy_from_slice(&band_ref.known);
        full.neutral_chroma &= band_ref.neutral_chroma;
        ColocatedField::append_band(
            &mut full.colocated_field, band_ref.colocated_field, [padded_w, padded_h],
            y, (boundaries[index + 1] * CTU).min(padded_h),
        )?;
        if index == 0 {
            let cells = (padded_w / MIN_CU) * (padded_h / MIN_CU);
            if !band_ref.p_motion.is_empty() {
                full.p_motion.reserve_exact(cells);
            }
            if !band_ref.b_motion_history.is_empty() {
                full.b_motion_history.reserve_exact(cells);
            }
        }
        full.p_motion.extend(band_ref.p_motion);
        full.b_motion_history.extend(band_ref.b_motion_history);
        full.p_motion_distances = band_ref.p_motion_distances;
        full.b_motion_distances = band_ref.b_motion_distances;
        full.source_luma_proxy.extend(band_ref.source_luma_proxy);
    }
    #[cfg(r325_reference_coverage)]
    full.mark_coverage(padded_w);
    capture_reference(&full, [width, height], padded_w, poc.get());
    Ok(EncodedPicture { sample, reference: Some(full), leaf_preview: None })
}

pub(super) mod band_pool {
    use std::collections::VecDeque;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Condvar, Mutex, OnceLock,
    };

    const MAX_HELPER_THREADS: usize = 7;

    enum Outcome<T> {
        Done(T),
        Panicked(Box<dyn std::any::Any + Send>),
    }

    struct Batch<T> {
        outcomes: Mutex<Vec<Option<Outcome<T>>>>,
        remaining: AtomicUsize,
        done_cv: Condvar,
    }

    struct ErasedTask {
        run: unsafe fn(*const ()),
        ctx: *const (),
        batch_id: usize,
        max_workers: usize,
        tuning: Option<Arc<crate::preset::TuningTable>>,
    }

    // SAFETY: `ctx` points to a heap-allocated `TaskEnv<T>` whose inner `func_ctx`
    // (`&F`, `F: Sync`) stays alive until `run_lpt` waits for `batch.remaining == 0`
    // in its RAII `WaitGuard` (even on panic).
    unsafe impl Send for ErasedTask {}

    struct TaskEnv<T> {
        invoke: unsafe fn(*const (), usize) -> T,
        func_ctx: *const (),
        index: usize,
        batch: Arc<Batch<T>>,
    }

    struct PoolState {
        queue: VecDeque<ErasedTask>,
        active: usize,
        spawned: usize,
    }

    struct BandPool {
        state: Mutex<PoolState>,
        cv: Condvar,
    }

    static POOL: OnceLock<BandPool> = OnceLock::new();

    fn global_pool() -> &'static BandPool {
        POOL.get_or_init(|| BandPool {
            state: Mutex::new(PoolState {
                queue: VecDeque::new(),
                active: 0,
                spawned: 0,
            }),
            cv: Condvar::new(),
        })
    }

    fn execute_env<T>(env: Box<TaskEnv<T>>) {
        let index = env.index;
        let batch = Arc::clone(&env.batch);
        let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `func_ctx` is guaranteed alive until `batch.remaining == 0`.
            unsafe { (env.invoke)(env.func_ctx, index) }
        })) {
            Ok(val) => Outcome::Done(val),
            Err(payload) => Outcome::Panicked(payload),
        };
        drop(env);
        let mut guard = batch.outcomes.lock().unwrap_or_else(|e| e.into_inner());
        guard[index] = Some(outcome);
        let prev = batch.remaining.fetch_sub(1, Ordering::Release);
        if prev == 1 {
            batch.done_cv.notify_all();
        }
    }

    unsafe fn run_erased<T>(ptr: *const ()) {
        // SAFETY: `ptr` was created via `Box::into_raw(Box::new(TaskEnv<T>))` and is
        // consumed exactly once here.
        let env = unsafe { Box::from_raw(ptr.cast_mut().cast::<TaskEnv<T>>()) };
        execute_env(env);
    }

    fn helper_loop(pool: &'static BandPool) {
        let mut active_slot = false;
        loop {
            let task = {
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    let projected = if active_slot { st.active } else { st.active + 1 };
                    if let Some(pos) = st
                        .queue
                        .iter()
                        .position(|t| projected <= t.max_workers.max(1))
                    {
                        if !active_slot {
                            st.active += 1;
                            active_slot = true;
                        }
                        break st.queue.remove(pos).unwrap();
                    }
                    if active_slot {
                        st.active -= 1;
                        active_slot = false;
                    }
                    st = pool.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };
            let _tuning_scope = crate::preset::enter_tuning_scope(task.tuning);
            // SAFETY: `task.run` consumes the boxed `TaskEnv<T>` once while caller waits.
            unsafe { (task.run)(task.ctx) };
        }
    }

    struct WaitGuard<'a, T> {
        pool: &'a BandPool,
        batch: Arc<Batch<T>>,
        caller_active: bool,
    }

    impl<T> Drop for WaitGuard<'_, T> {
        fn drop(&mut self) {
            if self.caller_active {
                let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
                st.active -= 1;
                self.pool.cv.notify_all();
                self.caller_active = false;
            }
            let mut guard = self.batch.outcomes.lock().unwrap_or_else(|e| e.into_inner());
            while self.batch.remaining.load(Ordering::Acquire) > 0 {
                guard = self
                    .batch
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    pub(in crate::heic::adaptive) fn lpt_order(count: usize, costs: &[u32]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| {
            let ca = costs.get(a).copied().unwrap_or(0);
            let cb = costs.get(b).copied().unwrap_or(0);
            cb.cmp(&ca).then_with(|| a.cmp(&b))
        });
        order
    }

    pub(in crate::heic::adaptive) fn run_lpt<T: Send + 'static, F: Fn(usize) -> T + Sync>(
        count: usize,
        costs: &[u32],
        max_workers: usize,
        band: &F,
    ) -> Vec<T> {
        if count == 0 {
            return Vec::new();
        }
        if count == 1 || max_workers <= 1 {
            return (0..count).map(band).collect();
        }

        let order = lpt_order(count, costs);
        let pool = global_pool();
        let tuning = crate::preset::current_tuning();
        let batch = Arc::new(Batch::<T> {
            outcomes: Mutex::new((0..count).map(|_| None).collect()),
            remaining: AtomicUsize::new(count),
            done_cv: Condvar::new(),
        });
        let batch_id = Arc::as_ptr(&batch) as usize;
        let first_idx = order[0];

        unsafe fn invoke_fn<T, F: Fn(usize) -> T>(ctx: *const (), index: usize) -> T {
            // SAFETY: `ctx` points to `&F` held live on `run_lpt`'s stack until `WaitGuard` finishes.
            let f = unsafe { &*ctx.cast::<F>() };
            f(index)
        }
        let func_ctx = std::ptr::from_ref(band).cast::<()>();

        let mut guard = WaitGuard {
            pool,
            batch: Arc::clone(&batch),
            caller_active: false,
        };
        {
            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active += 1;
            guard.caller_active = true;
            let needed_helpers = (max_workers - 1).min(MAX_HELPER_THREADS);
            while st.spawned < needed_helpers {
                st.spawned += 1;
                std::thread::spawn(move || helper_loop(pool));
            }
            for &idx in &order[1..] {
                let env = Box::new(TaskEnv::<T> {
                    invoke: invoke_fn::<T, F>,
                    func_ctx,
                    index: idx,
                    batch: Arc::clone(&batch),
                });
                st.queue.push_back(ErasedTask {
                    run: run_erased::<T>,
                    ctx: Box::into_raw(env).cast::<()>(),
                    batch_id,
                    max_workers,
                    tuning: tuning.clone(),
                });
            }
            pool.cv.notify_all();
        }

        // Run the heaviest band on the calling thread directly (already inside its TuningScope).
        let first_env = Box::new(TaskEnv::<T> {
            invoke: invoke_fn::<T, F>,
            func_ctx,
            index: first_idx,
            batch: Arc::clone(&batch),
        });
        execute_env(first_env);

        // Help execute any remaining unstarted bands from this batch before parking.
        loop {
            if batch.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            let next = {
                let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = st.queue.iter().position(|t| t.batch_id == batch_id) {
                    st.queue.remove(pos)
                } else {
                    // Release our active slot before waiting so a sleeping helper can take
                    // our core for any other concurrent frame's queued bands.
                    st.active -= 1;
                    guard.caller_active = false;
                    pool.cv.notify_all();
                    None
                }
            };
            if let Some(task) = next {
                // Caller is already in the exact same `TuningScope` as `task.tuning`.
                // SAFETY: `task.run` consumes the boxed `TaskEnv<T>` once while `WaitGuard` is live.
                unsafe { (task.run)(task.ctx) };
            } else {
                break;
            }
        }

        drop(guard);

        let mut outcomes = batch.outcomes.lock().unwrap_or_else(|e| e.into_inner());
        let mut results = Vec::with_capacity(count);
        let mut panic_payload: Option<Box<dyn std::any::Any + Send>> = None;
        for slot in outcomes.iter_mut() {
            match slot.take().expect("every band must produce an outcome") {
                Outcome::Done(val) => results.push(val),
                Outcome::Panicked(payload) => {
                    if panic_payload.is_none() {
                        panic_payload = Some(payload);
                    }
                }
            }
        }
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        results
    }
}

pub(in crate::heic::adaptive) fn max_band_workers() -> usize {
    crate::scoped_once!(usize, || {
        crate::preset::tuning_var("R147_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
            })
            .clamp(1, 8)
    })
}

pub(in crate::heic::adaptive) fn run_bands_bounded<F>(
    count: usize,
    band_costs: &[u32],
    band: &F,
) -> Result<Vec<EncodedPicture>, WriteError>
where
    F: Fn(usize) -> Result<EncodedPicture, WriteError> + Sync,
{
    band_pool::run_lpt(count, band_costs, max_band_workers(), band)
        .into_iter()
        .collect()
}

pub(in crate::heic::adaptive) fn balanced_slice_row_costs<T: Copy + Into<i32>>(
    source: &[T], [width, height]: [usize; 2], stride: usize,
    references: [&Reference; 2], rows: usize,
) -> Vec<u32> {
    let [first, second] = references.map(Reference::luma);
    (0..rows).map(|row| {
        let top = row * CTU;
        let bottom = ((row + 1) * CTU).min(height);
        let mut cost = 0u32;
        for y in (top + 4..bottom).step_by(8) {
            let srow = y * width;
            let rrow = y * stride;
            for x in (4..width).step_by(16) {
                let value: i32 = source[srow + x].into();
                let index = rrow + x;
                let a = i32::from(first[index]);
                let b = i32::from(second[index]);
                let e0 = value.abs_diff(a);
                let e1 = value.abs_diff(b);
                let e2 = value.abs_diff((a + b + 1) >> 1);
                cost += 8 + e0.min(e1).min(e2).min(32);
            }
        }
        cost
    }).collect()
}

pub(in crate::heic::adaptive) fn balanced_slice_row_from_costs(costs: &[u32], rows: usize) -> usize {
    let total: u32 = costs.iter().sum();
    let mut prefix = 0;
    (1..rows).zip(costs.iter().copied()).filter_map(|(row, cost)| {
        prefix += cost;
        (4..=rows - 4).contains(&row).then_some((u32::abs_diff(prefix * 2, total), row))
    }).min().map_or(rows / 2, |(_, row)| row)
}

pub(in crate::heic::adaptive) fn balanced_slice_rows_from_costs(costs: &[u32], rows: usize, count: usize) -> Vec<usize> {
    let min_band = 3usize;
    if count < 2 || rows < count * min_band {
        return (0..=count).map(|index| rows * index / count).collect();
    }
    let mut prefix = vec![0u32; rows + 1];
    for i in 0..rows {
        prefix[i + 1] = prefix[i] + costs[i];
    }
    // Minimize the maximum band cost across `count` bands of >= `min_band` CTU rows each.
    let mut dp = vec![vec![u32::MAX; rows + 1]; count + 1];
    let mut prev = vec![vec![0usize; rows + 1]; count + 1];
    dp[0][0] = 0;
    for k in 1..=count {
        let min_r = k * min_band;
        let max_r = rows - (count - k) * min_band;
        for r in min_r..=max_r {
            let start_lo = (k - 1) * min_band;
            let start_hi = r - min_band;
            let mut best = u32::MAX;
            let mut best_p = start_lo;
            for p in start_lo..=start_hi {
                let cand = dp[k - 1][p].max(prefix[r] - prefix[p]);
                if cand < best {
                    best = cand;
                    best_p = p;
                }
            }
            dp[k][r] = best;
            prev[k][r] = best_p;
        }
    }
    let mut boundaries = vec![0usize; count + 1];
    boundaries[count] = rows;
    let mut cur = rows;
    for k in (1..count).rev() {
        cur = prev[k + 1][cur];
        boundaries[k] = cur;
    }
    boundaries
}

#[cfg(test)]
#[test]
fn band_pool_lpt_preserves_index_order_and_concurrent_batches() {
    let costs = [10u32, 50, 30, 80, 20, 40];
    assert_eq!(band_pool::lpt_order(6, &costs), vec![3, 1, 5, 2, 4, 0]);
    for workers in [1usize, 2, 4, 6] {
        let out = band_pool::run_lpt(6, &costs, workers, &|idx| idx * 100 + costs[idx] as usize);
        let expected: Vec<usize> = (0..6).map(|idx| idx * 100 + costs[idx] as usize).collect();
        assert_eq!(out, expected);
    }
    // Concurrent nested batches from multiple callers must never deadlock or reorder results.
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|caller| {
                scope.spawn(move || {
                    for iter in 0..8usize {
                        let out = band_pool::run_lpt(6, &costs, 4, &|idx| {
                            caller * 1000 + iter * 10 + idx
                        });
                        let expected: Vec<usize> =
                            (0..6).map(|idx| caller * 1000 + iter * 10 + idx).collect();
                        assert_eq!(out, expected);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

impl Reference {
    pub(in crate::heic::adaptive) fn slice_rows(&self, width: usize, y: usize, bottom: usize) -> Result<Self, WriteError> {
        // Each worker owns its cropped raster. Copy directly into its final
        // allocation instead of clearing every plane before overwriting it.
        let planes = std::array::from_fn(|i| {
            let shift = usize::from(i != 0);
            let stride = width >> shift;
            self.planes[i][(y >> shift) * stride..(bottom >> shift) * stride].to_vec()
        });
        let cols = width.div_ceil(CTU);
        let known = self.known[y / CTU * cols..bottom.div_ceil(CTU) * cols].to_vec();
        let mut band = Self::with_raster(planes, known);
        let stride = width / MIN_CU;
        let cells = y / MIN_CU * stride..bottom / MIN_CU * stride;
        if let Some(motion) = self.p_motion.get(cells.clone()) {
            band.p_motion.extend_from_slice(motion);
        }
        if let Some(motion) = self.b_motion_history.get(cells) {
            band.b_motion_history.extend_from_slice(motion);
        }
        let scale = CoarseBField::SCALE;
        let stride = width / scale;
        if let Some(proxy) = self.source_luma_proxy.get(y / scale * stride..bottom / scale * stride) {
            band.source_luma_proxy.extend_from_slice(proxy);
        }
        band.colocated_field = self.colocated_field.as_ref()
            .map(|field| field.slice_rows(y, bottom)).transpose()?;
        band.p_motion_distances = self.p_motion_distances;
        band.b_motion_distances = self.b_motion_distances;
        band.neutral_chroma = self.neutral_chroma;
        #[cfg(r325_reference_coverage)]
        band.mark_coverage(width);
        Ok(band)
    }
}
