use super::*;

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
pub(super) struct FrameQuality {
    pub(super) psnr_y: f64,
    pub(super) psnr_cb: f64,
    pub(super) psnr_cr: f64,
    pub(super) ssim_y: f64,
    pub(super) ssimulacra2: Option<f64>,
    pub(super) is_idr: bool,
}

#[derive(Default)]
pub(super) struct QualityAccumulator {
    pub(super) totals: QualityTotals,
    pub(super) frames: std::collections::BTreeMap<(u32, u8), FrameQuality>,
    pub(super) gop: u32,
    pub(super) measure_ssimulacra2: bool,
    pub(super) cache: Option<Arc<crate::heic::ScoreCache>>,
    pub(super) submitted_s2: u32,
    pub(super) completed_s2: u32,
}

pub(super) struct S2Job {
    pub(super) gop: u32,
    pub(super) poc: u8,
    pub(super) src_y: Vec<u8>,
    pub(super) src_cb: Vec<u8>,
    pub(super) src_cr: Vec<u8>,
    pub(super) rec_y: Vec<u8>,
    pub(super) rec_cb: Vec<u8>,
    pub(super) rec_cr: Vec<u8>,
    pub(super) w: usize,
    pub(super) h: usize,
}

pub(super) struct QualityState {
    pub(super) acc: Mutex<QualityAccumulator>,
    pub(super) s2_done_cv: Condvar,
    pub(super) cancelled: AtomicBool,
}

pub(super) struct S2Worker {
    pub(super) tx: Option<std::sync::mpsc::SyncSender<S2Job>>,
    pub(super) handle: Option<std::thread::JoinHandle<()>>,
}

/// Bounded asynchronous SSIMULACRA2 tracker (`sync_channel(1)`, single background thread).
/// Overlaps expensive perceptual scoring with subsequent encoding while strictly capping
/// in-flight frame buffers (<= 2 compact YUV420 frames, ~12 MiB max at 1080p) and
/// preventing concurrent duplicate SSIMULACRA2 working sets on GOP 1.
pub(super) struct QualityTracker {
    pub(super) state: Arc<QualityState>,
    pub(super) worker: Mutex<Option<S2Worker>>,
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

pub(super) fn copy_plane_compact(src: &[u8], w: usize, h: usize, stride: usize) -> Vec<u8> {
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
    pub(super) fn new(measure_ssimulacra2: bool, cache: Option<Arc<crate::heic::ScoreCache>>) -> Self {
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

    pub(super) fn next_gop(&self) -> u32 {
        let mut guard = self.state.acc.lock().unwrap();
        // No more frames can arrive for the previous GOP. If an async
        // sample is still pending, leave its entry for the next barrier.
        guard.fold_completed();
        guard.gop += 1;
        guard.gop
    }

    pub(super) fn record_frame(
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

    pub(super) fn summary(&self) -> QualityStats {
        let mut guard = self.state.acc.lock().unwrap();
        while guard.completed_s2 < guard.submitted_s2 {
            guard = self.state.s2_done_cv.wait(guard).unwrap();
        }
        guard.summary()
    }

    pub(super) fn s2_progress(&self) -> (u32, f64) {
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

pub(super) fn plane_sse(src: &[u8], rec: &[u8], pw: usize, ph: usize, pstride: usize) -> u64 {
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

pub(super) fn measure_frame_psnr_ssim(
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
pub(super) fn measure_frame_quality(
    gop: u32,
    poc: u8,
    source: [&[u8]; 3],
    recon: &Reference,
    [w, h]: [usize; 2],
    stride: usize,
    is_idr: bool,
    measure_ssimulacra2: bool,
    cache: Option<&crate::heic::ScoreCache>,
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

pub(super) fn frame_ssimulacra2_yuv420(
    src: [&[u8]; 3],
    rec: [&[u8]; 3],
    w: usize,
    h: usize,
    rec_stride: usize,
    cache: Option<&crate::heic::ScoreCache>,
) -> Option<f64> {
    let src_frame = crate::heic::score::Yuv420Frame {
        planes: src,
        width: w,
        height: h,
        y_stride: w,
        c_stride: w >> 1,
    };
    let rec_frame = crate::heic::score::Yuv420Frame {
        planes: rec,
        width: w,
        height: h,
        y_stride: rec_stride,
        c_stride: rec_stride >> 1,
    };
    if crate::heic::metal::metal_me_mode().uses_ssim2() {
        if let Some(score) = crate::heic::score::score_yuv420_pair_metal(src_frame, rec_frame) {
            return Some(score);
        }
    }
    match cache {
        Some(cache) => cache.score_yuv420(src_frame, rec_frame),
        None => crate::heic::score::score_yuv420_pair(src_frame, rec_frame),
    }
}

impl QualityAccumulator {
    pub(super) fn insert(&mut self, gop: u32, poc: u8, fq: FrameQuality) {
        self.frames.insert((gop, poc), fq);
    }

    pub(super) fn fold_completed(&mut self) {
        if self.completed_s2 == self.submitted_s2 {
            self.totals.extend(self.frames.values());
            self.frames.clear();
        }
    }

    pub(super) fn summary(&self) -> QualityStats {
        let mut totals = self.totals;
        totals.extend(self.frames.values());
        totals.summary()
    }
}

// Never average per-group means. Continuing the sorted display-order sum
// preserves the exact floating-point result across parallel submissions.
#[derive(Clone, Copy, Default)]
pub(super) struct QualityTotals {
    pub(super) sums: QualityStats,
    pub(super) idr_count: u32,
    pub(super) s2_sum: f64,
    pub(super) s2_count: u32,
}

impl QualityTotals {
    pub(super) fn extend<'a>(&mut self, frames: impl Iterator<Item = &'a FrameQuality>) {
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

    pub(super) fn summary(self) -> QualityStats {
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
pub(super) fn block_ssim_moments_8x8(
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

pub(super) fn block_ssim_y(src: &[u8], rec: &[u8], w: usize, h: usize, stride: usize) -> f64 {
    pub(super) const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    pub(super) const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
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
        let cache = crate::heic::ScoreCache::default();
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
