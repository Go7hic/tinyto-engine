use super::*;

/// Shared HEVC headers and picture settings for an 8-bit 4:2:0 video track.
pub struct VideoPictures {
    pub(super) size: [usize; 2],
    pub(super) padded: [usize; 2],
    pub(super) lengths: [usize; 3],
    pub(super) qp: u8,
    pub(super) idr_qp_offset: Option<i8>,
    pub(super) options: AdaptiveOptions,
    pub(super) color: Color,
    pub(super) unconstrained_pps: bool,
    pub(super) configuration: Vec<u8>,
    pub(super) reference: Option<Reference>,
    pub(super) older_anchor: Option<(u8, Reference)>,
    pub(super) older_is_b: bool,
    pub(super) scratch: PictureScratch,
    pub(super) b_scratch: Option<PictureScratch>,
    pub(super) scroll: ScrollReference,
    pub(super) repeat_payload: OnceLock<Bits>,
    pub(super) repeat_wpp_payload: OnceLock<Vec<Vec<u8>>>,
    pub(super) reference_budget: Option<ReferenceBudgetModel>,
    pub(super) quality: Option<Arc<QualityTracker>>,
    pub(super) quality_gop: u32,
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

    pub(crate) fn enable_quality_tracking(&mut self, measure_ssimulacra2: bool, cache: Option<std::sync::Arc<crate::heic::ScoreCache>>) {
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

    pub(super) fn encode_idr_at(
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

    pub(super) fn shared_pair_workers() -> Option<u8> {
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

    pub(super) fn encode_reordered_chain_with_workers(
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

    pub(super) fn encode_group(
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

    pub(super) fn anchor_quantization(&self, group: &ReorderedGroup<'_>, has_older: bool) -> AnchorQuantization {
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

    pub(super) fn encode_b_range(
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

    pub(super) fn encode_repeat_wpp_payload(&self) -> Vec<Vec<u8>> {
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

    pub(super) fn encode_repeat_payload(&self) -> Bits {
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
