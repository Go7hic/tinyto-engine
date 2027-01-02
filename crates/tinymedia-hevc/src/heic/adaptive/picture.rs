use super::*;

#[derive(Clone, Copy)]
pub(super) struct Quantization {
    pub(super) scale: [i32; 3],
    pub(super) lambda: i64,
}

impl Quantization {
    pub(super) fn new(qp: u8, depth: u8, options: EncodeOptions) -> Self {
        let extra = 6 * i32::from(depth - 8);
        let chroma = |offset| {
            let index = (i32::from(qp) + i32::from(offset)).clamp(-extra, 57);
            if index < 0 {
                index + extra
            } else {
                i32::from(chroma_qp(index as u8)) + extra
            }
        };
        let scale = [
            i32::from(qp) + extra,
            chroma(options.chroma_qp_offsets[0]),
            chroma(options.chroma_qp_offsets[1]),
        ]
        .map(|qp| [40, 45, 51, 57, 64, 72][qp as usize % 6] << (qp / 6));
        let lambda = (i64::from(scale[0]).pow(2) / (32 * 64)).max(1);
        Self { scale, lambda }
    }
}

pub(super) struct Plane<'a, T> {
    pub(super) source: &'a [T],
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) stride: usize,
    pub(super) rows: usize,
    pub(super) reconstructed: FrameBuf<i16>,
}

impl<T: Copy + Into<i32>> Plane<'_, T> {
    pub(super) fn original(&self, x: usize, y: usize) -> i32 {
        self.source[y.min(self.height - 1) * self.width + x.min(self.width - 1)].into()
    }

    #[inline(always)]
    pub(super) fn source_block_into<const N: usize>(&self, x: usize, y: usize, out: &mut std::mem::MaybeUninit<[[i32; N]; N]>) {
        let dst = out.as_mut_ptr().cast::<[i32; N]>();
        if x + N <= self.width && y + N <= self.height {
            for dy in 0..N {
                let at = (y + dy) * self.width + x;
                let src = &self.source[at..at + N];
                let row = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { row.add(dx).write(src[dx].into()) };
                }
            }
        } else {
            for dy in 0..N {
                let row = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { row.add(dx).write(self.original(x + dx, y + dy)) };
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn source_block<const N: usize>(&self, x: usize, y: usize) -> [[i32; N]; N] {
        let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        self.source_block_into(x, y, &mut out);
        // SAFETY: source_block_into initialized all N*N elements.
        unsafe { out.assume_init() }
    }

    pub(super) fn references(&self, x: usize, y: usize, side: usize, depth: u8) -> References {
        self.references_with_smoothing(x, y, side, depth, crate::heic::intra::strong_intra_smoothing())
    }

    pub(super) fn references_with_smoothing(
        &self,
        x: usize,
        y: usize,
        side: usize,
        depth: u8,
        strong_smooth: bool,
    ) -> References {
        References::new_with_smoothing(side, depth, strong_smooth, |dx, dy| {
            let x = x.checked_add_signed(dx)?;
            let y = y.checked_add_signed(dy)?;
            if x >= self.stride || y >= self.rows {
                return None;
            }
            let sample = self.reconstructed[y * self.stride + x];
            (sample >= 0).then_some(i32::from(sample))
        })
    }

    pub(super) fn set_block<const N: usize>(&mut self, x: usize, y: usize, block: &[[i32; N]; N]) {
        for (row, pixels) in block.iter().enumerate() {
            let start = (y + row) * self.stride + x;
            for (output, &value) in self.reconstructed[start..start + N].iter_mut().zip(pixels) {
                *output = value as i16;
            }
        }
    }

    pub(super) fn contrast_at_least(&self, x: usize, y: usize, variance: i64, depth: u8) -> bool {
        self.sampled_contrast::<CTU>(x, y) >= variance * (1 << (2 * (depth - 8)))
    }

    pub(super) fn contrast_tiles(&self, x: usize, y: usize, variance: i64, depth: u8) -> u8 {
        let threshold = variance * (1 << (2 * (depth - 8)));
        CHILDREN.into_iter().filter(|&(dx, dy)| {
            self.sampled_contrast::<{CTU / 2}>(x + dx * CTU / 2, y + dy * CTU / 2) >= threshold
        }).count() as u8
    }

    pub(super) fn sampled_contrast<const SIDE: usize>(&self, x: usize, y: usize) -> i64 {
        let points = (SIDE / 4 * SIDE / 4) as i64;
        let mut sum = 0;
        let mut square_sum = 0;
        for dy in (0..SIDE).step_by(4) {
            for dx in (0..SIDE).step_by(4) {
                let sample = i64::from(self.original(x + dx, y + dy));
                sum += sample;
                square_sum += sample * sample;
            }
        }
        (points * square_sum - sum * sum) / (points * points)
    }

    pub(super) fn local_qp(&self, x: usize, y: usize, qp: u8, depth: u8, low_activity_delta: u8,
                texture_qp: Option<(u32,u8)>, release: Option<(&[u8], BActivityRelease)>) -> u8 {
        let mut activity = 0;
        for dy in (0..CTU).step_by(4) {
            for dx in (0..CTU).step_by(4) {
                let value = self.original(x + dx, y + dy);
                activity += value.abs_diff(self.original(x + dx + 2, y + dy));
                activity += value.abs_diff(self.original(x + dx, y + dy + 2));
            }
        }
        let release = release.filter(|(_, policy)| activity <= policy.activity);
        let activity = activity >> (7 + depth - 8);
        if let Some((minimum, delta)) = texture_qp.filter(|(minimum,_)| activity >= *minimum) {
            debug_assert!(minimum >= 3);
            return qp.saturating_add(delta.max(if activity >= 20 { 2 } else { 0 })).min(51);
        }
        match activity {
            0..=2 => {
                let release = release.filter(|(reference, policy)| {
                    if policy.prediction_mse == 0 { return true; }
                    // The last CTU can extend past the visible reference.
                    let left = x + 2;
                    let top = y + 2;
                    let right = (x + CTU).min(self.width);
                    let bottom = (y + CTU).min(self.height).min(reference.len() / self.stride);
                    let count = right.saturating_sub(left).div_ceil(4)
                        * bottom.saturating_sub(top).div_ceil(4);
                    if count == 0 { return false; }
                    let budget = policy.prediction_mse * count as u32;
                    let mut error = 0;
                    for row in (top..bottom).step_by(4) {
                        for col in (left..right).step_by(4) {
                            let predicted = i32::from(reference[row * self.stride + col]);
                            error += predicted.abs_diff(self.original(col, row)).pow(2);
                        }
                        if error > budget {
                            return false;
                        }
                    }
                    true
                });
                let delta = release.map_or(low_activity_delta, |(_, policy)| {
                    low_activity_delta.saturating_sub(policy.steps)
                });
                qp.saturating_sub(delta)
            }
            3..=19 => qp,
            _ => (qp + 2).min(51),
        }
    }

    pub(super) fn sao<const PROJECTED: bool>(
        &self, x: usize, y: usize, depth: u8, lambda: i64,
        neighbors: [Option<SampleOffset>; 2], merge_loss: Option<i64>, target: Option<ProjectedLuma<'_>>,
    ) -> (SampleOffset, Option<SaoSource>) {
        let scale = if PROJECTED { 100 } else { 1 };
        let lambda = lambda * scale;
        let merge_loss = merge_loss.map(|n| n * scale);
        let mut bands = [OffsetStats::default(); 32];
        let mut edges = [[OffsetStats::default(); 4]; 4];
        let directions = SAO_DIRECTIONS.map(|(dx, dy)| dx + dy * self.stride as isize);
        // Exclude block boundaries used by the subsequent deblocking pass.
        for row in y + 3..(y + CTU - 3).min(self.height.saturating_sub(1)) {
            for col in x + 3..(x + CTU - 3).min(self.width.saturating_sub(1)) {
                let index = row * self.stride + col;
                let decoded = i32::from(self.reconstructed[index]);
                let mut weight = scale;
                let difference = i64::from(self.original(col, row) - decoded);
                let mut shift = 0;
                if PROJECTED {
                    let target = target.unwrap();
                    let influence = target.guard.usefulness * i64::from(target.bias(col, row));
                    if target.weighted {
                        weight += influence;
                    } else {
                        shift = influence;
                    }
                }
                let error = difference * weight + shift;
                bands[(decoded >> (depth - 5)) as usize].add(error, weight);
                for (edge, distance) in edges.iter_mut().zip(directions) {
                    let sign = |p: usize| (decoded - i32::from(self.reconstructed[p])).signum();
                    let class = sign(index.checked_add_signed(distance).unwrap())
                        + sign(index.checked_add_signed(-distance).unwrap());
                    let bin = match class {
                        -2 => 0,
                        -1 => 1,
                        1 => 2,
                        2 => 3,
                        _ => continue,
                    };
                    edge[bin].add(error, weight);
                }
            }
        }
        let max = (1 << (depth - 5)) - 1;
        let band_offsets = bands.map(|band| band.optimize(-max, max, max, lambda, true));
        let mut choice = SampleOffset::None;
        let mut best = 0;
        for start in 0..32 {
            let entries: [(i8, i64); 4] = std::array::from_fn(|i| band_offsets[(start + i) & 31]);
            let gain = entries.iter().map(|&(_, gain)| gain).sum::<i64>() - lambda * 7;
            if gain > best {
                best = gain;
                choice = SampleOffset::Band(start, entries.map(|(offset, _)| offset));
            }
        }
        for (direction, stats) in edges.iter().enumerate() {
            let entries: [(i8, i64); 4] = std::array::from_fn(|i| {
                let (lo, hi) = if i < 2 { (0, max) } else { (-max, 0) };
                stats[i].optimize(lo, hi, max, lambda, false)
            });
            let gain = entries.iter().map(|&(_, gain)| gain).sum::<i64>() - lambda * 4;
            if gain > best {
                best = gain;
                choice = SampleOffset::Edge(direction, entries.map(|(offset, _)| offset));
            }
        }
        let Some(merge_loss) = merge_loss else { return (choice, None); };
        let [left, above] = neighbors;
        if choice != SampleOffset::None {
            if left == Some(choice) { return (choice, Some(SaoSource::Left)); }
            if above == Some(choice) { return (choice, Some(SaoSource::Above)); }
        }
        if merge_loss == 0 { return (choice, None); }
        let gain = |offset| match offset {
            SampleOffset::None => 0,
            SampleOffset::Band(start, offsets) => offsets.into_iter().enumerate()
                .map(|(i, offset)| bands[(start + i) & 31].gain(offset)).sum(),
            SampleOffset::Edge(direction, offsets) => edges[direction].into_iter().zip(offsets)
                .map(|(stats, offset)| stats.gain(offset)).sum(),
        };
        let mut selected = (choice, None);
        let minimum = (gain(choice) - merge_loss).max(0);
        best -= lambda * (i64::from(left.is_some()) + i64::from(above.is_some()));
        for (candidate, origin) in [(left, SaoSource::Left), (above, SaoSource::Above)] {
            let Some(offset) = candidate else { continue; };
            let improvement = gain(offset);
            let bins = 1 + i64::from(origin == SaoSource::Above && left.is_some());
            let score = improvement - bins * lambda;
            if improvement >= minimum && score > best {
                selected = (offset, Some(origin));
                best = score;
            }
        }
        selected
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct OffsetStats {
    pub(super) count: i64,
    pub(super) error: i64,
}

impl OffsetStats {
    pub(super) fn add(&mut self, error: i64, count: i64) {
        self.count += count;
        self.error += error;
    }

    pub(super) fn gain(self, offset: i8) -> i64 {
        let offset = i64::from(offset);
        2 * self.error * offset - self.count * offset * offset
    }

    pub(super) fn optimize(self, lo: i64, hi: i64, max: i64, lambda: i64, signals_sign: bool) -> (i8, i64) {
        // On either side of zero, the interior rate grows linearly with
        // magnitude. Check the two integers around the quadratic maximum,
        // plus zero and the truncated-unary endpoint.
        let mut best = (0, -lambda);
        if self.count == 0 {
            return best;
        }
        if cfg!(r281_sao_zero_bias) && lambda >= 0 && self.error.unsigned_abs() <= (self.count / 2) as u64 {
            // Even a one-level correction cannot improve distortion. Each
            // nonzero magnitude signals at least the zero magnitude's cost.
            return best;
        }
        for sign in [-1, 1] {
            if (sign < 0 && lo == 0) || (sign > 0 && hi == 0) {
                continue;
            }
            let peak = (2 * self.error * sign - lambda).div_euclid(2 * self.count);
            for magnitude in [peak.clamp(1, max - 1), (peak + 1).clamp(1, max - 1), max] {
                let offset = sign * magnitude;
                let gain = 2 * self.error * offset - self.count * offset * offset;
                let bits = magnitude + i64::from(magnitude < max) + i64::from(signals_sign);
                let score = gain - lambda * bits;
                if (score, -magnitude, -offset)
                    > (best.1, -i64::from(best.0).abs(), -i64::from(best.0))
                {
                    best = (offset as i8, score);
                }
            }
        }
        best
    }
}

// H.265 Table 8-2. An explicit mode equal to the luma mode selects mode 34.
pub(super) fn chroma_mode(luma: u8, explicit: Option<u8>) -> u8 {
    let Some(index) = explicit else {
        return luma;
    };
    let mode = [0, 26, 10, 1][usize::from(index)];
    if mode == luma {
        34
    } else {
        mode
    }
}

pub(super) fn best_intra_chroma(luma: u8, penalty: i64, mut sample: impl FnMut(u8) -> i64) -> Option<u8> {
    [None, Some(0), Some(1), Some(2), Some(3)].into_iter().min_by_key(|&choice| {
        let signaling = i64::from(choice.is_some()) * penalty;
        signaling + sample(chroma_mode(luma, choice))
    }).unwrap()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SaoSource {
    Left,
    Above,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SampleOffset {
    None,
    Band(usize, [i8; 4]),
    Edge(usize, [i8; 4]),
}

pub(super) struct BSearchScratch {
    pub(super) visited: std::cell::RefCell<BProbeVisited>,
    pub(super) same_scores: std::cell::RefCell<SamePictureScores>,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
    pub(super) compound_rows: std::cell::RefCell<b_grid_neon::CompoundRowCache>,
}

impl Default for BSearchScratch {
    fn default() -> Self {
        Self {
            visited: std::cell::RefCell::new(BProbeVisited::default()),
            same_scores: std::cell::RefCell::new(SamePictureScores::default()),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
            compound_rows: std::cell::RefCell::new(b_grid_neon::CompoundRowCache::new()),
        }
    }
}

pub(super) struct Picture<'a, T> {
    pub(super) inter_reconstructions: InterReconstructions,
    pub(super) b_search_scratch: BSearchScratch,
    pub(super) coding_side: usize,
    pub(super) planes: [Plane<'a, T>; 3],
    pub(super) modes: FrameBuf<[u8; 4]>,
    pub(super) depths: FrameBuf<u8>,
    pub(super) depth: u8,
    pub(super) b_seed: [BRegionSeed;2],
    pub(super) b_coarse: Option<&'a CoarseBField>,
    pub(super) p_seeds: [BRegionSeed; 2],
    pub(super) p_coarse: Option<&'a CoarseBField>,
    pub(super) p_camera: [Option<CameraMotion>; 2],
    #[cfg(r332_b_camera)]
    pub(super) b_camera: [Option<CameraMotion>; 2],
    pub(super) motion_flow: [Option<&'a MotionFlowField>; 2],
    pub(super) extra_motion_flow: [Option<&'a MotionFlowField>; 2],
    pub(super) flow_finalist: Option<FlowFinalist>,
    pub(super) p_intra_modes: Option<(usize, i64)>,
    pub(super) key_layout: Option<KeyLayout>,
    pub(super) key_transform: Option<KeyTransformSearch>,
    pub(super) intra_transform_depth: u8,
    pub(super) intra_chroma_fit: Option<IntraChromaFit>,
    pub(super) options: AdaptiveOptions,
    pub(super) copies: Option<&'a [BlockCopies]>,
    pub(super) shift: i8,
    pub(super) split_scroll_edge: bool,
    pub(super) allow_edge_search: bool,
    pub(super) frame_motion: Option<FrameMotion<'a>>,
    pub(super) boundary_motion: BoundaryMotion,
    pub(super) use_inter_neighbours: bool,
    pub(super) bidirectional: bool,
    pub(super) bi_distance: Option<[[i32; 2]; 2]>,
    pub(super) b_weight:i32,
    #[cfg(r356_single_reference)]
    pub(super) existing_single_reference_price: Option<i64>,
    #[cfg(r345_b_skip_pool)]
    pub(super) b_skip_policy: BSkipPolicy,
    #[cfg(r346_b_merge_dc)]
    pub(super) dc_merge: Option<DcMergePolicy>,
    #[cfg(r386_merge_rate)]
    pub(super) merge_rate: Option<MergeRateFit>,
    #[cfg(r386_merge_rate)]
    pub(super) prefer_b_inter: Option<GuardedBInter>,
    pub(super) skip_distortion: Option<SkipDistortion>,
    pub(super) skip_error_budget: [i64; 3],
    pub(super) b_skip_chroma_caps: Option<[i64; 2]>,
    pub(super) b_skip_cb_first: bool,
    pub(super) refine_intra: bool,
    pub(super) refine_shared: bool,
    pub(super) neutral_chroma: bool,
    pub(super) reference: Option<&'a Reference>,
    pub(super) older_reference: Option<&'a Reference>,
    pub(super) bi:Option<[&'a Reference;2]>,
    pub(super) extra_b: [Option<&'a Reference>; 2],
    pub(super) b_spatial: FrameBuf<Option<BMotion>>,
    pub(super) b_retry: Option<&'a BRetrySearch>,
    pub(super) p_merge_count: usize,
    pub(super) b_merge_count: usize,
    pub(super) p_spatial: FrameBuf<Option<[PastMotion; 2]>>,
    pub(super) p_distances: [i32; 2],
    pub(super) qp_groups: Option<QpGroups<Quantization>>,
    pub(super) qp_group_refits: u16,
    pub(super) p_transform_probe: Option<PTransformProbe>,
    pub(super) p_motion_hints: Option<&'static PartitionReplayFrame>,
    pub(super) b_replay: Option<BReplayPicture>,
    pub(super) b_gradient: Option<BGradientMotion>,
    #[cfg(r323_b_local_mean)]
    pub(super) b_local_mean: Option<LocalBMeanSearch>,
    pub(super) b_temporal: Option<BTemporalSeed>,
    pub(super) colocated_motion: Option<ColocatedMotion<'a>>,
    pub(super) search: ReferenceSearch,
    pub(super) min_cu16: bool,
    pub(super) rskip: Option<RskipPolicy>,
    pub(super) gpu_motion: Option<&'a crate::heic::metal::GpuMotionField>,
    pub(super) save_pool: Vec<[Vec<i16>; 3]>,
}

impl<'a, T: Copy> Picture<'a, T> {
    /// Create a worker-private `Picture` view sharing row-disjoint frame buffers for parallel WPP.
    ///
    /// # Safety
    /// The owning `Picture` must outlive all views, and concurrent workers must synchronize
    /// row-disjoint writes and upper-row reads via `WppSync`.
    pub(super) unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            inter_reconstructions: InterReconstructions::default(),
            b_search_scratch: BSearchScratch::default(),
            coding_side: self.coding_side,
            planes: std::array::from_fn(|i| Plane {
                source: self.planes[i].source,
                width: self.planes[i].width,
                height: self.planes[i].height,
                stride: self.planes[i].stride,
                rows: self.planes[i].rows,
                reconstructed: unsafe { self.planes[i].reconstructed.borrow_shared() },
            }),
            modes: unsafe { self.modes.borrow_shared() },
            depths: unsafe { self.depths.borrow_shared() },
            depth: self.depth,
            b_seed: self.b_seed,
            b_coarse: self.b_coarse,
            p_seeds: self.p_seeds,
            p_coarse: self.p_coarse,
            p_camera: self.p_camera,
            #[cfg(r332_b_camera)]
            b_camera: self.b_camera,
            motion_flow: self.motion_flow,
            extra_motion_flow: self.extra_motion_flow,
            flow_finalist: self.flow_finalist,
            p_intra_modes: self.p_intra_modes,
            key_layout: self.key_layout,
            key_transform: self.key_transform,
            intra_transform_depth: self.intra_transform_depth,
            intra_chroma_fit: self.intra_chroma_fit,
            options: self.options,
            copies: self.copies,
            shift: self.shift,
            split_scroll_edge: self.split_scroll_edge,
            allow_edge_search: self.allow_edge_search,
            frame_motion: self.frame_motion,
            boundary_motion: self.boundary_motion,
            use_inter_neighbours: self.use_inter_neighbours,
            bidirectional: self.bidirectional,
            bi_distance: self.bi_distance,
            b_weight: self.b_weight,
            #[cfg(r356_single_reference)]
            existing_single_reference_price: self.existing_single_reference_price,
            #[cfg(r345_b_skip_pool)]
            b_skip_policy: self.b_skip_policy,
            #[cfg(r346_b_merge_dc)]
            dc_merge: self.dc_merge,
            #[cfg(r386_merge_rate)]
            merge_rate: self.merge_rate,
            #[cfg(r386_merge_rate)]
            prefer_b_inter: self.prefer_b_inter,
            skip_distortion: self.skip_distortion,
            skip_error_budget: self.skip_error_budget,
            b_skip_chroma_caps: self.b_skip_chroma_caps,
            b_skip_cb_first: self.b_skip_cb_first,
            refine_intra: self.refine_intra,
            refine_shared: self.refine_shared,
            neutral_chroma: self.neutral_chroma,
            reference: self.reference,
            older_reference: self.older_reference,
            bi: self.bi,
            extra_b: self.extra_b,
            b_spatial: unsafe { self.b_spatial.borrow_shared() },
            b_retry: self.b_retry,
            p_merge_count: self.p_merge_count,
            b_merge_count: self.b_merge_count,
            p_spatial: unsafe { self.p_spatial.borrow_shared() },
            p_distances: self.p_distances,
            qp_groups: None,
            qp_group_refits: 0,
            p_transform_probe: None,
            p_motion_hints: self.p_motion_hints,
            b_replay: None,
            b_gradient: self.b_gradient,
            #[cfg(r323_b_local_mean)]
            b_local_mean: self.b_local_mean,
            b_temporal: self.b_temporal,
            colocated_motion: self.colocated_motion,
            search: self.search,
            min_cu16: self.min_cu16,
            rskip: self.rskip,
            gpu_motion: self.gpu_motion,
            save_pool: Vec::new(),
        }
    }
}

pub(super) struct WppRefSink {
    pub(super) planes: [FrameBuf<u8>; 3],
    pub(super) known: FrameBuf<u16>,
    pub(super) b_motion_history: FrameBuf<Option<BMotion>>,
}

impl WppRefSink {
    pub(super) unsafe fn borrow_from(reference: &mut Reference) -> Self {
        let [p0, p1, p2] = &mut reference.planes;
        Self {
            planes: [
                unsafe { FrameBuf::borrow_vec(p0) },
                unsafe { FrameBuf::borrow_vec(p1) },
                unsafe { FrameBuf::borrow_vec(p2) },
            ],
            known: unsafe { FrameBuf::borrow_vec(&mut reference.known) },
            b_motion_history: unsafe { FrameBuf::borrow_vec(&mut reference.b_motion_history) },
        }
    }

    pub(super) unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            planes: std::array::from_fn(|i| unsafe { self.planes[i].borrow_shared() }),
            known: unsafe { self.known.borrow_shared() },
            b_motion_history: unsafe { self.b_motion_history.borrow_shared() },
        }
    }

    pub(super) fn record<T>(
        &mut self,
        picture: &Picture<'_, T>,
        tree: &Tree,
        x: usize,
        y: usize,
        side: usize,
    ) {
        if let Tree::Split(children) = tree {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                if let Some(child) = child {
                    self.record(picture, child, x + dx * half, y + dy * half, half);
                }
            }
            return;
        }
        let index = ctu_index(x, y, picture.planes[0].stride);
        let area = if side == WIDE_CTU {
            debug_assert!(matches!(tree, Tree::Temporal(_)));
            for (dx, dy) in CHILDREN {
                let cell = ctu_index(x + dx * CTU, y + dy * CTU, picture.planes[0].stride);
                self.known[cell] = u16::MAX;
            }
            u16::MAX
        } else {
            region_mask(x, y, side)
        };
        if !self.b_motion_history.is_empty() {
            if let Tree::Temporal(unit) = tree {
                if !unit.partition.as_ref().is_some_and(|p| p.motion_partition) {
                    let stride = picture.planes[0].stride / MIN_CU;
                    for row in y / MIN_CU..(y + side) / MIN_CU {
                        let start = row * stride + x / MIN_CU;
                        self.b_motion_history[start..start + side / MIN_CU].fill(Some(unit.b_motion()));
                    }
                }
            }
        }
        let known = match tree {
            Tree::Leaf(_) => area,
            Tree::Temporal(_) => area,
            Tree::Copy(0) => picture.reference.map_or(0, |old| old.known[index] & area),
            Tree::Copy(dy) if picture.search == ReferenceSearch::TrackedScroll => {
                debug_assert_eq!(dy % 2, 0);
                let luma = &picture.planes[0];
                picture.reference.map_or(0, |old| {
                    old.shifted_mask(x, y, side, *dy, [luma.stride, luma.rows])
                })
            }
            _ => 0,
        };
        if known == 0 {
            return;
        }
        self.known[index] |= known;
        let channels = if picture.neutral_chroma { 1 } else { 3 };
        for (component, next) in self.planes[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &picture.planes[component];
            let copy_y = match tree {
                Tree::Copy(dy) => y.checked_add_signed(isize::from(*dy) >> shift).unwrap(),
                _ => y,
            };
            for row in 0..side {
                let at = (y + row) * plane.stride + x;
                let to = &mut next[at..at + side];
                match tree {
                    Tree::Leaf(_) => {
                        for (dest, &sample) in
                            to.iter_mut().zip(&plane.reconstructed[at..at + side])
                        {
                            debug_assert!((0..=255).contains(&sample));
                            *dest = sample as u8;
                        }
                    }
                    Tree::Copy(_) => {
                        let from = (copy_y + row) * plane.stride + x;
                        to.copy_from_slice(
                            &picture.reference.unwrap().planes[component][from..from + side],
                        );
                    }
                    Tree::Temporal(unit) => {
                        to.copy_from_slice(&unit.samples[component][row * side..(row + 1) * side])
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) enum Tree {
    Leaf(Box<CodingUnit>),
    Copy(i8),
    Temporal(Box<TemporalUnit>),
    Split([Option<Box<Tree>>; 4]),
}

#[derive(Clone, Copy)]
pub(super) enum TemporalPrediction {
    CoLocated,
    Filtered(Interpolation),
    ExtendedVertical(i8),
    ExtendedInteger([i16; 2]),
}

pub(super) fn reference_row(y: usize, shift: i8, rows: usize) -> usize {
    y.saturating_add_signed(isize::from(shift)).min(rows - 1)
}

#[derive(Clone)]
pub(super) struct TemporalPartition {
    pub(super) luma: [Block; 4],
    pub(super) vectors: [Vector; 2],
    pub(super) motion_partition: bool,
}

#[derive(Clone)]
pub(super) struct TemporalUnit {
    pub(super) vector: Vector,
    pub(super) older: bool,
    pub(super) future: Vector,
    pub(super) lists: u8,
    pub(super) b_indices: [u8; 2],
    pub(super) b_rectangles: Option<Box<BRectangles>>,
    pub(super) blocks: [Block; 3],
    pub(super) partition: Option<Box<TemporalPartition>>,
    pub(super) transform: Option<Box<TransformTree>>,
    pub(super) samples: [Vec<u8>; 3],
    pub(super) errors: [i64; 3],
    pub(super) cost: i64,
}

impl TemporalUnit {
    pub(super) fn b_motion(&self) -> BMotion {
        BMotion { lists: self.lists, indices: self.b_indices, vectors: [self.vector, self.future] }
    }

    pub(super) fn coded(&self) -> bool {
        self.partition.is_some() || self.transform.is_some() || self.blocks.iter().any(Block::coded)
    }

    pub(super) fn consider_split_luma(
        &mut self,
        parts: [SolvedBlock<4>; 4],
        vectors: [Vector; 2],
        syntax_cost: i64,
        unsplit_cost: i64,
    ) {
        let cost = syntax_cost + parts.iter().map(|part| part.cost).sum::<i64>();
        let error = parts.iter().map(|part| part.distortion).sum::<i64>();
        if cost >= unsplit_cost
            || error > self.errors[0]
            || !(parts.iter().any(|part| part.block.coded())
                || self.blocks[1..].iter().any(Block::coded))
        {
            return;
        }
        const HALF: usize = MIN_CU / 2;
        let mut samples = [0; MIN_CU * MIN_CU];
        let mut parts = parts.into_iter();
        let luma = CHILDREN.map(|(dx, dy)| {
            let part = parts.next().unwrap();
            for (row, pixels) in part.reconstructed.into_iter().enumerate() {
                let start = (HALF * dy + row) * MIN_CU + HALF * dx;
                samples[start..start + HALF].copy_from_slice(&pixels.map(|pixel| pixel as u8));
            }
            part.block
        });
        self.partition = Some(Box::new(TemporalPartition { luma, vectors, motion_partition: true }));
        self.blocks[0].coefficients = None;
        self.samples[0].copy_from_slice(&samples);
        self.cost += cost - unsplit_cost;
        self.errors[0] = error;
    }

    pub(super) fn low_error_and_rate(&self, side: usize, q: Quantization) -> bool {
        let luma = (side * side) as i64;
        // Bypass the spatial search only when the measured reconstruction
        // error in every plane is small relative to the quantizer.
        self.cost <= q.lambda * luma / 8
            && self
                .errors
                .into_iter()
                .zip(q.scale)
                .zip([luma, luma / 4, luma / 4])
                .all(|((error, scale), samples)| {
                    error * 1024 * 1024 <= samples * i64::from(scale).pow(2)
                })
    }

    pub(super) fn within_inter_budget(&self, intra: &CodingUnit, side: usize, q: Quantization) -> bool {
        let [y, cb, cr] = std::array::from_fn(|i| self.errors[i] - intra.errors[i]);
        // Both costs are squared reconstruction error plus lambda-weighted
        // syntax. Recover the rate saving before charging for extra error.
        let rate_saving = intra.cost - self.cost + y + cb + cr;
        let penalty = 6 * y.max(0) + 10 * (cb.max(0) + cr.max(0));
        if penalty > rate_saving {
            return false;
        }

        // Chroma has one quarter as many samples. At coarse quantizers
        // limit each chroma plane to eight additional squared levels per sample.
        let area = (side * side) as i64;
        let [qy, qcb, qcr] = q.scale;
        let limits = [qy, qcb.min(1024), qcr.min(1024)].map(|scale| area * i64::from(scale).pow(2));
        y * 65_536 <= limits[0] && cb * 524_288 <= limits[1] && cr * 524_288 <= limits[2]
    }
}

/// Samples whose in-loop reconstruction is known to the encoder.
#[derive(Clone)]
pub(in crate::heic) struct Reference {
    pub(super) planes: [Vec<u8>; 3],
    pub(super) known: Vec<u16>,
    #[cfg(r325_reference_coverage)]
    pub(super) full_coverage: bool,
    #[cfg(r326_luma_cache)]
    pub(super) horizontal_luma: Option<std::sync::Arc<HorizontalLumaCache>>,
    // All known reconstructed chroma samples are 128, including after filters.
    pub(super) neutral_chroma: bool,
    pub(super) p_motion: Vec<Option<[PastMotion; 2]>>,
    pub(super) p_motion_distances: [i32; 2],
    pub(super) b_motion_history: Vec<Option<BMotion>>,
    pub(super) b_motion_distances: [[i32; 2]; 2],
    pub(super) colocated_field: Option<ColocatedField>,
    pub(super) coarse_luma: std::sync::OnceLock<CoarseReferenceLuma>,
    pub(super) source_luma_proxy: Vec<u8>,
}

impl Reference {
    pub(in crate::heic) fn same_group_state(&self, other: &Self) -> bool {
        // The horizontal and coarse caches are derived from these samples.
        #[cfg(r325_reference_coverage)]
        if self.full_coverage != other.full_coverage {
            return false;
        }
        self.neutral_chroma == other.neutral_chroma
            && self.p_motion_distances == other.p_motion_distances
            && self.b_motion_distances == other.b_motion_distances
            && self.known == other.known
            && self.p_motion == other.p_motion
            && self.b_motion_history == other.b_motion_history
            && self.colocated_field == other.colocated_field
            && self.source_luma_proxy == other.source_luma_proxy
            && self.planes == other.planes
    }

    pub(in crate::heic) fn luma(&self) -> &[u8] {
        &self.planes[0]
    }

    pub(in crate::heic) fn planes(&self) -> [&[u8]; 3] {
        self.planes.each_ref().map(Vec::as_slice)
    }

    #[inline]
    pub(super) fn predict_sparse_luma<const N: usize>(
        &self, filter: Interpolation, stride: usize, step: usize,
    ) -> [[i32; N]; N] {
        self.predict_sparse_luma_until(filter, stride, step, |_, _| true).unwrap()
    }

    #[inline]
    pub(super) fn predict_sparse_luma_until<const N: usize>(
        &self, filter: Interpolation, stride: usize, step: usize, accept: impl FnMut(usize, &[i32; N]) -> bool,
    ) -> Option<[[i32; N]; N]> {
        #[cfg(r326_luma_cache)]
        if let Some(cached) = self.horizontal_luma.as_ref().and_then(|cache| cache.get(filter, &self.planes[0], stride, true)) {
            return filter.predict_cached_luma_until(cached, stride, step, accept);
        }
        filter.predict_sparse_internal_until(&self.planes[0], stride, step, accept)
    }

    pub(super) fn colocated_motion(&self, [x, y]: [usize; 2], stride: usize, distance: i32) -> Option<Vector> {
        let cell = self.p_motion.get(y / MIN_CU * (stride / MIN_CU) + x / MIN_CU).copied().flatten()?;
        let motion = cell[usize::from(y % MIN_CU >= MIN_CU / 2)];
        let age = self.p_motion_distances[usize::from(motion.older)];
        (age != 0 && distance != 0).then(|| motion.vector.scale_distance(age, distance))
    }

    #[inline]
    pub(in crate::heic) fn leaf_distortion(&self, source:&[u8], [w,h]:[usize;2], stride:usize) -> [u32;4] {
        let mut score=[0;4];
        let mut offset=0;
        for i in 0..3 {
            let shift=usize::from(i!=0);
            let width=w>>shift;
            let height=h>>shift;
            let stride=stride>>shift;
            let original=&source[offset..offset+width*height];
            offset+=width*height;
            let mut sse=0u64;
            for y in 0..height {
                let a=&original[y*width..(y+1)*width];
                let b=&self.planes[i][y*stride..y*stride+width];
                let row=a.iter().zip(b).map(|(&a,&b)|(i32::from(a)-i32::from(b)).pow(2)).sum::<i32>();
                sse+=row as u64;
            }
            score[i]=(1000*sse/(width*height) as u64) as u32;
        }
        let mut sum=0.0;
        let mut windows=0;
        for y in (0..h.saturating_sub(7)).step_by(6) {
            for x in (0..w.saturating_sub(7)).step_by(6) {
                let (mut p, mut q, mut var_p, mut var_q, mut cross)=(0,0,0,0,0);
                for yy in (y..y+8).step_by(2) {
                    for xx in (x..x+8).step_by(2) {
                        let a=i32::from(source[yy*w+xx]);
                        let b=i32::from(self.planes[0][yy*stride+xx]);
                        p+=a;
                        q+=b;
                        var_p+=a*a;
                        var_q+=b*b;
                        cross+=a*b;
                    }
                }
                let [c1,c2]=[6.5025*256.0, 58.5225*256.0];
                sum+=(2.0*f64::from(p*q)+c1)*(2.0*f64::from(16*cross-p*q)+c2) /
                    ((f64::from(p*p+q*q)+c1)*(f64::from(16*(var_p+var_q)-p*p-q*q)+c2));
                windows+=1;
            }
        }
        score[3]=if windows==0 {0} else {(1_000_000.0*(1.0-sum/f64::from(windows)).max(0.0)) as u32};
        score
    }

    pub(in crate::heic) fn leaf_features(
        [past,future,average]: [&Reference;3], source:&[u8], [w,h]:[usize;2], stride:usize,
    ) -> [u32;18] {
        let mut values=[0;18];
        for i in 0..3 {
            let shift=usize::from(i!=0);
            let width=w>>shift;
            let height=h>>shift;
            let stride=stride>>shift;
            let start=if i==0 {0} else {w*h+(i-1)*width*height};
            let original=&source[start..start+width*height];
            let mut e=0u64;
            let mut sad=0u64;
            let mut histogram=[0;4];
            let mut samples=0;
            for y in (0..height).step_by(16) {
                for x in (0..width).step_by(16) {
                    let mut errors=[0u64;3];
                    let mut error_abs=[0u64;3];
                    let mut n=0;
                    for r in (y..(y+16).min(height)).step_by(2) {
                        for c in (x..(x+16).min(width)).step_by(2) {
                            let sample=i32::from(original[r*width+c]);
                            let refs=[past,future,average];
                            for (k,reference) in refs.iter().enumerate() {
                                let d=sample-i32::from(reference.planes[i][r*stride+c]);
                                errors[k]+=u64::from(d.unsigned_abs()).pow(2);
                                error_abs[k]+=u64::from(d.unsigned_abs());
                            }
                            n+=1;
                        }
                    }
                    let best=errors.into_iter().enumerate().min_by_key(|&(_, v)|v).unwrap().0;
                    e+=errors[best];
                    sad+=error_abs[best];
                    for (pct,t) in histogram.iter_mut().zip([1,4,9,16]) {
                        *pct+=u32::from(errors[best] > n*t);
                    }
                    samples+=n;
                }
            }
            values[6*i]=(1000*e/samples) as u32;
            values[6*i+1]=(1000*sad/samples) as u32;
            values[6*i+2..6*i+6].copy_from_slice(&histogram.map(|a|a*1000/
                (width.div_ceil(16)*height.div_ceil(16)) as u32));
        }
        values
    }

    pub(in crate::heic) fn blend(a: &Self, b: &Self, weight: u8) -> Self {
        let mut out = Self {
            planes: std::array::from_fn(|_| Vec::new()),
            known: Vec::new(),
            #[cfg(r325_reference_coverage)]
            full_coverage: false,
            #[cfg(r326_luma_cache)]
            horizontal_luma: None,
            neutral_chroma: false,
            p_motion: Vec::new(),
            p_motion_distances: [0; 2],
            b_motion_history: Vec::new(),
            b_motion_distances: [[0; 2]; 2],
            colocated_field: None,
            coarse_luma: std::sync::OnceLock::new(),
            source_luma_proxy: Vec::new(),
        };
        out.blend_samples(a, b, weight);
        out
    }

    pub(super) fn blend_samples(&mut self, a: &Self, b: &Self, weight: u8) {
        debug_assert!(a.is_complete() && b.is_complete());
        for (i, output) in self.planes.iter_mut().enumerate() {
            let left = &a.planes[i];
            let right = &b.planes[i];
            debug_assert_eq!(left.len(), right.len());
            output.resize(left.len(), 0);
            let sources = output.iter_mut().zip(left.iter().zip(right));
            if weight == 8 || i != 0 {
                for (out, (&a, &b)) in sources {
                    *out = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
                }
            } else {
                let past = u16::from(weight);
                let future = 16 - past;
                for (out, (&a, &b)) in sources {
                    *out = ((past * u16::from(a) + future * u16::from(b) + 8) >> 4) as u8;
                }
            }
        }
        self.known.clone_from(&a.known);
        #[cfg(r325_reference_coverage)]
        { self.full_coverage = a.full_coverage && b.full_coverage; }
        #[cfg(r326_luma_cache)]
        { self.horizontal_luma = None; }
        self.neutral_chroma = a.neutral_chroma && b.neutral_chroma;
        self.coarse_luma.take();
    }

    pub(in crate::heic) fn select_weight(a: &Self, b: &Self, source: &[u8], [width, height]: [usize; 2], stride: usize) -> u8 {
        // Give the equal-weight predictor the tie. Its slice header
        // can infer the weights with zero offset flags.
        let mut costs = [0u64; 5];
        let weights = [8, 6, 10, 4, 12];
        for row in (2..height).step_by(8) {
            for col in (2..width).step_by(8) {
                let r = row * stride + col;
                let p = u16::from(a.planes[0][r]);
                let f = u16::from(b.planes[0][r]);
                let s = u16::from(source[row * width + col]);
                for (cost, weight) in costs.iter_mut().zip(weights) {
                    let predicted = (weight * p + (16 - weight) * f + 8) >> 4;
                    *cost += u64::from(s.abs_diff(predicted)).pow(2);
                }
            }
        }
        let ordinary = costs[0];
        costs[0] = ordinary * 99 / 100;
        let selected = costs.into_iter().enumerate().min_by_key(|&(_, c)| c).unwrap().0;
        weights[selected] as u8
    }

    pub(super) fn new([width, height]: [usize; 2]) -> Self {
        let size = width * height;
        Self::with_raster(
            [vec![0; size], vec![0; size / 4], vec![0; size / 4]],
            vec![0; width.div_ceil(CTU) * height.div_ceil(CTU)],
        )
    }

    pub(super) fn with_raster(planes: [Vec<u8>; 3], known: Vec<u16>) -> Self {
        Self {
            planes,
            known,
            #[cfg(r325_reference_coverage)]
            full_coverage: false,
            #[cfg(r326_luma_cache)]
            horizontal_luma: None,
            neutral_chroma: false,
            p_motion: Vec::new(),
            p_motion_distances: [0; 2],
            b_motion_history: Vec::new(),
            b_motion_distances: [[0; 2]; 2],
            colocated_field: None,
            coarse_luma: std::sync::OnceLock::new(),
            source_luma_proxy: Vec::new(),
        }
    }

    pub(super) fn contains(&self, [[x, y], [right, bottom]]: [[usize; 2]; 2], width: usize) -> bool {
        #[cfg(r325_reference_coverage)]
        if self.full_coverage {
            debug_assert!(right <= width && bottom <= self.planes[0].len() / width);
            return true;
        }
        for row in (y / MIN_CU * MIN_CU..bottom).step_by(MIN_CU) {
            for col in (x / MIN_CU * MIN_CU..right).step_by(MIN_CU) {
                let bit = 1 << cell_shift(col, row);
                if self.known[ctu_index(col, row, width)] & bit == 0 {
                    return false;
                }
            }
        }
        true
    }

    #[cfg(r325_reference_coverage)]
    pub(super) fn mark_coverage(&mut self, width: usize) {
        let rows = self.planes[0].len() / width;
        // Commit the shortcut only after every padded cell was reconstructed.
        self.full_coverage = false;
        self.full_coverage = self.contains([[0, 0], [width, rows]], width);
    }

    pub(super) fn shifted_mask(
        &self,
        x: usize,
        y: usize,
        side: usize,
        dy: i8,
        [width, height]: [usize; 2],
    ) -> u16 {
        let Some(origin) = y
            .checked_add_signed(isize::from(dy))
            .filter(|&row| row + side <= height)
        else {
            return 0;
        };
        // X is unchanged, so each row stays within one CTU column. A shift
        // that is not divisible by eight needs both of its source rows.
        let columns = width.div_ceil(CTU);
        let col = x / CTU;
        let row_mask = |row| {
            (self.known[row / CTU * columns + col] >> cell_shift(0, row)) & ((1 << CU_PER_CTU) - 1)
        };
        let mut known = 0;
        for row in (0..side).step_by(MIN_CU) {
            let from = origin + row;
            let bits = row_mask(from) & row_mask(from + MIN_CU - 1);
            known |= bits << cell_shift(0, y + row);
        }
        known & region_mask(x, y, side)
    }

    pub fn is_complete(&self) -> bool {
        self.known
            .iter()
            .map(|mask| mask.count_ones() as usize)
            .sum::<usize>()
            == self.planes[0].len() / (MIN_CU * MIN_CU)
    }

    pub(super) fn record<T>(
        &mut self,
        picture: &Picture<'_, T>,
        tree: &Tree,
        x: usize,
        y: usize,
        side: usize,
    ) {
        if let Tree::Split(children) = tree {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                if let Some(child) = child {
                    self.record(picture, child, x + dx * half, y + dy * half, half);
                }
            }
            return;
        }
        let index = ctu_index(x, y, picture.planes[0].stride);
        let area = if side == WIDE_CTU {
            debug_assert!(matches!(tree, Tree::Temporal(_)));
            for (dx, dy) in CHILDREN {
                let cell = ctu_index(x + dx * CTU, y + dy * CTU, picture.planes[0].stride);
                self.known[cell] = u16::MAX;
            }
            u16::MAX
        } else {
            region_mask(x, y, side)
        };
        if !self.b_motion_history.is_empty() {
            if let Tree::Temporal(unit) = tree {
                if !unit.partition.as_ref().is_some_and(|p| p.motion_partition) {
                    let stride = picture.planes[0].stride / MIN_CU;
                    for row in y / MIN_CU..(y + side) / MIN_CU {
                        let start = row * stride + x / MIN_CU;
                        self.b_motion_history[start..start + side / MIN_CU].fill(Some(unit.b_motion()));
                    }
                }
            }
        }
        let known = match tree {
            Tree::Leaf(_) => area,
            Tree::Temporal(_) => area,
            Tree::Copy(0) => picture.reference.map_or(0, |old| old.known[index] & area),
            Tree::Copy(dy) if picture.search == ReferenceSearch::TrackedScroll => {
                debug_assert_eq!(dy % 2, 0);
                let luma = &picture.planes[0];
                picture.reference.map_or(0, |old| {
                    old.shifted_mask(x, y, side, *dy, [luma.stride, luma.rows])
                })
            }
            _ => 0,
        };
        if known == 0 {
            return;
        }
        self.known[index] |= known;
        let channels = if picture.neutral_chroma { 1 } else { 3 };
        for (component, next) in self.planes[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &picture.planes[component];
            let copy_y = match tree {
                Tree::Copy(dy) => y.checked_add_signed(isize::from(*dy) >> shift).unwrap(),
                _ => y,
            };
            for row in 0..side {
                let at = (y + row) * plane.stride + x;
                let to = &mut next[at..at + side];
                match tree {
                    Tree::Leaf(_) => {
                        for (dest, &sample) in
                            to.iter_mut().zip(&plane.reconstructed[at..at + side])
                        {
                            debug_assert!((0..=255).contains(&sample));
                            *dest = sample as u8;
                        }
                    }
                    Tree::Copy(_) => {
                        let from = (copy_y + row) * plane.stride + x;
                        to.copy_from_slice(
                            &picture.reference.unwrap().planes[component][from..from + side],
                        );
                    }
                    Tree::Temporal(unit) => {
                        to.copy_from_slice(&unit.samples[component][row * side..(row + 1) * side])
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    pub(super) fn apply_sao<T>(&mut self, plane: &Plane<'_, T>, x: usize, y: usize, offset: SampleOffset) {
        let stride = plane.stride;
        let right = (x + CTU).min(stride);
        let bottom = (y + CTU).min(plane.rows);
        match offset {
            SampleOffset::None => {}
            SampleOffset::Band(start, offsets) => {
                let mut bands = [0i8; 32];
                for (i, value) in offsets.into_iter().enumerate() {
                    bands[(start + i) % 32] = value;
                }
                for row in y..bottom {
                    for sample in &mut self.planes[0][row * stride + x..row * stride + right] {
                        *sample = sample.saturating_add_signed(bands[usize::from(*sample >> 3)]);
                    }
                }
            }
            SampleOffset::Edge(direction, [low, near_low, near_high, high]) => {
                let (dx, dy) = SAO_DIRECTIONS[direction];
                let offsets = [low, near_low, 0, near_high, high];
                let pad_x = dx.unsigned_abs();
                let pad_y = dy.unsigned_abs();
                let index = ctu_index(x, y, stride);
                for row in y.max(pad_y)..bottom.min(plane.rows - pad_y) {
                    for col in x.max(pad_x)..right.min(stride - pad_x) {
                        let at = row * stride + col;
                        let neighbour = |direction| {
                            let nx = col.wrapping_add_signed(direction * dx);
                            let ny = row.wrapping_add_signed(direction * dy);
                            let at = ny * stride + nx;
                            let sample = plane.reconstructed[at];
                            if sample >= 0 {
                                // Intra samples still hold their pre-SAO values here.
                                Some(sample)
                            } else {
                                // An adjacent CTU may contain copies from an incomplete reference.
                                let known = self.known[ctu_index(nx, ny, stride)];
                                (known & (1 << cell_shift(nx, ny)) != 0)
                                    .then_some(i16::from(self.planes[0][at]))
                            }
                        };
                        if let (Some(a), Some(b)) = (neighbour(-1), neighbour(1)) {
                            let sample = plane.reconstructed[at];
                            let class =
                                ((sample - a).signum() + (sample - b).signum() + 2) as usize;
                            self.planes[0][at] =
                                (sample as u8).saturating_add_signed(offsets[class]);
                        } else {
                            self.known[index] &= !(1 << cell_shift(col, row));
                            #[cfg(r325_reference_coverage)]
                            { self.full_coverage = false; }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, r325_reference_coverage))]
#[test]
fn completed_reference_shortcut_respects_partial_and_recycled_cells() {
    let size = [40, 48];
    let mut reference = Reference::new(size);
    for y in (0..size[1]).step_by(MIN_CU) {
        for x in (0..size[0]).step_by(MIN_CU) {
            reference.known[ctu_index(x, y, size[0])] |= 1 << cell_shift(x, y);
        }
    }
    let index = ctu_index(32, 40, size[0]);
    reference.known[index] &= !(1 << cell_shift(32, 40));
    reference.mark_coverage(size[0]);
    assert!(!reference.full_coverage);
    assert!(!reference.contains([[24, 32], [40, 48]], size[0]));
    reference.known[index] |= 1 << cell_shift(32, 40);
    reference.mark_coverage(size[0]);
    assert!(reference.full_coverage);
    assert!(reference.contains([[24, 32], [40, 48]], size[0]));
    let mut scratch = PictureScratch { spare_reference: Some(reference), ..PictureScratch::default() };
    let reference = scratch.take_reference(size);
    assert!(!reference.full_coverage);
    assert!(!reference.contains([[24, 32], [40, 48]], size[0]));
}
