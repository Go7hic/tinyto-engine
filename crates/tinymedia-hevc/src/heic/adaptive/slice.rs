use super::*;

pub(super) struct PictureSegment<'a> {
    pub(super) address: (usize, u32),
    pub(super) frame_motion: Option<FrameMotion<'a>>,
}

// The slice's coding neighbours remain local. Motion-compensated samples
// come from the corresponding whole reference picture.
#[derive(Clone, Copy)]
pub(super) struct FrameMotion<'a> {
    pub(super) top: usize,
    pub(super) height: usize,
    pub(super) seed_height: Option<usize>,
    pub(super) references: &'a [(&'a Reference, &'a Reference)],
}

pub(in crate::heic) fn encode_picture<T: Copy + Into<i32> + Sync>(
    dimensions: [usize; 2],
    padded: [usize; 2],
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
    mode: SliceMode<'_>,
    scratch: &mut PictureScratch,
) -> Result<EncodedPicture, WriteError> {
    #[cfg(r388_bands)]
    if !(matches!(mode, SliceMode::Still) && options.still_single_slice)
        && let Some(bands) = choose_slice_bands(dimensions, padded, depth, &mode, scratch)
    {
        return encode_slice_bands(dimensions, padded, samples, qp, depth, options, &mode, scratch, bands);
    }
    encode_picture_slice(dimensions, padded, samples, qp, depth, options, mode, scratch, None)
}

pub(super) fn encode_picture_slice<T: Copy + Into<i32> + Sync>(
    [width, height]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
    mode: SliceMode<'_>,
    scratch: &mut PictureScratch,
    segment: Option<PictureSegment<'_>>,
) -> Result<EncodedPicture, WriteError> {
    let coding_side = if depth == 8 && !matches!(mode, SliceMode::Still) { video_coding_side() } else { CTU };
    let capture_order = match &mode {
        SliceMode::Idr { .. } | SliceMode::Still => 0,
        SliceMode::Predicted { poc, .. } => poc.get(),
    };
    let quality_role = match &mode {
        SliceMode::Idr { .. } => 1,
        SliceMode::Predicted { references: ReferenceSet::Between { retained, refs, .. }, .. } =>
            if refs.second_is_past { 2 } else if *retained { 4 } else { 8 },
        SliceMode::Predicted { .. } => 2,
        SliceMode::Still => 0,
    };
    let restrict_leaf_contrast = std::mem::take(&mut scratch.restrict_leaf_contrast);
    let allow_retained_texture_step = std::mem::take(&mut scratch.allow_retained_texture_step);
    let constant_qp = (quality_role != 0).then(|| fixed_picture_qp(capture_order, quality_role)).flatten();
    let qp = if let Some(qp) = constant_qp {
        qp
    } else if !options.adaptive_qp && !matches!(mode, SliceMode::Still) {
        matched_video_qp().unwrap_or(qp)
    } else {
        qp
    };
    let anchor = matches!(&mode, SliceMode::Predicted {
        references: ReferenceSet::Past(_) | ReferenceSet::TwoPast { .. } | ReferenceSet::Pivot { .. }, ..
    });
    let fixed_p_qp = constant_qp.is_some() || anchor && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R236_FIXED_P_QP").as_deref() == Ok("1")
    });
    let compound_refit = match &mode {
        SliceMode::Predicted { references: ReferenceSet::Between { refs, .. }, .. }
            if refs.second_is_past => compound_anchor_refit(refs.distances[0][0]),
        _ => 0,
    };
    let p_transform_poc = match (&mode, p_transform_trace() || p_omission_trace()) {
        (SliceMode::Predicted { poc, .. }, true) if anchor => Some(poc.get()),
        _ => None,
    };
    let anchor_sao = if anchor {
        crate::preset::tuning_var("R109_ANCHOR_SAO").ok().and_then(|s|s.parse::<i64>().ok()).unwrap_or(10).clamp(1,100)
    } else {10};
    let probe = scratch.leaf_probe.take();
    let b_repair_offsets = scratch.b_repair_offsets.take();
    let retained_span = std::mem::take(&mut scratch.retained_span);
    let probe_step = probe.map(|(step, _, _)| step);
    let _phase = EncodePhase::begin(if probe_step.is_some() { "preview" } else { "picture" }, capture_order);
    #[cfg(r331_motion_reuse)]
    let _merge_trace = BMergeTrace::begin(capture_order, probe_step.is_some());
    #[cfg(r345_b_skip_pool)]
    let _skip_trace = BSkipTrace::begin(capture_order, quality_role, probe_step.is_some());
    #[cfg(r346_b_merge_dc)]
    let _dc_merge_trace = DcMergeTrace::begin(capture_order, quality_role, probe_step.is_some());
    let projected_luma = match &mode {
        SliceMode::Predicted { tracking: Some(tracking), .. } if probe_step.is_none() && depth == 8 =>
            tracking.projected_luma,
        _ => None,
    };
    let dependents = match &mode {
        SliceMode::Predicted { tracking: Some(tracking), .. } if probe_step.is_none() && depth == 8 =>
            tracking.dependents,
        _ => None,
    };
    let refit_target = match &mode {
        SliceMode::Predicted { tracking: Some(tracking), .. } if probe_step.is_none() && depth == 8 =>
            tracking.refit_target,
        _ => None,
    };
    let probe_chroma = probe.is_some_and(|(_, chroma, _)| chroma);
    let mut preview = LeafPreview::new(probe.is_some_and(|(_, _, regions)| regions));
    if options.scaled_leaf_preview && probe_step.is_some() && depth == 8 && quality_role == 8 {
        preview.area = AreaPreview::new([width, height]);
    }
    #[cfg(r373_retained_budget)]
    if probe_step.is_some() && depth == 8 {
        preview.filter = PreviewScale::read(width, height, quality_role);
    }
    let mut options = options;
    if !matches!(mode, SliceMode::Still) {
        options.video_scaling = transform::ScalingSet::video();
        options.scaling = options.video_scaling.list(false, false);
    } else if options.video_scaling.enabled() {
        options.scaling = options.video_scaling.list(true, false);
    }
    let video_idr = matches!(mode, SliceMode::Idr { .. });
    let intra_transform_depth = if depth == 8 && !matches!(mode, SliceMode::Still) {
        video_intra_transform_depth()
    } else {
        options.still_intra_depth.clamp(1, 3)
    };
    let explicit_key_quantization = (video_idr && constant_qp.is_none())
        .then(|| key_quantization_map([width, height])).flatten();
    let key_quantization = explicit_key_quantization.as_deref()
        .map(|offsets| QpMap { offsets, adjustment: QpAdjustment::Quantizer })
        .or_else(|| match &mode {
        SliceMode::Idr { key_offsets, .. } if constant_qp.is_none() && options.adaptive_qp => *key_offsets,
        _ => None,
    });
    assert!(key_quantization.is_none() || options.adaptive_qp);
    let idr_scaling = video_idr.then(|| options.video_scaling.key_luma_override()).flatten();
    if let Some(scaling) = idr_scaling {
        options.video_scaling = scaling;
    }
    let idr_chroma = video_idr.then(crate::heic::encode::key_chroma_offsets).flatten();
    if let Some(offsets) = idr_chroma {
        options.picture.chroma_qp_offsets = offsets;
    }
    let key_flat = video_idr && crate::preset::tuning_var_os("R219_KEY_FLAT").is_some();
    let key_shape = video_idr.then(|| KeyShape::read([width, height])).flatten();
    let key_root_fit = (video_idr && depth == 8).then(KeyRootFit::read).flatten();
    let group_policy = if options.adaptive_qp && !fixed_p_qp && !matches!(mode, SliceMode::Still) {
        let parameter_set = match &mode {
            SliceMode::Predicted { references: ReferenceSet::Between { retained, .. }, .. } =>
                b_parameter_set(*retained),
            SliceMode::Predicted { use_inter_neighbours, .. } => u32::from(*use_inter_neighbours),
            _ => 0,
        };
        quantization_groups().filter(|policy| policy.applies(parameter_set))
    } else { None };
    let anchor_span = match &mode {
        SliceMode::Predicted { references: ReferenceSet::Past(distance), .. } => Some(*distance),
        SliceMode::Predicted { references: ReferenceSet::TwoPast { recent, .. }, .. } => Some(*recent),
        SliceMode::Predicted { references: ReferenceSet::Between { refs, .. }, .. } if refs.second_is_past =>
            Some(refs.distances[0][0]),
        _ => None,
    };
    options.residual_rate = if matches!(mode, SliceMode::Still) && options.still_exact_rate {
        Some(ResidualRate {
            qp,
            weight: 100,
            temporal_price: [100; 2],
            predicted: false,
            chroma: false,
            chroma_intra: false,
            chroma_rd: None,
            min_side: 4,
            planes: 3,
            fast: false,
            short_table: true,
            prefix_table: true,
            live_mix: 100,
            chroma_pruning: false,
            group_search: (options.still_trellis_strength > 0).then_some(ResidualGroupPolicy {
                min_side: if options.still_trellis_all_scans { 4 } else { 8 },
                planes: 3,
                strength: options.still_trellis_strength,
            }),
            suffix_rate_percent: 0,
            shrink_rate_percent: 0,
            group_refinement: None,
            low_frequency_trial: None,
            nearest_chroma: false,
            zero: None,
            early_zero: None,
            cache: rate_cache_settings(),
        })
    } else {
        residual_rate(quality_role, qp, capture_order, anchor_span).map(|mut rate| {
            if rate.chroma_rd.is_some() && !chroma_rd_picture_allowed(capture_order) {
                rate.chroma_rd = None;
            }
            rate
        })
    };
    options.intra_residual = (depth == 8 && options.residual_rate.is_some())
        .then(|| IntraResidualPolicy::for_role(quality_role)).flatten();
    options.inverse_search = transform::inverse_search();
    let (refine_intra, refine_shared) = match &mode {
        SliceMode::Idr {
            neutral_chroma: true,
            refinement: KeyframeRefinement::Scroll,
            ..
        } => (true, qp >= 28),
        SliceMode::Idr {
            neutral_chroma: true,
            refinement: KeyframeRefinement::Held,
            ..
        } => (true, false),
        SliceMode::Still if options.still_refine_intra => (true, false),
        _ => (false, false),
    };
    let neutral_chroma = match &mode {
        SliceMode::Still => false,
        SliceMode::Idr { neutral_chroma, .. } => *neutral_chroma,
        SliceMode::Predicted {
            neutral_input,
            tracking,
            ..
        } => {
            *neutral_input
                && tracking
                    .as_ref()
                    .and_then(|state| state.previous)
                    .is_some_and(|reference| reference.neutral_chroma)
                && tracking.as_ref().and_then(|state| state.older)
                    .is_none_or(|reference| reference.neutral_chroma)
                && tracking.as_ref().is_none_or(|state| state.extra_b.iter().flatten()
                    .all(|reference| reference.neutral_chroma))
        }
    };
    let use_inter_neighbours = matches!(
        &mode,
        SliceMode::Predicted {
            use_inter_neighbours: true,
            ..
        }
    );
    let p_distances = match &mode {
        SliceMode::Predicted { references: ReferenceSet::TwoPast { recent, older }, .. } =>
            [i32::from(*recent), i32::from(*older)],
        SliceMode::Predicted { references: ReferenceSet::Past(distance), .. } => [i32::from(*distance), 0],
        SliceMode::Predicted { references: ReferenceSet::Pivot { refs }, .. } => refs.pivot_distances(),
        _ => [0; 2],
    };
    let past_distances = (p_distances[1] != 0).then_some(p_distances);
    let bi_distance = match &mode {
        SliceMode::Predicted { references: ReferenceSet::Between { refs, .. }, .. } =>
            Some(refs.active_distances()),
        _=>None,
    };
    let bidirectional=bi_distance.is_some();
    let b_merge_count = b_merge_limit(quality_role);
    let b_init = bidirectional && b_cabac_initialization(quality_role, capture_order);
    let b_weight=match &mode {
        SliceMode::Predicted {references:ReferenceSet::Between{weight,..},..} => i32::from(*weight),
        _=>8,
    };
    let color_paths = if !neutral_chroma {
        color_intra_options() & if video_idr {1} else if use_inter_neighbours {2} else {0}
    } else {0};
    let refine_intra = refine_intra || color_paths != 0;
    let refine_shared = refine_shared || color_paths != 0 && color_intra_options() & 4 != 0;
    let options = AdaptiveOptions {search_chroma: options.search_chroma || color_paths != 0 && color_intra_options() & 8 != 0, ..options};
    let deblock_inter = use_inter_neighbours && options.picture.deblock
        && (!bidirectional || b_deblock_active());
    let deblock_offsets = if matches!(mode, SliceMode::Still) && options.picture.deblock {
        options.still_deblock_offsets
    } else if deblock_inter || video_idr && options.picture.deblock {
        crate::heic::deblock::filter_offsets(quality_role, capture_order)
    } else {
        [0; 2]
    };
    let allow_edge_search = matches!(
        &mode,
        SliceMode::Predicted {
            allow_edge_search: true,
            ..
        }
    );
    let sao_percent = b_sao_penalty(quality_role);
    let replay_references = if segment.is_none() {
        override_reference_rasters(
            &mode, [width, height], [padded_w, padded_h], quality_role, depth, neutral_chroma,
        )
    } else {
        Default::default()
    };
    let full_sao = if matches!(mode, SliceMode::Still)
        && depth == 8
        && options.sao
        && options.still_full_sao
        && cfg!(r148_record_bins)
    {
        Some(FullSaoPolicy {
            roles: 1,
            scoped: false,
            rates: options.still_sao_rates,
            modes: [3, 3],
            trace: false,
            fast_kernel: true,
            luma_reference: None,
        })
    } else {
        (depth == 8 && options.sao && probe_step.is_none() && (video_idr || use_inter_neighbours))
            .then(|| FullSaoPolicy::for_picture(quality_role, neutral_chroma, capture_order))
            .flatten()
    };
    let filter_refit = full_sao.and_then(|_| LoopFilterRefit::for_picture(quality_role, capture_order));
    let mut filter_headers = Vec::new();
    let mut chroma_sao = if let Some(policy) = full_sao {
        (policy.rates[1] != 0).then_some(policy.rates[1])
    } else if depth == 8 && coding_side == CTU && !neutral_chroma && options.sao && cfg!(r148_record_bins) {
        if video_idr {
            key_chroma_sao_rate()
        } else if quality_role == 2 && deblock_inter && probe_step.is_none() {
            let span = bi_distance.map_or(p_distances[0], |distance| distance[0][0]);
            anchor_chroma_sao_rate(span)
        } else {
            None
        }
    } else {
        None
    };
    let tmvp = TemporalMotionPolicy::get().filter(|policy| policy.roles != 0);
    let colocated_motion = tmvp.filter(|policy| {
        policy.applies(quality_role, capture_order) && use_inter_neighbours
            && bidirectional && depth == 8 && probe_step.is_none()
    }).and_then(|policy| {
        let SliceMode::Predicted { tracking: Some(tracking), .. } = &mode else { return None; };
        let references = tracking.bi?;
        let distances = bi_distance?;
        [policy.preferred, policy.preferred ^ 1].into_iter().find_map(|list| {
            ColocatedMotion::new(references[list].colocated_field.as_ref()?,
                [padded_w, padded_h], coding_side, distances, list, policy.search)
        })
    });
    if let Some(source) = colocated_motion && tmvp.is_some_and(|policy| policy.trace) {
        eprintln!("R270_TMVP\t{capture_order}\t{quality_role}\t{}\t{}", source.list, source.search);
    }
    let wpp_active = !matches!(mode, SliceMode::Still) && wpp_enabled();
    let (header_prefix, kind, copies, shift, sao_luma, split_scroll_edge, tracking) = match mode {
        SliceMode::Still | SliceMode::Idr { .. } => (
            slice_header_prefix(
                qp,
                options.sao,
                video_idr,
                chroma_sao.is_some(),
                if idr_chroma.is_some() || idr_scaling.is_some() { crate::heic::encode::KEY_PPS } else { 0 },
                deblock_offsets,
                segment.as_ref().map(|segment| segment.address),
            ),
            20,
            None,
            0,
            options.sao,
            false,
            None,
        ),
        SliceMode::Predicted {
            poc,
            references,
            copies,
            shift,
            split_scroll_edge,
            tracking,
            ..
        } => {
            let sao_luma = options.sao
                && (sao_role_allowed(quality_role) || full_sao.is_some_and(|policy| policy.scoped))
                && sao_percent != 0
                && !tracking.as_ref().is_some_and(|tracking| {
                    tracking.search == ReferenceSearch::LocalMotion && tracking.previous.is_none()
                })
                && copies.iter().any(|copy| copy.mask() == 0);
            if !sao_luma {
                chroma_sao = None;
            }
            let header = |offsets| {
                let mut bits = predicted_header_prefix(
                    qp,
                    options.sao,
                    [sao_luma, chroma_sao.is_some()],
                    poc,
                    use_inter_neighbours,
                    deblock_inter,
                    references,
                    options.slice_chroma,
                    b_init,
                    b_merge_count,
                    offsets,
                    colocated_motion.map(|source| source.list),
                    segment.as_ref().map(|segment| segment.address),
                );
                if !wpp_active {
                    finish_slice_header(&mut bits, true, None);
                }
                bits
            };
            if let Some(policy) = filter_refit.filter(|_| deblock_inter && sao_luma) {
                for &offsets in &policy.offsets {
                    if offsets != deblock_offsets {
                        filter_headers.push((offsets, header(offsets)));
                    }
                }
            }
            (
                predicted_header_prefix(
                    qp,
                    options.sao,
                    [sao_luma, chroma_sao.is_some()],
                    poc,
                    use_inter_neighbours,
                    deblock_inter,
                    references,
                    options.slice_chroma,
                    b_init,
                    b_merge_count,
                    deblock_offsets,
                    colocated_motion.map(|source| source.list),
                    segment.as_ref().map(|segment| segment.address),
                ),
                u8::from(!bidirectional || matches!(references, ReferenceSet::Between { retained: true, .. })),
                Some(copies),
                shift,
                sao_luma,
                split_scroll_edge,
                tracking,
            )
        }
    };
    let mut slice = if wpp_active {
        Bits::default()
    } else {
        let mut s = header_prefix.clone();
        finish_slice_header(&mut s, !matches!(mode, SliceMode::Still), None);
        s
    };
    let reference = replay_references.reference.as_ref().or_else(|| tracking.as_ref().and_then(|tracking| tracking.previous));
    let older_reference = replay_references.older.as_ref().or_else(|| tracking.as_ref().and_then(|tracking| tracking.older));
    let bi = tracking.as_ref().and_then(|tracking| tracking.bi).map(|pair| {
        std::array::from_fn(|i| replay_references.primary[i].as_ref().unwrap_or(pair[i]))
    });
    let extra_b = tracking.as_ref().map_or([None; 2], |tracking| {
        std::array::from_fn(|i| replay_references.extra[i].as_ref().or(tracking.extra_b[i]))
    });
    let qp_map = tracking.as_ref().and_then(|tracking| tracking.qp_map);
    let dimensions = [padded_w, padded_h];
    let mut reconstructed = (video_idr || tracking.is_some() || full_sao.is_some() || scratch.want_reference)
        .then(|| scratch.take_reference(dimensions));
    if let Some(next) = reconstructed.as_mut().filter(|_| neutral_chroma) {
        // Keep neutral samples readable if a following picture adds color.
        // As with other references, the coverage mask still controls access.
        for plane in &mut next.planes[1..] {
            plane.fill(128);
        }
    }
    let mut edges = (probe_step.is_none()
        && (video_idr || deblock_inter || full_sao.is_some() || scratch.want_reference)
        && options.picture.deblock)
        .then(|| {
            let mut edges = DeblockEdges::new(dimensions, deblock_inter);
            if let Some(distances) = bi_distance {
                edges.set_b_reference_distances(distances);
            }
            edges
        });
    let cells = padded_w / MIN_CU * (padded_h / MIN_CU);
    let b_temporal = (bidirectional && depth == 8 && probe_step.is_none())
        .then(b_temporal_settings).flatten();
    if let (Some(_), Some(next), Some(distances)) = (b_temporal, reconstructed.as_mut(), bi_distance) {
        let low_delay_anchor_history = quality_role == 2 && distances[1][0] > 0
            && crate::heic::video::low_delay_anchor_settings().is_some_and(|policy| policy.history);
        if quality_role == 4 || low_delay_anchor_history {
            reset(&mut next.b_motion_history, cells, None);
            next.b_motion_distances = distances;
        }
    }
    reset(&mut scratch.modes, cells, [1; 4]);
    reset(&mut scratch.depths, cells, 0);
    let channels = if neutral_chroma { 1 } else { 3 };
    let metal_mode = crate::heic::metal::metal_me_mode();
    let gpu_motion = if metal_mode.uses_me()
        && depth == 8
        && std::mem::size_of::<T>() == 1
        && probe_step.is_none()
        && segment.is_none()
        && use_inter_neighbours
    {
        // SAFETY: `depth == 8 && size_of::<T>() == 1` guarantees `samples[0]` is a `&[u8]` slice.
        let src_u8 = unsafe {
            std::slice::from_raw_parts(samples[0].as_ptr().cast::<u8>(), samples[0].len())
        };
        let radius = i32::from(bsearch_options().0).max(48).clamp(48, 64);
        if let Some([ref0, ref1]) = bi {
            crate::heic::metal::estimate_bi(
                src_u8,
                [width, height],
                [padded_w, padded_h],
                &ref0.planes[0],
                &ref1.planes[0],
                b_weight,
                radius,
            )
        } else if let Some(ref0) = reference {
            crate::heic::metal::estimate_uni(
                src_u8,
                [width, height],
                [padded_w, padded_h],
                &ref0.planes[0],
                radius,
            )
        } else {
            None
        }
    } else {
        None
    };
    let BPreviewMotion { b_seed, b_coarse } = scratch
        .preview_motion
        .take()
        .filter(|(saved_poc, _)| *saved_poc == capture_order)
        .map(|(_, motion)| motion)
        .unwrap_or_else(|| {
            BPreviewMotion::estimate(
                samples[0],
                [width, height],
                bi,
                padded_w,
                tracking.as_ref().and_then(|tracking| tracking.coarse_source),
                quality_role,
            )
        });
    let p_seeds = if use_inter_neighbours && !bidirectional && p_regional_search() {
        [reference, older_reference].map(|anchor| anchor.map_or_else(BRegionSeed::default, |r| {
            b_region_seed(samples[0], [width, height], &r.planes[0], padded_w)
        }))
    } else {
        Default::default()
    };
    let p_coarse = (anchor && depth == 8 && use_inter_neighbours && probe_step.is_none())
        .then(p_coarse_search).flatten().map(|settings| {
            CoarseBField::build(samples[0], [width, height], [reference, older_reference], padded_w,
                settings, None, false, false)
        });
    let p_camera = if anchor && depth == 8 && use_inter_neighbours && probe_step.is_none() {
        anchor_camera_motion(samples[0], [width, height], padded_w,
            [reference, older_reference], tracking.as_ref().and_then(|s| s.coarse_source), capture_order)
    } else { [None; 2] };
    #[cfg(r332_b_camera)]
    let b_camera = bi.filter(|_| depth == 8 && probe_step.is_none())
        .map_or([None; 2], |pair| {
            #[cfg(r349_anchor_camera)]
            if quality_role == 2 {
                return crate::heic::video::low_delay_camera_motion(
                    samples[0], [width, height], padded_w, pair,
                    tracking.as_ref().and_then(|fields| fields.coarse_source), capture_order,
                );
            }
            if !matches!(quality_role, 4 | 8) {
                return [None; 2];
            }
            crate::heic::video::bidirectional_camera_motion(
                samples[0], [width, height], padded_w, pair,
                tracking.as_ref().and_then(|fields| fields.coarse_source), capture_order,
            )
        });
    let motion_flow = tracking.as_ref().map_or([None; 2], |fields| fields.motion_flow);
    let extra_motion_flow = tracking.as_ref().map_or([None; 2], |fields| fields.extra_motion_flow);
    let flow_finalist = (motion_flow.iter().chain(&extra_motion_flow).any(Option::is_some))
        .then(flow_finalist).flatten();
    let mut p_spatial = std::mem::take(&mut scratch.p_spatial);
    if anchor && use_inter_neighbours && (past_search().mode != 0 || p_seed_mode() != 0 || b_anchor_seed()) {
        reset(&mut p_spatial, cells, None);
    } else {
        p_spatial.clear();
    }
    if probe_step.is_none() {
        scratch.b_retry.prepare(padded_w, padded_h);
    }
    let b_skip_chroma_caps = bidirectional.then(|| b_skip_chroma_caps(quality_role)).flatten();
    let [p_skip, b_skip, chroma_budget, bias] = skip_error_budgets();
    let luma_budget = if bidirectional { b_skip_luma_budget(quality_role, b_skip) } else { p_skip };
    let mut picture = Picture {
        inter_reconstructions: InterReconstructions::default(),
        b_search_scratch: BSearchScratch::default(),
        coding_side,
        planes: std::array::from_fn(|index| {
            let shift = usize::from(index != 0);
            let mut reconstructed = std::mem::take(&mut scratch.planes[index]);
            if index < channels {
                reset(
                    &mut reconstructed,
                    (padded_w >> shift) * (padded_h >> shift),
                    -1,
                );
            }
            Plane {
                source: samples[index],
                width: width >> shift,
                height: height >> shift,
                stride: padded_w >> shift,
                rows: padded_h >> shift,
                reconstructed: FrameBuf::from_vec(reconstructed),
            }
        }),
        modes: FrameBuf::from_vec(std::mem::take(&mut scratch.modes)),
        depths: FrameBuf::from_vec(std::mem::take(&mut scratch.depths)),
        b_seed,
        b_coarse: b_coarse.as_ref(),
        p_seeds,
        p_coarse: p_coarse.as_ref(),
        p_camera,
        #[cfg(r332_b_camera)]
        b_camera,
        motion_flow,
        extra_motion_flow,
        flow_finalist,
        key_layout: video_idr.then(KeyLayout::read).flatten(),
        key_transform: if depth != 8 {
            None
        } else if video_idr {
            KeyTransformSearch::configured()
        } else if matches!(mode, SliceMode::Still) && options.still_key_transform {
            Some(KeyTransformSearch {
                depth: intra_transform_depth,
                modes: usize::from(options.still_intra_modes).clamp(2, 8),
                minimum_side: 8,
                allowance: if options.still_exact_rate { 0 } else { 500 },
            })
        } else {
            KeyTransformSearch::for_inter_picture(quality_role, capture_order)
        },
        intra_transform_depth,
        p_intra_modes: if video_idr {
            key_intra_modes()
        } else if matches!(mode, SliceMode::Still) && options.still_intra_modes > 2 {
            Some((usize::from(options.still_intra_modes).min(8), 100))
        } else if quality_role == 4 {
            bi_distance.and_then(|refs| {
                retained_intra_modes(refs[0][0].abs() + refs[1][0].abs())
            })
        } else if quality_role == 2 && bidirectional {
            bi_distance.and_then(|refs| {
                compound_intra_modes().filter(|policy| refs[0][0] >= policy.minimum_span)
                    .map(|policy| (policy.limit, policy.slack))
            })
        } else {
            anchor.then(anchor_intra_modes).flatten()
        },
        intra_chroma_fit: (depth == 8 && !neutral_chroma)
            .then(|| IntraChromaFit::for_role(quality_role))
            .flatten(),
        depth,
        options: if use_inter_neighbours {
            let mut trial = residual_trial(anchor || compound_refit & 4 != 0);
            if compound_refit & 12 == 12 {
                trial.guard = trial.guard.min(residual_trial(false).guard);
            }
            let rdoq = options.rdoq && (rdoq_roles() & quality_role != 0);
            AdaptiveOptions { residual_trial: trial, rdoq, ..options }
        } else { options },
        copies,
        shift,
        split_scroll_edge,
        allow_edge_search,
        frame_motion: segment.as_ref().and_then(|segment| segment.frame_motion),
        boundary_motion: if segment.as_ref().is_some_and(|segment| segment.frame_motion.is_none()) {
            BoundaryMotion::default()
        } else if depth == 8 && bidirectional {
            BoundaryMotion::for_picture(quality_role, probe_step.is_some())
        } else if depth == 8 && p_distances[0] > 0 && use_inter_neighbours {
            BoundaryMotion::for_past_picture()
        } else { BoundaryMotion::default() },
        use_inter_neighbours,
        bidirectional,
        bi_distance,
        b_weight,
        #[cfg(r356_single_reference)]
        existing_single_reference_price: existing_single_reference_price(quality_role, capture_order),
        #[cfg(r345_b_skip_pool)]
        b_skip_policy: BSkipPolicy::for_picture(capture_order, quality_role, depth, bi_distance),
        #[cfg(r346_b_merge_dc)]
        dc_merge: DcMergePolicy::for_picture(capture_order, quality_role, depth),
        #[cfg(r386_merge_rate)]
        merge_rate: (depth == 8 && probe_step.is_none() && !neutral_chroma
            && use_inter_neighbours && (bidirectional || p_distances[0] > 0))
            .then(|| MergeRateFit::for_role(quality_role)).flatten(),
        #[cfg(r386_merge_rate)]
        prefer_b_inter: (depth == 8 && bidirectional && probe_step.is_none())
            .then(|| GuardedBInter::for_role(quality_role)).flatten(),
        skip_distortion: SkipDistortion::for_role(quality_role),
        skip_error_budget: [luma_budget, chroma_budget, bias],
        b_skip_chroma_caps,
        b_skip_cb_first: b_skip_chroma_caps.is_some_and(|[cb, cr]| cb < cr && b_skip_cb_first()),
        refine_intra,
        refine_shared,
        neutral_chroma,
        reference,
        older_reference,
        bi,
        extra_b,
        b_spatial: FrameBuf::from_vec(if bidirectional && b_spatial_search() != 0 { vec![None; cells] } else { Vec::new() }),
        b_retry: (quality_role == 8 && probe_step.is_none() && scratch.b_retry.active).then_some(&scratch.b_retry),
        p_merge_count: if anchor && use_inter_neighbours { p_merge_limit() } else { 1 },
        b_merge_count,
        p_spatial: FrameBuf::from_vec(p_spatial),
        p_distances,
        qp_groups: None,
        qp_group_refits: 0,
        p_transform_probe: None,
        p_motion_hints: if cfg!(r304_p_hints) && anchor && depth == 8 && probe_step.is_none() {
            p_motion_hints(capture_order, [width, height])
        } else {
            None
        },
        b_replay: if cfg!(r152_motion_audit) && bidirectional && depth == 8 && probe_step.is_none() {
            BReplayPicture::new(capture_order,[width,height],quality_role)
        } else { None },
        b_gradient: if bidirectional && depth==8 && probe_step.is_none() {
            BGradientMotion::get(quality_role)
        } else { None },
        #[cfg(r323_b_local_mean)]
        b_local_mean: if quality_role == 4 && depth == 8 && probe_step.is_none() {
            LocalBMeanSearch::for_picture(capture_order)
        } else {
            None
        },
        b_temporal: b_temporal.filter(|setting| setting.roles & quality_role != 0),
        colocated_motion,
        search: tracking
            .as_ref()
            .map_or(ReferenceSearch::CoLocated, |tracking| tracking.search),
        min_cu16: use_inter_neighbours && (min_cu16_roles() & quality_role != 0),
        rskip: use_inter_neighbours.then(|| rskip_policy(quality_role)).flatten(),
        gpu_motion: gpu_motion.as_ref(),
        save_pool: std::mem::take(&mut scratch.save_pool),
    };
    let initial_contexts = || {
        let motion = (shift != 0 || reference.is_some())
            .then(|| MotionContexts::new(qp, [padded_w, padded_h], past_distances, b_init)
                .with_coding_side(coding_side));
        Contexts::new(qp, options.picture.hide_signs, copies.is_some(), b_init, motion)
    };
    let mut contexts = initial_contexts();
    let legacy_sao = sao_luma && coding_side == CTU && full_sao.is_none();
    let b_sao = b_sao_rate(quality_role);
    let mut wide_sao = (sao_luma && (coding_side == WIDE_CTU || full_sao.is_some()) && probe_step.is_none()).then(|| {
        let unit = Quantization::new(qp, depth, options.picture).lambda;
        let base = if use_inter_neighbours {
            (unit / (anchor_sao * b_sao)).max(1)
        } else if matches!(mode, SliceMode::Still) {
            (unit * i64::from(options.still_rd_permille) / 1000).max(1)
        } else {
            unit
        };
        WideSaoPicture {
            header_bytes: slice.bytes.len(), syntax: [contexts.sao_merge, contexts.sao_type],
            lambda: if full_sao.is_some() { base } else { (base * wide_sao_rate().unwrap_or(100) / 100).max(1) },
            roots: Vec::with_capacity(padded_w.div_ceil(coding_side) * padded_h.div_ceil(coding_side)),
        }
    });
    let mut late_sao = if wpp_active {
        None
    } else {
        (legacy_sao && depth==8 && use_inter_neighbours && reconstructed.is_some()
            && (!anchor || late_p_sao_span(p_distances[0]))
            && probe_step.is_none()).then(|| late_sao_policy(quality_role)).flatten()
            .or_else(|| chroma_sao.filter(|_| full_sao.is_none()).map(|_| LateSaoPolicy::preserve_luma()))
            .map(|policy| LateSaoPicture {
                header_bytes:slice.bytes.len(),
                syntax:[contexts.sao_merge,contexts.sao_type],
                policy,
                chroma_rate:chroma_sao,
                ctus:Vec::with_capacity(padded_w.div_ceil(CTU)*padded_h.div_ceil(CTU)),
            })
    };
    let inter_coalesce = (!wpp_active && coding_side == CTU && full_sao.is_none() && depth == 8 && use_inter_neighbours && !neutral_chroma
        && group_policy.is_none() && probe_step.is_none() && split_settings().inter_depth() > 0)
        .then(|| InterCoalesce::for_role(quality_role)).flatten();
    let mut coalesced_slice = inter_coalesce.filter(|policy| policy.preserve_analysis)
        .map(|_| slice.clone());
    let mut coalesced_cabac = coalesced_slice.as_mut().map(Cabac::new);
    let mut coalesced_contexts = coalesced_cabac.is_some().then(initial_contexts);
    let mut coalesced_depths = coalesced_cabac.is_some().then(|| FrameBuf::from_vec(vec![0; cells]));
    let mut coalesced_ranges = coalesced_cabac.as_mut().filter(|_| late_sao.is_some()).map(|writer| {
        writer.record_decisions(Vec::new());
        Vec::<[usize; 2]>::with_capacity(padded_w.div_ceil(CTU) * padded_h.div_ceil(CTU))
    });
    let trace_rate = quality_role != 0 && probe_step.is_none() && trace_residual_rates();
    let merge_loss = sao_merge_settings(quality_role).filter(|_| legacy_sao && probe_step.is_none());
    let wpp_cols = padded_w.div_ceil(coding_side);
    let wpp_rows = padded_h.div_ceil(coding_side);
    let mut sao_grid = if merge_loss.is_some() {
        FrameBuf::from_vec(vec![SampleOffset::None; wpp_rows * wpp_cols])
    } else {
        FrameBuf::new()
    };
    let low_activity_delta = match quality_role {
        1 => key_activity_delta(),
        8 => b_leaf_activity_delta(),
        4 => b_low_activity_delta(),
        _ => 2,
    };
    let use_activity_qp = options.adaptive_qp && !key_flat && !fixed_p_qp
        && (!(video_idr || reference.is_some()) || !uniform_video_qp());
    let texture_qp = texture_qp_setting(quality_role);
    let anchor_span = bi_distance.map_or(p_distances[0], |distances| distances[0][0]).unsigned_abs();
    let low_activity_release = if quality_role == 2 {
        anchor_activity_release(anchor_span)
    } else {
        b_activity_release(quality_role)
    };
    let contrast_qp = b_contrast_quantization(quality_role).filter(|_| !fixed_p_qp);
    let tiled_qp = b_tiled_quantization(quality_role).filter(|_| !fixed_p_qp);
    let still_aq_map: Option<(usize, Vec<i8>)> = (matches!(mode, SliceMode::Still)
        && options.adaptive_qp
        && options.still_aq_mode != 0
        && options.still_aq_strength != 0)
        .then(|| {
            compute_still_variance_aq(
                &picture.planes,
                [padded_w, padded_h],
                depth,
                options.still_aq_strength,
                options.still_aq_range,
            )
        });
    let still_rd_permille = if matches!(mode, SliceMode::Still) {
        Some(i64::from(options.still_rd_permille))
    } else {
        None
    };
    let inter_rate = if anchor { p_rate_scale() } else if reference.is_some() { inter_rate_scale() } else { 100 };
    let rate_percent = if quality_role == 2 {
        anchor_picture_rate(capture_order)
            .or_else(|| anchor_rate_override(anchor_span))
            .or_else(|| rd_weight_percent(quality_role))
    } else {
        rd_weight_percent(quality_role)
    }.unwrap_or(inter_rate);
    let texture_quantizer = if depth == 8 && options.adaptive_qp
        && use_inter_neighbours && coding_side == CTU
    {
        match quality_role {
            2 => {
                let opening = constant_qp.is_none()
                    && matches!(&mode, SliceMode::Predicted { references: ReferenceSet::Past(distance), .. }
                        if *distance == capture_order);
                opening.then(opening_anchor_texture_threshold).flatten()
                    .or_else(|| reference_texture_threshold(quality_role))
            }
            4 if allow_retained_texture_step || retained_texture_mse_limit().is_none() => {
                reference_texture_threshold(quality_role)
            }
            8 if constant_qp.is_some() => fixed_leaf_texture_threshold(),
            _ => None,
        }
    } else {
        None
    };
    let contrast_rate = (depth == 8 && use_inter_neighbours && !neutral_chroma
        && !(quality_role == 8 && restrict_leaf_contrast))
        .then(|| ContrastRate::for_role(quality_role)).flatten()
        .map(|policy| policy.policies(&picture.planes[0]));
    #[cfg(r390_luma_contrast)]
    let luma_contrast = (depth == 8 && coding_side == CTU && probe_step.is_none()
        && use_inter_neighbours).then(|| ContrastRate::for_luma_residual(quality_role)).flatten()
        .zip(picture.options.residual_rate)
        .map(|(policy, rate)| (policy.policies(&picture.planes[0]), rate.temporal_price[0]));
    let can_refit = options.adaptive_qp && !fixed_p_qp && use_inter_neighbours
        && group_policy.is_none() && !neutral_chroma;
    let partition_replay = if anchor && probe_step.is_none() { partition_replay(capture_order) } else { None };
    let split_recheck = (depth == 8 && bidirectional && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none() && group_policy.is_none())
        .then(|| SplitRecheck::for_role(quality_role)).flatten();
    let p_plan = (anchor && !bidirectional && depth == 8 && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none() && fixed_p_qp).then(|| past_plan_pair(capture_order)).flatten();
    let exact_tree_rate = (depth == 8 && use_inter_neighbours && group_policy.is_none()
        && !neutral_chroma && probe_step.is_none())
        .then(|| TreeRatePolicy::for_role(quality_role)).flatten();
    let anchor_motion_oracle = if depth == 8 && anchor && probe_step.is_none()
        && (can_refit || constant_qp.is_some() && use_inter_neighbours && !neutral_chroma)
    {
        anchor_motion_oracle(capture_order)
    } else {
        None
    };
    let requantize = if options.adaptive_qp && !fixed_p_qp && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none() {
        inter_requantization(quality_role)
    } else { None };
    let level_refit = if depth == 8 && options.adaptive_qp && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none()
    {
        inter_level_refit(quality_role)
    } else { None };
    let has_quality_budget = depth == 8 && options.adaptive_qp && !fixed_p_qp && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none()
        && PictureQualityBudget::for_role(quality_role, capture_order, [padded_w, padded_h]).is_some();
    let budget_dependents = dependents.filter(|tiles| {
        quality_role == 2 && has_quality_budget && tiles.closing_only()
            && crate::scoped_once!(bool, || crate::preset::tuning_var("R298_ANCHOR_LOOKAHEAD").as_deref() == Ok("1"))
    });
    let reference_levels = if depth == 8 && !neutral_chroma && use_inter_neighbours && probe_step.is_none() {
        refit_target.and_then(|_| ReferenceLevelPolicy::temporal())
            .or_else(|| ReferenceLevelPolicy::get(quality_role))
    } else { None };
    let omission = if options.adaptive_qp && use_inter_neighbours && !neutral_chroma {
        residual_omission_policy(quality_role)
    } else { None };
    let local_exact_motion = if depth == 8 && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none()
    {
        LocalExactMotion::for_picture(quality_role, anchor_span).filter(|_| local_motion_picture_allowed(capture_order))
    } else { None };
    let late_zero_merge = if depth == 8 && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none()
    {
        MergeZeroRefit::for_picture(quality_role, anchor_span).filter(|_| local_motion_picture_allowed(capture_order))
    } else { None };
    let rectangle_refit = if depth == 8 && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none()
    {
        if bidirectional {
            BRectanglePolicy::for_picture(quality_role, capture_order)
                .filter(|policy| policy.residual || group_policy.is_none())
        } else if anchor {
            BRectanglePolicy::for_p(capture_order)
        } else {
            None
        }
    } else { None };
    #[cfg(r291_intra_rectangles)]
    let intra_rectangles = (depth == 8 && quality_role == 2 && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none() && group_policy.is_none())
        .then(|| BRectanglePolicy::for_intra(capture_order, bidirectional)).flatten();
    #[cfg(r357_compound_refit)]
    let late_prediction_refit = (bidirectional && depth == 8 && coding_side == CTU
        && !neutral_chroma && probe_step.is_none() && split_settings().inter_depth() != 0)
        .then(|| CompoundRefit::for_picture(quality_role, capture_order)).flatten();
    let planned_refit = qp_map.is_some_and(|map| map.adjustment == QpAdjustment::Guarded);
    let retained_refit = if can_refit && quality_role == 4 && retained_span > 2 && probe_step.is_none() {
        retained_quantizer_fit(retained_span)
    } else {
        None
    };
    let frame_refit = if can_refit && planned_refit {
        Some(temporal_fit_policy())
    } else if can_refit && (anchor || compound_refit & 1 != 0) {
        p_quantizer_fit()
    } else {
        retained_refit
    };
    let allow_retained_tree = retained_refit.is_some() && !planned_refit && retained_tree_fit();
    let anchor_mode_policy = if quality_role == 2 && (bidirectional || p_distances[0] > 0)
        && depth == 8 && !neutral_chroma && probe_step.is_none()
    {
        anchor_mode_policy(anchor_span, bidirectional)
    } else { None };
    let anchor_guard = anchor_mode_policy.filter(|mode| !mode.intra)
        .and_then(|_| AnchorModeGuard::get());
    let key_can_refit = video_idr && !fixed_p_qp && depth == 8 && options.adaptive_qp
        && !neutral_chroma && group_policy.is_none();
    let intra_fit = if (can_refit || key_can_refit) && probe_step.is_none() {
        intra_quantizer_fit(quality_role, anchor)
    } else {
        None
    };
    let intra_group_search = options.intra_residual.into_iter()
        .chain(intra_fit.and_then(|policy| policy.residual))
        .any(|policy| policy.group_strength.is_some());
    let use_live_rate = trace_rate || intra_group_search || picture.options.residual_rate
        .is_some_and(|rate| rate.live_mix != 0 || rate.group_search.is_some() || rate.chroma_rd.is_some())
        || picture.short_chroma_policy().is_some();
    let make_live_scope = |residuals: [ResidualContexts; 2], range: u16| {
        use_live_rate.then(|| ResidualFrameScope::new(ResidualFrame {
            qp,
            role: quality_role,
            poc: capture_order,
            hide_signs: options.picture.hide_signs,
            trace: trace_rate,
            confidence_mix: residual_confidence_mix(quality_role),
            #[cfg(r358_rate_replay)]
            trace_or_replay: ResidualReplay::for_picture(capture_order, probe_step.is_none()),
            #[cfg(r358_rate_smooth)]
            live_update_percent: residual_context_update(quality_role, probe_step.is_none()),
            snapshot: ResidualSnapshot { contexts: residuals, range },
        }))
    };
    let anchor_transform = if (anchor || compound_refit & 2 != 0)
        && can_refit && depth == 8 && probe_step.is_none()
        && split_settings().inter_depth() != 0
    {
        AnchorTransformRefit::for_picture(capture_order, anchor_span)
    } else {
        None
    };
    let commit_flow = anchor && group_policy.is_none() && picture.flow_finalist.is_some_and(|p| p.commit);
    let p_residual_tree = (anchor && !bidirectional && depth == 8 && group_policy.is_none()
        && !neutral_chroma && probe_step.is_none() && split_settings().inter_depth() >= 2)
        .then(PResidualTreeRefit::configured).flatten();
    let subtransform_omission = (depth == 8 && use_inter_neighbours && !neutral_chroma
        && probe_step.is_none() && split_settings().inter_depth() != 0)
        .then(|| SubtransformOmission::for_picture(quality_role, capture_order)).flatten();
    let intra_transform_rate = (depth == 8 && !neutral_chroma && probe_step.is_none()
        && (matches!(quality_role, 1 | 2)
            || cfg!(r370_parent_intra) && matches!(quality_role, 4 | 8) && use_inter_neighbours)
        && picture.intra_transform_depth != 0)
        .then(|| IntraTransformRate::for_picture(quality_role, capture_order)).flatten();
    #[cfg(r370_parent_intra)]
    let parent_intra = (depth == 8 && use_inter_neighbours && coding_side == CTU && !neutral_chroma
        && probe_step.is_none() && picture.intra_transform_depth != 0)
        .then(|| ParentIntraPolicy::for_role(quality_role)).flatten();
    #[cfg(r371_parent_modes)]
    let parent_mode_search = (depth == 8 && use_inter_neighbours && coding_side == CTU && !neutral_chroma
        && probe_step.is_none() && picture.intra_transform_depth != 0)
        .then(|| ParentModeSearch::for_role(quality_role)).flatten();
    #[cfg(r287_intra_luma)]
    let intra_luma_tree = (depth == 8 && !neutral_chroma && probe_step.is_none()
        && matches!(quality_role, 1 | 2 | 4) && picture.intra_transform_depth != 0)
        .then(|| IntraLumaTreeFit::for_picture(quality_role, capture_order)).flatten();
    let preview_grid = probe_step.is_some() && match quality_role {
        4 => retained_preview_grid(),
        8 => disposable_preview_grid(),
        _ => false,
    };
    let wide_b = (coding_side == WIDE_CTU && bidirectional && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none())
        .then(|| WideBPolicy::for_role(quality_role)).flatten();
    let wide_p = (coding_side == WIDE_CTU && anchor && !bidirectional && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none()).then(WideBPolicy::for_p).flatten();
    let wide_residual = (coding_side == WIDE_CTU && depth == 8 && bidirectional && use_inter_neighbours
        && !neutral_chroma && probe_step.is_none() && group_policy.is_none())
        .then(|| WideResidualPolicy::for_role(quality_role)).flatten();
    let omission_reuse = (depth == 8 && quality_role & 14 != 0 && probe_step.is_none())
        .then(|| omission_reuse_map([width, height])).flatten();
    let mapped_omission = (depth == 8 && quality_role & 14 != 0 && probe_step.is_none()
        && options.adaptive_qp && use_inter_neighbours && !neutral_chroma)
        .then(|| mapped_omission_policy(quality_role)).flatten();
    let omission_forecast = mapped_omission.and_then(|_| dependents)
        .filter(|_| crate::preset::tuning_var("R314_VETO_OMISSION").as_deref() == Ok("1"));
    let restrict_early_omission = omission_reuse.is_some_and(|map| map.restrict_early) && quality_role == 2;
    #[cfg(r329_anchor_qp_floor)]
    let anchor_qp_floor = {
        let allows_role = quality_role == 2 || cfg!(r337_reference_qp_floor) && quality_role == 4;
        // A split 64×64 coding tree still uses the 32×32 quantizer map.
        let allows_geometry = coding_side == CTU
            || cfg!(r337_reference_qp_floor) && coding_side == WIDE_CTU;
        if allows_role && allows_geometry && depth == 8 && probe_step.is_none()
            && (use_activity_qp || cfg!(r335_fixed_qp_tiles) && options.adaptive_qp && constant_qp.is_some())
        {
            initial_anchor_qp_floor(capture_order)
        } else {
            0
        }
    };
    #[cfg(r329_anchor_qp_floor)]
    let anchor_qp_tiles = (anchor_qp_floor != 0)
        .then(|| initial_anchor_qp_tiles([width, height])).flatten();
    let early_omission = picture.options.residual_trial.zero_plane;
    let transform_omission = omission_reuse
        .filter(|map| map.restrict_transform && quality_role == 2)
        .zip(picture.options.residual_rate.filter(|rate| rate.zero.is_some()));
    #[cfg(r348_qp_observation)]
    let observation = (coding_side == CTU && probe_step.is_none() && depth == 8
        && group_policy.is_none() && quality_role & 14 != 0).then(QuantizerObservation::config);
    #[cfg(r348_qp_observation)]
    let observe_qp = observation.is_some_and(|config| config.observe[usize::from(capture_order)]);
    struct RowRefitters {
        quality_budget: Option<PictureQualityBudget>,
        transform_refit: Option<TransformRefit>,
        zero_residual: Option<TransformRefit>,
        inter_levels: Option<TransformRefit>,
        chroma_levels: Option<TransformRefit>,
        late_levels: Option<TransformRefit>,
        budgeted_levels: Option<TransformRefit>,
        late_chroma_rd: Option<TransformRefit>,
        late_intra_chroma: Option<IntraChromaRefit>,
        #[cfg(r368_late_intra_luma)]
        late_intra_luma16: Option<LateIntraLuma16>,
        #[cfg(r288_key_chroma)]
        key_chroma_refit: Option<KeyChromaRefit>,
        chroma_directions: Option<ChromaDirectionFit>,
        anchor_guard_used: std::cell::Cell<[i64; 2]>,
        intra_fit_totals: [i64; 4],
        p_residual_tree_totals: [i64; 2],
        committed_flow: [i64; 2],
        reference_level_bits: i64,
        retained_refits: usize,
    }
    let make_refitters = || {
        let [inter_levels, chroma_levels] = [false, true].map(|chroma| {
            if depth == 8 && (options.adaptive_qp || !chroma && quality_role == 2 && compare_levels_at_fixed_qp())
                && !neutral_chroma
                && use_inter_neighbours && probe_step.is_none()
            {
                TransformRefit::for_inter_levels(quality_role, capture_order, padded_w, anchor_span, chroma, false)
            } else { None }
        });
        #[cfg(r293_residual_frontier)]
        let budgeted_levels = if depth == 8 && options.adaptive_qp && !neutral_chroma
            && use_inter_neighbours && probe_step.is_none()
        {
            TransformRefit::for_budgeted_levels(quality_role, capture_order, padded_w)
        } else { None };
        #[cfg(not(r293_residual_frontier))]
        let budgeted_levels = None;
        RowRefitters {
            quality_budget: if depth == 8 && options.adaptive_qp && !fixed_p_qp && use_inter_neighbours
                && !neutral_chroma && probe_step.is_none()
            {
                PictureQualityBudget::for_role(quality_role, capture_order, [padded_w, padded_h])
            } else { None },
            transform_refit: if depth == 8 && bidirectional && options.adaptive_qp
                && !neutral_chroma && use_inter_neighbours && probe_step.is_none()
                && split_settings().inter_depth() > 0
            {
                TransformRefit::new(quality_role, capture_order, padded_w)
            } else { None },
            zero_residual: if depth == 8 && options.adaptive_qp && !neutral_chroma
                && use_inter_neighbours && probe_step.is_none()
            {
                TransformRefit::for_zero_residual(quality_role, capture_order, padded_w)
            } else { None },
            inter_levels,
            chroma_levels,
            late_levels: if depth == 8 && options.adaptive_qp && !neutral_chroma
                && use_inter_neighbours && probe_step.is_none()
            {
                TransformRefit::for_inter_levels(quality_role, capture_order, padded_w, anchor_span, false, true)
            } else { None },
            budgeted_levels,
            late_chroma_rd: if depth == 8 && use_inter_neighbours && !neutral_chroma
                && probe_step.is_none()
            {
                TransformRefit::for_chroma_rd(quality_role, capture_order, padded_w)
            } else { None },
            late_intra_chroma: if depth == 8 && use_inter_neighbours && !neutral_chroma
                && group_policy.is_none() && probe_step.is_none()
            {
                IntraChromaRefit::for_picture(quality_role, capture_order)
            } else { None },
            #[cfg(r368_late_intra_luma)]
            late_intra_luma16: if depth == 8 && use_inter_neighbours && probe_step.is_none()
                && group_policy.is_none()
            {
                LateIntraLuma16::for_role(quality_role)
            } else { None },
            #[cfg(r288_key_chroma)]
            key_chroma_refit: (video_idr && depth == 8 && !neutral_chroma && probe_step.is_none()
                && options.residual_rate.is_some()).then(KeyChromaRefit::configured).flatten(),
            chroma_directions: if depth == 8 && (video_idr || use_inter_neighbours)
                && !neutral_chroma && group_policy.is_none() && probe_step.is_none()
            {
                ChromaDirectionFit::for_picture(quality_role, capture_order)
            } else { None },
            anchor_guard_used: std::cell::Cell::new([0; 2]),
            intra_fit_totals: [0; 4],
            p_residual_tree_totals: [0; 2],
            committed_flow: [0; 2],
            reference_level_bits: 0,
            retained_refits: 0,
        }
    };
    struct RowState<'p, T> {
        picture: Picture<'p, T>,
        contexts: Contexts,
        reconstructed: Option<WppRefSink>,
        edges: Option<DeblockEdges>,
        prev_qp: u8,
        wide_qps: Option<WideQuantizers>,
        reference_offsets: Vec<(usize, usize, SampleOffset)>,
        sao_grid: FrameBuf<SampleOffset>,
        refitters: RowRefitters,
    }
    let encode_ctu = |row: usize,
                      col: usize,
                      state: &mut RowState<'_, T>,
                      cabac: &mut Cabac<'_, false>,
                      wide_sao_roots: &mut Option<&mut Vec<([usize; 2], std::ops::Range<usize>)>>,
                      late_sao: &mut Option<&mut LateSaoPicture>,
                      coalesced: &mut Option<(&mut Contexts, &mut Cabac<'_, false>, &mut FrameBuf<u8>, Option<&mut Vec<[usize; 2]>>)>,
                      preview: &mut LeafPreview,
                      live_rate_scope: Option<&ResidualFrameScope>|
     -> Result<(), WriteError> {
        let RowState {
            picture,
            contexts,
            reconstructed,
            edges,
            prev_qp: prev_qp_slot,
            wide_qps,
            reference_offsets,
            sao_grid,
            refitters: RowRefitters {
                quality_budget,
                transform_refit,
                zero_residual,
                inter_levels,
                chroma_levels,
                late_levels,
                budgeted_levels,
                late_chroma_rd,
                late_intra_chroma,
                #[cfg(r368_late_intra_luma)]
                late_intra_luma16,
                #[cfg(r288_key_chroma)]
                key_chroma_refit,
                chroma_directions,
                anchor_guard_used,
                intra_fit_totals,
                p_residual_tree_totals,
                committed_flow,
                reference_level_bits: reference_level_bits_slot,
                retained_refits: retained_refits_slot,
            },
        } = state;
        let mut prev_qp = *prev_qp_slot;
        let mut reference_level_bits = *reference_level_bits_slot;
        let mut retained_refits = *retained_refits_slot;
        let root = [col * coding_side, row * coding_side];
        let patches = if coding_side == WIDE_CTU { 4 } else { 1 };
        let right = (root[0] + coding_side).min(padded_w);
        let bottom = (root[1] + coding_side).min(padded_h);
        let mut wide_skipped = false;
        for (dx, dy) in CHILDREN.into_iter().take(patches) {
            let [x, y] = [root[0] + dx * CTU, root[1] + dy * CTU];
            if x >= right || y >= bottom {
                continue;
            }
            let patch_last = x + CTU >= right && y + CTU >= bottom;
            let allows_omission = omission_reuse.is_some_and(|map| map.permits(capture_order, [x, y]));
            if restrict_early_omission {
                picture.options.residual_trial.zero_plane = if allows_omission { early_omission } else { 0 };
            }
            if root == [x, y] {
                wide_skipped = false;
                if coding_side == WIDE_CTU && let Some((map, rate)) = transform_omission {
                    let permitted = CHILDREN.iter().all(|&(dx, dy)| {
                        map.permits(capture_order, [x + dx * CTU, y + dy * CTU])
                    });
                    picture.options.residual_rate = Some(ResidualRate {
                        zero: rate.zero.filter(|_| permitted), ..rate
                    });
                }
                if let Some(roots) = wide_sao_roots.as_deref_mut() {
                    let start = cabac.decision_count();
                    roots.push((root, start..start));
                }
                if (wide_b.is_some() || wide_p.is_some() || wide_residual.is_some())
                    && x + WIDE_CTU <= width && y + WIDE_CTU <= height
                    && b_repair_offsets.as_ref().is_none_or(|offsets| CHILDREN.into_iter().all(|(dx, dy)| {
                        offsets[ctu_index(x + dx * CTU, y + dy * CTU, padded_w)] >= 0
                    }))
                    && let Some((unit, target_qp)) = wide_b
                        .and_then(|policy| picture.wide_b_candidate(root, policy, &contexts))
                        .or_else(|| wide_p.and_then(|policy| picture.wide_p_candidate(root, policy, &contexts)))
                        .map(|unit| (unit, prev_qp))
                        .or_else(|| {
                            let policy = wide_residual?;
                            if CHILDREN.into_iter().any(|(dx, dy)| {
                                let [x, y] = [x + dx * CTU, y + dy * CTU];
                                picture.block_copies(x, y).mask() != 0
                                    || qp_map.is_some_and(|map| map.offsets[ctu_index(x, y, padded_w)] < 0)
                            }) {
                                return None;
                            }
                            let target_qp = if options.adaptive_qp {
                                prev_qp.saturating_add_signed(policy.qp_step).min(51)
                            } else {
                                prev_qp
                            };
                            let mut q = Quantization::new(target_qp, depth, options.picture);
                            q.lambda = (q.lambda * rate_percent / 100).max(1);
                            if let Some(scope) = &live_rate_scope {
                                scope.begin_ctu(&contexts.residuals, cabac.range(), [x,y]);
                            }
                            let delta = options.adaptive_qp
                                .then_some(i32::from(target_qp) - i32::from(prev_qp));
                            picture.wide_residual_candidate(root, policy, q, &contexts, cabac.range(), delta, capture_order)
                                .map(|unit| (unit, target_qp))
                        })
                {
                    let motion = unit.b_motion();
                    if !unit.coded() && wide_b.is_some_and(|policy| policy.trace) {
                        eprintln!("R250_WIDE_B\t{capture_order}\t{x}\t{y}\t{:?}", unit.errors);
                    }
                    if !unit.coded() && wide_p.is_some_and(|policy| policy.trace) {
                        eprintln!("R272_WIDE_P\t{capture_order}\t{x}\t{y}\t{:?}", unit.errors);
                    }
                    picture.write_inter_neighbours(root, WIDE_CTU, Some(&unit));
                    picture.mark(x, y, WIDE_CTU, [1; 4], 0);
                    if !picture.b_spatial.is_empty() {
                        for row in (y..y + WIDE_CTU).step_by(MIN_CU) {
                            let at = picture.index(x, row);
                            picture.b_spatial[at..at + WIDE_CTU / MIN_CU].fill(Some(motion));
                        }
                    }
                    let coded = unit.coded();
                    let mut delta = (coded && options.adaptive_qp)
                        .then_some(i32::from(target_qp) - i32::from(prev_qp));
                    let mut tree = Tree::Temporal(Box::new(unit));
                    if let Some(edges) = edges.as_mut() {
                        let mut current = prev_qp;
                        tree.mark_edges(edges, x, y, WIDE_CTU, &mut current, target_qp, true);
                    }
                    contexts.tree(cabac, picture, x, y, WIDE_CTU, &mut tree, &mut delta);
                    debug_assert!(delta.is_none());
                    if coded && options.adaptive_qp {
                        prev_qp = target_qp;
                    }
                    if let Some(next) = reconstructed.as_mut() {
                        next.record(picture, &tree, x, y, WIDE_CTU);
                    }
                    if let Some(roots) = wide_sao_roots.as_deref_mut() {
                        roots.last_mut().unwrap().1.end = cabac.decision_count();
                    }
                    let last_col = x + WIDE_CTU >= padded_w;
                    let last = last_col && y + WIDE_CTU >= padded_h;
                    cabac.terminate(last);
                    wide_skipped = true;
                }
            }
            if wide_skipped { continue; }
            if let Some((_, rate)) = transform_omission {
                picture.options.residual_rate = Some(ResidualRate {
                    zero: rate.zero.filter(|_| allows_omission), ..rate
                });
            }
            if probe_step.is_some_and(|step| !sample_preview_ctu(
                [x / CTU, y / CTU], [padded_w.div_ceil(CTU), padded_h.div_ceil(CTU)],
                step, capture_order, preview_grid,
            )) {
                continue;
            }
            if coding_side == WIDE_CTU && root == [x, y] && probe_step.is_none() {
                contexts.cu_split(cabac, picture, x, y, WIDE_CTU, true);
                if let Some((other, writer, _, _)) = coalesced.as_mut() {
                    other.cu_split(writer, picture, x, y, WIDE_CTU, true);
                }
            }
            let predicted_qp = wide_qps.as_ref().map_or(prev_qp, |map| map.predict([x, y], prev_qp));
            let repeat_mask = picture.block_copies(x, y).mask();
            let still_aq_16: Option<[u8; 4]> = still_aq_map.as_ref().map(|(aq_cols, deltas)| {
                let bx = x / 16;
                let by = y / 16;
                CHILDREN.map(|(dx, dy)| {
                    let qx = (bx + dx).min(aq_cols.saturating_sub(1));
                    let qy = by + dy;
                    let idx = (qy * *aq_cols + qx).min(deltas.len().saturating_sub(1));
                    qp.saturating_add_signed(deltas[idx]).min(51)
                })
            });
            let local_qp = if let Some(q16) = still_aq_16 {
                let sum: u16 = q16.into_iter().map(u16::from).sum();
                ((sum + 2) / 4).min(51) as u8
            } else if use_activity_qp && repeat_mask != u16::MAX {
                picture.planes[0].local_qp(x, y, qp, depth, low_activity_delta, texture_qp,
                    reference.zip(low_activity_release).map(|(r, policy)| (&r.planes[0][..], policy)))
            } else {
                qp
            };
            let contrast_qp = contrast_qp.filter(|policy| repeat_mask != u16::MAX
                && picture.planes[0].contrast_at_least(x, y, policy.variance, depth));
            let extra_qp = tiled_qp.filter(|policy| repeat_mask != u16::MAX
                && picture.planes[0].contrast_tiles(x, y, policy.variance, depth) >= policy.tiles)
                .map_or(0, |policy| policy.step);
            let contrast_step = contrast_qp.map_or(0, |policy| policy.step);
            let (step, adjustment) = qp_map.filter(|_| use_activity_qp && repeat_mask != u16::MAX)
                .or(key_quantization)
                .map_or((0, QpAdjustment::Quantizer), |map| (map.offsets[ctu_index(x, y, padded_w)], map.adjustment));
            let anchor_step = match adjustment {
                QpAdjustment::BitPrice => 0,
                QpAdjustment::Guarded => step.min(0),
                QpAdjustment::Quantizer => step,
            };
            let repair = b_repair_offsets.as_ref()
                .filter(|_| use_activity_qp && repeat_mask != u16::MAX)
                .map_or(0, |offsets| offsets[ctu_index(x, y, padded_w)]);
            let (price, contrast_shift) = contrast_rate.as_ref()
                .and_then(|rates| rates.get(ctu_index(x, y, padded_w))).copied().unwrap_or((100, 0));
            let contrast_shift = if use_activity_qp && repeat_mask != u16::MAX { contrast_shift } else { 0 };
            let texture_step = u8::from(repeat_mask != u16::MAX
                && texture_quantizer.is_some_and(|minimum| {
                    supports_coarser_texture_ctu(&picture.planes[0], [x, y], minimum)
                }));
            let mut local_qp = local_qp.saturating_add_signed(contrast_shift)
                .saturating_add(contrast_step + extra_qp + texture_step)
                .saturating_add_signed(anchor_step.saturating_add(repair)).min(51);
            #[cfg(r329_anchor_qp_floor)]
            if repeat_mask != u16::MAX
                && anchor_qp_tiles.is_none_or(|map| map.permits(capture_order, [x, y]))
            {
                local_qp = local_qp.max(anchor_qp_floor);
            }
            #[cfg(r348_qp_observation)]
            if let Some(target) = observation.and_then(|config| config.target(capture_order, [x, y])) {
                local_qp = target;
            }
            #[cfg(r348_qp_observation)]
            let incoming_target = local_qp;
            let mut q = Quantization::new(local_qp, depth, options.picture);
            #[cfg(r390_luma_contrast)]
            if let Some((rates, base)) = &luma_contrast {
                let (price, _) = rates[ctu_index(x, y, padded_w)];
                if let Some(rate) = &mut picture.options.residual_rate {
                    rate.temporal_price[0] = ((base * price + 50) / 100).clamp(25, 400);
                }
            }
            let ctu_rate = if adjustment == QpAdjustment::BitPrice {
                rate_percent * (100 + 28 * i64::from(step)).clamp(40, 200) / 100
            } else {
                rate_percent
            };
            let ctu_rate = ctu_rate * price / 100;
            if let Some(permille) = still_rd_permille {
                q.lambda = (q.lambda * permille / 1000).max(1);
            } else {
                q.lambda = (q.lambda * ctu_rate / 100).max(1);
            }
            if let Some(policy) = contrast_qp.filter(|policy| policy.rate_percent != 100) {
                q.lambda = (q.lambda * policy.rate_percent / 100).max(1);
            }
            let mut group_targets = if let Some(q16) = still_aq_16.filter(|_| options.still_aq_mode == 2) {
                Some(QpGroups::Blocks16(q16))
            } else {
                group_policy.map(|policy| {
                    policy.targets(&picture.planes[0],[x,y],quality_role,local_qp,depth)
                })
            };
            picture.qp_groups = group_targets.map(|group| group.map(|target| {
                if target == local_qp { return q; }
                let mut choice = Quantization::new(target,depth,options.picture);
                if let Some(permille) = still_rd_permille {
                    choice.lambda = (choice.lambda * permille / 1000).max(1);
                } else {
                    choice.lambda = (choice.lambda * ctu_rate / 100).max(1);
                }
                if let Some(policy) = contrast_qp.filter(|policy| policy.rate_percent != 100) {
                    choice.lambda = (choice.lambda * policy.rate_percent / 100).max(1);
                }
                choice
            }));
            picture.qp_group_refits=0;
            if let Some(poc) = p_transform_poc {
                picture.p_transform_probe = Some(PTransformProbe { q, qp: local_qp, poc });
            }
            if let Some(scope) = &live_rate_scope {
                scope.begin_ctu(&contexts.residuals, cabac.range(), [x,y]);
            }
            let comparison = anchor_mode_policy.map(|policy| AnchorModeComparison {
                policy, contexts: &contexts, range: cabac.range(),
                delta: options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp)),
                poc: capture_order, guard: anchor_guard, used_chroma: anchor_guard_used,
            });
            let key_geometry = key_shape.as_ref().map(KeyGeometry::Replay)
                .or_else(|| key_root_fit.filter(|_| group_targets.is_none() && !neutral_chroma)
                    .map(KeyGeometry::Whole));
            let mut tree = if let Some(geometry) = key_geometry {
                assert!(group_targets.is_none() && comparison.is_none());
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.choose_key_shape([x, y], q, geometry, &contexts, cabac.range(), delta)
            } else {
                let tree_rate = exact_tree_rate.map(|policy| TreeRateComparison {
                    policy, contexts: &contexts, range: cabac.range(),
                    delta: options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp)),
                    poc: capture_order,
                });
                picture.tree_with_mode_comparison(x, y, CTU, q, None, comparison, tree_rate)
            };
            let local_refit = frame_refit.and_then(|mut policy| {
                if planned_refit {
                    if step <= 0 {
                        return None;
                    }
                    policy.step = step as u8;
                }
                Some(policy)
            });
            if let Some(policy) = local_refit {
                let trial_qp = local_qp.saturating_add(policy.step).min(51);
                let mut trial = Quantization::new(trial_qp, depth, options.picture);
                trial.lambda = (trial.lambda * ctu_rate / 100).max(1);
                if let Some(policy) = contrast_qp.filter(|policy| policy.rate_percent != 100) {
                    trial.lambda = (trial.lambda * policy.rate_percent / 100).max(1);
                }
                let qp_path = [local_qp, trial_qp, predicted_qp];
                if trial_qp != local_qp && (picture.refit_inter_ctu(
                    &mut tree, [x, y], trial, qp_path, &contexts, cabac.range(), policy,
                ) || allow_retained_tree && picture.refit_retained_tree(
                    &mut tree, [x, y], trial, qp_path, &contexts, cabac.range(), policy,
                )) {
                    local_qp = trial_qp;
                    q = trial;
                    retained_refits += usize::from(retained_refit.is_some() && !planned_refit);
                }
            }
            if let Some(policy) = intra_fit {
                let trial_qp = local_qp.saturating_add(policy.step).min(51);
                let mut trial = Quantization::new(trial_qp, depth, options.picture);
                trial.lambda = q.lambda;
                if (trial_qp != local_qp || policy.residual.is_some()) && local_qp <= policy.maximum_qp {
                    if let Some(savings) = picture.refit_anchor_intra(
                        &mut tree, [x, y], trial, [local_qp, trial_qp, predicted_qp],
                        contexts, cabac.range(), policy, intra_fit_totals,
                    ) {
                        local_qp = trial_qp;
                        q = trial;
                        intra_fit_totals[3] += savings;
                    }
                }
            }
            if let Some(policy) = anchor_transform {
                if let Some((chosen_qp, chosen)) = picture.refit_anchor_transform(
                    &mut tree, [x, y], [local_qp, predicted_qp], q, &contexts, cabac.range(), policy,
                ) {
                    local_qp = chosen_qp;
                    q = chosen;
                }
            }
            if let Some(policy) = p_residual_tree {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                if let Some(saved) = picture.refit_p_residual_tree(
                    &mut tree, [x, y], q, &contexts, cabac.range(), delta, policy,
                ) {
                    p_residual_tree_totals[0] += 1;
                    p_residual_tree_totals[1] += saved;
                }
            }
            if commit_flow {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                if let Some(bits) = picture.commit_p_flow(&mut tree, [x,y], q, &contexts,cabac.range(),delta) {
                    committed_flow[0] += 1;
                    committed_flow[1] += bits;
                }
            }
            if let Some(probe) = &mut picture.p_transform_probe {
                probe.q = q;
                probe.qp = local_qp;
            }
            let permitted_omission = mapped_omission.filter(|_| omission_reuse.is_none() || allows_omission);
            if let Some(policy) = permitted_omission.or(omission).filter(|p| step >= p.minimum_forecast_step) {
                let delta = Some(i32::from(local_qp) - i32::from(predicted_qp));
                let policy = ResidualOmissionPolicy {
                    split_transform: group_targets.is_none()
                        && (permitted_omission.is_some() || split_omission_roles() & quality_role != 0),
                    ..policy
                };
                let forecast = omission_forecast.filter(|tiles| permitted_omission.is_some() && tiles.has_checks([x, y]));
                picture.refit_residual_omission(&mut tree, [x, y], q, &contexts, cabac.range(), delta, policy, forecast);
            }
            if let Some(policy) = requantize {
                let trial_qp = local_qp.saturating_add(policy.step).min(51);
                if trial_qp != local_qp {
                    let mut trial = Quantization::new(trial_qp, depth, options.picture);
                    trial.lambda = q.lambda;
                    if picture.requantize_inter_ctu(&mut tree, [x, y], trial, [local_qp, trial_qp, predicted_qp],
                        &contexts, cabac.range(), policy) {
                        local_qp = trial_qp;
                        q = trial;
                    }
                }
            }
            if let Some(fit) = level_refit {
                let delta = Some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_inter_levels(&mut tree, [x, y], q, &contexts, cabac.range(), delta, fit);
            }
            #[cfg(r348_qp_observation)]
            let before_budget = local_qp;
            if let Some(budget) = quality_budget.as_mut() {
                let mut candidate_groups = group_targets
                    .map(|groups| groups.with_guarded_refits(picture.qp_group_refits, local_qp));
                if let Some((chosen_qp, choice)) = picture.exchange_inter_quality(
                    &mut tree, [x, y], [local_qp, predicted_qp], q, contexts, cabac.range(), budget,
                    &mut candidate_groups, budget_dependents.filter(|tiles| tiles.has_checks([x, y])),
                ) {
                    local_qp = chosen_qp;
                    q = choice;
                    group_targets = candidate_groups;
                }
            }
            #[cfg(r348_qp_observation)]
            let after_budget = local_qp;
            for refit in [transform_refit.as_mut(), zero_residual.as_mut(), inter_levels.as_mut(),
                          chroma_levels.as_mut(), late_levels.as_mut(), late_chroma_rd.as_mut(),
                          budgeted_levels.as_mut()].into_iter().flatten() {
                let mut targets = group_targets
                    .map(|groups| groups.with_guarded_refits(picture.qp_group_refits, local_qp));
                picture.refit_inter_transforms(
                    &mut tree, [x, y], &mut local_qp, &mut q, &mut targets, predicted_qp,
                    contexts, cabac.range(), refit, constant_qp.is_none(),
                );
                group_targets = targets;
            }
            if let Some(fit) = late_intra_chroma.as_mut() {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_intra_chroma(&mut tree, [x, y], q, contexts, cabac.range(), delta, fit);
            }
            if let Some(fit) = chroma_directions.as_mut() {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_chroma_directions(&mut tree, [x, y], q, contexts, cabac.range(), delta, fit);
            }
            #[cfg(r288_key_chroma)]
            if let Some(fit) = key_chroma_refit.as_mut().filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_key_chroma(&mut tree, [x, y], q, &contexts, cabac.range(), delta, fit, capture_order);
            }
            if let Some(policy) = local_exact_motion {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_local_exact_motion(&mut tree, [x,y], q, &contexts, cabac.range(), delta, policy, capture_order);
            }
            if let Some(policy) = late_zero_merge {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_zero_merge(&mut tree, [x,y], q, delta, &contexts, cabac.range(), policy, capture_order);
            }
            if let Some(target) = projected_luma.filter(|target| target.guard.mode & 1 != 0) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                let search = ProjectedLumaSearch { target, contexts: &contexts, range: cabac.range(), delta, q };
                picture.refit_projected_luma(&mut tree, [x, y], CTU, &search,
                    group_targets.is_none(), &mut IntraReferenceSamples::default());
            }
            if let Some(policy) = reference_levels.filter(|_| group_targets.is_none()) {
                let search = ReferenceLevelSearch {
                    policy, q, contexts: &contexts, range: cabac.range(), origin: [x, y],
                    delta: options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp)),
                    protected: &IntraReferenceSamples::default(), options,
                    dependents: dependents.filter(|tiles| !tiles.closing_only() && tiles.has_checks([x, y])),
                    target: refit_target.map(|pixels| (pixels, [width,height])),
                };
                picture.refit_reference_tree(&mut tree, [x, y], CTU, &search,
                    &mut IntraReferenceSamples::default(), &mut reference_level_bits, capture_order);
            }
            if let Some(policy) = rectangle_refit {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                let groups = group_targets.map(|targets| {
                    let targets = targets.with_guarded_refits(picture.qp_group_refits, local_qp);
                    RectangleGroupRate { targets, local_qp, last_qp: prev_qp, wide: wide_qps.as_ref() }
                });
                picture.refit_inter_rectangles(&mut tree, [x, y], q, &contexts, cabac.range(), delta, groups, policy, capture_order);
            }
            #[cfg(r291_intra_rectangles)]
            if let Some(policy) = intra_rectangles.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_inter_rectangles(&mut tree, [x, y], q, &contexts, cabac.range(), delta, None, policy, capture_order);
            }
            if let Some(policy) = subtransform_omission {
                // The trial keeps one 32×32 CU. The grouped writer also uses
                // the root QP delta for this CU, including split transforms.
                let delta = (options.adaptive_qp || group_targets.is_some())
                    .then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_subtransform_omission(&mut tree, [x, y], q, &contexts, cabac.range(),
                    delta, policy, capture_order);
            }
            if let Some(policy) = intra_transform_rate.filter(|_| {
                group_targets.is_none() || matches!(tree, Tree::Leaf(_))
            }) {
                let delta = (options.adaptive_qp || group_targets.is_some())
                    .then_some(i32::from(local_qp) - i32::from(predicted_qp));
                let forecast = dependents.filter(|tiles| tiles.closing_only() && tiles.has_checks([x, y]));
                picture.refit_intra_transform_rate(&mut tree, [x, y], q,
                    &contexts, cabac.range(), delta, policy, forecast, capture_order);
            }
            #[cfg(r287_intra_luma)]
            if let Some(policy) = intra_luma_tree.filter(|_| {
                group_targets.is_none() || matches!(tree, Tree::Leaf(_))
            }) {
                let delta = (options.adaptive_qp || group_targets.is_some())
                    .then_some(i32::from(local_qp) - i32::from(predicted_qp));
                let forecast = dependents.filter(|tiles| tiles.closing_only() && tiles.has_checks([x, y]));
                picture.refit_intra_luma_tree(&mut tree, [x, y], q,
                    &contexts, cabac.range(), delta, policy, forecast, capture_order);
            }
            #[cfg(r307_small_luma)]
            if probe_step.is_none() && depth == 8 && group_targets.is_none()
                && let Some(policy) = SmallLumaSplit::read(quality_role, capture_order)
            {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_small_luma(&mut tree, [x, y], q, delta, &contexts, cabac.range(),
                    policy, capture_order);
            }
            if repeat_mask == 0 && group_targets.is_none() && let Some(policy) = split_recheck {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.recheck_split_residual(&mut tree, [x, y], q, &contexts,
                    cabac.range(), delta, policy, capture_order);
            }
            #[cfg(r357_compound_refit)]
            if let Some(policy) = late_prediction_refit.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_compound(&mut tree, [x, y], q, &contexts, cabac.range(), delta,
                    policy, capture_order, dependents.filter(|tiles| tiles.has_checks([x, y])));
            }
            #[cfg(r368_late_intra_luma)]
            if let Some(fit) = late_intra_luma16.as_mut().filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_intra_luma16(&mut tree, [x, y], q, &contexts, cabac.range(), delta, fit);
            }
            #[cfg(r370_parent_intra)]
            if let Some(policy) = parent_intra.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.refit_parent_intra(&mut tree, [x, y], q, &contexts, cabac.range(), delta, policy, capture_order);
            }
            #[cfg(r371_parent_modes)]
            if let Some(policy) = parent_mode_search.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                if let Some((qp, updated_quantization)) = picture.test_parent_modes(
                    &mut tree, [x, y], local_qp, q, &contexts, cabac.range(), delta, policy, capture_order,
                ) {
                    local_qp = qp;
                    q = updated_quantization;
                }
            }
            if probe_step.is_none() && quality_role == 2 && (7..=10).contains(&anchor_span)
                && anchor_pair_audit()
            {
                picture.trace_anchor_residual(&tree, [x, y], CTU, capture_order);
            }
            if probe_step.is_some() {
                let next = reconstructed.as_mut().ok_or(WriteError::Raster)?;
                next.record(picture, &tree, x, y, CTU);
                preview.observe(&picture.planes[0], next.planes[0].as_slice(), x, y);
                if probe_chroma {
                    for component in 1..3 {
                        preview.observe_chroma(component - 1, &picture.planes[component],
                                               next.planes[component].as_slice(), x / 2, y / 2);
                    }
                }
                continue;
            }
            let column = x / CTU;
            let sao_lambda = || {
                let lambda = if use_inter_neighbours {
                    (q.lambda / (anchor_sao * b_sao)).max(1)
                } else {
                    q.lambda
                };
                (lambda * sao_percent / 100).max(1)
            };
            let (offset, merge) = if legacy_sao
                && repeat_mask == 0
                && !late_sao.as_deref().is_some_and(|frame| frame.policy.deferred)
                && (use_inter_neighbours || reference.is_none() || !tree.has_temporal())
            {
                // A complete reference lets us correct inter samples as well.
                // Favor small corrections that can carry forward to later pictures.
                let neighbors = if merge_loss.is_some() {
                    [column.checked_sub(1).map(|left| sao_grid[row * wpp_cols + left]),
                     row.checked_sub(1).map(|above| sao_grid[above * wpp_cols + column])]
                } else {
                    [None; 2]
                };
                let plane = &picture.planes[0];
                let lambda = sao_lambda();
                let baseline = plane.sao::<false>(x, y, depth, lambda, neighbors, merge_loss, None);
                if let Some(target) = projected_luma.filter(|target| target.guard.mode & 2 != 0) {
                    plane.projected_sao([x,y], lambda, neighbors, merge_loss, target, baseline,
                        contexts, cabac.range())
                } else {
                    baseline
                }
            } else {
                (SampleOffset::None, None)
            };
            if legacy_sao {
                contexts.sao(cabac, x, y, offset, depth, merge);
                if chroma_sao.is_some() && merge.is_none() {
                    cabac.bin(&mut contexts.sao_type, false);
                }
                if let Some((other, writer, _, _)) = coalesced.as_mut() {
                    other.sao(writer, x, y, offset, depth, merge);
                    if chroma_sao.is_some() && merge.is_none() {
                        writer.bin(&mut other.sao_type, false);
                    }
                }
                if !sao_grid.is_empty() {
                    sao_grid[row * wpp_cols + column] = offset;
                }
            }
            if let Some(frame) = late_sao.as_deref_mut() {
                frame.ctus.push(LateSaoCtu {
                    records_start:cabac.decision_count(),
                    records_end:0,
                    initial:(offset,merge), lambda:sao_lambda(),
                });
            }
            if let Some(field) = partition_replay.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.trace_inter_partitions(&mut tree, [x, y], q, contexts, cabac.range(), delta, field);
            }
            if let Some(field) = anchor_motion_oracle {
                let delta = Some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.trace_anchor_motion(&mut tree, [x, y], q, contexts, cabac.range(), delta, field);
            }
            if let Some(plans) = p_plan.filter(|_| group_targets.is_none()) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.trace_p_plans([x, y], q, plans, contexts, cabac.range(), delta);
            }
            if let Some(policy) = inter_coalesce.filter(|policy| !policy.preserve_analysis) {
                let delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(predicted_qp));
                picture.coalesce_inter_cu(&mut tree, [x, y], contexts, cabac.range(), delta, capture_order, policy);
            }
            #[cfg(r348_qp_observation)]
            if observe_qp {
                eprintln!("R348_QP\t{capture_order}\t{x}\t{y}\t{qp}\t{incoming_target}\t{before_budget}\t{after_budget}\t{local_qp}");
            }
            let incoming_qp = predicted_qp;
            if let Some(targets) = group_targets {
                let targets = targets.with_guarded_refits(picture.qp_group_refits, local_qp);
                contexts.quantized_ctu(cabac,picture,&mut tree,[x,y],targets,local_qp,&mut prev_qp,edges.as_mut(),wide_qps.as_mut());
            } else {
                let mut delta = options
                    .adaptive_qp
                    .then_some(i32::from(local_qp) - i32::from(predicted_qp));
                if let Some(edges) = edges.as_mut() {
                    let mut filter_qp = predicted_qp;
                    tree.mark_edges(edges, x, y, CTU, &mut filter_qp, local_qp,bidirectional);
                }
                contexts.tree(cabac, picture, x, y, CTU, &mut tree, &mut delta);
                if options.adaptive_qp {
                    prev_qp = if delta.is_none() { local_qp } else { predicted_qp };
                }
                if let Some(map) = wide_qps.as_mut() {
                    let mut cell_qps = [predicted_qp; 16];
                    let mut current = predicted_qp;
                    tree.update_group_qps([x, y], CTU, local_qp, &mut current, &mut cell_qps);
                    debug_assert_eq!(current, prev_qp);
                    map.record([x, y], cell_qps);
                }
            }
            if let Some(next) = reconstructed.as_mut() {
                next.record(picture, &tree, x, y, CTU);
                if !matches!(offset, SampleOffset::None) {
                    reference_offsets.push((x, y, offset));
                }
            }
            if let Some((other, writer, depths, ranges)) = coalesced.as_mut() {
                let start = writer.decision_count();
                let mut delta = options.adaptive_qp.then_some(i32::from(local_qp) - i32::from(incoming_qp));
                picture.copy_ctu_depths([x, y], depths.as_mut_slice());
                std::mem::swap(&mut picture.depths, *depths);
                picture.coalesce_inter_cu(
                    &mut tree, [x, y], other, writer.range(), delta, capture_order, inter_coalesce.unwrap(),
                );
                other.tree(writer, picture, x, y, CTU, &mut tree, &mut delta);
                debug_assert!(!options.adaptive_qp || delta.is_none() == (prev_qp == local_qp)
                    || incoming_qp == local_qp);
                std::mem::swap(&mut picture.depths, *depths);
                if let Some(ranges) = ranges.as_deref_mut() {
                    ranges.push([start, writer.decision_count()]);
                }
            }
            if let Some(frame) = late_sao.as_deref_mut() {
                frame.ctus.last_mut().unwrap().records_end=cabac.decision_count();
            }
            if patch_last {
                let last_col = root[0] + coding_side >= padded_w;
                let last = last_col && root[1] + coding_side >= padded_h;
                if let Some(roots) = wide_sao_roots.as_deref_mut() {
                    roots.last_mut().unwrap().1.end = cabac.decision_count();
                }
                cabac.terminate(last);
                if let Some((_, writer, _, _)) = coalesced.as_mut() {
                    writer.terminate(last);
                }
            }
        }
        *prev_qp_slot = prev_qp;
        *reference_level_bits_slot = reference_level_bits;
        *retained_refits_slot = retained_refits;
        Ok(())
    };

    let mut wpp_substreams: Vec<Vec<u8>> = Vec::new();
    let mut reference_offsets: Vec<(usize, usize, SampleOffset)> = Vec::new();
    let mut intra_fit_totals = [0i64; 4];
    let mut p_residual_tree_totals = [0i64; 2];
    let mut committed_flow = [0i64; 2];
    let mut retained_refits = 0usize;

    if wpp_active && probe_step.is_none() {
        let initial_cabac_state = contexts.cabac_state();
        let wpp_workers = if let Some(policy) = wpp_policy() {
            let max_wave = (wpp_cols / 4).max(1).min(wpp_rows);
            if policy.workers <= 1 || wpp_rows < 2 || policy.roles & quality_role == 0 {
                1
            } else if quality_role == 8 {
                2.min(policy.workers).min(max_wave)
            } else {
                policy.workers.min(max_wave)
            }
        } else {
            1
        };
        let record_sao = wide_sao.is_some();
        let ref_master = reconstructed.as_mut().map(|r| unsafe { WppRefSink::borrow_from(r) });
        struct WppPictureTemplate<'p, T>(&'p Picture<'p, T>);
        // SAFETY: `borrow_wpp_view` never accesses `Picture`'s worker-private `RefCell`/`Cell`
        // scratch fields (`inter_reconstructions`, `b_search_scratch`, `b_replay`); it only copies
        // immutable config fields and borrows `FrameBuf` raw views synchronized by `WppSync`.
        unsafe impl<T: Sync> Sync for WppPictureTemplate<'_, T> {}
        impl<'p, T: Copy> WppPictureTemplate<'p, T> {
            unsafe fn borrow_wpp_view(&self) -> Picture<'p, T> {
                unsafe { self.0.borrow_wpp_view() }
            }
        }
        let picture_tpl = WppPictureTemplate(&picture);
        let picture_tpl_ref = &picture_tpl;
        let contexts_ref = &contexts;
        let ref_master_ref = &ref_master;
        let edges_ref = &edges;
        let sao_grid_ref = &sao_grid;
        struct WppRowOut {
            substream: Vec<u8>,
            decisions: Vec<u8>,
            roots: Vec<([usize; 2], std::ops::Range<usize>)>,
            reference_offsets: Vec<(usize, usize, SampleOffset)>,
            intra_fit_totals: [i64; 4],
            p_residual_tree_totals: [i64; 2],
            committed_flow: [i64; 2],
            retained_refits: usize,
        }
        let row_outputs = run_wpp_wavefront(
            wpp_rows,
            wpp_cols,
            wpp_workers,
            initial_cabac_state,
            || RowState {
                picture: unsafe { picture_tpl_ref.borrow_wpp_view() },
                contexts: unsafe { contexts_ref.borrow_wpp_view() },
                reconstructed: ref_master_ref.as_ref().map(|r| unsafe { r.borrow_wpp_view() }),
                edges: edges_ref.as_ref().map(|e| unsafe { e.borrow_wpp_view() }),
                prev_qp: qp,
                wide_qps: (coding_side == WIDE_CTU && options.adaptive_qp)
                    .then(|| WideQuantizers::new(qp)),
                reference_offsets: Vec::new(),
                sao_grid: unsafe { sao_grid_ref.borrow_shared() },
                refitters: make_refitters(),
            },
            |row, sync: &WppSync<ContextsCabacState>, worker| -> Result<WppRowOut, WriteError> {
                let start_state = sync.load_row_start_state(row);
                worker.contexts.restore_cabac_state(start_state);
                worker.prev_qp = qp;
                if let Some(map) = &mut worker.wide_qps {
                    *map = WideQuantizers::new(qp);
                }
                worker.reference_offsets.clear();
                worker.refitters = make_refitters();
                let mut row_bits = Bits::default();
                let mut cabac = Cabac::new(&mut row_bits);
                if record_sao {
                    cabac.record_decisions(Vec::new());
                }
                let row_live_scope = make_live_scope(worker.contexts.residuals, cabac.range());
                let mut row_roots = if record_sao {
                    Vec::with_capacity(wpp_cols)
                } else {
                    Vec::new()
                };
                let mut dummy_preview = LeafPreview::new(false);
                for col in 0..wpp_cols {
                    if col > 0 {
                        sync.wait_above(row, col);
                    }
                    let mut roots_opt = record_sao.then_some(&mut row_roots);
                    encode_ctu(
                        row,
                        col,
                        worker,
                        &mut cabac,
                        &mut roots_opt,
                        &mut None,
                        &mut None,
                        &mut dummy_preview,
                        row_live_scope.as_ref(),
                    )?;
                    let col1_state = (col == 1).then(|| worker.contexts.cabac_state());
                    sync.publish_ctu(row, col, col1_state);
                }
                if row + 1 < wpp_rows {
                    cabac.terminate(true);
                }
                let decisions = if record_sao {
                    cabac.take_decisions()
                } else {
                    Vec::new()
                };
                cabac.finish();
                row_bits.align();
                Ok(WppRowOut {
                    substream: row_bits.bytes,
                    decisions,
                    roots: row_roots,
                    reference_offsets: std::mem::take(&mut worker.reference_offsets),
                    intra_fit_totals: worker.refitters.intra_fit_totals,
                    p_residual_tree_totals: worker.refitters.p_residual_tree_totals,
                    committed_flow: worker.refitters.committed_flow,
                    retained_refits: worker.refitters.retained_refits,
                })
            },
        );
        drop(ref_master);
        wpp_substreams.reserve(wpp_rows);
        if record_sao {
            scratch.sao_decisions.clear();
        }
        for out in row_outputs {
            let out = out?;
            wpp_substreams.push(out.substream);
            if let Some(sao) = &mut wide_sao {
                let base = scratch.sao_decisions.len();
                scratch.sao_decisions.extend_from_slice(&out.decisions);
                for (xy, range) in out.roots {
                    sao.roots.push((xy, range.start + base..range.end + base));
                }
            }
            reference_offsets.extend(out.reference_offsets);
            for (dst, src) in intra_fit_totals.iter_mut().zip(out.intra_fit_totals) {
                *dst += src;
            }
            for (dst, src) in p_residual_tree_totals.iter_mut().zip(out.p_residual_tree_totals) {
                *dst += src;
            }
            for (dst, src) in committed_flow.iter_mut().zip(out.committed_flow) {
                *dst += src;
            }
            retained_refits += out.retained_refits;
        }
    } else {
        let mut cabac = Cabac::new(&mut slice);
        if late_sao.is_some() || wide_sao.is_some() {
            cabac.record_decisions(std::mem::take(&mut scratch.sao_decisions));
        }
        let live_rate_scope = make_live_scope(contexts.residuals, cabac.range());
        let mut state = RowState {
            picture: unsafe { picture.borrow_wpp_view() },
            contexts: unsafe { contexts.borrow_wpp_view() },
            reconstructed: reconstructed.as_mut().map(|r| unsafe { WppRefSink::borrow_from(r) }),
            edges: edges.as_ref().map(|e| unsafe { e.borrow_wpp_view() }),
            prev_qp: qp,
            wide_qps: (coding_side == WIDE_CTU && options.adaptive_qp)
                .then(|| WideQuantizers::new(qp)),
            reference_offsets: Vec::new(),
            sao_grid: unsafe { sao_grid.borrow_shared() },
            refitters: make_refitters(),
        };
        state.picture.save_pool = std::mem::take(&mut picture.save_pool);
        state.picture.b_replay = picture.b_replay.take();
        let mut coalesced = match (&mut coalesced_contexts, &mut coalesced_cabac, &mut coalesced_depths) {
            (Some(c), Some(w), Some(d)) => Some((c, w, d, coalesced_ranges.as_mut())),
            _ => None,
        };
        let mut loop_res = Ok(());
        'rows: for row in 0..wpp_rows {
            for col in 0..wpp_cols {
                let mut roots_opt = wide_sao.as_mut().map(|s| &mut s.roots);
                let mut late_sao_opt = late_sao.as_mut();
                if let Err(err) = encode_ctu(
                    row,
                    col,
                    &mut state,
                    &mut cabac,
                    &mut roots_opt,
                    &mut late_sao_opt,
                    &mut coalesced,
                    &mut preview,
                    live_rate_scope.as_ref(),
                ) {
                    loop_res = Err(err);
                    break 'rows;
                }
            }
        }
        picture.save_pool = std::mem::take(&mut state.picture.save_pool);
        picture.b_replay = state.picture.b_replay.take();
        contexts.restore_cabac_state(state.contexts.cabac_state());
        reference_offsets = std::mem::take(&mut state.reference_offsets);
        intra_fit_totals = state.refitters.intra_fit_totals;
        p_residual_tree_totals = state.refitters.p_residual_tree_totals;
        committed_flow = state.refitters.committed_flow;
        retained_refits = state.refitters.retained_refits;
        drop(state);
        loop_res?;
        if probe_step.is_some() {
            let b_seed = picture.b_seed;
            scratch.planes = picture.planes.map(|plane| plane.reconstructed.into_vec());
            scratch.modes = picture.modes.into_vec();
            scratch.depths = picture.depths.into_vec();
            scratch.p_spatial = picture.p_spatial.into_vec();
            scratch.save_pool = picture.save_pool;
            if reuse_b_preview_motion() {
                scratch.preview_motion = Some((
                    capture_order,
                    BPreviewMotion { b_seed, b_coarse },
                ));
            }
            #[cfg(r373_retained_budget)]
            preview.report_filtered(capture_order);
            return Ok(EncodedPicture {
                sample: Vec::new(),
                reference: reconstructed,
                leaf_preview: Some(preview.scores()),
            });
        }
        if late_sao.is_some() || wide_sao.is_some() {
            scratch.sao_decisions = cabac.take_decisions();
        }
        cabac.finish();
    }
    let coalesced_records = coalesced_ranges.zip(coalesced_cabac.as_mut().map(|writer| {
        if late_sao.is_some() { writer.take_decisions() } else { Vec::new() }
    }));
    if let Some(replay) = &picture.b_replay {
        replay.report();
    }
    if let Some(writer) = coalesced_cabac {
        writer.finish();
    }
    if intra_fit.is_some() && trace_anchor_intra() {
        eprintln!("R153_INTRA_FIT\t{capture_order}\t{intra_fit_totals:?}");
    }
    if retained_refit.is_some() && crate::preset::tuning_var_os("R161_B_FIT_TRACE").is_some() {
        eprintln!("R161_B_QFIT\t{capture_order}\t{retained_span}\t{retained_refits}");
    }
    if commit_flow && crate::preset::tuning_var("R154_FLOW_TRACE").as_deref() == Ok("1") {
        eprintln!("R154_COMMIT\t{capture_order}\t{committed_flow:?}");
    }
    if p_residual_tree.is_some() && crate::preset::tuning_var("R259_P_TREE_TRACE").as_deref() == Ok("1") {
        eprintln!("P_RESIDUAL_TREE\t{capture_order}\t{p_residual_tree_totals:?}");
    }
    let mut rewritten = None;
    if let Some(next) = &mut reconstructed {
        if tmvp.is_some() && quality_role & 6 != 0 && depth == 8 && probe_step.is_none()
            && inter_coalesce.is_none()
            && let Some(motion) = contexts.predicted.as_ref().and_then(|context| context.motion.as_ref())
        {
            next.colocated_field = Some(motion.colocated_field(bi_distance, p_distances));
        }
        if source_motion_roles() != 0 && quality_role & 7 != 0 {
            let [w, h] = [width / CoarseBField::SCALE, height / CoarseBField::SCALE];
            let cached = tracking.as_ref().and_then(|state| state.coarse_source)
                .filter(|pixels| pixels.len() == w * h);
            if let Some(pixels) = cached {
                next.source_luma_proxy.extend_from_slice(pixels);
            } else {
                next.source_luma_proxy = CoarseBField::downsample(samples[0], width, [w, h]);
            }
        }
        next.neutral_chroma = picture.neutral_chroma;
        if anchor && (p_seed_mode() & 2 != 0 || b_anchor_seed()) {
            let mut moved = std::mem::take(&mut picture.p_spatial).into_vec();
            std::mem::swap(&mut next.p_motion, &mut moved);
            picture.p_spatial = FrameBuf::from_vec(moved);
            next.p_motion_distances = p_distances;
        }
        let mut filter_input = None;
        if let Some(edges) = edges.as_ref() {
            let picture_offsets = options.slice_chroma.map_or(options.picture.chroma_qp_offsets, |slice| {
                std::array::from_fn(|i| options.picture.chroma_qp_offsets[i] - slice[i])
            });
            // H.265 uses the PPS offsets for chroma filtering. The slice
            // offsets already took effect in residual reconstruction.
            #[cfg(r149_capture_filters)]
            let dump = (capture_order == 1).then(|| crate::preset::tuning_var_os("R149_FILTER_CAPTURE"))
                .flatten().map(std::path::PathBuf::from);
            #[cfg(r149_capture_filters)]
            if let Some(dir) = dump.as_deref() {
                edges.capture(dir, [width, height], &next.planes, false);
            }
            if !filter_headers.is_empty() && wide_sao.is_some() && next.is_complete() {
                filter_input = Some((next.planes.clone(), picture_offsets, edges));
            }
            edges.apply(&mut next.planes, picture_offsets, neutral_chroma, deblock_offsets);
            #[cfg(r149_capture_filters)]
            if let Some(dir) = dump.as_deref() {
                edges.capture(dir, [width, height], &next.planes, true);
            }
            if !reference_offsets.is_empty() || late_sao.is_some() {
                for (sample, &filtered) in picture.planes[0]
                    .reconstructed
                    .iter_mut()
                    .zip(&next.planes[0])
                {
                    *sample = i16::from(filtered);
                }
            }
        }
        if let Some(frame) = &late_sao {
            let plane = &mut picture.planes[0];
            if plane.reconstructed.iter().any(|&p| p < 0) {
                for (sample,&decoded) in plane.reconstructed.iter_mut().zip(&next.planes[0]) {
                    *sample=i16::from(decoded);
                }
            }
            if let Some((bytes, offsets, chroma)) = frame.choose(
                &slice, kind, &scratch.sao_decisions, &picture.planes, &next.planes, capture_order,
                coalesced_records.as_ref().map(|(ranges, bins)| (bins.as_slice(), ranges.as_slice())),
            )? {
                rewritten=Some(bytes);
                reference_offsets=offsets;
                for (xy, offsets) in chroma {
                    for (i, offset) in offsets.into_iter().enumerate() {
                        let plane = &picture.planes[i + 1];
                        offset.apply(&mut next.planes[i + 1], plane.stride, plane.rows, xy);
                    }
                }
            }
        }
        for (x, y, offset) in reference_offsets {
            next.apply_sao(&picture.planes[0], x, y, offset);
        }
        if let Some(frame) = &wide_sao {
            rewritten = Some(if let Some(policy) = full_sao {
                load_sao_input(&mut picture.planes, &next.planes);
                let record = &scratch.sao_decisions;
                let sample = if wpp_active {
                    frame.rewrite_full_wpp(header_prefix.clone(), kind, record,
                        &picture.planes, &mut next.planes, coding_side, policy, capture_order)?
                } else {
                    frame.rewrite_full(&slice.bytes[..frame.header_bytes], kind, record,
                        &picture.planes, &mut next.planes, coding_side, policy, capture_order)?
                };
                if let (Some(refit), Some((original, chroma_offsets, edges))) = (filter_refit, filter_input) {
                    frame.refit_deblocking(refit, &filter_headers, &original, edges, chroma_offsets,
                        neutral_chroma, (kind, record, coding_side, policy, capture_order, wpp_active),
                        &mut picture.planes, &mut next.planes, sample)?
                } else {
                    sample
                }
            } else {
                frame.rewrite(&slice, wpp_active.then(|| header_prefix.clone()), kind, &scratch.sao_decisions, &picture.planes[0], &mut next.planes[0])?
            });
        }
    }
    #[cfg(r325_reference_coverage)]
    if let Some(reference) = &mut reconstructed {
        reference.mark_coverage(padded_w);
    }
    #[cfg(r326_luma_cache)]
    if let Some(reference) = &mut reconstructed {
        if depth == 8 && probe_step.is_none() && reference.is_complete() {
            reference.horizontal_luma = HorizontalLumaCache::configured();
        }
    }
    if let Some(reference) = reconstructed.as_ref().filter(|_| segment.is_none()) {
        capture_reference(reference, [width, height], padded_w, capture_order);
    }
    scratch.planes = picture.planes.map(|plane| plane.reconstructed.into_vec());
    scratch.modes = picture.modes.into_vec();
    scratch.depths = picture.depths.into_vec();
    scratch.p_spatial = picture.p_spatial.into_vec();
    scratch.save_pool = picture.save_pool;
    Ok(EncodedPicture {
        sample: match rewritten {
            Some(sample) => sample,
            None if wpp_active => picture_sample_wpp(header_prefix, &wpp_substreams, kind)?,
            None => {
                let mut sample = picture_sample(slice, kind)?;
                if let Some(alternate) = coalesced_slice {
                    let trial = picture_sample(alternate, kind)?;
                    if trial.len() < sample.len() {
                        sample = trial;
                    }
                }
                sample
            }
        },
        reference: reconstructed,
        leaf_preview: None,
    })
}

pub(super) fn capture_reference(reference: &Reference, [width, height]: [usize; 2], stride: usize, poc: u8) {
    let Some(path) = crate::preset::tuning_var_os("R110_CAPTURE") else { return };
    use std::io::Write;
    static CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = CAPTURE_LOCK.lock().unwrap();
    let fp = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
    let mut writer = std::io::BufWriter::new(fp);
    writer.write_all(&[poc]).unwrap();
    assert!(reference.is_complete());
    for (i, plane) in reference.planes.iter().enumerate() {
        let shift = usize::from(i != 0);
        for row in plane.chunks_exact(stride >> shift).take(height >> shift) {
            writer.write_all(&row[..(width >> shift)]).unwrap();
        }
    }
    writer.flush().unwrap();
}
