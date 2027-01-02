use super::*;

/// The block search and in-loop tools used by the adaptive HEVC encoder.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveOptions {
    pub(super) residual_trial: ResidualTrial,
    pub(super) residual_rate: Option<ResidualRate>,
    pub(super) intra_residual: Option<IntraResidualPolicy>,
    pub(super) inverse_search: transform::InverseSearch,
    pub(super) video_scaling: transform::ScalingSet,
    pub(super) scaling: transform::ScalingList,
    pub(super) temporal_ac_bias: Option<u16>,
    pub(in crate::heic) slice_chroma: Option<[i8; 2]>,
    pub(crate) scaled_leaf_preview: bool,
    pub(crate) reference_chroma_budget: bool,
    pub picture: EncodeOptions,
    pub transform_skip: bool,
    pub rdoq: bool,
    pub adaptive_qp: bool,
    /// Compare explicit chroma predictions with the mode derived from luma.
    pub search_chroma: bool,
    /// Select luma band and edge offsets.
    pub sao: bool,
    /// Maximum intra RQT transform hierarchy depth for still HEIC encoding (1 or 2).
    pub still_intra_depth: u8,
    /// Number of candidate intra luma modes evaluated in RDO for still HEIC encoding (2..=4).
    pub still_intra_modes: u8,
    /// Enable multi-mode deep RQT transform search (`KeyTransformSearch`) for still HEIC encoding.
    pub still_key_transform: bool,
    /// Enable 4×4 intra sub-partitioning (`PART_NxN`) on 8×8 CUs for still HEIC encoding.
    pub still_refine_intra: bool,
    /// Enable post-deblock 3-plane (Y+Cb+Cr) SAO for still HEIC encoding.
    pub still_full_sao: bool,
    /// Permille scale applied to `Quantization::new().lambda` for still HEIC (`1000` = unscaled).
    pub still_rd_permille: u16,
    /// SAO rate multipliers `[Y, Cb, Cr]` (percent of scaled lambda) for still HEIC.
    pub still_sao_rates: [i64; 3],
    /// Keep still HEIC single-slice instead of horizontal slice bands.
    pub still_single_slice: bool,
    /// Use live CABAC residual bit counting and consistent RDO costs for still HEIC.
    pub still_exact_rate: bool,
    /// Live trellis RDOQ strength for still HEIC (`0` disables).
    pub still_trellis_strength: i64,
    /// Enable live trellis across all intra scan orders and 4×4 DST/DCT blocks.
    pub still_trellis_all_scans: bool,
    /// Full 5-mode exact RDO chroma intra mode search for still HEIC.
    pub still_chroma_rdo: bool,
    /// Enable HEVC strong intra smoothing on 32×32 luma blocks for still HEIC.
    pub still_strong_smooth: bool,
    /// PPS deblocking filter `[beta_offset_div2, tc_offset_div2]` for still HEIC.
    pub still_deblock_offsets: [i8; 2],
    /// Two-phase SATD + MPM-guaranteed intra shortlist and 4-mode 4×4 PART_NxN RDO.
    pub still_full_satd: bool,
    /// Spatial AQ mode for still HEIC (`0` = legacy `local_qp`, `1` = 32×32 variance AQ, `2` = 16×16 QG variance AQ).
    pub still_aq_mode: u8,
    /// Variance spatial AQ strength in tenths (e.g. `10` = 1.0) for still HEIC.
    pub still_aq_strength: i16,
    /// Maximum `|delta_qp|` for still variance spatial AQ.
    pub still_aq_range: i8,
}

impl AdaptiveOptions {
    /// Enable perceptual intra quantization scaling lists for still HEIC encoding
    /// (`0` = flat, `100` = HEVC normative default perceptual scaling lists).
    pub fn set_still_scaling(&mut self, luma_mix: u8, chroma_mix: u8) {
        self.video_scaling = transform::ScalingSet::still_scaled(luma_mix, chroma_mix);
        self.scaling = self.video_scaling.list(true, false);
    }
}

impl Default for AdaptiveOptions {
    fn default() -> Self {
        Self {
            residual_trial: ResidualTrial::default(),
            residual_rate: None,
            intra_residual: None,
            inverse_search: transform::InverseSearch::default(),
            video_scaling: Default::default(),
            scaling: transform::ScalingList::FLAT,
            temporal_ac_bias: None,
            slice_chroma: None,
            scaled_leaf_preview: false,
            reference_chroma_budget: false,
            picture: EncodeOptions {
                deblock: true,
                hide_signs: true,
                ..EncodeOptions::default()
            },
            transform_skip: true,
            rdoq: true,
            adaptive_qp: true,
            search_chroma: false,
            sao: true,
            still_intra_depth: 1,
            still_intra_modes: 2,
            still_key_transform: false,
            still_refine_intra: false,
            still_full_sao: false,
            still_rd_permille: 1000,
            still_sao_rates: [100, 200, 200],
            still_single_slice: false,
            still_exact_rate: false,
            still_trellis_strength: 0,
            still_trellis_all_scans: false,
            still_chroma_rdo: false,
            still_strong_smooth: false,
            still_deblock_offsets: [0; 2],
            still_full_satd: false,
            still_aq_mode: 0,
            still_aq_strength: 0,
            still_aq_range: 3,
        }
    }
}

/// Planar 10-bit 4:2:0. Each sample occupies the low ten bits of a `u16`.
pub struct Yuv42010<'a> {
    pub width: u32,
    pub height: u32,
    pub y: &'a [u16],
    pub cb: &'a [u16],
    pub cr: &'a [u16],
    pub color: Option<crate::heic::Color>,
}

/// Encode an 8-bit HEIC with content-dependent intra prediction and block sizes.
pub fn encode_adaptive(
    image: Yuv420<'_>,
    qp: u8,
    options: AdaptiveOptions,
) -> Result<Vec<u8>, WriteError> {
    let [width, height] = [image.width, image.height];
    let color = image.color.unwrap_or(DEFAULT_COLOR);
    let picture = encode_adaptive_picture(image, qp, options)?;
    write_still(Still {
        width,
        height,
        color: Some(color),
        configuration: &picture.configuration,
        sample: &picture.sample,
    })
}

/// Encode an 8-bit HEVC picture for a container that carries its own timing.
pub fn encode_adaptive_picture(
    image: Yuv420<'_>,
    qp: u8,
    options: AdaptiveOptions,
) -> Result<IntraPicture, WriteError> {
    encode(
        [image.width, image.height],
        image.color,
        [image.y, image.cb, image.cr],
        qp,
        8,
        options,
    )
}

/// Encode a Main 10 HEIC from native 10-bit planes.
pub fn encode_adaptive_10(
    image: Yuv42010<'_>,
    qp: u8,
    options: AdaptiveOptions,
) -> Result<Vec<u8>, WriteError> {
    if [image.y, image.cb, image.cr]
        .into_iter()
        .flatten()
        .any(|&sample| sample > 1023)
    {
        return Err(WriteError::Raster);
    }
    let picture = encode(
        [image.width, image.height],
        image.color,
        [image.y, image.cb, image.cr],
        qp,
        10,
        options,
    )?;
    write_still(Still {
        width: image.width,
        height: image.height,
        color: Some(image.color.unwrap_or(DEFAULT_COLOR)),
        configuration: &picture.configuration,
        sample: &picture.sample,
    })
}

pub(super) fn encode<T: Copy + Into<i32> + Sync>(
    [width, height]: [u32; 2],
    color: Option<crate::heic::Color>,
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
) -> Result<IntraPicture, WriteError> {
    let (picture, _) = encode_still_internal([width, height], color, samples, qp, depth, options, false)?;
    Ok(picture)
}

pub(in crate::heic) fn encode_still_with_recon(
    image: Yuv420<'_>,
    qp: u8,
    options: AdaptiveOptions,
) -> Result<(IntraPicture, Option<Reference>), WriteError> {
    encode_still_internal(
        [image.width, image.height],
        image.color,
        [image.y, image.cb, image.cr],
        qp,
        8,
        options,
        true,
    )
}

pub(super) fn encode_still_internal<T: Copy + Into<i32> + Sync>(
    [width, height]: [u32; 2],
    color: Option<crate::heic::Color>,
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
    want_reference: bool,
) -> Result<(IntraPicture, Option<Reference>), WriteError> {
    let (padded_w, padded_h, color) = validate(
        width,
        height,
        samples.map(|p| p.len()),
        qp,
        options.picture,
        color,
        MIN_CU,
    )?;
    let size = [width as usize, height as usize];
    let padded = [padded_w, padded_h];
    let mut scratch = PictureScratch::default();
    scratch.want_reference = want_reference;
    let encoded = encode_picture(
        size,
        padded,
        samples,
        qp,
        depth,
        options,
        SliceMode::Still,
        &mut scratch,
    )?;
    Ok((
        IntraPicture {
            configuration: configuration(
                size,
                padded,
                color,
                options.picture,
                syntax(depth, options, false),
            ),
            sample: encoded.sample,
        },
        encoded.reference,
    ))
}

pub(in crate::heic) fn syntax(depth: u8, options: AdaptiveOptions, video: bool) -> Syntax {
    Syntax {
        depth,
        ctu_log: if video && depth == 8 { video_coding_side() } else { CTU }.ilog2() as u8,
        min_cu_log: MIN_CU.ilog2() as u8,
        max_tu_log: 5,
        intra_transform_depth: if video && depth == 8 {
            video_intra_transform_depth()
        } else {
            options.still_intra_depth.clamp(1, 3)
        },
        inter_transform_depth: if video { split_settings().inter_depth() } else { 0 },
        transform_skip: options.transform_skip,
        adaptive_qp: options.adaptive_qp,
        sao: options.sao,
        video,
        unconstrained_pps: false,
        reorder: 0,
        older_reference: false,
        p_chroma: [0; 2],
        b_chroma: [0; 2],
        p_slice_chroma: video && crate::heic::video::short_p_chroma_offsets().is_some(),
        b_slice_chroma: false,
        scaling: if video {
            transform::ScalingSet::video()
        } else {
            options.video_scaling
        },
        strong_smooth: !video && options.still_strong_smooth,
        deblock_offsets: if video { [0; 2] } else { options.still_deblock_offsets },
        still_qp_group_depth: if !video && options.adaptive_qp && options.still_aq_mode == 2 {
            1
        } else {
            0
        },
    }
}

#[derive(Clone, Copy)]
pub(in crate::heic) enum KeyframeRefinement {
    None,
    Held,
    Scroll,
}

pub(in crate::heic) enum SliceMode<'a> {
    Still,
    Idr {
        neutral_chroma: bool,
        refinement: KeyframeRefinement,
        key_offsets: Option<QpMap<'a>>,
    },
    Predicted {
        poc: NonZeroU8,
        references: ReferenceSet,
        copies: &'a [BlockCopies],
        shift: i8,
        split_scroll_edge: bool,
        allow_edge_search: bool,
        neutral_input: bool,
        use_inter_neighbours: bool,
        tracking: Option<ReferenceTracking<'a>>,
    },
}

#[derive(Clone, Copy)]
pub(in crate::heic) enum ReferenceSet {
    Previous,
    Past(u8),
    TwoPast { recent: u8, older: u8 },
    Pivot { refs: BReferenceSet },
    Between { refs: BReferenceSet, retained: bool, weight: u8 },
}

// Six-level intervals can retain two endpoints, five ancestors and one carried picture.
pub(in crate::heic) const MAX_B_ANCESTORS: usize = 8;

#[derive(Clone, Copy)]
pub(in crate::heic) struct BReferenceSet {
    // Negative and positive short-term distances, nearest first. A zero
    // terminates the retained set. Only the first `active` entries are used.
    pub distances: [[u8; MAX_B_ANCESTORS]; 2],
    pub active: [u8; 2],
    pub second_is_past: bool,
}

impl BReferenceSet {
    pub fn bracket(past: u8, future: u8, keep: [u8; 4], past_keep: Option<u8>) -> Self {
        let mut distances = [[0; MAX_B_ANCESTORS]; 2];
        distances[0][..2].copy_from_slice(&[past, past_keep.unwrap_or(0)]);
        distances[1][0] = future;
        distances[1][1..5].copy_from_slice(&keep);
        Self {
            distances,
            active: [1; 2],
            second_is_past: false,
        }
    }

    pub fn past_pair(recent: u8, older: u8) -> Self {
        let mut distances = [[0; MAX_B_ANCESTORS]; 2];
        distances[0][0] = recent;
        distances[1][0] = older;
        Self {
            distances,
            active: [1; 2],
            second_is_past: true,
        }
    }

    pub(super) fn active_distances(self) -> [[i32; 2]; 2] {
        std::array::from_fn(|list| std::array::from_fn(|index| {
            if index < usize::from(self.active[list]) {
                i32::from(self.distances[list][index]) * if list == 0 || self.second_is_past { 1 } else { -1 }
            } else {
                0
            }
        }))
    }

    pub fn pivot_distances(self) -> [i32; 2] {
        let [[past, _], [future, _]] = self.active_distances();
        if past == 0 { [future, 0] } else { [past, future] }
    }
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct ReferenceTracking<'a> {
    pub previous: Option<&'a Reference>,
    pub older: Option<&'a Reference>,
    pub bi: Option<[&'a Reference;2]>,
    pub extra_b: [Option<&'a Reference>; 2],
    pub qp_map: Option<QpMap<'a>>,
    pub coarse_source: Option<&'a [u8]>,
    pub motion_flow: [Option<&'a MotionFlowField>; 2],
    pub extra_motion_flow: [Option<&'a MotionFlowField>; 2],
    pub projected_luma: Option<ProjectedLuma<'a>>,
    pub dependents: Option<&'a DependentTiles>,
    pub refit_target: Option<&'a [u8]>,
    pub search: ReferenceSearch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::heic) enum ReferenceSearch {
    CoLocated,
    LocalMotion,
    FineMotion,
    ScrollStart,
    TrackedScroll,
}

pub(in crate::heic) struct EncodedPicture {
    pub sample: Vec<u8>,
    pub reference: Option<Reference>,
    pub leaf_preview: Option<BPreviewMeasurements>,
}

#[derive(Default)]
pub(in crate::heic) struct PictureScratch {
    pub(super) planes: [Vec<i16>; 3],
    pub(super) modes: Vec<[u8; 4]>,
    pub(super) depths: Vec<u8>,
    pub(super) p_spatial: Vec<Option<[PastMotion; 2]>>,
    pub(super) spare_reference: Option<Reference>,
    pub(super) spare_blend: Option<Reference>,
    pub(super) b_retry: BRetrySearch,
    pub(super) leaf_probe: Option<(usize, bool, bool)>,
    pub(super) restrict_leaf_contrast: bool,
    pub(super) allow_retained_texture_step: bool,
    pub(super) preview_motion: Option<(u8, BPreviewMotion)>,
    pub(super) b_repair_offsets: Option<Vec<i8>>,
    pub(super) retained_span: u8,
    pub(super) sao_decisions: Vec<u8>,
    pub(super) want_reference: bool,
    pub(super) save_pool: Vec<[Vec<i16>; 3]>,
}

impl PictureScratch {
    pub fn begin_b_preview(&mut self, step: usize, chroma: bool, regions: bool) {
        self.preview_motion = None;
        self.leaf_probe = Some((step, chroma, regions));
    }

    pub(in crate::heic) fn restrict_leaf_contrast(&mut self, restrict: bool) {
        self.restrict_leaf_contrast = restrict;
    }

    pub(in crate::heic) fn allow_retained_texture_step(&mut self) {
        self.allow_retained_texture_step = true;
    }

    pub fn begin_b_leaf(&mut self, possible_retry: bool) {
        self.b_retry.begin(possible_retry);
    }

    pub fn repair_b_ctus(&mut self, offsets: Vec<i8>) {
        self.b_repair_offsets = Some(offsets);
    }

    pub(in crate::heic) fn apply_reference_budget(&mut self, offsets: &[i8]) {
        // The preview measures the nominal picture. The budget then
        // changes only the final encode, using the ordinary QP syntax.
        if self.leaf_probe.is_some() {
            return;
        }
        if let Some(current) = &mut self.b_repair_offsets {
            assert_eq!(current.len(), offsets.len());
            for (value, step) in current.iter_mut().zip(offsets) {
                *value = (*value + step).clamp(-3, 3);
            }
        } else {
            self.b_repair_offsets = Some(offsets.to_vec());
        }
    }

    pub fn prepare_retained_refit(&mut self, span: u8) {
        self.retained_span = span;
    }

    pub fn retry_b_leaf(&mut self) {
        self.b_retry.retry = true;
    }

    pub fn recycle_reference(&mut self, previous: Option<Reference>) {
        if previous.is_some() {
            self.spare_reference = previous;
        }
    }

    pub fn take_b_blend(&mut self, past: &Reference, future: &Reference, weight: u8) -> Reference {
        let Some(mut spare) = self.spare_blend.take() else {
            return Reference::blend(past, future, weight);
        };
        spare.blend_samples(past, future, weight);
        spare
    }

    pub fn recycle_b_blend(&mut self, blended: Reference) {
        self.spare_blend = Some(blended);
    }

    pub(super) fn take_reference(&mut self, dimensions: [usize; 2]) -> Reference {
        self.spare_reference.take().map_or_else(
            || Reference::new(dimensions),
            |mut reference| {
                debug_assert_eq!(reference.planes[0].len(), dimensions[0] * dimensions[1]);
                // Samples outside the known mask are never used for prediction.
                reference.known.fill(0);
                #[cfg(r325_reference_coverage)]
                { reference.full_coverage = false; }
                #[cfg(r326_luma_cache)]
                { reference.horizontal_luma = None; }
                reference.p_motion.clear();
                reference.b_motion_history.clear();
                reference.colocated_field = None;
                reference.coarse_luma.take();
                reference.source_luma_proxy.clear();
                reference
            },
        )
    }
}

pub(super) fn reset<T: Copy>(buffer: &mut Vec<T>, len: usize, value: T) {
    buffer.clear();
    buffer.resize(len, value);
}

pub(crate) fn matched_video_qp() -> Option<u8> {
    crate::scoped_once!(Option<u8>, || crate::preset::tuning_var("R178_MATCH_QP").ok()
        .and_then(|value| value.parse().ok())
        .filter(|&qp| qp <= 51))
}

pub(in crate::heic) fn constant_trace_qp() -> Option<u8> {
    crate::scoped_once!(Option<u8>, || crate::preset::tuning_var("R238_CONST_QP").ok()
        .and_then(|value| value.parse().ok()).filter(|&qp| qp <= 51))
}

pub(in crate::heic) fn fixed_picture_qp(poc: u8, quality_role: u8) -> Option<u8> {
    let default = constant_trace_qp();
    #[cfg(r347_local_qp)]
    #[cfg(r347_local_qp)]
    let local_only = crate::scoped_once!(bool, || crate::preset::tuning_var("R347_LOCAL_QP").as_deref() == Ok("1"));
    #[cfg(not(r347_local_qp))]
    let local_only = false;
    if default.is_none() && !local_only {
        return None;
    }
    let quantizers = (&crate::scoped_once!([Option<u8>; 256], || {
        let mut quantizers = [None; 256];
        if let Ok(setting) = crate::preset::tuning_var("R272_CONST_QPS") {
            for entry in setting.split(',') {
                let (picture, qp) = entry.split_once(':').expect("picture quantizer override");
                let picture = picture.parse::<u8>().expect("picture number");
                let qp = qp.parse::<u8>().expect("picture quantizer");
                assert!(qp <= 51 && quantizers[usize::from(picture)].replace(qp).is_none());
            }
        }
        quantizers
    }));
    if let Some(qp) = quantizers[usize::from(poc)] {
        return Some(qp);
    }
    let default = default?;
    #[cfg(r334_leaf_qp)]
    if quality_role == 8 {
        let setting = fixed_leaf_quantization();
        if poc >= setting.first_frame {
            return Some((default + setting.step).min(51));
        }
    }
    Some(default)
}

#[cfg(r334_leaf_qp)]
#[derive(Clone, Copy, Default)]
pub(super) struct FixedLeafQuantization {
    pub(super) step: u8,
    pub(super) first_frame: u8,
    pub(super) keep_chroma: bool,
}

#[cfg(r334_leaf_qp)]
pub(super) fn fixed_leaf_quantization() -> FixedLeafQuantization {
    crate::scoped_once!(FixedLeafQuantization, || {
        let read = || {
            let raw = crate::preset::tuning_var("R334_LEAF_QP_DELTA").ok()?;
            let mut fields = raw.split(',');
            let step = fields.next()?.parse::<u8>().ok().filter(|&step| step <= 3)?;
            let first_frame = fields.next().map_or(Some(0), |value| value.parse().ok())?;
            let keep_chroma = match fields.next() {
                None => false,
                Some("luma") => true,
                _ => return None,
            };
            fields.next().is_none().then_some(FixedLeafQuantization { step, first_frame, keep_chroma })
        };
        read().unwrap_or_default()
    })
}

pub(in crate::heic) fn fixed_leaf_chroma_step(_poc: u8) -> i8 {
    #[cfg(r334_leaf_qp)]
    if fixed_leaf_quantization().keep_chroma
        && let (Some(base), Some(leaf)) = (fixed_picture_qp(_poc, 0), fixed_picture_qp(_poc, 8))
    {
        // Explicit picture QPs and saturation can reduce the actual increase.
        return leaf.saturating_sub(base) as i8;
    }
    0
}
