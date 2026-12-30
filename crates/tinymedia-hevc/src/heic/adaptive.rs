//! HEVC intra coding trees and rate-distortion search.

use std::num::NonZeroU8;

#[cfg(r326_luma_cache)]
use super::motion::HorizontalLumaCache;

use super::{
    cabac::{Cabac, Context},
    deblock::DeblockEdges,
    dependent_rate::DependentTiles,
    encode::{
        chroma_qp, configuration, finish_slice_header, picture_sample, picture_sample_wpp,
        slice_header_prefix, validate, Syntax, DEFAULT_COLOR,
    },
    intra::{most_probable, References},
    motion::{
        asymmetric_partitions, b_merge_limit, p_merge_limit, BMotion, BMotionNeighbours,
        BRectangles, BoundaryBilinear, Interpolation, MotionCabacState, MotionContexts, PastMotion,
        RectangleSplit, Vector, MAX_P_MERGE_CANDIDATES,
    },
    residual::{ResidualContexts, Scan},
    temporal_motion::{ColocatedField, ColocatedMotion, TemporalMotionPolicy},
    transform::{self, CoeffBuf, Kind},
    video::{anchor_camera_motion, predicted_header_prefix, BlockCopies, CameraMotion, MotionFlowField, QpAdjustment, QpMap, P_CU_SKIP, P_SPLIT_CU},
    wpp::{run_wpp_wavefront, FrameBuf, WppSync},
    write_still, EncodeOptions, IntraPicture, Still, WriteError, Yuv420,
};

pub(super) const CTU: usize = 32;
pub(super) const MIN_CU: usize = 8;
const CU_PER_CTU: usize = CTU / MIN_CU;
pub(super) const CHILDREN: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
const SAO_DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

/// The block search and in-loop tools used by the adaptive HEVC encoder.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveOptions {
    residual_trial: ResidualTrial,
    residual_rate: Option<ResidualRate>,
    intra_residual: Option<IntraResidualPolicy>,
    inverse_search: transform::InverseSearch,
    video_scaling: transform::ScalingSet,
    scaling: transform::ScalingList,
    temporal_ac_bias: Option<u16>,
    pub(super) slice_chroma: Option<[i8; 2]>,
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
    pub color: Option<super::Color>,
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

fn encode<T: Copy + Into<i32> + Sync>(
    [width, height]: [u32; 2],
    color: Option<super::Color>,
    samples: [&[T]; 3],
    qp: u8,
    depth: u8,
    options: AdaptiveOptions,
) -> Result<IntraPicture, WriteError> {
    let (picture, _) = encode_still_internal([width, height], color, samples, qp, depth, options, false)?;
    Ok(picture)
}

pub(super) fn encode_still_with_recon(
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

fn encode_still_internal<T: Copy + Into<i32> + Sync>(
    [width, height]: [u32; 2],
    color: Option<super::Color>,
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

pub(super) fn syntax(depth: u8, options: AdaptiveOptions, video: bool) -> Syntax {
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
        p_slice_chroma: video && super::video::short_p_chroma_offsets().is_some(),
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
pub(super) enum KeyframeRefinement {
    None,
    Held,
    Scroll,
}

pub(super) enum SliceMode<'a> {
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
pub(super) enum ReferenceSet {
    Previous,
    Past(u8),
    TwoPast { recent: u8, older: u8 },
    Pivot { refs: BReferenceSet },
    Between { refs: BReferenceSet, retained: bool, weight: u8 },
}

// Six-level intervals can retain two endpoints, five ancestors and one carried picture.
pub(super) const MAX_B_ANCESTORS: usize = 8;

#[derive(Clone, Copy)]
pub(super) struct BReferenceSet {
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

    fn active_distances(self) -> [[i32; 2]; 2] {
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
pub(super) struct ReferenceTracking<'a> {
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
pub(super) enum ReferenceSearch {
    CoLocated,
    LocalMotion,
    FineMotion,
    ScrollStart,
    TrackedScroll,
}

pub(super) struct EncodedPicture {
    pub sample: Vec<u8>,
    pub reference: Option<Reference>,
    pub leaf_preview: Option<BPreviewMeasurements>,
}

#[derive(Default)]
pub(super) struct PictureScratch {
    planes: [Vec<i16>; 3],
    modes: Vec<[u8; 4]>,
    depths: Vec<u8>,
    p_spatial: Vec<Option<[PastMotion; 2]>>,
    spare_reference: Option<Reference>,
    spare_blend: Option<Reference>,
    b_retry: BRetrySearch,
    leaf_probe: Option<(usize, bool, bool)>,
    restrict_leaf_contrast: bool,
    allow_retained_texture_step: bool,
    preview_motion: Option<(u8, BPreviewMotion)>,
    b_repair_offsets: Option<Vec<i8>>,
    retained_span: u8,
    sao_decisions: Vec<u8>,
    want_reference: bool,
    save_pool: Vec<[Vec<i16>; 3]>,
}

impl PictureScratch {
    pub fn begin_b_preview(&mut self, step: usize, chroma: bool, regions: bool) {
        self.preview_motion = None;
        self.leaf_probe = Some((step, chroma, regions));
    }

    pub(super) fn restrict_leaf_contrast(&mut self, restrict: bool) {
        self.restrict_leaf_contrast = restrict;
    }

    pub(super) fn allow_retained_texture_step(&mut self) {
        self.allow_retained_texture_step = true;
    }

    pub fn begin_b_leaf(&mut self, possible_retry: bool) {
        self.b_retry.begin(possible_retry);
    }

    pub fn repair_b_ctus(&mut self, offsets: Vec<i8>) {
        self.b_repair_offsets = Some(offsets);
    }

    pub(super) fn apply_reference_budget(&mut self, offsets: &[i8]) {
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

    fn take_reference(&mut self, dimensions: [usize; 2]) -> Reference {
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

fn reset<T: Copy>(buffer: &mut Vec<T>, len: usize, value: T) {
    buffer.clear();
    buffer.resize(len, value);
}

pub(crate) fn matched_video_qp() -> Option<u8> {
    crate::scoped_once!(Option<u8>, || crate::preset::tuning_var("R178_MATCH_QP").ok()
        .and_then(|value| value.parse().ok())
        .filter(|&qp| qp <= 51))
}

pub(super) fn constant_trace_qp() -> Option<u8> {
    crate::scoped_once!(Option<u8>, || crate::preset::tuning_var("R238_CONST_QP").ok()
        .and_then(|value| value.parse().ok()).filter(|&qp| qp <= 51))
}

pub(super) fn fixed_picture_qp(poc: u8, quality_role: u8) -> Option<u8> {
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
struct FixedLeafQuantization {
    step: u8,
    first_frame: u8,
    keep_chroma: bool,
}

#[cfg(r334_leaf_qp)]
fn fixed_leaf_quantization() -> FixedLeafQuantization {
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

pub(super) fn fixed_leaf_chroma_step(_poc: u8) -> i8 {
    #[cfg(r334_leaf_qp)]
    if fixed_leaf_quantization().keep_chroma
        && let (Some(base), Some(leaf)) = (fixed_picture_qp(_poc, 0), fixed_picture_qp(_poc, 8))
    {
        // Explicit picture QPs and saturation can reduce the actual increase.
        return leaf.saturating_sub(base) as i8;
    }
    0
}

#[cfg(r388_bands)]
include!("slice_bands.rs");

struct PictureSegment<'a> {
    address: (usize, u32),
    frame_motion: Option<FrameMotion<'a>>,
}

// The slice's coding neighbours remain local. Motion-compensated samples
// come from the corresponding whole reference picture.
#[derive(Clone, Copy)]
struct FrameMotion<'a> {
    top: usize,
    height: usize,
    seed_height: Option<usize>,
    references: &'a [(&'a Reference, &'a Reference)],
}

pub(super) fn encode_picture<T: Copy + Into<i32> + Sync>(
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

fn encode_picture_slice<T: Copy + Into<i32> + Sync>(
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
    let idr_chroma = video_idr.then(super::encode::key_chroma_offsets).flatten();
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
        super::deblock::filter_offsets(quality_role, capture_order)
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
                if idr_chroma.is_some() || idr_scaling.is_some() { super::encode::KEY_PPS } else { 0 },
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
            && super::video::low_delay_anchor_settings().is_some_and(|policy| policy.history);
        if quality_role == 4 || low_delay_anchor_history {
            reset(&mut next.b_motion_history, cells, None);
            next.b_motion_distances = distances;
        }
    }
    reset(&mut scratch.modes, cells, [1; 4]);
    reset(&mut scratch.depths, cells, 0);
    let channels = if neutral_chroma { 1 } else { 3 };
    let metal_mode = super::metal::metal_me_mode();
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
            super::metal::estimate_bi(
                src_u8,
                [width, height],
                [padded_w, padded_h],
                &ref0.planes[0],
                &ref1.planes[0],
                b_weight,
                radius,
            )
        } else if let Some(ref0) = reference {
            super::metal::estimate_uni(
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
                return super::video::low_delay_camera_motion(
                    samples[0], [width, height], padded_w, pair,
                    tracking.as_ref().and_then(|fields| fields.coarse_source), capture_order,
                );
            }
            if !matches!(quality_role, 4 | 8) {
                return [None; 2];
            }
            super::video::bidirectional_camera_motion(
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

fn capture_reference(reference: &Reference, [width, height]: [usize; 2], stride: usize, poc: u8) {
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

include!("contrast_rate.rs");

#[derive(Clone, Copy)]
struct Quantization {
    scale: [i32; 3],
    lambda: i64,
}

impl Quantization {
    fn new(qp: u8, depth: u8, options: EncodeOptions) -> Self {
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

struct Plane<'a, T> {
    source: &'a [T],
    width: usize,
    height: usize,
    stride: usize,
    rows: usize,
    reconstructed: FrameBuf<i16>,
}

impl<T: Copy + Into<i32>> Plane<'_, T> {
    fn original(&self, x: usize, y: usize) -> i32 {
        self.source[y.min(self.height - 1) * self.width + x.min(self.width - 1)].into()
    }

    #[inline(always)]
    fn source_block_into<const N: usize>(&self, x: usize, y: usize, out: &mut std::mem::MaybeUninit<[[i32; N]; N]>) {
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
    fn source_block<const N: usize>(&self, x: usize, y: usize) -> [[i32; N]; N] {
        let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        self.source_block_into(x, y, &mut out);
        // SAFETY: source_block_into initialized all N*N elements.
        unsafe { out.assume_init() }
    }

    fn references(&self, x: usize, y: usize, side: usize, depth: u8) -> References {
        self.references_with_smoothing(x, y, side, depth, super::intra::strong_intra_smoothing())
    }

    fn references_with_smoothing(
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

    fn set_block<const N: usize>(&mut self, x: usize, y: usize, block: &[[i32; N]; N]) {
        for (row, pixels) in block.iter().enumerate() {
            let start = (y + row) * self.stride + x;
            for (output, &value) in self.reconstructed[start..start + N].iter_mut().zip(pixels) {
                *output = value as i16;
            }
        }
    }

    fn contrast_at_least(&self, x: usize, y: usize, variance: i64, depth: u8) -> bool {
        self.sampled_contrast::<CTU>(x, y) >= variance * (1 << (2 * (depth - 8)))
    }

    fn contrast_tiles(&self, x: usize, y: usize, variance: i64, depth: u8) -> u8 {
        let threshold = variance * (1 << (2 * (depth - 8)));
        CHILDREN.into_iter().filter(|&(dx, dy)| {
            self.sampled_contrast::<{CTU / 2}>(x + dx * CTU / 2, y + dy * CTU / 2) >= threshold
        }).count() as u8
    }

    fn sampled_contrast<const SIDE: usize>(&self, x: usize, y: usize) -> i64 {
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

    fn local_qp(&self, x: usize, y: usize, qp: u8, depth: u8, low_activity_delta: u8,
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

    fn sao<const PROJECTED: bool>(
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
struct OffsetStats {
    count: i64,
    error: i64,
}

impl OffsetStats {
    fn add(&mut self, error: i64, count: i64) {
        self.count += count;
        self.error += error;
    }

    fn gain(self, offset: i8) -> i64 {
        let offset = i64::from(offset);
        2 * self.error * offset - self.count * offset * offset
    }

    fn optimize(self, lo: i64, hi: i64, max: i64, lambda: i64, signals_sign: bool) -> (i8, i64) {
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
fn chroma_mode(luma: u8, explicit: Option<u8>) -> u8 {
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

fn best_intra_chroma(luma: u8, penalty: i64, mut sample: impl FnMut(u8) -> i64) -> Option<u8> {
    [None, Some(0), Some(1), Some(2), Some(3)].into_iter().min_by_key(|&choice| {
        let signaling = i64::from(choice.is_some()) * penalty;
        signaling + sample(chroma_mode(luma, choice))
    }).unwrap()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SaoSource {
    Left,
    Above,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleOffset {
    None,
    Band(usize, [i8; 4]),
    Edge(usize, [i8; 4]),
}

struct BSearchScratch {
    visited: std::cell::RefCell<BProbeVisited>,
    same_scores: std::cell::RefCell<SamePictureScores>,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
    compound_rows: std::cell::RefCell<b_grid_neon::CompoundRowCache>,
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

struct Picture<'a, T> {
    inter_reconstructions: InterReconstructions,
    b_search_scratch: BSearchScratch,
    coding_side: usize,
    planes: [Plane<'a, T>; 3],
    modes: FrameBuf<[u8; 4]>,
    depths: FrameBuf<u8>,
    depth: u8,
    b_seed: [BRegionSeed;2],
    b_coarse: Option<&'a CoarseBField>,
    p_seeds: [BRegionSeed; 2],
    p_coarse: Option<&'a CoarseBField>,
    p_camera: [Option<CameraMotion>; 2],
    #[cfg(r332_b_camera)]
    b_camera: [Option<CameraMotion>; 2],
    motion_flow: [Option<&'a MotionFlowField>; 2],
    extra_motion_flow: [Option<&'a MotionFlowField>; 2],
    flow_finalist: Option<FlowFinalist>,
    p_intra_modes: Option<(usize, i64)>,
    key_layout: Option<KeyLayout>,
    key_transform: Option<KeyTransformSearch>,
    intra_transform_depth: u8,
    intra_chroma_fit: Option<IntraChromaFit>,
    options: AdaptiveOptions,
    copies: Option<&'a [BlockCopies]>,
    shift: i8,
    split_scroll_edge: bool,
    allow_edge_search: bool,
    frame_motion: Option<FrameMotion<'a>>,
    boundary_motion: BoundaryMotion,
    use_inter_neighbours: bool,
    bidirectional: bool,
    bi_distance: Option<[[i32; 2]; 2]>,
    b_weight:i32,
    #[cfg(r356_single_reference)]
    existing_single_reference_price: Option<i64>,
    #[cfg(r345_b_skip_pool)]
    b_skip_policy: BSkipPolicy,
    #[cfg(r346_b_merge_dc)]
    dc_merge: Option<DcMergePolicy>,
    #[cfg(r386_merge_rate)]
    merge_rate: Option<MergeRateFit>,
    #[cfg(r386_merge_rate)]
    prefer_b_inter: Option<GuardedBInter>,
    skip_distortion: Option<SkipDistortion>,
    skip_error_budget: [i64; 3],
    b_skip_chroma_caps: Option<[i64; 2]>,
    b_skip_cb_first: bool,
    refine_intra: bool,
    refine_shared: bool,
    neutral_chroma: bool,
    reference: Option<&'a Reference>,
    older_reference: Option<&'a Reference>,
    bi:Option<[&'a Reference;2]>,
    extra_b: [Option<&'a Reference>; 2],
    b_spatial: FrameBuf<Option<BMotion>>,
    b_retry: Option<&'a BRetrySearch>,
    p_merge_count: usize,
    b_merge_count: usize,
    p_spatial: FrameBuf<Option<[PastMotion; 2]>>,
    p_distances: [i32; 2],
    qp_groups: Option<QpGroups<Quantization>>,
    qp_group_refits: u16,
    p_transform_probe: Option<PTransformProbe>,
    p_motion_hints: Option<&'static PartitionReplayFrame>,
    b_replay: Option<BReplayPicture>,
    b_gradient: Option<BGradientMotion>,
    #[cfg(r323_b_local_mean)]
    b_local_mean: Option<LocalBMeanSearch>,
    b_temporal: Option<BTemporalSeed>,
    colocated_motion: Option<ColocatedMotion<'a>>,
    search: ReferenceSearch,
    min_cu16: bool,
    rskip: Option<RskipPolicy>,
    gpu_motion: Option<&'a super::metal::GpuMotionField>,
    save_pool: Vec<[Vec<i16>; 3]>,
}

impl<'a, T: Copy> Picture<'a, T> {
    /// Create a worker-private `Picture` view sharing row-disjoint frame buffers for parallel WPP.
    ///
    /// # Safety
    /// The owning `Picture` must outlive all views, and concurrent workers must synchronize
    /// row-disjoint writes and upper-row reads via `WppSync`.
    unsafe fn borrow_wpp_view(&self) -> Self {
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

struct WppRefSink {
    planes: [FrameBuf<u8>; 3],
    known: FrameBuf<u16>,
    b_motion_history: FrameBuf<Option<BMotion>>,
}

impl WppRefSink {
    unsafe fn borrow_from(reference: &mut Reference) -> Self {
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

    unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            planes: std::array::from_fn(|i| unsafe { self.planes[i].borrow_shared() }),
            known: unsafe { self.known.borrow_shared() },
            b_motion_history: unsafe { self.b_motion_history.borrow_shared() },
        }
    }

    fn record<T>(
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
enum Tree {
    Leaf(Box<CodingUnit>),
    Copy(i8),
    Temporal(Box<TemporalUnit>),
    Split([Option<Box<Tree>>; 4]),
}

#[derive(Clone, Copy)]
enum TemporalPrediction {
    CoLocated,
    Filtered(Interpolation),
    ExtendedVertical(i8),
    ExtendedInteger([i16; 2]),
}

fn reference_row(y: usize, shift: i8, rows: usize) -> usize {
    y.saturating_add_signed(isize::from(shift)).min(rows - 1)
}

#[derive(Clone)]
struct TemporalPartition {
    luma: [Block; 4],
    vectors: [Vector; 2],
    motion_partition: bool,
}

#[derive(Clone)]
struct TemporalUnit {
    vector: Vector,
    older: bool,
    future: Vector,
    lists: u8,
    b_indices: [u8; 2],
    b_rectangles: Option<Box<BRectangles>>,
    blocks: [Block; 3],
    partition: Option<Box<TemporalPartition>>,
    transform: Option<Box<TransformTree>>,
    samples: [Vec<u8>; 3],
    errors: [i64; 3],
    cost: i64,
}

impl TemporalUnit {
    fn b_motion(&self) -> BMotion {
        BMotion { lists: self.lists, indices: self.b_indices, vectors: [self.vector, self.future] }
    }

    fn coded(&self) -> bool {
        self.partition.is_some() || self.transform.is_some() || self.blocks.iter().any(Block::coded)
    }

    fn consider_split_luma(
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

    fn low_error_and_rate(&self, side: usize, q: Quantization) -> bool {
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

    fn within_inter_budget(&self, intra: &CodingUnit, side: usize, q: Quantization) -> bool {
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
pub(super) struct Reference {
    planes: [Vec<u8>; 3],
    known: Vec<u16>,
    #[cfg(r325_reference_coverage)]
    full_coverage: bool,
    #[cfg(r326_luma_cache)]
    horizontal_luma: Option<std::sync::Arc<HorizontalLumaCache>>,
    // All known reconstructed chroma samples are 128, including after filters.
    neutral_chroma: bool,
    p_motion: Vec<Option<[PastMotion; 2]>>,
    p_motion_distances: [i32; 2],
    b_motion_history: Vec<Option<BMotion>>,
    b_motion_distances: [[i32; 2]; 2],
    colocated_field: Option<ColocatedField>,
    coarse_luma: std::sync::OnceLock<CoarseReferenceLuma>,
    source_luma_proxy: Vec<u8>,
}

impl Reference {
    pub(super) fn same_group_state(&self, other: &Self) -> bool {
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

    pub(super) fn luma(&self) -> &[u8] {
        &self.planes[0]
    }

    pub(super) fn planes(&self) -> [&[u8]; 3] {
        self.planes.each_ref().map(Vec::as_slice)
    }

    #[inline]
    fn predict_sparse_luma<const N: usize>(
        &self, filter: Interpolation, stride: usize, step: usize,
    ) -> [[i32; N]; N] {
        self.predict_sparse_luma_until(filter, stride, step, |_, _| true).unwrap()
    }

    #[inline]
    fn predict_sparse_luma_until<const N: usize>(
        &self, filter: Interpolation, stride: usize, step: usize, accept: impl FnMut(usize, &[i32; N]) -> bool,
    ) -> Option<[[i32; N]; N]> {
        #[cfg(r326_luma_cache)]
        if let Some(cached) = self.horizontal_luma.as_ref().and_then(|cache| cache.get(filter, &self.planes[0], stride, true)) {
            return filter.predict_cached_luma_until(cached, stride, step, accept);
        }
        filter.predict_sparse_internal_until(&self.planes[0], stride, step, accept)
    }

    fn colocated_motion(&self, [x, y]: [usize; 2], stride: usize, distance: i32) -> Option<Vector> {
        let cell = self.p_motion.get(y / MIN_CU * (stride / MIN_CU) + x / MIN_CU).copied().flatten()?;
        let motion = cell[usize::from(y % MIN_CU >= MIN_CU / 2)];
        let age = self.p_motion_distances[usize::from(motion.older)];
        (age != 0 && distance != 0).then(|| motion.vector.scale_distance(age, distance))
    }

    #[inline]
    pub(super) fn leaf_distortion(&self, source:&[u8], [w,h]:[usize;2], stride:usize) -> [u32;4] {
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

    pub(super) fn leaf_features(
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

    pub(super) fn blend(a: &Self, b: &Self, weight: u8) -> Self {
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

    fn blend_samples(&mut self, a: &Self, b: &Self, weight: u8) {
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

    pub(super) fn select_weight(a: &Self, b: &Self, source: &[u8], [width, height]: [usize; 2], stride: usize) -> u8 {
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

    fn new([width, height]: [usize; 2]) -> Self {
        let size = width * height;
        Self::with_raster(
            [vec![0; size], vec![0; size / 4], vec![0; size / 4]],
            vec![0; width.div_ceil(CTU) * height.div_ceil(CTU)],
        )
    }

    fn with_raster(planes: [Vec<u8>; 3], known: Vec<u16>) -> Self {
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

    fn contains(&self, [[x, y], [right, bottom]]: [[usize; 2]; 2], width: usize) -> bool {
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
    fn mark_coverage(&mut self, width: usize) {
        let rows = self.planes[0].len() / width;
        // Commit the shortcut only after every padded cell was reconstructed.
        self.full_coverage = false;
        self.full_coverage = self.contains([[0, 0], [width, rows]], width);
    }

    fn shifted_mask(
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

    fn record<T>(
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

    fn apply_sao<T>(&mut self, plane: &Plane<'_, T>, x: usize, y: usize, offset: SampleOffset) {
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

#[derive(Clone, Copy)]
struct IntraMode {
    value: u8,
    predicted: [u8; 3],
}

impl IntraMode {
    fn index(self) -> Option<usize> {
        self.predicted.iter().position(|&mode| mode == self.value)
    }

    fn bits(self) -> i64 {
        self.index().map_or(6, |i| if i == 0 { 2 } else { 3 })
    }

    fn write<const COUNT: bool>(self, cabac: &mut Cabac<'_, COUNT>) {
        if let Some(index) = self.index() {
            cabac.bypass(index != 0);
            if index != 0 {
                cabac.bypass(index == 2);
            }
        } else {
            let lower = self
                .predicted
                .iter()
                .filter(|&&mode| mode < self.value)
                .count();
            bypass_bits(cabac, usize::from(self.value) - lower, 5);
        }
    }
}

#[derive(Clone)]
enum LumaModes {
    Whole(IntraMode),
    Parts([IntraMode; 4]),
}

impl LumaModes {
    fn entries(&self) -> &[IntraMode] {
        match self {
            Self::Whole(mode) => std::slice::from_ref(mode),
            Self::Parts(modes) => modes,
        }
    }

    fn first(&self) -> u8 {
        self.entries()[0].value
    }

    fn corners(&self) -> [u8; 4] {
        match self {
            Self::Whole(mode) => [mode.value; 4],
            Self::Parts(modes) => modes.map(|mode| mode.value),
        }
    }
}

#[derive(Clone)]
struct CodingUnit {
    luma: LumaModes,
    explicit_chroma: Option<u8>,
    transform: TransformTree,
    cost: i64,
    errors: [i64; 3],
}

struct TransformCandidate {
    cost: i64,
    errors: [i64; 3],
    tree: TransformTree,
}

#[derive(Clone)]
enum TransformTree {
    Leaf([Option<Block>; 3]),
    Split {
        children: Box<[TransformTree; 4]>,
        chroma: [Option<Block>; 2],
    },
}

#[derive(Clone)]
struct Block {
    coefficients: Option<Coefficients>,
    scan: Scan,
    skip: bool,
}

#[derive(Clone)]
enum Coefficients {
    N4(CoeffBuf<4>),
    N8(CoeffBuf<8>),
    N16(CoeffBuf<16>),
    N32(CoeffBuf<32>),
}

impl Block {
    fn coded(&self) -> bool {
        self.coefficients.is_some()
    }

    fn write<const COUNT: bool>(
        &self,
        coder: &mut Cabac<'_, COUNT>,
        ctx: &mut ResidualContexts,
        luma: bool,
        transform_skip: bool,
    ) {
        let Some(coefficients) = &self.coefficients else {
            return;
        };
        macro_rules! write {
            ($levels:expr, $skip:expr) => {{
                let skip = $skip;
                if !COUNT && trace_residual_rates() {
                    trace_residual_written(ctx, coder.range(), $levels, luma, self.scan, skip);
                }
                ctx.write_block(coder, $levels, luma, self.scan, skip, false);
            }};
        }
        match coefficients {
            Coefficients::N4(values) => write!(values, transform_skip.then_some(self.skip)),
            Coefficients::N8(values) => write!(values, None),
            Coefficients::N16(values) => write!(values, None),
            Coefficients::N32(values) => write!(values, None),
        }
    }
}

impl TransformTree {
    fn mark_edges(&self, edges: &mut DeblockEdges, x: usize, y: usize, side: usize) {
        if let Self::Split { children, .. } = self {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                child.mark_edges(edges, x + dx * half, y + dy * half, half);
            }
        } else {
            edges.mark(x, y, side);
        }
    }

    fn coded(&self, component: usize) -> bool {
        match self {
            Self::Leaf(blocks) => blocks[component].as_ref().is_some_and(Block::coded),
            Self::Split { children, chroma } => {
                (component != 0 && chroma[component - 1].as_ref().is_some_and(Block::coded))
                    || children.iter().any(|child| child.coded(component))
            }
        }
    }

    fn mark_inter_edges(&self, edges: &mut DeblockEdges, x: usize, y: usize, side: usize,
                        unit: &TemporalUnit, bidirectional: bool) {
        if let Self::Split { children, .. } = self {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                child.mark_inter_edges(edges, x + dx * half, y + dy * half, half, unit, bidirectional);
            }
        } else {
            edges.mark(x, y, side);
            edges.record_prediction(x, y, side, Some(unit.vector), self.coded(0), unit.older);
            if bidirectional { edges.record_b(x, y, side, unit.b_motion()); }
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    fn index(&self, x: usize, y: usize) -> usize {
        (y / MIN_CU) * (self.planes[0].stride / MIN_CU) + x / MIN_CU
    }

    fn intra_mode_at(&self, x: usize, y: usize) -> u8 {
        // Each 8×8 cell keeps the luma modes of its four 4×4 corners.
        let corner = ((y & 4) >> 1) | ((x & 4) >> 2);
        self.modes[self.index(x, y)][corner]
    }

    fn block_copies(&self, x: usize, y: usize) -> BlockCopies {
        self.copies.map_or_else(BlockCopies::default, |map| {
            map[ctu_index(x, y, self.planes[0].stride)]
        })
    }

    fn repeats_block(&self, x: usize, y: usize) -> bool {
        self.block_copies(x, y).still & (1 << cell_shift(x, y)) != 0
    }

    fn scroll_copy(&self, [x, y]: [usize; 2], side: usize, original: i8, merge: Vector) -> i8 {
        if !self.neutral_chroma || self.search != ReferenceSearch::TrackedScroll {
            return original;
        }
        let Some(reference) = self.reference else {
            return original;
        };
        let luma = &self.planes[0];
        let area = region_mask(x, y, side);
        if x + side > luma.width
            || y + side > luma.height
            || reference.known[ctu_index(x, y, luma.stride)] & area != area
            || reference.shifted_mask(x, y, side, self.shift, [luma.stride, luma.rows]) != area
        {
            return original;
        }
        let shifted_y = y.wrapping_add_signed(isize::from(self.shift));
        let mut loss_delta = 0;
        let mut identical = true;
        for dy in 0..side {
            let still_start = (y + dy) * luma.stride + x;
            let shifted_start = (shifted_y + dy) * luma.stride + x;
            let still = &reference.planes[0][still_start..still_start + side];
            let shifted = &reference.planes[0][shifted_start..shifted_start + side];
            if still == shifted {
                continue;
            }
            identical = false;
            let source_start = (y + dy) * luma.width + x;
            let source = &luma.source[source_start..source_start + side];
            // Squared error of the still predictor minus the shifted predictor.
            loss_delta += source
                .iter()
                .zip(still)
                .zip(shifted)
                .map(|((&source, &still), &shifted)| {
                    let [a, b, c] = [source.into(), i32::from(still), i32::from(shifted)];
                    (c - b) * (2 * a - b - c)
                })
                .sum::<i32>();
        }
        // The original copy is exact before compression. Compare decoded
        // samples instead. A matching merge vector costs less to signal
        // when both alternatives reconstruct exactly the same samples.
        if identical && merge == Vector::ZERO {
            0
        } else if identical && merge == Vector::vertical(self.shift) || loss_delta > 0 {
            self.shift
        } else if loss_delta < 0 {
            0
        } else {
            original
        }
    }

    fn tree(&mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>) -> Tree {
        self.tree_with_mode_comparison(x, y, side, q, parent, None, None)
    }

    fn tree_with_mode_comparison(
        &mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>,
        comparison: Option<AnchorModeComparison<'_>>,
        tree_rate: Option<TreeRateComparison<'_>>,
    ) -> Tree {
        let mut tree = self.choose_tree(x, y, side, q, parent, comparison, tree_rate);
        if self.qp_groups.is_some() {
            self.refit_quantization_group([x,y],side,q,&mut tree);
        }
        if !self.b_spatial.is_empty() && !matches!(tree, Tree::Split(_)) {
            let motion = match &tree {
                Tree::Copy(_) => Some(BMotion::COLOCATED),
                Tree::Temporal(unit) => Some(unit.b_motion()),
                _ => None,
            };
            // A rejected split may have written trial child decisions. The
            // chosen leaf replaces the whole area before the next search.
            for row in (y..y + side).step_by(MIN_CU) {
                let start = self.index(x, row);
                self.b_spatial[start..start + side / MIN_CU].fill(motion);
            }
        }
        if !self.p_spatial.is_empty() && !matches!(tree, Tree::Split(_)) {
            let motion = match &tree {
                Tree::Copy(shift) => Some([PastMotion { vector: Vector::vertical(*shift), older: false }; 2]),
                Tree::Temporal(unit) => {
                    let vectors = unit.partition.as_ref().filter(|partition| partition.motion_partition)
                        .map_or([unit.vector; 2], |partition| partition.vectors);
                    Some(vectors.map(|vector| PastMotion { vector, older: unit.older }))
                }
                _ => None,
            };
            for row in (y..y + side).step_by(MIN_CU) {
                let start = self.index(x, row);
                self.p_spatial[start..start + side / MIN_CU].fill(motion);
            }
        }
        tree
    }

    fn choose_tree(
        &mut self, x: usize, y: usize, side: usize, q: Quantization, parent: Option<BMotion>,
        comparison: Option<AnchorModeComparison<'_>>,
        tree_rate: Option<TreeRateComparison<'_>>,
    ) -> Tree {
        let area = region_mask(x, y, side);
        let copies = self.block_copies(x, y);
        let still = copies.still & area;
        let shifted = copies.shifted & area;
        let split_for_reuse = (still | shifted) != 0 && still != area && shifted != area;
        if x + side > self.planes[0].stride || y + side > self.planes[0].rows || split_for_reuse {
            let half = side / 2;
            return Tree::Split(CHILDREN.map(|(dx, dy)| {
                let (x, y) = (x + dx * half, y + dy * half);
                (x < self.planes[0].stride && y < self.planes[0].rows)
                    .then(|| Box::new(self.tree(x, y, half, self.child_quantization([x, y], side, q), parent)))
            }));
        }
        let depth = (CTU / side).ilog2() as u8;
        if still == area || shifted == area {
            // Constrained intra prediction excludes these inter samples.
            self.mark(x, y, side, [1; 4], depth);
            let shift = if still == area { 0 } else { self.shift };
            if let Some(unit) = self
                .reference
                .filter(|_| self.search == ReferenceSearch::ScrollStart)
                .and_then(|reference| {
                    self.make_temporal(reference, [x, y], side, Vector::vertical(shift), q)
                })
            {
                return Tree::Temporal(Box::new(unit));
            }
            if self.use_inter_neighbours {
                debug_assert_eq!(shift, 0);
                self.write_inter_neighbours([x, y], side, None);
            }
            return Tree::Copy(shift);
        }
        if self.use_inter_neighbours && self.reference.is_some()
            && let Some(_errors) = self.copy_error_budget(x, y, side, q)
        {
            self.mark(x, y, side, [1; 4], depth);
            #[cfg(r386_merge_rate)]
            if let Some(fit) = self.merge_rate.filter(|fit| fit.mode & 1 != 0)
                && let Some(unit) = self.fit_zero_copy([x, y], side, q, _errors, fit)
            {
                self.write_inter_neighbours([x, y], side, Some(&unit));
                return Tree::Temporal(Box::new(unit));
            }
            self.write_inter_neighbours([x, y], side, None);
            return Tree::Copy(0);
        }
        let early_skip = if self.bidirectional && b_early_skip_percent() != 0 {
            self.try_b_merge_skip([x, y], side, q)
        } else if !self.p_spatial.is_empty() && past_search().mode & 4 != 0 {
            self.try_early_p_skip([x, y], side, q)
        } else {
            None
        };
        if let Some(unit) = early_skip {
            self.mark(x, y, side, [1; 4], depth);
            self.write_inter_neighbours([x, y], side, Some(&unit));
            return Tree::Temporal(Box::new(unit));
        }
        let mut temporal = self.temporal_unit(x, y, side, q, parent).map(|unit| {
            let unit = if let Some(older) = self.older_reference {
                self.consider_older_reference(older, [x, y], side, q, unit)
            } else {
                unit
            };
            let unit = if !self.p_spatial.is_empty() {
                self.consider_p_merge([x, y], side, q, unit)
            } else {
                unit
            };
            let unit = if cfg!(r304_p_hints) && self.p_motion_hints.is_some() {
                self.try_p_motion_hints([x, y], side, q, unit)
            } else {
                unit
            };
            let mut unit = self.same_motion_skip([x, y], side, q, &unit).unwrap_or(unit);
            #[cfg(r345_b_skip_pool)]
            if let Some(skip) = self.try_b_skip_against_coded([x, y], side, q, &unit) {
                unit = skip;
            }
            #[cfg(r346_b_merge_dc)]
            if let Some(simpler) = self.try_dc_merge([x, y], side, q, &unit) {
                unit = simpler;
            }
            #[cfg(r386_merge_rate)]
            if let Some(fit) = self.merge_rate.filter(|fit| fit.mode & 2 != 0)
                && let Some(simpler) = self.fit_zero_motion([x, y], side, q, &unit, fit)
            {
                unit = simpler;
            }
            if !self.bidirectional && self.p_distances[0] > 0 && defer_p_transform() {
                let reference = if unit.older { self.older_reference } else { self.reference };
                if let Some(reference) = reference {
                    self.try_p_inter_split(&mut unit, reference, [x, y], side, q);
                }
            }
            self.refit_short_chroma([x, y], side, q, &mut unit);
            unit
        });
        let inexpensive_temporal = temporal.as_ref().is_some_and(|unit| unit.low_error_and_rate(side, q));
        let check_coded = comparison.is_some_and(|c| c.policy.check_coded)
            && temporal.as_ref().is_some_and(TemporalUnit::coded);
        if inexpensive_temporal && !check_coded {
            self.mark(x, y, side, [1; 4], depth);
            let unit = temporal.unwrap();
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(&unit));
            }
            return Tree::Temporal(Box::new(unit));
        }
        let left = if x == 0 {
            1
        } else {
            self.intra_mode_at(x - 1, y)
        };
        let top = if y % self.coding_side == 0 {
            1
        } else {
            self.intra_mode_at(x, y - 1)
        };
        let mpm = most_probable(left, top);
        let inter_only = self.bidirectional && b_inter_only();
        #[cfg(r386_merge_rate)]
        let inter_only = inter_only || self.prefer_b_inter.is_some_and(|policy| {
            temporal.as_ref().is_some_and(|unit| policy.admits(side, unit.errors))
        });
        let mut intra = (!(inter_only && temporal.is_some())).then(|| self.unit(x, y, side, mpm, q));
        let prefer_temporal = inexpensive_temporal || temporal.as_ref().is_some_and(|candidate| {
            let Some(intra) = intra.as_ref() else { return true; };
            if candidate.cost >= intra.cost {
                return false;
            }
            let no_extra_error = if self.search == ReferenceSearch::FineMotion {
                // All errors are sums, so chroma already contributes fewer
                // samples in 4:2:0. Give luma extra weight for camera motion.
                let distortion = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
                distortion(candidate.errors) <= distortion(intra.errors)
            } else {
                candidate
                    .errors
                    .into_iter()
                    .zip(intra.errors)
                    .all(|(inter, intra)| inter <= intra)
            };
            no_extra_error
                || self.use_inter_neighbours && (
                    candidate.within_inter_budget(intra, side, q)
                        || self.admit_anchor_inter([x, y], side, q, candidate, intra)
                )
        });
        let prefer_temporal = comparison.map_or(prefer_temporal, |comparison| {
            self.compare_anchor_mode([x, y], side, q, &mut temporal, &mut intra, prefer_temporal, comparison)
        });
        let temporal = temporal.filter(|_| prefer_temporal);
        let (unsplit_cost, mode) = if let Some(unit) = &temporal {
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(unit));
            } else {
                self.clear(x, y, side);
            }
            (unit.cost, [1; 4])
        } else {
            let intra = intra.as_ref().unwrap();
            (intra.cost, intra.luma.corners())
        };
        let area = (side * side) as i64;
        let previous_cutoff = q.lambda * area / 3;
        let below_old_cutoff = unsplit_cost < previous_cutoff;
        let p_split = (self.p_distances[0] > 0).then(p_child_split).flatten();
        let split_rate = if below_old_cutoff && self.bidirectional {
            b_cu_split_rate(side, temporal.as_ref())
        } else if below_old_cutoff && !self.p_spatial.is_empty() {
            p_split.filter(|_| temporal.as_ref().is_some_and(|unit| {
                unit.transform.as_ref().map_or(unit.blocks[0].coded(), |tree| tree.coded(0))
            })).map_or_else(|| if side == CTU { p_root_split_rate() } else { 3 },
                |policy| if side == CTU { policy.root } else { policy.child })
        } else { 3 };
        let child_parent = if p_split.is_some() {
            temporal.as_ref().filter(|unit| !unit.older).map(TemporalUnit::b_motion).or(parent)
        } else {
            parent.or_else(|| {
                (self.bidirectional && below_old_cutoff && split_rate != 3 && b_child_search_radius() != 0)
                    .then(|| temporal.as_ref().map(TemporalUnit::b_motion)).flatten()
            })
        };
        self.mark(x, y, side, mode, depth);
        let below_split_cutoff = !self.options.still_exact_rate && unsplit_cost < q.lambda * area / split_rate;
        let expanded = tree_rate.and_then(|trial| trial.policy.expanded).is_some_and(|setting| {
            side == CTU && below_split_cutoff && setting.bidirectional == self.bidirectional
                && (self.bidirectional || self.p_distances[0] > 0)
                && temporal.as_ref().is_some_and(TemporalUnit::coded)
                && unsplit_cost >= q.lambda * area / setting.rate_divisor
        });
        let can_reuse_temporal = temporal.is_some() && !expanded;
        let has_temporal = temporal.is_some();
        let temporal_uncoded = temporal.as_ref().is_some_and(|unit| !unit.coded());
        let leaf = |penalty| match temporal {
            Some(mut unit) => {
                unit.cost += penalty;
                Tree::Temporal(Box::new(unit))
            }
            None => {
                let mut intra = intra.take().unwrap();
                intra.cost += penalty;
                Tree::Leaf(Box::new(intra))
            }
        };
        let min_cu = if self.min_cu16 { 16 } else { MIN_CU };
        if side <= min_cu || below_split_cutoff && !expanded {
            return leaf(0);
        }
        // Wave 1 (recursive early-skip): skip recursive CU splits on
        // zero-residual (CBF == 0) or low-edge-density inter blocks.
        if !expanded
            && has_temporal
            && let Some(policy) = self.rskip
        {
            if side == 16 {
                let cbf_skip = temporal_uncoded
                    && policy.cbf_divisor > 0
                    && unsplit_cost < q.lambda * area * i64::from(policy.cbf_divisor);
                let edge_skip = !cbf_skip
                    && policy.edge_threshold > 0
                    && unsplit_cost < q.lambda * area / 2
                    && self.block_edge_density(x, y, side) < policy.edge_threshold;
                if cbf_skip || edge_skip {
                    return leaf(0);
                }
            } else if side == 32
                && temporal_uncoded
                && policy.edge_threshold > 0
                && self.block_edge_density(x, y, side) * 2 < policy.edge_threshold
            {
                return leaf(0);
            }
        }
        let tree_rate = tree_rate.filter(|trial| trial.policy.expanded.is_none() || expanded);
        let reuse = split_inter_reconstruction_reuse().filter(|_| can_reuse_temporal);
        let mut unsplit = if reuse.is_some() {
            std::array::from_fn(|_| Vec::new())
        } else {
            self.take_saved()
        };
        if let Some(trace) = reuse {
            if trace {
                eprintln!("R381_INTER_RECON\t{side}\t{x}\t{y}");
            }
        } else {
            self.save(x, y, side, &mut unsplit);
        }
        self.clear(x, y, side);
        let half = side / 2;
        let small_cu_price = self.key_layout.filter(|_| half == MIN_CU)
            .map_or(0, |policy| policy.small_cu_price);
        let maximum_split_cost = tree_rate.map_or(unsplit_cost, |trial| {
            unsplit_cost + unsplit_cost * trial.policy.search_slack_percent / 100
        });
        let mut split_cost = q.lambda * (3 + small_cu_price);
        let children = CHILDREN.map(|(dx, dy)| {
            if split_cost >= maximum_split_cost {
                return None;
            }
            let xy = [x + dx * half, y + dy * half];
            let child_q = self.child_quantization(xy, side, q);
            let tree = self.tree(xy[0], xy[1], half, child_q, child_parent);
            let cost = tree.cost();
            split_cost += if child_q.lambda == q.lambda { cost } else {
                let distortion=tree.distortion();
                distortion+(cost-distortion)*q.lambda/child_q.lambda
            };
            Some(Box::new(tree))
        });
        let split_preferred = split_cost < unsplit_cost;
        let parent = if let Some(trial) = tree_rate.filter(|_| children.iter().all(Option::is_some)) {
            let mut parent = leaf(if expanded { 0 } else { q.lambda });
            let mut split = Tree::Split(children);
            let keep_split = if expanded {
                self.compare_expanded_split([x, y], q, &mut parent, &mut split, trial, &unsplit[0])
            } else {
                self.compare_tree_rate([x, y], q, &mut parent, &mut split, split_preferred, trial)
            };
            if keep_split {
                if reuse.is_none() {
                    self.recycle_saved(unsplit);
                }
                return split;
            }
            parent
        } else {
            if split_preferred {
                if reuse.is_none() {
                    self.recycle_saved(unsplit);
                }
                return Tree::Split(children);
            }
            leaf(if expanded { 0 } else { q.lambda })
        };
        if reuse.is_some() {
            // A temporal candidate owns the samples that were already in
            // the picture before split search. Restore them from the winner.
            let Tree::Temporal(unit) = &parent else { unreachable!() };
            if self.use_inter_neighbours {
                self.write_inter_neighbours([x, y], side, Some(unit));
            } else {
                self.clear(x, y, side);
            }
        } else {
            self.restore(x, y, side, &unsplit);
            self.recycle_saved(unsplit);
        }
        self.mark(x, y, side, mode, depth);
        parent
    }

    /// Mean central-difference luma edge magnitude (`|dx| + |dy|`) over the inner
    /// `(side - 2) x (side - 2)` samples of a `side x side` CU.
    fn block_edge_density(&self, x: usize, y: usize, side: usize) -> u32 {
        let plane = &self.planes[0];
        if side < 4 || x + side > plane.width || y + side > plane.height {
            return u32::MAX;
        }
        let w = plane.width;
        let src = plane.source;
        let mut sum = 0u32;
        for row in (y + 1)..(y + side - 1) {
            let above = (row - 1) * w;
            let mid = row * w;
            let below = (row + 1) * w;
            for col in (x + 1)..(x + side - 1) {
                let dx = src[mid + col + 1].into().abs_diff(src[mid + col - 1].into());
                let dy = src[below + col].into().abs_diff(src[above + col].into());
                sum += dx + dy;
            }
        }
        let count = ((side - 2) * (side - 2)) as u32;
        sum / count.max(1)
    }

    fn write_inter_neighbours(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        unit: Option<&TemporalUnit>,
    ) {
        let previous = &self.reference.unwrap().planes;
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, plane) in self.planes[..channels].iter_mut().enumerate() {
            let sub = usize::from(component != 0);
            let [x, y, side] = [x, y, side].map(|v| v >> sub);
            for row in 0..side {
                let offset = (y + row) * plane.stride + x;
                let from = match unit {
                    Some(unit) => &unit.samples[component][row * side..(row + 1) * side],
                    None => &previous[component][offset..offset + side],
                };
                for (sample, &recon) in plane.reconstructed[offset..offset + side]
                    .iter_mut()
                    .zip(from)
                {
                    *sample = i16::from(recon);
                }
            }
        }
    }

    fn mark(&mut self, x: usize, y: usize, side: usize, modes: [u8; 4], depth: u8) {
        for row in (y..y + side).step_by(MIN_CU) {
            let start = self.index(x, row);
            self.modes[start..start + side / MIN_CU].fill(modes);
            self.depths[start..start + side / MIN_CU].fill(depth + u8::from(self.coding_side == WIDE_CTU && side <= CTU));
        }
    }

    fn copy_error_budget(
        &self, x: usize, y: usize, side: usize, q: Quantization,
    ) -> Option<[i64; 3]> {
        let [luma, color, bias] = self.skip_error_budget;
        if luma == 0 { return None; }
        let previous = &self.reference.unwrap().planes;
        let mut errors = [0; 3];
        for (component, output) in errors.iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let plane = &self.planes[component];
            let x = x >> shift;
            let y = y >> shift;
            let side = side >> shift;
            let n = (side * side) as i64;
            let scale = i64::from(q.scale[component]);
            let budget = if shift == 0 { luma } else { color };
            let limit = (n * scale * scale) / (4096 * budget.max(1));
            let limit = self.b_skip_plane_limit(limit, side, component);
            let guard = self.skip_distortion;
            let limit = guard.map_or(limit, |policy| policy.limit(limit, side, shift != 0));
            let difference = |dx, dy| plane.original(x + dx, y + dy)
                - i32::from(previous[component][(y + dy) * plane.stride + x + dx]);
            let (error, dc_error) = if let Some(policy) = guard {
                policy.measure(side, shift != 0, limit, difference)?
            } else {
                let mut error = 0;
                let mut dc = 0;
                for dy in 0..side {
                    for dx in 0..side {
                        let delta = i64::from(difference(dx, dy));
                        error += delta * delta;
                        if error > limit { return None; }
                        dc += delta;
                    }
                }
                (error, dc)
            };
            if bias > 0 && dc_error * dc_error > limit * n / bias { return None; }
            *output = error;
        }
        Some(errors)
    }

    fn temporal_unit(
        &self,
        x: usize,
        y: usize,
        side: usize,
        q: Quantization,
        parent: Option<BMotion>,
    ) -> Option<TemporalUnit> {
        let reference = self.reference?;
        let luma = &self.planes[0];
        if self.search == ReferenceSearch::TrackedScroll {
            // Exact copies have already been selected. Try the same shift
            // for small blocks changed by antialiasing or redraws.
            if side > 16 {
                return None;
            }
            let source_y = y as isize + isize::from(self.shift);
            if source_y < 0 || source_y as usize + side > luma.rows {
                return self.scroll_edge(reference, x, y, side, q);
            }
            let ry = source_y as usize;
            if !reference.contains([[x, ry], [x + side, ry + side]], luma.stride) {
                return None;
            }
            let mut sad = 0;
            for row in (0..side).step_by(2) {
                for col in (0..side).step_by(2) {
                    let predicted = reference.planes[0][(ry + row) * luma.stride + x + col];
                    sad += luma
                        .original(x + col, y + row)
                        .abs_diff(i32::from(predicted));
                }
            }
            return (sad <= 9 * (side * side / 4) as u32)
                .then(|| {
                    self.make_temporal(reference, [x, y], side, Vector::vertical(self.shift), q)
                })
                .flatten();
        }
        let area = region_mask(x, y, side);
        if reference.known[ctu_index(x, y, luma.stride)] & area != area {
            return None;
        }
        let mut sad = 0;
        for row in (y..y + side).step_by(2) {
            for col in (x..x + side).step_by(2) {
                let predicted = reference.planes[0][row * luma.stride + col];
                sad += luma.original(col, row).abs_diff(i32::from(predicted));
            }
        }
        let mut stationary = if self.use_inter_neighbours || sad <= (side * side * 2) as u32 {
            self.make_temporal(reference, [x, y], side, Vector::ZERO, q)
        } else {
            None
        };
        if let (Some(references), Some(old)) = (self.bi, stationary.as_mut()) {
            let preflight = if old.coded() && !old.low_error_and_rate(side,q)
                && self.flow_finalist.is_some_and(|policy| policy.preflight)
            {
                self.independent_b_flow(references,[x,y],side,q,old,None)
                    .filter(|unit| unit.low_error_and_rate(side,q))
            } else { None };
            let early_flow = preflight.is_some();
            if let Some(unit) = preflight {
                *old = unit;
            }
            let searched = bm_features()!=0 && !old.low_error_and_rate(side,q);
            let audit = self.b_replay.as_ref().and_then(|replay| {
                replay.candidates([x,y],side,self.bi_distance.unwrap(),searched)
            });
            if searched {
                if let Some(unit)=self.motion_b(references,[x,y],side,q,old,parent,audit.as_ref()) {
                    *old = unit;
                }
            }
            let gradient = self.b_gradient.filter(|policy| side >= policy.minimum_side);
            if old.coded() {
                if !gradient.is_some_and(|policy| policy.replace) {
                    if let Some(unit) = self.refine_b_exact(references, [x, y], side, q, old, audit.as_ref()) {
                        *old = unit;
                    }
                }
                #[cfg(r323_b_local_mean)]
                if let Some(unit) = self.refine_local_b_mean(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_centered_b(references, [x, y], side, q, old, audit.as_ref()) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_anchor_motion(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = self.refine_anchor_pair(references, [x, y], side, q, old) {
                    *old = unit;
                }
                if let Some(unit) = gradient.filter(|p| !p.inside_shortlist)
                    .and_then(|policy| self.gradient_b_motion(references,[x,y],side,q,old,policy)) {
                    *old = unit;
                }
                if let Some(unit) = self.b_temporal.and_then(|p| {
                    self.temporal_b_finalist(references, [x,y], side, q, old, p, audit.as_ref())
                }) {
                    *old = unit;
                }
                if self.flow_finalist.is_some() && !early_flow {
                    if let Some(unit) = self.independent_b_flow(references,[x,y],side,q,old,audit.as_ref()) {
                        *old = unit;
                    }
                }
                let selected = self.selected_b_references(references, old.b_indices);
                self.split_b_transform(selected, [x,y], side, q, old);
            }
            if let Some(trial) = audit.as_ref().and_then(|audit| {
                self.test_b_replay(references,[x,y],side,q,old,searched,audit)
            }) {
                *old = trial;
            }
            #[cfg(r356_single_reference)]
            if old.coded() && old.lists == 3
                && let Some(price) = self.existing_single_reference_price
                && let Some(motion) = self.exact_b_single_candidate::<8>(
                    references, [x, y], side, q, old.b_motion(), [[None; 2]; 2], 0, price)
            {
                let selected = self.selected_b_references(references, motion.indices);
                let trial = self.solve_b_motion(selected, [x, y], side, q, old, motion, true, old.cost);
                #[cfg(r357_compound_refit)]
                if early_reference_trace() {
                    eprintln!("R357_EARLY_SOLVE\t{x}\t{y}\t{side}\t{}\t{}\t{:?}", motion.lists, old.cost,
                        trial.as_ref().map(|unit| unit.cost));
                }
                if let Some(trial) = trial {
                    *old = trial;
                }
            }
        }
        let quiet_motion = if !self.bidirectional && self.p_distances[0] > 0 {
            let (min_side, depth) = quiet_anchor_search();
            if side >= min_side && stationary.as_ref().is_some_and(|unit| {
                unit.transform.as_deref().map_or(unit.blocks[0].coded(), |tree| tree.coded(0))
            }) {
                depth
            } else {
                0
            }
        } else {
            0
        };
        if self.bidirectional || !matches!(
            self.search,
            ReferenceSearch::LocalMotion | ReferenceSearch::FineMotion
        ) || (quiet_motion == 0 && sad < (side * side / 3) as u32)
            || (quiet_motion < 2 && stationary.as_ref()
                .is_some_and(|unit| unit.low_error_and_rate(side, q)))
        {
            return stationary;
        }
        let [budget, bias, radius, metric, gate] = p_motion_config();
        if budget > 0 && self.use_inter_neighbours && !self.bidirectional {
            let ranked = if wide_model() {
                self.dense_motion_candidates(reference, [x,y], side, budget as usize, radius as i16, parent)
            } else {
                self.rank_p_motion(reference, x, y, side, [budget, bias, radius, metric, gate])
            };
            let weighted = |[y,cb,cr]: [i64;3]| 2*y+cb+cr;
            let mut best = stationary;
            for v in ranked {
                let Some(shifted) = self.make_temporal(reference, [x,y], side, v, q) else {continue};
                if best.as_ref().is_none_or(|current| shifted.cost < current.cost)
                    && best.as_ref().is_none_or(|current| {
                        shifted.errors[0]*100 <= current.errors[0]*(100+gate)
                            && weighted(shifted.errors)*100 <= weighted(current.errors)*(100+gate)
                    })
                {
                    best = Some(shifted);
                }
            }
            return best;
        }
        let displaced = if self.search == ReferenceSearch::FineMotion || self.use_inter_neighbours {
            self.search_motion::<true>(reference, x, y, side)
        } else {
            self.search_motion::<false>(reference, x, y, side)
        };
        let shifted =
            displaced.and_then(|vector| self.make_temporal(reference, [x, y], side, vector, q));
        if let Some(candidate) = shifted {
            if stationary.as_ref().is_none_or(|co| {
                candidate.cost < co.cost
                    && if self.use_inter_neighbours {
                        let total = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
                        candidate.errors[0] <= co.errors[0]
                            && total(candidate.errors) <= total(co.errors)
                    } else {
                        candidate
                            .errors
                            .into_iter()
                            .zip(co.errors)
                            .all(|(a, b)| a <= b)
                    }
            }) {
                return Some(candidate);
            }
        }
        stationary
    }

    fn motion_b(&self, refs:[&Reference;2], [x,y]:[usize;2], side:usize,
                q:Quantization, old:&TemporalUnit, parent: Option<BMotion>, audit: Option<&BSearchAudit>) -> Option<TemporalUnit> {
        let luma=&self.planes[0];
        let step=(side/bsearch_grid()).max(1);
        let half=step/2;
        let step_count=side/step;
        let [metric,_]=bsearch_metric();
        let fast_satd = metric == 2 && (step_count == 4 || step_count == 8) && b_fixed_satd();
        let limited_satd = metric == 2 && (step_count == 4 || step_count == 8) && bounded_b_satd();
        // Source and candidate positions share the same fixed sampling grid.
        let mut source = [[0i32; 8];8];
        if cfg!(r175_b_grid_setup) && x + side <= luma.width && y + side <= luma.height {
            for (dest, dy) in source.iter_mut().zip((half..side).step_by(step)) {
                let at = (y + dy) * luma.width + x;
                for (value, sample) in dest.iter_mut().zip(luma.source[at + half..at + side].iter().step_by(step)) {
                    *value = (*sample).into();
                }
            }
        } else {
            for (j,dy) in (half..side).step_by(step).enumerate() {
                for (i,dx) in (half..side).step_by(step).enumerate() {
                    source[j][i]=luma.original(x+dx,y+dy);
                }
            }
        }
        let cache = (cache_b_prediction_grid() && metric == 2 && (step_count == 4 || step_count == 8))
            .then(|| std::cell::RefCell::new(Box::new([BGridCache::new(), BGridCache::new()])));
        let fewer_taps = simple_b_interpolation();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_satd = limited_satd && matches!(step, 1 | 2 | 4) && neon_b_grid();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_squared = metric == 1 && matches!(step_count, 4 | 8)
            && matches!(step, 1 | 2 | 4) && neon_b_grid();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_source = (neon_satd || neon_squared)
            .then(|| source.map(|row| row.map(|sample| sample as i16)));
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
        let compound_rows = (neon_satd && cache.is_none() && step_count == 8
            && crate::preset::hot_tuning().compound_rows())
            .then(|| {
                self.b_search_scratch.compound_rows.borrow_mut().reset();
                &self.b_search_scratch.compound_rows
            });
        let [motion_x, motion_y] = self.motion_position([x, y], false);
        let search_height = self.motion_height(false);
        let center = (motion_x + side <= luma.stride && motion_y + side <= search_height)
            .then_some((motion_x, motion_y, 0, 0, [16, 0, 0, 0]));
        let cached_refs_y = refs.map(|reference| self.motion_reference(reference).luma());
        let sampled_score = |references: [&Reference; 2], lists: u8, pair: [Vector; 2], cutoff: u32| -> Option<u32> {
            let main = std::ptr::eq(references[0], refs[0]) && std::ptr::eq(references[1], refs[1]);
            let refs_y = if main {
                cached_refs_y
            } else {
                references.map(|reference| self.motion_reference(reference).luma())
            };
            let prepare=|v:Vector| {
                if cfg!(r175_b_grid_setup) && v == Vector::ZERO {
                    return center;
                }
                let rx=motion_x.checked_add_signed(isize::from(v.x >> 2))?;
                let ry=motion_y.checked_add_signed(isize::from(v.y >> 2))?;
                let fx=i32::from(v.x & 3);
                let fy=i32::from(v.y & 3);
                let hx=usize::from(fx!=0);
                let hy=usize::from(fy!=0);
                if rx+side+hx>luma.stride || ry+side+hy>search_height {return None;}
                let [a,b,c,d]=[(4-fx)*(4-fy),fx*(4-fy),(4-fx)*fy,fx*fy];
                Some((rx,ry,hx,hy*luma.stride,[a,b,c,d]))
            };
            let (Some(a), Some(b)) = (prepare(pair[0]), prepare(pair[1])) else {
                return boundary_grid_score(&source, refs_y, [luma.stride, search_height],
                    [motion_x, motion_y], side, step, lists, pair, self.b_weight,
                    self.boundary_motion.margin, metric, cutoff);
            };
            let sample=|r,c,(rx,ry,hx,dy,[a,b,c0,d]):(usize,usize,usize,usize,[i32;4]),s:&[u8]| {
                let at=(ry+r)*luma.stride+rx+c;
                if fewer_taps {
                    match (hx != 0, dy != 0) {
                        (false, false) => return i32::from(s[at]) << 4,
                        (false, true) => return a * i32::from(s[at]) + c0 * i32::from(s[at + dy]),
                        (true, false) => return a * i32::from(s[at]) + b * i32::from(s[at + hx]),
                        (true, true) => {}
                    }
                }
                a*i32::from(s[at])+b*i32::from(s[at+hx])
                  +c0*i32::from(s[at+dy])+d*i32::from(s[at+dy+hx])
            };
            if let Some(cache) = cache.as_ref().filter(|_| main) {
                let mut grids = cache.borrow_mut();
                let [past, future] = &mut **grids;
                let build = |index: usize, prepared| {
                    let mut grid = [[0u16; 8]; 8];
                    for (y, row) in grid[..step_count].iter_mut().enumerate() {
                        for (x, value) in row[..step_count].iter_mut().enumerate() {
                            *value = sample(half + y * step, half + x * step, prepared, refs_y[index]) as u16;
                        }
                    }
                    grid
                };
                let past = (lists & 1 != 0).then(|| past.grid(pair[0], || build(0, a)));
                let future = (lists & 2 != 0).then(|| future.grid(pair[1], || build(1, b)));
                return Some(cached_b_satd(&source, past, future, self.b_weight, step_count));
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if neon_squared {
                return b_grid_neon::squared_score(neon_source.as_ref().unwrap(), refs_y,
                    luma.stride, [a, b], self.b_weight, lists, step, step_count, cutoff);
            }
            if limited_satd {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                if let Some(source) = &neon_source {
                    #[cfg(r401_shared_grid_list)]
                    let alias = lists == 3 && pair[0] == pair[1] && std::ptr::eq(refs_y[0], refs_y[1]);
                    #[cfg(not(r401_shared_grid_list))]
                    let alias = false;
                    // Both legs interpolate the same samples when `alias` is true;
                    // their weights sum to 16, rounding identically to unit-weight L0.
                    let (prep_pair, eff_lists, eff_weight) = if alias {
                        ([a, a], 1, 8)
                    } else {
                        ([a, b], lists, self.b_weight)
                    };
                    #[cfg(r315_compound_rows)]
                    let mut rows_guard = (!alias && eff_lists == 3 && main)
                        .then(|| compound_rows.and_then(|rows| rows.try_borrow_mut().ok()))
                        .flatten();
                    #[cfg(r315_compound_rows)]
                    let cache_arg = rows_guard.as_deref_mut().map(|rows| {
                        let keys = pair.map(|v| u32::from(v.x as u16) | u32::from(v.y as u16) << 16);
                        (rows, keys)
                    });
                    #[cfg(not(r315_compound_rows))]
                    let cache_arg = None;
                    return b_grid_neon::score_with_cache(source, refs_y, luma.stride, prep_pair,
                        eff_weight, eff_lists, step, step_count, cutoff, cache_arg);
                }
                let past = |dy, dx| sample(dy, dx, a, refs_y[0]) * self.b_weight;
                let future = |dy, dx| sample(dy, dx, b, refs_y[1]) * (16 - self.b_weight);
                return match lists {
                    1 => bounded_grid_satd(&source, step, step_count, cutoff, |dy, dx| (past(dy, dx) + 64) >> 7),
                    2 => bounded_grid_satd(&source, step, step_count, cutoff, |dy, dx| (future(dy, dx) + 64) >> 7),
                    _ => bounded_grid_satd(&source, step, step_count, cutoff,
                        |dy, dx| (past(dy, dx) + future(dy, dx) + 128) >> 8),
                };
            }
            if fast_satd {
                let past = |dy, dx| sample(dy, dx, a, refs_y[0]) * self.b_weight;
                let future = |dy, dx| sample(dy, dx, b, refs_y[1]) * (16 - self.b_weight);
                return Some(match lists {
                    1 => fixed_grid_satd(&source, step, step_count, |dy, dx| (past(dy, dx) + 64) >> 7),
                    2 => fixed_grid_satd(&source, step, step_count, |dy, dx| (future(dy, dx) + 64) >> 7),
                    _ => fixed_grid_satd(&source, step, step_count, |dy, dx| (past(dy, dx) + future(dy, dx) + 128) >> 8),
                });
            }
            let mut sad=0;
            let satd=metric==2 && (step_count==4 || step_count==8);
            let mut residual=[[0i32;8];8];
            for (j,dy) in (half..side).step_by(step).enumerate() {
                for (i,dx) in (half..side).step_by(step).enumerate() {
                    let past=||sample(dy,dx,a,refs_y[0])*self.b_weight;
                    let future=||sample(dy,dx,b,refs_y[1])*(16-self.b_weight);
                    let prediction=(match lists {
                        1=>(past()+64)>>7,
                        2=>(future()+64)>>7,
                        _=>(past()+future()+128)>>8,
                    }).clamp(0,255);
                    let difference=source[j][i]-prediction;
                    sad+=if metric==1 {(difference*difference) as u32} else {difference.unsigned_abs()};
                    if satd { residual[j][i]=difference; }
                }
                // SAD and SSE cannot fall as more rows are evaluated.
                if !satd && sad >= cutoff {return None;}
            }
            if satd {
                let mut score=0;
                for row in (0..step_count).step_by(4) {
                    for col in (0..step_count).step_by(4) {
                        let part=std::array::from_fn::<_,4,_>(|i|std::array::from_fn(|j|residual[row+i][col+j]));
                        score+=satd4_local(part);
                    }
                }
                Some(score)
            } else {
                Some(sad)
            }
        };
        let motion_score = |lists, pair, cutoff| sampled_score(refs, lists, pair, cutoff);
        let co=motion_score(3,[Vector::ZERO;2],u32::MAX)?;
        let (radius, count, mv_cost, allowance)=bsearch_options();
        if radius!=0 && side<=32 {
            let radius = parent.map_or(radius, |_| radius.min(b_child_search_radius()));
            let local_child = parent.is_some() && radius <= 8;
            let count = if local_child { 1 } else { count };
            let quiet = quiet_b_range();
            let radius = if metric == 2 && quiet > 0 && co <= (step_count * step_count) as u32 * quiet {
                radius.min(16)
            } else { radius };
            let old_bar=co+co*allowance/100+2;
            let merges = self.b_spatial_merge([x, y], side);
            let rate_predictors = (cfg!(r180_b_signal_cache) && b_mvd_search() & 1 != 0)
                .then(|| self.b_predictors([x, y], side));
            let solve = |refs: [&Reference; 2], base: &TemporalUnit, motion, split, ceiling| {
                let signal = cfg!(r180_b_signal_cache).then(|| {
                    b_signal_bits_with_merge(motion, merges.as_ref(), rate_predictors.as_ref(), self.b_merge_count)
                });
                self.solve_b_motion_with_signal(refs, [x, y], side, q, base, motion, split, ceiling, signal)
            };
            let merge_offer = merges.into_iter().flatten().take(self.b_merge_count)
                .filter(|&motion| motion != BMotion::COLOCATED).filter_map(|motion| {
                mark_b_search(audit,motion,1);
                let references = self.selected_b_references(refs, motion.indices);
                let score = sampled_score(references, motion.lists, motion.vectors, old_bar)?;
                (score <= old_bar).then_some((score, references, motion))
            }).min_by_key(|row| row.0);
            let defer_merge = cfg!(r301_defer_merge) && b_spatial_search() != 3
                && (!b_prune_finalists() || !bound_b_candidate_residuals());
            let mut pending_merge = merge_offer.filter(|_| defer_merge);
            let early_merge = merge_offer.filter(|_| !defer_merge);
            let mut merge_trial = early_merge.and_then(|(_, references, motion)| {
                mark_b_search(audit,motion,2);
                #[cfg(r331_motion_reuse)]
                BMergeTrace::note(0);
                solve(references, old, motion, false, old.cost)
            });
            if b_spatial_search() == 3 && merge_trial.as_ref().is_some_and(|unit| unit.low_error_and_rate(side, q)) {
                return merge_trial;
            }
            let seed = merges.filter(|_| b_spatial_search() >= 2).map(|m| m[0]);
            let predictors = (b_mvd_search() & 6 != 0).then(|| self.b_predictors([x, y], side));
            let temporal = if b_anchor_seed() {
                // Use velocity measured on a coded anchor for the current
                // search. The slice still writes its ordinary spatial MVD.
                let [past, future] = self.bi_distance.unwrap().map(|list| list[0]);
                let center = [x + side / 2, y + side / 2];
                [Some(refs[1]), self.extra_b[1], Some(refs[0]), self.extra_b[0]].into_iter().flatten()
                    .find_map(|reference| Some([
                        reference.colocated_motion(center, luma.stride, past)?,
                        reference.colocated_motion(center, luma.stride, future)?,
                    ]))
            } else { None };
            let compass=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
            let (seed_position, _) = self.seed_position([x + side / 2, y + side / 2]);
            let coarse_seed = self.b_coarse.as_ref().map(|field| field.at(seed_position));
            let distant_seed = self.b_coarse.as_ref().and_then(|field| field.distant_at(seed_position));
            #[cfg(r332_b_camera)]
            let camera_seed = self.b_camera.map(|model| model.map(|motion| motion.at([x + side / 2, y + side / 2])));
            let flow_seed = if self.flow_finalist.is_none() {
                self.motion_flow.map(|field| field.map_or(Vector::ZERO, |field| {
                    field.at([x + side / 2, y + side / 2])
                }))
            } else { [Vector::ZERO; 2] };
            let retained_seeds = self.b_temporal.filter(|p| p.approximate && side >= p.minimum_side)
                .map(|p| self.retained_b_seeds(refs, [x, y], side, p));
            let colocated_seed = if cfg!(r270_temporal_seeds) && self.colocated_motion.is_some()
                && TemporalMotionPolicy::get().is_some_and(|policy| policy.extra_seeds)
            {
                self.temporal_merge_candidate([x, y], side)
            } else {
                None
            };
            let search_curves = || {
                #[cold]
                #[inline(never)]
                fn fallback_motion_score(
                    score: &dyn Fn(u8, [Vector; 2], u32) -> Option<u32>,
                    lists: u8, pair: [Vector; 2], cutoff: u32,
                ) -> Option<u32> {
                    score(lists, pair, cutoff)
                }
                struct BProbeCtx<'a> {
                    audit: Option<&'a BSearchAudit>,
                    visited: Option<std::cell::RefMut<'a, BProbeVisited>>,
                    shared_scores: Option<std::cell::RefMut<'a, SamePictureScores>>,
                    end: usize,
                    mvd_predictors: Option<BMotionPredictors>,
                    seed: Option<BMotion>,
                    mv_cost: i64,
                    limited_satd: bool,
                    co: u32,
                    fallback: &'a dyn Fn(u8, [Vector; 2], u32) -> Option<u32>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    source: &'a [[i32; 8]; 8],
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    neon_source: Option<&'a [[i16; 8]; 8]>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    cached_refs_y: [&'a [u8]; 2],
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r401_shared_grid_list))]
                    same_refs_y: bool,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    stride: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    search_height: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_x: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_y: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    grid: Option<b_grid_neon::ProbeGrid>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    side: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step_count: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    b_weight: i32,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    boundary_margin: u8,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    metric: i64,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
                    rows_guard: Option<std::cell::RefMut<'a, b_grid_neon::CompoundRowCache>>,
                }
                impl<'a> BProbeCtx<'a> {
                    #[inline]
                    fn test<const LISTS: u8>(
                        &mut self, curve: &mut [Option<(u32, [Vector; 2])>; 3], pair: [Vector; 2],
                    ) {
                        let motion = BMotion { lists: LISTS, indices: [0; 2], vectors: pair };
                        mark_b_search(self.audit, motion, 1);
                        if let Some(visited) = self.visited.as_deref_mut() {
                            if !visited.visit(pair) {
                                return;
                            }
                        } else if curve[..self.end].iter().flatten().any(|entry| entry.1 == pair) {
                            return;
                        }
                        let bits = if let Some(predictors) = self.mvd_predictors {
                            b_mvd_cost(motion, &predictors)
                        } else {
                            b_vector_bits(motion, self.seed)
                        };
                        let rate = (bits * self.mv_cost / 8) as u32;
                        let tail = curve[self.end - 1];
                        let limit = tail.map_or(u32::MAX, |entry| entry.0);
                        if rate >= limit { return; }
                        let cutoff = limit - rate;
                        let sad = 'eval: {
                            if cfg!(r175_reuse_zero_b_score) && self.limited_satd
                                && LISTS == 3 && pair == [Vector::ZERO; 2]
                            {
                                // The central bidirectional score has already been fully measured.
                                break 'eval (self.co <= cutoff).then_some(self.co);
                            }
                            let active = match LISTS {
                                1 if pair[1] == Vector::ZERO => Some(pair[0]),
                                2 if pair[0] == Vector::ZERO => Some(pair[1]),
                                3 if pair[0] == pair[1] => Some(pair[0]),
                                _ => None,
                            };
                            let cache_slot = if self.shared_scores.is_some() {
                                active.map(|vector| {
                                    let x = u32::from(vector.x as u16);
                                    let y = u32::from(vector.y as u16);
                                    let slot = ((x.wrapping_mul(0x9e37_79b9)
                                        ^ y.wrapping_mul(0xec13_ef19)) >> 25) as usize;
                                    (vector, slot)
                                })
                            } else {
                                None
                            };
                            if let (Some(scores), Some((vector, slot))) = (self.shared_scores.as_deref(), cache_slot) {
                                if let Some(cost) = scores.lookup(slot, vector) {
                                    match cost {
                                        SharedSampleCost::Exact(score) => break 'eval (score < cutoff).then_some(score),
                                        SharedSampleCost::RejectedAt(rejected) if cutoff <= rejected => break 'eval None,
                                        SharedSampleCost::RejectedAt(_) => {}
                                    }
                                }
                            }
                            // Single scoring site: avoids duplicating inlined NEON dispatch
                            // across cached and uncached paths.
                            let score = {
                                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                                if let Some(grid) = &self.grid {
                                    // When the shortlist is full, a candidate only enters if
                                    // `sad + rate < limit`, i.e., `sad <= cutoff - 1`.
                                    let satd_cutoff = if tail.is_some() { cutoff - 1 } else { cutoff };
                                    let src = self.neon_source.unwrap();
                                    let boundary = || boundary_grid_score(
                                        self.source, self.cached_refs_y, [self.stride, self.search_height],
                                        [self.motion_x, self.motion_y], self.side, self.step, LISTS, pair,
                                        self.b_weight, self.boundary_margin, self.metric, satd_cutoff,
                                    );
                                    #[cfg(r401_shared_grid_list)]
                                    let alias = LISTS == 3 && pair[0] == pair[1] && self.same_refs_y;
                                    #[cfg(not(r401_shared_grid_list))]
                                    let alias = false;
                                    if LISTS != 3 || alias {
                                        // Unidirectional seeds always have an inactive zero vector.
                                        let list = usize::from(LISTS == 2);
                                        debug_assert!(alias || pair[1 - list] == Vector::ZERO);
                                        let weight = if alias { 8 } else if list == 0 { self.b_weight } else { 16 - self.b_weight };
                                        if let Some(p) = grid.prediction(self.cached_refs_y[list], pair[list], weight) {
                                            b_grid_neon::score_uni(src, p, self.step, self.step_count, satd_cutoff)
                                        } else {
                                            boundary()
                                        }
                                    } else if let (Some(a), Some(b)) = (
                                        grid.prediction(self.cached_refs_y[0], pair[0], self.b_weight),
                                        grid.prediction(self.cached_refs_y[1], pair[1], 16 - self.b_weight),
                                    ) {
                                        #[cfg(r315_compound_rows)]
                                        let cache_arg = self.rows_guard.as_deref_mut().map(|rows| {
                                            let keys = pair.map(|v| u32::from(v.x as u16) | u32::from(v.y as u16) << 16);
                                            (rows, keys)
                                        });
                                        #[cfg(not(r315_compound_rows))]
                                        let cache_arg = None;
                                        b_grid_neon::score_bi(src, [a, b], self.step, self.step_count, satd_cutoff, cache_arg)
                                    } else {
                                        boundary()
                                    }
                                } else {
                                    fallback_motion_score(self.fallback, LISTS, pair, cutoff)
                                }
                                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                                {
                                    fallback_motion_score(self.fallback, LISTS, pair, cutoff)
                                }
                            };
                            if let (Some(scores), Some((vector, slot))) = (self.shared_scores.as_deref_mut(), cache_slot) {
                                let remembered = score.map_or(
                                    SharedSampleCost::RejectedAt(cutoff),
                                    SharedSampleCost::Exact,
                                );
                                scores.insert(slot, vector, remembered);
                                score.filter(|&s| s < cutoff)
                            } else {
                                score
                            }
                        };
                        let Some(sad) = sad else { return; };
                        let score = sad.saturating_add(rate);
                        if let Some(at) = curve[..self.end].iter().position(|old| old.is_none_or(|o| score < o.0)) {
                            for i in (at + 1..self.end).rev() { curve[i] = curve[i - 1]; }
                            curve[at] = Some((score, pair));
                        }
                    }
                }
                let mut curves: [[Option<(u32, [Vector; 2])>; 3]; 3] = [[None; 3]; 3];
                let mut ctx = BProbeCtx {
                    audit,
                    visited: deduplicate_b_probes().then(|| {
                        let mut guard = self.b_search_scratch.visited.borrow_mut();
                        guard.clear();
                        guard
                    }),
                    shared_scores: (cfg!(r181_alias_score) && self.b_weight == 8
                        && std::ptr::eq(refs[0], refs[1])).then(|| {
                        let mut guard = self.b_search_scratch.same_scores.borrow_mut();
                        guard.reset_with_center(co);
                        guard
                    }),
                    end: count.min(3),
                    mvd_predictors: predictors.filter(|_| b_mvd_search() & 4 != 0),
                    seed,
                    mv_cost,
                    limited_satd,
                    co,
                    fallback: &motion_score,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    source: &source,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    neon_source: neon_source.as_ref(),
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    cached_refs_y,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r401_shared_grid_list))]
                    same_refs_y: std::ptr::eq(cached_refs_y[0], cached_refs_y[1]),
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    stride: luma.stride,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    search_height,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_x,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_y,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    side,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step_count,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    grid: if neon_satd && cache.is_none() && neon_source.is_some()
                        && center.is_some() && (0..=16).contains(&self.b_weight)
                    {
                        b_grid_neon::ProbeGrid::new([motion_x, motion_y], [luma.stride, search_height], side)
                    } else { None },
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    b_weight: self.b_weight,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    boundary_margin: self.boundary_motion.margin,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    metric,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
                    rows_guard: compound_rows.map(|rows| rows.borrow_mut()),
                };
                let distances = if radius > 16 { &[1, 2, 4, 8, 16, 32, 64][..] }
                                else { &[1, 2, 4, radius][..] };
                let refinement = if radius > 16 { &[16, 8, 4, 2, 1][..] } else { &[2, 1][..] };
                let predictor_seeds = predictors.filter(|_| b_mvd_search() & 2 != 0);
                let gpu_mv = self.frame_motion.is_none()
                    .then(|| self.gpu_motion.and_then(|field| field.at(x, y, side)))
                    .flatten();
                let gpu_replace = gpu_mv.is_some()
                    && super::metal::metal_me_mode() == super::metal::MetalMeMode::ReplaceSearch;
                macro_rules! search_uni {
                    ($list:literal, $id:literal) => {
                        'uni: {
                            let uni = &mut curves[$list];
                            ctx.test::<$id>(uni, [Vector::ZERO; 2]);
                            // A full zero-cost shortlist cannot improve. Keep tracing
                            // all probes for replay and still search the other list.
                            if audit.is_none() && count == 1 && uni[0].is_some_and(|(score, _)| score == 0) {
                                break 'uni;
                            }
                            let make = |vector| {
                                let mut pair = [Vector::ZERO; 2];
                                pair[$list] = vector;
                                pair
                            };
                            if let Some(gm) = gpu_mv {
                                let v = gm.uni($list);
                                if v != Vector::ZERO {
                                    ctx.test::<$id>(uni, make(v));
                                }
                            }
                            if let Some(hint) = seed.filter(|motion| motion.uses($list) && motion.indices[$list] == 0) {
                                ctx.test::<$id>(uni, make(hint.vectors[$list]));
                            }
                            if let Some(hint) = parent.filter(|motion| motion.uses($list) && motion.indices[$list] == 0) {
                                let vector = hint.vectors[$list];
                                ctx.test::<$id>(uni, make(vector));
                                if !gpu_replace {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + dx * 4, y: vector.y + dy * 4 }));
                                    }
                                }
                            }
                            if let Some(predictors) = predictor_seeds {
                                for vector in predictors[$list][0].into_iter().flatten() {
                                    ctx.test::<$id>(uni, make(vector));
                                }
                            }
                            if let Some(hint) = temporal { ctx.test::<$id>(uni, make(hint[$list])); }
                            if let Some(hint) = colocated_seed.filter(|motion| motion.uses($list)) {
                                ctx.test::<$id>(uni, make(hint.vectors[$list]));
                            }
                            for hint in retained_seeds.iter().flatten().flatten() {
                                ctx.test::<$id>(uni, make(hint[$list]));
                            }
                            if flow_seed[$list] != Vector::ZERO {
                                ctx.test::<$id>(uni, make(flow_seed[$list]));
                            }
                            #[cfg(r332_b_camera)]
                            if let Some(vector) = camera_seed[$list].filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                for [dx, dy] in [[-1, 0], [1, 0], [0, -1], [0, 1]] {
                                    ctx.test::<$id>(uni, make(Vector { x: vector.x + 4 * dx, y: vector.y + 4 * dy }));
                                }
                            }
                            if let Some(vector) = coarse_seed.map(|pair| pair[$list]).filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                if hex_me_policy().is_none() {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + dx * 4, y: vector.y + dy * 4 }));
                                    }
                                }
                            }
                            if let Some(vector) = distant_seed.map(|pair| pair[$list]).filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                if hex_me_policy().is_none() {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + 8 * dx, y: vector.y + 8 * dy }));
                                    }
                                }
                            }
                            if gpu_replace {
                                // Metal GPU already evaluated +-radius coarse + full-res integer + half/qpel.
                                // Only run 1px polish if a spatial/temporal seed beat the GPU MV; always run 1/2px + 1/4px.
                                const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                                let need_int = gpu_mv.is_none_or(|gm| {
                                    uni[0].is_some_and(|(_, center)| center[$list] != gm.uni($list))
                                });
                                if need_int {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * 4, y: center[$list].y + dy * 4 }));
                                        }
                                    }
                                }
                                for d in [2i16, 1] {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * d, y: center[$list].y + dy * d }));
                                        }
                                    }
                                }
                            } else if let Some(hex) = hex_me_policy() {
                                // Wave 2 (hexagonal/diamond + hierarchical ME early-stop): 6-point iterative
                                // hexagon around best predictor, wide fallback only on large SAD,
                                // then 4-point small diamond at 1px / 1/2px / 1/4px.
                                const HEX: [[i16; 2]; 6] = [[8, 0], [-8, 0], [4, 8], [-4, 8], [4, -8], [-4, -8]];
                                const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                                for _ in 0..4 {
                                    let Some((before, center)) = uni[0] else { break; };
                                    for [dx, dy] in HEX {
                                        ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx, y: center[$list].y + dy }));
                                    }
                                    if uni[0].is_none_or(|(after, _)| after >= before) {
                                        break;
                                    }
                                }
                                let early_limit = hex.early_thresh * (step_count * step_count) as u32;
                                if radius > 16 && uni[0].is_none_or(|(cost, _)| cost > early_limit) {
                                    for [dx, dy] in compass {
                                        for d in [16i16, 32, 64].into_iter().filter(|&d| d <= radius) {
                                            ctx.test::<$id>(uni, make(Vector { x: dx * d, y: dy * d }));
                                        }
                                    }
                                    for _ in 0..4 {
                                        let Some((before, center)) = uni[0] else { break; };
                                        for [dx, dy] in HEX {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx, y: center[$list].y + dy }));
                                        }
                                        if uni[0].is_none_or(|(after, _)| after >= before) {
                                            break;
                                        }
                                    }
                                }
                                for _ in 0..2 {
                                    let Some((before, center)) = uni[0] else { break; };
                                    for [dx, dy] in DIA {
                                        ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * 4, y: center[$list].y + dy * 4 }));
                                    }
                                    if uni[0].is_none_or(|(after, _)| after >= before) {
                                        break;
                                    }
                                }
                                for d in [2i16, 1] {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * d, y: center[$list].y + dy * d }));
                                        }
                                    }
                                }
                            } else {
                                for [dx, dy] in compass {
                                    for d in distances.iter().copied().filter(|d| radius <= 16 || *d <= radius) {
                                        ctx.test::<$id>(uni, make(Vector { x: dx * d, y: dy * d }));
                                    }
                                }
                                for &d in refinement {
                                    if let Some((_, best)) = uni[0] {
                                        for [dx, dy] in compass {
                                            ctx.test::<$id>(uni, make(Vector { x: best[$list].x + dx * d, y: best[$list].y + dy * d }));
                                        }
                                    }
                                }
                            }
                        }
                    };
                }
                search_uni!(0, 1);
                if let Some(visited) = ctx.visited.as_deref_mut() { visited.clear(); }
                search_uni!(1, 2);
                if let Some(visited) = ctx.visited.as_deref_mut() { visited.clear(); }
                // A joint refinement remains near the best displaced references,
                // even if their independent errors substantially disagree.
                if let Some(gm) = gpu_mv {
                    ctx.test::<3>(&mut curves[2], gm.comp());
                }
                if flow_seed != [Vector::ZERO; 2] {
                    ctx.test::<3>(&mut curves[2], flow_seed);
                }
                #[cfg(r332_b_camera)]
                if let [Some(left), Some(right)] = camera_seed {
                    ctx.test::<3>(&mut curves[2], [left, right]);
                }
                for (i, left) in curves[0].into_iter().take(count).flatten().enumerate() {
                    for (j, right) in curves[1].into_iter().take(count).flatten().enumerate() {
                        ctx.test::<3>(&mut curves[2], [left.1[0], right.1[1]]);
                        if j == 0 { ctx.test::<3>(&mut curves[2], [left.1[0], Vector::ZERO]); }
                        if i == 0 { ctx.test::<3>(&mut curves[2], [Vector::ZERO, right.1[1]]); }
                    }
                }
                let [past, future] = self.bi_distance.unwrap().map(|list| list[0]);
                // The extra compass probes target blocks with no cheap
                // compound match. Keep the later seed and local refinements.
                let hex_policy = hex_me_policy();
                let sweep_cap = compound_sweep_limit();
                let effective_cap = if sweep_cap != 0 {
                    sweep_cap
                } else {
                    hex_policy.map_or(0, |h| h.compound_thresh)
                };
                let skip_sweep = effective_cap == u32::MAX
                    || (effective_cap != 0
                        && curves[2][0].is_some_and(|(cost, _)| {
                            cost <= effective_cap * (step_count * step_count) as u32
                        }));
                if !local_child && !skip_sweep {
                    if gpu_replace {
                        const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                        if let Some((_, center)) = curves[2][0] {
                            for [dx, dy] in DIA {
                                let v = Vector { x: dx, y: dy };
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    center[1],
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    center[0],
                                    Vector { x: center[1].x + v.x, y: center[1].y + v.y },
                                ]);
                            }
                        }
                    } else if hex_policy.is_some_and(|h| h.mode >= 2) {
                        // Compact 4-direction compound refinement around best uni-combined pair.
                        const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                        for d in [4i16, 1] {
                            let Some((_, center)) = curves[2][0] else { break; };
                            for [dx, dy] in DIA {
                                let v = Vector { x: dx * d, y: dy * d };
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    center[1],
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    center[0],
                                    Vector { x: center[1].x + v.x, y: center[1].y + v.y },
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    Vector { x: center[1].x - v.x, y: center[1].y - v.y },
                                ]);
                            }
                        }
                    } else {
                        for [dx, dy] in compass {
                            for d in [1, 2, 4, radius] {
                                let v = Vector { x: dx * d, y: dy * d };
                                let a = Vector { x: v.x * past as i16 / 2, y: v.y * past as i16 / 2 };
                                let b = Vector { x: v.x * future as i16 / 2, y: v.y * future as i16 / 2 };
                                for pair in [[a, b], [v, Vector { x: -v.x, y: -v.y }], [v, Vector::ZERO], [Vector::ZERO, v]] {
                                    ctx.test::<3>(&mut curves[2], pair);
                                }
                            }
                        }
                    }
                }
                if let Some(hint) = seed.filter(|motion| motion.lists == 3 && motion.indices == [0; 2]) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                if let Some(hint) = parent.filter(|motion| motion.lists == 3 && motion.indices == [0; 2]) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                if let Some(hint) = temporal { ctx.test::<3>(&mut curves[2], hint); }
                if let Some(hint) = colocated_seed.filter(|motion| motion.lists == 3) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                for &hint in retained_seeds.iter().flatten().flatten() {
                    ctx.test::<3>(&mut curves[2], hint);
                }
                if let Some(pair) = coarse_seed.filter(|&pair| pair != [Vector::ZERO; 2]) {
                    ctx.test::<3>(&mut curves[2], pair);
                }
                if let Some([past, future]) = distant_seed.filter(|pair| !pair.contains(&Vector::ZERO)) {
                    ctx.test::<3>(&mut curves[2], [past, future]);
                }
                for &step in b_joint_steps() {
                    for list in 0..2 {
                        let Some((_, center)) = curves[2][0] else { continue; };
                        for [dx, dy] in compass {
                            let mut pair = center;
                            pair[list].x += dx * step;
                            pair[list].y += dy * step;
                            ctx.test::<3>(&mut curves[2], pair);
                        }
                    }
                }
                curves
            };
            let curves = if let Some(cache) = self.b_retry.filter(|_| parent.is_none() && b_mvd_search() & 6 == 0) {
                cache.shortlist(x, y, side, luma.stride, seed, search_curves)
            } else {
                search_curves()
            };
            let finish = |winner: Option<TemporalUnit>| {
                use super::video::SharedPastSearch;
                if matches!(self.bi_distance, Some([[a, b], [c, d]]) if a > 0 && b > 0 && a == d && b == c) {
                    match super::video::shared_past_search().map(|(_, search)| search) {
                        Some(SharedPastSearch::Lists) => return winner,
                        Some(SharedPastSearch::Reuse) => {
                            let unidirectional = std::array::from_fn(|list| {
                                [0, 1].map(|rank| curves[list][rank].map(|(_, v)| v[list]))
                            });
                            return self.reuse_anchor_vectors(refs, [x, y], side, q, winner.as_ref().unwrap_or(old),
                                unidirectional, audit).or(winner);
                        }
                        _ => {}
                    }
                }
                self.consider_secondary_b(refs, [x, y], side, q, old, winner, &sampled_score, audit)
            };
            let split_finalists = b_split_finalists(side);
            let fast_bound = b_prune_finalists();
            let mut bound = old.cost;
            let mut winner = None;
            let [exact_rounds, exact_min, _, exact_stage] = b_exact_refinement();
            let gradient = self.b_gradient.filter(|p| p.replace && side >= p.minimum_side);
            let refine = exact_rounds > 0 && side >= exact_min && exact_stage & 2 != 0
                && gradient.is_none()
                && !self.anchor_motion_policy(side).is_some_and(|policy| policy.replaces_sparse_refinement);
            let deduplicate = deduplicate_b_finalists();
            let mut attempted = [None; 12];
            let mut attempts = 0;
            let mut first_solve = |motion| {
                if !deduplicate {return true;}
                if attempted[..attempts].iter().any(|&old| old==Some(motion)) {
                    return false;
                }
                attempted[attempts] = Some(motion);
                attempts += 1;
                true
            };
            let mut shortlist_buf = [(0u8, 0usize, (0u32, [Vector::ZERO; 2])); 12];
            let mut shortlist_len = 0usize;
            for (idx, c) in curves.into_iter().enumerate() {
                for (rank, entry) in c.into_iter().flatten().enumerate() {
                    let lists = idx as u8 + 1;
                    let (score, pair) = entry;
                    if (lists != 3 || pair != [Vector::ZERO; 2]) && score <= old_bar && shortlist_len < shortlist_buf.len() {
                        shortlist_buf[shortlist_len] = (lists, rank, entry);
                        shortlist_len += 1;
                    }
                }
            }
            // Evaluate lowest-proxy-score finalists first so fast_bound tightens
            // ceiling immediately and prunes losing lists before CPU DCT+RDOQ.
            if fast_bound && shortlist_len > 1 && self.gpu_motion.is_some() {
                shortlist_buf[..shortlist_len].sort_unstable_by_key(|&(lists, rank, (score, _))| (score, rank, lists));
            }
            let shortlist = shortlist_buf[..shortlist_len].iter().copied();
            #[cfg(r387_exact_leaders)]
            let proxy_limit = exact_refinement_proxy_slack(side).filter(|_| refine).map(|slack| {
                let best = curves.iter().filter_map(|curve| curve[0].map(|entry| entry.0))
                    .min().unwrap_or(old_bar);
                u64::from(best) * (100 + slack) / 100 + 1
            });
            let mut solve_shortlist = |motion, split: bool, ceiling| {
                mark_b_search(audit, motion, 2);
                if !split && pending_merge.is_some_and(|(_, _, offered)| offered == motion) {
                    // The merge uses the same references and signal cost.
                    // A later merge attempt would face an equal or tighter ceiling.
                    pending_merge = None;
                }
                #[cfg(r331_motion_reuse)]
                if reuse_b_merge_solve() && !split
                    && early_merge.is_some_and(|(_, _, candidate)| candidate == motion)
                    && (ceiling == old.cost || (!cfg!(r301_plane_ceiling)
                        && (!b_prune_finalists() || !bound_b_candidate_residuals())))
                {
                    // The same prediction, references, quantizer, and syntax
                    // cost face the original or a tighter acceptance bound.
                    // Consume the trial where the duplicate normally wins.
                    // All subsequent rankings have an equal or lower ceiling.
                    BMergeTrace::note(1);
                    return merge_trial.take().filter(|unit| unit.cost < ceiling);
                }
                solve(refs, old, motion, split, ceiling)
            };
            let screening = if cfg!(r302_shortlist) && !bound_b_candidate_residuals() {
                finalist_screen()
            } else {
                FinalistScreen::Off
            };
            let gpu_prune = self.gpu_motion.is_some()
                && super::metal::metal_me_mode() == super::metal::MetalMeMode::ReplaceSearch;
            let best_proxy = if shortlist_len > 0 { shortlist_buf[0].2.0 } else { u32::MAX };
            let mut trusted_leads = [false; 3];
            let mut winning_offer = None;
            for (lists, rank, (score, vectors)) in shortlist {
                let motion = BMotion { lists, vectors, indices: [0; 2] };
                let ceiling = if fast_bound { bound } else { old.cost };
                let mut split = rank < split_finalists;
                if gpu_prune && winner.is_some() && best_proxy > 0 {
                    let score_u64 = u64::from(score);
                    let best_u64 = u64::from(best_proxy);
                    if split && score_u64 * 100 > best_u64 * 130 {
                        split = false;
                    }
                    let max_ratio = if rank > 0 { 120u64 } else { 145u64 };
                    if !split && score_u64 * 100 > best_u64 * max_ratio {
                        continue;
                    }
                }
                if split || first_solve(motion) {
                    let list = usize::from(lists - 1);
                    let skip_mask = if rank > 0 && !split && screening != FinalistScreen::Off {
                        shortlist_skip_mask(score, curves[list][0].unwrap().0, trusted_leads[list])
                    } else {
                        0
                    };
                    if !screening.rejects(skip_mask) {
                        let solved = solve_shortlist(motion, split, ceiling).filter(|unit| unit.cost < bound);
                        if screening == FinalistScreen::Audit {
                            count_shortlist_offer(rank, skip_mask, solved.is_some());
                        }
                        if let Some(unit) = solved {
                            if rank == 0 && screening != FinalistScreen::Off {
                                trusted_leads[list] = unit.low_error_and_rate(side, q);
                            }
                            winning_offer = Some((rank, skip_mask));
                            bound = unit.cost;
                            winner = Some(unit);
                        }
                    }
                }
                if rank == 0 && (refine || gradient.is_some_and(|p| p.inside_shortlist)) {
                    #[cfg(r387_exact_leaders)]
                    if proxy_limit.is_some_and(|limit| u64::from(score) > limit)
                        && !winner.as_ref().is_some_and(|unit| unit.b_motion() == motion)
                    {
                        continue;
                    }
                    let changed = if refine {
                        self.refine_exact_motion(refs, [x,y], side, q, motion)
                    } else {
                        self.gradient_b_candidate(refs, [x,y], side, q, motion, gradient.unwrap())
                    };
                    if let Some(unit) = changed
                        .filter(|&motion| first_solve(motion))
                        .and_then(|motion| solve_shortlist(motion, false, bound))
                    {
                        winning_offer = None;
                        bound = unit.cost;
                        winner = Some(unit);
                    }
                }
            }
            let merge_trial = pending_merge.and_then(|(_, references, motion)| {
                mark_b_search(audit, motion, 2);
                solve(references, old, motion, false, bound)
            }).or(merge_trial);
            if let Some(unit) = merge_trial.filter(|unit| unit.cost < bound) {
                winning_offer = None;
                winner = Some(unit);
            }
            if screening == FinalistScreen::Audit {
                count_shortlist_winner(winning_offer, winner.is_some());
            }
            let [rounds, grid, rate, min_side] = exact_b_single_settings();
            let base = winner.as_ref().unwrap_or(old);
            if rounds > 0 && side >= min_side && base.lists == 3 && base.coded() {
                let singles = std::array::from_fn(|list| {
                    [0, 1].map(|rank| curves[list][rank].map(|(_, vectors)| vectors[list]))
                });
                let motion = if grid == 8 {
                    self.exact_b_single_candidate::<8>(refs, [x, y], side, q, base.b_motion(), singles, rounds, rate as i64)
                } else {
                    self.exact_b_single_candidate::<4>(refs, [x, y], side, q, base.b_motion(), singles, rounds, rate as i64)
                };
                if let Some(candidate) = motion.and_then(|motion| {
                    mark_b_search(audit,motion,2);
                    let references = self.selected_b_references(refs, motion.indices);
                    solve(references, old, motion, false, base.cost)
                }) {
                    winner = Some(candidate);
                }
            }
            if local_child { return winner; }
            if !b_extra() {
                return finish(winner);
            }
            let ([seed_x, seed_y], seed_height) = self.seed_position([x + side / 2, y + side / 2]);
            let hints = self.b_seed.map(|seed| seed.at(seed_x, seed_y, luma.width, seed_height));
            let outside = |vector:Vector| vector.x.unsigned_abs().max(vector.y.unsigned_abs());
            let mut extra = [None::<(u32,[Vector;2])>;3];
            let rank = |best:&mut Option<(u32,[Vector;2])>, index:usize, pair:[Vector;2]| {
                mark_b_search(audit,BMotion {lists:index as u8+1,indices:[0;2],vectors:pair},1);
                if curves[index].iter().flatten().any(|entry| entry.1 == pair) {
                    return;
                }
                let bits=pair.into_iter().map(Vector::estimated_bits).sum::<i64>();
                let penalty=(bits*mv_cost/8) as u32;
                // Only solve a new candidate when it beats the original
                // approximation for its prediction direction.
                let limit=best.map_or(old_bar,|p|p.0).min(curves[index][0].map_or(old_bar,|p|p.0));
                if limit <= penalty {return;}
                let Some(error)=motion_score(index as u8+1,pair,limit-penalty) else {return;};
                if error < limit-penalty {
                    *best=Some((error+penalty,pair));
                }
            };
            for index in 0..2 {
                let seed=hints[index];
                if outside(seed)>radius as u16 {
                    let build=|vector| {
                        let mut pair=[Vector::ZERO;2];
                        pair[index]=vector;
                        pair
                    };
                    rank(&mut extra[index],index,build(seed));
                    for (x,y) in [(1,0),(-1,0),(0,1),(0,-1)] {
                        let v=Vector{x: seed.x+x, y:seed.y+y};
                        rank(&mut extra[index],index,build(v));
                    }
                }
                if let Some((_,pair))=curves[index][0].filter(|(_,p)|outside(p[index])>=radius.saturating_sub(1) as u16) {
                    let edge=pair[index];
                    for step in [3,6] {
                        let mut trial=pair;
                        trial[index]=Vector{
                            x:edge.x+edge.x.signum()*step* i16::from(edge.x.unsigned_abs()>=radius.saturating_sub(1) as u16),
                            y:edge.y+edge.y.signum()*step* i16::from(edge.y.unsigned_abs()>=radius.saturating_sub(1) as u16),
                        };
                        rank(&mut extra[index],index,trial);
                    }
                }
            }
            let known = std::array::from_fn::<_,2,_>(|i| {
                extra[i].or(curves[i][0]).map_or(Vector::ZERO, |p|p.1[i])
            });
            for pair in [known,[known[0],Vector::ZERO],[Vector::ZERO,known[1]],hints] {
                if pair.into_iter().any(|v|outside(v)>radius as u16) {
                    rank(&mut extra[2],2,pair);
                }
            }
            for (index,entry) in extra.into_iter().enumerate() {
                if let Some((_,pair))=entry {
                    let base=winner.as_ref().unwrap_or(old);
                    let motion = BMotion { lists: index as u8 + 1, vectors: pair, indices: [0; 2] };
                    mark_b_search(audit,motion,2);
                    if let Some(new) = solve(refs, base, motion, false, base.cost) {
                        winner=Some(new);
                    }
                }
            }
            return finish(winner);
        }
        let mut candidates=[None;3];
        let mut best=(co.saturating_sub(4)*97/100,[Vector::ZERO;2]);
        if bm_features()&1!=0 {
            let trial=|pair,best:&mut (u32,[Vector;2])| {
                if let Some(score)=motion_score(3,pair,best.0) {
                    if score<best.0 { *best=(score,pair); }
                }
            };
            for radius in [1,2,4] {
                for [dx,dy] in [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]] {
                    let a=Vector{x:radius*dx,y:radius*dy};
                    let b=Vector{x:-a.x,y:-a.y};
                    for pair in [[a,b],[a,Vector::ZERO],[Vector::ZERO,b]] {trial(pair,&mut best);}
                }
            }
        }
        if best.1!=[Vector::ZERO;2] {candidates[2]=Some((3,best.1));}
        if bm_features()&2!=0 {
            for l in [1,2] {
                let pair=[Vector::ZERO;2];
                if motion_score(l,pair,co.saturating_sub(2)).is_some_and(|error|error+2<co) {
                    candidates[l as usize-1]=Some((l,pair));
                }
            }
        }
        candidates.into_iter().flatten().filter_map(|(lists, vectors)| {
            let motion = BMotion { lists, vectors, indices: [0; 2] };
            mark_b_search(audit,motion,2);
            self.solve_b_motion(refs, [x,y], side, q, old, motion, false, old.cost)
        }).min_by_key(|unit|unit.cost)
    }

    fn selected_b_references<'r>(&'r self, primary: [&'r Reference; 2], indices: [u8; 2]) -> [&'r Reference; 2] {
        std::array::from_fn(|list| if indices[list] == 0 { primary[list] } else { self.extra_b[list].unwrap() })
    }

    fn solve_b_motion(&self, refs:[&Reference;2], [x,y]:[usize;2], side:usize,
                      q:Quantization, old:&TemporalUnit, motion: BMotion, try_split: bool, ceiling: i64) -> Option<TemporalUnit> {
        self.solve_b_motion_with_signal(refs, [x,y], side, q, old, motion, try_split, ceiling, None)
    }

    fn solve_b_motion_with_signal(
        &self, refs: [&Reference; 2], [x, y]: [usize; 2], side: usize,
        q: Quantization, old: &TemporalUnit, motion: BMotion, try_split: bool, ceiling: i64,
        cached_bits: Option<i64>,
    ) -> Option<TemporalUnit> {
        self.solve_b_motion_with_errors(refs, [x, y], side, q, old.errors,
            motion, try_split, ceiling, cached_bits)
    }

    fn solve_b_motion_with_errors(
        &self, refs: [&Reference; 2], [x, y]: [usize; 2], side: usize,
        q: Quantization, old_errors: [i64; 3], motion: BMotion, try_split: bool,
        ceiling: i64, cached_bits: Option<i64>,
    ) -> Option<TemporalUnit> {
        let BMotion { lists, vectors: pair, indices } = motion;
        let filters = [
            self.motion_filters(refs[0],[x,y],side,pair[0])?,
            self.motion_filters(refs[1],[x,y],side,pair[1])?,
        ];
        let motion_refs = refs.map(|reference| self.motion_reference(reference));
        let prune = !try_split && b_prune_finalists();
        macro_rules! solve_plane {
            ($n:literal, $wrap:expr, $component:expr, $cost_limit:expr, $error_limit:expr, $recon:expr) => {{
                let component = $component;
                let cost_limit = $cost_limit;
                let error_limit = $error_limit;
                let shift = usize::from(component != 0);
                let plane = &self.planes[component];
                let pos = [x >> shift, y >> shift];
                let weight = if component == 0 { self.b_weight } else { 8 };
                let (sample_lists, sample_weight) = b_sample_lists(refs, pair, lists, weight);
                let mut prediction_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                predict_b_references_into::<$n>(
                    filters.map(|filter| filter[shift]), motion_refs, component, plane.stride,
                    sample_lists, sample_weight, &mut prediction_buf,
                );
                // SAFETY: predict_b_references_into initialized every element of prediction_buf.
                let prediction = unsafe { prediction_buf.assume_init_ref() };
                let unspent = (2 - component) as i64 * q.lambda;
                let limit = if prune && bound_b_candidate_residuals() { cost_limit + unspent } else { i64::MAX };
                let acceptance_limit = if cfg!(r301_plane_ceiling) && !try_split { cost_limit } else { i64::MAX };
                let recon_out: &mut std::mem::MaybeUninit<[[i32; $n]; $n]> = $recon;
                let result = self.solve_b_prediction_into(component, pos, prediction, q, $wrap, limit, acceptance_limit, recon_out);
                #[cfg(r301_plane_trace)]
                {
                    let traced = result.as_ref().map(|meta| SolvedBlock {
                        cost: meta.cost,
                        distortion: meta.distortion,
                        block: meta.block.clone(),
                        // SAFETY: solve_b_prediction_into initialized recon_out before returning Some.
                        reconstructed: unsafe { *recon_out.assume_init_ref() },
                    });
                    note_b_finalist_plane::<$n>(component, traced.as_ref(), cost_limit, error_limit);
                }
                let result = result?;
                (result.cost < cost_limit && result.distortion <= error_limit).then_some(result)
            }};
        }
        let rate = q.lambda * cached_bits.unwrap_or_else(|| self.b_signal_bits([x,y], side, motion));
        if rate >= ceiling { return None; }
        let [_, allowance] = bsearch_metric();
        let weighted = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
        let luma_limit = old_errors[0] * (100 + allowance) / 100;
        let color_limit = weighted(old_errors) * (100 + allowance) / 100;
        // Each residual plane costs at least one lambda and has
        // nonnegative squared error. A split can change every plane.
        let max_error = |limit| if try_split { i64::MAX } else { limit };
        let limit = |charged, left| {
            if try_split { i64::MAX } else { ceiling - charged - left * q.lambda }
        };
        let luma_cost_limit = limit(rate, 2);
        if luma_cost_limit <= q.lambda { return None; }
        let luma_error_limit = max_error(luma_limit.min(color_limit / 2));
        let (cost, errors, blocks, samples) = if cfg!(r302_defer_samples) {
            macro_rules! solve_planes {
                ($n:literal, $wrap_y:expr, $c:literal, $wrap_c:expr) => {{
                    let mut luma_recon = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    let luma = solve_plane!($n, $wrap_y, 0, luma_cost_limit, luma_error_limit, &mut luma_recon)?;
                    let color_left = color_limit - 2 * luma.distortion;
                    let mut cb_recon = std::mem::MaybeUninit::<[[i32; $c]; $c]>::uninit();
                    let cb = solve_plane!($c, $wrap_c, 1, limit(rate + luma.cost, 1), max_error(color_left), &mut cb_recon)?;
                    let mut cr_recon = std::mem::MaybeUninit::<[[i32; $c]; $c]>::uninit();
                    let cr = solve_plane!($c, $wrap_c, 2, limit(rate + luma.cost + cb.cost, 0),
                        max_error(color_left - cb.distortion), &mut cr_recon)?;
                    // SAFETY: all three solve_plane! calls returned Some, initializing each recon buffer.
                    (
                        rate + luma.cost + cb.cost + cr.cost,
                        [luma.distortion, cb.distortion, cr.distortion],
                        [luma.block, cb.block, cr.block],
                        unsafe {
                            [
                                b_reconstruction_samples(luma_recon.assume_init_ref()),
                                b_reconstruction_samples(cb_recon.assume_init_ref()),
                                b_reconstruction_samples(cr_recon.assume_init_ref()),
                            ]
                        },
                    )
                }};
            }
            // Every plane can reject the motion candidate. Only a survivor
            // needs heap-owned pixels for the tree and any split comparison.
            match side {
                8 => solve_planes!(8, Coefficients::N8, 4, Coefficients::N4),
                16 => solve_planes!(16, Coefficients::N16, 8, Coefficients::N8),
                32 => solve_planes!(32, Coefficients::N32, 16, Coefficients::N16),
                _ => unreachable!(),
            }
        } else {
            let solve = |component: usize, cost_limit: i64, error_limit: i64| {
                macro_rules! materialize {
                    ($n:literal, $wrap:expr) => {{
                        let mut recon = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                        let block = solve_plane!($n, $wrap, component, cost_limit, error_limit, &mut recon)?;
                        // SAFETY: solve_plane! returned Some, initializing recon.
                        Some((block.cost, block.distortion, block.block,
                            b_reconstruction_samples(unsafe { recon.assume_init_ref() })))
                    }};
                }
                match side >> usize::from(component != 0) {
                    4 => materialize!(4, Coefficients::N4),
                    8 => materialize!(8, Coefficients::N8),
                    16 => materialize!(16, Coefficients::N16),
                    32 => materialize!(32, Coefficients::N32),
                    _ => unreachable!(),
                }
            };
            let (y_rate, y_error, y_block, y_pixels) = solve(0, luma_cost_limit, luma_error_limit)?;
            let color_left = color_limit - 2 * y_error;
            let (cb_rate, cb, cb_block, cb_pixels) = solve(1, limit(rate + y_rate, 1), max_error(color_left))?;
            let (cr_rate, cr, cr_block, cr_pixels) = solve(2, limit(rate + y_rate + cb_rate, 0), max_error(color_left - cb))?;
            (
                rate + y_rate + cb_rate + cr_rate,
                [y_error, cb, cr],
                [y_block, cb_block, cr_block],
                [y_pixels, cb_pixels, cr_pixels],
            )
        };
        let mut unit = TemporalUnit {
            b_rectangles: None,
            older: false, b_indices: indices, vector: pair[0], future: pair[1], lists,
            transform: None, cost, errors, partition: None, blocks, samples,
        };
        // A small transform may code the same motion cheaper. Compare its
        // reconstructed errors before rejecting the prediction itself.
        if try_split {
            self.split_b_transform(refs, [x,y], side, q, &mut unit);
        }
        let guard = self.boundary_motion.guard_planes;
        if guard != 0 && (0..2).any(|list| motion.uses(list)
            && filters[list].into_iter().any(Interpolation::uses_boundary))
            && (0..guard).any(|plane| unit.errors[plane] > old_errors[plane])
        {
            return None;
        }
        (unit.cost < ceiling && unit.errors[0] <= luma_limit && weighted(unit.errors) <= color_limit)
            .then_some(unit)
    }

    fn solve_b_plane<const N: usize>(
        &self,
        component:usize,
        xy:[usize;2],
        references:[&Reference;2],
        vectors:[Vector;2],
        lists:u8,
        q:Quantization,
        wrap:fn(CoeffBuf<N>)->Coefficients,
    )->Option<SolvedBlock<N>> {
        let prediction = self.b_plane_prediction::<N>(component, xy, references, vectors, lists)?;
        self.solve_b_plane_prediction(component, xy, &prediction, q, wrap)
    }

    fn b_plane_prediction<const N: usize>(
        &self, component: usize, xy: [usize; 2], references: [&Reference; 2],
        vectors: [Vector; 2], lists: u8,
    ) -> Option<[[i32; N]; N]> {
        let plane=&self.planes[component];
        let chroma=component!=0;
        let filter = |i| self.reference_filter(xy, N, vectors[i], chroma);
        let filters = [filter(0)?,filter(1)?];
        let weight = if chroma {8} else {self.b_weight};
        let (sample_lists, sample_weight) = b_sample_lists(references, vectors, lists, weight);
        Some(predict_b_references::<N>(
            filters, references.map(|reference| self.motion_reference(reference)),
            component, plane.stride, sample_lists, sample_weight,
        ))
    }

    fn solve_b_plane_prediction<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> Option<SolvedBlock<N>> {
        self.solve_b_prediction(component, [x, y], prediction, q, wrap, i64::MAX, i64::MAX)
    }

    fn solve_b_prediction<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients, limit: i64, acceptance: i64,
    ) -> Option<SolvedBlock<N>> {
        let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let meta = self.solve_b_prediction_into(component, [x, y], prediction, q, wrap, limit, acceptance, &mut recon)?;
        // SAFETY: solve_b_prediction_into initialized recon before returning Some.
        Some(meta.into_block(unsafe { recon.assume_init() }))
    }

    fn solve_b_prediction_into<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients, limit: i64, acceptance: i64,
        out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
    ) -> Option<SolvedMeta> {
        let chroma = component != 0;
        let solve = |out: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
            let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
            self.planes[component].source_block_into::<N>(x, y, &mut source_buf);
            // SAFETY: source_block_into initialized all elements of source_buf.
            let source = unsafe { source_buf.assume_init_ref() };
            solve_inter_coefficients_into(
                source, prediction, Scan::Diagonal, Kind::Dct, 8,
                AdaptiveOptions {
                    scaling: self.options.video_scaling.list(false, chroma),
                    residual_rate: self.options.residual_rate.map(|rate| rate.for_plane(chroma)),
                    ..self.options
                }, q.scale[component], q.lambda, wrap, limit, None, acceptance, out,
            )
        };
        if limit == i64::MAX && acceptance == i64::MAX {
            return self.inter_reconstructions.solve_into(component, [x, y], prediction, q,
                &self.options, true, wrap, out_reconstructed, solve);
        }
        solve(out_reconstructed)
    }

    fn split_b_transform(
        &self,refs:[&Reference;2],[x,y]:[usize;2],side:usize,q:Quantization,unit:&mut TemporalUnit
    ) {
        let (sizes, min_cost, penalty, error)=bsplit_options();
        let selector=1<<(side.ilog2() as usize-3);
        if sizes & selector==0 || unit.partition.is_some() || unit.transform.is_some()
            || unit.cost < q.lambda*min_cost || split_settings().min<16 {
            return;
        }
        let half=side/2;
        let vectors=[unit.vector, unit.future];
        let coords=CHILDREN.map(|(dx,dy)|[x+dx*half,y+dy*half]);
        if side==8 {
            let before = unit.errors[0];
            let limit = before + before * error / 100;
            let mut distortion = 0;
            let mut parts = [None, None, None, None];
            for (xy, slot) in coords.into_iter().zip(&mut parts) {
                let Some(part) = self.solve_b_plane::<4>(0, xy, refs, vectors, unit.lists, q, Coefficients::N4) else { return; };
                distortion += part.distortion;
                if distortion > limit { return; }
                *slot = Some(part);
            }
            let current = self.solve_b_plane::<8>(0, [x, y], refs, vectors, unit.lists, q, Coefficients::N8).unwrap();
            // The common partition helper checks the passed-in error budget.
            unit.errors[0] = distortion;
            unit.consider_split_luma(parts.map(Option::unwrap), vectors, penalty * q.lambda, current.cost);
            if let Some(partition) = &mut unit.partition {
                partition.motion_partition = false;
            } else {
                unit.errors[0] = before;
            }
            return;
        }
        #[cfg(r328_split_planes)]
        if let Some(policy) = SplitPlanePolicy::get() {
            match side {
                16 => self.split_b_children::<8, 4, 16, 8>(refs, [x, y], q, unit, penalty, error, policy,
                    Coefficients::N8, Coefficients::N4),
                32 => self.split_b_children::<16, 8, 32, 16>(refs, [x, y], q, unit, penalty, error, policy,
                    Coefficients::N16, Coefficients::N8),
                _ => unreachable!(),
            }
            return;
        }
        let components=|xy:[usize;2],c:usize| {
            let sub=usize::from(c!=0);
            let pos=xy.map(|v|v>>sub);
            macro_rules! solve {
                ($n:literal,$wrap:expr)=>{{
                    let p=self.solve_b_plane::<$n>(c,pos,refs,vectors,unit.lists,q,$wrap)?;
                    Some((p.cost,p.distortion,p.block,
                        p.reconstructed.into_iter().flatten().map(|s|s as u8).collect::<Vec<_>>()))
                }}
            }
            match half>>sub {
                4=>solve!(4,Coefficients::N4),
                8=>solve!(8,Coefficients::N8),
                16=>solve!(16,Coefficients::N16),
                _=>None,
            }
        };
        let mut split=Vec::with_capacity(4);
        let mut sum=[0;3];
        let mut cost = q.lambda * (penalty + self.b_signal_bits([x, y], side, unit.b_motion()));
        let limits = unit.errors.map(|distortion| distortion + distortion * error / 100);
        for xy in coords {
            let mut parts = [None, None, None];
            for (component, slot) in parts.iter_mut().enumerate() {
                let Some(part) = components(xy, component) else { return; };
                cost += part.0;
                sum[component] += part.1;
                if cost >= unit.cost || sum[component] > limits[component] { return; }
                *slot = Some(part);
            }
            split.push(parts.map(Option::unwrap));
        }
        if !split.iter().flatten().any(|p| p.2.coded()) {
            return;
        }
        for component in 0..3 {
            let stride = side >> usize::from(component != 0);
            if unit.samples[component].len() < stride * stride {
                unit.samples[component].resize(stride * stride, 0);
            }
        }
        let mut split=split.into_iter();
        let children=Box::new(CHILDREN.map(|(dx,dy)|{
            let data=split.next().unwrap();
            let mut component=0;
            let blocks=data.map(|(_,_,block,pixels)| {
                let sub=usize::from(component!=0);
                let stride=side>>sub;
                let width=half>>sub;
                let origin=dy*width*stride+dx*width;
                for (y,row) in pixels.chunks_exact(width).enumerate() {
                    let at=origin+y*stride;
                    unit.samples[component][at..at+width].copy_from_slice(row);
                }
                component+=1;
                Some(block)
            });
            TransformTree::Leaf(blocks)
        }));
        unit.transform=Some(Box::new(TransformTree::Split {children,chroma:[None,None]}));
        unit.cost=cost;
        unit.errors=sum;
    }

    fn scroll_edge(
        &self,
        reference: &Reference,
        x: usize,
        y: usize,
        side: usize,
        q: Quantization,
    ) -> Option<TemporalUnit> {
        let luma = &self.planes[0];
        let shift = self.shift;
        debug_assert_ne!(shift, 0);
        debug_assert_eq!(shift % 2, 0);
        // HEVC extends the coded picture with its outermost sample. Check
        // the in-picture rows we will read, including the replicated row.
        let row = |y| reference_row(y, shift, luma.rows);
        let start = row(y);
        let end = row(y + side - 1) + 1;
        if !reference.contains([[x, start], [x + side, end]], luma.stride) {
            return None;
        }
        let mut sad = 0;
        for dy in (0..side).step_by(2) {
            let at = row(y + dy) * luma.stride + x;
            for dx in (0..side).step_by(2) {
                let predicted = reference.planes[0][at + dx];
                sad += luma.original(x + dx, y + dy).abs_diff(i32::from(predicted));
            }
        }
        let can_split = self.split_scroll_edge && side == MIN_CU;
        let cheap = sad <= 12 * (side * side / 4) as u32;
        if !cheap && !can_split {
            return None;
        }
        let (mut unit, luma_cost) = self.solve_temporal_unit(
            reference,
            [x, y],
            side,
            Vector::vertical(shift),
            q,
            [
                TemporalPrediction::ExtendedVertical(shift),
                TemporalPrediction::ExtendedVertical(shift / 2),
                TemporalPrediction::ExtendedVertical(shift / 2),
            ],
        );
        if can_split && unit.coded() && unit.cost > 12 * q.lambda {
            self.split_edge_residual(reference, [x, y], q, luma_cost, &mut unit);
        }
        (cheap || unit.partition.is_some()).then_some(unit)
    }

    fn split_edge_residual(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        q: Quantization,
        luma_cost: i64,
        unit: &mut TemporalUnit,
    ) {
        const HALF: usize = MIN_CU / 2;
        let unchanged = TemporalPrediction::ExtendedVertical(self.shift);
        let evaluate = |dx, dy, prediction| {
            solve_temporal_block(
                &self.planes[0],
                &reference.planes[0],
                [x + dx * HALF, y + dy * HALF],
                prediction,
                self.options,
                q.scale[0],
                q.lambda,
                Coefficients::N4,
            )
        };
        let mut luma = CHILDREN.map(|(dx, dy)| evaluate(dx, dy, unchanged));
        let mut vectors = [unit.vector; 2];
        let mut extra = 0;
        if self.neutral_chroma && self.allow_edge_search {
            // Keep the nominal scroll vector on the overlapping half. The
            // exposed half can use another position from the preceding frame.
            let outer = usize::from(self.shift > 0);
            if let Some((mv, penalty)) = self.edge_half_vector(reference, [x, y + outer * HALF], q)
            {
                let trial =
                    [0, 1].map(|dx| evaluate(dx, outer, TemporalPrediction::ExtendedInteger(mv)));
                let old = &luma[2 * outer..2 * outer + 2];
                let alt_cost = trial.iter().map(|b| b.cost).sum::<i64>() + penalty;
                let alt_error = trial.iter().map(|b| b.distortion).sum::<i64>();
                if alt_cost < old.iter().map(|b| b.cost).sum()
                    && alt_error <= old.iter().map(|b| b.distortion).sum()
                {
                    let [a, b] = trial;
                    luma[2 * outer] = a;
                    luma[2 * outer + 1] = b;
                    vectors[outer] = Vector {
                        x: mv[0] * 4,
                        y: mv[1] * 4,
                    };
                    extra = penalty;
                }
            }
        }
        unit.consider_split_luma(luma, vectors, 6 * q.lambda + extra, luma_cost);
    }

    fn edge_half_vector(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        q: Quantization,
    ) -> Option<([i16; 2], i64)> {
        let plane = &self.planes[0];
        let [w, h] = [plane.stride, plane.rows];
        let original = i16::from(self.shift);
        let offset = |base: usize, by: i16, end: usize| {
            base.saturating_add_signed(isize::from(by)).min(end - 1)
        };
        let s = std::array::from_fn::<_, 4, _>(|row| {
            std::array::from_fn::<_, 4, _>(|column| {
                plane.original(x + 2 * column + (row & 1), y + row) as u8
            })
        });
        let columns = |dx| std::array::from_fn::<_, 8, _>(|i| offset(x + i, dx, w));
        let lines = |dy| std::array::from_fn::<_, 4, _>(|i| offset(y + i, dy, h));
        let previous = &reference.planes[0];
        let score = |xs: [usize; 8], ys: [usize; 4], limit: u32| {
            let mut sad = 0;
            for (i, (src, y)) in s.into_iter().zip(ys).enumerate() {
                let line = &previous[y * w..][..w];
                for (j, a) in src.into_iter().enumerate() {
                    sad += u32::from(a.abs_diff(line[xs[2 * j + (i & 1)]]));
                }
                if sad >= limit {
                    return None;
                }
            }
            reference
                .contains([[xs[0], ys[0]], [xs[7] + 1, ys[3] + 1]], w)
                .then_some(sad)
        };
        let base = score(columns(0), lines(original), u32::MAX)?;
        if base < 16 * 5 {
            return None;
        }
        let mut best = (base * 3 / 4, [0, original], 0);
        const HORIZONTAL: i16 = 8;
        const VERTICAL: i16 = 18;
        let bins = |d: i16| {
            u32::from(d.unsigned_abs())
                .checked_ilog2()
                .map_or(0, |n| n * 2 + 3)
        };
        let xs = std::array::from_fn::<_, 17, _>(|i| columns(i as i16 - HORIZONTAL));
        let xbins = std::array::from_fn::<_, 17, _>(|i| bins(i as i16 - HORIZONTAL));
        let rate = q.scale[0] as u32 / 128;
        // Score a staggered grid first; only the best alternative needs
        // transform coding and a full reconstructed-pixel error calculation.
        for dy in original - VERTICAL..=original + VERTICAL {
            let ys = lines(dy);
            let common = 4 + bins(dy - original);
            for (i, (columns, signaling)) in xs.iter().zip(xbins).enumerate() {
                let dx = i as i16 - HORIZONTAL;
                if dx == 0 && dy == original {
                    continue;
                }
                let bins = common + signaling;
                let budget = (bins * rate).max(3);
                if best.0 <= budget {
                    continue;
                }
                if let Some(sad) = score(*columns, ys, best.0 - budget) {
                    best = (sad + budget, [dx, dy], bins);
                }
            }
        }
        (best.2 != 0).then_some((best.1, q.lambda * i64::from(best.2)))
    }

    fn rank_p_motion(
        &self, reference: &Reference, x: usize, y: usize, side: usize, [budget,bias,radius,metric,gate]: [i64;5],
    ) -> Vec<Vector> {
        let luma = &self.planes[0];
        let pixels = &reference.planes[0];
        let samples = 8.min(side);
        let stride = side / samples;
        let inset = stride / 2;
        let mut source = [0;64];
        let mut base = 0;
        let error = |a: i32, b: i32| {
            let delta = i64::from(a-b).abs();
            if metric == 1 { delta * delta } else { delta }
        };
        for row in 0..samples {
            for col in 0..samples {
                let i = x + col * stride + inset;
                let j = y + row * stride + inset;
                let a = luma.original(i, j);
                source[row*samples+col] = a;
                base += error(a,i32::from(pixels[j*luma.stride+i]));
            }
        }
        let rate = |v: Vector| v.estimated_bits() * bias;
        let score = |v: Vector, mut best: i64| {
            let rx = x.checked_add_signed(isize::from(v.x.div_euclid(4)))?;
            let ry = y.checked_add_signed(isize::from(v.y.div_euclid(4)))?;
            let fx = i32::from(v.x.rem_euclid(4));
            let fy = i32::from(v.y.rem_euclid(4));
            let hx = usize::from(fx != 0);
            let hy = usize::from(fy != 0);
            if rx + side + hx > luma.stride || ry + side + hy > luma.rows {return None}
            let weights = [(4-fx)*(4-fy), fx*(4-fy), (4-fx)*fy, fx*fy];
            let hy = hy*luma.stride;
            let mut score = rate(v);
            best = best.max(1);
            for row in 0..samples {
                let line = (ry+row*stride+inset)*luma.stride+rx+inset;
                for col in 0..samples {
                    let at=line+col*stride;
                    let values=[pixels[at],pixels[at+hx],pixels[at+hy],pixels[at+hy+hx]];
                    let predicted = (weights.into_iter().zip(values)
                        .map(|(w,p)|w*i32::from(p)).sum::<i32>()+8)>>4;
                    score += error(source[row*samples+col],predicted);
                }
                if score >= best {return None}
            }
            self.motion_filters(reference,[x,y],side,v).map(|_|score)
        };
        let mut candidates = Vec::with_capacity((budget+1) as usize);
        let add = |v: Vector, c: &mut Vec<(i64, Vector)>| {
            if v == Vector::ZERO || c.iter().any(|u|u.1==v) {return;}
            let limit = if c.len() < budget as usize {
                base * (102 + gate) / 100
            } else {
                c.last().unwrap().0
            };
            if let Some(s) = score(v,limit) {
                let pos = c.partition_point(|p|p.0<=s);
                c.insert(pos,(s,v));
                c.truncate(budget as usize);
            }
        };
        for size in [2,4,8,12] {
            if i64::from(size)>radius {break}
            for dy in [-size,0,size] {
                for dx in [-size,0,size] {
                    add(Vector{x:dx,y:dy},&mut candidates);
                }
            }
        }
        for center in [Vector::ZERO, candidates.first().map_or(Vector::ZERO, |c|c.1)] {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    add(Vector{x:center.x+dx,y:center.y+dy},&mut candidates);
                }
            }
        }
        candidates.into_iter().map(|c|c.1).collect()
    }

    fn dense_motion_candidates(
        &self, reference: &Reference, position: [usize; 2], side: usize, budget: usize, radius: i16,
        parent: Option<BMotion>,
    ) -> Vec<Vector> {
        let probe = MotionProbe::new(&self.planes[0], position, side, budget);
        let seed = self.p_motion_seeds(position, side, false);
        self.rank_dense_motion(reference, &probe, budget, radius, i32::MAX, seed,
            parent.map(|motion| motion.vectors[0]))
    }

    fn search_motion<const FINE: bool>(
        &self,
        reference: &Reference,
        x: usize,
        y: usize,
        side: usize,
    ) -> Option<Vector> {
        const STEPS: [(i16, i16); 8] = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ];
        let plane = &self.planes[0];
        let pixels = &reference.planes[0];
        let step = side / 4;
        let inset = if FINE { step / 2 } else { 0 };
        let mut src = [0i32; 16];
        let mut base = 0u32;
        for row in 0..4 {
            for col in 0..4 {
                let (x, y) = (x + col * step + inset, y + row * step + inset);
                let sample = plane.original(x, y);
                src[row * 4 + col] = sample;
                base += sample.abs_diff(i32::from(pixels[y * plane.stride + x]));
            }
        }
        // The full reconstruction ranks the displaced candidate. Allow
        // closer sampled errors on continuous color scenes, where a small
        // shift can still reduce the coded residual.
        let mut limit = if self.use_inter_neighbours {
            (base * 94 / 100).min(base.saturating_sub(4))
        } else {
            (base * 3 / 4).min(base.saturating_sub(if FINE { 10 } else { 12 }))
        };
        if limit == 0 {
            return None;
        }
        let score = |vector: Vector, limit: u32| {
            let Vector { x: dx, y: dy } = vector;
            let rx = x.checked_add_signed(isize::from(dx.div_euclid(4)))?;
            let ry = y.checked_add_signed(isize::from(dy.div_euclid(4)))?;
            let fx = i32::from(dx.rem_euclid(4));
            let fy = i32::from(dy.rem_euclid(4));
            let hx = usize::from(fx != 0);
            let hy = usize::from(fy != 0);
            if rx + side + hx > plane.stride || ry + side + hy > plane.rows {
                return None;
            }
            let weights = [(4 - fx) * (4 - fy), fx * (4 - fy), (4 - fx) * fy, fx * fy];
            let hy = hy * plane.stride;
            let mut error = 0;
            for row in 0..4 {
                let at = (ry + row * step + inset) * plane.stride + rx + inset;
                for col in 0..4 {
                    let at = at + col * step;
                    let a = i32::from(pixels[at]);
                    let b = i32::from(pixels[at + hx]);
                    let c = i32::from(pixels[at + hy]);
                    let d = i32::from(pixels[at + hx + hy]);
                    // Bilinear scoring ranks vectors. The final candidate
                    // uses the HEVC interpolation filters and coded residuals.
                    let prediction = if FINE {
                        (weights[0] * a + weights[1] * b + weights[2] * c + weights[3] * d + 8) >> 4
                    } else {
                        (a + b + c + d + 2) >> 2
                    };
                    error += src[row * 4 + col].abs_diff(prediction);
                }
                if error >= limit {
                    return None;
                }
            }
            self.motion_filters(reference, [x, y], side, vector)
                .map(|_| error)
        };
        let mut best = Vector::ZERO;
        for (dx, dy) in STEPS {
            let vector = Vector {
                x: dx * 2,
                y: dy * 2,
            };
            if let Some(error) = score(vector, limit) {
                best = vector;
                limit = error;
            }
        }
        if FINE && self.use_inter_neighbours {
            for (dx, dy) in STEPS {
                let v = Vector {
                    x: dx * 4,
                    y: dy * 4,
                };
                if let Some(error) = score(v, limit) {
                    best = v;
                    limit = error;
                }
            }
        }
        let (center, radius) = if FINE { (best, 1) } else { (Vector::ZERO, 4) };
        for (dx, dy) in STEPS {
            let vector = Vector {
                x: center.x + dx * radius,
                y: center.y + dy * radius,
            };
            if let Some(error) = score(vector, limit) {
                best = vector;
                limit = error;
            }
        }
        (best != Vector::ZERO).then_some(best)
    }

    #[inline]
    fn motion_reference<'r>(&'r self, reference: &'r Reference) -> &'r Reference {
        if let Some(frame) = self.frame_motion {
            frame.references.iter().find_map(|&(local, full)| {
                std::ptr::eq(local, reference).then_some(full)
            }).expect("motion reference belongs to the current slice")
        } else {
            reference
        }
    }

    #[inline]
    fn motion_position(&self, [x, y]: [usize; 2], chroma: bool) -> [usize; 2] {
        [x, y + self.frame_motion.map_or(0, |frame| frame.top >> usize::from(chroma))]
    }

    #[inline]
    fn motion_height(&self, chroma: bool) -> usize {
        let shift = usize::from(chroma);
        self.frame_motion.map_or(self.planes[shift].rows, |frame| frame.height >> shift)
    }

    #[inline]
    fn seed_position(&self, [x, y]: [usize; 2]) -> ([usize; 2], usize) {
        if let Some((top, height)) = self.frame_motion.and_then(|frame| {
            frame.seed_height.map(|height| (frame.top, height))
        }) {
            ([x, y + top], height)
        } else {
            ([x, y], self.planes[0].height)
        }
    }

    fn reference_filter(
        &self,
        position: [usize; 2],
        side: usize,
        vector: Vector,
        chroma: bool,
    ) -> Option<Interpolation> {
        let plane = &self.planes[usize::from(chroma)];
        let dimensions = [plane.stride, self.motion_height(chroma)];
        let position = self.motion_position(position, chroma);
        let margin = self.boundary_motion.margin;
        let margin = if chroma { margin.div_ceil(2) } else { margin };
        if margin != 0 {
            Interpolation::with_boundary(position, side, dimensions,
                                         vector, chroma, margin)
        } else {
            Interpolation::new(position, side, dimensions, vector, chroma)
        }
    }

    fn motion_filters(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
    ) -> Option<[Interpolation; 2]> {
        let luma = &self.planes[0];
        let y_filter = self.reference_filter([x, y], side, vector, false)?;
        let c_filter = self.reference_filter([x / 2, y / 2], side / 2, vector, true)?;
        let reference = self.motion_reference(reference);
        (reference.contains(y_filter.bounds(false), luma.stride)
            && reference.contains(c_filter.bounds(true), luma.stride))
        .then_some([y_filter, c_filter])
    }

    fn make_temporal(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
    ) -> Option<TemporalUnit> {
        let predictions = if vector == Vector::ZERO {
            [TemporalPrediction::CoLocated; 3]
        } else {
            let [y_filter, c_filter] = self.motion_filters(reference, [x, y], side, vector)?;
            [y_filter, c_filter, c_filter].map(TemporalPrediction::Filtered)
        };
        let (mut unit, luma_cost) =
            self.solve_temporal_unit(reference, [x, y], side, vector, q, predictions);
        if side == MIN_CU && self.use_inter_neighbours && !self.bidirectional && unit.coded() && luma_cost > q.lambda * 18
        {
            self.refine_inter_luma4(&mut unit, reference, [x, y], q, luma_cost, split_settings().short);
        }
        let params = split_settings();
        if side >= params.min && params.min >= 16 && side > MIN_CU
            && self.use_inter_neighbours && unit.coded() && unit.cost >= q.lambda * params.threshold
            && !(self.bidirectional && defer_b_transform_search())
            && !(!self.bidirectional && self.p_distances[0] > 0 && defer_p_transform())
        {
            self.split_inter_tu(&mut unit, reference, [x, y], side, q, params.inter_depth());
        }
        if self.p_distances[0] > 0 && p_amvp_rate() & 1 != 0
            && unit.partition.as_ref().is_none_or(|part| !part.motion_partition)
        {
            let older = self.older_reference.is_some_and(|past| std::ptr::eq(past, reference));
            let rate = self.p_motion_bits([x, y], side, vector, older);
            unit.cost += q.lambda * (rate - vector.estimated_bits());
        }
        Some(unit)
    }

    fn refine_inter_luma4(&self, unit: &mut TemporalUnit, reference: &Reference,
                          [x, y]: [usize; 2], q: Quantization, luma_cost: i64, regular_motion: bool) {
        let vector = unit.vector;
        let luma = &self.planes[0];
        const HALF: usize = MIN_CU / 2;
        let from = &self.motion_reference(reference).planes[0];
        let header = if regular_motion { 2 } else { 6 };
        let syntax = header * q.lambda;
        let mut options = self.options;
        let mut fit_split_levels = false;
        if cfg!(r333_p_tu4_levels) && regular_motion && !self.bidirectional && self.p_distances[0] > 0 {
            let strength = crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R333_P_TU4_LEVELS")
                .ok().and_then(|raw| raw.parse::<i64>().ok()).filter(|&value| value > 0));
            if let Some((rate, strength)) = options.residual_rate.as_mut().zip(strength) {
                // These alternatives affect only the four luma transforms.
                // The enclosing CU keeps its motion, chroma and quantizer.
                rate.group_search = Some(ResidualGroupPolicy {
                    min_side: HALF,
                    planes: 1,
                    strength: strength.clamp(1, 250),
                });
                fit_split_levels = true;
            }
        }
        let parts = if cfg!(r259_small_tu_cutoff) || fit_split_levels {
            let mut remaining_cost = luma_cost - syntax;
            let mut remaining_error = unit.errors[0];
            let predicted = if vector == Vector::ZERO {
                std::array::from_fn(|row| std::array::from_fn(|col| {
                    i32::from(from[(y + row) * luma.stride + x + col])
                }))
            } else {
                let filter = self.reference_filter([x, y], MIN_CU, vector, false)
                    .expect("enclosing motion already checked prediction");
                filter.predict::<MIN_CU>(from, luma.stride)
            };
            let mut parts = [None, None, None, None];
            for ((dx, dy), slot) in CHILDREN.into_iter().zip(&mut parts) {
                let cx = dx * HALF;
                let cy = dy * HALF;
                let source = luma.source_block::<HALF>(x + cx, y + cy);
                let quadrant = std::array::from_fn(|row| std::array::from_fn(|col| {
                    predicted[cy + row][cx + col]
                }));
                let Some(part) = solve_temporal_prediction_bounded(
                    &source, &quadrant, options, q.scale[0], q.lambda, remaining_cost, Coefficients::N4,
                ) else { return; };
                if part.distortion > remaining_error {
                    return;
                }
                remaining_cost -= part.cost;
                remaining_error -= part.distortion;
                *slot = Some(part);
            }
            parts.map(Option::unwrap)
        } else {
            CHILDREN.map(|(dx, dy)| {
                let position = [x + dx * HALF, y + dy * HALF];
                let prediction = if vector == Vector::ZERO {
                    TemporalPrediction::CoLocated
                } else {
                    // The enclosing motion trial checked the taps for the whole block.
                    let filter = self.reference_filter(position, HALF, vector, false)
                        .expect("enclosing motion already checked prediction");
                    TemporalPrediction::Filtered(filter)
                };
                solve_temporal_block(luma, from, position, prediction, self.options, q.scale[0], q.lambda, Coefficients::N4)
            })
        };
        unit.consider_split_luma(parts, [vector; 2], syntax, luma_cost);
        if let Some(edge) = &mut unit.partition { edge.motion_partition = !regular_motion; }
    }

    fn split_inter_tu(
        &self,
        unit: &mut TemporalUnit,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        depth: u8,
    ) {
        let half = side / 2;
        let vector = unit.vector;
        let whole_cost = unit.cost;
        let header = q.lambda * (3 + vector.estimated_bits());
        let mut split_cost = header + q.lambda * 6;
        let mut errors = [0; 3];
        let mut split = [None, None, None, None];
        let level = if depth == 1 && !self.bidirectional { p_transform_bound() } else { 0 };
        let mut order = [0, 1, 2, 3];
        if side == CTU && level >= 3 {
            let source = &self.planes[0];
            let weight = |i: usize| {
                let (dx, dy) = CHILDREN[i];
                let [left, top] = [dx * half, dy * half];
                let mut error = 0i64;
                for row in (top + 2..top+half).step_by(4) {
                    for col in (left + 2..left+half).step_by(4) {
                        let reconstructed = i32::from(unit.samples[0][row * side + col]);
                        error += i64::from(source.original(x + col, y + row)-reconstructed).pow(2);
                    }
                }
                std::cmp::Reverse(error)
            };
            let priorities = order.map(weight);
            order.sort_by_key(|&i| priorities[i]);
        }
        for i in order {
            let (dx, dy) = CHILDREN[i];
            let xy = [x + dx * half, y + dy * half];
            let predicts = if vector == Vector::ZERO {
                [TemporalPrediction::CoLocated; 3]
            } else {
                let Some([luma, chroma]) = self.motion_filters(reference, xy, half, vector) else {
                    return;
                };
                [luma, chroma, chroma].map(TemporalPrediction::Filtered)
            };
            let bound = (level != 0).then(|| {
                InterPlaneBound {
                    limit_search: level >= 2,
                    cost: whole_cost - split_cost,
                    distortion: std::array::from_fn(|c| unit.errors[c] + unit.errors[c] / 8 - errors[c]),
                }
            });
            let Some((mut trial, luma_cost)) =
                self.solve_temporal_unit_bounded(reference, xy, half, vector, q, predicts, bound)
            else {
                return;
            };
            let params = split_settings();
            let residual_cost = trial.cost - trial.errors.iter().sum::<i64>() - header;
            if depth > 1 && trial.coded() && residual_cost >= params.min_recursive_rate * q.lambda {
                if half >= 16 {
                    self.split_inter_tu(&mut trial, reference, xy, half, q, depth - 1);
                } else if params.split_luma4 {
                    self.refine_inter_luma4(&mut trial, reference, xy, q, luma_cost, true);
                }
            }
            split_cost += trial.cost - header;
            if split_cost >= whole_cost { return; }
            for (total, value) in errors.iter_mut().zip(trial.errors) { *total += value; }
            split[i] = Some(trial);
        }
        if !split.iter().flatten().any(TemporalUnit::coded)
            || errors.into_iter().zip(unit.errors).any(|(a,b)| a > b + b / 8)
        {
            return;
        }
        let mut split = split.into_iter();
        let children = Box::new(CHILDREN.map(|(dx,dy)| {
            let part = split.next().unwrap().unwrap();
            for (c, src) in part.samples.iter().enumerate() {
                let shift = usize::from(c != 0);
                let root_width = side >> shift;
                let width = half >> shift;
                let origin = dy * width * root_width + dx * width;
                for (y, row) in src.chunks_exact(width).enumerate() {
                    let at = origin + y * root_width;
                    unit.samples[c][at..at+width].copy_from_slice(row);
                }
            }
            if let Some(tree) = part.transform { *tree }
            else if let Some(split) = part.partition {
                let [_, cb, cr] = part.blocks;
                let children = Box::new(split.luma.map(|c| TransformTree::Leaf([Some(c), None, None])));
                TransformTree::Split { children, chroma: [Some(cb), Some(cr)] }
            } else { TransformTree::Leaf(part.blocks.map(Some)) }
        }));
        unit.transform=Some(Box::new(TransformTree::Split {children,chroma:[None,None]}));
        unit.cost=split_cost;
        unit.errors=errors;
    }

    fn solve_temporal_unit(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
        predictions: [TemporalPrediction; 3],
    ) -> (TemporalUnit, i64) {
        self.solve_temporal_unit_bounded(reference, [x, y], side, vector, q, predictions, None)
            .expect("unbounded temporal unit")
    }

    fn solve_temporal_unit_bounded(
        &self,
        reference: &Reference,
        [x, y]: [usize; 2],
        side: usize,
        vector: Vector,
        q: Quantization,
        predictions: [TemporalPrediction; 3],
        bound: Option<InterPlaneBound>,
    ) -> Option<(TemporalUnit, i64)> {
        let solve_plane = |component: usize, used: i64| {
            let shift = usize::from(component != 0);
            if component != 0 && self.neutral_chroma {
                return Some((
                    q.lambda,
                    0,
                    Block {
                        coefficients: None,
                        scan: Scan::Diagonal,
                        skip: false,
                    },
                    Vec::new(),
                ));
            }
            let plane = &self.planes[component];
            let position = [x >> shift, y >> shift];
            let options = self.temporal_plane_options(component);
            let prediction = predictions[component];
            let from = match prediction {
                TemporalPrediction::Filtered(_) => &self.motion_reference(reference).planes[component],
                _ => &reference.planes[component],
            };
            let ceiling = bound.filter(|b| b.limit_search).map_or(i64::MAX, |b| b.cost - used);
            macro_rules! solve {
                ($n:literal, $wrap:path) => {{
                    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    temporal_pixels_into::<$n, _>(plane, from, position, prediction, &mut predicted_buf);
                    // SAFETY: temporal_pixels_into initialized all elements of predicted_buf.
                    let predicted = unsafe { predicted_buf.assume_init_ref() };
                    let mut recon_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    let calculate = |out: &mut std::mem::MaybeUninit<[[i32; $n]; $n]>| {
                        let mut source_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                        plane.source_block_into::<$n>(position[0], position[1], &mut source_buf);
                        // SAFETY: source_block_into initialized all elements of source_buf.
                        let source = unsafe { source_buf.assume_init_ref() };
                        solve_temporal_prediction_into(
                            source, predicted, options,
                            q.scale[component], q.lambda, ceiling, $wrap, out,
                        )
                    };
                    let solved = if ceiling == i64::MAX {
                        self.inter_reconstructions.solve_into(component, position, predicted, q,
                            &options, false, $wrap, &mut recon_buf, calculate)
                    } else {
                        calculate(&mut recon_buf)
                    }?;
                    // SAFETY: solved is Some, so recon_buf is fully initialized.
                    Some((solved.cost, solved.distortion, solved.block,
                        b_reconstruction_samples(unsafe { recon_buf.assume_init_ref() })))
                }};
            }
            match side >> shift {
                4 => solve!(4, Coefficients::N4),
                8 => solve!(8, Coefficients::N8),
                16 => solve!(16, Coefficients::N16),
                32 => solve!(32, Coefficients::N32),
                _ => unreachable!(),
            }
        };
        let y = solve_plane(0, 0)?;
        if bound.is_some_and(|b| y.0 >= b.cost || y.1 > b.distortion[0]) {
            return None;
        }
        let cb = solve_plane(1, y.0)?;
        if bound.is_some_and(|b| y.0 + cb.0 >= b.cost || cb.1 > b.distortion[1]) {
            return None;
        }
        let cr = solve_plane(2, y.0 + cb.0)?;
        if bound.is_some_and(|b| y.0 + cb.0 + cr.0 >= b.cost || cr.1 > b.distortion[2]) {
            return None;
        }
        Some((
            TemporalUnit {
                b_rectangles: None,
                vector,
                older: false,
                b_indices: [0; 2],
                future:Vector::ZERO,
                lists: if self.bidirectional {3} else {1},
                errors: [y.1, cb.1, cr.1],
                cost: y.0 + cb.0 + cr.0 + q.lambda * (3 + vector.estimated_bits()),
                blocks: [y.2, cb.2, cr.2],
                partition: None,
                transform: None,
                samples: [y.3, cb.3, cr.3],
            },
            y.0,
        ))
    }

    fn clear(&mut self, x: usize, y: usize, side: usize) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, plane) in self.planes[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            for row in y..y + side {
                let at = row * plane.stride + x;
                plane.reconstructed[at..at + side].fill(-1);
            }
        }
    }

    fn unit(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        mpm: [u8; 3],
        q: Quantization,
    ) -> CodingUnit {
        let strong_smooth = self.options.still_strong_smooth || super::intra::strong_intra_smoothing();
        let refs = self.planes[0].references_with_smoothing(x, y, side, self.depth, strong_smooth);
        let base_modes = if self.refine_intra && !self.neutral_chroma && color_intra_options() & 16 != 0 { 4 } else { 2 };
        let keep = base_modes;
        let (modes, keep, mode_limit) = if refs.is_constant() {
            // All predictions have the same sampled error. Prefer the two
            // cheapest signaling modes, keeping the ascending tie order.
            let mut candidates = mpm;
            candidates.sort_unstable();
            ([candidates[0], candidates[1], candidates[2], candidates[2], candidates[2], candidates[2], candidates[2], candidates[2]], keep, 4)
        } else {
            let limit = self.p_intra_modes.map_or(keep, |p| p.0.max(keep))
                .max(self.key_transform.filter(|p| side >= p.minimum_side).map_or(0, |p| p.modes))
                .min(8);
            #[cfg(r364_intra_rank)]
            let ranking = if side == CTU && self.depth == 8 && self.use_inter_neighbours
                && limit == 2
            {
                intra32_ranking()
            } else {
                0
            };
            #[cfg(not(r364_intra_rank))]
            let ranking = 0;
            let limit = if ranking >= 2 { 4 } else { limit };
            let mut source = [[[0; 4]; 4]; 16];
            let tile_count = side / 8;
            let phase = |tile: usize| {
                if ranking == 1 {
                    [(tile / tile_count) & 1, (tile % tile_count) & 1]
                } else {
                    [0; 2]
                }
            };
            for tile in 0..tile_count * tile_count {
                let [dx, dy] = phase(tile);
                let x = x + (tile % tile_count) * 8 + dx;
                let y = y + (tile / tile_count) * 8 + dy;
                source[tile] = std::array::from_fn(|row| {
                    std::array::from_fn(|col| self.planes[0].original(x + 2 * col, y + 2 * row))
                });
            }
            let mut modes = [(i64::MAX, 0); 8];
            let preferred = if cfg!(r158_intra_priority) { mpm.as_slice() } else { &[] };
            let satd_cap = if self.options.still_full_satd { 8usize.max(limit) } else { limit };
            for mode in preferred.iter().copied().chain((0..35).filter(|mode| !preferred.contains(mode))) {
                let prediction = refs.prediction(mode, true, self.depth);
                let mut satd = if mpm.contains(&mode) { 0 } else { side as i64 };
                for (tile, samples) in source[..tile_count * tile_count].iter().enumerate() {
                    let [dx, dy] = phase(tile);
                    let predicted = prediction.subsampled(
                        tile % tile_count * 8 + dx, tile / tile_count * 8 + dy,
                    );
                    let residual = std::array::from_fn(|row| {
                        std::array::from_fn(|col| samples[row][col] - predicted[row][col])
                    });
                    satd += transform::hadamard_cost(residual);
                    if (satd, mode) >= modes[satd_cap - 1] {
                        break;
                    }
                }
                // The mode number resolves ties regardless of visit order.
                if let Some(at) = modes[..satd_cap].iter().position(|entry| (satd, mode) < *entry) {
                    modes.copy_within(at..satd_cap - 1, at + 1);
                    modes[at] = (satd, mode);
                }
            }
            if ranking == 2 || self.options.still_full_satd {
                // Re-score shortlisted modes on the odd sample phase for higher accuracy.
                let mut odd = [[[0; 4]; 4]; 16];
                for tile in 0..tile_count * tile_count {
                    let tx = x + (tile % tile_count) * 8 + 1;
                    let ty = y + (tile / tile_count) * 8 + 1;
                    odd[tile] = std::array::from_fn(|row| {
                        std::array::from_fn(|col| self.planes[0].original(tx + 2 * col, ty + 2 * row))
                    });
                }
                for (score, mode) in &mut modes[..satd_cap] {
                    if *score == i64::MAX {
                        continue;
                    }
                    let prediction = refs.prediction(*mode, true, self.depth);
                    *score += if mpm.contains(mode) { 0 } else { side as i64 };
                    for (tile, samples) in odd[..tile_count * tile_count].iter().enumerate() {
                        let predicted = prediction.subsampled(
                            tile % tile_count * 8 + 1, tile / tile_count * 8 + 1,
                        );
                        let residual = std::array::from_fn(|row| {
                            std::array::from_fn(|col| samples[row][col] - predicted[row][col])
                        });
                        *score += transform::hadamard_cost(residual);
                    }
                }
                modes[..satd_cap].sort_unstable();
            }
            let retained = if ranking == 3 { 4 } else if self.options.still_full_satd {
                limit
            } else {
                self.p_intra_modes.map_or(keep, |(_, slack)| {
                    let ceiling = modes[keep - 1].0 * (100 + slack) / 100;
                    keep + modes[keep..limit].iter().take_while(|row| row.0 <= ceiling).count()
                })
            };
            let mut mode_ids = modes.map(|(_, mode)| mode);
            let mut retained = retained;
            if self.options.still_full_satd {
                // Guarantee all 3 MPMs are in the RDO shortlist if slots remain.
                for &m in &mpm {
                    if !mode_ids[..retained].contains(&m) {
                        if retained < 8 {
                            mode_ids[retained] = m;
                            retained += 1;
                        } else if limit < 8 {
                            mode_ids[limit - 1] = m;
                        }
                    }
                }
            }
            (mode_ids, retained, retained.max(limit))
        };
        let mut best: Option<CodingUnit> = None;
        let mut reconstruction = self.take_saved();
        let mut last_won = false;
        let guard_additions = keep > base_modes && self.bi_distance.is_some_and(|refs| {
            if refs[1][0] < 0 {
                refs[0][0] > 0 && guard_retained_intra_modes()
            } else {
                refs[0][0] > 0 && refs[1][0] > 0
                    && compound_intra_modes().is_some_and(|policy| policy.guard)
            }
        });
        #[cfg(r365_intra_trials)]
        let mut trials = if self.depth == 8 && self.use_inter_neighbours
            && !self.neutral_chroma
        {
            IntraTrialPolicy::for_side(side).and_then(|policy| IntraTrials::new(self, [x, y], side, policy))
        } else {
            None
        };
        for (rank, &mode) in modes[..keep].iter().enumerate() {
            let mode_bits = if mpm.contains(&mode) { 2 } else { 6 };
            // Each of the three planes costs at least one even with no residual.
            if best
                .as_ref()
                .is_some_and(|unit| unit.cost <= q.lambda * (mode_bits + 3))
            {
                break;
            }
            // Whole-unit trials only write inside the unit, so its outside
            // samples are unchanged. Split trials use newly reconstructed edges.
            let full_trial = |picture: &mut Self| {
                let explicit = picture.choose_chroma_mode(x / 2, y / 2, side / 2, mode);
                Some(picture.intra_with_chroma_fit([x, y], side, mode, explicit, q, &refs))
            };
            #[cfg(r365_intra_trials)]
            let candidate = if let Some(trials) = &mut trials {
                let limit = best.as_ref().map_or(i64::MAX, |unit| unit.cost - q.lambda * mode_bits);
                trials.evaluate(self, mode, q, &refs, limit)
            } else {
                full_trial(self)
            };
            #[cfg(not(r365_intra_trials))]
            let candidate = full_trial(self);
            let Some((explicit_chroma, TransformCandidate {
                mut cost,
                errors,
                tree: transform,
            })) = candidate else {
                last_won = false;
                continue;
            };
            cost += q.lambda * 2 * i64::from(explicit_chroma.is_some());
            cost += q.lambda * mode_bits;
            last_won = best.as_ref().is_none_or(|best| cost < best.cost
                && (!guard_additions || rank < base_modes
                    || errors.into_iter().zip(best.errors).all(|(trial, old)| trial <= old)));
            if last_won {
                let unit = CodingUnit {
                    luma: LumaModes::Whole(IntraMode {
                        value: mode,
                        predicted: mpm,
                    }),
                    explicit_chroma,
                    transform,
                    cost,
                    errors,
                };
                // The second mode cannot beat this cost, and the block is
                // below the transform split threshold at every allowed size.
                if cost == q.lambda * 5 {
                    self.recycle_saved(reconstruction);
                    return unit;
                }
                best = Some(unit);
                self.save(x, y, side, &mut reconstruction);
            }
        }
        let mut best = best.unwrap();
        // Try a split transform while keeping the chosen prediction mode.
        let allow_transform_split = side == MIN_CU || !self.key_layout.is_some_and(|policy| policy.keep_large);
        if allow_transform_split && best.cost > q.lambda * (side * side) as i64 / 2 {
            let mode = best.luma.first();
            let modes = [mode, chroma_mode(mode, best.explicit_chroma)];
            let split_initial = if self.options.still_exact_rate {
                q.lambda * (4 + best.luma.entries()[0].bits() + 2 * i64::from(best.explicit_chroma.is_some()))
            } else {
                q.lambda * 4
            };
            if let Some(trial) =
                self.split_transform([x, y], side, modes, q, split_initial, best.cost, None)
            {
                best.transform = trial.tree;
                best.cost = trial.cost;
                best.errors = trial.errors;
            } else {
                self.restore(x, y, side, &reconstruction);
            }
        } else if !last_won {
            self.restore(x, y, side, &reconstruction);
        }
        if side >= 16 && best.cost > q.lambda * (side * side) as i64 / 2
            && let Some(refs) = self.bi_distance
            && refs[1][0] > 0
            && let Some((span, minimum_side, count)) = anchor_split_directions()
            && refs[0][0] >= span && side >= minimum_side
        {
            self.try_split_directions(
                [x, y], side, q, mpm, modes[..keep.min(count)].iter().copied(),
                &mut best, &mut reconstruction, true,
            );
        }
        if let Some(policy) = self.key_transform.filter(|p| side >= p.minimum_side) {
            self.choose_key_transform([x, y], side, q, mpm, &modes[..mode_limit], policy, &mut best, &mut reconstruction);
        }
        if self.options.still_chroma_rdo && !self.neutral_chroma {
            self.optimize_still_chroma_mode([x, y], side, q, &mut best, &mut reconstruction);
        }
        if self.refine_intra && side == MIN_CU {
            if self.refine_shared && best.cost > q.lambda * 22 {
                let candidates = [modes[0], modes[1]].into_iter().chain(mpm).chain([0, 1, 10, 26]);
                self.try_split_directions(
                    [x, y], side, q, mpm, candidates, &mut best, &mut reconstruction, false,
                );
            }
            if best.cost > q.lambda * 18 {
                self.save(x, y, side, &mut reconstruction);
                self.clear(x, y, side);
                if let Some(split) = self.intra_parts([x, y], q, best.luma.first(), best.cost) {
                    self.recycle_saved(reconstruction);
                    return split;
                }
                self.restore(x, y, side, &reconstruction);
            }
        }
        self.recycle_saved(reconstruction);
        best
    }

    fn split_transform(
        &mut self,
        xy: [usize; 2],
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        cost: i64,
        limit: i64,
        maximum_errors: Option<[i64; 3]>,
    ) -> Option<TransformCandidate> {
        self.split_transform_to_depth(xy, side, modes, q, cost, limit, maximum_errors, 1)
    }

    fn split_transform_to_depth(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        mut cost: i64,
        limit: i64,
        maximum_errors: Option<[i64; 3]>,
        depth_left: u8,
    ) -> Option<TransformCandidate> {
        self.clear(x, y, side);
        let half = side / 2;
        let split_chroma = half >= 8;
        let mut errors = [0; 3];
        let mut split_reconstruction = if depth_left > 1 && half > 4 {
            Some(self.take_saved())
        } else {
            None
        };
        let over = |errors: [i64; 3]| maximum_errors.is_some_and(|bounds|
            errors.into_iter().zip(bounds).any(|(error, bound)| error > bound));
        let children = CHILDREN.map(|(dx, dy)| {
            if cost >= limit || over(errors) {
                return None;
            }
            let [x, y] = [x + dx * half, y + dy * half];
            let planes = [true, split_chroma, split_chroma];
            let mut child = if cfg!(r255_intra_search) && depth_left == 1 {
                let Some(child) = self.transform_up_to(x, y, half, modes, q, planes, None, limit - cost) else {
                    cost = limit;
                    return None;
                };
                child
            } else {
                self.transform(x, y, half, modes, q, planes, None)
            };
            if depth_left > 1 && half > 4 && child.cost > q.lambda * (half * half) as i64 / 3 {
                let inner_limit = if cfg!(r255_intra_search) { child.cost.min(limit - cost) } else { child.cost };
                if !cfg!(r255_intra_search) || inner_limit > q.lambda * 2 {
                    let saved = split_reconstruction.as_mut().unwrap();
                    self.save(x, y, half, saved);
                    if let Some(split) = self.split_transform_to_depth(
                        [x, y], half, modes, q, q.lambda * 2, inner_limit, None, depth_left - 1,
                    ) {
                        child = split;
                    } else {
                        self.restore(x, y, half, saved);
                    }
                }
            }
            cost += child.cost;
            for (sum, error) in errors.iter_mut().zip(child.errors) {
                *sum += error;
            }
            Some(child.tree)
        });
        if let Some(buf) = split_reconstruction {
            self.recycle_saved(buf);
        }
        let chroma = [1, 2].map(|component| {
            if split_chroma || cost >= limit || over(errors) {
                return None;
            }
            let (score, error, block) =
                self.block(component, x / 2, y / 2, half, modes[1], q, None);
            cost += score;
            errors[component] += error;
            Some(block)
        });
        (cost < limit && !over(errors)).then(|| TransformCandidate {
            tree: TransformTree::Split {
                children: Box::new(children.map(Option::unwrap)),
                chroma,
            },
            cost,
            errors,
        })
    }

    fn try_split_directions(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        predicted: [u8; 3],
        candidates: impl Iterator<Item = u8>,
        best: &mut CodingUnit,
        saved: &mut [Vec<i16>; 3],
        guard_chroma: bool,
    ) {
        // Each split transform can use edges reconstructed within this CU.
        let mut tried = 0u64;
        let mut keep = true;
        for value in candidates {
            let bit = 1 << value;
            if tried & bit != 0
                || (value == best.luma.first()
                    && matches!(best.transform, TransformTree::Split { .. }))
            {
                continue;
            }
            tried |= bit;
            if keep {
                self.save(x, y, side, saved);
            }
            let mode_bits = if predicted.contains(&value) { 2 } else { 6 };
            let limits = if guard_chroma {
                best.errors
            } else {
                [best.errors[0], i64::MAX, i64::MAX]
            };
            let trial = self.split_transform(
                [x, y],
                side,
                [value; 2],
                q,
                q.lambda * (4 + mode_bits),
                best.cost,
                Some(limits),
            );
            keep = trial.is_some();
            if let Some(trial) = trial {
                *best = CodingUnit {
                    luma: LumaModes::Whole(IntraMode { value, predicted }),
                    explicit_chroma: None,
                    transform: trial.tree,
                    cost: trial.cost,
                    errors: trial.errors,
                };
            }
        }
        if !keep {
            self.restore(x, y, side, saved);
        }
    }

    fn intra_parts(
        &mut self,
        [x, y]: [usize; 2],
        q: Quantization,
        whole: u8,
        limit: i64,
    ) -> Option<CodingUnit> {
        // Intra NxN at the minimum CU size implies four luma TUs. A single
        // 4×4 block per chroma plane is still shared by the four luma blocks.
        let mut modes = [IntraMode {
            value: 1,
            predicted: [0; 3],
        }; 4];
        let mut error = 0;
        let mut cost = q.lambda * 3;
        let children = CHILDREN.map(|(dx, dy)| {
            if cost >= limit {
                return None;
            }
            let index = dy * 2 + dx;
            let px = x + 4 * dx;
            let py = y + 4 * dy;
            let left = if dx > 0 {
                modes[index - 1].value
            } else if px == 0 {
                1
            } else {
                self.intra_mode_at(px - 1, py)
            };
            let top = if dy > 0 {
                modes[index - 2].value
            } else if py % self.coding_side == 0 {
                1
            } else {
                self.intra_mode_at(px, py - 1)
            };
            let predicted = most_probable(left, top);
            let plane = &mut self.planes[0];
            let refs = plane.references(px, py, 4, self.depth);
            let source = plane.source_block::<4>(px, py);
            let (mode, block) =
                search_intra_part(&refs, source, whole, predicted, q, self.depth, self.options);
            modes[index] = mode;
            plane.set_block(px, py, &block.reconstructed);
            cost += block.cost;
            error += block.distortion;
            Some(TransformTree::Leaf([Some(block.block), None, None]))
        });
        let first = modes[0];
        let mut errors = [error, 0, 0];
        let (explicit_chroma, chroma) = if self.options.still_chroma_rdo && !self.neutral_chroma {
            let mut best_choice: Option<(i64, Option<u8>, [i64; 2], [Option<Block>; 2], [Vec<i16>; 2])> = None;
            let [cx, cy] = [x / 2, y / 2];
            let refs = [1, 2].map(|c| self.planes[c].references(cx, cy, 4, self.depth));
            for cand in [None, Some(0), Some(1), Some(2), Some(3)] {
                let cmode = chroma_mode(first.value, cand);
                let mut ccost = q.lambda * 2 * i64::from(cand.is_some());
                let mut cerr = [0i64; 2];
                let blocks = [1, 2].map(|component| {
                    let (b_cost, b_err, blk) = self.block(component, cx, cy, 4, cmode, q, Some(&refs[component - 1]));
                    ccost += b_cost;
                    cerr[component - 1] = b_err;
                    Some(blk)
                });
                if best_choice.as_ref().is_none_or(|b| ccost < b.0) {
                    let snap = [1, 2].map(|c| {
                        let plane = &self.planes[c];
                        let mut v = Vec::with_capacity(16);
                        for row in cy..cy + 4 {
                            let start = row * plane.stride + cx;
                            v.extend_from_slice(&plane.reconstructed[start..start + 4]);
                        }
                        v
                    });
                    best_choice = Some((ccost, cand, cerr, blocks, snap));
                }
            }
            let (ccost, cand, cerr, blocks, snap) = best_choice.unwrap();
            for (c, pix) in [1, 2].into_iter().zip(snap) {
                let plane = &mut self.planes[c];
                for (row, src) in pix.chunks_exact(4).enumerate() {
                    let start = (cy + row) * plane.stride + cx;
                    plane.reconstructed[start..start + 4].copy_from_slice(src);
                }
            }
            cost += ccost;
            errors[1] = cerr[0];
            errors[2] = cerr[1];
            (cand, blocks)
        } else {
            let explicit_chroma = self.choose_chroma_mode(x / 2, y / 2, 4, first.value);
            let cmode = chroma_mode(first.value, explicit_chroma);
            let chroma = [1, 2].map(|component| {
                if self.neutral_chroma {
                    cost += q.lambda;
                    return Some(Block { coefficients: None, scan: Scan::Diagonal, skip: false });
                }
                let (bits, err, ru) = self.block(component, x / 2, y / 2, 4, cmode, q, None);
                cost += bits;
                errors[component] = err;
                Some(ru)
            });
            cost += q.lambda * 2 * i64::from(explicit_chroma.is_some());
            (explicit_chroma, chroma)
        };
        if cost >= limit {
            return None;
        }
        let luma = if modes.iter().all(|mode| mode.value == first.value) {
            // 2Nx2N with a split transform reconstructs the same samples
            // when all four directions agree. It can signal the mode once.
            let bits = modes.into_iter().map(IntraMode::bits).sum::<i64>();
            cost -= q.lambda * (bits - first.bits() - 1);
            LumaModes::Whole(first)
        } else {
            LumaModes::Parts(modes)
        };
        Some(CodingUnit {
            luma,
            explicit_chroma,
            transform: TransformTree::Split {children:Box::new(children.map(Option::unwrap)),chroma},
            cost,
            errors,
        })
    }

    fn optimize_still_chroma_mode(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        best: &mut CodingUnit,
        saved: &mut [Vec<i16>; 3],
    ) {
        let luma_mode = best.luma.first();
        let initial = best.explicit_chroma;
        let base_chroma_rate = |choice: Option<u8>| q.lambda * 2 * i64::from(choice.is_some());
        // Re-evaluate initial chroma to obtain exact chroma-only RD cost matching refit_intra_shape.
        self.save(x, y, side, saved);
        let base = self.refit_intra_shape(
            &best.transform, [x, y], side, [luma_mode, chroma_mode(luma_mode, initial)], q, false,
        );
        let base_total = base.cost + base_chroma_rate(initial);
        let mut winner_cost = base_total;
        let mut winner_choice = initial;
        let mut winner_tree: Option<TransformCandidate> = None;
        let mut best_chroma_pix = [Vec::new(), Vec::new()];
        let [cx, cy, cside] = [x / 2, y / 2, side / 2];
        for cand in [None, Some(0), Some(1), Some(2), Some(3)] {
            if cand == initial {
                continue;
            }
            self.clear_chroma_region([x, y], side);
            let trial = self.refit_intra_shape(
                &best.transform, [x, y], side, [luma_mode, chroma_mode(luma_mode, cand)], q, false,
            );
            let trial_total = trial.cost + base_chroma_rate(cand);
            if trial_total < winner_cost {
                winner_cost = trial_total;
                winner_choice = cand;
                winner_tree = Some(trial);
                for (i, plane) in self.planes[1..].iter().enumerate() {
                    best_chroma_pix[i].clear();
                    best_chroma_pix[i].reserve(cside * cside);
                    for row in cy..cy + cside {
                        let start = row * plane.stride + cx;
                        best_chroma_pix[i].extend_from_slice(&plane.reconstructed[start..start + cside]);
                    }
                }
            }
        }
        if let Some(trial) = winner_tree {
            for (i, plane) in self.planes[1..].iter_mut().enumerate() {
                for (row, src) in best_chroma_pix[i].chunks_exact(cside).enumerate() {
                    let start = (cy + row) * plane.stride + cx;
                    plane.reconstructed[start..start + cside].copy_from_slice(src);
                }
            }
            best.cost += winner_cost - base_total;
            best.explicit_chroma = winner_choice;
            best.transform = trial.tree;
            best.errors[1] = trial.errors[1];
            best.errors[2] = trial.errors[2];
        } else {
            self.restore(x, y, side, saved);
        }
    }

    fn choose_chroma_mode(&self, x: usize, y: usize, side: usize, luma: u8) -> Option<u8> {
        if !self.options.search_chroma || self.neutral_chroma {
            return None;
        }
        let refs = [1, 2].map(|index| self.planes[index].references(x, y, side, self.depth));
        best_intra_chroma(luma, (side * side) as i64, |mode| {
            self.intra_chroma_sample_cost(x, y, side, mode, &refs)
        })
    }

    fn intra_chroma_sample_cost(
        &self, x: usize, y: usize, side: usize, mode: u8, refs: &[References; 2],
    ) -> i64 {
        let mut cost = 0;
        for (plane, refs) in self.planes[1..].iter().zip(refs) {
            let prediction = refs.prediction(mode, false, self.depth);
            for row in (0..side).step_by(2) {
                for col in (0..side).step_by(2) {
                    let error = prediction.sample(col, row) - plane.original(x + col, y + row);
                    cost += i64::from(error).abs();
                }
            }
        }
        cost
    }

    #[inline]
    fn take_saved(&mut self) -> [Vec<i16>; 3] {
        self.save_pool
            .pop()
            .unwrap_or_else(|| std::array::from_fn(|_| Vec::new()))
    }

    #[inline]
    fn recycle_saved(&mut self, buf: [Vec<i16>; 3]) {
        self.save_pool.push(buf);
    }

    fn save(&self, x: usize, y: usize, side: usize, saved: &mut [Vec<i16>; 3]) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, pixels) in saved[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &self.planes[component];
            pixels.clear();
            pixels.reserve(side * side);
            for row in y..y + side {
                let start = row * plane.stride + x;
                pixels.extend_from_slice(&plane.reconstructed[start..start + side]);
            }
        }
    }

    fn restore(&mut self, x: usize, y: usize, side: usize, saved: &[Vec<i16>; 3]) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, pixels) in saved[..channels].iter().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &mut self.planes[component];
            for (row, src) in pixels.chunks_exact(side).enumerate() {
                let start = (y + row) * plane.stride + x;
                plane.reconstructed[start..start + side].copy_from_slice(src);
            }
        }
    }

    fn transform(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        active: [bool; 3],
        luma_refs: Option<&References>,
    ) -> TransformCandidate {
        self.transform_up_to(x, y, side, modes, q, active, luma_refs, i64::MAX)
            .expect("unbounded transform cost")
    }

    fn transform_up_to(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        active: [bool; 3],
        luma_refs: Option<&References>,
        limit: i64,
    ) -> Option<TransformCandidate> {
        let mut cost = 0;
        let mut errors = [0; 3];
        let blocks = std::array::from_fn(|component| {
            if !active[component] || cost >= limit {
                return None;
            }
            let shift = usize::from(component != 0);
            let (score, error, block) = self.block(
                component,
                x >> shift,
                y >> shift,
                side >> shift,
                modes[shift],
                q,
                if shift == 0 { luma_refs } else { None },
            );
            debug_assert!(score >= 0);
            cost += score;
            errors[component] += error;
            Some(block)
        });
        (cost < limit).then_some(TransformCandidate {
            cost,
            errors,
            tree: TransformTree::Leaf(blocks),
        })
    }

    fn block(
        &mut self,
        component: usize,
        x: usize,
        y: usize,
        side: usize,
        mode: u8,
        q: Quantization,
        refs: Option<&References>,
    ) -> (i64, i64, Block) {
        let luma = component == 0;
        let mut options = self.options;
        options.intra_residual = options.intra_residual
            .filter(|policy| side >= policy.minimum_side && policy.planes & (1 << component) != 0);
        #[cfg(r364_intra_size_policy)]
        if luma {
            options.intra_residual = intra_luma_size_policy(options.intra_residual, side);
        }
        let plane = &mut self.planes[component];
        if !luma && self.neutral_chroma {
            // Intra references and their midpoint fallback agree on 128.
            return (
                q.lambda,
                0,
                Block {
                    coefficients: None,
                    scan: Scan::Diagonal,
                    skip: false,
                },
            );
        }
        let fresh;
        let refs = match refs {
            Some(refs) => refs,
            None => {
                let smooth = luma && (self.options.still_strong_smooth || super::intra::strong_intra_smoothing());
                fresh = plane.references_with_smoothing(x, y, side, self.depth, smooth);
                &fresh
            }
        };
        match side {
            4 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N4,
            ),
            8 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N8,
            ),
            16 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N16,
            ),
            32 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N32,
            ),
            _ => unreachable!(),
        }
    }
}

pub(super) fn cell_shift(x: usize, y: usize) -> usize {
    (y % CTU / MIN_CU) * CU_PER_CTU + x % CTU / MIN_CU
}

fn ctu_index(x: usize, y: usize, width: usize) -> usize {
    y / CTU * width.div_ceil(CTU) + x / CTU
}

fn region_mask(x: usize, y: usize, side: usize) -> u16 {
    // A bit marks one 8×8 luma block in the CTU's 4×4 grid. A 16×16
    // region covers two adjacent pairs of bits in consecutive rows.
    match side {
        CTU => u16::MAX,
        16 => 0x33 << cell_shift(x, y),
        MIN_CU => 1 << cell_shift(x, y),
        _ => unreachable!(),
    }
}

impl Tree {
    fn mark_edges(
        &self,
        edges: &mut DeblockEdges,
        x: usize,
        y: usize,
        side: usize,
        qp: &mut u8,
        coded_qp: u8,
        bidirectional:bool,
    ) {
        match self {
            Self::Leaf(unit) => {
                // The group QP delta takes effect at its first CU with residuals.
                if *qp != coded_qp && (0..3).any(|component| unit.transform.coded(component)) {
                    *qp = coded_qp;
                }
                edges.quantizer(x, y, side, *qp);
                edges.record_prediction(x, y, side, None, false, false);
                unit.transform.mark_edges(edges, x, y, side);
            }
            Self::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    if let Some(child) = child {
                        child.mark_edges(edges, x + dx * half, y + dy * half, half, qp, coded_qp,bidirectional);
                    }
                }
            }
            Self::Copy(shift) => {
                debug_assert_eq!(*shift, 0);
                edges.quantizer(x, y, side, *qp);
                edges.mark(x, y, side);
                edges.record_prediction(x, y, side, Some(Vector::ZERO), false, false);
                if bidirectional { edges.record_b(x, y, side, BMotion::COLOCATED); }
            }
            Self::Temporal(unit) => {
                if unit.coded() {
                    *qp = coded_qp;
                }
                edges.quantizer(x, y, side, *qp);
                if let Some(rectangles) = unit.b_rectangles.as_deref() {
                    edges.record_rectangles([x, y], side, *rectangles, bidirectional);
                    if let Some(TransformTree::Split { children, .. }) = unit.transform.as_deref() {
                        let half = side / 2;
                        for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                            edges.record_transform_luma([x + dx * half, y + dy * half], half, child.coded(0));
                        }
                    } else if unit.transform.is_none() && unit.blocks[0].coded() {
                        edges.record_transform_luma([x, y], side, true);
                    }
                } else if let Some(split) = &unit.partition {
                    debug_assert_eq!(side, MIN_CU);
                    const HALF: usize = MIN_CU / 2;
                    for (i, (dx, dy)) in CHILDREN.into_iter().enumerate() {
                        let [x, y] = [x + dx * HALF, y + dy * HALF];
                        edges.mark(x, y, HALF);
                        let vector = if bidirectional { unit.vector } else { split.vectors[dy] };
                        edges.record_prediction(
                            x,
                            y,
                            HALF,
                            Some(vector),
                            split.luma[i].coded(),
                            unit.older,
                        );
                        if bidirectional {
                            edges.record_b(x, y, HALF, unit.b_motion());
                        }
                    }
                } else if let Some(tree) = unit.transform.as_deref() {
                    tree.mark_inter_edges(edges, x, y, side, unit, bidirectional);
                } else {
                    edges.mark(x, y, side);
                    edges.record_prediction(x, y, side, Some(unit.vector), unit.blocks[0].coded(), unit.older);
                    if bidirectional { edges.record_b(x, y, side, unit.b_motion()); }
                }
            }
        }
    }

    fn cost(&self) -> i64 {
        match self {
            Self::Leaf(unit) => unit.cost,
            Self::Temporal(unit) => unit.cost,
            Self::Copy(_) => 0,
            Self::Split(children) => children.iter().flatten().map(|child| child.cost()).sum(),
        }
    }

    fn has_temporal(&self) -> bool {
        match self {
            Self::Temporal(_) => true,
            Self::Split(children) => children.iter().flatten().any(|child| child.has_temporal()),
            _ => false,
        }
    }
}

fn search_intra_part(
    refs: &References,
    source: [[i32; 4]; 4],
    whole: u8,
    predicted: [u8; 3],
    q: Quantization,
    depth: u8,
    options: AdaptiveOptions,
) -> (IntraMode, SolvedBlock<4>) {
    let eval_count = if options.still_full_satd { 4 } else { 2 };
    let mut top = [(i64::MAX, 35u8, [[0; 4]; 4]); 4];
    if refs.is_constant() {
        let mut sorted = predicted;
        sorted.sort_unstable();
        let value = refs.prediction(sorted[0], true, depth).sample(0, 0);
        for i in 0..eval_count {
            top[i] = (0, sorted[i.min(2)], [[value; 4]; 4]);
        }
    } else {
        // Cover the full angular range sparsely, then check the top
        // neighborhoods. Only the winners get a full residual trial.
        let mut mask = [0u8, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34]
            .into_iter()
            .chain(predicted)
            .chain([whole])
            .fold(0u64, |mask, mode| mask | (1 << mode));
        let mut visited = 0u64;
        for refine in [true, false] {
            while mask != 0 {
                let mode = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                visited |= 1 << mode;
                let prediction = refs.prediction(mode, true, depth).block::<4>();
                let residual = std::array::from_fn(|i| {
                    std::array::from_fn(|j| source[i][j] - prediction[i][j])
                });
                let score =
                    transform::hadamard_cost(residual) + i64::from(!predicted.contains(&mode)) * 8;
                let trial = (score, mode, prediction);
                if let Some(at) = top[..eval_count].iter().position(|e| (score, mode) < (e.0, e.1)) {
                    for j in (at + 1..eval_count).rev() {
                        top[j] = top[j - 1];
                    }
                    top[at] = trial;
                }
            }
            if refine {
                for &(_, mode, _) in &top[..eval_count] {
                    if (2..=34).contains(&mode) {
                        for candidate in mode.saturating_sub(2).max(2)..=(mode + 2).min(34) {
                            mask |= 1 << candidate;
                        }
                    }
                }
                mask &= !visited;
            }
        }
    }
    let solve = |value, prediction| {
        let mode = IntraMode { value, predicted };
        let mut block = solve_prediction(
            &source,
            &prediction,
            Scan::for_mode(4, true, value),
            Kind::Dst,
            depth,
            options,
            q.scale[0],
            q.lambda,
            Coefficients::N4,
        );
        block.cost += q.lambda * mode.bits();
        (mode, block)
    };
    if eval_count == 2 {
        let [(_, first, a), (_, second, b), ..] = top;
        if a == b && Scan::for_mode(4, true, first) == Scan::for_mode(4, true, second) {
            // Identical samples and scan order give the same residual.
            let bits = |value| IntraMode { value, predicted }.bits();
            if bits(second) < bits(first) {
                return solve(second, b);
            }
            return solve(first, a);
        }
        let first = solve(first, a);
        let second = solve(second, b);
        if second.1.cost < first.1.cost {
            return second;
        }
        return first;
    }
    let mut best: Option<(IntraMode, SolvedBlock<4>)> = None;
    let mut tried = 0u64;
    for &(_, mode, prediction) in &top[..eval_count] {
        if mode >= 35 || tried & (1 << mode) != 0 {
            continue;
        }
        tried |= 1 << mode;
        let cand = solve(mode, prediction);
        if best.as_ref().is_none_or(|b| cand.1.cost < b.1.cost) {
            best = Some(cand);
        }
    }
    best.unwrap()
}

fn solve_block<const N: usize, T: Copy + Into<i32>>(
    plane: &mut Plane<'_, T>,
    refs: &References,
    [x, y]: [usize; 2],
    mode: u8,
    luma: bool,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> (i64, i64, Block) {
    let prediction = refs.prediction(mode, luma, depth);
    let source = plane.source_block::<N>(x, y);
    let predicted = prediction.block::<N>();
    let mut options = options;
    if !luma && options.residual_trial.anchor {
        options.residual_trial=residual_trial(false);
    }
    options.residual_trial.ac = if luma { options.residual_trial.intra_ac } else { 0 };
    options.scaling = options.video_scaling.list(true, !luma);
    options.residual_rate = options.residual_rate.map(|rate| rate.for_plane(!luma));
    let intra = options.intra_residual;
    if let Some(rate) = &mut options.residual_rate {
        rate.chroma_intra = !luma;
        rate.early_zero = None;
        rate.suffix_rate_percent = intra.map_or(0, |policy| policy.trim);
        rate.shrink_rate_percent = intra.map_or(0, |policy| policy.shrink);
        rate.chroma_pruning = intra.is_some();
        rate.group_refinement = None;
        rate.group_search = intra
            .and_then(|policy| policy.group_strength.map(|strength| {
                ResidualGroupPolicy { min_side: policy.minimum_side.max(8), planes: 3, strength }
            }))
            .or_else(|| (options.still_trellis_strength > 0).then_some(ResidualGroupPolicy {
                min_side: if options.still_trellis_all_scans { 4 } else { 8 },
                planes: 3,
                strength: options.still_trellis_strength,
            }));
        rate.low_frequency_trial = None;
    }
    if let Some(policy) = intra {
        options.residual_trial.guard = policy.guard;
        if options.residual_trial.span == 0 {
            options.residual_trial.span = 8;
        }
        options.residual_trial.min_size = 0;
        options.residual_trial.max_size = 32;
    }
    let residual_lambda = intra.map_or(lambda, |policy| lambda * policy.weight / 100);
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let solved = solve_prediction_into(
        &source,
        &predicted,
        Scan::for_mode(N, luma, mode),
        if N == 4 && luma { Kind::Dst } else { Kind::Dct },
        depth,
        options,
        scale,
        residual_lambda,
        wrap,
        &mut recon,
    );
    // SAFETY: solve_prediction_into initialized all elements of recon.
    plane.set_block(x, y, unsafe { recon.assume_init_ref() });
    // Use the original rate weight when ranking prediction modes and partitions.
    let cost = if residual_lambda == lambda {
        solved.cost
    } else {
        solved.distortion + (solved.cost - solved.distortion) * lambda / residual_lambda
    };
    (cost, solved.distortion, solved.block)
}

fn solve_temporal<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<(i64, i64, Block, Vec<u8>)> {
    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    temporal_pixels_into::<N, _>(plane, reference, [x, y], prediction, &mut predicted_buf);
    let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    plane.source_block_into::<N>(x, y, &mut source_buf);
    let mut recon_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    // SAFETY: temporal_pixels_into and source_block_into initialized both buffers.
    let solved = solve_temporal_prediction_into(
        unsafe { source_buf.assume_init_ref() },
        unsafe { predicted_buf.assume_init_ref() },
        options,
        scale,
        lambda,
        ceiling,
        wrap,
        &mut recon_buf,
    )?;
    // SAFETY: solve_temporal_prediction_into initialized recon_buf before returning Some.
    Some((
        solved.cost,
        solved.distortion,
        solved.block,
        b_reconstruction_samples(unsafe { recon_buf.assume_init_ref() }),
    ))
}
fn solve_temporal_block<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> SolvedBlock<N> {
    solve_temporal_block_bounded(plane, reference, [x, y], prediction, options, scale, lambda, i64::MAX, wrap)
        .expect("unbounded temporal transform")
}

fn solve_temporal_block_bounded<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<SolvedBlock<N>> {
    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    temporal_pixels_into::<N, _>(plane, reference, [x, y], prediction, &mut predicted_buf);
    let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    plane.source_block_into::<N>(x, y, &mut source_buf);
    // SAFETY: temporal_pixels_into and source_block_into initialized both buffers.
    solve_temporal_prediction_bounded(
        unsafe { source_buf.assume_init_ref() },
        unsafe { predicted_buf.assume_init_ref() },
        options, scale, lambda, ceiling, wrap,
    )
}

#[inline]
fn temporal_pixels_into<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, reference: &[u8], [x, y]: [usize; 2], prediction: TemporalPrediction,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    let dst = out.as_mut_ptr().cast::<[i32; N]>();
    match prediction {
        TemporalPrediction::CoLocated => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if N >= 8 && N.is_multiple_of(8) {
                use std::arch::aarch64::*;
                assert!(N > 0 && (y + N - 1) * plane.stride + x + N <= reference.len());
                let src_base = reference.as_ptr();
                // SAFETY: asserted bounds cover all N rows of N bytes; dst holds N rows of N i32s.
                unsafe {
                    for dy in 0..N {
                        let srow = src_base.add((y + dy) * plane.stride + x);
                        let drow = dst.add(dy).cast::<i32>();
                        for dx in (0..N).step_by(8) {
                            let w16 = vmovl_u8(vld1_u8(srow.add(dx)));
                            vst1q_s32(drow.add(dx), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16))));
                            vst1q_s32(drow.add(dx + 4), vreinterpretq_s32_u32(vmovl_high_u16(w16)));
                        }
                    }
                }
                return;
            }
            for dy in 0..N {
                let at = (y + dy) * plane.stride + x;
                let src = &reference[at..at + N];
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { drow.add(dx).write(i32::from(src[dx])) };
                }
            }
        }
        TemporalPrediction::Filtered(filter) => {
            // Shifting the full filter sum by six before adding 32 matches
            // Interpolation::predict bit-for-bit without an intermediate copy.
            filter.predict_internal_into(reference, plane.stride, out);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if N.is_multiple_of(4) {
                use std::arch::aarch64::*;
                let ptr = out.as_mut_ptr().cast::<i32>();
                let len = N * N;
                // SAFETY: predict_internal_into initialized all N*N elements, and 16 | N*N when 4 | N.
                unsafe {
                    let zero = vdupq_n_s32(0);
                    let max255 = vdupq_n_s32(255);
                    let round = vdupq_n_s32(32);
                    for i in (0..len).step_by(16) {
                        let s0 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i)), round));
                        let s1 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 4)), round));
                        let s2 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 8)), round));
                        let s3 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 12)), round));
                        vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s0, zero), max255));
                        vst1q_s32(ptr.add(i + 4), vminq_s32(vmaxq_s32(s1, zero), max255));
                        vst1q_s32(ptr.add(i + 8), vminq_s32(vmaxq_s32(s2, zero), max255));
                        vst1q_s32(ptr.add(i + 12), vminq_s32(vmaxq_s32(s3, zero), max255));
                    }
                }
                return;
            }
            // SAFETY: predict_internal_into initialized all elements of out.
            for sample in unsafe { out.assume_init_mut() }.as_flattened_mut() {
                *sample = ((*sample + 32) >> 6).clamp(0, 255);
            }
        }
        TemporalPrediction::ExtendedVertical(shift) => {
            for dy in 0..N {
                let row = reference_row(y + dy, shift, plane.rows);
                let at = row * plane.stride + x;
                let src = &reference[at..at + N];
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { drow.add(dx).write(i32::from(src[dx])) };
                }
            }
        }
        TemporalPrediction::ExtendedInteger([vx, vy]) => {
            for dy in 0..N {
                let py = (y + dy)
                    .saturating_add_signed(isize::from(vy))
                    .min(plane.rows - 1);
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    let px = (x + dx)
                        .saturating_add_signed(isize::from(vx))
                        .min(plane.stride - 1);
                    unsafe { drow.add(dx).write(i32::from(reference[py * plane.stride + px])) };
                }
            }
        }
    }
}

fn solve_temporal_prediction_bounded<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_temporal_prediction_into(source, predicted, options, scale, lambda, ceiling, wrap, &mut recon)?;
    // SAFETY: solve_temporal_prediction_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

fn solve_temporal_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let search_limit = if options.residual_trial.zero_plane != 0
        || options.residual_rate.is_some_and(|rate| rate.zero.is_some())
    {
        i64::MAX
    } else {
        ceiling
    };
    let solved = solve_inter_coefficients_into(
        source, predicted, Scan::Diagonal, Kind::Dct, 8, options, scale, lambda, wrap,
        search_limit, None, i64::MAX, out_reconstructed,
    )?;
    if options.residual_trial.zero_plane != 0 && solved.block.coded() {
        let [luma, chroma_sse, structure] = p_zero_limits();
        let chroma = options.residual_trial.zero_plane == 2;
        let allowance = if chroma { chroma_sse } else { luma };
        if allowance != 0 {
            // SAFETY: solve_inter_coefficients_into initialized out_reconstructed.
            let coded_reconstructed = unsafe { out_reconstructed.assume_init_ref() };
            if let Some((zero_cost, zero_distortion)) = consider_zero_residual_check(
                source, predicted, solved.cost, solved.distortion, coded_reconstructed, lambda,
                allowance, (!chroma).then_some(structure),
                local_omission_milli().filter(|_| !chroma),
            ) {
                if zero_cost < ceiling {
                    out_reconstructed.write(*predicted);
                    return Some(SolvedMeta {
                        cost: zero_cost,
                        distortion: zero_distortion,
                        block: Block { coefficients: None, scan: Scan::Diagonal, skip: false },
                    });
                }
                return None;
            }
        }
    }
    (solved.cost < ceiling).then_some(solved)
}

// A slot is private to a picture, component and transform size. The source,
// scaling lists and base coding policy are fixed for that scope. The origin,
// local quantizer, omission settings and *all* predicted pixels must match.
#[derive(Default)]
struct InterReconstructions {
    sizes: std::cell::RefCell<[Vec<InterReconstruction>; 4]>,
}

#[derive(Default)]
struct InterReconstruction {
    origin: [usize; 2],
    scale: i32,
    lambda: i64,
    zero_plane: u8,
    zero: Option<ZeroResidual>,
    compound: bool,
    samples: Vec<i32>,
    coded: bool,
    skip: bool,
    cost: i64,
    distortion: i64,
}

impl InterReconstructions {
    fn solve<const N: usize>(
        &self, component: usize, origin: [usize; 2], prediction: &[[i32; N]; N],
        q: Quantization, options: &AdaptiveOptions, compound: bool,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
        solve: impl FnOnce() -> Option<SolvedBlock<N>>,
    ) -> Option<SolvedBlock<N>> {
        let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let meta = self.solve_into(component, origin, prediction, q, options, compound, wrap, &mut recon, |out| {
            let block = solve()?;
            out.write(block.reconstructed);
            Some(SolvedMeta { cost: block.cost, distortion: block.distortion, block: block.block })
        })?;
        // SAFETY: solve_into initialized recon before returning Some.
        Some(meta.into_block(unsafe { recon.assume_init() }))
    }

    fn solve_into<const N: usize>(
        &self, component: usize, origin: [usize; 2], prediction: &[[i32; N]; N],
        q: Quantization, options: &AdaptiveOptions, compound: bool,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
        out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
        solve: impl FnOnce(&mut std::mem::MaybeUninit<[[i32; N]; N]>) -> Option<SolvedMeta>,
    ) -> Option<SolvedMeta> {
        // A live arithmetic state or a group search can change the winner
        // between identical predictions. Keep diagnostic counts intact too.
        let Some(rate) = options.residual_rate.filter(|r| r.live_mix == 0 && !r.cache.report
            && r.group_search.is_none() && r.chroma_rd.is_none()) else {
            return solve(out_reconstructed);
        };
        let mut sizes = self.sizes.borrow_mut();
        let entries = &mut sizes[N.ilog2() as usize - 2];
        // A split visits four children. Use the low position bits only to
        // select a slot, never to establish equality.
        let quadrant = (origin[0] / N & 1) + 2 * (origin[1] / N & 1);
        if entries.is_empty() {
            entries.resize_with(3 * 4, InterReconstruction::default);
        }
        let slot = &mut entries[component * 4 + quadrant];
        let scale = q.scale[component];
        let zero_plane = options.residual_trial.zero_plane;
        let n = N * N;
        if slot.origin == origin && slot.scale == scale && slot.lambda == q.lambda
            && slot.compound == compound && slot.zero == rate.zero && slot.zero_plane == zero_plane
            && !slot.samples.is_empty() && slot.samples[..n] == *prediction.as_flattened()
        {
            // SAFETY: slot.samples has length 3*n; copy n reconstructed i32s directly into out_reconstructed.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slot.samples.as_ptr().add(n),
                    out_reconstructed.as_mut_ptr().cast::<i32>(),
                    n,
                );
            }
            let coefficients = slot.coded.then(|| {
                // SAFETY: slot.samples[2*n..3*n] holds n initialized i32 coefficient levels.
                wrap(unsafe { CoeffBuf::from_slice_ptr(slot.samples.as_ptr().add(2 * n)) })
            });
            return Some(SolvedMeta {
                cost: slot.cost, distortion: slot.distortion,
                block: Block { coefficients, scan: Scan::Diagonal, skip: slot.skip },
            });
        }
        let solved = solve(out_reconstructed)?;
        if slot.samples.is_empty() {
            slot.samples.resize(3 * n, 0);
        }
        slot.origin = origin;
        slot.scale = scale;
        slot.lambda = q.lambda;
        slot.zero_plane = zero_plane;
        slot.zero = rate.zero;
        slot.compound = compound;
        slot.skip = solved.block.skip;
        slot.coded = solved.block.coded();
        slot.cost = solved.cost;
        slot.distortion = solved.distortion;
        slot.samples[..n].copy_from_slice(prediction.as_flattened());
        // SAFETY: solve initialized all elements of out_reconstructed before returning Some.
        slot.samples[n..2 * n].copy_from_slice(unsafe { out_reconstructed.assume_init_ref() }.as_flattened());
        if let Some(levels) = &solved.block.coefficients {
            slot.samples[2 * n..].copy_from_slice(match levels {
                Coefficients::N4(c) => c.as_flattened(),
                Coefficients::N8(c) => c.as_flattened(),
                Coefficients::N16(c) => c.as_flattened(),
                Coefficients::N32(c) => c.as_flattened(),
            });
        }
        Some(solved)
    }
}

#[cfg(test)]
#[test]
fn cabac_syntax_bits_always_exceed_quarter_active_lower_bound() {
    use crate::preset::{enter_tuning_scope, TuningTable};
    let tuning = TuningTable::from_map([("R120_RESIDUAL_RATE".into(), "100,15".into())].into());
    let _scope = enter_tuning_scope(Some(tuning));
    fn check<const N: usize>(levels: &[[i32; N]; N]) {
        let stats = coefficient_stats(levels);
        let active = stats.bits;
        let floor = active >> 2;
        for qp in [0u8, 12, 24, 36, 51] {
            for role in [1u8, 2, 4, 8] {
                let rate = residual_rate(role, qp, 0, None).unwrap();
                for chroma in [false, true] {
                    let r = rate.for_plane(chroma);
                    let bits = r.bits(levels, Scan::Diagonal, None, true, active, stats, false);
                    assert!(
                        bits >= floor,
                        "N={N} qp={qp} role={role} chroma={chroma} bits={bits} < floor={floor} (active={active})"
                    );
                }
            }
        }
    }
    // Worst-case dense 1s, dense 2s, sparse single coeff, and high magnitudes.
    check(&[[1i32; 4]; 4]);
    check(&[[2i32; 4]; 4]);
    check(&[[1i32; 8]; 8]);
    check(&[[1i32; 16]; 16]);
    check(&[[2i32; 16]; 16]);
    check(&[[1i32; 32]; 32]);
    let mut sparse = [[0i32; 16]; 16];
    sparse[0][0] = 1;
    check(&sparse);
    sparse[15][15] = -513;
    check(&sparse);
}

#[cfg(test)]
#[test]
fn inter_reconstruction_is_scoped_to_the_exact_prediction_and_policy() {
    use crate::preset::{enter_tuning_scope, TuningTable};
    let tuning = TuningTable::from_map([("R120_RESIDUAL_RATE".into(), "100,15".into())].into());
    let _scope = enter_tuning_scope(Some(tuning));
    let cache = InterReconstructions::default();
    let mut options = AdaptiveOptions { residual_rate: residual_rate(4, 26, 0, None), ..Default::default() };
    let mut rate = options.residual_rate.unwrap();
    rate.live_mix = 0;
    rate.cache.report = false;
    rate.chroma_rd = None;
    rate.group_search = None;
    options.residual_rate = Some(rate);
    let q = Quantization::new(26, 8, options.picture);
    let initial = [[53; 4]; 4];
    let mut other = initial;
    other[3][2] += 1;
    let key = |p: &[[i32; 4]; 4], c, xy, q, options: &AdaptiveOptions, compound, hit: bool| {
        let mut calculated = false;
        let value = cache.solve(c, xy, p, q, options, compound, Coefficients::N4, || {
            calculated = true;
            Some(SolvedBlock {
                cost: 199, distortion: 12, reconstructed: *p,
                block: Block {
                    coefficients: (p == &initial).then(|| Coefficients::N4(CoeffBuf::new([[-2; 4]; 4]))),
                    scan: Scan::Diagonal, skip: p == &initial,
                },
            })
        }).unwrap();
        assert_eq!(calculated, !hit);
        assert_eq!((value.cost, value.distortion, value.reconstructed), (199, 12, *p));
        assert_eq!(value.block.skip, p == &initial);
        assert!(value.block.scan == Scan::Diagonal);
        match value.block.coefficients {
            Some(Coefficients::N4(levels)) if p == &initial => assert_eq!(*levels, [[-2; 4]; 4]),
            None if p != &initial => {}
            _ => panic!("unexpected cached coefficients"),
        }
    };
    key(&initial, 0, [0, 0], q, &options, false, false);
    key(&initial, 0, [0, 0], q, &options, false, true);
    key(&other, 0, [0, 0], q, &options, false, false);
    key(&other, 0, [0, 0], q, &options, false, true);
    key(&other, 0, [8, 0], q, &options, false, false);
    key(&other, 1, [8, 0], q, &options, false, false);
    key(&other, 1, [8, 0], q, &options, true, false);
    let q = Quantization { lambda: q.lambda + 1, ..q };
    key(&other, 1, [8, 0], q, &options, true, false);
    let q = Quantization { scale: q.scale.map(|v| v + 1), ..q };
    key(&other, 1, [8, 0], q, &options, true, false);
    options.residual_trial.zero_plane = 2;
    key(&other, 1, [8, 0], q, &options, true, false);
    key(&other, 1, [8, 0], q, &options, true, true);
    options.residual_rate.as_mut().unwrap().live_mix = 100;
    key(&other, 1, [8, 0], q, &options, true, false);
}

struct SolvedBlock<const N: usize> {
    cost: i64,
    distortion: i64,
    block: Block,
    reconstructed: [[i32; N]; N],
}

struct SolvedMeta {
    cost: i64,
    distortion: i64,
    block: Block,
}

impl SolvedMeta {
    #[inline(always)]
    fn into_block<const N: usize>(self, reconstructed: [[i32; N]; N]) -> SolvedBlock<N> {
        SolvedBlock {
            cost: self.cost,
            distortion: self.distortion,
            block: self.block,
            reconstructed,
        }
    }
}

#[inline]
fn b_reconstruction_samples<const N: usize>(pixels: &[[i32; N]; N]) -> Vec<u8> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N >= 4 && N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        let len = N * N;
        let mut out = Vec::<u8>::with_capacity(len);
        let src = pixels.as_ptr().cast::<i32>();
        let dst = out.as_mut_ptr();
        // SAFETY: `N >= 4 && 4 | N` implies `16 | N * N`; every byte of `out` is
        // written before `set_len(len)`. Narrowing keeps the exact low 8 bits (`as u8`).
        unsafe {
            for i in (0..len).step_by(16) {
                let a = vmovn_s32(vld1q_s32(src.add(i)));
                let b = vmovn_s32(vld1q_s32(src.add(i + 4)));
                let c = vmovn_s32(vld1q_s32(src.add(i + 8)));
                let d = vmovn_s32(vld1q_s32(src.add(i + 12)));
                let ab = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(a, b)));
                let cd = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(c, d)));
                vst1q_u8(dst.add(i), vcombine_u8(ab, cd));
            }
            out.set_len(len);
        }
        return out;
    }
    pixels.as_flattened().iter().map(|&sample| sample as u8).collect()
}

fn solve_prediction<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> SolvedBlock<N> {
    solve_prediction_bounded(source, predicted, scan, default_kind, depth, options, scale, lambda, wrap, i64::MAX)
        .expect("unbounded prediction")
}

fn solve_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> SolvedMeta {
    solve_prepared_prediction_into(source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, i64::MAX, None, i64::MAX, out_reconstructed)
        .expect("unbounded prediction")
}

// Keep presence information local to the final, post-sign-hiding levels.
// A variant that changes even one level must be measured independently.
#[derive(Clone, Copy)]
struct CoefficientStats {
    bits: i64,
    groups: Option<std::num::NonZeroU64>,
}

#[inline]
fn coefficient_stats<const N: usize>(levels: &[[i32; N]; N]) -> CoefficientStats {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits, r286_group_bitmap))]
    if matches!(N, 16 | 32) {
        use std::arch::aarch64::*;
        // SAFETY: N is a multiple of four. Each load spans one full 4x4
        // group row. The largest possible sum is 32 * 32 * 34.
        unsafe {
            let score = |v| {
                let mag = vreinterpretq_u32_s32(vabsq_s32(v));
                vbicq_u32(vsubq_u32(vdupq_n_u32(34), vclzq_u32(mag)), vceqzq_u32(mag))
            };
            let mut total = vdupq_n_u32(0);
            let mut groups = 0u64;
            for (gy, rows) in levels.as_chunks::<4>().0.iter().enumerate() {
                let mut mask = 0u64;
                for gx in 0..N / 4 {
                    let load = |i: usize| vld1q_s32(rows[i].as_ptr().add(4 * gx));
                    let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                    let any = vorrq_s32(vorrq_s32(a, b), vorrq_s32(c, d));
                    if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 { continue; }
                    mask |= 1 << gx;
                    let ab = vaddq_u32(score(a), score(b));
                    let cd = vaddq_u32(score(c), score(d));
                    total = vaddq_u32(total, vaddq_u32(ab, cd));
                }
                groups |= mask << (gy * (N / 4));
            }
            return CoefficientStats {
                bits: i64::from(vaddvq_u32(total)),
                groups: std::num::NonZeroU64::new(groups),
            };
        }
    }
    CoefficientStats { bits: approximate_coefficient_bits(levels), groups: None }
}

#[inline]
fn approximate_coefficient_bits<const N: usize>(levels: &[[i32; N]; N]) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits))]
    if N >= 4 && N.is_multiple_of(4) {
        use std::arch::aarch64::*;

        // SAFETY: every row holds N i32 values (N is a multiple of 4).
        // Reinterpreting the signed absolute value preserves the magnitude of i32::MIN as well.
        return unsafe {
            let base = vdupq_n_u32(34);
            let score4 = |v: int32x4_t| -> uint32x4_t {
                // SAFETY: NEON target feature is enabled by cfg.
                unsafe {
                    let magnitude = vreinterpretq_u32_s32(vabsq_s32(v));
                    let weight = vsubq_u32(base, vclzq_u32(magnitude));
                    vbicq_u32(weight, vceqzq_u32(magnitude))
                }
            };
            if N >= 16 && N.is_multiple_of(16) {
                let mut t0 = vdupq_n_u32(0);
                let mut t1 = t0;
                let mut t2 = t0;
                let mut t3 = t0;
                for row in levels {
                    let ptr = row.as_ptr();
                    for x in (0..N).step_by(16) {
                        let c0 = vld1q_s32(ptr.add(x));
                        let c1 = vld1q_s32(ptr.add(x + 4));
                        let c2 = vld1q_s32(ptr.add(x + 8));
                        let c3 = vld1q_s32(ptr.add(x + 12));
                        let any = vorrq_s32(vorrq_s32(c0, c1), vorrq_s32(c2, c3));
                        if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 {
                            continue;
                        }
                        t0 = vaddq_u32(t0, score4(c0));
                        t1 = vaddq_u32(t1, score4(c1));
                        t2 = vaddq_u32(t2, score4(c2));
                        t3 = vaddq_u32(t3, score4(c3));
                    }
                }
                return i64::from(vaddvq_u32(vaddq_u32(vaddq_u32(t0, t1), vaddq_u32(t2, t3))));
            }
            let (chunks, remainder) = levels.as_flattened().as_chunks::<4>();
            debug_assert!(remainder.is_empty());
            let mut total = vdupq_n_u32(0);
            for chunk in chunks {
                total = vaddq_u32(total, score4(vld1q_s32(chunk.as_ptr())));
            }
            i64::from(vaddvq_u32(total))
        };
    }
    levels.iter().flatten().filter_map(|level| level.unsigned_abs().checked_ilog2())
        .map(|bits| i64::from(bits + 3))
        .sum()
}

#[cfg(test)]
#[test]
fn coefficient_stats_match_full_scan_and_cabac() {
    fn check<const N: usize>() {
        let mut state = 0x1345_abcdu32;
        for density in [0, 1, 3, 10, 64, 256] {
            for _ in 0..12 {
                let mut expected = 0u64;
                let levels: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    if state >> 24 >= density { return 0; }
                    expected |= 1 << (y / 4 * (N / 4) + x / 4);
                    (state % 13 + 1) as i32 * if state & 1 != 0 { -1 } else { 1 }
                }));
                let stats = coefficient_stats(&levels);
                assert_eq!(stats.bits, approximate_coefficient_bits(&levels));
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits, r286_group_bitmap))]
                assert_eq!(stats.groups.map_or(0, |mask| mask.get()), expected);
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    let mut a = Cabac::counter(384);
                    let mut b = Cabac::counter(384);
                    let contexts = ResidualContexts::new(25, true, true);
                    contexts.clone().write_block(&mut a, &levels, true, scan, None, false);
                    contexts.clone().write_block_with_prefix(
                        &mut b, &levels, true, scan, None, false, None, stats.groups,
                    );
                    assert_eq!(a.count_checkpoint(), b.count_checkpoint());
                }
            }
        }
    }
    check::<16>();
    check::<32>();
}

#[cfg(test)]
#[test]
fn approximate_coefficient_bits_counts_signed_and_zero_levels() {
    fn check<const N: usize>() {
        let levels = std::array::from_fn(|y| std::array::from_fn(|x| {
            [0, 1, -1, 2, -3, 255, -256, i32::MIN, i32::MAX][(x + 3 * y) % 9]
        }));
        let expected = levels.as_flattened().iter().map(|level: &i32| {
            let magnitude = level.unsigned_abs();
            if magnitude == 0 { 0 } else { i64::from(34 - magnitude.leading_zeros()) }
        }).sum::<i64>();
        assert_eq!(approximate_coefficient_bits::<N>(&levels), expected);
        assert_eq!(approximate_coefficient_bits(&[[0; N]; N]), 0);
        // Sparse block with a lone extreme coefficient in the final lane.
        let mut sparse = [[0i32; N]; N];
        sparse[N - 1][N - 1] = i32::MIN;
        assert_eq!(approximate_coefficient_bits::<N>(&sparse), 34);
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[cfg(test)]
#[test]
fn neon_block_narrow_subtract_and_flat_reconstruct_match_scalar() {
    fn check<const N: usize>() {
        let source: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| ((x * 53 + y * 31) & 255) as i32));
        let predicted: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| ((x * 127 + y * 173) & 255) as i32));
        let expected_samples: Vec<u8> = predicted.as_flattened().iter().map(|&s| s as u8).collect();
        assert_eq!(b_reconstruction_samples(&predicted), expected_samples);
        let mut diff_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        assert!(!subtract_block_into(&source, &source, &mut diff_buf));
        let mut tweaked = source;
        tweaked[N - 1][N - 1] ^= 1;
        assert!(subtract_block_into(&source, &tweaked, &mut diff_buf));
        // SAFETY: subtract_block_into returned true, initializing diff_buf.
        let diff = unsafe { diff_buf.assume_init() };
        for y in 0..N {
            for x in 0..N {
                assert_eq!(diff[y][x], source[y][x] - tweaked[y][x]);
            }
        }
        for offset in [-300, -17, 0, 29, 300] {
            let mut recon_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
            let err = reconstruct_flat_distortion_uninit(&mut recon_buf, &predicted, &source, 8, offset);
            // SAFETY: reconstruct_flat_distortion_uninit initializes recon_buf.
            let recon = unsafe { recon_buf.assume_init() };
            let mut expected_err = 0i64;
            for y in 0..N {
                for x in 0..N {
                    let v = (predicted[y][x] + offset).clamp(0, 255);
                    assert_eq!(recon[y][x], v);
                    expected_err += i64::from(v - source[y][x]).pow(2);
                }
            }
            assert_eq!(err, expected_err);
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[inline]
fn reconstruct_distortion<const N: usize>(
    residual: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N], depth: u8,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        return reconstruct_8::<N, false>(residual, prediction, source, 0);
    }
    let max_sample = (1 << depth) - 1;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r178_fused_reconstruction))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;

        let (residual, _) = residual.as_flattened_mut().as_chunks_mut::<4>();
        let (prediction, _) = prediction.as_flattened().as_chunks::<4>();
        let (source, _) = source.as_flattened().as_chunks::<4>();
        // Every load and store uses a complete four-sample slice. Widen the
        // squared products to match the scalar accumulator.
        return unsafe {
            let mut low = vdupq_n_s64(0);
            let mut high = low;
            let zero = vdupq_n_s32(0);
            let limit = vdupq_n_s32(max_sample);
            for ((out, base), original) in residual.iter_mut().zip(prediction).zip(source) {
                let value = vaddq_s32(vld1q_s32(out.as_ptr()), vld1q_s32(base.as_ptr()));
                let decoded = vmaxq_s32(zero, vminq_s32(limit, value));
                let diff = vsubq_s32(decoded, vld1q_s32(original.as_ptr()));
                let lo = vget_low_s32(diff);
                low = vmlal_s32(low, lo, lo);
                high = vmlal_high_s32(high, diff, diff);
                vst1q_s32(out.as_mut_ptr(), decoded);
            }
            vaddvq_s64(vaddq_s64(low, high))
        };
    }
    let mut distortion = 0;
    for ((decoded, &predictor), &original) in residual.iter_mut().flatten()
        .zip(prediction.iter().flatten()).zip(source.iter().flatten())
    {
        *decoded = (*decoded + predictor).clamp(0, max_sample);
        distortion += i64::from(*decoded - original).pow(2);
    }
    distortion
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
#[inline(always)]
fn narrow_reconstruction() -> bool {
    crate::preset::hot_tuning().narrow_reconstruction()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
fn reconstruct_8<const N: usize, const FLAT: bool>(
    output: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N], offset: i32,
) -> i64 {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    let out_ptr = output.as_mut_ptr().cast::<i32>();
    let pred_ptr = prediction.as_ptr().cast::<i32>();
    let src_ptr = source.as_ptr().cast::<i32>();
    // The sum of 32×32 squared eight-bit errors fits in a signed word.
    // `N in {4, 8, 16, 32}` implies `16 | N * N`; four independent accumulators
    // hide the 3-cycle MLA latency on Apple Silicon.
    unsafe {
        let zero = vdupq_n_s32(0);
        let limit = vdupq_n_s32(255);
        let off = vdupq_n_s32(offset);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut s2 = zero;
        let mut s3 = zero;
        for i in (0..N * N).step_by(16) {
            let r0 = if FLAT { off } else { vld1q_s32(out_ptr.add(i)) };
            let r1 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 4)) };
            let r2 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 8)) };
            let r3 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 12)) };
            let d0 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r0, vld1q_s32(pred_ptr.add(i)))));
            let d1 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r1, vld1q_s32(pred_ptr.add(i + 4)))));
            let d2 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r2, vld1q_s32(pred_ptr.add(i + 8)))));
            let d3 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r3, vld1q_s32(pred_ptr.add(i + 12)))));
            let e0 = vsubq_s32(d0, vld1q_s32(src_ptr.add(i)));
            let e1 = vsubq_s32(d1, vld1q_s32(src_ptr.add(i + 4)));
            let e2 = vsubq_s32(d2, vld1q_s32(src_ptr.add(i + 8)));
            let e3 = vsubq_s32(d3, vld1q_s32(src_ptr.add(i + 12)));
            s0 = vmlaq_s32(s0, e0, e0);
            s1 = vmlaq_s32(s1, e1, e1);
            s2 = vmlaq_s32(s2, e2, e2);
            s3 = vmlaq_s32(s3, e3, e3);
            vst1q_s32(out_ptr.add(i), d0);
            vst1q_s32(out_ptr.add(i + 4), d1);
            vst1q_s32(out_ptr.add(i + 8), d2);
            vst1q_s32(out_ptr.add(i + 12), d3);
        }
        i64::from(vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3))))
    }
}

#[inline]
fn reconstruct_flat_distortion_uninit<const N: usize>(
    output: &mut std::mem::MaybeUninit<[[i32; N]; N]>, prediction: &[[i32; N]; N], source: &[[i32; N]; N],
    depth: u8, offset: i32,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        use std::arch::aarch64::*;
        let out_ptr = output.as_mut_ptr().cast::<i32>();
        let pred_ptr = prediction.as_ptr().cast::<i32>();
        let src_ptr = source.as_ptr().cast::<i32>();
        // SAFETY: output has N*N i32 slots (16 | N*N); every slot is written before returning.
        return unsafe {
            let zero = vdupq_n_s32(0);
            let limit = vdupq_n_s32(255);
            let off = vdupq_n_s32(offset);
            let mut s0 = zero;
            let mut s1 = zero;
            let mut s2 = zero;
            let mut s3 = zero;
            for i in (0..N * N).step_by(16) {
                let d0 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i)))));
                let d1 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 4)))));
                let d2 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 8)))));
                let d3 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 12)))));
                let e0 = vsubq_s32(d0, vld1q_s32(src_ptr.add(i)));
                let e1 = vsubq_s32(d1, vld1q_s32(src_ptr.add(i + 4)));
                let e2 = vsubq_s32(d2, vld1q_s32(src_ptr.add(i + 8)));
                let e3 = vsubq_s32(d3, vld1q_s32(src_ptr.add(i + 12)));
                s0 = vmlaq_s32(s0, e0, e0);
                s1 = vmlaq_s32(s1, e1, e1);
                s2 = vmlaq_s32(s2, e2, e2);
                s3 = vmlaq_s32(s3, e3, e3);
                vst1q_s32(out_ptr.add(i), d0);
                vst1q_s32(out_ptr.add(i + 4), d1);
                vst1q_s32(out_ptr.add(i + 8), d2);
                vst1q_s32(out_ptr.add(i + 12), d3);
            }
            i64::from(vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3))))
        };
    }
    let buf = output.write([[offset; N]; N]);
    reconstruct_distortion(buf, prediction, source, depth)
}

#[inline]
fn subtract_block_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        let src_ptr = source.as_ptr().cast::<i32>();
        let pred_ptr = predicted.as_ptr().cast::<i32>();
        let out_ptr = out.as_mut_ptr().cast::<i32>();
        // SAFETY: source, predicted, and out all hold N*N i32 elements, and `4 | N` implies `16 | N*N`.
        unsafe {
            let mut nz0 = vdupq_n_s32(0);
            let mut nz1 = nz0;
            let mut nz2 = nz0;
            let mut nz3 = nz0;
            for i in (0..N * N).step_by(16) {
                let d0 = vsubq_s32(vld1q_s32(src_ptr.add(i)), vld1q_s32(pred_ptr.add(i)));
                let d1 = vsubq_s32(vld1q_s32(src_ptr.add(i + 4)), vld1q_s32(pred_ptr.add(i + 4)));
                let d2 = vsubq_s32(vld1q_s32(src_ptr.add(i + 8)), vld1q_s32(pred_ptr.add(i + 8)));
                let d3 = vsubq_s32(vld1q_s32(src_ptr.add(i + 12)), vld1q_s32(pred_ptr.add(i + 12)));
                nz0 = vorrq_s32(nz0, d0);
                nz1 = vorrq_s32(nz1, d1);
                nz2 = vorrq_s32(nz2, d2);
                nz3 = vorrq_s32(nz3, d3);
                vst1q_s32(out_ptr.add(i), d0);
                vst1q_s32(out_ptr.add(i + 4), d1);
                vst1q_s32(out_ptr.add(i + 8), d2);
                vst1q_s32(out_ptr.add(i + 12), d3);
            }
            let nonzero = vorrq_s32(vorrq_s32(nz0, nz1), vorrq_s32(nz2, nz3));
            return vmaxvq_u32(vreinterpretq_u32_s32(nonzero)) != 0;
        }
    }
    if source == predicted {
        return false;
    }
    out.write(std::array::from_fn(|dy| std::array::from_fn(|dx| source[dy][dx] - predicted[dy][dx])));
    true
}

#[inline]
fn reconstruct_flat_distortion<const N: usize>(
    output: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N],
    depth: u8, offset: i32,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        return reconstruct_8::<N, true>(output, prediction, source, offset);
    }
    *output = [[offset; N]; N];
    reconstruct_distortion(output, prediction, source, depth)
}

#[cfg(test)]
#[test]
fn residual_reconstruction_clips_before_accumulating_error() {
    fn check<const N: usize>(depth: u8) {
        let limit = (1 << depth) - 1;
        let prediction = std::array::from_fn(|y| {
            std::array::from_fn(|x| ((x * 127 + y * 173) as i32) & limit)
        });
        let source = std::array::from_fn(|y| {
            std::array::from_fn(|x| ((x * 53 + y * 31) as i32) & limit)
        });
        let mut residual: [[i32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| [-32768, -120, -1, 0, 1, 120, 32767][(x + y * 13) % 7])
        });
        let expected: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
            (residual[y][x] + prediction[y][x]).clamp(0, limit)
        }));
        let error = expected.iter().flatten().zip(source.iter().flatten())
            .map(|(a, b)| i64::from(a - b).pow(2)).sum();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
        if depth == 8 {
            let mut vector = residual;
            assert_eq!(reconstruct_8::<N, false>(&mut vector, &prediction, &source, 0), error);
            assert_eq!(vector, expected);
            for offset in [-32768, -101, 0, 117, 32767] {
                let pixels = prediction.map(|row| row.map(|p| (p + offset).clamp(0, 255)));
                let flat_error = pixels.iter().flatten().zip(source.iter().flatten())
                    .map(|(a, b)| i64::from(a - b).pow(2)).sum::<i64>();
                assert_eq!(reconstruct_8::<N, true>(&mut vector, &prediction, &source, offset), flat_error);
                assert_eq!(vector, pixels);
            }
        }
        assert_eq!(reconstruct_distortion(&mut residual, &prediction, &source, depth), error);
        assert_eq!(residual, expected);
    }
    for depth in [8, 10] {
        check::<4>(depth);
        check::<8>(depth);
        check::<16>(depth);
        check::<32>(depth);
    }
}

fn joint_group_tile_error_limit() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || {
        crate::preset::tuning_var("R226_RDOQ_TILE_ERROR").ok()?.parse::<i64>().ok().map(|n| n.clamp(0, 32))
    })
}

fn group_trial_preserves_tiles<const N: usize>(
    source: &[[i32; N]; N],
    before: &[[i32; N]; N],
    after: &[[i32; N]; N],
    max_error: i64,
) -> bool {
    let side = N.min(8);
    for y in (0..N).step_by(side) {
        for x in (0..N).step_by(side) {
            let mut delta = 0i64;
            for y in y..y+side {
                for x in x..x+side {
                    delta += i64::from(source[y][x] - after[y][x]).pow(2)
                        - i64::from(source[y][x] - before[y][x]).pow(2);
                }
            }
            if delta > max_error {
                return false;
            }
        }
    }
    true
}

fn consider_zero_residual_check<const N: usize>(
    source: &[[i32; N]; N], predicted: &[[i32; N]; N],
    coded_cost: i64, coded_distortion: i64, coded_reconstructed: &[[i32; N]; N],
    lambda: i64, allowance: i64, structure: Option<i64>, local_mean_milli: Option<i64>,
) -> Option<(i64, i64)> {
    if allowance == 0 { return None; }
    let area = (N * N) as i64;
    let gain = coded_cost - coded_distortion - lambda;
    let limit = coded_distortion + (gain * 3 / 4).min(area * allowance / 10);
    let mut error = 0;
    let mut bias = 0;
    for (row, prediction) in source.iter().zip(predicted) {
        for (&a, &b) in row.iter().zip(prediction) {
            let diff = i64::from(a - b);
            error += diff * diff;
            bias += diff;
        }
        if error > limit { return None; }
    }
    if bias.abs() > area || structure.is_some_and(|guard|
        !texture_permits(source, coded_reconstructed, predicted, guard, 8)) {
        return None;
    }
    if !local_omission_preserves_mean(source, predicted, coded_reconstructed, local_mean_milli) {
        return None;
    }
    Some((error + lambda, error))
}

fn solve_prediction_bounded<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>)->Coefficients,
    ceiling: i64,
) -> Option<SolvedBlock<N>> {
    solve_prepared_prediction(source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, ceiling, None, i64::MAX)
}

fn solve_inter_coefficients<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance: i64,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_inter_coefficients_into(
        source, predicted, scan, kind, depth, options, scale, lambda, wrap, ceiling, prepared, acceptance, &mut recon,
    )?;
    // SAFETY: solve_inter_coefficients_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

fn solve_inter_coefficients_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let percent = options.residual_rate.map_or(100, |rate| rate.temporal_price[usize::from(rate.chroma)]);
    let price = (lambda * percent / 100).max(1);
    if price != lambda {
        let mut residual_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        if !subtract_block_into(source, predicted, &mut residual_buf) {
            if lambda < ceiling {
                out_reconstructed.write(*predicted);
                return Some(SolvedMeta {
                    cost: lambda,
                    distortion: 0,
                    block: Block { coefficients: None, scan, skip: false },
                });
            }
            return None;
        }
        // SAFETY: subtract_block_into initialized every element of residual_buf before returning true.
        let residual = unsafe { residual_buf.assume_init_ref() };
        let widen = |limit: i64| {
            if price <= lambda || limit <= 0 || limit == i64::MAX {
                return limit;
            }
            let scaled = (i128::from(limit) * i128::from(price) + i128::from(lambda - 1))
                / i128::from(lambda);
            scaled.min(i128::from(i64::MAX)) as i64
        };
        let mut cached_transform = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
        let mut has_cached_transform = false;
        if let Some(mut meta) = solve_prepared_residual_into(
            source, predicted, residual, scan, kind, depth,
            options, scale, price, wrap, widen(ceiling), prepared,
            Some((&mut cached_transform, &mut has_cached_transform)), widen(acceptance), out_reconstructed,
        ) {
            // Compare the chosen coefficients with other motion and coding
            // units at the ordinary rate weight.
            meta.cost = meta.distortion + (meta.cost - meta.distortion) * lambda / price;
            if meta.cost < ceiling {
                return Some(meta);
            }
        }
        // SAFETY: cached_transform is initialized iff has_cached_transform is true.
        let cached_ref = has_cached_transform.then(|| unsafe { cached_transform.assume_init_ref() });
        return solve_prepared_residual_into(
            source, predicted, residual, scan, kind, depth,
            options, scale, lambda, wrap, ceiling, prepared.or(cached_ref), None, acceptance, out_reconstructed,
        );
    }
    solve_prepared_prediction_into(source, predicted, scan, kind, depth,
        options, scale, lambda, wrap, ceiling, prepared, acceptance, out_reconstructed)
}

fn solve_prepared_prediction<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance_limit: i64,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_prepared_prediction_into(
        source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, ceiling, prepared, acceptance_limit, &mut recon,
    )?;
    // SAFETY: solve_prepared_prediction_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

fn solve_prepared_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance_limit: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let mut residual_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    if !subtract_block_into(source, predicted, &mut residual_buf) {
        // Both transform choices code no coefficients; the first wins ties.
        if lambda < ceiling {
            out_reconstructed.write(*predicted);
            return Some(SolvedMeta {
                cost: lambda,
                distortion: 0,
                block: Block {
                    coefficients: None,
                    scan,
                    skip: false,
                },
            });
        }
        return None;
    }
    // SAFETY: subtract_block_into initialized every element of residual_buf before returning true.
    let residual = unsafe { residual_buf.assume_init_ref() };
    solve_prepared_residual_into(
        source, predicted, residual, scan, default_kind, depth,
        options, scale, lambda, wrap, ceiling, prepared, None, acceptance_limit, out_reconstructed,
    )
}

fn solve_prepared_residual_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    residual: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    cache_transform: Option<(&mut std::mem::MaybeUninit<[[i64; N]; N]>, &mut bool)>,
    acceptance_limit: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    if depth == 8 && default_kind == Kind::Dct {
        if let Some(policy) = options.residual_rate
            .filter(|rate| rate.predicted && !rate.chroma).and_then(|rate| rate.early_zero)
        {
            if let Some(error) = prediction_only_error(residual, policy, lambda, ceiling) {
                out_reconstructed.write(*predicted);
                return Some(SolvedMeta {
                    cost: error + lambda,
                    distortion: error,
                    block: Block { coefficients: None, scan, skip: false },
                });
            }
        }
    }
    let ceiling = if cfg!(r301_plane_ceiling) && N >= 8 && acceptance_limit < ceiling {
        finalist_residual_ceiling(residual, depth, default_kind, options.residual_rate, lambda,
            ceiling, acceptance_limit)
    } else {
        ceiling
    };
    let trial = options.residual_trial;
    // `ResidualRate::bits` ignores `previous` when the plane/size matches and `weight == 100`
    // because `previous * (100 - 100) == 0`.
    let needs_previous_bits = options.residual_rate.is_none_or(|rate| {
        N < rate.min_side
            || rate.planes & (1 << usize::from(rate.chroma)) == 0
            || rate.weight != 100
    });
    let report_rate = options.residual_rate.is_some_and(|rate| rate.cache.report);
    let bit_cost_of = |kind: Kind, coefficients: &[[i32; N]; N], stats: CoefficientStats, only_dc: bool| {
        let active = stats.bits;
        let bits = if needs_previous_bits && trial.rate != 0 && active != 0 {
            residual_bits(coefficients, active, trial.rate)
        } else { active };
        let bits = if active > 0 {
            options.residual_rate.map_or(bits, |rate| {
                rate.bits(coefficients, scan, (N == 4 && options.transform_skip).then_some(kind == Kind::Skip),
                    options.picture.hide_signs, bits, stats, only_dc)
            })
        } else { bits };
        lambda * (bits + 1)
    };
    let reconstruct_into = |kind: Kind, coefficients: &[[i32; N]; N], active: i64, only_dc: bool,
                            reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
        if active == 0 {
            reconstruct_flat_distortion_uninit(reconstructed, predicted, source, depth, 0)
        } else if kind == Kind::Dct && only_dc {
            let offset = transform::inverse_dc::<N>(coefficients[0][0], scale, depth);
            reconstruct_flat_distortion_uninit(reconstructed, predicted, source, depth, offset)
        } else {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8))]
            let fused = if depth == 8 && narrow_reconstruction() {
                transform::inverse_reconstruct_8(coefficients, scale, kind, options.scaling,
                    active, options.inverse_search, predicted, source, reconstructed)
            } else { None };
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8)))]
            let fused: Option<i64> = None;
            // SAFETY: both inverse paths initialize every sample before returning a cost.
            fused.unwrap_or_else(|| unsafe {
                transform::inverse_candidate_ptr(coefficients, scale, kind, depth,
                    options.scaling, active, options.inverse_search,
                    reconstructed.as_mut_ptr().cast::<[i32; N]>());
                reconstruct_distortion(reconstructed.assume_init_mut(), predicted, source, depth)
            })
        }
    };
    let psy_strength = if N >= 8 && !options.residual_rate.is_some_and(|rate| rate.chroma) {
        psy_rd_strength()
    } else {
        0
    };
    let src_ac_energy = if psy_strength != 0 { block_ac_energy(source) } else { 0 };
    let psy_penalty = |rec: &[[i32; N]; N]| -> i64 {
        if psy_strength == 0 {
            0
        } else {
            let loss = (src_ac_energy - block_ac_energy(rec)).max(0);
            (loss * psy_strength * lambda) >> 10
        }
    };
    let evaluate = |kind: Kind, coefficients: &[[i32; N]; N], bound: Option<(i64, i64)>,
                    keep_base: bool, rate_first: bool,
                    reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
        let stats = coefficient_stats(coefficients);
        let active = stats.bits;
        let dc = coefficients[0][0].unsigned_abs().checked_ilog2();
        let only_dc = dc.is_some_and(|log| active == i64::from(3 + log));
        let bit_cost = || bit_cost_of(kind, coefficients, stats, only_dc);
        // Lower bound on CABAC residual bits: every coded block requires at least
        // `active / 4` bits (bypass sign/Rice bins alone exceed 0.31 * active).
        // Rejecting hopeless candidates before inverse DCT / CABAC is 100% bit-exact.
        let min_rate = lambda * ((active >> 2) + 1);
        if !keep_base && bound.is_some_and(|(_, limit)| min_rate >= limit) {
            return None;
        }
        let known_rate = rate_first.then(bit_cost);
        if known_rate.zip(bound).is_some_and(|(rate, (_, limit))| rate >= limit) {
            return None;
        }
        let distortion = reconstruct_into(kind, coefficients, active, only_dc, reconstructed);
        let over_bound = bound.is_some_and(|(max_distortion, best_cost)| {
            distortion > max_distortion || distortion + min_rate >= best_cost
        });
        if over_bound && !keep_base {
            return None;
        }
        let psy = if psy_strength != 0 && !over_bound {
            // SAFETY: reconstruct_into initialized every sample of reconstructed.
            psy_penalty(unsafe { reconstructed.assume_init_ref() })
        } else {
            0
        };
        let cost = if over_bound {
            bound.unwrap().1
        } else {
            distortion + psy + known_rate.unwrap_or_else(bit_cost)
        };
        Some((cost, distortion, active != 0))
    };
    let trial = if trial.anchor && (N<trial.min_size || N>trial.max_size) {residual_trial(false)} else {trial};
    let (ac,group)=(trial.ac,trial.group);
    let suffix = if trial.anchor { residual_suffix_strength() } else { 0 };
    let suffix_rate = options.residual_rate.filter(|rate| !rate.chroma || rate.chroma_pruning)
        .map_or(0, |rate| lambda * rate.suffix_rate_percent / 100);
    let shrink_rate = options.residual_rate.filter(|rate| !rate.chroma || rate.chroma_pruning)
        .map_or(0, |rate| lambda * rate.shrink_rate_percent / 100);
    let group_refinement = options.residual_rate.filter(|rate| !rate.chroma)
        .and_then(|rate| rate.group_refinement).map(|setting| (setting, lambda));
    let group_search = options.residual_rate
        .and_then(|rate| rate.group_candidate(N, lambda, options.picture.hide_signs));
    let rdoq = options.rdoq && !options.residual_rate.is_some_and(|rate| rate.chroma && rate.nearest_chroma);
    let low_frequency = options.residual_rate.filter(|rate| !rate.chroma)
        .and_then(|rate| rate.low_frequency_trial)
        .filter(|&(minimum, _)| N >= minimum)
        .map_or(0, |(_, side)| side);
    let prepared_ref = match (prepared, cache_transform) {
        (Some(p), _) => Some(p),
        (None, Some((slot, ready))) => {
            let first = residual[0][0];
            if default_kind == Kind::Dct && residual.iter().flatten().all(|&s| s == first) {
                None
            } else {
                if !*ready {
                    slot.write(transform::forward_for_variants(residual, default_kind, depth));
                    *ready = true;
                }
                // SAFETY: slot was initialized above or on a prior call when `*ready` became true.
                Some(unsafe { slot.assume_init_ref() })
            }
        }
        (None, None) => None,
    };
    let still_trellis = (options.still_trellis_strength > 0)
        .then(|| (super::residual::LiveTrellis::still(), options.still_trellis_all_scans));
    let mut baseline = [[0; N]; N];
    let mut trial_levels = [const { transform::VariantSlot::empty() }; 8];
    transform::quantize_variants_into(
        residual, scale, options.picture, default_kind, depth, rdoq, scan, ac, group, trial.staged, trial.targeted, options.scaling, suffix, suffix_rate, shrink_rate, group_refinement, low_frequency, group_search.as_ref(), still_trellis,
        &mut baseline, prepared_ref, options.temporal_ac_bias, &mut trial_levels,
    );
    let bounded = ceiling != i64::MAX && N > 4;
    let any_trial = trial_levels.iter().any(transform::VariantSlot::is_some);
    let alternatives = bounded && any_trial;
    // With a distortion guard the baseline reconstruction also constrains
    // the pruned coefficient sets. Four-pixel transform-skip selection
    // needs the original coded/uncoded decision even above the ceiling.
    let limited = bounded && (trial.guard != 0 || !alternatives);
    let initial = evaluate(default_kind, &baseline, limited.then_some((i64::MAX, ceiling)),
        limited && alternatives, limited && !alternatives, out_reconstructed)?;
    // SAFETY: evaluate initialized all elements of out_reconstructed before returning Some.
    let initial_pixels = unsafe { out_reconstructed.assume_init_ref() };
    let mut skip = default_kind == Kind::Skip;
    let mut skip_levels: Option<CoeffBuf<N>> = None;
    let mut best_variant = None;
    let best = if !any_trial && !(N == 4 && options.transform_skip && (initial.2 || initial.1 > 3 * lambda)) {
        if initial.0 >= ceiling {
            return None;
        }
        initial
    } else {
        let mut trial_pixels = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let mut best_pixels = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let (mut work, mut winner) = (&mut trial_pixels, &mut best_pixels);
        let mut candidate: Option<(i64, i64, bool)> = None;
        let mut best_cost = initial.0;
        let mut tex_cache = TextureRefCache::new(source, initial_pixels, trial.span);
        for (index, entry) in trial_levels.iter().enumerate() {
            let Some(levels) = entry.as_ref() else { continue; };
            let guard = if low_frequency != 0 && matches!(index, 5 | 6) {
                trial.guard.min(low_frequency_guard())
            } else {
                trial.guard
            };
            let limit = if limited { best_cost.min(ceiling) } else { best_cost };
            let bound = (guard != 0).then_some((initial.1 + (N * N) as i64 * guard / 10, limit));
            let rate_first = cfg!(r257_rate_before_inverse) && N >= 16 && bound.is_some()
                && options.residual_rate.is_some_and(|rate| rate.predicted);
            if let Some((max_distortion, limit)) = bound && !report_rate {
                let stats = coefficient_stats(levels);
                let active = stats.bits;
                let min_rate = lambda * ((active >> 2) + 1);
                if min_rate >= limit {
                    continue;
                }
                let dc = levels[0][0].unsigned_abs().checked_ilog2();
                let only_dc = dc.is_some_and(|log| active == i64::from(3 + log));
                let distortion = reconstruct_into(default_kind, levels, active, only_dc, work);
                if distortion > max_distortion || distortion + min_rate >= limit {
                    continue;
                }
                // SAFETY: reconstruct_into initialized all elements of work.
                let work_ref = unsafe { work.assume_init_ref() };
                let group_before = if index == 3 && group_search.is_some()
                    && let Some(max_error) = joint_group_tile_error_limit()
                {
                    let before = candidate.unwrap_or(initial);
                    // SAFETY: winner is initialized whenever candidate.is_some().
                    let before_pixels = if candidate.is_some() {
                        unsafe { winner.assume_init_ref() }
                    } else {
                        initial_pixels
                    };
                    if distortion > before.1
                        || !group_trial_preserves_tiles(source, before_pixels, work_ref, max_error)
                    {
                        continue;
                    }
                    Some(before.0)
                } else {
                    None
                };
                if !tex_cache.permits(work_ref, guard) {
                    continue;
                }
                let rate = bit_cost_of(default_kind, levels, stats, only_dc);
                if rate_first && rate >= limit {
                    continue;
                }
                let cost = distortion + psy_penalty(work_ref) + rate;
                if group_before.is_some_and(|before_cost| cost >= before_cost) {
                    continue;
                }
                if cost < best_cost {
                    best_cost = cost;
                    candidate = Some((cost, distortion, active != 0));
                    std::mem::swap(&mut winner, &mut work);
                    best_variant = Some(index);
                }
                continue;
            }
            let Some(pruned) = evaluate(default_kind, levels, bound, false, rate_first, work) else { continue; };
            // SAFETY: evaluate initialized all elements of work before returning Some.
            let work_ref = unsafe { work.assume_init_ref() };
            if index == 3 && group_search.is_some() && let Some(max_error) = joint_group_tile_error_limit() {
                let before = candidate.unwrap_or(initial);
                // SAFETY: winner is initialized whenever candidate.is_some().
                let before_pixels = if candidate.is_some() { unsafe { winner.assume_init_ref() } } else { initial_pixels };
                if pruned.0 >= before.0 || pruned.1 > before.1
                    || !group_trial_preserves_tiles(source, before_pixels, work_ref, max_error)
                {
                    continue;
                }
            }
            if guard == 0 ||
                pruned.0 < best_cost
                && tex_cache.permits(work_ref, guard)
            {
                best_cost = pruned.0;
                candidate = Some(pruned);
                std::mem::swap(&mut winner, &mut work);
                best_variant = Some(index);
            }
        }
        let mut best = candidate.unwrap_or(initial);
        let mut winner_ptr: Option<*const [[i32; N]; N]> = candidate.map(|_| winner.as_ptr());
        // A zero block reconstructs the same prediction under either transform.
        // Coding even one coefficient costs at least three extra bits.
        if N == 4 && options.transform_skip && (best.2 || best.1 > 3 * lambda) {
            let levels = transform::quantize_block(*residual,scale,options.picture,Kind::Skip,rdoq,scan);
            if let Some(alternate) = evaluate(Kind::Skip, &levels, Some((i64::MAX, best.0)), false, false, work)
                && alternate.0 < best.0
            {
                best = alternate;
                winner_ptr = Some(work.as_ptr());
                best_variant = None;
                skip_levels = Some(CoeffBuf::from_ref(&levels));
                skip = true;
            }
        }
        if best.0 >= ceiling {
            return None;
        }
        if let Some(src_ptr) = winner_ptr {
            // SAFETY: `src_ptr` points to initialized local stack buffer (`winner` or `work`),
            // strictly disjoint from `out_reconstructed`, and `initial_pixels` is no longer live.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, out_reconstructed.as_mut_ptr(), 1);
            }
        }
        best
    };
    let (cost, distortion, coded) = best;
    if let Some(rate) = options.residual_rate.filter(|_| coded) {
        if let Some(policy) = rate.chroma_rd.filter(|policy|
            !policy.late && depth == 8 && default_kind == Kind::Dct && !skip && rate.chroma
                && N >= policy.minimum_side && (1 << u8::from(rate.chroma_intra)) & policy.scope != 0
        ) {
            let levels = best_variant.and_then(|i| trial_levels[i].as_ref()).unwrap_or(&baseline);
            let solved = SolvedBlock {
                cost,
                distortion,
                block: Block { coefficients: None, scan, skip },
                // SAFETY: out_reconstructed is initialized before reaching here.
                reconstructed: unsafe { *out_reconstructed.assume_init_ref() },
            };
            if let Some(trial) = search_chroma_residual(
                source, predicted, residual, levels, &solved,
                options, scale, lambda, ceiling, wrap, policy, None,
            ) {
                out_reconstructed.write(trial.reconstructed);
                return Some(SolvedMeta {
                    cost: trial.cost,
                    distortion: trial.distortion,
                    block: trial.block,
                });
            }
        }
        if let Some(settings) = rate.zero {
            let allowance = settings.allowance[usize::from(rate.chroma)];
            if allowance != 0 {
                // SAFETY: out_reconstructed is initialized before reaching here.
                let coded_reconstructed = unsafe { out_reconstructed.assume_init_ref() };
                if let Some((zero_cost, zero_distortion)) = consider_zero_residual_check(
                    source, predicted, cost, distortion, coded_reconstructed, lambda,
                    allowance, (!rate.chroma).then_some(settings.luma_structure),
                    settings.mean_limit(rate.chroma),
                ) {
                    out_reconstructed.write(*predicted);
                    return Some(SolvedMeta {
                        cost: zero_cost,
                        distortion: zero_distortion,
                        block: Block { coefficients: None, scan: Scan::Diagonal, skip: false },
                    });
                }
            }
        }
    }
    let coefficients = if coded {
        let levels = match best_variant {
            Some(index) => trial_levels[index].to_coeff_buf().unwrap(),
            None => skip_levels.unwrap_or_else(|| CoeffBuf::from_ref(&baseline)),
        };
        Some(wrap(levels))
    } else {
        None
    };
    Some(SolvedMeta {
        cost,
        distortion,
        block: Block { coefficients, scan, skip },
    })
}

fn b_cabac_initialization(role: u8, poc: u8) -> bool {
    let roles = (&crate::scoped_once!(u8, || crate::preset::tuning_var("R177_B_CABAC_INIT").ok()
        .and_then(|value| value.parse().ok()).unwrap_or(0)));
    if roles & role == 0 {
        return false;
    }
    role != 8 || (&crate::scoped_once!(Option<[bool; 256]>, || {
        let input = crate::preset::tuning_var("R260_LEAF_CABAC_PICTURES").ok()?;
        let mut enabled = [false; 256];
        for picture in input.split(',').filter(|picture| !picture.is_empty()) {
            enabled[usize::from(picture.parse::<u8>().expect("CABAC picture number"))] = true;
        }
        Some(enabled)
    })).as_ref().is_none_or(|enabled| enabled[usize::from(poc)])
}

#[derive(Clone, Copy)]
struct PredictedCabacState {
    skip: [Context; 3],
    mode: Context,
    horizontal_partition: Context,
    equal_partition: Context,
    motion: Option<MotionCabacState>,
}

#[derive(Clone, Copy)]
struct ContextsCabacState {
    split_cu: [Context; 3],
    split_transform: [Context; 3],
    part: Context,
    luma_mode: Context,
    chroma_mode: Context,
    cbf_y: [Context; 2],
    cbf_c: [Context; 3],
    delta_qp: [Context; 2],
    sao_merge: Context,
    sao_type: Context,
    residuals: [ResidualContexts; 2],
    predicted: Option<PredictedCabacState>,
}

struct Contexts {
    split_cu: [Context; 3],
    split_transform: [Context; 3],
    part: Context,
    luma_mode: Context,
    chroma_mode: Context,
    cbf_y: [Context; 2],
    cbf_c: [Context; 3],
    delta_qp: [Context; 2],
    sao_merge: Context,
    sao_type: Context,
    residuals: [ResidualContexts; 2],
    predicted: Option<PredictedContexts>,
}

#[derive(Clone)]
struct PredictedContexts {
    skip: [Context; 3],
    mode: Context,
    horizontal_partition: Context,
    equal_partition: Context,
    motion: Option<MotionContexts>,
}

impl Contexts {
    fn new(qp: u8, hide_signs: bool, predicted: bool, b_init: bool, motion: Option<MotionContexts>) -> Self {
        let init = |value| Context::new(value, qp);
        let index = usize::from(predicted && b_init) + usize::from(predicted);
        Self {
            split_cu: if predicted { P_SPLIT_CU } else { [139, 141, 157] }.map(init),
            split_transform: [[153, 138, 138], [124, 138, 94], [224, 167, 122]][index].map(init),
            part: init(if predicted { 154 } else { 184 }),
            luma_mode: init([184, 154, 183][index]),
            chroma_mode: init(if predicted { 152 } else { 63 }),
            cbf_y: if predicted { [111, 153] } else { [141, 111] }.map(init),
            cbf_c: [[94, 138, 182], [149, 107, 167], [149, 92, 167]][index].map(init),
            delta_qp: [init(154); 2],
            sao_merge: init(153),
            sao_type: init([200, 185, 160][index]),
            residuals: std::array::from_fn(|_| ResidualContexts::with_init_type(qp, hide_signs, index)),
            predicted: predicted.then(|| PredictedContexts {
                skip: P_CU_SKIP.map(init),
                mode: init(if b_init { 134 } else { 149 }),
                horizontal_partition: init(139),
                equal_partition: init(154),
                motion,
            }),
        }
    }

    fn cabac_state(&self) -> ContextsCabacState {
        ContextsCabacState {
            split_cu: self.split_cu,
            split_transform: self.split_transform,
            part: self.part,
            luma_mode: self.luma_mode,
            chroma_mode: self.chroma_mode,
            cbf_y: self.cbf_y,
            cbf_c: self.cbf_c,
            delta_qp: self.delta_qp,
            sao_merge: self.sao_merge,
            sao_type: self.sao_type,
            residuals: self.residuals,
            predicted: self.predicted.as_ref().map(|p| PredictedCabacState {
                skip: p.skip,
                mode: p.mode,
                horizontal_partition: p.horizontal_partition,
                equal_partition: p.equal_partition,
                motion: p.motion.as_ref().map(MotionContexts::cabac_state),
            }),
        }
    }

    fn restore_cabac_state(&mut self, state: ContextsCabacState) {
        self.split_cu = state.split_cu;
        self.split_transform = state.split_transform;
        self.part = state.part;
        self.luma_mode = state.luma_mode;
        self.chroma_mode = state.chroma_mode;
        self.cbf_y = state.cbf_y;
        self.cbf_c = state.cbf_c;
        self.delta_qp = state.delta_qp;
        self.sao_merge = state.sao_merge;
        self.sao_type = state.sao_type;
        self.residuals = state.residuals;
        if let (Some(p), Some(saved)) = (&mut self.predicted, state.predicted) {
            p.skip = saved.skip;
            p.mode = saved.mode;
            p.horizontal_partition = saved.horizontal_partition;
            p.equal_partition = saved.equal_partition;
            if let (Some(m), Some(ms)) = (&mut p.motion, saved.motion) {
                m.restore_cabac_state(ms);
            }
        }
    }

    unsafe fn borrow_wpp_view(&self) -> Self {
        Self {
            split_cu: self.split_cu,
            split_transform: self.split_transform,
            part: self.part,
            luma_mode: self.luma_mode,
            chroma_mode: self.chroma_mode,
            cbf_y: self.cbf_y,
            cbf_c: self.cbf_c,
            delta_qp: self.delta_qp,
            sao_merge: self.sao_merge,
            sao_type: self.sao_type,
            residuals: self.residuals,
            predicted: self.predicted.as_ref().map(|p| PredictedContexts {
                skip: p.skip,
                mode: p.mode,
                horizontal_partition: p.horizontal_partition,
                equal_partition: p.equal_partition,
                motion: p.motion.as_ref().map(|m| unsafe { m.borrow_wpp_view() }),
            }),
        }
    }

    fn sao<const COUNT: bool>(&mut self, cabac: &mut Cabac<'_, COUNT>, x: usize, y: usize, offset: SampleOffset,
           depth: u8, merge: Option<SaoSource>) {
        write_sample_offsets(cabac,[&mut self.sao_merge,&mut self.sao_type],
            x,y,offset,depth,merge);
    }

    fn cu_split<T: Copy+Into<i32>, const COUNT: bool>(
        &mut self, cabac: &mut Cabac<'_, COUNT>, picture: &Picture<'_,T>,
        x: usize, y: usize, side: usize, split: bool,
    ) {
        if side > MIN_CU
            && x + side <= picture.planes[0].stride
            && y + side <= picture.planes[0].rows
        {
            let depth = (picture.coding_side / side).ilog2() as u8;
            let left = x > 0 && picture.depths[picture.index(x - 1, y)] > depth;
            let top = y > 0 && picture.depths[picture.index(x, y - 1)] > depth;
            cabac.bin(
                &mut self.split_cu[usize::from(left) + usize::from(top)],
                split,
            );
        }
    }

    fn tree<T: Copy + Into<i32>, const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        picture: &Picture<'_, T>,
        x: usize,
        y: usize,
        side: usize,
        tree: &mut Tree,
        delta: &mut Option<i32>,
    ) {
        self.cu_split(cabac,picture,x,y,side,matches!(tree,Tree::Split(_)));
        if !matches!(tree, Tree::Split(_)) {
            if let Some(contexts) = &mut self.predicted {
                if let Some(motion) = &mut contexts.motion {
                    if let Tree::Temporal(unit) = tree
                        && let Some(rectangles) = unit.b_rectangles.as_deref()
                    {
                        cabac.bin(&mut contexts.skip[motion.skip_neighbours(x, y)], false);
                        cabac.bin(&mut contexts.mode, false);
                        cabac.bin(&mut self.part, false);
                        cabac.bin(&mut contexts.horizontal_partition, rectangles.horizontal);
                        if side > MIN_CU && asymmetric_partitions() {
                            let equal = matches!(rectangles.split, RectangleSplit::Equal);
                            cabac.bin(&mut contexts.equal_partition, equal);
                            if !equal {
                                cabac.bypass(matches!(rectangles.split, RectangleSplit::SmallLast));
                            }
                        }
                        if picture.bidirectional {
                            motion.encode_b_rectangles(cabac, [x, y], side, picture.bi_distance.unwrap(),
                                *rectangles, unit.coded(), picture.colocated_motion);
                        } else {
                            motion.encode_p_rectangles(cabac, [x, y], side, *rectangles, unit.coded());
                        }
                    } else if picture.bidirectional {
                        let inter=match tree {
                            Tree::Copy(_) => Some((BMotion::COLOCATED, false)),
                            Tree::Temporal(unit) => Some((unit.b_motion(), unit.coded())),
                            _=>None,
                        };
                        let limit = picture.b_merge_count;
                        let distances = picture.bi_distance.unwrap();
                        let temporal = picture.colocated_motion.and_then(|source| source.block([x, y], [side; 2]));
                        let merge = inter.and_then(|(pair, _)| {
                            let candidate = temporal.and_then(|block| block.merge(distances));
                            motion.merge_b(x, y, side, limit, distances, candidate)[..limit].iter()
                                .position(|&candidate| candidate == pair)
                        });
                        let skip=merge.is_some() && inter.is_some_and(|(_,coded)|!coded);
                        cabac.bin(&mut contexts.skip[motion.skip_neighbours(x,y)],skip);
                        if !skip {
                            cabac.bin(&mut contexts.mode,inter.is_none());
                            if let Some((pair,coded))=inter {
                                cabac.bin(&mut self.part,true);
                                motion.encode_b(cabac, [x,y], side, distances, pair, merge.is_some(), coded, temporal);
                            }
                        }
                        if let Some(index) = merge { motion.write_merge_index(cabac, index, limit); }
                        if let Some((pair,_))=inter {motion.record_b(x,y,side,pair,skip);}
                    } else {
                    let mut inter = match tree {
                        Tree::Copy(shift) => Some((PastMotion { vector: Vector::vertical(*shift), older: false }, false)),
                        Tree::Temporal(unit) => Some((PastMotion { vector: unit.vector, older: unit.older }, unit.coded())),
                        _ => None,
                    };
                    let split_vectors = match tree {
                        Tree::Temporal(unit) => unit.partition.as_ref().filter(|edge| edge.motion_partition).map(|edge| edge.vectors),
                        _ => None,
                    };
                    let split = split_vectors.is_some();
                    let merge = if let Some((prediction, _)) = inter.as_mut().filter(|_| !split) {
                        let candidates = motion.merge_past(x, y, side, picture.p_merge_count);
                        let candidate = candidates[0];
                        if let Tree::Copy(shift) = tree {
                            if !candidate.older {
                                *shift = picture.scroll_copy([x, y], side, *shift, candidate.vector);
                            }
                            prediction.vector = Vector::vertical(*shift);
                        }
                        candidates[..picture.p_merge_count].iter().position(|item| item == prediction)
                    } else {
                        None
                    };
                    let skip = merge.is_some() && inter.is_some_and(|(_, coded)| !coded);
                    cabac.bin(&mut contexts.skip[motion.skip_neighbours(x, y)], skip);
                    if !skip {
                        cabac.bin(&mut contexts.mode, inter.is_none());
                        if let Some((prediction, coded)) = inter {
                            cabac.bin(&mut self.part, !split);
                            if let Some(vectors) = split_vectors {
                                debug_assert_eq!(side, MIN_CU);
                                cabac.bin(&mut contexts.horizontal_partition, true); // PART_2NxN.
                                motion.encode_horizontal_partition(cabac, [x, y], vectors, prediction.older);
                            } else {
                                motion.encode(cabac, [x, y], side, prediction, merge.is_some(), coded);
                            }
                        }
                    }
                    if let Some(index) = merge { motion.write_merge_index(cabac, index, picture.p_merge_count); }
                    if let Some((prediction, _)) = inter {
                        let pair = split_vectors.unwrap_or([prediction.vector; 2]);
                        motion.record(x, y, side, pair, prediction.older, skip);
                    }
                    }
                } else {
                    let left = x > 0 && picture.repeats_block(x - 1, y);
                    let top = y > 0 && picture.repeats_block(x, y - 1);
                    let skip = matches!(tree, Tree::Copy(_));
                    cabac.bin(
                        &mut contexts.skip[usize::from(left) + usize::from(top)],
                        skip,
                    );
                    if !skip {
                        cabac.bin(&mut contexts.mode, true);
                    }
                }
            }
        }
        match tree {
            Tree::Copy(_) => {}
            Tree::Temporal(unit) => {
                if let Some(probe) = picture.p_transform_probe.filter(|_| !COUNT) {
                    if p_transform_trace() {
                        picture.trace_p_transform(self, cabac.range(), [x, y], side, unit, *delta, probe);
                    }
                    if p_omission_trace() {
                        picture.trace_p_omission(self, cabac.range(), [x, y], side, unit, *delta, probe);
                    }
                }
                self.write_inter_residual(cabac, side, unit, delta, picture.options.transform_skip);
            }
            Tree::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    if let Some(child) = child {
                        self.tree(
                            cabac,
                            picture,
                            x + dx * half,
                            y + dy * half,
                            half,
                            child,
                            delta,
                        );
                    }
                }
            }
            Tree::Leaf(unit) => {
                let intra_parts = matches!(unit.luma, LumaModes::Parts(_));
                if side == MIN_CU {
                    cabac.bin(&mut self.part, !intra_parts);
                }
                let modes = unit.luma.entries();
                // For NxN, the flags for all four luma partitions precede
                // their mode payloads. For 2Nx2N these loops run once.
                for mode in modes {
                    cabac.bin(&mut self.luma_mode, mode.index().is_some());
                }
                for mode in modes {
                    mode.write(cabac);
                }
                cabac.bin(&mut self.chroma_mode, unit.explicit_chroma.is_some());
                if let Some(mode) = unit.explicit_chroma {
                    bypass_bits(cabac, usize::from(mode), 2);
                }
                self.transform(
                    cabac,
                    &unit.transform,
                    side,
                    0,
                    [true; 2],
                    [None; 2],
                    delta,
                    picture.options.transform_skip,
                    intra_parts,
                    usize::from(picture.intra_transform_depth),
                );
            }
        }
    }

    fn write_inter_residual<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        side: usize,
        unit: &TemporalUnit,
        delta: &mut Option<i32>,
        transform_skip: bool,
    ) {
        if let Some(split) = unit.transform.as_deref() {
            debug_assert!(side <= CTU || matches!(split, TransformTree::Split { .. }));
            self.transform(cabac, split, side, 0, [true; 2], [None; 2], delta,
                transform_skip, side == WIDE_CTU, usize::from(split_settings().inter_depth()));
            return;
        }
        if let Some(edge) = &unit.partition {
            if split_settings().min > 0 {
                cabac.bin(&mut self.split_transform[5-side.ilog2() as usize], true);
            }
            self.split_inter_residual(
                cabac,
                &edge.luma,
                &unit.blocks,
                delta,
                transform_skip,
            );
            return;
        }
        let [y, cb, cr] = unit.blocks.each_ref().map(Block::coded);
        if y || cb || cr {
            if split_settings().min > 0 {
                cabac.bin(&mut self.split_transform[5-side.ilog2() as usize], false);
            }
            cabac.bin(&mut self.cbf_c[0], cb);
            cabac.bin(&mut self.cbf_c[0], cr);
            // The inter root infers a luma residual when both chroma flags are zero.
            if cb || cr {
                cabac.bin(&mut self.cbf_y[0], y);
            }
            if let Some(delta) = delta.take() {
                self.write_delta(cabac, delta);
            }
            for (component, block) in unit.blocks.iter().enumerate() {
                block.write(
                    cabac,
                    &mut self.residuals[usize::from(component != 0)],
                    component == 0,
                    transform_skip,
                );
            }
        }
    }

    fn transform<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        tree: &TransformTree,
        side: usize,
        depth: usize,
        parent_cbf: [bool; 2],
        shared_chroma: [Option<&Block>; 2],
        delta: &mut Option<i32>,
        skip: bool,
        infer_split: bool,
        depth_limit: usize,
    ) {
        if side > 4 && depth < depth_limit && !infer_split {
            cabac.bin(
                &mut self.split_transform[5 - side.ilog2() as usize],
                matches!(tree, TransformTree::Split { .. }),
            );
        }
        let mut cbf = parent_cbf;
        if side > 4 {
            for component in 0..2 {
                cbf[component] = tree.coded(component + 1);
                if parent_cbf[component] {
                    cabac.bin(&mut self.cbf_c[depth], cbf[component]);
                }
            }
        }
        match tree {
            TransformTree::Split { children, chroma } => {
                for (index, child) in children.iter().enumerate() {
                    let shared = if index == 3 {
                        chroma.each_ref().map(Option::as_ref)
                    } else {
                        [None; 2]
                    };
                    self.transform(
                        cabac,
                        child,
                        side / 2,
                        depth + 1,
                        cbf,
                        shared,
                        delta,
                        skip,
                        false,
                        depth_limit,
                    );
                }
            }
            TransformTree::Leaf(blocks) => {
                let y_coded = tree.coded(0);
                cabac.bin(&mut self.cbf_y[usize::from(depth != 0)], y_coded);
                if y_coded || cbf.into_iter().any(|value| value) {
                    if let Some(delta) = delta.take() {
                        self.write_delta(cabac, delta);
                    }
                }
                blocks[0]
                    .as_ref()
                    .unwrap()
                    .write(cabac, &mut self.residuals[0], true, skip);
                for (index, shared) in shared_chroma.into_iter().enumerate() {
                    if let Some(block) = shared.or(blocks[index + 1].as_ref()) {
                        block.write(cabac, &mut self.residuals[1], false, skip);
                    }
                }
            }
        }
    }

    fn split_inter_residual<const COUNT: bool>(
        &mut self,
        cabac: &mut Cabac<'_, COUNT>,
        luma: &[Block; 4],
        blocks: &[Block; 3],
        delta: &mut Option<i32>,
        skip: bool,
    ) {
        let [_, cb, cr] = blocks;
        let chroma_coded = cb.coded() || cr.coded();
        // H.265 §7.4.9.8 infers this split for PART_2NxN at inter depth zero.
        cabac.bin(&mut self.cbf_c[0], cb.coded());
        cabac.bin(&mut self.cbf_c[0], cr.coded());
        for block in luma {
            let coded = block.coded();
            cabac.bin(&mut self.cbf_y[1], coded);
            if coded || chroma_coded {
                if let Some(delta) = delta.take() {
                    self.write_delta(cabac, delta);
                }
            }
            block.write(cabac, &mut self.residuals[0], true, skip);
        }
        // The four luma blocks share a single 4×4 block per chroma plane.
        cb.write(cabac, &mut self.residuals[1], false, skip);
        cr.write(cabac, &mut self.residuals[1], false, skip);
    }

    fn write_delta<const COUNT: bool>(&mut self, cabac: &mut Cabac<'_, COUNT>, value: i32) {
        let abs = value.unsigned_abs();
        for bin in 0..5 {
            cabac.bin(&mut self.delta_qp[usize::from(bin > 0)], abs > bin);
            if abs == bin {
                break;
            }
        }
        if abs >= 5 {
            let code = abs - 4;
            let order = code.ilog2();
            for _ in 0..order {
                cabac.bypass(true);
            }
            cabac.bypass(false);
            bypass_bits(cabac, code as usize, order);
        }
        if value != 0 {
            cabac.bypass(value < 0);
        }
    }
}

fn bypass_bits<const COUNT: bool>(cabac: &mut Cabac<'_, COUNT>, value: usize, width: u32) {
    if cfg!(r251_pack_cabac) {
        cabac.bypass_value(value, width);
        return;
    }
    for shift in (0..width).rev() {
        cabac.bypass(value >> shift & 1 != 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_intra_search_keeps_exact_detail_in_both_directions() {
        let refs = References::new(4, 8, |x, y| match (x, y) {
            (-1, -1) => Some(32),
            (-1, y) => Some(32 + (y as i32).min(6) * 32),
            (x, -1) => Some([32, 56, 84, 100, 120, 140, 160, 180][x as usize]),
            _ => None,
        });
        let options = AdaptiveOptions::default();
        let q = Quantization::new(25, 8, options.picture);
        let cases = [
            (10, [[32, 44, 58, 66], [64; 4], [96; 4], [128; 4]]),
            (
                26,
                [
                    [32, 56, 84, 100],
                    [48, 56, 84, 100],
                    [64, 56, 84, 100],
                    [80, 56, 84, 100],
                ],
            ),
        ];
        for (direction, source) in cases {
            let (mode, trial) =
                search_intra_part(&refs, source, 1, [direction, 0, 1], q, 8, options);
            assert_eq!(mode.value, direction);
            assert_eq!(trial.reconstructed, source);
            assert!(!trial.block.coded());
        }
    }

    #[test]
    fn scroll_copy_prefers_merge_only_for_identical_reconstructions() {
        let size = [32, 48];
        let [width, height] = size;
        let source = [
            vec![100u8; width * height],
            vec![128; width * height / 4],
            vec![128; width * height / 4],
        ];
        let mut reference = Reference::new(size);
        reference.known.fill(u16::MAX);
        reference.neutral_chroma = true;
        let choose = |reference: &Reference, y, shift, original, merge| {
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: width >> sub,
                        height: height >> sub,
                        stride: width >> sub,
                        rows: height >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options: AdaptiveOptions::default(),
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: true,
                reference: Some(reference),
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi:None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            picture.scroll_copy([0, y], MIN_CU, original, Vector::vertical(merge))
        };
        reference.planes[0].fill(100);
        // Copy either way across a CTU boundary without changing the picture.
        assert_eq!(choose(&reference, 24, 8, 0, 8), 8);
        assert_eq!(choose(&reference, 32, -8, -8, 0), 0);

        reference.planes[0][32 * width..40 * width].fill(120);
        // The decoded match takes precedence over the cheaper vector.
        assert_eq!(choose(&reference, 24, 8, 8, 8), 0);
        assert_eq!(choose(&reference, 32, -8, 0, 0), -8);

        reference.planes[0][24 * width..32 * width].fill(80);
        // Opposite errors tie on squared loss but reconstruct different samples.
        assert_eq!(choose(&reference, 24, 8, 0, 8), 0);

        reference.planes[0][24 * width..32 * width].fill(100);
        reference.known[0] &= !(1 << cell_shift(0, 24));
        assert_eq!(choose(&reference, 32, -8, 0, -8), 0);
    }

    #[test]
    fn scroll_edges_replicate_only_known_rows_in_all_planes() {
        let mut reference = Reference::new([16, 24]);
        for (component, plane) in reference.planes.iter_mut().enumerate() {
            let stride = 16 >> usize::from(component > 0);
            for (row, samples) in plane.chunks_exact_mut(stride).enumerate() {
                samples.fill((row * 5 + component) as u8);
            }
        }
        let options = AdaptiveOptions::default();
        let q = Quantization::new(20, 8, options.picture);
        for (y, shift, rows) in [
            (0, -4, [0, 0, 0, 0, 0, 1, 2, 3]),
            (16, 4, [20, 21, 22, 23, 23, 23, 23, 23]),
        ] {
            let source: [Vec<u8>; 3] = std::array::from_fn(|component| {
                let sub = usize::from(component != 0);
                let mut plane = vec![0; (16 >> sub) * (24 >> sub)];
                let stride = 16 >> sub;
                let step = 1 << sub;
                for (samples, expected) in plane
                    .chunks_exact_mut(stride)
                    .skip(y >> sub)
                    .zip(rows.into_iter().step_by(step))
                {
                    samples[..MIN_CU >> sub].fill(((expected >> sub) * 5 + component) as u8);
                }
                plane
            });
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: 16 >> sub,
                        height: 24 >> sub,
                        stride: 16 >> sub,
                        rows: 24 >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options,
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: false,
                reference: None,
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi: None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            let known = 1 << cell_shift(0, y);
            reference.known[0] = !known;
            assert!(picture.scroll_edge(&reference, 0, y, MIN_CU, q).is_none());
            reference.known[0] |= known;
            let unit = picture.scroll_edge(&reference, 0, y, MIN_CU, q).unwrap();
            assert_eq!((unit.vector.x, unit.vector.y), (0, i16::from(shift) * 4));
            assert!(!unit.coded());
            assert_eq!(unit.errors, [0; 3]);
            for component in [0, 1, 2] {
                let sub = usize::from(component != 0);
                let step = 1 << sub;
                let samples = unit.samples[component].chunks_exact(MIN_CU >> sub);
                for (line, expected) in samples.zip(rows.into_iter().step_by(step)) {
                    assert!(line
                        .iter()
                        .all(|&sample| usize::from(sample) == (expected >> sub) * 5 + component));
                }
            }
        }
    }

    #[test]
    fn scroll_edge_uses_short_residuals_for_new_rows() {
        let size = [16, 24];
        let mut reference = Reference::new(size);
        reference.known.fill(u16::MAX);
        for plane in &mut reference.planes {
            plane.fill(128);
        }
        let options = AdaptiveOptions::default();
        let q = Quantization::new(25, 8, options.picture);
        for (y, shift, new_start, new_rows) in [
            (0, -4, 0, 4),
            (16, 4, 20, 4),
            (0, -8, 0, 8),
            (16, 12, 16, 8),
        ] {
            let mut source = reference.planes.clone();
            for row in new_start..new_start + new_rows {
                let [left, right] = if row - new_start < 4 {
                    [35, 217]
                } else {
                    [204, 43]
                };
                source[0][row * size[0]..row * size[0] + 4].fill(left);
                source[0][row * size[0] + 4..row * size[0] + MIN_CU].fill(right);
            }
            let picture = Picture {
                inter_reconstructions: InterReconstructions::default(),
                b_search_scratch: BSearchScratch::default(),
                coding_side: CTU,
                planes: std::array::from_fn(|index| {
                    let sub = usize::from(index != 0);
                    Plane {
                        source: &source[index],
                        reconstructed: FrameBuf::new(),
                        width: size[0] >> sub,
                        height: size[1] >> sub,
                        stride: size[0] >> sub,
                        rows: size[1] >> sub,
                    }
                }),
                modes: FrameBuf::new(),
                depths: FrameBuf::new(),
                depth: 8,
                b_seed: Default::default(),
                b_coarse: None,
                p_seeds: Default::default(),
                p_coarse: None,
                p_camera: [None; 2],
                #[cfg(r332_b_camera)]
                b_camera: [None; 2],
                motion_flow: [None; 2],
                extra_motion_flow: [None; 2],
                flow_finalist: None,
                p_intra_modes: None,
                key_layout: None,
                key_transform: None,
                intra_transform_depth: 1,
                intra_chroma_fit: None,
                options,
                copies: None,
                shift,
                split_scroll_edge: true,
                allow_edge_search: false,
                frame_motion: None,
                boundary_motion: BoundaryMotion::default(),
                use_inter_neighbours: false,
                bidirectional: false,
                bi_distance: None,
                b_weight: 8,

                #[cfg(r356_single_reference)]
                existing_single_reference_price: None,
                #[cfg(r345_b_skip_pool)]
                b_skip_policy: BSkipPolicy::default(),
                #[cfg(r386_merge_rate)]
                merge_rate: None,
                #[cfg(r386_merge_rate)]
                prefer_b_inter: None,
                #[cfg(r346_b_merge_dc)]
                dc_merge: None,
                skip_distortion: None,
                skip_error_budget: [0; 3],
                b_skip_chroma_caps: None,
                b_skip_cb_first: false,
                refine_intra: false,
                refine_shared: false,
                neutral_chroma: false,
                reference: None,
                older_reference: None,
                extra_b: [None; 2],
                b_spatial: FrameBuf::new(),
                b_retry: None,
                p_merge_count: 1,
                b_merge_count: 1,
                p_spatial: FrameBuf::new(),
                p_distances: [0; 2],
                qp_groups: None,
                qp_group_refits: 0,
                p_transform_probe: None,
                p_motion_hints: None,
                b_replay: None,
                b_gradient: None,
                #[cfg(r323_b_local_mean)]
                b_local_mean: None,
                b_temporal: None,
                colocated_motion: None,
                bi: None,
                search: ReferenceSearch::TrackedScroll,
                min_cu16: false,
                rskip: None,
                gpu_motion: None,
                save_pool: Vec::new(),
            };
            let (whole, _) = picture.solve_temporal_unit(
                &reference,
                [0, y],
                MIN_CU,
                Vector::vertical(shift),
                q,
                [
                    TemporalPrediction::ExtendedVertical(shift),
                    TemporalPrediction::ExtendedVertical(shift / 2),
                    TemporalPrediction::ExtendedVertical(shift / 2),
                ],
            );
            let unit = picture.scroll_edge(&reference, 0, y, MIN_CU, q).unwrap();
            let blocks = &unit.partition.as_ref().unwrap().luma;
            if new_rows == MIN_CU {
                assert!(blocks.iter().all(Block::coded));
            } else {
                let copied = usize::from(shift < 0) * 2;
                assert!(blocks[copied..copied + 2]
                    .iter()
                    .all(|block| !block.coded()));
                assert!(blocks[2 - copied..4 - copied].iter().all(Block::coded));
            }
            assert!(unit.cost < whole.cost);
            assert!(unit.errors[0] <= whole.errors[0]);
            assert_eq!(unit.errors[1..], [0, 0]);
        }
    }

    #[test]
    fn neutral_video_chroma_recovers_when_reference_changes_color() {
        let dimensions = [24, 24];
        let mut pixels = [vec![0u8; 24 * 24], vec![128; 12 * 12], vec![128; 12 * 12]];
        let options = AdaptiveOptions {
            search_chroma: true,
            ..AdaptiveOptions::default()
        };
        let mut scratch = [PictureScratch::default(), PictureScratch::default()];
        let mut refs = [None, None];
        let no_copies = [BlockCopies::default()];
        for (poc, color) in [128, 128, 150, 128, 128, 128].into_iter().enumerate() {
            pixels[0].iter_mut().enumerate().for_each(|(i, value)| {
                *value = (16 + (i % 24 * 3 + i / 24 * 2 + poc) % 220) as u8;
            });
            pixels[1].fill(color);
            let pictures = std::array::from_fn::<_, 2, _>(|index| {
                let neutral = color == 128 && index == 1;
                let mode = if matches!(poc, 0 | 4) {
                    SliceMode::Idr {
                        neutral_chroma: neutral,
                        refinement: KeyframeRefinement::None,
                        key_offsets: None,
                    }
                } else {
                    SliceMode::Predicted {
                        poc: NonZeroU8::new(poc as u8).unwrap(),
                        references: ReferenceSet::Previous,
                        copies: &no_copies,
                        shift: 0,
                        split_scroll_edge: false,
                        allow_edge_search: false,
                        use_inter_neighbours: false,
                        neutral_input: neutral,
                        tracking: Some(ReferenceTracking {
                            previous: refs[index].as_ref(),
                            older: None,
                            bi: None,
                            extra_b: [None; 2],
                            qp_map: None,
                            coarse_source: None,
                            motion_flow: [None; 2],
                            extra_motion_flow: [None; 2],
                            projected_luma: None,
                            dependents: None,
                            refit_target: None,
                            search: ReferenceSearch::CoLocated,
                        }),
                    }
                };
                encode_picture(
                    dimensions,
                    dimensions,
                    pixels.each_ref().map(Vec::as_slice),
                    27,
                    8,
                    options,
                    mode,
                    &mut scratch[index],
                )
                .unwrap()
            });
            assert_eq!(pictures[0].sample, pictures[1].sample, "picture {poc}");
            let output_refs = pictures.map(|picture| picture.reference.unwrap());
            assert_eq!(output_refs[0].known, output_refs[1].known);
            assert_eq!(
                output_refs[0].planes, output_refs[1].planes,
                "picture {poc}"
            );
            assert_eq!(output_refs[1].neutral_chroma, matches!(poc, 0 | 1 | 4 | 5));
            for ((previous, next), scratch) in refs.iter_mut().zip(output_refs).zip(&mut scratch) {
                scratch.recycle_reference(previous.replace(next));
            }
        }
    }

    #[test]
    fn activity_release_counts_visible_samples_in_partial_ctu() {
        let side = 40;
        let area = side * side;
        let source = vec![128u8; area];
        let plane = Plane {
            source: &source,
            width: side,
            height: side,
            stride: side,
            rows: side,
            reconstructed: FrameBuf::new(),
        };
        let mut reference = vec![127; area];
        let release = BActivityRelease { activity: 0, prediction_mse: 1, steps: 1 };
        assert_eq!(plane.local_qp(32, 32, 22, 8, 2, None, Some((&reference, release))), 21);
        reference.fill(126);
        assert_eq!(plane.local_qp(32, 32, 22, 8, 2, None, Some((&reference, release))), 20);
    }

    #[test]
    fn shifted_reference_requires_all_source_rows() {
        let size = [64, 48];
        let mut reference = Reference::new(size);
        // The second column has different coverage above and below a CTU boundary.
        reference.known[1] = 0b0011 << 12;
        reference.known[3] = 0b0010 | (0b0010 << 4) | (0b0011 << 8);
        assert_eq!(reference.shifted_mask(32, 32, 16, -4, size), 0x22);
        assert_eq!(reference.shifted_mask(40, 24, 8, 4, size), 0x2000);
        assert_eq!(reference.shifted_mask(32, 24, 8, 4, size), 0);
        assert_eq!(reference.shifted_mask(32, 32, 8, -8, size), 1);
        assert_eq!(reference.shifted_mask(32, 0, 8, -2, size), 0);
        assert_eq!(reference.shifted_mask(32, 40, 8, 2, size), 0);
    }
}

#[derive(Clone, Copy)]
struct SplitSettings {
    min: usize,
    threshold: i64,
    short: bool,
    depth: u8,
    split_luma4: bool,
    min_recursive_rate: i64,
}

impl SplitSettings {
    fn inter_depth(self) -> u8 { if self.min > 0 { self.depth } else { 0 } }
}

fn split_settings() -> SplitSettings {
    crate::scoped_once!(SplitSettings, || SplitSettings {
        min: crate::preset::tuning_var("R108_SPLIT").ok().and_then(|s| s.parse().ok()).unwrap_or(0),
        short: crate::preset::tuning_var("R108_TU8").as_deref() == Ok("1"),
        threshold: crate::preset::tuning_var("R108_SPLIT_THRESHOLD").ok().and_then(|s| s.parse().ok()).unwrap_or(36),
        depth: crate::preset::tuning_var("R119_P_RQT_DEPTH").ok().and_then(|s|s.parse::<u8>().ok()).unwrap_or(1).clamp(1, 3),
        split_luma4: crate::preset::tuning_var("R119_P_RQT4").as_deref() == Ok("1"),
        min_recursive_rate: crate::preset::tuning_var("R119_P_RQT_MIN_RATE").ok().and_then(|s|s.parse::<i64>().ok())
            .unwrap_or(20).clamp(0, 100_000),
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct ResidualTrial {
    ac: i64,
    intra_ac: i64,
    chroma_ac: i64,
    group: i64,
    rate: i64,
    guard: i64,
    staged: bool,
    min_size: usize,
    anchor:bool,
    span:usize,
    max_size:usize,
    targeted:bool,
    zero_plane: u8,
}

fn residual_trial(anchor:bool) -> ResidualTrial {
    (&crate::scoped_once!([ResidualTrial;2], || {
        let value = |key| crate::preset::tuning_var(key).ok().and_then(|s| s.parse().ok()).unwrap_or_default();
        let base=ResidualTrial {
            ac: value("R108_AC"), intra_ac: value("R108_INTRA"), chroma_ac: value("R108_CHROMA"),
            group: value("R108_COEF_GROUP"), rate: value("R108_RATE"), guard: value("R108_GUARD"),
            staged:false,min_size:0,anchor:false,span:8,max_size:32,targeted:false,zero_plane:0,
        };
        let get = |key:&str, default:i64| crate::preset::tuning_var(key).ok().and_then(|s|s.parse().ok()).unwrap_or(default);
        let anchor = ResidualTrial {
            ac:get("R109_ANCHOR_AC",base.ac),
            intra_ac:get("R109_ANCHOR_INTRA",base.intra_ac),
            group:get("R109_ANCHOR_GROUP",base.group),
            guard:get("R109_ANCHOR_GUARD",base.guard),
            staged:get("R109_ANCHOR_STAGED",0)>0,
            min_size:get("R109_ANCHOR_MIN",0).max(0) as usize,
            anchor:true,
            span:match get("R109_ANCHOR_SPAN",8) {4=>4,16=>16,_=>8},
            max_size:get("R109_ANCHOR_MAX",32).clamp(4,32) as usize,
            targeted:get("R109_ANCHOR_TARGETED",0)>0,
            zero_plane:u8::from(p_zero_limits()[..2].iter().any(|&limit| limit != 0)),
            ..base
        };
        [base,anchor]
    }))[usize::from(anchor)]
}

include!("texture_stats.rs");

#[derive(Clone, Copy)]
struct TileRefStats {
    mu0: f64,
    mu0_sq: f64,
    var0: f64,
    ssim1: f64,
}

struct TextureRefCache<'a, const N: usize> {
    source: &'a [[i32; N]; N],
    original: &'a [[i32; N]; N],
    side: usize,
    n: f64,
    c1: f64,
    c2: f64,
    populated: usize,
    tiles: [std::mem::MaybeUninit<TileRefStats>; 64],
}

impl<'a, const N: usize> TextureRefCache<'a, N> {
    #[inline]
    fn new(source: &'a [[i32; N]; N], original: &'a [[i32; N]; N], span: usize) -> Self {
        let side = N.min(span);
        let n = (side * side) as f64;
        Self {
            source,
            original,
            side,
            n,
            c1: 6.5025 * n.powi(2),
            c2: 58.5225 * n.powi(2),
            populated: 0,
            tiles: [std::mem::MaybeUninit::uninit(); 64],
        }
    }

    fn permits(&mut self, trial: &[[i32; N]; N], guard: i64) -> bool {
        let threshold = guard as f64 / 5000.0;
        let side = self.side;
        let n = self.n;
        let c1 = self.c1;
        let c2 = self.c2;
        let mut sum = 0.0;
        let mut tile_idx = 0usize;
        for by in (0..N).step_by(side) {
            for bx in (0..N).step_by(side) {
                debug_assert!(tile_idx < 64);
                let tile = if tile_idx < self.populated {
                    // SAFETY: all indices `< self.populated` were initialized in prior iterations.
                    unsafe { self.tiles[tile_idx].assume_init() }
                } else {
                    let [s0, s1, v0, v1, c01] = texture_stats_ref(self.source, self.original, [bx, by], side);
                    let mu0 = f64::from(s0);
                    let mu1 = f64::from(s1);
                    let mu0_sq = mu0.powi(2);
                    let var0 = n * f64::from(v0) - mu0_sq;
                    let var1 = n * f64::from(v1) - mu1.powi(2);
                    let covar1 = n * f64::from(c01) - mu0 * mu1;
                    let ssim1 = ((2.0 * mu0 * mu1 + c1) / (mu0_sq + mu1.powi(2) + c1))
                        * ((2.0 * covar1 + c2) / (var0 + var1 + c2));
                    let entry = TileRefStats { mu0, mu0_sq, var0, ssim1 };
                    self.tiles[tile_idx].write(entry);
                    self.populated = tile_idx + 1;
                    entry
                };
                let [s2, v2, c02] = texture_stats_trial(self.source, trial, [bx, by], side);
                let mu2 = f64::from(s2);
                let var2 = n * f64::from(v2) - mu2.powi(2);
                let covar2 = n * f64::from(c02) - tile.mu0 * mu2;
                let ssim2 = ((2.0 * tile.mu0 * mu2 + c1) / (tile.mu0_sq + mu2.powi(2) + c1))
                    * ((2.0 * covar2 + c2) / (tile.var0 + var2 + c2));
                let loss = tile.ssim1 - ssim2;
                if loss > 3.0 * threshold {
                    return false;
                }
                sum += loss;
                tile_idx += 1;
            }
        }
        sum <= threshold * (N * N) as f64 / n
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn texture_permits<const N: usize>(
    source: &[[i32; N]; N],
    original: &[[i32; N]; N],
    trial: &[[i32; N]; N],
    guard: i64,
    span: usize,
) -> bool {
    let threshold = guard as f64 / 5000.0;
    let side = N.min(span);
    let n = (side * side) as f64;
    let c1 = 6.5025 * n.powi(2);
    let c2 = 58.5225 * n.powi(2);
    let mut sum = 0.0;
    for by in (0..N).step_by(side) {
        for bx in (0..N).step_by(side) {
            let [s0, s1, s2, v0, v1, v2, c01, c02] = texture_stats([source, original, trial], [bx, by], side);
            let (sums, squares, cross) = ([s0, s1, s2], [v0, v1, v2], [c01, c02]);
            let mu = sums.map(f64::from);
            let variance = std::array::from_fn::<_,3,_>(|i| n * f64::from(squares[i])-mu[i].powi(2));
            let ssim = |i: usize| {
                let covar = n * f64::from(cross[i-1])-mu[0]*mu[i];
                ((2.0 * mu[0] * mu[i] + c1) / (mu[0].powi(2)+mu[i].powi(2)+c1))
                    * ((2.0*covar+c2)/(variance[0]+variance[i]+c2))
            };
            let loss=ssim(1)-ssim(2);
            if loss > 3.0 * threshold { return false; }
            sum += loss;
        }
    }
    sum <= threshold * (N*N) as f64/n
}

#[cfg(test)]
#[test]
fn cached_texture_permits_matches_uncached() {
    let source: [[i32; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| (y as i32 * 37 + x as i32 * 53 + (x ^ y) as i32 * 11) & 255)
    });
    let original: [[i32; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| (source[y][x] + ((x * 7 + y * 3) as i32 % 9) - 4).clamp(0, 255))
    });
    for span in [4, 8, 16] {
        let mut cache = TextureRefCache::new(&source, &original, span);
        for k in 0..12 {
            let trial: [[i32; 32]; 32] = std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    (original[y][x] + ((x * (k + 3) + y * (k + 5)) as i32 % (2 * k as i32 + 5)) - (k as i32 + 2))
                        .clamp(0, 255)
                })
            });
            for guard in [5, 12, 25, 50, 120] {
                assert_eq!(
                    cache.permits(&trial, guard),
                    texture_permits(&source, &original, &trial, guard, span),
                );
            }
        }
    }
}

fn residual_bits<const N: usize>(matrix: &[[i32; N]; N], baseline: i64, model: i64) -> i64 {
    let mut last = [0; 2];
    let mut groups = 0u64;
    let mut zeros = 0;
    for (y, row) in matrix.iter().enumerate() {
        for (x, &level) in row.iter().enumerate() {
            if level != 0 {
                if x / 4 + y / 4 > last[0] / 4 + last[1] / 4
                    || x / 4 + y / 4 == last[0] / 4 + last[1] / 4 && x + y > last[0] + last[1]
                {
                    last = [x, y];
                }
                groups |= 1u64 << (x / 4 + (N / 4) * (y / 4));
            } else {
                zeros += 1;
            }
        }
    }
    let [x, y] = last;
    let coordinate = |v: usize| (v as i64).min(3) + i64::from(v.max(1).ilog2().saturating_sub(1)) * 2;
    let overhead = coordinate(x) + coordinate(y) + (x / 4 + y / 4) as i64 / 2;
    let group_significance = i64::from(groups.count_ones().saturating_sub(1));
    let count = N * N - zeros;
    let signal_discount = (count as i64 * model) / 16;
    (baseline + (overhead + group_significance) * model / 4 - signal_discount).max(1)
}

fn color_intra_options() -> u8 {
    crate::scoped_once!(u8, ||crate::preset::tuning_var("R108_COLOR_INTRA").ok().and_then(|s|s.parse().ok()).unwrap_or(0))
}


fn bm_features()->u8 {
    crate::scoped_once!(u8, || u8::from(crate::preset::tuning_var_os("R108_BMOTION").is_some())
                    | u8::from(crate::preset::tuning_var_os("R108_BUNI").is_some())<<1)
}


fn compound_sweep_limit() -> u32 {
    crate::scoped_once!(u32, || match crate::preset::tuning_var("R407_B_COMPOUND_SWEEP_LIMIT").as_deref() {
        Ok("off") => u32::MAX,
        Ok(value) => value.parse::<u32>().ok().unwrap_or(0).min(32),
        Err(_) => 0,
    })
}

fn rdoq_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R490_RDOQ_ROLES")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(15)
        & 15)
}

fn min_cu16_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R490_MIN_CU16_ROLES")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(0)
        & 15)
}

#[derive(Clone, Copy)]
struct RskipPolicy {
    edge_threshold: u32,
    cbf_divisor: u8,
    roles: u8,
}

fn rskip_policy(role: u8) -> Option<RskipPolicy> {
    let policy = crate::scoped_once!(Option<RskipPolicy>, || {
        let raw = crate::preset::tuning_var("R491_RSKIP").ok()?;
        let mut fields = raw.split(',');
        let edge_threshold = fields.next()?.parse::<u32>().ok()?;
        let cbf_divisor = fields.next().and_then(|v| v.parse::<u8>().ok()).unwrap_or(1);
        let roles = fields.next().and_then(|v| v.parse::<u8>().ok()).unwrap_or(14) & 14;
        (roles != 0 && (edge_threshold != 0 || cbf_divisor != 0)).then_some(RskipPolicy {
            edge_threshold,
            cbf_divisor,
            roles,
        })
    })?;
    (policy.roles & role != 0).then_some(policy)
}

#[derive(Clone, Copy)]
struct HexMePolicy {
    mode: u8,
    early_thresh: u32,
    compound_thresh: u32,
}

fn hex_me_policy() -> Option<HexMePolicy> {
    crate::scoped_once!(Option<HexMePolicy>, || {
        let raw = crate::preset::tuning_var("R492_HEX_ME").ok()?;
        let mut fields = raw.split(',');
        let mode = fields.next()?.parse::<u8>().ok()?;
        if mode == 0 {
            return None;
        }
        let early_thresh = fields.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(12);
        let compound_thresh = match fields.next() {
            Some("off") => u32::MAX,
            Some(v) => v.parse::<u32>().ok().unwrap_or(16),
            None => 16,
        };
        Some(HexMePolicy { mode, early_thresh, compound_thresh })
    })
}

#[derive(Clone, Copy)]
pub(super) struct WppPolicy {
    pub workers: usize,
    pub roles: u8,
}

pub(super) fn wpp_policy() -> Option<WppPolicy> {
    crate::scoped_once!(Option<WppPolicy>, || {
        let raw = crate::preset::tuning_var("R494_WPP").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        if trimmed.eq_ignore_ascii_case("serial") {
            return Some(WppPolicy { workers: 1, roles: 15 });
        }
        let mut fields = trimmed.split(',');
        let workers = match fields.next() {
            Some("auto") | Some("on") | Some("1") | None => crate::preset::tuning_var("R147_WORKERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
                .clamp(1, 8),
            Some(v) => v.parse::<usize>().ok()?.clamp(1, 8),
        };
        let roles = fields
            .next()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(15)
            & 15;
        Some(WppPolicy { workers, roles })
    })
}

pub(super) fn wpp_enabled() -> bool {
    wpp_policy().is_some()
}

fn compute_still_variance_aq<T: Copy + Into<i32>>(
    planes: &[Plane<'_, T>; 3],
    [padded_w, padded_h]: [usize; 2],
    depth: u8,
    strength_tenths: i16,
    max_range: i8,
) -> (usize, Vec<i8>) {
    let cols = padded_w.div_ceil(16);
    let rows = padded_h.div_ceil(16);
    let shift = 2 * i32::from(depth - 8);
    let mut energies = Vec::with_capacity(cols * rows);
    let mut sum_energy = 0.0f64;

    let sub_var_8x8 = |plane: &Plane<'_, T>, bx: usize, by: usize| -> f64 {
        let mut s = 0i64;
        let mut sq = 0i64;
        for dy in 0..8 {
            for dx in 0..8 {
                let v = i64::from(plane.original(bx + dx, by + dy));
                s += v;
                sq += v * v;
            }
        }
        let var = ((64 * sq - s * s).max(0) >> shift) as f64 / (64.0 * 64.0);
        var
    };
    let sub_var_4x4 = |plane: &Plane<'_, T>, bx: usize, by: usize| -> f64 {
        let mut s = 0i64;
        let mut sq = 0i64;
        for dy in 0..4 {
            for dx in 0..4 {
                let v = i64::from(plane.original(bx + dx, by + dy));
                s += v;
                sq += v * v;
            }
        }
        let var = ((16 * sq - s * s).max(0) >> shift) as f64 / (16.0 * 16.0);
        var
    };

    for by in 0..rows {
        for bx in 0..cols {
            let x0 = bx * 16;
            let y0 = by * 16;
            // Average 8x8 luma sub-block variance (spatial variance AQ) + chroma variance.
            let y_var = 0.25
                * (sub_var_8x8(&planes[0], x0, y0)
                    + sub_var_8x8(&planes[0], x0 + 8, y0)
                    + sub_var_8x8(&planes[0], x0, y0 + 8)
                    + sub_var_8x8(&planes[0], x0 + 8, y0 + 8));
            let cx0 = x0 / 2;
            let cy0 = y0 / 2;
            let cb_var = 0.25
                * (sub_var_4x4(&planes[1], cx0, cy0)
                    + sub_var_4x4(&planes[1], cx0 + 4, cy0)
                    + sub_var_4x4(&planes[1], cx0, cy0 + 4)
                    + sub_var_4x4(&planes[1], cx0 + 4, cy0 + 4));
            let cr_var = 0.25
                * (sub_var_4x4(&planes[2], cx0, cy0)
                    + sub_var_4x4(&planes[2], cx0 + 4, cy0)
                    + sub_var_4x4(&planes[2], cx0, cy0 + 4)
                    + sub_var_4x4(&planes[2], cx0 + 4, cy0 + 4));
            let ac_energy = (y_var + 0.25 * (cb_var + cr_var)).max(1.0);
            let log_e = ac_energy.log2();
            energies.push(log_e);
            sum_energy += log_e;
        }
    }
    let mean_e = if energies.is_empty() {
        0.0
    } else {
        sum_energy / energies.len() as f64
    };
    let strength = f64::from(strength_tenths) / 10.0;
    let limit = i32::from(max_range.max(0));
    let deltas = energies
        .into_iter()
        .map(|e| (strength * (e - mean_e)).round().clamp(-limit as f64, limit as f64) as i8)
        .collect();
    (cols, deltas)
}

fn psy_rd_strength() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R493_PSY_RD")
        .ok()
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(0)
        .clamp(0, 128))
}

#[inline]
fn block_ac_energy_scalar<const N: usize>(block: &[[i32; N]; N]) -> i64 {
    let mut sum = 0i64;
    for row in block {
        for &v in row {
            sum += i64::from(v);
        }
    }
    let shift = (N * N).ilog2();
    let mean = (sum + (1i64 << (shift - 1))) >> shift;
    let mut energy = 0i64;
    for row in block {
        for &v in row {
            energy += (i64::from(v) - mean).abs();
        }
    }
    energy
}

#[inline]
fn block_ac_energy<const N: usize>(block: &[[i32; N]; N]) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N >= 8 && N % 8 == 0 {
        // SAFETY: NEON is enabled on aarch64 and `block` is N*N contiguous i32 samples (N % 8 == 0).
        // Sample values are bounded (8/10-bit pixel domain), so signed 32-bit accumulators cannot overflow.
        unsafe {
            use std::arch::aarch64::*;
            let ptr = block.as_ptr().cast::<i32>();
            let len = N * N;
            let mut sum0 = vdupq_n_s32(0);
            let mut sum1 = vdupq_n_s32(0);
            let mut i = 0usize;
            while i < len {
                sum0 = vaddq_s32(sum0, vld1q_s32(ptr.add(i)));
                sum1 = vaddq_s32(sum1, vld1q_s32(ptr.add(i + 4)));
                i += 8;
            }
            let sum = i64::from(vaddvq_s32(vaddq_s32(sum0, sum1)));
            let shift = (N * N).ilog2();
            let mean = ((sum + (1i64 << (shift - 1))) >> shift) as i32;
            let vmean = vdupq_n_s32(mean);
            let mut e0 = vdupq_n_s32(0);
            let mut e1 = vdupq_n_s32(0);
            let mut i = 0usize;
            while i < len {
                e0 = vaddq_s32(e0, vabdq_s32(vld1q_s32(ptr.add(i)), vmean));
                e1 = vaddq_s32(e1, vabdq_s32(vld1q_s32(ptr.add(i + 4)), vmean));
                i += 8;
            }
            return i64::from(vaddvq_s32(vaddq_s32(e0, e1)));
        }
    }
    block_ac_energy_scalar(block)
}

fn quiet_anchor_search() -> (usize,u8) {
    crate::scoped_once!((usize,u8), || {
        crate::preset::tuning_var("R134_P_QUIET").ok().and_then(|raw| {
            let (side,depth) = raw.split_once(',')?;
            Some((side.parse::<usize>().ok()?.clamp(8,32),depth.parse::<u8>().ok()?.min(2)))
        }).unwrap_or((33,0))
    })
}

fn p_motion_config() -> [i64;5] {
    crate::scoped_once!([i64;5], || {
        ["R108_PM_COUNT","R108_PM_BIAS","R108_PM_RADIUS","R108_PM_METRIC","R108_PM_GUARD"]
            .map(|k|crate::preset::tuning_var(k).ok().and_then(|s|s.parse().ok()).unwrap_or(0))
    })
}

fn bsplit_options()->(usize,i64,i64,i64) {
    crate::scoped_once!((usize,i64,i64,i64), ||{
        let get=|key,default|crate::preset::tuning_var(key).ok().and_then(|s|s.parse().ok()).unwrap_or(default);
        (get("R109_BSPLIT",0).max(0) as usize,get("R109_BSPLIT_MIN",20),
         get("R109_BSPLIT_PENALTY",3),get("R109_BSPLIT_ERR",0))
    })
}

fn bsearch_grid()->usize {
    crate::scoped_once!(usize, ||crate::preset::tuning_var("R109_BSEARCH_GRID").ok()
        .and_then(|s|s.parse::<usize>().ok()).unwrap_or(4).clamp(4,8))
}
fn bsearch_options()->(i16,usize,i64,u32){
    crate::scoped_once!((i16,usize,i64,u32), ||{
        let get=|key,default|crate::preset::tuning_var(key).ok().and_then(|s|s.parse::<i64>().ok()).unwrap_or(default);
        (get("R109_BSEARCH",0).clamp(0,64) as i16,get("R109_BSEARCH_COUNT",2).clamp(1,3) as usize,
         get("R109_BSEARCH_COST",3).max(0),get("R109_BSEARCH_ERR",7).clamp(0,50) as u32)
    })
}

fn bsearch_metric()->[i64;2] {
    crate::scoped_once!([i64;2], ||["R109_BSEARCH_METRIC","R109_BSEARCH_GUARD"].map(|key|
        crate::preset::tuning_var(key).ok().and_then(|s|s.parse::<i64>().ok()).unwrap_or(0).clamp(0,50)))
}

pub(super) fn satd4_local(rows:[[i32;4];4])->u32 {
    let walsh=|[a,b,c,d]:[i32;4]| {
        [a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d]
    };
    let rows=rows.map(walsh);
    let score=(0..4).map(|j|walsh(rows.map(|r|r[j])).into_iter()
        .map(i32::unsigned_abs).sum::<u32>()).sum::<u32>();
    (score+1)/2
}

fn wide_model()->bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R112_DENSE").is_some())
}

fn b_extra()->bool {
    crate::scoped_once!(bool, ||crate::preset::tuning_var_os("R112_B_EXTRA").is_some())
}

#[derive(Clone, Copy, Default)]
struct BRegionSeed([Vector;6]);

impl BRegionSeed {
    fn at(self,x:usize,y:usize,width:usize,height:usize)->Vector {
        self.0[(y*2/height).min(1)*3+(x*3/width).min(2)]
    }
}

fn b_region_seed<T: Copy+Into<i32>>(source:&[T],[width,height]:[usize;2],reference:&[u8],stride:usize)->BRegionSeed {
    const M:usize=12;
    const STEP:usize=24;
    if width < 6*M || height < 4*M {
        return BRegionSeed::default();
    }
    let smooth=|x:usize,y:usize| {
        (source[y*width+x].into()+source[y*width+x+1].into()
            +source[(y+1)*width+x].into()+source[(y+1)*width+x+1].into()+2)>>2
    };
    BRegionSeed(std::array::from_fn(|zone| {
        let region_x=zone%3;
        let region_y=zone/3;
        let left=(width*region_x/3).max(M);
        let right=(width*(region_x+1)/3).min(width-M);
        let top=(height*region_y/2).max(M);
        let bottom=(height*(region_y+1)/2).min(height-M);
        let mut points=Vec::new();
        for y in (top..bottom).step_by(STEP) {
            for x in (left..right).step_by(STEP) {
                points.push((x,y,smooth(x,y)));
            }
        }
        let score=|dx:i16,dy:i16,cutoff:u32| {
            let mut sad=0;
            for &(x,y,value) in &points {
                let x=x.wrapping_add_signed(dx as isize);
                let y=y.wrapping_add_signed(dy as isize);
                let i=y*stride+x;
                let actual=(i32::from(reference[i])+i32::from(reference[i+1])
                    +i32::from(reference[i+stride])+i32::from(reference[i+stride+1])+2)>>2;
                sad+=value.abs_diff(actual);
                if sad>=cutoff {return None;}
            }
            Some(sad)
        };
        let co=score(0,0,u32::MAX).unwrap();
        let mut best=(0i16,0i16,co);
        let test=|x,y,best:&mut (i16,i16,u32)| {
            if let Some(sad)=score(x,y,best.2) {
                *best=(x,y,sad);
            }
        };
        for y in [-8,-4,0,4,8] {
            for x in [-8,-4,0,4,8] {
                test(x,y,&mut best);
            }
        }
        for step in [2,1] {
            let (x,y,_)=best;
            for dy in [-step,0,step] {
                for dx in [-step,0,step] {
                    test((x+dx).clamp(-8,8),(y+dy).clamp(-8,8),&mut best);
                }
            }
        }
        let (x,y,score)=best;
        if score*8 < co*7 {Vector{x:4*x,y:4*y}} else {Vector::ZERO}
    }))
}

#[inline]
fn b_sample_lists(references: [&Reference; 2], vectors: [Vector; 2], lists: u8, weight: i32) -> (u8, i32) {
    if cfg!(r270_in_place_b_blend) && lists == 3 && vectors[0] == vectors[1]
        && std::ptr::eq(references[0], references[1])
    {
        // The two weights sum to sixteen. Equal inputs use one sample
        // with weight eight and the matching single-list rounding.
        (1, 8)
    } else {
        (lists, weight)
    }
}

#[inline]
fn predict_b_references<const N: usize>(
    filters: [Interpolation; 2], references: [&Reference; 2], component: usize, stride: usize, lists: u8, weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_references_into(filters, references, component, stride, lists, weight, &mut out);
    // SAFETY: predict_b_references_into initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
fn predict_b_references_into<const N: usize>(
    filters: [Interpolation; 2], references: [&Reference; 2], component: usize, stride: usize, lists: u8, weight: i32,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    let planes = references.map(|r| r.planes[component].as_slice());
    #[cfg(r326_luma_cache)]
    if component == 0 {
        let cached: [_; 2] = std::array::from_fn(|i| {
            if lists & (1 << i) == 0 { return None; }
            references[i].horizontal_luma.as_ref()?.get(filters[i], planes[i], stride, false)
        });
        if cached.iter().any(Option::is_some) {
            predict_b_samples_write(|i, dst| {
                if let Some(horizontal) = cached[i] {
                    dst.write(filters[i].predict_cached_luma(horizontal, stride));
                } else {
                    filters[i].predict_internal_into(planes[i], stride, dst);
                }
            }, lists, weight, out);
            return;
        }
    }
    predict_b_block_into(filters, planes, stride, lists, weight, out);
}

#[inline]
fn predict_b_block<const N: usize>(
    filters: [Interpolation; 2], planes: [&[u8]; 2], stride: usize, lists: u8, weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_block_into(filters, planes, stride, lists, weight, &mut out);
    // SAFETY: predict_b_block_into initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
fn predict_b_block_into<const N: usize>(
    filters: [Interpolation; 2], planes: [&[u8]; 2], stride: usize, lists: u8, weight: i32,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    #[cfg(r320_integer_prediction)]
    {
        let origin = |i: usize| filters[i].integer_origin().map(|[x, y]| y * stride + x);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if N >= 8 && N.is_multiple_of(8) {
            use std::arch::aarch64::*;
            match lists {
                1 | 2 => {
                    let list = usize::from(lists == 2);
                    if let Some(start) = origin(list) {
                        let gain = if list == 0 { weight } else { 16 - weight };
                        assert!(start + (N - 1) * stride + N <= planes[list].len());
                        let dst = out.as_mut_ptr().cast::<[i32; N]>();
                        let src_base = planes[list].as_ptr();
                        unsafe {
                            let zero = vdupq_n_s32(0);
                            let max255 = vdupq_n_s32(255);
                            let round = vdupq_n_s32(4);
                            for y in 0..N {
                                let srow = src_base.add(start + y * stride);
                                let drow = (*dst.add(y)).as_mut_ptr();
                                for x in (0..N).step_by(8) {
                                    let w16 = vmovl_u8(vld1_u8(srow.add(x)));
                                    let mut lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16)));
                                    let mut hi = vreinterpretq_s32_u32(vmovl_high_u16(w16));
                                    if gain != 8 {
                                        lo = vminq_s32(vmaxq_s32(vshrq_n_s32::<3>(vaddq_s32(vmulq_n_s32(lo, gain), round)), zero), max255);
                                        hi = vminq_s32(vmaxq_s32(vshrq_n_s32::<3>(vaddq_s32(vmulq_n_s32(hi, gain), round)), zero), max255);
                                    }
                                    vst1q_s32(drow.add(x), lo);
                                    vst1q_s32(drow.add(x + 4), hi);
                                }
                            }
                            return;
                        }
                    }
                }
                _ if let (Some(left), Some(right)) = (origin(0), origin(1)) => {
                    assert!(left + (N - 1) * stride + N <= planes[0].len());
                    assert!(right + (N - 1) * stride + N <= planes[1].len());
                    let other_gain = 16 - weight;
                    let dst = out.as_mut_ptr().cast::<[i32; N]>();
                    let p0 = planes[0].as_ptr();
                    let p1 = planes[1].as_ptr();
                    unsafe {
                        let zero = vdupq_n_s32(0);
                        let max255 = vdupq_n_s32(255);
                        let round = vdupq_n_s32(8);
                        for y in 0..N {
                            let r0 = p0.add(left + y * stride);
                            let r1 = p1.add(right + y * stride);
                            let drow = (*dst.add(y)).as_mut_ptr();
                            for x in (0..N).step_by(8) {
                                let a16 = vmovl_u8(vld1_u8(r0.add(x)));
                                let b16 = vmovl_u8(vld1_u8(r1.add(x)));
                                if weight == 8 {
                                    let avg = vrhaddq_u16(a16, b16);
                                    vst1q_s32(drow.add(x), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(avg))));
                                    vst1q_s32(drow.add(x + 4), vreinterpretq_s32_u32(vmovl_high_u16(avg)));
                                } else {
                                    let alo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a16)));
                                    let ahi = vreinterpretq_s32_u32(vmovl_high_u16(a16));
                                    let blo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16)));
                                    let bhi = vreinterpretq_s32_u32(vmovl_high_u16(b16));
                                    let lo = vminq_s32(vmaxq_s32(vshrq_n_s32::<4>(vaddq_s32(vmlaq_n_s32(vmulq_n_s32(alo, weight), blo, other_gain), round)), zero), max255);
                                    let hi = vminq_s32(vmaxq_s32(vshrq_n_s32::<4>(vaddq_s32(vmlaq_n_s32(vmulq_n_s32(ahi, weight), bhi, other_gain), round)), zero), max255);
                                    vst1q_s32(drow.add(x), lo);
                                    vst1q_s32(drow.add(x + 4), hi);
                                }
                            }
                        }
                        return;
                    }
                }
                _ => {}
            }
        }
        let row = |i: usize, start: usize, y: usize| -> &[u8; N] {
            let at = start + y * stride;
            planes[i][at..at + N].try_into().unwrap()
        };
        match lists {
            1 | 2 => {
                let list = usize::from(lists == 2);
                if let Some(start) = origin(list) {
                    let gain = if list == 0 { weight } else { 16 - weight };
                    if gain == 8 {
                        out.write(std::array::from_fn(|y| row(list, start, y).map(i32::from)));
                    } else {
                        out.write(std::array::from_fn(|y| row(list, start, y).map(|sample| {
                            ((gain * i32::from(sample) + 4) >> 3).clamp(0, 255)
                        })));
                    }
                    return;
                }
            }
            _ if let (Some(left), Some(right)) = (origin(0), origin(1)) => {
                // Both identity filters produce sample × 64. Fold that
                // factor into the final shift so each reference is read once.
                let other_gain = 16 - weight;
                out.write(std::array::from_fn(|y| {
                    let a = row(0, left, y);
                    let b = row(1, right, y);
                    std::array::from_fn(|x| {
                        ((weight * i32::from(a[x]) + other_gain * i32::from(b[x]) + 8) >> 4).clamp(0, 255)
                    })
                }));
                return;
            }
            _ => {}
        }
    }
    predict_b_samples_write(
        |i, dst| filters[i].predict_internal_into(planes[i], stride, dst),
        lists,
        weight,
        out,
    );
}

#[cfg(all(test, r320_integer_prediction))]
#[test]
fn direct_b_prediction_matches_the_interpolation_path() {
    const DIMENSIONS: [usize; 2] = [48, 48];
    let stride = DIMENSIONS[0];
    let left: Vec<_> = (0..DIMENSIONS.iter().product::<usize>()).map(|n| (n * 29) as u8).collect();
    let right: Vec<_> = (0..left.len()).map(|n| (n * 91 + 38) as u8).collect();
    fn check<const N: usize>(planes: [&[u8]; 2], stride: usize) {
        for chroma in [false, true] {
            for vector in [Vector::ZERO, Vector { x: 8, y: -8 }, Vector { x: 1, y: -3 }] {
                let filters = [vector, Vector { x: -8, y: 8 }]
                    .map(|v| Interpolation::new([5, 5], N, DIMENSIONS, v, chroma).unwrap());
                for lists in 1..=3 {
                    for weight in 0..=16 {
                        let ordinary = predict_b_samples(
                            |i| filters[i].predict_internal(planes[i], stride), lists, weight,
                        );
                        assert_eq!(predict_b_block::<N>(filters, planes, stride, lists, weight), ordinary);
                    }
                }
            }
        }
    }
    check::<4>([&left, &right], stride);
    check::<8>([&left, &right], stride);
    check::<16>([&left, &right], stride);
    check::<32>([&left, &right], stride);
}

fn predict_b_samples<const N: usize>(
    interpolate: impl Fn(usize) -> [[i32; N]; N],
    lists: u8,
    weight: i32,
) -> [[i32; N]; N] {
    predict_b_samples_into(|i, dst| { dst.write(interpolate(i)); }, lists, weight)
}

#[inline]
fn predict_b_samples_into<const N: usize>(
    interpolate: impl Fn(usize, &mut std::mem::MaybeUninit<[[i32; N]; N]>),
    lists: u8,
    weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_samples_write(interpolate, lists, weight, &mut out);
    // SAFETY: predict_b_samples_write initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
fn predict_b_samples_write<const N: usize>(
    interpolate: impl Fn(usize, &mut std::mem::MaybeUninit<[[i32; N]; N]>),
    lists: u8,
    weight: i32,
    out_buf: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        match lists {
            1 => interpolate(0, out_buf),
            2 => interpolate(1, out_buf),
            _ => interpolate(0, out_buf),
        }
        let ptr = out_buf.as_mut_ptr().cast::<i32>();
        let len = N * N;
        // SAFETY: interpolate initialized all N*N elements of out_buf in place.
        unsafe {
            let zero = vdupq_n_s32(0);
            let max255 = vdupq_n_s32(255);
            match lists {
                1 | 2 => {
                    let gain = if lists == 1 { weight } else { 16 - weight };
                    if gain == 8 {
                        let round = vdupq_n_s32(32);
                        for i in (0..len).step_by(4) {
                            let v = vld1q_s32(ptr.add(i));
                            let s = vshrq_n_s32::<6>(vaddq_s32(v, round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    } else {
                        let round = vdupq_n_s32(256);
                        for i in (0..len).step_by(4) {
                            let v = vld1q_s32(ptr.add(i));
                            let s = vshrq_n_s32::<9>(vaddq_s32(vmulq_n_s32(v, gain), round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    }
                }
                _ => {
                    let mut future_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
                    interpolate(1, &mut future_buf);
                    let fptr = future_buf.as_ptr().cast::<i32>();
                    if weight == 8 {
                        let round = vdupq_n_s32(64);
                        for i in (0..len).step_by(4) {
                            let a = vld1q_s32(ptr.add(i));
                            let b = vld1q_s32(fptr.add(i));
                            let s = vshrq_n_s32::<7>(vaddq_s32(vaddq_s32(a, b), round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    } else {
                        let w0 = weight;
                        let w1 = 16 - weight;
                        let round = vdupq_n_s32(512);
                        for i in (0..len).step_by(4) {
                            let a = vld1q_s32(ptr.add(i));
                            let b = vld1q_s32(fptr.add(i));
                            let sum = vaddq_s32(vmlaq_n_s32(vmulq_n_s32(a, w0), b, w1), round);
                            let s = vshrq_n_s32::<10>(sum);
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    }
                }
            }
        }
        return;
    }
    let fetch = |i| {
        let mut buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        interpolate(i, &mut buf);
        unsafe { buf.assume_init() }
    };
    if cfg!(r270_in_place_b_blend) && lists == 3 && weight == 8 {
        let mut past = fetch(0);
        let future = fetch(1);
        for (left, &right) in past.iter_mut().flatten().zip(future.iter().flatten()) {
            *left = ((*left + right + 64) >> 7).clamp(0, 255);
        }
        out_buf.write(past);
        return;
    }
    out_buf.write(match lists {
        1 => fetch(0).map(|row| row.map(|sample| ((weight * sample + 256) >> 9).clamp(0, 255))),
        2 => fetch(1).map(|row| {
            row.map(|sample| (((16 - weight) * sample + 256) >> 9).clamp(0, 255))
        }),
        _ => {
            let past = fetch(0);
            let future = fetch(1);
            std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    ((weight * past[y][x] + (16 - weight) * future[y][x] + 512) >> 10).clamp(0, 255)
                })
            })
        }
    });
}

#[test]
fn equal_b_weights_preserve_signed_rounding_and_sample_clamps() {
    for bias in (-4096..=20480).step_by(63) {
        let a = std::array::from_fn::<_, 4, _>(|y| std::array::from_fn(|x| bias + 67 * y as i32 - 114 * x as i32));
        let b = std::array::from_fn::<_, 4, _>(|y| std::array::from_fn(|x| 16000 - bias + 517 * x as i32 + 11 * y as i32));
        let expected = std::array::from_fn(|y| std::array::from_fn(|x| {
            ((8 * a[y][x] + 8 * b[y][x] + 512) >> 10).clamp(0, 255)
        }));
        assert_eq!(predict_b_samples(|i| if i == 0 { a } else { b }, 3, 8), expected);
        let single = predict_b_samples(|_| a, 1, 8);
        for weight in 0..=16 {
            assert_eq!(predict_b_samples(|_| a, 3, weight), single);
        }
    }
}

include!("same_motion_skip.rs");
#[cfg(r386_merge_rate)]
include!("merge_rate_fit.rs");
include!("b_rectangle.rs");
include!("quantization_groups.rs");
include!("p_transform_choice.rs");
include!("p_quantizer.rs");
include!("anchor_intra_fit.rs");
include!("anchor_mode_comparison.rs");
include!("anchor_guard.rs");
include!("anchor_inter_admission.rs");
include!("anchor_transform.rs");
include!("intra_residual.rs");
include!("intra_chroma_fit.rs");
#[cfg(r365_intra_trials)]
include!("intra_trials.rs");
include!("residual_omission.rs");
include!("split_recheck.rs");
include!("omission_reuse_map.rs");
include!("inter_partition.rs");
include!("key_shape.rs");
include!("anchor_motion_oracle.rs");
include!("inter_requantization.rs");
include!("inter_level_refit.rs");
include!("reference_levels.rs");
include!("inter_quality_budget.rs");
#[cfg(r348_qp_observation)]
include!("qp_observation.rs");
include!("inter_transform_refit.rs");
#[cfg(r307_small_luma)]
include!("small_luma_split.rs");
#[cfg(r357_compound_refit)]
include!("compound_refit.rs");
include!("zero_residual.rs");
include!("reference_bank.rs");
include!("projected_luma.rs");
include!("late_sao.rs");
include!("two_references.rs");
include!("local_mean_error.rs");
include!("p_motion_refinement.rs");
include!("secondary_b.rs");
include!("shared_anchor_search.rs");
include!("b_motion_audit.rs");
include!("b_gradient_motion.rs");
include!("b_temporal_seed.rs");
include!("flow_finalists.rs");
include!("local_exact_motion.rs");
include!("merge_zero_refit.rs");
include!("skip_distortion.rs");
include!("past_merge.rs");
include!("short_chroma.rs");
include!("b_exact.rs");
#[cfg(r331_motion_reuse)]
include!("b_merge_reuse.rs");
#[cfg(r345_b_skip_pool)]
include!("b_skip_pool.rs");
#[cfg(r346_b_merge_dc)]
include!("b_merge_dc.rs");
#[cfg(r323_b_local_mean)]
include!("b_local_mean.rs");
include!("anchor_motion_refine.rs");
include!("anchor_motion_pair.rs");
include!("tree_rate.rs");
include!("inter_coalesce.rs");
include!("chroma_residual_rdo.rs");
#[cfg(r368_late_intra_luma)]
include!("late_intra_luma16.rs");
include!("intra_chroma_refit.rs");
include!("chroma_direction_refit.rs");
#[cfg(r288_key_chroma)]
include!("key_chroma_refit.rs");
include!("b_coarse_motion.rs");
include!("b_grid.rs");
include!("b_retry.rs");
include!("leaf_preview.rs");
include!("encode_phase.rs");
include!("residual_rate.rs");
include!("live_residual_rate.rs");
include!("rate_cache.rs");
include!("finalist_ceiling.rs");
#[cfg(r328_split_planes)]
include!("split_b_planes.rs");
include!("finalist_shortlist.rs");
include!("short_residual_rate.rs");
include!("coding_tree64.rs");
include!("loop_filter_refit.rs");
include!("p_plan_replay.rs");
include!("p_motion_hints.rs");
include!("subtransform_omission.rs");
#[cfg(r371_parent_modes)]
include!("parent_mode_search.rs");
include!("intra_transform_rate.rs");
#[cfg(r370_parent_intra)]
include!("parent_intra_refit.rs");
#[cfg(r287_intra_luma)]
include!("intra_luma_tree.rs");

#[inline(always)]
fn deduplicate_b_finalists() -> bool {
    crate::preset::hot_tuning().dedup_b_finalists()
}

#[derive(Clone)]
struct BPreviewMotion {
    b_seed: [BRegionSeed; 2],
    b_coarse: Option<CoarseBField>,
}

#[cfg(r388_bands)]
enum PreviewMotionTask {
    Coarse(CoarseBField),
    Seed(BRegionSeed),
}

impl BPreviewMotion {
    fn estimate<T: Copy + Into<i32> + Sync>(
        source: &[T], visible: [usize; 2], bi: Option<[&Reference; 2]>, stride: usize,
        coarse_source: Option<&[u8]>, role: u8,
    ) -> Self {
        let Some(refs) = bi.filter(|refs| refs.iter().all(|reference| reference.is_complete())) else {
            return Self { b_seed: Default::default(), b_coarse: None };
        };
        let want_seed = b_extra();
        let coarse_settings = b_coarse_search();
        #[cfg(r388_bands)]
        if want_seed {
            let workers = max_band_workers();
            if workers > 1 {
                let use_source_motion = source_motion_roles() & role != 0;
                let distant = distant_b_seeds(role);
                if let Some(settings) = coarse_settings {
                    let mut out = band_pool::run_lpt(3, &[200, 100, 100], workers, &|idx| match idx {
                        0 => PreviewMotionTask::Coarse(CoarseBField::build(
                            source, visible, refs.map(Some), stride, settings,
                            coarse_source, use_source_motion, distant,
                        )),
                        1 => PreviewMotionTask::Seed(b_region_seed(source, visible, refs[0].luma(), stride)),
                        _ => PreviewMotionTask::Seed(b_region_seed(source, visible, refs[1].luma(), stride)),
                    }).into_iter();
                    let Some(PreviewMotionTask::Coarse(coarse)) = out.next() else { unreachable!() };
                    let Some(PreviewMotionTask::Seed(s0)) = out.next() else { unreachable!() };
                    let Some(PreviewMotionTask::Seed(s1)) = out.next() else { unreachable!() };
                    return Self { b_seed: [s0, s1], b_coarse: Some(coarse) };
                }
                let mut out = band_pool::run_lpt(2, &[100, 100], workers, &|idx| {
                    b_region_seed(source, visible, refs[idx].luma(), stride)
                }).into_iter();
                let s0 = out.next().unwrap();
                let s1 = out.next().unwrap();
                return Self { b_seed: [s0, s1], b_coarse: None };
            }
        }
        let b_seed = if want_seed {
            refs.map(|reference| b_region_seed(source, visible, reference.luma(), stride))
        } else {
            Default::default()
        };
        let b_coarse = coarse_settings.map(|settings| {
            CoarseBField::build(source, visible, refs.map(Some), stride, settings,
                coarse_source, source_motion_roles() & role != 0, distant_b_seeds(role))
        });
        Self { b_seed, b_coarse }
    }
}

fn reuse_b_preview_motion() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R127_PREVIEW_SEEDS").as_deref() == Ok("1"))
}

fn b_cu_split_rate(side: usize, temporal: Option<&TemporalUnit>) -> i64 {
    let [root, child, mask] = crate::scoped_once!([i64; 3], || {
        let raw = crate::preset::tuning_var("R128_B_CU_RATE").unwrap_or_default();
        let mut fields = raw.split(',');
        let root = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(3).clamp(3, 48);
        let child = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(root).clamp(3, 48);
        let mask = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(0) & 3;
        [root, child, mask]
    });
    let eligible = mask == 0 || temporal.is_some_and(|unit| {
        (mask & 1 == 0 || unit.blocks[0].coded() || unit.partition.is_some()
            || unit.transform.as_ref().is_some_and(|tree| tree.coded(0)))
            && (mask & 2 == 0 || unit.lists == 3)
    });
    if !eligible { 3 } else if side == CTU { root } else { child }
}

#[derive(Clone, Copy)]
struct PChildSplit {
    root: i64,
    child: i64,
    local: i32,
}

fn p_child_split() -> Option<PChildSplit> {
    crate::scoped_once!(Option<PChildSplit>, || {
        let value = crate::preset::tuning_var("R135_P_CHILD_SPLIT").ok()?;
        let mut fields = value.split(',');
        Some(PChildSplit {
            root: fields.next()?.parse::<i64>().ok()?.clamp(3, 48),
            child: fields.next()?.parse::<i64>().ok()?.clamp(3, 48),
            local: fields.next()?.parse::<i32>().ok()?.clamp(0, 1000),
        })
    })
}

fn p_root_split_rate() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R129_P_CU_RATE").ok()
        .and_then(|n| n.parse::<i64>().ok()).unwrap_or(3).clamp(3, 12))
}

fn b_child_search_radius() -> i16 {
    crate::scoped_once!(i16, || crate::preset::tuning_var("R128_B_CHILD_PROBE").ok()
        .and_then(|n| n.parse::<i16>().ok()).unwrap_or(0).clamp(0, 64))
}

#[derive(Clone, Copy)]
struct BTiledQuantization {
    variance: i64,
    step: u8,
    tiles: u8,
}

fn b_tiled_quantization(role: u8) -> Option<BTiledQuantization> {
    let (policy, roles) = (crate::scoped_once!(Option<(BTiledQuantization, u8)>, || {
        let raw = crate::preset::tuning_var("R128_B_TILE_AQ").ok()?;
        let mut fields = raw.split(',');
        let variance = fields.next()?.parse::<i64>().ok()?.clamp(1, 16384);
        let step = fields.next()?.parse::<u8>().ok()?.min(3);
        let tiles = fields.next()?.parse::<u8>().ok()?.clamp(1, 4);
        let roles = fields.next()?.parse::<u8>().ok()? & 12;
        Some((BTiledQuantization { variance, step, tiles }, roles))
    }))?;
    (roles & role != 0).then_some(policy)
}

#[derive(Clone, Copy)]
struct BActivityRelease {
    activity: u32,
    prediction_mse: u32,
    steps: u8,
}

#[derive(Clone, Copy)]
struct BContrastQuantization {
    variance: i64,
    step: u8,
    rate_percent: i64,
}

fn b_contrast_quantization(role: u8) -> Option<BContrastQuantization> {
    let (settings, roles) = (crate::scoped_once!(Option<(BContrastQuantization, u8)>, || {
        let raw = crate::preset::tuning_var("R127_B_CONTRAST").ok()?;
        let mut fields = raw.split(',');
        let variance = fields.next()?.parse::<i64>().ok()?.clamp(1, 16384);
        let step = fields.next()?.parse::<u8>().ok()?.min(3);
        let rate_percent = fields.next()?.parse::<i64>().ok()?.clamp(50, 300);
        let roles = fields.next()?.parse::<u8>().ok()? & 12;
        Some((BContrastQuantization { variance, step, rate_percent }, roles))
    }))?;
    (roles & role != 0).then_some(settings)
}

fn b_activity_release(role: u8) -> Option<BActivityRelease> {
    let (setting, roles) = (crate::scoped_once!(Option<(BActivityRelease, u8)>, || {
        let settings = crate::preset::tuning_var("R120_B_AQ").ok()?;
        let mut fields = settings.split(',');
        Some((BActivityRelease {
            activity: fields.next()?.parse::<u32>().ok()?.min(383),
            prediction_mse: fields.next()?.parse::<u32>().ok()?.min(1000),
            steps: fields.next()?.parse::<u8>().ok()?.min(2),
        }, fields.next()?.parse::<u8>().ok()?))
    }))?;
    (roles & role & 12 != 0).then_some(setting)
}

fn anchor_activity_release(span: u32) -> Option<BActivityRelease> {
    let (setting, maximum_span) = (crate::scoped_once!(Option<(BActivityRelease, u32)>, || {
        let value = crate::preset::tuning_var("R169_ANCHOR_RELEASE").ok()?;
        let mut fields = value.split(',');
        Some((BActivityRelease {
            activity: fields.next()?.parse::<u32>().ok()?.min(383),
            prediction_mse: fields.next()?.parse::<u32>().ok()?.clamp(1, 1000),
            steps: fields.next()?.parse::<u8>().ok()?.clamp(1, 2),
        }, fields.next()?.parse::<u32>().ok()?.clamp(1, 32)))
    }))?;
    (1..=maximum_span).contains(&span).then_some(setting)
}

fn compound_anchor_refit(span: u8) -> u8 {
    let policy = (&crate::scoped_once!(Option<(u8, std::ops::RangeInclusive<u8>)>, || {
        let value = crate::preset::tuning_var("R169_COMPOUND_REFIT").ok()?;
        let mut fields = value.split(',');
        let tools = fields.next()?.parse::<u8>().ok()? & 15;
        let minimum = fields.next().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).clamp(1, 32);
        let maximum = fields.next().and_then(|s| s.parse::<u8>().ok()).unwrap_or(32).clamp(minimum, 32);
        Some((tools, minimum..=maximum))
    }));
    policy.as_ref().filter(|(_, spans)| spans.contains(&span)).map_or(0, |(tools, _)| *tools)
}

fn anchor_picture_rate(poc: u8) -> Option<i64> {
    crate::scoped_once_with!(
        Option<[i64; 256]>,
        || {
            let raw = crate::preset::tuning_var("R316_ANCHOR_RD").ok()?;
            let mut rates = [0; 256];
            for entry in raw.split(',') {
                let (position, rate) = entry.split_once(':').expect("anchor picture and rate");
                let position: u8 = position.parse().expect("anchor picture number");
                let rate: i64 = rate.parse().expect("anchor rate percentage");
                assert!((2..=300).contains(&rate) && rates[usize::from(position)] == 0);
                rates[usize::from(position)] = rate;
            }
            Some(rates)
        },
        |rates| {
            let rate = rates.as_ref()?[usize::from(poc)];
            (rate != 0).then_some(rate)
        }
    )
}

#[cfg(r329_anchor_qp_floor)]
fn initial_anchor_qp_floor(poc: u8) -> u8 {
    crate::scoped_once_with!(
        [u8; 256],
        || {
            let mut floors = [0; 256];
            if let Ok(settings) = crate::preset::tuning_var("R329_ANCHOR_QP_FLOOR") {
                for setting in settings.split(',') {
                    let (picture, qp) = setting.split_once(':').expect("anchor picture and initial QP floor");
                    let picture = usize::from(picture.parse::<u8>().expect("anchor picture number"));
                    let qp = qp.parse::<u8>().expect("anchor QP");
                    assert!(picture != 0 && (1..=51).contains(&qp) && floors[picture] == 0);
                    floors[picture] = qp;
                }
            }
            floors
        },
        |floors| floors[usize::from(poc)]
    )
}

#[cfg(r329_anchor_qp_floor)]
fn initial_anchor_qp_tiles(visible: [usize; 2]) -> Option<&'static OmissionReuseMap> {
    static MAP: OnceLock<Option<OmissionReuseMap>> = OnceLock::new();
    let map = MAP.get_or_init(|| OmissionReuseMap::read("R329_ANCHOR_QP_TILES", visible, false, false)).as_ref()?;
    assert_eq!(map.visible, visible, "initial anchor QP tile map dimensions");
    Some(map)
}

fn anchor_rate_override(span: u32) -> Option<i64> {
    let (percent, maximum_span) = (crate::scoped_once!(Option<(i64, u32)>, || {
        let value = crate::preset::tuning_var("R169_ANCHOR_RATE").ok()?;
        let (percent, maximum_span) = value.split_once(',')?;
        Some((percent.parse::<i64>().ok()?.clamp(2, 300),
            maximum_span.parse::<u32>().ok()?.clamp(1, 32)))
    }))?;
    (1..=maximum_span).contains(&span).then_some(percent)
}

fn sao_merge_settings(role: u8) -> Option<i64> {
    let value = (&crate::scoped_once!(Option<(u8, i64)>, || {
        let raw = crate::preset::tuning_var("R132_SAO_MERGE").ok()?;
        let (roles, loss) = raw.split_once(',')?;
        Some((roles.parse::<u8>().ok()? & 15, loss.parse::<i64>().ok()?.clamp(0, 256)))
    }));
    value.filter(|(roles, _)| roles & role != 0).map(|(_, loss)| loss)
}

fn b_sao_penalty(role: u8) -> i64 {
    let value = (&crate::scoped_once!(Option<(i64, u8)>, || {
        let raw = crate::preset::tuning_var("R132_B_SAO_PENALTY").ok()?;
        let (percent, roles) = raw.split_once(',')?;
        Some((percent.parse::<i64>().ok()?.clamp(0, 1600), roles.parse::<u8>().ok()? & 12))
    }));
    value.filter(|(_, roles)| roles & role != 0).map_or(100, |(percent, _)| percent)
}

fn b_sao_rate(role: u8) -> i64 {
    let control = (&crate::scoped_once!(Option<(i64, u8)>, || {
        let raw = crate::preset::tuning_var("R120_B_SAO").ok()?;
        let (factor, mask) = raw.split_once(',')?;
        Some((factor.parse::<i64>().ok()?.clamp(1, 32), mask.parse::<u8>().ok()?))
    }));
    control.filter(|(_, mask)| mask & role & 12 != 0).map_or(1, |(factor, _)| factor)
}

fn uniform_video_qp() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R118_FLAT_QP").as_deref() == Ok("1"))
}

fn texture_qp_setting(role: u8) -> Option<(u32, u8)> {
    let (minimum, delta, roles) = (crate::scoped_once!(Option<(u32, u8, u8)>, || {
        let input = crate::preset::tuning_var("R118_AQ_DETAIL").ok()?;
        let mut fields = input.split(',');
        let minimum = fields.next()?.parse::<u32>().ok()?.clamp(3, 31);
        let delta = fields.next()?.parse::<u8>().ok()?.min(6);
        let roles = fields.next().map_or(Some(15), |value| value.parse::<u8>().ok())?;
        Some((minimum, delta, roles))
    }))?;
    (roles & role != 0).then_some((minimum, delta))
}

fn rd_weight_percent(role: u8) -> Option<i64> {
    let per_role = crate::scoped_once!(Option<[i64; 4]>, || {
        let value = crate::preset::tuning_var("R496_ROLE_RD_WEIGHT").ok()?;
        let mut fields = value.split(',');
        let idr = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let anchor = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let retained = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let leaf = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        Some([idr, anchor, retained, leaf])
    });
    if let Some(weights) = per_role {
        return match role {
            1 => Some(weights[0]),
            2 => Some(weights[1]),
            4 => Some(weights[2]),
            8 => Some(weights[3]),
            _ => None,
        };
    }
    let (rate, roles) = (crate::scoped_once!(Option<(i64, u8)>, || {
        let value = crate::preset::tuning_var("R124_RD_WEIGHT").ok()?;
        let (rate, roles) = value.split_once(',')?;
        Some((rate.parse::<i64>().ok()?.clamp(2, 300), roles.parse::<u8>().ok()? & 15))
    }))?;
    (roles & role != 0).then_some(rate)
}

fn inter_rate_scale() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R118_INTER_RATE").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(100).clamp(50, 300))
}

fn b_deblock_active() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_DEBLOCK").as_deref() == Ok("1"))
}

fn b_low_activity_delta() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R117_B_AQ_LOW").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(2).min(4))
}

fn b_leaf_activity_delta() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R119_B_LEAF_AQ_LOW").ok().and_then(|v| v.parse::<u8>().ok())
        .unwrap_or_else(b_low_activity_delta).min(4))
}

fn b_inter_only() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_INTER_ONLY").as_deref() == Ok("1"))
}

#[inline(always)]
fn residual_suffix_strength() -> i64 {
    crate::preset::hot_tuning().residual_suffix_strength()
}

#[cfg(test)]
mod community_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn block_ac_energy_neon_matches_scalar() {
        fn check<const N: usize>(seed: u32) {
            let mut block = [[0i32; N]; N];
            let mut s = seed;
            for row in &mut block {
                for v in row {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = ((s >> 22) & 0x3ff) as i32;
                }
            }
            assert_eq!(block_ac_energy(&block), block_ac_energy_scalar(&block));
        }
        check::<8>(1);
        check::<16>(2);
        check::<32>(3);
    }

    #[test]
    fn wpp_parallel_matches_serial_bit_exact() {
        let width = 320usize;
        let height = 192usize;
        let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    let v = ((col + shift * 3) * 5 + (row + shift * 2) * 3) % 219 + 16;
                    y[row * width + col] = v as u8;
                }
            }
            let cb = vec![120u8; (width / 2) * (height / 2)];
            let cr = vec![136u8; (width / 2) * (height / 2)];
            (y, cb, cr)
        };
        let frames: Vec<_> = (0..5).map(make_frame).collect();
        let encode_with = |wpp_mode: &str| {
            let mut map = HashMap::new();
            map.insert("R494_WPP".to_string(), wpp_mode.to_string());
            map.insert("R491_RSKIP".to_string(), "14,1,14".to_string());
            map.insert("R492_HEX_ME".to_string(), "2,12,16".to_string());
            map.insert("R493_PSY_RD".to_string(), "12".to_string());
            map.insert("R251_FULL_SAO".to_string(), "15,100,200,both".to_string());
            let table = crate::preset::TuningTable::from_map(map);
            let _scope = crate::preset::enter_tuning_scope(Some(table));
            let mut enc = crate::heic::VideoPictures::new(
                width as u32,
                height as u32,
                DEFAULT_COLOR,
                28,
                crate::heic::AdaptiveOptions {
                    sao: true,
                    adaptive_qp: true,
                    ..crate::heic::AdaptiveOptions::default()
                },
            )
            .unwrap();
            let cfg = enc.configuration().to_vec();
            let mut samples = Vec::new();
            let p0 = [frames[0].0.as_slice(), frames[0].1.as_slice(), frames[0].2.as_slice()];
            samples.push(enc.encode_idr(p0).unwrap());
            for (idx, f) in frames[1..].iter().enumerate() {
                let prev = [
                    frames[idx].0.as_slice(),
                    frames[idx].1.as_slice(),
                    frames[idx].2.as_slice(),
                ];
                let cur = [f.0.as_slice(), f.1.as_slice(), f.2.as_slice()];
                let poc = NonZeroU8::new((idx + 1) as u8).unwrap();
                if let Some(changed) = enc.encode_changed(cur, prev, poc, false).unwrap() {
                    match changed {
                        crate::heic::ChangedPicture::Predicted { sample, .. }
                        | crate::heic::ChangedPicture::MotionReference(sample) => {
                            samples.push(sample);
                        }
                    }
                }
            }
            (cfg, samples)
        };
        let serial = encode_with("serial");
        let parallel = encode_with("4");
        assert_eq!(serial.0, parallel.0, "WPP config mismatch");
        assert_eq!(serial.1.len(), parallel.1.len());
        for (i, (s, p)) in serial.1.iter().zip(&parallel.1).enumerate() {
            assert_eq!(s, p, "WPP frame {i} bitstream mismatch between serial and 4-worker parallel");
        }
    }

    #[test]
    fn role_rd_weight_and_ctu64_wpp_are_deterministic() {
        let mut map = HashMap::new();
        map.insert("R496_ROLE_RD_WEIGHT".to_string(), "7,6,8,10".to_string());
        let table = crate::preset::TuningTable::from_map(map);
        {
            let _scope = crate::preset::enter_tuning_scope(Some(table));
            assert_eq!(rd_weight_percent(1), Some(7));
            assert_eq!(rd_weight_percent(2), Some(6));
            assert_eq!(rd_weight_percent(4), Some(8));
            assert_eq!(rd_weight_percent(8), Some(10));
        }

        let width = 320usize;
        let height = 208usize; // non-multiple of 64 (208 % 64 == 16)
        let make_frame = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    let v = ((col + shift * 2) * 7 + (row + shift * 3) * 5) % 219 + 16;
                    y[row * width + col] = v as u8;
                }
            }
            let cb = vec![122u8; (width / 2) * (height / 2)];
            let cr = vec![134u8; (width / 2) * (height / 2)];
            (y, cb, cr)
        };
        let frames: Vec<_> = (0..4).map(make_frame).collect();
        let encode_with = |wpp_mode: &str| {
            let mut m = HashMap::new();
            m.insert("R494_WPP".to_string(), wpp_mode.to_string());
            m.insert("R250_CTU".to_string(), "64".to_string());
            m.insert("R496_ROLE_RD_WEIGHT".to_string(), "7,6,8,10".to_string());
            m.insert("R493_PSY_RD".to_string(), "44".to_string());
            m.insert("R118_FLAT_QP".to_string(), "1".to_string());
            m.insert("R251_FULL_SAO".to_string(), "15,100,200,both".to_string());
            let _scope = crate::preset::enter_tuning_scope(Some(crate::preset::TuningTable::from_map(m)));
            let mut enc = crate::heic::VideoPictures::new(
                width as u32,
                height as u32,
                DEFAULT_COLOR,
                26,
                crate::heic::AdaptiveOptions {
                    sao: true,
                    adaptive_qp: true,
                    ..crate::heic::AdaptiveOptions::default()
                },
            )
            .unwrap();
            let cfg = enc.configuration().to_vec();
            let mut samples = Vec::new();
            let p0 = [frames[0].0.as_slice(), frames[0].1.as_slice(), frames[0].2.as_slice()];
            samples.push(enc.encode_idr(p0).unwrap());
            for (idx, f) in frames[1..].iter().enumerate() {
                let prev = [
                    frames[idx].0.as_slice(),
                    frames[idx].1.as_slice(),
                    frames[idx].2.as_slice(),
                ];
                let cur = [f.0.as_slice(), f.1.as_slice(), f.2.as_slice()];
                let poc = NonZeroU8::new((idx + 1) as u8).unwrap();
                if let Some(changed) = enc.encode_changed(cur, prev, poc, false).unwrap() {
                    match changed {
                        crate::heic::ChangedPicture::Predicted { sample, .. }
                        | crate::heic::ChangedPicture::MotionReference(sample) => {
                            samples.push(sample);
                        }
                    }
                }
            }
            (cfg, samples)
        };
        let serial = encode_with("serial");
        let parallel = encode_with("4");
        assert_eq!(serial.0, parallel.0, "CTU64 WPP config mismatch");
        assert_eq!(serial.1, parallel.1, "CTU64 WPP bitstream mismatch");
    }
}
