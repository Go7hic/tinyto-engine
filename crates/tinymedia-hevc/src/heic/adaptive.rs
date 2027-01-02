//! HEVC intra coding trees and rate-distortion search.

use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::HashMap,
    num::NonZeroU8,
    sync::{atomic::{AtomicU64, Ordering}, OnceLock},
};

#[cfg(r326_luma_cache)]
use super::motion::HorizontalLumaCache;

use super::{
    bits::Bits,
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


mod b_motion;
mod b_search;
mod contexts;
mod intra;
mod options;
mod p_motion;
mod picture;
mod slice;
mod solve;
mod tree;
#[cfg(test)]
mod tests;

use b_search::*;
pub(super) use b_search::{satd4_local, wpp_enabled, wpp_policy, WppPolicy};
use contexts::*;
use intra::*;
pub(super) use intra::cell_shift;
use options::*;
pub use options::{
    encode_adaptive, encode_adaptive_10, encode_adaptive_picture, AdaptiveOptions, Yuv42010,
};
pub(crate) use options::matched_video_qp;
pub(super) use options::{
    constant_trace_qp, encode_still_with_recon, fixed_leaf_chroma_step, fixed_picture_qp, syntax,
    BReferenceSet, EncodedPicture, KeyframeRefinement, PictureScratch, ReferenceSearch,
    ReferenceSet, ReferenceTracking, SliceMode, MAX_B_ANCESTORS,
};
use picture::*;
pub(super) use picture::Reference;
use slice::*;
pub(super) use slice::encode_picture;
use solve::*;
use tree::*;

#[cfg(r388_bands)]
mod slice_bands;
#[cfg(r388_bands)]
use slice_bands::*;

mod contrast_rate;
use contrast_rate::*;
pub(super) use contrast_rate::retained_texture_mse_limit;
pub(super) use contrast_rate::leaf_contrast_mse_limit;

mod texture_stats;
use texture_stats::*;

mod same_motion_skip;
use same_motion_skip::*;
#[cfg(r386_merge_rate)]
mod merge_rate_fit;
#[cfg(r386_merge_rate)]
use merge_rate_fit::*;
mod b_rectangle;
use b_rectangle::*;
mod quantization_groups;
use quantization_groups::*;
pub(super) use quantization_groups::QuantizationGroups;
pub(super) use quantization_groups::quantization_groups;
pub(super) use quantization_groups::b_parameter_set;
mod p_transform_choice;
use p_transform_choice::*;
mod p_quantizer;
use p_quantizer::*;
mod anchor_intra_fit;
use anchor_intra_fit::*;
mod anchor_mode_comparison;
use anchor_mode_comparison::*;
mod anchor_guard;
use anchor_guard::*;
mod anchor_inter_admission;
use anchor_inter_admission::*;
mod anchor_transform;
use anchor_transform::*;
mod intra_residual;
use intra_residual::*;
mod intra_chroma_fit;
use intra_chroma_fit::*;
#[cfg(r365_intra_trials)]
mod intra_trials;
#[cfg(r365_intra_trials)]
use intra_trials::*;
mod residual_omission;
use residual_omission::*;
mod split_recheck;
use split_recheck::*;
mod omission_reuse_map;
use omission_reuse_map::*;
mod inter_partition;
use inter_partition::*;
mod key_shape;
use key_shape::*;
mod anchor_motion_oracle;
use anchor_motion_oracle::*;
mod inter_requantization;
use inter_requantization::*;
mod inter_level_refit;
use inter_level_refit::*;
mod reference_levels;
use reference_levels::*;
mod inter_quality_budget;
use inter_quality_budget::*;
#[cfg(r348_qp_observation)]
mod qp_observation;
#[cfg(r348_qp_observation)]
use qp_observation::*;
mod inter_transform_refit;
use inter_transform_refit::*;
#[cfg(r307_small_luma)]
mod small_luma_split;
#[cfg(r307_small_luma)]
use small_luma_split::*;
#[cfg(r357_compound_refit)]
mod compound_refit;
#[cfg(r357_compound_refit)]
use compound_refit::*;
mod zero_residual;
use zero_residual::*;
mod reference_bank;
use reference_bank::*;
pub(super) use reference_bank::replay_filter_planes;
pub(super) use reference_bank::reference_luma_target;
mod projected_luma;
use projected_luma::*;
pub(super) use projected_luma::ProjectionGuard;
pub(super) use projected_luma::projection_guard;
pub(super) use projected_luma::ProjectedLuma;
mod late_sao;
use late_sao::*;
mod two_references;
use two_references::*;
mod local_mean_error;
use local_mean_error::*;
mod p_motion_refinement;
use p_motion_refinement::*;
mod secondary_b;
use secondary_b::*;
mod shared_anchor_search;
use shared_anchor_search::*;
mod b_motion_audit;
use b_motion_audit::*;
mod b_gradient_motion;
use b_gradient_motion::*;
mod b_temporal_seed;
use b_temporal_seed::*;
mod flow_finalists;
use flow_finalists::*;
mod local_exact_motion;
use local_exact_motion::*;
mod merge_zero_refit;
use merge_zero_refit::*;
mod skip_distortion;
use skip_distortion::*;
mod past_merge;
use past_merge::*;
mod short_chroma;
use short_chroma::*;
mod b_exact;
use b_exact::*;
#[cfg(r331_motion_reuse)]
mod b_merge_reuse;
#[cfg(r331_motion_reuse)]
use b_merge_reuse::*;
#[cfg(r345_b_skip_pool)]
mod b_skip_pool;
#[cfg(r345_b_skip_pool)]
use b_skip_pool::*;
#[cfg(r346_b_merge_dc)]
mod b_merge_dc;
#[cfg(r346_b_merge_dc)]
use b_merge_dc::*;
#[cfg(r323_b_local_mean)]
mod b_local_mean;
#[cfg(r323_b_local_mean)]
use b_local_mean::*;
mod anchor_motion_refine;
use anchor_motion_refine::*;
mod anchor_motion_pair;
use anchor_motion_pair::*;
mod tree_rate;
use tree_rate::*;
mod inter_coalesce;
use inter_coalesce::*;
mod chroma_residual_rdo;
use chroma_residual_rdo::*;
#[cfg(r368_late_intra_luma)]
mod late_intra_luma16;
#[cfg(r368_late_intra_luma)]
use late_intra_luma16::*;
mod intra_chroma_refit;
use intra_chroma_refit::*;
mod chroma_direction_refit;
use chroma_direction_refit::*;
#[cfg(r288_key_chroma)]
mod key_chroma_refit;
#[cfg(r288_key_chroma)]
use key_chroma_refit::*;
mod b_coarse_motion;
use b_coarse_motion::*;
mod b_grid;
use b_grid::*;
mod b_retry;
use b_retry::*;
mod leaf_preview;
use leaf_preview::*;
pub(super) use leaf_preview::BPreviewRegion;
pub(super) use leaf_preview::BPreviewMeasurements;
#[cfg(r373_retained_budget)]
mod preview_scale;
#[cfg(r373_retained_budget)]
use preview_scale::*;
mod encode_phase;
use encode_phase::*;
mod residual_rate;
use residual_rate::*;
mod live_residual_rate;
use live_residual_rate::*;
#[cfg(r358_rate_replay)]
mod ctu_rate_replay;
#[cfg(r358_rate_replay)]
use ctu_rate_replay::*;
#[cfg(r358_live_dc)]
mod live_dc_rates;
#[cfg(r358_live_dc)]
use live_dc_rates::*;
mod rate_cache;
use rate_cache::*;
pub(crate) use rate_cache::print_rate_stats;
mod finalist_ceiling;
use finalist_ceiling::*;
#[cfg(r328_split_planes)]
mod split_b_planes;
#[cfg(r328_split_planes)]
use split_b_planes::*;
mod finalist_shortlist;
use finalist_shortlist::*;
mod short_residual_rate;
use short_residual_rate::*;
mod coding_tree64;
use coding_tree64::*;
pub(super) use coding_tree64::video_coding_side;
pub(super) use coding_tree64::suppress_video_sao;
mod full_sao;
use full_sao::*;
mod key_transform_search;
use key_transform_search::*;
#[cfg(r289_wide_motion)]
mod wide_motion;
#[cfg(r289_wide_motion)]
use wide_motion::*;
mod loop_filter_refit;
use loop_filter_refit::*;
mod p_plan_replay;
use p_plan_replay::*;
mod p_motion_hints;
use p_motion_hints::*;
mod subtransform_omission;
use subtransform_omission::*;
#[cfg(r371_parent_modes)]
mod parent_mode_search;
#[cfg(r371_parent_modes)]
use parent_mode_search::*;
mod intra_transform_rate;
use intra_transform_rate::*;
#[cfg(r370_parent_intra)]
mod parent_intra_refit;
#[cfg(r370_parent_intra)]
use parent_intra_refit::*;
#[cfg(r287_intra_luma)]
mod intra_luma_tree;
#[cfg(r287_intra_luma)]
use intra_luma_tree::*;
