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
        self, cell_shift, AdaptiveOptions, BReferenceSet, KeyframeRefinement, PictureScratch,
        Reference, ReferenceSearch, ReferenceSet, ReferenceTracking, SliceMode, CHILDREN, CTU,
        MAX_B_ANCESTORS, MIN_CU,
    },
    bits::Bits,
    cabac::{Cabac, Context},
    dependent_rate::{DependencyPatch, DependentPolicy, DependentTiles},
    encode::{
        configuration, finish_slice_header, level_picture_slots, picture_sample,
        picture_sample_wpp, validate, EncodeOptions, VIDEO_POC_BITS,
    },
    motion::{p_merge_limit, vertical_shift, Vector},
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

mod anchor_intervals;
#[cfg(r305_anchor_path)]
mod anchor_path_preview;
mod anchor_source_filter;
mod anchors;
mod b_hierarchy;
mod camera_motion;
mod ctu_repair;
mod hierarchy_rate;
mod key_reference_budget;
mod leaf_source_trials;
#[cfg(r372_leaf_texture)]
mod leaf_texture;
mod motion_chain;
mod pictures;
mod pivot_anchor;
mod pool;
mod quality;
mod reference_chroma_budget;
mod refined_projection;
mod regional_quantization;
#[cfg(r373_retained_budget)]
mod retained_region_budget;
mod temporal_quantization;
mod temporal_source;
#[cfg(test)]
mod tests;

use anchor_intervals::*;
pub(crate) use anchor_intervals::AnchorIntervals;
#[cfg(r305_anchor_path)]
use anchor_path_preview::*;
#[cfg(r305_anchor_path)]
pub(crate) use anchor_path_preview::AnchorPathPreview;
use anchor_source_filter::*;
use anchors::*;
pub(crate) use anchors::longest_reordered_interval;
pub(super) use anchors::{
    low_delay_anchor_settings, predicted_header, predicted_header_prefix, shared_past_search,
    short_p_chroma_offsets, LowDelayAnchor, SharedPastSearch,
};
use b_hierarchy::*;
use camera_motion::*;
pub(super) use camera_motion::{
    anchor_camera_motion, bidirectional_camera_motion, low_delay_camera_motion, CameraMotion,
};
use ctu_repair::*;
use hierarchy_rate::*;
use key_reference_budget::*;
use leaf_source_trials::*;
#[cfg(r372_leaf_texture)]
use leaf_texture::*;
use motion_chain::*;
pub(super) use motion_chain::MotionFlowField;
use pictures::*;
pub use pictures::{ChangedPicture, VideoPictures};
use pivot_anchor::*;
use pool::*;
pub use pool::GroupQuantization;
pub(crate) use pool::ReorderedGroup;
pub(super) use pool::BlockCopies;
use quality::*;
pub use quality::QualityStats;
use reference_chroma_budget::*;
use refined_projection::*;
use regional_quantization::*;
pub use regional_quantization::ReferenceBudgetModel;
#[cfg(r373_retained_budget)]
use retained_region_budget::*;
use temporal_quantization::*;
pub(super) use temporal_quantization::{coarse_luma_cache, QpAdjustment, QpMap};
use temporal_source::*;
pub(super) use temporal_source::{temporal_source_guide, temporal_source_trace};
