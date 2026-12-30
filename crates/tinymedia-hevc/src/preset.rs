//! Built-in encoder presets (`Fast`, `Balanced`, `High`) and user-facing
//! compression configuration without requiring external `Rxxx_` environment variables.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::OsString,
    fmt,
    path::PathBuf,
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{ColorRange, ColorSpace, ContentProfile, ContentStats, ReferenceBudgetModel, Rotation};

static NEXT_TUNING_ID: AtomicU64 = AtomicU64::new(1);

/// Compact bit-packed snapshot of ultra-hot inner-loop tuning flags.
/// Read via a single relaxed atomic load when all active scopes share one table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HotTuning(u64);

impl HotTuning {
    const VALID: u64 = 1 << 63;

    fn resolve(values: Option<&HashMap<String, String>>, key: &str) -> Option<String> {
        match std::env::var(key) {
            Ok(v) => Some(v),
            Err(_) => values.and_then(|m| m.get(key).cloned()),
        }
    }

    fn resolve_present(values: Option<&HashMap<String, String>>, key: &str) -> bool {
        std::env::var_os(key).is_some() || values.is_some_and(|m| m.contains_key(key))
    }

    fn compute(values: Option<&HashMap<String, String>>) -> u64 {
        let var = |k: &str| Self::resolve(values, k);
        let b_mvd_search = var("R128_B_MVD")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0) as u64;
        let wide_grid = u64::from(var("R135_B_WIDE_GRID").as_deref() == Some("1"));
        let narrow_recon = u64::from(var("R336_RECONSTRUCT8").as_deref() != Some("0"));
        let b_spatial = var("R118_B_MERGE")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
            .min(3) as u64;
        let quant_bands = u64::from(var("R344_QUANT_BANDS").as_deref() == Some("1"));
        let sparse_interp = u64::from(var("R331_SPARSE_INTERP").as_deref() == Some("1"));
        let fast_dct = var("R118_FAST_DCT")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
            .min(2) as u64;
        let fast_rdoq = u64::from(var("R118_FAST_RDOQ").as_deref() == Some("1"));
        let vector_rows: u64 = match var("R353_QUANT_ROWS").as_deref() {
            Some("32") => 1,
            Some("wide") => 2,
            Some("all") => 3,
            _ => 0,
        };
        let bound_b_res = u64::from(var("R121_B_RESIDUAL_BOUND").as_deref() == Some("1"));
        let b_prune = u64::from(var("R118_B_BOUND").as_deref() == Some("1"));
        let sparse_eight = u64::from(var("R356_SPARSE_8").as_deref() != Some("0"));
        let joint_project: u64 = match var("R350_JOINT_PROJECT").as_deref() {
            Some("1") => 1,
            Some("all") => 2,
            _ => 0,
        };
        let project_dedup = u64::from(var("R355_PROJECT_DEDUP").as_deref() != Some("0"));
        let b_exact_bound = u64::from(var("R127_B_EXACT_BOUND").as_deref() == Some("1"));
        let suffix_strength = var("R116_SUFFIX")
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0)
            .clamp(0, 512) as u64;
        let joint_rdoq = u64::from(Self::resolve_present(values, "R226_JOINT_RDOQ"));
        let b_dedup = u64::from(var("R120_B_DEDUP").as_deref() == Some("1"));
        let b_tu_late = u64::from(var("R120_B_TU_LATE").as_deref() == Some("1"));
        let exact_rows = u64::from(var("R331_EXACT_ROWS").as_deref() == Some("1"));
        let compound_rows = u64::from(var("R315_COMPOUND_ROWS").as_deref() == Some("1"));
        let combine_levels: u64 = match var("R364_COMBINE_LEVELS").as_deref() {
            Some("16") => 1,
            Some("32") => 2,
            Some("both") => 3,
            _ => 0,
        };
        let dedup_b_finalists = u64::from(var("R147_DEDUP_B").as_deref() == Some("1"));
        Self::VALID
            | b_mvd_search
            | (wide_grid << 8)
            | (narrow_recon << 9)
            | (b_spatial << 10)
            | (quant_bands << 12)
            | (sparse_interp << 13)
            | (fast_dct << 14)
            | (fast_rdoq << 16)
            | (vector_rows << 17)
            | (bound_b_res << 19)
            | (b_prune << 20)
            | (sparse_eight << 21)
            | (joint_project << 22)
            | (project_dedup << 24)
            | (b_exact_bound << 25)
            | (suffix_strength << 26)
            | (joint_rdoq << 36)
            | (b_dedup << 37)
            | (b_tu_late << 38)
            | (exact_rows << 39)
            | (compound_rows << 40)
            | (combine_levels << 41)
            | (dedup_b_finalists << 43)
    }

    #[inline(always)]
    pub(crate) fn b_mvd_search(self) -> u8 {
        (self.0 & 0xff) as u8
    }

    #[inline(always)]
    pub(crate) fn wide_grid(self) -> bool {
        (self.0 >> 8) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn narrow_reconstruction(self) -> bool {
        (self.0 >> 9) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn b_spatial_search(self) -> u8 {
        ((self.0 >> 10) & 3) as u8
    }

    #[inline(always)]
    pub(crate) fn quant_bands_enabled(self) -> bool {
        (self.0 >> 12) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn sparse_interp_enabled(self) -> bool {
        (self.0 >> 13) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn fast_dct(self) -> u8 {
        ((self.0 >> 14) & 3) as u8
    }

    #[inline(always)]
    pub(crate) fn fast_rdoq(self) -> bool {
        (self.0 >> 16) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn vector_rows_min_side(self) -> usize {
        match (self.0 >> 17) & 3 {
            1 => 32,
            2 => 16,
            3 => 4,
            _ => usize::MAX,
        }
    }

    #[inline(always)]
    pub(crate) fn bound_b_candidate_residuals(self) -> bool {
        (self.0 >> 19) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn b_prune_finalists(self) -> bool {
        (self.0 >> 20) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn sparse_eight_projection(self) -> bool {
        (self.0 >> 21) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn joint_project_mode(self) -> u8 {
        ((self.0 >> 22) & 3) as u8
    }

    #[inline(always)]
    pub(crate) fn project_dedup(self) -> bool {
        (self.0 >> 24) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn b_exact_bound(self) -> bool {
        (self.0 >> 25) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn residual_suffix_strength(self) -> i64 {
        ((self.0 >> 26) & 0x3ff) as i64
    }

    #[inline(always)]
    pub(crate) fn joint_rdoq(self) -> bool {
        (self.0 >> 36) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn b_dedup(self) -> bool {
        (self.0 >> 37) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn b_tu_late(self) -> bool {
        (self.0 >> 38) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn exact_rows(self) -> bool {
        (self.0 >> 39) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn compound_rows(self) -> bool {
        (self.0 >> 40) & 1 != 0
    }

    #[inline(always)]
    pub(crate) fn combine_levels_enabled(self, side: usize) -> bool {
        let flags = (self.0 >> 41) & 3;
        match side {
            16 => flags & 1 != 0,
            32 => flags & 2 != 0,
            _ => false,
        }
    }

    #[inline(always)]
    pub(crate) fn dedup_b_finalists(self) -> bool {
        (self.0 >> 43) & 1 != 0
    }
}

/// Process-wide fast path when every active `TuningScope` shares identical hot flags / table ID.
/// Zero means either no scope is active or concurrent scopes disagree; fall back to TLS/env.
static GLOBAL_HOT_TUNING: AtomicU64 = AtomicU64::new(0);
static GLOBAL_TUNING_ID: AtomicU64 = AtomicU64::new(0);

static ACTIVE_HOT_COUNTS: Mutex<Vec<(u64, u64, usize)>> = Mutex::new(Vec::new());

fn register_active_tuning(id: u64, hot: u64) {
    let mut counts = ACTIVE_HOT_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, count)) = counts.iter_mut().find(|(i, h, _)| *i == id && *h == hot) {
        *count += 1;
    } else {
        counts.push((id, hot, 1));
    }
    let single_hot = if counts.iter().all(|(_, h, _)| *h == counts[0].1) {
        counts[0].1
    } else {
        0
    };
    GLOBAL_HOT_TUNING.store(single_hot, Ordering::Release);
    GLOBAL_TUNING_ID.store(if counts.len() == 1 { counts[0].0 } else { 0 }, Ordering::Release);
}

fn unregister_active_tuning(id: u64, hot: u64) {
    let mut counts = ACTIVE_HOT_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = counts.iter().position(|(i, h, _)| *i == id && *h == hot) {
        counts[pos].2 -= 1;
        if counts[pos].2 == 0 {
            counts.swap_remove(pos);
        }
    }
    let single_hot = if !counts.is_empty() && counts.iter().all(|(_, h, _)| *h == counts[0].1) {
        counts[0].1
    } else {
        0
    };
    GLOBAL_HOT_TUNING.store(single_hot, Ordering::Release);
    GLOBAL_TUNING_ID.store(if counts.len() == 1 { counts[0].0 } else { 0 }, Ordering::Release);
}

#[inline(always)]
pub(crate) fn hot_tuning() -> HotTuning {
    let word = GLOBAL_HOT_TUNING.load(Ordering::Relaxed);
    if word != 0 {
        return HotTuning(word);
    }
    hot_tuning_slow()
}

#[cold]
fn hot_tuning_slow() -> HotTuning {
    let tls_hot = ACTIVE_HOT_TLS.with(Cell::get);
    if tls_hot != 0 {
        return HotTuning(tls_hot);
    }
    let table = LAST_TUNING.with(|last| last.borrow().clone());
    HotTuning(HotTuning::compute(table.as_deref().map(|t| &t.values)))
}

/// Immutable per-encode tuning table passed across worker threads via [`enter_tuning_scope`].
#[derive(Debug)]
pub struct TuningTable {
    id: u64,
    hot: u64,
    values: HashMap<String, String>,
}

impl TuningTable {
    pub(crate) fn uses_anchor_only_history(&self) -> bool {
        self.values.get("R117_REFERENCES").is_some_and(|v| v == "anchor")
    }

    pub fn empty() -> Arc<Self> {
        let values = HashMap::new();
        let hot = HotTuning::compute(Some(&values));
        Arc::new(Self {
            id: NEXT_TUNING_ID.fetch_add(1, Ordering::Relaxed),
            hot,
            values,
        })
    }

    pub fn from_map(values: HashMap<String, String>) -> Arc<Self> {
        let hot = HotTuning::compute(Some(&values));
        Arc::new(Self {
            id: NEXT_TUNING_ID.fetch_add(1, Ordering::Relaxed),
            hot,
            values,
        })
    }
}

thread_local! {
    static ACTIVE_TUNING: RefCell<Option<Arc<TuningTable>>> = const { RefCell::new(None) };
    static LAST_TUNING: RefCell<Option<Arc<TuningTable>>> = const { RefCell::new(None) };
    static ACTIVE_TUNING_ID: Cell<u64> = const { Cell::new(0) };
    static LAST_TUNING_ID: Cell<u64> = const { Cell::new(0) };
    static ACTIVE_HOT_TLS: Cell<u64> = const { Cell::new(0) };
}

/// RAII guard restoring the thread's previous tuning table when an encode (or worker) completes.
pub struct TuningScope {
    previous: Option<Arc<TuningTable>>,
    registered: Option<(u64, u64)>,
}

impl Drop for TuningScope {
    fn drop(&mut self) {
        if let Some((id, hot)) = self.registered.take() {
            unregister_active_tuning(id, hot);
        }
        let prev_id = self.previous.as_ref().map_or(0, |t| t.id);
        let prev_hot = self.previous.as_ref().map_or(0, |t| t.hot);
        ACTIVE_TUNING_ID.with(|cell| cell.set(prev_id));
        ACTIVE_HOT_TLS.with(|cell| cell.set(prev_hot));
        ACTIVE_TUNING.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Bind `table` as the active tuning configuration for the current thread until dropped.
pub fn enter_tuning_scope(table: Option<Arc<TuningTable>>) -> TuningScope {
    let new_id = table.as_ref().map_or(0, |t| t.id);
    let registered = table.as_ref().map(|t| (t.id, t.hot));
    if let Some((id, hot)) = registered {
        register_active_tuning(id, hot);
    }
    ACTIVE_TUNING_ID.with(|cell| cell.set(new_id));
    ACTIVE_HOT_TLS.with(|cell| cell.set(registered.map_or(0, |(_, hot)| hot)));
    let previous = ACTIVE_TUNING.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), table));
    TuningScope { previous, registered }
}

/// Record the most recent completed encode's tuning table on the current thread so post-encode
/// diagnostics (`tuning_var`) observe the parameters that encode actually used.
pub(crate) fn set_last_tuning(table: Option<Arc<TuningTable>>) {
    let last_id = table.as_ref().map_or(0, |t| t.id);
    LAST_TUNING_ID.with(|cell| cell.set(last_id));
    LAST_TUNING.with(|slot| {
        *slot.borrow_mut() = table;
    });
}

/// Snapshot the currently active tuning table on this thread for propagation to scoped workers.
pub fn current_tuning() -> Option<Arc<TuningTable>> {
    ACTIVE_TUNING.with(|slot| slot.borrow().clone())
}

/// Monotonic generation ID of the active tuning scope on this thread (`0` outside any scope).
#[inline(always)]
pub fn current_tuning_id() -> u64 {
    let global = GLOBAL_TUNING_ID.load(Ordering::Relaxed);
    if global != 0 {
        return global;
    }
    current_tuning_id_slow()
}

#[cold]
fn current_tuning_id_slow() -> u64 {
    let active = ACTIVE_TUNING_ID.with(Cell::get);
    if active != 0 {
        active
    } else {
        LAST_TUNING_ID.with(Cell::get)
    }
}

/// Lock-free, per-thread, generation-keyed cache for derived tuning policies.
/// Refreshes automatically whenever a new encode enters a [`TuningScope`] on this thread.
pub struct ScopedTuningCache<T> {
    entry: RefCell<(u64, Option<T>)>,
}

impl<T> ScopedTuningCache<T> {
    pub const fn new() -> Self {
        Self {
            entry: RefCell::new((u64::MAX, None)),
        }
    }

    #[inline]
    pub fn with<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&T) -> R) -> R {
        let generation = current_tuning_id();
        {
            let borrowed = self.entry.borrow();
            if borrowed.0 == generation {
                if let Some(ref val) = borrowed.1 {
                    return f(val);
                }
            }
        }
        let val = init();
        let out = f(&val);
        *self.entry.borrow_mut() = (generation, Some(val));
        out
    }

    #[inline]
    pub fn get_or_init(&self, init: impl FnOnce() -> T) -> T
    where
        T: Clone,
    {
        self.with(init, T::clone)
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! scoped_once_with {
    ($ty:ty, $init:expr, $use_ref:expr) => {{
        thread_local! {
            static CACHE: $crate::preset::ScopedTuningCache<$ty> =
                const { $crate::preset::ScopedTuningCache::new() };
        }
        CACHE.with(|cache| cache.with($init, $use_ref))
    }};
}

#[macro_export]
#[doc(hidden)]
macro_rules! scoped_once {
    ($ty:ty, $init:expr) => {{
        thread_local! {
            static CACHE: $crate::preset::ScopedTuningCache<$ty> =
                const { $crate::preset::ScopedTuningCache::new() };
        }
        CACHE.with(|cache| cache.get_or_init($init))
    }};
}

/// Thread-safe lookup for built-in `Rxxx_` encoder tuning parameters.
///
/// Explicit caller environment variables take precedence; otherwise falls back to the
/// current thread's active [`TuningScope`] (or most recent encode's table outside a scope).
pub fn tuning_var(key: &str) -> Result<String, std::env::VarError> {
    match std::env::var(key) {
        Ok(val) => Ok(val),
        Err(err) => ACTIVE_TUNING.with(|active| {
            let active_ref = active.borrow();
            if let Some(table) = active_ref.as_ref() {
                table.values.get(key).cloned().ok_or(err)
            } else {
                drop(active_ref);
                LAST_TUNING.with(|last| {
                    last.borrow()
                        .as_ref()
                        .and_then(|table| table.values.get(key).cloned())
                        .ok_or(err)
                })
            }
        }),
    }
}

/// Thread-safe `OsString` lookup for built-in `Rxxx_` encoder tuning parameters.
pub fn tuning_var_os(key: &str) -> Option<OsString> {
    std::env::var_os(key).or_else(|| {
        ACTIVE_TUNING.with(|active| {
            let active_ref = active.borrow();
            if let Some(table) = active_ref.as_ref() {
                table.values.get(key).map(OsString::from)
            } else {
                drop(active_ref);
                LAST_TUNING.with(|last| {
                    last.borrow()
                        .as_ref()
                        .and_then(|table| table.values.get(key))
                        .map(OsString::from)
                })
            }
        })
    })
}

/// High-level speed / compression tradeoff preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preset {
    /// Fastest encoding: tighter motion search + multi-band parallel anchors & retained B.
    Fast,
    /// Default balanced preset: 3-plane SAO, hierarchical B-frames, multi-group pipeline,
    /// IDR intra-tree/chroma refit, smooth-bokeh 64x64 CTU mode, and automatic 4-band
    /// parallel anchors on 1080p+ frames.
    #[default]
    Balanced,
    /// Maximum compression efficiency: widest motion search + propagated reference budget.
    High,
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fast => f.write_str("fast"),
            Self::Balanced => f.write_str("balanced"),
            Self::High => f.write_str("high"),
        }
    }
}

impl Preset {
    pub fn from_str_or_speed(s: &str) -> Result<(Self, Option<u8>), &'static str> {
        if let Ok(level) = s.trim().parse::<u8>() {
            if (1..=10).contains(&level) {
                return Ok((Self::from_speed(level), Some(level)));
            }
            return Err("expected speed 1..=10");
        }
        Ok((s.parse::<Self>()?, None))
    }

    /// Map a 1..=10 speed level (1 = smallest/slowest, 10 = fastest) to its nearest named tier.
    pub const fn from_speed(speed: u8) -> Self {
        if speed <= 4 {
            Self::High
        } else if speed <= 7 {
            Self::Balanced
        } else {
            Self::Fast
        }
    }

    /// Canonical 1..=10 speed level for each named preset.
    pub const fn default_speed(self) -> u8 {
        match self {
            Self::High => 3,
            Self::Balanced => 6,
            Self::Fast => 9,
        }
    }
}

impl FromStr for Preset {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "fast" => Ok(Self::Fast),
            "balanced" | "smart" => Ok(Self::Balanced),
            "high" | "quality" => Ok(Self::High),
            _ => Err("expected preset: fast, balanced, or high"),
        }
    }
}

/// Complete user-facing configuration for encoding a video stream.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeConfig {
    pub preset: Preset,
    /// Optional fine-grained encoding speed level (`1..=10`, where `1` searches deepest for
    /// smallest files and `10` is fastest). When `None`, defaults to `preset.default_speed()`
    /// (`High = 3`, `Balanced = 6`, `Fast = 9`).
    pub speed: Option<u8>,
    /// Perceptual quality target on Tinyto's 1..=100 scale (default 80 for Balanced).
    pub quality: u8,
    /// Explicit base luma QP (0..=51). When `None`, chosen automatically from content & quality.
    pub qp: Option<u8>,
    /// Explicit Cb/Cr QP offset (-12..=12). When `None`, derived automatically from QP.
    pub chroma_qp_offset: Option<i8>,
    /// Explicit IDR keyframe QP offset (-20..=0). When `None`, derived automatically from content & QP.
    pub idr_qp_offset: Option<i8>,
    /// Optional average video bitrate ceiling in kb/s (triggers closed-loop QP adaptation).
    pub max_bitrate_kbps: Option<u32>,
    /// Optional hard output file size ceiling in bytes (triggers secant closed-loop QP adaptation).
    pub max_output_bytes: Option<u64>,
    /// Optional minimum mean luma PSNR target in dB (triggers closed-loop QP adaptation).
    pub target_psnr_y: Option<f64>,
    /// Optional minimum mean SSIMULACRA2 perceptual target (0..=100, e.g. 70.0 for Balanced).
    pub target_ssimulacra2: Option<f64>,
    /// Enable closed-loop quality verification & automatic QP adjustment (up to 3 passes).
    pub auto_quality: bool,
    /// Worker thread cap (1..=8, default 6).
    pub workers: u8,
    /// Display rotation written into the MP4 `tkhd` matrix (overridden by source rotation if `Deg0`).
    pub rotation: Rotation,
    /// Optional explicit colour space override.
    pub color_space: Option<ColorSpace>,
    /// Optional explicit colour range override.
    pub color_range: Option<ColorRange>,
    /// Optional source `.mp4`/`.mov` whose audio track(s), rotation, and `udta` are remuxed bit-exact.
    pub audio_source: Option<PathBuf>,
    /// Optional `.m4a`/`.mp4` whose audio track(s) replace those from `audio_source` (e.g. after
    /// re-encoding high-bitrate audio), while preserving rotation, timestamps, and `udta` from `audio_source`.
    pub audio_tracks_source: Option<PathBuf>,
    /// Whether to copy top-level `udta` metadata boxes from `audio_source` into the output MP4.
    /// Set to `false` when enforcing a metadata-stripping policy.
    pub include_udta: bool,
    /// Optional source file size in bytes for reporting `smaller_than_source`.
    pub source_bytes: Option<u64>,
    /// Maximum closed-loop passes (1..=4, default 3).
    pub max_passes: u8,
    /// Whether `encode_auto` may populate built-in `Rxxx_` defaults into the process
    /// environment. Safe only in a single-threaded CLI process before worker startup;
    /// multi-threaded library callers must set this to `false`.
    pub apply_process_env: bool,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            preset: Preset::Balanced,
            speed: None,
            quality: 80,
            qp: None,
            chroma_qp_offset: None,
            idr_qp_offset: None,
            max_bitrate_kbps: None,
            max_output_bytes: None,
            target_psnr_y: None,
            target_ssimulacra2: None,
            auto_quality: false,
            workers: 6,
            rotation: Rotation::Deg0,
            color_space: None,
            color_range: None,
            audio_source: None,
            audio_tracks_source: None,
            include_udta: true,
            source_bytes: None,
            max_passes: 3,
            apply_process_env: true,
        }
    }
}

/// General IDR intra-coding efficiency tools (depth-2 intra TU tree, intra luma split8 refit,
/// key chroma refit, and balanced IDR activity quantization) verified across 720p & 1080p clips.
const IDR_QUALITY_DEFAULTS: &[(&str, &str)] = &[
    ("R174_KEY_AQ", "1"),
    ("R174_KEY_MODES", "4,100"),
    ("R252_KEY_TU", "2,4,8,500"),
    ("R255_KEY_FINALISTS", "2"),
    ("R287_INTRA_LUMA_SHAPE_FILTER", "1"),
    ("R287_INTRA_LUMA_TREE", "1,56,122,35,1000,120,split8"),
    ("R288_KEY_CHROMA_REFIT", "16,130,35,275,90,500;6,8,205,85,150,7,70"),
    ("R288_KEY_CHROMA_SIZE_FILTER", "1"),
];

/// Verified core 32x32 CTU codec defaults distilled from R461–R483.
const COMMON_DEFAULTS: &[(&str, &str)] = &[
    ("R108_AC", "65"),
    ("R108_B", "0"),
    ("R108_BMOTION", "1"),
    ("R108_BUNI", "1"),
    ("R108_COEF_GROUP", "40"),
    ("R108_COLOR", "12"),
    ("R108_COLOR_INTRA", "0"),
    ("R108_GROUP", "16"),
    ("R108_GUARD", "16"),
    ("R108_HIERARCHY", "1"),
    ("R108_INTRA", "60"),
    ("R108_P", "0"),
    ("R108_PM_BIAS", "1"),
    ("R108_PM_COUNT", "4"),
    ("R108_PM_GUARD", "0"),
    ("R108_PM_METRIC", "0"),
    ("R108_PM_RADIUS", "16"),
    ("R108_SKIP_B", "18"),
    ("R108_SKIP_P", "8"),
    ("R108_SPLIT", "16"),
    ("R108_TAIL", "0"),
    ("R108_TU8", "1"),
    ("R109_ANCHOR_AC", "65"),
    ("R109_ANCHOR_GROUP", "40"),
    ("R109_ANCHOR_GUARD", "24"),
    ("R109_ANCHOR_INTRA", "60"),
    ("R109_ANCHOR_MAX", "32"),
    ("R109_ANCHOR_MIN", "8"),
    ("R109_ANCHOR_SAO", "16"),
    ("R109_ANCHOR_SPAN", "8"),
    ("R109_ANCHOR_STAGED", "1"),
    ("R109_ANCHOR_TARGETED", "1"),
    ("R109_BSEARCH_COUNT", "2"),
    ("R109_BSEARCH_GRID", "8"),
    ("R109_BSEARCH_GUARD", "30"),
    ("R109_BSEARCH_METRIC", "2"),
    ("R109_BSPLIT", "7"),
    ("R109_BSPLIT_ERR", "12"),
    ("R109_BSPLIT_PENALTY", "0"),
    ("R110_LEAF_QP", "0"),
    ("R112_B_EXTRA", "1"),
    ("R112_DENSE", "1"),
    ("R112_I", "-4"),
    ("R113_MATRIX", "100"),
    ("R114_C", "7"),
    ("R114_DC", "2"),
    ("R114_STRUCTURE", "26"),
    ("R114_Y", "35"),
    ("R115_INTER_C", "25"),
    ("R115_INTER_Y", "125"),
    ("R115_INTRA_C", "35"),
    ("R115_INTRA_Y", "65"),
    ("R115_PB_SKIP", "2"),
    ("R116_B_CB", "0"),
    ("R116_B_CR", "0"),
    ("R116_P_CB", "0"),
    ("R116_P_CR", "0"),
    ("R117_B_DEBLOCK", "1"),
    ("R117_B_PARALLEL", "1"),
    ("R117_P_REGIONS", "1"),
    ("R117_REFERENCES", "1"),
    ("R117_REF_PRUNE", "0"),
    ("R118_AQ_DETAIL", "6,1"),
    ("R118_B_BOUND", "1"),
    ("R118_B_EARLY_SKIP", "40"),
    ("R118_B_MERGE", "2"),
    ("R118_B_MERGE_TWO", "1"),
    ("R118_B_REFERENCES", "2"),
    ("R118_FAST_DCT", "2"),
    ("R118_FAST_RDOQ", "1"),
    ("R119_B_MID_SHIFT", "0"),
    ("R119_P_MERGE_SEARCH", "1"),
    ("R119_P_MERGE_TWO", "1"),
    ("R120_B_AXIS_TAPS", "1"),
    ("R120_B_DEDUP", "1"),
    ("R120_B_EXACT", "1"),
    ("R120_B_EXACT_STAGE", "2"),
    ("R120_LEAF_REPAIR", "9570,1,1410"),
    ("R120_RESIDUAL_RATE", "100,15"),
    ("R121_B_RESIDUAL_BOUND", "0"),
    ("R121_B_SATD_BOUND", "1"),
    ("R121_LEAF_PREVIEW", "8,5100,0,once"),
    ("R121_SPARSE_IDCT", "6"),
    ("R122_B_QUIET_RANGE", "2"),
    ("R122_ZERO_RESIDUAL", "4,8,8,3"),
    ("R124_RD_WEIGHT", "30,15"),
    ("R125_COARSE_B", "48,64,10"),
    ("R125_RATE_PREFIX", "1"),
    ("R126_KEYINT_SECS", "10"),
    ("R127_B_CONTRAST", "80,1,135,12"),
    ("R127_B_EXACT_BOUND", "1"),
    ("R127_B_SUFFIX", "50,12"),
    ("R127_PREVIEW_SEEDS", "1"),
    ("R128_B_CU_RATE", "6,3"),
    ("R128_B_MVD", "3"),
    ("R128_B_SHRINK", "50,8"),
    ("R128_B_TILE_AQ", "160,1,3,12"),
    ("R129_P_REUSE", "55,1,0"),
    ("R130_B_NEON_GRID", "1"),
    ("R130_RETAINED_PREVIEW", "8,1800,0"),
    ("R131_CHROMA_ONLY", "1"),
    ("R131_NEAREST_CHROMA", "12"),
    ("R132_ANCHOR_COMPETITION", "115"),
    ("R132_SAO_MERGE", "15,10"),
    ("R133_LOW_FREQUENCY", "16,4,8"),
    ("R133_LOW_FREQUENCY_GUARD", "10"),
    ("R134_P_QUIET", "16,1"),
    ("R135_B_WIDE_GRID", "1"),
    ("R137_P_TU_BOUND", "2"),
    ("R138_COARSE_CACHE", "1"),
    ("R139_HORIZON", "2"),
    ("R145_BUDGET_ROLES", "8"),
    ("R145_BUDGET_STEPS", "-1,1,2,4"),
    ("R145_BUDGET_TREES", "1"),
    ("R147_DEDUP_B", "1"),
    ("R147_SUFFIX_GUARD", "1"),
    ("R148_SAO", "8,2,1200,48,12,0"),
    ("R154_REUSE_HOP", "1"),
    ("R156_OPENING_P_QP", "4,-2"),
    ("R157_ZERO", "8,3,2,900,22,112,190"),
    ("R165_SHORT_P_CHROMA", "1,1"),
    ("R168_B_ANCHOR", "1,32,0"),
    ("R171_LONG_ANCHOR_QP", "8,-1"),
    ("R172_CARRY_B", "1"),
    ("R180_OPENING_B", "8,0"),
    ("R186_ANCHOR_CHROMA", "3,4,0,2;8,32,1,1"),
    ("R213_B_CALLER_LARGEST", "1"),
    ("R213_B_SHARED", "1"),
    ("R219_KEY_CHROMA", "0,0"),
    ("R224_ANCHOR_ONLY", "1"),
    ("R224_PAIR_MIB", "64"),
    ("R239_TERMINAL_QP", "1"),
    ("R251_FULL_SAO", "15,100,200,both"),
    ("R257_KEY_DEPENDENCY", "40,4,-1,8"),
    ("R281_SAO_KERNEL", "both"),
    ("R283_SAO_NEON", "1"),
    ("R290_SAO_SEARCH", "1"),
    ("R297_TRANSFORM_REUSE", "1"),
    ("R315_COMPOUND_ROWS", "1"),
    ("R318_EARLY_ZERO", "8,24,700"),
    ("R328_SPLIT", "bound"),
    ("R331_EXACT_ROWS", "1"),
    ("R331_MERGE_REUSE", "1"),
    ("R331_SPARSE_INTERP", "1"),
    ("R344_QUANT_BANDS", "1"),
    ("R345_B_SKIP", "guarded"),
    ("R345_B_SKIP_ROLES", "14"),
    ("R350_JOINT_PROJECT", "all"),
    ("R351_LEAF_CHROMA_WIDE", "1"),
    ("R353_QUANT_ROWS", "all"),
    ("R354_BUDGET_BOUNDS", "1"),
    ("R372_LEAF_TEXTURE", "8380,4150,4364,3990,4242"),
    ("R380_REUSE_ZERO_COUNT", "1"),
    ("R381_REUSE_INTER_RECON", "1"),
    ("R384_REFERENCE_CTU_VARIANCE", "6,256"),
    ("R386_B_INTER_GUARD", "2,15000,900,1800;4,43000,2500,3500;8,60000,3200,5000"),
    ("R386_ZERO_MERGE", "14,3,2,7,4,2,28,100"),
    ("R387_EXACT_LEADERS", "8,8"),
    ("R389_BALANCE", "1"),
    ("R389_GLOBAL_SEEDS", "1"),
    ("R389_WHOLE_REFERENCE", "1"),
    ("R391_LEAF_PREVIEW_STEP", "4190,15400,4700"),
    ("R395_OPENING_TEXTURE", "4096"),
    ("R400_B_SKIP_CHROMA_CAP", "1050,10000"),
    ("R402_B_CHECK_CB_FIRST", "1"),
    ("R403_B_SKIP_LUMA", "22,20,24"),
    ("R405_ANCHOR_REUSE_FOLLOWING", "2"),
    ("R409_KEY_INTRA_Y", "15"),
    ("R433_DISTANT_B", "1"),
    ("R441_ACTUAL_ANCHOR_QP", "1"),
    ("R442_AREA_PREVIEW", "apply"),
    ("R453_REFERENCE_CHROMA", "1"),
    ("R469_B_MERGE_LIMIT", "5"),
    ("R469_B_MERGE_ROLES", "8"),
];

/// Extra RDO refit, beam, gradient, and optical-flow passes for High and selected HD camera profiles.
const REFINEMENT_DEFAULTS: &[(&str, &str)] = &[
    ("R144_LEVEL_REFIT", "8,100,3,10,2"),
    ("R144_LEVEL_VARIANTS", "14"),
    ("R148_LEVEL_BEAM", "2"),
    ("R149_TRANSFORM_REFIT", "8,10,3,225,16,4"),
    ("R152_GRADIENT_MOTION", "add,12,16,8,8,50,104"),
    ("R154_FLOW", "8,2,16,8,1,chain"),
    ("R154_VALIDATE", "8,8,5,4,2"),
];

/// General 64x64 CTU smooth-bokeh / low-motion defaults (zero per-frame maps) activated
/// purely when raster analysis detects smooth bokeh background + low temporal motion
/// (`smooth64_ratio >= 0.65 && temporal_sad < 2.2`).
const SMOOTH_BOKEH_DEFAULTS: &[(&str, &str)] = &[
    ("R108_AC", "65"),
    ("R108_B", "1"),
    ("R108_BMOTION", "1"),
    ("R108_BUNI", "1"),
    ("R108_B_CHROMA", "0"),
    ("R108_COEF_GROUP", "40"),
    ("R108_COLOR", "16"),
    ("R108_COLOR_INTRA", "0"),
    ("R108_GROUP", "16"),
    ("R108_GUARD", "11"),
    ("R108_HIERARCHY", "1"),
    ("R108_INITIAL", "-1"),
    ("R108_INTERNAL", "-1"),
    ("R108_INTRA", "60"),
    ("R108_P", "-1"),
    ("R108_PM_BIAS", "8"),
    ("R108_PM_COUNT", "5"),
    ("R108_PM_GUARD", "30"),
    ("R108_PM_METRIC", "1"),
    ("R108_PM_RADIUS", "16"),
    ("R108_P_CHROMA", "0"),
    ("R108_SKIP_B", "0"),
    ("R108_SKIP_P", "0"),
    ("R108_SPLIT", "16"),
    ("R108_TAIL", "-1"),
    ("R108_TU8", "1"),
    ("R108_WEIGHT", "0"),
    ("R109_ANCHOR_AC", "65"),
    ("R109_ANCHOR_GROUP", "40"),
    ("R109_ANCHOR_GUARD", "24"),
    ("R109_ANCHOR_INTRA", "60"),
    ("R109_ANCHOR_MAX", "32"),
    ("R109_ANCHOR_MIN", "8"),
    ("R109_ANCHOR_SAO", "16"),
    ("R109_ANCHOR_SPAN", "8"),
    ("R109_ANCHOR_STAGED", "1"),
    ("R109_ANCHOR_TARGETED", "1"),
    ("R109_BSEARCH", "8"),
    ("R109_BSEARCH_COUNT", "3"),
    ("R109_BSEARCH_GRID", "8"),
    ("R109_BSEARCH_GUARD", "16"),
    ("R109_BSEARCH_METRIC", "1"),
    ("R109_BSPLIT", "7"),
    ("R109_BSPLIT_ERR", "12"),
    ("R109_BSPLIT_PENALTY", "0"),
    ("R110_LEAF_BUDGET", "0"),
    ("R110_LEAF_MODEL", "0"),
    ("R112_B_EXTRA", "1"),
    ("R112_DENSE", "1"),
    ("R113_MATRIX", "100"),
    ("R114_C", "7"),
    ("R114_DC", "2"),
    ("R114_STRUCTURE", "26"),
    ("R114_Y", "35"),
    ("R115_INTER_C", "35"),
    ("R115_INTER_Y", "145"),
    ("R115_INTRA_C", "35"),
    ("R115_INTRA_Y", "65"),
    ("R115_PB_SKIP", "2"),
    ("R116_B_CB", "0"),
    ("R116_P_CB", "0"),
    ("R116_SUFFIX", "100"),
    ("R117_B_DEBLOCK", "1"),
    ("R117_B_PARALLEL", "1"),
    ("R117_REFERENCES", "1"),
    ("R117_REF_PRUNE", "0"),
    ("R118_B_BOUND", "1"),
    ("R118_B_MERGE", "2"),
    ("R118_B_MERGE_TWO", "1"),
    ("R118_B_REFERENCES", "2"),
    ("R118_FAST_DCT", "2"),
    ("R118_FAST_RDOQ", "1"),
    ("R119_B_LEAF_AQ_LOW", "3"),
    ("R119_B_MID_SHIFT", "1"),
    ("R119_B_P_SEED", "1"),
    ("R119_P_EXACT", "2"),
    ("R119_P_MERGE_SEARCH", "1"),
    ("R119_P_MERGE_TWO", "1"),
    ("R119_P_SEEDS", "3"),
    ("R120_B_AXIS_TAPS", "1"),
    ("R120_LEAF_REPAIR", "65535,1,0"),
    ("R120_RESIDUAL_RATE", "85,15"),
    ("R121_B_SATD_BOUND", "1"),
    ("R121_LEAF_PREVIEW", "8,2800,8750,once"),
    ("R121_SPARSE_IDCT", "6"),
    ("R122_ZERO_RESIDUAL", "4,8,8,3"),
    ("R125_COARSE_B", "96,64,10"),
    ("R125_RATE_PREFIX", "1"),
    ("R127_PREVIEW_SEEDS", "1"),
    ("R128_B_CU_RATE", "6,3"),
    ("R130_B_NEON_GRID", "1"),
    ("R132_SAO_MERGE", "15,10"),
    ("R135_B_WIDE_GRID", "1"),
    ("R137_P_TU_BOUND", "2"),
    ("R138_COARSE_CACHE", "1"),
    ("R138_TEMPORAL_QP", "2,30,12,2,1,2"),
    ("R141_P_OMIT", "7,8,12,50,16,4,125"),
    ("R142_REQUANTIZE", "8,2,6,6,10,8,135"),
    ("R143_SOURCE_SEED", "12"),
    ("R144_LEVEL_REFIT", "8,100,3,10,2"),
    ("R144_LEVEL_VARIANTS", "14"),
    ("R145_BUDGET_ONLINE", "4,6,4,4500,110,0,28"),
    ("R145_BUDGET_ROLES", "8"),
    ("R145_BUDGET_STEPS", "-1,1,2,4"),
    ("R145_BUDGET_TREES", "1"),
    ("R146_FORECAST_TARGET", "2,100,4,4,20"),
    ("R146_REFIT", "0,6,140,6"),
    ("R147_DEDUP_B", "1"),
    ("R147_P_MATCH", "4,2,replace"),
    ("R147_SUFFIX_GUARD", "1"),
    ("R148_LEVEL_BEAM", "2"),
    ("R148_SAO", "8,2,1200,48,12,0"),
    ("R149_TRANSFORM_REFIT", "8,10,3,225,16,4"),
    ("R150_REFERENCE_LEVELS", "4,160,1,1500,8,16,6,2"),
    ("R150_REFERENCE_SAO", "2,350,24,0"),
    ("R151_LOCAL_LEVELS", "3"),
    ("R152_GRADIENT_MOTION", "add,12,16,8,8,50"),
    ("R154_FLOW", "8,2,16,8,1,chain"),
    ("R154_REUSE_HOP", "1"),
    ("R154_VALIDATE", "8,8,5,4,2"),
    ("R157_ZERO", "14,7,2,700,26,80,200"),
    ("R158_INTRA_CHROMA", "7,16,0"),
    ("R164_P_REFINE", "11,16,10,4,8"),
    ("R165_SHORT_P_BANDS", "2,55,0,1,0,2"),
    ("R166_LEAF_CTU_REPAIR", "10,structure"),
    ("R168_B_ANCHOR", "1,32,0"),
    ("R169_COMPOUND_REFIT", "12"),
    ("R172_CARRY_B", "1"),
    ("R173_LEAF_FILTER", "1"),
    ("R174_KEY_AQ", "1"),
    ("R174_KEY_MODES", "4,100"),
    ("R175_RETAINED_INTRA", "12,4,100"),
    ("R178_DEBLOCK", "12,2,1"),
    ("R213_B_CALLER_LARGEST", "1"),
    ("R213_B_SHARED", "1"),
    ("R118_FLAT_QP", "1"),
    ("R496_ROLE_RD_WEIGHT", "3,3,4,5"),
    ("R498_B_PYRAMID_QP", "0,1,2,3"),
    ("R499_MAX_GOP_SPAN", "8"),
    ("R159_ANCHOR_SPLIT", "8,4,220,100,50,0,full"),
    ("R219_KEY_CHROMA", "0,0"),
    ("R221_CARRIED_LEAF_REPAIR", "1,5,structure"),
    ("R221_CARRY_AFTER", "16"),
    ("R224_ANCHOR_ONLY", "1"),
    ("R224_PAIR_MIB", "48"),
    ("R238_SKIP_DISTORTION", "14,3300,2200,8000,5000"),
    ("R239_TERMINAL_QP", "0"),
    ("R250_CTU", "64"),
    ("R250_WIDE_B", "12,16,7000,3200,15500,12000"),
    ("R254_WIDE_ANCHOR", "2,16,7000,3200,13000,10000"),
    ("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4"),
    ("R251_FULL_SAO", "15,80,150,both"),
    ("R267_EDGE_MOTION", "14,10"),
    ("R268_P_EDGE", "10"),
    ("R270_TMVP", "8,l1,search"),
    ("R270_TMVP_SEEDS", "1"),
    ("R272_WIDE_P", "2,16,7000,3200,13000,10000"),
    ("R272_WIDE_P_STRUCTURE", "24"),
    ("R275_SPLIT_OMISSION", "2"),
    ("R276_SUBTRANSFORM", "2,40,200,200,2000,110"),
    ("R281_SAO_KERNEL", "both"),
    ("R283_SAO_NEON", "1"),
    ("R287_INTRA_LUMA_PICTURES", "0"),
    ("R287_INTRA_LUMA_SHAPE_FILTER", "1"),
    ("R287_INTRA_LUMA_TREE", "1,56,122,35,1000,120,split8"),
    ("R288_KEY_CHROMA_REFIT", "16,130,35,275,90,500;6,8,205,85,150,7,70"),
    ("R288_KEY_CHROMA_SIZE_FILTER", "1"),
    ("R290_SAO_SEARCH", "1"),
    ("R297_COARSE_PREVIEW", "50,102,98,3,6"),
    ("R297_NEAR_REPAIR", "28,950,100,structure"),
    ("R297_TRANSFORM_REUSE", "1"),
    ("R344_QUANT_BANDS", "1"),
    ("R350_JOINT_PROJECT", "all"),
    ("R353_QUANT_ROWS", "all"),
    ("R354_BUDGET_BOUNDS", "1"),
    ("R355_PROJECT_DEDUP", "1"),
    ("R356_SPARSE_8", "1"),
    ("R367_REUSE_CHROMA_COUNT", "1"),
    ("R380_REUSE_ZERO_COUNT", "1"),
    ("R381_REUSE_INTER_RECON", "1"),
    ("R386_ZERO_MERGE", "8,3,2,7,4,2,28,100"),
    ("R433_DISTANT_B", "1"),
    ("R493_PSY_RD", "44"),
    ("R494_WPP", "auto"),
    ("R495_METAL", "auto"),
];

impl Preset {
    /// Populate built-in codec defaults into the process environment for any key
    /// not already explicitly set by the caller. Must be called before encoder
    /// `OnceLock` policies initialize (before spawning worker threads).
    pub fn apply_default_env(self, workers: u8, frame_height: u32) {
        self.apply_default_env_for_profile(workers, frame_height, ContentProfile::StandardCamera);
    }

    /// Populate content-profile-aware built-in codec defaults into the process
    /// environment prior to worker startup.
    pub fn apply_default_env_for_profile(
        self,
        workers: u8,
        frame_height: u32,
        profile: ContentProfile,
    ) {
        let default_stats = ContentStats {
            content_class: if profile == ContentProfile::ScreenRecording {
                crate::ContentClass::ScreenRecording
            } else {
                crate::ContentClass::CameraVideo
            },
            content_profile: profile,
            repeat_ratio: 0.0,
            spatial_gradient: if profile == ContentProfile::HighTexture { 12.0 } else { 5.0 },
            smooth64_ratio: if profile == ContentProfile::SmoothBokeh { 0.8 } else { 0.0 },
            temporal_sad: 4.0,
        };
        let approx_width = if frame_height >= 1000 { 1920 } else { 1280 };
        self.apply_default_env_for_stats(workers, approx_width, frame_height, default_stats);
    }

    /// Populate content-statistics-aware built-in codec defaults for the current thread.
    pub fn apply_default_env_for_stats(
        self,
        workers: u8,
        frame_width: u32,
        frame_height: u32,
        stats: ContentStats,
    ) {
        let table = self.build_tuning_table_for_stats(workers, frame_width, frame_height, stats);
        set_last_tuning(Some(table));
    }

    /// Build a fresh immutable per-encode [`TuningTable`] for `stats` without mutating any
    /// process-global state.
    pub fn build_tuning_table_for_stats(
        self,
        workers: u8,
        frame_width: u32,
        frame_height: u32,
        stats: ContentStats,
    ) -> Arc<TuningTable> {
        self.video_tuning(workers, frame_width, frame_height, stats, false)
    }

    pub(crate) fn video_tuning(
        self, workers: u8, frame_width: u32, frame_height: u32,
        stats: ContentStats, adaptive_rate: bool,
    ) -> Arc<TuningTable> {
        self.video_tuning_with_speed(None, workers, frame_width, frame_height, stats, adaptive_rate)
    }

    pub(crate) fn video_tuning_with_speed(
        self, speed_override: Option<u8>, workers: u8, frame_width: u32, frame_height: u32,
        stats: ContentStats, adaptive_rate: bool,
    ) -> Arc<TuningTable> {
        let speed = speed_override
            .unwrap_or_else(|| self.default_speed())
            .clamp(1, 10);
        let eff_preset = if speed_override.is_some() {
            Self::from_speed(speed)
        } else {
            self
        };
        let profile = stats.content_profile;
        let pixels = u64::from(frame_width) * u64::from(frame_height);
        let tall_frame = frame_height >= 1000;
        // 1080p-class pixel count (matches `rate_control::choose_initial_params`).
        let high_res = pixels >= 1_500_000;

        let mut defaults = HashMap::with_capacity(192);
        let mut set_default = |key: &str, value: &str| {
            if std::env::var_os(key).is_none() {
                defaults
                    .entry(key.to_string())
                    .or_insert_with(|| value.to_string());
            }
        };
        let workers_str = workers.clamp(1, 8).to_string();
        set_default("R147_WORKERS", &workers_str);

        if profile == ContentProfile::SmoothBokeh && !high_res && speed <= 5 {
            for &(key, value) in SMOOTH_BOKEH_DEFAULTS {
                set_default(key, value);
            }
            return TuningTable::from_map(defaults);
        }

        let band_workers = workers.clamp(1, 8);
        // At HD sizes the extra B-frame residuals from reducing search cost more
        // than the slice headers. Keep the light search for Fast, UI and small clips.
        let balanced_camera = eff_preset == Self::Balanced
            && pixels >= 1280 * 720
            && (profile == ContentProfile::HighTexture
                || (profile == ContentProfile::StandardCamera && !high_res));
        let fast_camera = eff_preset == Self::Fast
            && pixels >= 1280 * 720
            && matches!(
                profile,
                ContentProfile::HighTexture
                    | ContentProfile::StandardCamera
                    | ContentProfile::SmoothBokeh
            );
        // Refinement passes run on High (speed 1..=3) and on classic/deep Balanced HD (speed 4..=5).
        // Speed 6 keeps full 2-ref B-search, exact B-RDO, TMVP, intra-in-B, and 64x64 CTU for
        // strong compression efficiency; Speed 7..=10 trade search depth progressively for throughput.
        let refine = speed <= 3 || (speed <= 5 && balanced_camera);
        if refine {
            for &(key, value) in REFINEMENT_DEFAULTS {
                if speed >= 4
                    && matches!(
                        key,
                        "R144_LEVEL_REFIT" | "R149_TRANSFORM_REFIT" | "R154_FLOW"
                    )
                {
                    continue;
                }
                set_default(key, value);
            }
        } else if speed >= 7 {
            set_default("R120_B_EXACT", "0");
            set_default("R118_B_REFERENCES", "1");
        }

        // General HEVC rate-distortion calibration for camera video:
        // 1. Disable pre-merge co-located zero-MV copy skip (`copy_error_budget`) so
        //    panning/moving smooth regions evaluate spatial merge-skip and bi-pred ME
        //    instead of locking into stale co-located L0 pixels.
        // 2. Disable unbalanced high-contrast B-frame QP/lambda penalties (`R127_B_CONTRAST`,
        //    `R128_B_TILE_AQ`) which coarsen edges/textures without flat-area compensation.
        // 3. Calibrate per-role Lagrangian multiplier (`R496_ROLE_RD_WEIGHT`) to the standard HEVC
        //    hierarchical B-pyramid weights (`scale^2/2048` raw lambda -> 3-5% effective).
        // 4. Cap max anchor interval at 8 frames (`R499_MAX_GOP_SPAN`) so 720p/sub-1080p
        //    B-hierarchies avoid 15-16 frame temporal drift while keeping adaptive splits.
        let is_camera = profile != ContentProfile::ScreenRecording;
        if is_camera {
            let role_rd = if speed <= 3 {
                "3,3,4,5"
            } else if speed <= 6 {
                "4,3,5,6"
            } else if speed == 7 {
                "5,4,6,8"
            } else {
                "7,6,8,10"
            };
            set_default("R496_ROLE_RD_WEIGHT", role_rd);
            set_default("R118_FLAT_QP", "1");
            if speed <= 7 {
                set_default("R127_B_CONTRAST", "off");
                set_default("R128_B_TILE_AQ", "off");
                set_default("R108_SKIP_B", "0");
                set_default("R108_SKIP_P", "0");
                set_default("R403_B_SKIP_LUMA", "off");
            }
            if !long_anchor_eligible(adaptive_rate, eff_preset, profile, stats, frame_width, frame_height) {
                set_default("R498_B_PYRAMID_QP", "0,1,2,3");
                if speed <= 7 {
                    set_default("R499_MAX_GOP_SPAN", "8");
                }
            }
            if speed <= 6 {
                set_default("R125_COARSE_B", "96,64,10");
                set_default("R267_EDGE_MOTION", "14,10");
                set_default("R268_P_EDGE", "10");
            }
            if frame_width >= 128 && frame_height >= 128 && speed <= 7 {
                set_default("R250_CTU", "64");
                set_default("R250_WIDE_B", "12,16,7000,3200,15500,12000");
                set_default("R254_WIDE_ANCHOR", "2,16,7000,3200,13000,10000");
                set_default("R272_WIDE_P", "2,16,7000,3200,13000,10000");
            }
        }

        // 10-step ROI-ordered speed ladder (1 = deepest search / smallest file, 10 = fastest).
        match speed {
            1 => {
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
            }
            2 => {
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
            }
            3 => {
                // High default: full ME, no RSKIP, depth-2 inter RQT, 2-round exact B-ME,
                // rectangular inter partitions, 5-cand merge, TMVP, CTU64.
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
            }
            4 => {
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R109_BSPLIT", "7");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                if balanced_camera {
                    set_default("R115_INTER_Y", "150");
                    set_default("R115_INTER_C", "35");
                }
            }
            5 => {
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R109_BSPLIT", "7");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                if balanced_camera {
                    set_default("R115_INTER_Y", "150");
                    set_default("R115_INTER_C", "35");
                }
            }
            6 => {
                // Balanced default: compression-first tier with full 2-ref B-search, 2-round exact
                // B-RDO, rectangular inter partitions, depth-2 RQT, intra-in-B, TMVP, 5-cand merge,
                // GPB compound refit, CTU64 (with anchor 64x64 skip), and full split search.
                set_default("R109_BSEARCH", "64");
                set_default("R120_B_EXACT", "2");
                set_default("R120_B_EXACT_STAGE", "3");
                set_default("R118_B_REFERENCES", "2");
                set_default("R109_BSPLIT", "7");
                set_default("R119_P_RQT_DEPTH", "2");
                set_default("R260_B_RECT_RESIDUAL", "14,16,1200,1200,4,4");
                set_default("R469_B_MERGE_LIMIT", "5");
                set_default("R469_B_MERGE_ROLES", "14");
                set_default("R400_P_MERGE_LIMIT", "5");
                set_default("R127_B_SUFFIX", "50,4");
                set_default("R128_B_SHRINK", "0,0");
                set_default("R407_B_COMPOUND_SWEEP_LIMIT", "0");
                set_default("R117_B_INTER_ONLY", "0");
                set_default("R169_COMPOUND_REFIT", "15");
                set_default("R270_TMVP", "14,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R491_RSKIP", "0,0,0");
                set_default("R492_HEX_ME", "0");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                if balanced_camera {
                    set_default("R115_INTER_Y", "150");
                    set_default("R115_INTER_C", "35");
                }
            }
            7 => {
                // Fast Balanced: lighter B-search & RSKIP, keeping full RDOQ, 8x8 CU depth, TMVP, and CTU64.
                set_default("R109_BSEARCH", "24");
                set_default("R120_B_EXACT_STAGE", "1");
                set_default("R109_BSPLIT", "2");
                set_default("R469_B_MERGE_LIMIT", "3");
                set_default("R127_B_SUFFIX", "50,4");
                set_default("R128_B_SHRINK", "0,0");
                set_default("R407_B_COMPOUND_SWEEP_LIMIT", "off");
                set_default("R117_B_INTER_ONLY", "1");
                set_default("R128_B_CU_RATE", "3,3");
                set_default("R270_TMVP", "12,l1,search");
                set_default("R270_TMVP_SEEDS", "1");
                set_default("R491_RSKIP", "18,1,14");
                set_default("R492_HEX_ME", "2,12,off");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                if balanced_camera {
                    set_default("R115_INTER_Y", "150");
                    set_default("R115_INTER_C", "35");
                }
            }
            8 => {
                // Fast-compact: skips 8x8 CU and RDOQ on disposable leaf B-frames only,
                // keeping full RDOQ on I/P/reference B frames.
                set_default("R109_BSEARCH", "16");
                set_default("R108_PM_RADIUS", "8");
                set_default("R108_PM_COUNT", "2");
                set_default("R120_B_EXACT_STAGE", "1");
                set_default("R109_BSPLIT", "2");
                set_default("R469_B_MERGE_LIMIT", "3");
                set_default("R127_B_SUFFIX", "50,4");
                set_default("R128_B_SHRINK", "0,0");
                set_default("R407_B_COMPOUND_SWEEP_LIMIT", "off");
                set_default("R117_B_INTER_ONLY", "1");
                set_default("R128_B_CU_RATE", "3,3");
                set_default("R490_MIN_CU16_ROLES", "8");
                set_default("R490_RDOQ_ROLES", "7");
                set_default("R491_RSKIP", "18,1,14");
                set_default("R492_HEX_ME", "2,12,off");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
            }
            9 => {
                // Fast default: keeps fast throughput while benefiting from calibrated lambda/Psy-RD/B-pyramid.
                set_default("R109_BSEARCH", "16");
                set_default("R108_PM_RADIUS", "8");
                set_default("R108_PM_COUNT", "2");
                set_default("R120_RESIDUAL_RATE", "0,0");
                set_default("R120_B_EXACT_STAGE", "1");
                set_default("R109_BSPLIT", "2");
                set_default("R469_B_MERGE_LIMIT", "3");
                set_default("R127_B_SUFFIX", "50,4");
                set_default("R128_B_SHRINK", "0,0");
                set_default("R407_B_COMPOUND_SWEEP_LIMIT", "off");
                set_default("R117_B_INTER_ONLY", "1");
                set_default("R128_B_CU_RATE", "3,3");
                set_default("R490_MIN_CU16_ROLES", "8");
                set_default("R490_RDOQ_ROLES", "7");
                set_default("R491_RSKIP", "18,1,14");
                set_default("R492_HEX_ME", "2,12,off");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                set_default("R108_AC", "0");
                set_default("R108_COEF_GROUP", "0");
                set_default("R108_INTRA", "0");
            }
            _ => {
                // Speed 10 (Turbo): maximum throughput, skips 8x8 on all B-frames and RDOQ on B-frames.
                set_default("R109_BSEARCH", "16");
                set_default("R108_PM_RADIUS", "8");
                set_default("R108_PM_COUNT", "2");
                set_default("R120_RESIDUAL_RATE", "0,0");
                set_default("R120_B_EXACT_STAGE", "1");
                set_default("R109_BSPLIT", "0");
                set_default("R469_B_MERGE_LIMIT", "2");
                set_default("R127_B_SUFFIX", "50,4");
                set_default("R128_B_SHRINK", "0,0");
                set_default("R407_B_COMPOUND_SWEEP_LIMIT", "off");
                set_default("R117_B_INTER_ONLY", "1");
                set_default("R128_B_CU_RATE", "3,3");
                set_default("R490_MIN_CU16_ROLES", "12");
                set_default("R490_RDOQ_ROLES", "3");
                set_default("R491_RSKIP", "24,1,14");
                set_default("R492_HEX_ME", "2,12,off");
                set_default("R493_PSY_RD", if is_camera { "44" } else { "12" });
                set_default("R108_AC", "0");
                set_default("R108_COEF_GROUP", "0");
                set_default("R108_INTRA", "0");
            }
        }
        if frame_height >= 360 && band_workers >= 2 {
            set_default("R494_WPP", "auto");
        }
        set_default("R495_METAL", "auto");

        // Scale slice bands across available workers with complexity-balanced boundaries.
        // Balanced HD camera encodes use 5 CTU rows/band (4 bands at 720p, 6 at 1080p/tall).
        // Sub-1080p HD camera frames also enable 2-band leaf-B slicing (role 8) without
        // pushing peak RSS above the 1080p envelope.
        let rows_per_band = if eff_preset == Self::High { 8 } else { 5 };
        let hd_camera = balanced_camera || fast_camera;
        let limit = if hd_camera { 6 } else { 4 };
        let band_roles = if hd_camera && !high_res { 15 } else { 7 };
        let bands = (frame_height.div_ceil(32) / rows_per_band)
            .min(limit)
            .min(u32::from(band_workers));
        if frame_height >= 540 && bands >= 2 {
            set_default("R482_BUDGET_BANDS", "1");
            set_default("R388_BANDS", &format!("{bands},{band_roles}"));
        }
        let padded_area = (frame_width as usize).next_multiple_of(8)
            .saturating_mul((frame_height as usize).next_multiple_of(8));
        let long_anchor = adaptive_rate && eff_preset != Self::High
            && profile == ContentProfile::HighTexture && stats.temporal_sad < 2.5
            && crate::heic::level_picture_slots(padded_area) == 6
            && std::env::var_os("R117_REFERENCES").is_none();
        if long_anchor {
            // Keep both past anchors for the new anchor only. An eight-frame
            // tree then fits six slots. Bound lookahead so two groups and
            // the following pictures fit the 64 MiB scheduling budget.
            set_default("R117_REFERENCES", "anchor");
            set_default("R159_ANCHOR_SPLIT", "8,8,100,100,3,0,full,12");
        } else if is_camera && speed <= 7 {
            // With max B-pyramid span capped at 8 frames, require a realistic 2.2x
            // anchor cost multiplier and >=5% proxy gain before splitting an 8-frame
            // dyadic hierarchy, preserving adaptive splits for scene cuts/bursts
            // without over-splitting continuous motion into 4+4/5+3 sub-groups.
            set_default("R159_ANCHOR_SPLIT", "8,4,220,100,50,0,full");
        } else {
            set_default("R159_ANCHOR_SPLIT", "8,4,100,100,3,0,full");
        }
        if tall_frame || profile == ContentProfile::HighTexture {
            set_default("R446_TERMINAL_DISPOSABLE_QP", "1");
        }
        // General inter coding efficiency (R485–R487): GPB compound-anchor refit,
        // temporal-propagation quantization (cuTree), HEVC inter scaling matrix,
        // TMVP, P-block omission, and selective requantization scaled cleanly by
        // content profile, resolution, and temporal motion.
        match profile {
            ContentProfile::HighTexture => {
                // Spend the extra reference quality on the hierarchy, not on
                // non-reference leaves that cannot help any later picture.
                set_default("R110_LEAF_QP", if long_anchor { "4" } else { "1" });
                set_default("R141_P_OMIT", "7,8,12,50,16,4,125");
                set_default("R142_REQUANTIZE", "8,2,6,6,10,8,135");
                if high_res {
                    if refine {
                        set_default("R169_COMPOUND_REFIT", "15");
                    }
                    set_default("R115_INTER_Y", "135");
                    if stats.temporal_sad < 2.5 {
                        // Low-motion 1080p: most CTUs propagate across many frames, so guard cuTree.
                        set_default("R138_TEMPORAL_QP", "2,45,10,2,1,2,guarded");
                        set_default("R138_RETAINED_QP", "4,45,10,2,1,2,guarded");
                    } else {
                        // Moving 1080p: unpropagated CTUs safely take +2 QP while propagated ones stay crisp.
                        set_default("R138_TEMPORAL_QP", "2,35,12,2,1,2");
                        set_default("R138_RETAINED_QP", "4,35,12,2,1,2");
                    }
                    if eff_preset == Self::High {
                        set_default("R270_TMVP", "8,l1,search");
                        set_default("R270_TMVP_SEEDS", "1");
                    } else if refine {
                        set_default("R270_TMVP", "12,l1,search");
                        set_default("R270_TMVP_SEEDS", "1");
                    }
                } else {
                    set_default("R108_B", "1");
                    if refine {
                        set_default("R169_COMPOUND_REFIT", "12");
                    }
                    // Protect detail propagated by HD anchors. Only raise a
                    // block's QP after checking its reconstructed distortion.
                    // Leave the retained B-frame policy and manual curves alone.
                    if adaptive_rate && balanced_camera {
                        set_default("R138_TEMPORAL_QP", "2,30,12,2,1,2,guarded");
                    }
                    set_default("R115_INTER_Y", "115");
                    if refine {
                        set_default("R270_TMVP", "12,l1,search");
                        set_default("R270_TMVP_SEEDS", "1");
                    }
                }
            }
            ContentProfile::StandardCamera if !high_res => {
                set_default("R110_LEAF_QP", if eff_preset == Self::Balanced { "2" } else { "1" });
                set_default("R141_P_OMIT", "7,8,12,50,16,4,125");
                set_default("R142_REQUANTIZE", "8,2,6,6,10,8,135");
                if refine {
                    set_default("R169_COMPOUND_REFIT", "15");
                }
                set_default("R138_TEMPORAL_QP", "2,30,15,1,1,2");
                set_default("R138_RETAINED_QP", "4,30,15,1,1,2");
                if eff_preset == Self::High {
                    set_default("R270_TMVP", "8,l1,search");
                    set_default("R270_TMVP_SEEDS", "1");
                } else if refine {
                    set_default("R270_TMVP", "12,l1,search");
                    set_default("R270_TMVP_SEEDS", "1");
                }
            }
            _ => {}
        }
        if adaptive_rate && eff_preset != Self::High && !high_res
            && matches!(profile, ContentProfile::HighTexture | ContentProfile::StandardCamera)
        {
            // Below 1080p, raising QP on detailed blocks loses more VMAF than
            // it saves bytes once chroma follows the luma QP. 1080p keeps it.
            set_default("R118_AQ_DETAIL", "6,0");
        }
        if tall_frame || (is_camera && speed <= 7) {
            for &(key, value) in IDR_QUALITY_DEFAULTS {
                set_default(key, value);
            }
        }
        for &(key, value) in COMMON_DEFAULTS {
            set_default(key, value);
        }
        TuningTable::from_map(defaults)
    }

    pub fn reference_budget_model(self) -> ReferenceBudgetModel {
        match self {
            Self::High => ReferenceBudgetModel::Propagated,
            Self::Fast | Self::Balanced => ReferenceBudgetModel::Local,
        }
    }
}

/// Automatically derive a chroma QP offset aligned with HEVC Table 8-10.
/// HEVC's normative chroma mapping table already steps chroma QP below luma QP above QP 29,
/// so keeping offset at 0 avoids excessive chroma bitrate overspend while matching standard
/// luma/chroma fidelity balance.
pub fn auto_chroma_qp_offset(_qp: u8) -> i8 {
    0
}

fn long_anchor_eligible(
    adaptive_rate: bool,
    eff_preset: Preset,
    profile: ContentProfile,
    stats: ContentStats,
    frame_width: u32,
    frame_height: u32,
) -> bool {
    let padded_area = (frame_width as usize)
        .next_multiple_of(8)
        .saturating_mul((frame_height as usize).next_multiple_of(8));
    adaptive_rate
        && eff_preset != Preset::High
        && profile == ContentProfile::HighTexture
        && stats.temporal_sad < 2.5
        && crate::heic::level_picture_slots(padded_area) == 6
        && std::env::var_os("R117_REFERENCES").is_none()
}

/// Automatically derive an IDR keyframe QP offset to protect opening-GOP reference quality.
pub fn auto_idr_qp_offset(qp: u8, high_res: bool) -> i8 {
    if high_res {
        if qp >= 24 { -8 } else if qp >= 22 { -6 } else { -4 }
    } else if qp >= 24 {
        -4
    } else {
        -2
    }
}

#[cfg(test)]
mod camera_search_tests {
    use super::*;

    #[test]
    fn guarded_detail_is_scoped_to_balanced_auto_hd_anchors() {
        let stats = ContentStats {
            content_class: crate::ContentClass::CameraVideo,
            content_profile: ContentProfile::HighTexture,
            repeat_ratio: 0.0, spatial_gradient: 9.0, smooth64_ratio: 0.2,
            temporal_sad: 5.0,
        };
        for (preset, width, height, auto, enabled) in [
            (Preset::Balanced, 1280, 720, true, true),
            (Preset::Balanced, 720, 1280, true, true),
            (Preset::Balanced, 1280, 720, false, false),
            (Preset::Balanced, 640, 360, true, false),
            (Preset::Balanced, 1920, 1080, true, false),
            (Preset::Fast, 1280, 720, true, false),
            (Preset::High, 1280, 720, true, false),
        ] {
            let table = preset.video_tuning(6, width, height, stats, auto);
            assert_eq!(table.values.get("R138_TEMPORAL_QP").map(String::as_str)
                == Some("2,30,12,2,1,2,guarded"), enabled);
            if enabled {
                assert!(!table.values.contains_key("R138_RETAINED_QP"));
            }
        }
    }

    #[test]
    fn only_slow_six_slot_balanced_detail_uses_anchor_history() {
        for (preset, width, height, motion, adaptive, enabled) in [
            (Preset::Balanced, 1920, 1080, 2.0, true, true),
            (Preset::Balanced, 1920, 1080, 2.5, true, false),
            (Preset::Balanced, 1920, 1080, 2.0, false, false),
            (Preset::Balanced, 1440, 1080, 2.0, true, false),
            (Preset::High, 1920, 1080, 2.0, true, false),
            (Preset::Fast, 1920, 1080, 2.0, true, true),
            (Preset::Fast, 1920, 1080, 2.0, false, false),
        ] {
            let stats = ContentStats {
                content_class: crate::ContentClass::CameraVideo,
                content_profile: ContentProfile::HighTexture,
                repeat_ratio: 0.0, spatial_gradient: 10.0, smooth64_ratio: 0.2,
                temporal_sad: motion,
            };
            let table = preset.video_tuning(6, width, height, stats, adaptive);
            assert_eq!(table.uses_anchor_only_history(), enabled);
            assert_eq!(table.values["R110_LEAF_QP"] == "4", enabled);
        }
    }

    #[test]
    fn balanced_restores_search_only_for_hd_camera_profiles() {
        for (preset, speed, profile, width, height, refs, bands, tmvp) in [
            (Preset::Balanced, Some(5), ContentProfile::HighTexture, 1280, 720, "2", "4,15", true),
            (Preset::Balanced, Some(5), ContentProfile::StandardCamera, 720, 1280, "2", "6,15", true),
            (Preset::Balanced, Some(5), ContentProfile::HighTexture, 1920, 1080, "2", "6,7", true),
            (Preset::Balanced, Some(5), ContentProfile::ScreenRecording, 1280, 720, "2", "4,7", true),
            (Preset::Balanced, Some(5), ContentProfile::HighTexture, 960, 540, "2", "3,7", true),
            (Preset::Fast, None, ContentProfile::HighTexture, 1280, 720, "1", "4,15", false),
            (Preset::High, None, ContentProfile::HighTexture, 1280, 720, "2", "2,7", true),
        ] {
            let stats = ContentStats {
                content_class: if profile == ContentProfile::ScreenRecording {
                    crate::ContentClass::ScreenRecording
                } else {
                    crate::ContentClass::CameraVideo
                },
                content_profile: profile,
                repeat_ratio: 0.0,
                spatial_gradient: 8.0,
                smooth64_ratio: 0.0,
                temporal_sad: 2.0,
            };
            let table = preset.video_tuning_with_speed(speed, 6, width, height, stats, false);
            let get = |key: &str| table.values.get(key).map(String::as_str);
            assert_eq!(get("R118_B_REFERENCES"), Some(refs));
            assert_eq!(get("R120_B_EXACT"), Some(if refs == "2" { "2" } else { "0" }));
            assert_eq!(get("R388_BANDS"), Some(bands));
            assert_eq!(get("R270_TMVP").is_some(), tmvp);
        }
    }

    #[test]
    fn fast_preset_sets_leaf_fast_knobs_and_bypasses_smooth_bokeh() {
        let bokeh = ContentStats {
            content_class: crate::ContentClass::CameraVideo,
            content_profile: ContentProfile::SmoothBokeh,
            repeat_ratio: 0.0,
            spatial_gradient: 3.0,
            smooth64_ratio: 0.85,
            temporal_sad: 1.5,
        };
        let table = Preset::Fast.video_tuning(6, 720, 1280, bokeh, true);
        let get = |key: &str| table.values.get(key).map(String::as_str);
        assert_eq!(get("R250_CTU"), None);
        assert_eq!(get("R407_B_COMPOUND_SWEEP_LIMIT"), Some("off"));
        assert_eq!(get("R117_B_INTER_ONLY"), Some("1"));
        assert_eq!(get("R490_MIN_CU16_ROLES"), Some("8"));
        assert_eq!(get("R490_RDOQ_ROLES"), Some("7"));
        assert_eq!(get("R491_RSKIP"), Some("18,1,14"));
        assert_eq!(get("R492_HEX_ME"), Some("2,12,off"));
        assert_eq!(get("R493_PSY_RD"), Some("44"));
        assert_eq!(get("R496_ROLE_RD_WEIGHT"), Some("7,6,8,10"));
        assert_eq!(get("R498_B_PYRAMID_QP"), Some("0,1,2,3"));
        assert_eq!(get("R494_WPP"), Some("auto"));
        assert_eq!(get("R495_METAL"), Some("auto"));
        assert_eq!(get("R388_BANDS"), Some("6,15"));
    }

    #[test]
    fn speed_ladder_spans_1_through_10_monotonically() {
        let stats = ContentStats {
            content_class: crate::ContentClass::CameraVideo,
            content_profile: ContentProfile::HighTexture,
            repeat_ratio: 0.0,
            spatial_gradient: 9.0,
            smooth64_ratio: 0.2,
            temporal_sad: 5.0,
        };
        let get = |s: u8, key: &str| {
            Preset::Balanced
                .video_tuning_with_speed(Some(s), 6, 1280, 720, stats, true)
                .values
                .get(key)
                .cloned()
        };
        assert_eq!(get(1, "R109_BSEARCH").as_deref(), Some("64"));
        assert_eq!(get(3, "R491_RSKIP").as_deref(), Some("0,0,0"));
        assert_eq!(get(3, "R492_HEX_ME").as_deref(), Some("0"));
        assert_eq!(get(3, "R250_CTU").as_deref(), Some("64"));
        assert_eq!(get(3, "R496_ROLE_RD_WEIGHT").as_deref(), Some("3,3,4,5"));
        assert_eq!(get(5, "R491_RSKIP").as_deref(), Some("0,0,0"));
        assert_eq!(get(6, "R109_BSEARCH").as_deref(), Some("64"));
        assert_eq!(get(6, "R117_B_INTER_ONLY").as_deref(), Some("0"));
        assert_eq!(get(6, "R118_B_REFERENCES").as_deref(), Some("2"));
        assert_eq!(get(6, "R250_CTU").as_deref(), Some("64"));
        assert_eq!(get(6, "R254_WIDE_ANCHOR").as_deref(), Some("2,16,7000,3200,13000,10000"));
        assert_eq!(get(6, "R496_ROLE_RD_WEIGHT").as_deref(), Some("4,3,5,6"));
        assert_eq!(get(6, "R498_B_PYRAMID_QP").as_deref(), Some("0,1,2,3"));
        assert_eq!(get(6, "R499_MAX_GOP_SPAN").as_deref(), Some("8"));
        assert_eq!(get(6, "R159_ANCHOR_SPLIT").as_deref(), Some("8,4,220,100,50,0,full"));
        assert_eq!(get(6, "R108_SKIP_B").as_deref(), Some("0"));
        assert_eq!(get(6, "R127_B_CONTRAST").as_deref(), Some("off"));
        assert_eq!(get(6, "R128_B_TILE_AQ").as_deref(), Some("off"));
        assert_eq!(get(6, "R128_B_CU_RATE").as_deref(), Some("6,3"));
        assert_eq!(get(6, "R108_AC").as_deref(), Some("65"));
        assert_eq!(get(7, "R109_BSEARCH").as_deref(), Some("24"));
        assert_eq!(get(7, "R496_ROLE_RD_WEIGHT").as_deref(), Some("5,4,6,8"));
        assert_eq!(get(7, "R128_B_CU_RATE").as_deref(), Some("3,3"));
        assert_eq!(get(7, "R108_AC").as_deref(), Some("65"));
        assert_eq!(get(7, "R490_MIN_CU16_ROLES"), None);
        assert_eq!(get(8, "R490_MIN_CU16_ROLES").as_deref(), Some("8"));
        assert_eq!(get(8, "R490_RDOQ_ROLES").as_deref(), Some("7"));
        assert_eq!(get(8, "R108_AC").as_deref(), Some("65"));
        assert_eq!(get(9, "R108_AC").as_deref(), Some("0"));
        assert_eq!(get(10, "R490_RDOQ_ROLES").as_deref(), Some("3"));
        assert_eq!(get(10, "R490_MIN_CU16_ROLES").as_deref(), Some("12"));
    }
}
