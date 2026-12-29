//! One lossy encode at a fixed λ: the frames of the source, in order, each planned against the
//! screen the decoder really has and parsed by `lzw::rd_parse`.
//!
//! Per frame:
//!
//! 1. An identical source frame may extend a prior Keep. After parsing, a different source
//!    frame that leaves every displayed colour word unchanged can also extend that picture.
//!    Background transfers only when the earlier rectangle clears the same opaque pixels.
//! 2. Every pixel gets a symbol class from the source and the screen. A transparent source pixel
//!    can only be T (the screen is transparent there, by the invariant below). A pixel whose
//!    screen is transparent can only be a colour. Any other pixel may be T, at the cost of the
//!    screen's error, or a colour. Showing the screen where it is more than an error ceiling off
//!    is not allowed: with 64 pixels per 8x8 block that keeps a block's error under the
//!    judge's worst-block floor whatever the λ.
//! 3. The frame's rectangle is the bounds of the pixels that must or clearly should be drawn (a
//!    colour is clearly cheaper than showing the screen), grown to cover the pixels the next
//!    frame needs transparent that this one has opaque. If there are any, the frame is disposed
//!    to Background and the next frame draws over a blank rectangle; otherwise Keep. (Previous,
//!    deferred disposal and skipping a different picture are later rungs.)
//! 4. The rectangle is parsed (`rd_parse`) and the screen advances by the indices emitted.
//!
//! Invariant: after each frame is shown, its pixels are opaque exactly where the source's are.
//! It follows by induction from the classes and the clear sets, and is checked on every frame:
//! a violation is a bug and the encode fails instead of returning bytes.
//!
//! The palette is global, with T as a real slot after the colours; the table written holds both.

use crate::analysis::{Analysis, DirtyTiles};
use crate::animation::{Animation, Block, PlayedDelay, Px};
use crate::lzw::rd_parse::{self, Field, Params, Scratch, Search, Tables, FREE, MUST_T, NO_T, V3};
use crate::lzw::{self};
use crate::palette::{self, LocalWork, PaletteTree, Prepared};
use crate::percept;
use crate::source::{Disposal, Rect};
use crate::write::{self, Layout, OutFrame};
use crate::{Compat, Effort, Stop};

/// λ on a fixed integer grid: `2^((index - 64) / 16)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct LambdaIndex(pub u16);

impl LambdaIndex {
    /// The index whose λ is 1.
    const UNIT: i32 = 64;
    /// The highest index of the grid (λ = 64): the search's infeasibility probe.
    pub(crate) const MAX: LambdaIndex = LambdaIndex(160);

    /// λ as `f32`. Built by repeated multiplication of the exact constant `2^(1/16)` in `f64`
    /// (IEEE arithmetic, no library function), so the value is the same on every platform.
    pub(crate) fn value(self) -> f32 {
        const STEP: f64 = 1.044_273_782_427_413_8;
        let exponent = i32::from(self.0) - Self::UNIT;
        let mut v = 1.0f64;
        for _ in 0..exponent.unsigned_abs() {
            if exponent > 0 {
                v *= STEP;
            } else {
                v /= STEP;
            }
        }
        v as f32
    }

    pub(crate) fn clamped(index: i32) -> LambdaIndex {
        LambdaIndex(index.clamp(0, i32::from(Self::MAX.0)) as u16)
    }
}

/// Share of a pixel's error handed on to its neighbours by dithering.
const DITHER_GAIN: f32 = 0.6;
/// A pixel the screen shows must be within this squared RGB error (summed over channels) of the
/// source: 64 such pixels stay under the 16 dB worst-block floor (MSE 1633 per channel over 192
/// values is 313,000).
const SCREEN_ERROR_CEILING: u32 = 1500;
/// A pixel whose screen is wrong enough that coding a colour saves this many bits-worth of
/// distortion (`λ · weighted error` beyond the palette's own) counts for the rectangle.
const DRAW_BITS: f32 = 24.0;
/// A pixel whose screen is wrong by no more than this many bits-worth of distortion
/// (`λ · weighted error`) keeps it: it can only be T.
const KEEP_BITS: f32 = 4.0;
/// A symbol that costs no more than this many bits of weighted distortion is free to the longest
/// match: the walk follows T and the nearest colours wherever the dictionary extends them.
const FREE_BITS: f32 = 0.5;
/// A pixel whose source moved by no more than this many bits-worth of distortion since the frame
/// before, away from motion, stays as it is through tolerance-based transparency.
const SETTLE_BITS: f32 = 8.0;
/// A settled pixel stays only while its screen error has grown by no more than this many
/// bits-worth beyond the error it was drawn with.
const SETTLE_SCREEN: f32 = 8.0;
/// A shown pixel over the error ceiling is repaired only when the table's nearest colour is
/// better than it by this ratio and floor (squared units of the x100 Oklab scale).
const RUIN_RATIO: f32 = 2.0;
const RUIN_FLOOR: f32 = 16.0;
/// A smaller table is coded for real when the bits it could save, times this, exceed the error
/// it adds (priced by λ).
const TABLE_SLACK: f32 = 6.0;
/// Quiet animation local tables often trade a small colour error for much narrower codes. The
/// surrogate cost undervalues that byte saving, so let the actual output judge settle the trade.
const QUIET_LOCAL_RATE_WEIGHT: f32 = 0.875;

fn opening_multiplier(quiet: bool, opaque_colours: usize, pixels: usize, frames: usize) -> f32 {
    if quiet {
        5.0
    } else if opaque_colours <= 64 && (4_096..=10_000).contains(&pixels) && frames > 1 {
        10.0
    } else {
        1.0
    }
}

pub(crate) fn search_for(effort: Effort) -> Search {
    match effort {
        Effort::Fast => Search::new(4, 16, 1),
        Effort::Normal => Search::new(8, 48, 4),
        Effort::Max => Search::new(16, 128, 8),
    }
}

/// What a probe needs besides λ.
pub(crate) struct Job<'a> {
    pub selected_error: bool,
    pub source: &'a Animation,
    pub analysis: &'a Analysis,
    pub tree: Option<&'a PaletteTree>,
    pub prepared: &'a Prepared,
    pub blocks: &'a [Block],
    pub compat: Compat,
    pub effort: Effort,
    pub stop: Option<&'a dyn Stop>,
}

/// One exact opaque colour has zero-error colour/T choices. A flat opaque frame learns
/// only its exact colour's runs; other colours have no dictionary extensions to win.
/// At most seven colours also excludes the alternate global-table search.
pub(crate) fn lambda_independent(job: &Job<'_>) -> bool {
    let prepared = job.prepared;
    let colours = &prepared.palette.colours;
    if colours.is_empty()
        || colours.len() > 7
        || job.analysis.rgb.len() != colours.len() + 1
        || prepared.k == 0
    {
        return false;
    }
    for id in 1..job.analysis.rgb.len() {
        let symbol = usize::from(prepared.shortlist[id * prepared.k]);
        if colours[symbol] != job.analysis.rgb[id]
            || prepared.nearest_d2[id] != 0.0
            || prepared.lab_f[id] != prepared.palette_f[symbol]
        {
            return false;
        }
    }
    if colours.len() == 1 {
        let colour = Px::rgb(colours[0]);
        return (0..job.source.frame_count()).all(|frame| {
            job.source
                .frame(frame)
                .expect("frame in range")
                .0
                .iter()
                .all(|&pixel| pixel.is_transparent() || pixel == colour)
        });
    }
    if job.effort == Effort::Normal
        && job.source.frame_count() == 2
        && !job.analysis.quiet
        && job.analysis.clears[0].is_none()
    {
        let first = job.source.frame(0).expect("in range").0;
        let second = job.source.frame(1).expect("in range").0;
        let width = job.analysis.width;
        // These large updates use the greedy global-table parse. Unchanged pixels
        // are forced T, while each updated pixel must draw the same exact colour
        // as the rest of its update. No other opaque colour can acquire a dictionary
        // extension in that frame.
        if wide_single_colour_update(first, std::iter::repeat(Px::TRANSPARENT), width)
            && wide_single_colour_update(second, first.iter().copied(), width)
        {
            return true;
        }
    }
    let mut previous: Option<(Px, [f32; 3])> = None;
    (0..job.source.frame_count()).all(|frame| {
        let pixels = job.source.frame(frame).expect("frame in range").0;
        let colour = pixels[0];
        let Some(id) = job
            .analysis
            .rgb
            .iter()
            .skip(1)
            .position(|&rgb| rgb == colour.to_rgb())
            .map(|id| id + 1)
        else {
            return false;
        };
        if colour.is_transparent() || !pixels.iter().all(|&pixel| pixel == colour) {
            return false;
        }
        let lab = prepared.lab_f[id];
        if let Some((before, old_lab)) = previous {
            if colour != before {
                let e: [f32; 3] = std::array::from_fn(|c| lab[c] - old_lab[c]);
                let error = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                let weight = f32::from(
                    *job.analysis.weight[frame]
                        .iter()
                        .min()
                        .expect("nonempty canvas"),
                ) * (1.0 / 255.0);
                if LambdaIndex(0).value() * weight * error <= SETTLE_BITS {
                    return false;
                }
            }
        }
        previous = Some((colour, lab));
        true
    })
}

fn wide_single_colour_update(
    pixels: &[Px],
    previous: impl Iterator<Item = Px>,
    width: usize,
) -> bool {
    let mut colour = None;
    let mut bounds = Bounds::default();
    for (at, (&pixel, old)) in pixels.iter().zip(previous).enumerate() {
        if pixel == old {
            continue;
        }
        if pixel.is_transparent()
            || colour.is_some_and(|c| c != pixel)
            || (!old.is_transparent()
                && percept::rgb_error2(old.to_rgb(), pixel.to_rgb()) <= SCREEN_ERROR_CEILING)
        {
            return false;
        }
        colour = Some(pixel);
        bounds.add(at % width, at / width);
    }
    bounds.rect().is_some_and(|rect| rect.area() > TRIAL_AREA)
}

/// The output frame and the source frames it stands for, with a hash of the picture it shows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moment {
    pub first: usize,
    pub last: usize,
    pub hash: [u64; 2],
    /// A Keep predecessor already proved the pixels outside this drawing.
    pub hash_region: Option<Rect>,
}

pub(crate) struct Encoded {
    pub bytes: Vec<u8>,
    pub moments: Vec<Moment>,
}

#[derive(Debug)]
pub(crate) enum Failure {
    Stopped,
    Internal(&'static str),
}

/// The two FNV-1a checksums of the even and odd pixel positions.
pub(crate) fn hash_pixels(mut words: impl Iterator<Item = u32>) -> [u64; 2] {
    const SEED: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let (mut even, mut odd) = (SEED, SEED);
    while let Some(word) = words.next() {
        even = (even ^ u64::from(word)).wrapping_mul(PRIME);
        let Some(word) = words.next() else { break };
        odd = (odd ^ u64::from(word)).wrapping_mul(PRIME);
    }
    [even, odd]
}

pub(crate) fn rect_pixels<T>(pixels: &[T], width: usize, rect: Rect) -> impl Iterator<Item = &T> {
    rect.rows().flat_map(move |y| {
        let row = y * width;
        &pixels[row + rect.left()..row + rect.right()]
    })
}

/// The bounds of the points added so far.
#[derive(Default)]
struct Bounds {
    found: Option<(usize, usize, usize, usize)>,
}

impl Bounds {
    fn add(&mut self, x: usize, y: usize) {
        self.found = Some(match self.found {
            None => (x, y, x, y),
            Some((l, t, r, b)) => (l.min(x), t.min(y), r.max(x), b.max(y)),
        });
    }

    fn rect(&self) -> Option<Rect> {
        self.found.map(|(l, t, r, b)| Rect {
            x: l as u16,
            y: t as u16,
            w: (r + 1 - l) as u16,
            h: (b + 1 - t) as u16,
        })
    }
}

/// A table a frame may be coded with, as the classes and the parse read it.
struct View<'a> {
    colours: &'a [[u8; 3]],
    /// Lab of each symbol, T last.
    palette_f: &'a [V3],
    shortlist: &'a [u8],
    nearest_d2: &'a [f32],
    k: usize,
}

impl View<'_> {
    fn t_symbol(&self) -> u8 {
        self.colours.len() as u8
    }

    fn min_code_size(&self) -> u8 {
        lzw::min_code_size(self.colours.len() + 1)
    }
}

/// The colours of a local table and their Lab.
type LocalColours = (Vec<[u8; 3]>, Vec<[f32; 3]>);

/// Where a pixel's class stands before a table is chosen.
const SRC_T: u8 = 0;
const NO_SCREEN: u8 = 1;
const SHOWN: u8 = 2;
const KEPT: u8 = 3;

/// The coded form of one frame under one table.
struct Coded {
    rect: Rect,
    data: Vec<u8>,
    indices: Vec<u8>,
    /// `bits + λ · distortion`, relative to showing the screen everywhere it can.
    cost: f32,
    /// Index of the local candidate, None for the global table.
    local: Option<usize>,
}

/// A full opaque Keep drawing does not need a transparent slot. Changing the
/// LZW alphabet requires remapping codes, not just a smaller descriptor value.
fn remove_unused_transparency(
    frame: &mut OutFrame,
    global: &[[u8; 3]],
    canvas: (u16, u16),
) -> bool {
    let table = frame.local.as_deref().unwrap_or(global);
    let Some(colours) = table.len().checked_sub(1) else {
        return false;
    };
    if frame.transparent != u8::try_from(colours).ok()
        || frame.transparent.is_none()
        || frame.disposal != Disposal::Keep
        || frame.rect != Rect::full(canvas.0, canvas.1)
    {
        return false;
    }
    let m = lzw::min_code_size(colours);
    let Some(data) = lzw::without_literal(&frame.data, frame.min_code_size, m, colours as u8)
    else {
        return false;
    };
    let candidate = OutFrame {
        rect: frame.rect,
        delay: frame.delay,
        disposal: frame.disposal,
        transparent: None,
        local: frame.local.as_ref().map(|table| table[..colours].to_vec()),
        min_code_size: m,
        data,
    };
    if candidate.wire_len() > frame.wire_len() {
        return false;
    }
    *frame = candidate;
    true
}

/// Local tables are tried only where the frame draws at most this many distinct colours.
pub(crate) const LOCAL_MAX_COLOURS: usize = 128;
/// Tiny rectangles can afford a larger frame-specific colour book. They are also where a
/// narrower local code size can repay the table even when the source has many colours.
pub(crate) const RICH_LOCAL_AREA: usize = 10_000;

fn local_colour_limit(area: usize, global_colours: usize) -> usize {
    if area <= RICH_LOCAL_AREA && global_colours > LOCAL_MAX_COLOURS {
        palette::MAX_PALETTE
    } else {
        LOCAL_MAX_COLOURS
    }
}
/// Frames whose drawn area is larger than this many pixels do not try local tables.
const TRIAL_AREA: usize = 150_000;
/// Canvas work for which four independent table-price walks fit the probe's memory budget.
pub(crate) const FOUR_TRIAL_CANVAS: usize = 200_000;
/// Frames whose drawn area is at most this many pixels code every table for real.
const FULL_AREA: usize = 40_000;
/// Most local tables tried per frame.
const LOCAL_MAX_TRIES: usize = 5;

/// Retained indices, packed data and palettes for every table in one fast frame's trial.
pub(crate) fn fast_trial_storage(pixels: u64) -> u64 {
    if pixels > FULL_AREA as u64 && pixels <= FOUR_TRIAL_CANVAS as u64 {
        (LOCAL_MAX_TRIES as u64 + 1) * (3 * pixels + 8192)
    } else {
        0
    }
}
/// Trial field vectors survive between tables and frames. Count their retained
/// capacity independently of the ordinary selected-frame scratch.
pub(crate) fn trial_buffer_storage(pixels: u64) -> u64 {
    if pixels <= FULL_AREA as u64 || pixels > FOUR_TRIAL_CANVAS as u64 {
        return 0;
    }
    let workers = if cfg!(feature = "parallel") { 4 } else { 1 };
    workers * (15 * pixels + std::mem::size_of::<TrialBuffers>() as u64)
}
/// Bound the second, fixed-index LZW walk so large probes keep their deadline headroom. The
/// selected rectangle is the only table reparsed; tiny payloads cannot repay another walk.
const FIXED_REPARSE_AREA: usize = 150_000;
const FIXED_REPARSE_MIN_BYTES: usize = 128;

fn row_bands(pixels: usize, frames: usize, effort: Effort, quiet: bool, rect: Rect) -> bool {
    effort == Effort::Normal
        && !quiet
        && frames >= 16
        && (40_001..=FIXED_REPARSE_AREA).contains(&pixels)
        && rect.area() >= 80_000
        && rect.h >= 64
}

/// Extra code-vector capacity while joining two selected-frame parses. The second
/// parser borrows an already reserved trial lane, including its retained planes.
pub(crate) fn band_merge_storage(pixels: u64, frames: u64, effort: Effort) -> u64 {
    if effort != Effort::Normal
        || frames < 16
        || !(40_001..=FIXED_REPARSE_AREA as u64).contains(&pixels)
    {
        return 0;
    }
    let deferred =
        cfg!(feature = "parallel") && crate::search::indexed_palette_shape(pixels, frames);
    (3 + u64::from(deferred)) * 2 * pixels
}

fn local_trial_sizes(sizes: &[usize], area: usize, pixels: usize) -> Vec<usize> {
    let skip = sizes.len().saturating_sub(LOCAL_MAX_TRIES);
    if area > FULL_AREA && pixels <= TRIAL_AREA && area * 2 >= pixels && sizes.len() - skip > 3 {
        // A large rectangle is trial-coded at every cut. Sample the small passing region and
        // the exact-colour end rather than all adjacent large tables, which are expensive and
        // usually nearly equivalent. Large canvases and sparse moving patches keep the full
        // ladder: their palettes can have a sharp optimum at an otherwise skipped cut.
        vec![sizes[skip + 1], sizes[skip + 2], *sizes.last().unwrap()]
    } else {
        sizes[skip..].to_vec()
    }
}

/// Animations of at most this many pixels over all frames may try smaller global tables.
const SMALL_WORK: usize = 4_000_000;
/// Pair global-table encodes only for compact clips. Larger canvases can already run
/// four local-table parses inside one encode, so pairing them would oversubscribe cores.
#[cfg(feature = "parallel")]
const PARALLEL_CUT_WORK: usize = 100_000;
/// Animations of more than this many pixels over all frames choose each code without a
/// lookahead: on the comparison corpus it was a quarter of the CPU of a large probe and moved
/// the bytes a search lands on by 0.2% in all, while the smallest files lost up to 13% without it.
const LOOKAHEAD_WORK: usize = 200_000;
/// A global table that takes at least this share (percent) of the output is worth cutting.
const TABLE_SHARE_PERCENT: usize = 15;

/// Inputs shared by independent quick local-table parses of one frame. Only the cost is used to
/// select the full-quality parse; the screen is advanced by that parse, never by a trial.
struct TrialInput<'a> {
    analysis: &'a Analysis,
    prepared: &'a Prepared,
    global: &'a View<'a>,
    ladder: &'a [(usize, Vec<[u8; 3]>)],
    counted: &'a [(u32, u64)],
    ids: &'a [u32],
    base: &'a [u8],
    classes: &'a [u8],
    screen_error: &'a [f32],
    error_raw: &'a [f32],
    ruin_rgb: &'a [bool],
    weight: &'a [f32],
    area: Option<Rect>,
    clears: Option<Rect>,
    width: usize,
    lambda: f32,
    k: usize,
    compat: Compat,
    stop: Option<&'a dyn Stop>,
    retain: bool,
}

struct TrialResult {
    cost: f32,
    encoded: Option<Box<TrialEncoding>>,
}

struct TrialEncoding {
    coded: Coded,
    table: Option<LocalColours>,
}

#[derive(Default)]
struct TrialBuffers {
    classes: Vec<u8>,
    ids: Vec<u32>,
    class: Vec<u8>,
    weight: Vec<f32>,
    error: Vec<f32>,
    indices: Vec<u8>,
}

fn reuse<T>(values: &mut Vec<T>, length: usize) {
    values.clear();
    values.reserve_exact(length);
}

fn trial_cost(
    input: &TrialInput<'_>,
    choice: usize,
    scratch: &mut Scratch,
    work: &mut LocalWork,
    buffers: &mut TrialBuffers,
) -> Result<TrialResult, Failure> {
    let local = choice.checked_sub(1);
    let fitted = local.map(|i| {
        work.fit(
            input.analysis,
            input.ladder[i].1.clone(),
            input.counted,
            input.k,
        )
    });
    let view = match &fitted {
        None => View {
            colours: input.global.colours,
            palette_f: input.global.palette_f,
            shortlist: input.global.shortlist,
            nearest_d2: input.global.nearest_d2,
            k: input.global.k,
        },
        Some(table) => View {
            colours: &table.palette.colours,
            palette_f: &table.palette_f,
            shortlist: &work.shortlist,
            nearest_d2: &work.nearest_d2,
            k: table.k,
        },
    };
    let params = Params {
        selected_error: false,
        lambda: input.lambda,
        gain: DITHER_GAIN,
        min_code_size: view.min_code_size(),
        t: view.t_symbol(),
        free_bits: FREE_BITS,
        eager_clear: input.compat == Compat::Conservative,
        search: Search::new(view.k, 16, 1),
    };
    let tables = Tables {
        lab: &input.prepared.lab_f,
        shortlist: view.shortlist,
        palette: view.palette_f,
    };
    let mut ephemeral = TrialBuffers::default();
    let buffers = if input.ids.len() <= FOUR_TRIAL_CANVAS {
        buffers
    } else {
        &mut ephemeral
    };
    let TrialBuffers {
        classes,
        ids: local_ids,
        class: local_class,
        weight: local_weight,
        error: local_error,
        indices,
    } = buffers;
    reuse(classes, input.classes.len());
    classes.extend_from_slice(input.classes);
    let mut draw = Bounds::default();
    if let Some(a) = input.area {
        for y in a.rows() {
            for x in a.left()..a.right() {
                let p = y * input.width + x;
                match input.base[p] {
                    NO_SCREEN => draw.add(x, y),
                    SHOWN => {
                        let id = input.ids[p] as usize;
                        let near = view.nearest_d2[id];
                        let ruined = input.ruin_rgb[p]
                            && (local.is_none()
                                || input.error_raw[p] > RUIN_RATIO * near + RUIN_FLOOR);
                        if ruined
                            || input.lambda * input.weight[p] * (input.error_raw[p] - near)
                                > DRAW_BITS
                        {
                            classes[p] = NO_T;
                            draw.add(x, y);
                        } else if input.lambda * input.screen_error[p] <= KEEP_BITS {
                            classes[p] = MUST_T;
                        } else {
                            classes[p] = FREE;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let rect = match (draw.rect(), input.clears) {
        (Some(a), Some(b)) => a.union(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => Rect {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        },
    };
    let rw = usize::from(rect.w);
    reuse(local_ids, rect.area());
    reuse(local_class, rect.area());
    reuse(local_weight, rect.area());
    reuse(local_error, rect.area());
    for y in rect.rows() {
        let row = y * input.width;
        let span = row + rect.left()..row + rect.right();
        local_ids.extend_from_slice(&input.ids[span.clone()]);
        local_class.extend_from_slice(&classes[span.clone()]);
        local_error.extend_from_slice(&input.screen_error[span.clone()]);
        local_weight.extend_from_slice(&input.weight[span]);
    }
    reuse(indices, rw * usize::from(rect.h));
    indices.resize(rw * usize::from(rect.h), 0);
    let field = Field {
        width: rw,
        ids: local_ids,
        class: local_class,
        weight: local_weight,
        screen_error: local_error,
    };
    let codes = rd_parse::parse_frame(scratch, &field, &tables, &params, input.stop, indices)
        .map_err(|_| Failure::Stopped)?;
    let data_len = lzw::packed_len(&codes, params.min_code_size);
    let mut distortion = 0f32;
    for (line, y) in rect.rows().enumerate() {
        for x in 0..rw {
            let symbol = indices[line * rw + x];
            if symbol == view.t_symbol() {
                continue;
            }
            let p = y * input.width + rect.left() + x;
            let i = line * rw + x;
            let target = input.prepared.lab_f[local_ids[i] as usize];
            let shown = view.palette_f[usize::from(symbol)];
            let e = [
                target[0] - shown[0],
                target[1] - shown[1],
                target[2] - shown[2],
            ];
            distortion += local_weight[i] * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            if input.base[p] != NO_SCREEN {
                distortion -= input.screen_error[p];
            }
        }
    }
    let mut bits = data_len as f32 * 8.0;
    if local.is_some() {
        bits += write::table_bytes(view.colours.len() + 1) as f32 * 8.0;
    }
    let rate_weight = if input.analysis.quiet && local.is_some() {
        QUIET_LOCAL_RATE_WEIGHT
    } else {
        1.0
    };
    let cost = rate_weight * bits + input.lambda * distortion;
    let encoded = input.retain.then(|| {
        let data = lzw::pack(&codes, params.min_code_size);
        debug_assert_eq!(data.len(), data_len);
        Box::new(TrialEncoding {
            coded: Coded {
                rect,
                data,
                indices: std::mem::take(indices),
                cost,
                local,
            },
            table: fitted.map(|table| (table.palette.colours, table.palette_f)),
        })
    });
    Ok(TrialResult { cost, encoded })
}

#[cfg(feature = "parallel")]
type TrialWorker<'a> = (&'a mut Scratch, &'a mut LocalWork, &'a mut TrialBuffers);

#[cfg(feature = "parallel")]
fn trial_costs(
    input: &TrialInput<'_>,
    count: usize,
    first: TrialWorker<'_>,
    second: TrialWorker<'_>,
    extra: Option<(TrialWorker<'_>, TrialWorker<'_>)>,
) -> Vec<Result<TrialResult, Failure>> {
    if let Some((third, fourth)) = extra {
        let choice = |at| if at == 0 { 0 } else { count - at };
        let mut costs = Vec::with_capacity(count);
        for at in (0..count).step_by(4) {
            let ((a, b), (c, d)) = rayon::join(
                || {
                    rayon::join(
                        || {
                            Some((
                                choice(at),
                                trial_cost(input, choice(at), first.0, first.1, first.2),
                            ))
                        },
                        || {
                            (at + 1 < count).then(|| {
                                (
                                    choice(at + 1),
                                    trial_cost(input, choice(at + 1), second.0, second.1, second.2),
                                )
                            })
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            (at + 2 < count).then(|| {
                                (
                                    choice(at + 2),
                                    trial_cost(input, choice(at + 2), third.0, third.1, third.2),
                                )
                            })
                        },
                        || {
                            (at + 3 < count).then(|| {
                                (
                                    choice(at + 3),
                                    trial_cost(input, choice(at + 3), fourth.0, fourth.1, fourth.2),
                                )
                            })
                        },
                    )
                },
            );
            costs.extend([a, b, c, d].into_iter().flatten());
        }
        costs.sort_unstable_by_key(|(choice, _)| *choice);
        return costs.into_iter().map(|(_, cost)| cost).collect();
    }
    let mut costs = Vec::with_capacity(count);
    for choice in (0..count).step_by(2) {
        if choice + 1 < count {
            let (a, b) = rayon::join(
                || trial_cost(input, choice, first.0, first.1, first.2),
                || trial_cost(input, choice + 1, second.0, second.1, second.2),
            );
            costs.push(a);
            costs.push(b);
        } else {
            costs.push(trial_cost(input, choice, first.0, first.1, first.2));
        }
    }
    costs
}

pub(crate) fn encode(job: &Job<'_>, lambda: LambdaIndex) -> Result<Encoded, Failure> {
    let small = job.analysis.width * job.analysis.height * job.analysis.frames() <= SMALL_WORK;
    let (mut best, mut best_cost) = encode_once(job, job.prepared, lambda, small)?;
    let global_colours = job.prepared.palette.colours.len();
    let table = write::table_bytes(global_colours + 1);
    if small && global_colours > 7 && table * 100 >= best.bytes.len() * TABLE_SHARE_PERCENT {
        // The table is a large part of what is written: a global table of fewer colours may
        // pay for what it loses. Reuse the caller's hoisted PaletteTree when available.
        let owned_tree;
        let tree = match job.tree {
            Some(tree) => tree,
            None => {
                owned_tree = PaletteTree::new(job.analysis, crate::palette::MAX_PALETTE);
                &owned_tree
            }
        };
        let cuts = [127usize, 63, 31, 15, 7];
        let trial = |cut| {
            if cut < global_colours {
                if let Some(smaller) = Prepared::with_cut(job.analysis, tree, job.prepared.k, cut) {
                    return Some(encode_once(job, &smaller, lambda, true));
                }
            }
            None
        };
        #[cfg(feature = "parallel")]
        let pair_cuts = job.analysis.width * job.analysis.height <= FULL_AREA
            && job.analysis.width * job.analysis.height * job.analysis.frames()
                <= PARALLEL_CUT_WORK
            && rayon::current_num_threads() >= 8;
        #[cfg(not(feature = "parallel"))]
        let pair_cuts = false;
        let mut index = 0;
        while index < cuts.len() {
            let pair = pair_cuts && index + 1 < cuts.len();
            #[cfg(feature = "parallel")]
            let (first, second) = if pair {
                rayon::join(|| trial(cuts[index]), || trial(cuts[index + 1]))
            } else {
                (trial(cuts[index]), None)
            };
            #[cfg(not(feature = "parallel"))]
            let (first, second) = (trial(cuts[index]), None);
            for result in [first, second].into_iter().flatten() {
                let (encoded, cost) = result?;
                if cost < best_cost {
                    best = encoded;
                    best_cost = cost;
                }
            }
            index += if pair { 2 } else { 1 };
        }
    }
    Ok(best)
}

/// A frame-specific-table candidate. Every frame must have a useful local palette; only then
/// can the GIF omit its global table. The caller judges the result against the ordinary search.
pub(crate) fn encode_local(job: &Job<'_>, lambda: LambdaIndex) -> Result<Option<Encoded>, Failure> {
    encode_once_with_local::<true>(job, job.prepared, lambda, true, true)
        .map(|result| result.map(|(encoded, _)| encoded))
}

/// One encode with the global table of `prepared`, and its cost: the bits written plus λ times
/// the distortion of every frame as shown (only measured when `measure`, else zero).
fn encode_once(
    job: &Job<'_>,
    prepared: &Prepared,
    lambda: LambdaIndex,
    measure: bool,
) -> Result<(Encoded, f32), Failure> {
    encode_once_with_local::<true>(job, prepared, lambda, measure, false)?
        .ok_or(Failure::Internal("ordinary table path unavailable"))
}

/// Do not move an identical-source run across the existing fast path's delay-overflow
/// boundary: that path skips parsing and measurement, while overflow emits a real frame.
fn hold_delay_fits(job: &Job<'_>, source_index: usize, previous: PlayedDelay) -> bool {
    let mut delay = u32::from(previous.centiseconds());
    for t in source_index..job.source.frame_count() {
        if t > source_index && (!job.analysis.identical[t] || job.analysis.clears[t].is_some()) {
            break;
        }
        delay += u32::from(
            job.source
                .frame(t)
                .expect("frame in range")
                .1
                .centiseconds(),
        );
        if delay > u32::from(u16::MAX) {
            return false;
        }
    }
    true
}

/// Stop at the first visible change. Busy frames need not compare every written pixel.
/// Transparent symbols leave the canvas alone; different indices may still draw equal RGB.
fn drawing_unchanged(
    rect: Rect,
    indices: &[u8],
    transparent: u8,
    colours: &[[u8; 3]],
    screen: &[u32],
    width: usize,
) -> bool {
    let rw = usize::from(rect.w);
    rect.rows().enumerate().all(|(line, y)| {
        indices[line * rw..(line + 1) * rw]
            .iter()
            .enumerate()
            .all(|(x, &symbol)| {
                symbol == transparent
                    || screen[y * width + rect.left() + x]
                        == Px::rgb(colours[usize::from(symbol)]).bits()
            })
    })
}

/// The caller has proved drawing `current` changed no displayed colour word. A prior
/// Keep therefore showed this same picture; only delay and disposal may need changing.
fn merge_display_hold(
    previous: &mut OutFrame,
    moment: &mut Moment,
    current: &OutFrame,
    source_index: usize,
    screen: &[u32],
    width: usize,
) -> bool {
    if previous.disposal != Disposal::Keep {
        return false;
    }
    let Some(delay) = previous.delay.merged(current.delay) else {
        return false;
    };
    match current.disposal {
        Disposal::Keep => {}
        Disposal::Background => {
            if previous.transparent.is_none()
                || !same_cleared_pixels(previous.rect, current.rect, screen, width)
            {
                return false;
            }
        }
        Disposal::Previous => return false,
    }
    previous.delay = delay;
    previous.disposal = current.disposal;
    moment.last = source_index;
    true
}

/// Two Background rectangles are interchangeable only when their symmetric difference
/// contains transparent pixels. Equality of bounds is sufficient, but not necessary.
fn same_cleared_pixels(a: Rect, b: Rect, screen: &[u32], width: usize) -> bool {
    if a == b {
        return true;
    }
    let union = a.union(b);
    union.rows().all(|y| {
        (union.left()..union.right()).all(|x| {
            let in_a = a.rows().contains(&y) && (a.left()..a.right()).contains(&x);
            let in_b = b.rows().contains(&y) && (b.left()..b.right()).contains(&x);
            in_a == in_b || screen[y * width + x] == 0
        })
    })
}

fn encode_once_with_local<const REUSE_FAST: bool>(
    job: &Job<'_>,
    prepared: &Prepared,
    lambda: LambdaIndex,
    measure: bool,
    local_only: bool,
) -> Result<Option<(Encoded, f32)>, Failure> {
    encode_once_inner::<REUSE_FAST, true>(job, prepared, lambda, measure, local_only)
}

fn encode_once_inner<const REUSE_FAST: bool, const JOIN_HOLDS: bool>(
    job: &Job<'_>,
    prepared: &Prepared,
    lambda: LambdaIndex,
    measure: bool,
    local_only: bool,
) -> Result<Option<(Encoded, f32)>, Failure> {
    encode_once_priced::<REUSE_FAST, JOIN_HOLDS, true>(job, prepared, lambda, measure, local_only)
}

fn encode_once_priced<const REUSE_FAST: bool, const JOIN_HOLDS: bool, const DISPOSE: bool>(
    job: &Job<'_>,
    prepared: &Prepared,
    lambda: LambdaIndex,
    measure: bool,
    local_only: bool,
) -> Result<Option<(Encoded, f32)>, Failure> {
    let trace_rd = std::env::var_os("TINYGIF_TRACE_RD").is_some();
    let started = crate::clock::Instant::now();
    let mut parse_time = std::time::Duration::ZERO;
    let mut fit_time = std::time::Duration::ZERO;
    let mut reparse_time = std::time::Duration::ZERO;
    let mut trial_time = std::time::Duration::ZERO;
    let mut parse_calls = 0u32;
    let analysis = job.analysis;
    let mut total_distortion = 0f32;
    let (width, height) = (analysis.width, analysis.height);
    let pixels = width * height;
    let lam = lambda.value();
    let static_spans = if job.effort == Effort::Fast
        && analysis.counts[0] == 0
        && analysis.clears.iter().all(Option::is_none)
    {
        analysis.weight_spans.as_deref()
    } else {
        None
    };

    let base_search = {
        let mut search = search_for(job.effort);
        search.k = prepared.k.min(search.k).max(1);
        if pixels * analysis.frames() > LOOKAHEAD_WORK {
            search.topk = 1;
        }
        search
    };
    // The shortlists were made for this effort's k.
    debug_assert_eq!(prepared.k, base_search.k);
    let params_for = |view: &View<'_>| {
        let mut search = base_search;
        search.k = view.k;
        Params {
            selected_error: job.selected_error,
            lambda: lam,
            gain: DITHER_GAIN,
            min_code_size: view.min_code_size(),
            t: view.t_symbol(),
            free_bits: FREE_BITS,
            eager_clear: job.compat == Compat::Conservative,
            search,
        }
    };
    let global = View {
        colours: &prepared.palette.colours,
        palette_f: &prepared.palette_f,
        shortlist: &prepared.shortlist,
        nearest_d2: &prepared.nearest_d2,
        k: prepared.k,
    };
    let book = analysis.rgb.len();
    let mut disposals = (DISPOSE && job.effort != Effort::Fast && analysis.frames() > 1)
        .then(|| crate::disposal::Planner::new(job.source, global.colours, job.effort));

    // What the decoder shows: the colour word of each canvas pixel (0: transparent) and its Lab.
    let mut screen = vec![0u32; pixels];
    let mut screen_lab = vec![[0f32; 3]; pixels];
    let mut base = vec![SRC_T; pixels];
    let mut class_full = vec![FREE; pixels];
    let mut screen_error_full = vec![0f32; pixels];
    let mut error_raw = vec![0f32; pixels];
    // The error each pixel had when it was last drawn.
    let mut drawn_error = vec![0f32; pixels];
    let mut weff = vec![0f32; pixels];
    let mut ruin_rgb = vec![false; pixels];
    let mut scratch = Scratch::new();
    let mut reparse: Option<lzw::FixedReparse> = None;
    let mut work = LocalWork::default();
    let mut trial_buffers = TrialBuffers::default();
    #[cfg(feature = "parallel")]
    let mut other_scratch: Option<Scratch> = None;
    #[cfg(feature = "parallel")]
    let mut other_work = LocalWork::default();
    #[cfg(feature = "parallel")]
    let mut other_buffers = TrialBuffers::default();
    #[cfg(feature = "parallel")]
    let mut third_scratch: Option<Scratch> = None;
    #[cfg(feature = "parallel")]
    let mut third_work = LocalWork::default();
    #[cfg(feature = "parallel")]
    let mut third_buffers = TrialBuffers::default();
    #[cfg(feature = "parallel")]
    let mut fourth_scratch: Option<Scratch> = None;
    #[cfg(feature = "parallel")]
    let mut fourth_work = LocalWork::default();
    #[cfg(feature = "parallel")]
    let mut fourth_buffers = TrialBuffers::default();
    let mut hist = vec![0u32; book];
    let mut touched: Vec<u32> = Vec::new();
    let mut local_ids: Vec<u32> = Vec::new();
    let mut local_class: Vec<u8> = Vec::new();
    let mut local_weight: Vec<f32> = Vec::new();
    let mut local_error: Vec<f32> = Vec::new();
    let mut frames: Vec<OutFrame> = Vec::with_capacity(analysis.frames());
    let mut moments: Vec<Moment> = Vec::with_capacity(analysis.frames());
    let trace_tables = std::env::var_os("TINYGIF_TRACE_TABLES").is_some();

    let mut pending: Option<Rect> = None;
    let mut runs = Vec::new();
    let opening = opening_multiplier(
        analysis.quiet,
        analysis.rgb.len().saturating_sub(1),
        pixels,
        analysis.frames(),
    );
    for t in 0..analysis.frames() {
        // Quiet animations reuse the opening canvas. Small indexed-looking animations can
        // also carry its unchanged pixels through many busy frames; a coarse first canvas
        // otherwise forces repairs well outside the actual moving rectangle.
        let lam = if t == 0 { lam * opening } else { lam };
        if job.stop.is_some_and(|stop| stop.should_stop()) {
            return Err(Failure::Stopped);
        }
        let delay: PlayedDelay = job.source.frame(t).expect("in range").1;

        // 1. A repeat of the picture before, with nothing to clear afterwards.
        if analysis.identical[t] && analysis.clears[t].is_none() {
            if let (Some(last), Some(moment)) = (frames.last_mut(), moments.last_mut()) {
                if last.disposal == Disposal::Keep {
                    if let Some(merged) = last.delay.merged(delay) {
                        last.delay = merged;
                        moment.last = t;
                        continue;
                    }
                }
            }
        }

        // 2. What the screen says about each pixel, whatever the table: pixels the source makes
        // transparent, pixels with nothing on the screen, pixels whose screen is close enough
        // to keep (T only, so the dictionary learns long runs of T: a greedy parse never
        // starts them, one T never beats one exact colour), and the rest, which a table
        // decides. The rest are the pixels the frame may draw.
        let ids = &analysis.ids[t];
        let weights = &analysis.weight[t];
        let mut area = Bounds::default();
        let changing = static_spans.filter(|_| t != 0);
        let tiles = analysis.dirty_tiles.as_ref().filter(|_| t != 0);
        // Decoded GIF rectangles bound this transition more tightly than the
        // animation-wide spans. Include the 3x3 weight filter and any repairs.
        let region = changing
            .filter(|_| tiles.is_none())
            .and_then(|_| job.source.structure())
            .map(|structure| {
                let (w, h) = job.source.canvas();
                let rect = crate::analysis::expanded_region(structure, t, Rect::full(w, h), 1);
                pending.map_or(rect, |previous| previous.union(rect))
            });
        let rows = region.map_or(0..height, |rect| rect.rows());
        for y in rows {
            let mut columns = changing.map_or(0..width, |spans| spans[y].clone());
            if let Some(rect) = region {
                columns.start = columns.start.max(rect.left());
                columns.end = columns.end.min(rect.right());
            }
            let ranges = if let Some(tiles) = tiles {
                if y % DirtyTiles::SIDE == 0 {
                    tiles.runs(t, y, width, pending, &mut runs);
                }
                runs.as_slice()
            } else {
                std::slice::from_ref(&columns)
            };
            for range in ranges {
                for x in range.clone() {
                    let p = y * width + x;
                    let id = ids[p] as usize;
                    weff[p] = f32::from(weights[p]) * (1.0 / 255.0);
                    if id == 0 {
                        base[p] = SRC_T;
                        class_full[p] = MUST_T;
                        screen_error_full[p] = 0.0;
                        continue;
                    }
                    let shown_word = screen[p];
                    if shown_word == 0 {
                        base[p] = NO_SCREEN;
                        class_full[p] = NO_T;
                        area.add(x, y);
                        continue;
                    }
                    let target = prepared.lab_f[id];
                    let shown = screen_lab[p];
                    let e = [
                        target[0] - shown[0],
                        target[1] - shown[1],
                        target[2] - shown[2],
                    ];
                    let weight = weff[p];
                    let error = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                    error_raw[p] = error;
                    screen_error_full[p] = weight * error;
                    let [r, g, b, _] = shown_word.to_le_bytes();
                    let rgb_error = percept::rgb_error2([r, g, b], analysis.rgb[id]);
                    ruin_rgb[p] = rgb_error > SCREEN_ERROR_CEILING;
                    let settled = t > 0 && analysis.quiet && {
                        let before = analysis.ids[t - 1][p] as usize;
                        before != 0 && {
                            let a = prepared.lab_f[before];
                            let d = [a[0] - target[0], a[1] - target[1], a[2] - target[2]];
                            // Nearby motion does not change an identical source pixel. Its existing
                            // distortion is still bounded against what was drawn below.
                            before == id
                                || (!analysis.moving[t][p]
                                    && lam * weight * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                                        <= SETTLE_BITS)
                        }
                    };
                    if (settled
                        && lam * weight * (error - drawn_error[p]).max(0.0) <= SETTLE_SCREEN)
                        || (!ruin_rgb[p] && lam * screen_error_full[p] <= KEEP_BITS)
                    {
                        base[p] = KEPT;
                        class_full[p] = MUST_T;
                    } else {
                        base[p] = SHOWN;
                        class_full[p] = FREE;
                        area.add(x, y);
                    }
                }
            }
        }
        // A KEPT pixel can only emit T. If its ID and weight stay fixed, the next
        // settling test still passes. Other pixels must be reconsidered even when
        // their source stops moving. Merged identical frames leave pending intact.
        if t != 0 {
            pending = area.rect();
        }

        // 3. The tables to try: the global one, and tables fitted to the colours the frame may
        // draw (a ladder of sizes, the fewest colours whose code and table are cheapest).
        let mut ladder: Vec<(usize, Vec<[u8; 3]>)> = Vec::new();
        let mut drawn_weight = 1.0f32;
        let mut counted: Vec<(u32, u64)> = Vec::new();
        {
            if let Some(a) = area.rect().filter(|a| a.area() <= TRIAL_AREA) {
                let local_limit = if local_only {
                    local_colour_limit(a.area(), global.colours.len())
                } else {
                    LOCAL_MAX_COLOURS
                };
                touched.clear();
                let mut too_many = false;
                drawn_weight = 0.0;
                let mut drawn_n = 0u32;
                'count: for y in a.rows() {
                    for p in y * width + a.left()..y * width + a.right() {
                        if base[p] == NO_SCREEN || base[p] == SHOWN {
                            let id = ids[p] as usize;
                            if hist[id] == 0 {
                                if touched.len() == local_limit {
                                    too_many = true;
                                    break 'count;
                                }
                                touched.push(id as u32);
                            }
                            hist[id] += 1;
                            drawn_weight += weff[p];
                            drawn_n += 1;
                        }
                    }
                }
                drawn_weight /= drawn_n.max(1) as f32;
                touched.sort_unstable();
                counted.clear();
                for &id in &touched {
                    counted.push((id, u64::from(hist[id as usize])));
                    hist[id as usize] = 0;
                }
                if !too_many && counted.len() >= 2 {
                    let tree = PaletteTree::of_ids(analysis, &counted, 255);
                    let distinct = tree.max_cut();
                    let mut sizes: Vec<usize> = (2..=8u32)
                        .map(|m| (1usize << m) - 1)
                        .filter(|&size| size < distinct && size < global.colours.len())
                        .collect();
                    if distinct < global.colours.len() {
                        sizes.push(distinct);
                    }
                    for size in local_trial_sizes(&sizes, a.area(), pixels) {
                        let colours = tree.palette(size);
                        if colours.len() >= 2 && ladder.iter().all(|(_, c)| *c != colours) {
                            ladder.push((size, colours));
                        }
                    }
                }
            }
        }

        if local_only && ladder.is_empty() {
            return Ok(None);
        }

        // 4. Code the frame with each table and keep the cheapest.
        let clears = analysis.clears[t];
        let mut best: Option<Coded> = None;
        let mut best_table: Option<LocalColours> = None;
        // With several tables to choose from, each is first coded by a quick parse and only the
        // cheapest by that is coded for real.
        let area_px = area
            .rect()
            .map_or(0, |a| usize::from(a.w) * usize::from(a.h));
        let several = !ladder.is_empty() && area_px <= TRIAL_AREA;
        let stage_trial = !local_only && several && area_px > FULL_AREA;
        // Coded for real, the global table goes first and decides which others are worth it.
        let trial_started = trace_rd.then(crate::clock::Instant::now);
        let mut queue: Vec<usize> = if local_only {
            (1..=ladder.len()).collect()
        } else if stage_trial {
            let input = TrialInput {
                analysis,
                prepared,
                global: &global,
                ladder: &ladder,
                counted: &counted,
                ids,
                base: &base,
                classes: &class_full,
                screen_error: &screen_error_full,
                error_raw: &error_raw,
                ruin_rgb: &ruin_rgb,
                weight: &weff,
                area: area.rect(),
                clears,
                width,
                lambda: lam,
                k: base_search.k,
                compat: job.compat,
                stop: job.stop,
                retain: REUSE_FAST
                    && job.effort == Effort::Fast
                    && base_search.budget == 16
                    && base_search.topk == 1
                    && fast_trial_storage(pixels as u64) != 0,
            };
            #[cfg(feature = "parallel")]
            let extra = (ladder.len() >= 2
                && pixels <= FOUR_TRIAL_CANVAS
                && rayon::current_num_threads() >= 8)
                .then(|| {
                    (
                        (
                            third_scratch.get_or_insert_with(Scratch::new),
                            &mut third_work,
                            &mut third_buffers,
                        ),
                        (
                            fourth_scratch.get_or_insert_with(Scratch::new),
                            &mut fourth_work,
                            &mut fourth_buffers,
                        ),
                    )
                });
            #[cfg(feature = "parallel")]
            let results = trial_costs(
                &input,
                ladder.len() + 1,
                (&mut scratch, &mut work, &mut trial_buffers),
                (
                    other_scratch.get_or_insert_with(Scratch::new),
                    &mut other_work,
                    &mut other_buffers,
                ),
                extra,
            );
            #[cfg(not(feature = "parallel"))]
            let results = (0..=ladder.len())
                .map(|choice| {
                    trial_cost(&input, choice, &mut scratch, &mut work, &mut trial_buffers)
                })
                .collect::<Vec<_>>();
            let mut results = results.into_iter().collect::<Result<Vec<_>, _>>()?;
            let costs: Vec<_> = results
                .iter()
                .enumerate()
                .map(|(choice, r)| (r.cost, choice))
                .collect();
            let pick = costs
                .iter()
                .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map_or(0, |c| c.1);
            if let Some(encoded) = results[pick].encoded.take() {
                if job.stop.is_some_and(|stop| stop.should_stop()) {
                    return Err(Failure::Stopped);
                }
                let TrialEncoding { coded, table } = *encoded;
                best = Some(coded);
                best_table = table;
                Vec::new()
            } else {
                vec![pick]
            }
        } else {
            vec![0]
        };
        if stage_trial {
            if let Some(started) = trial_started {
                trial_time += started.elapsed();
            }
        }
        let mut next_choice = 0;
        while next_choice < queue.len() {
            let choice = queue[next_choice];
            next_choice += 1;
            let local = choice.checked_sub(1);
            let fit_started = trace_rd.then(crate::clock::Instant::now);
            let fitted =
                local.map(|i| work.fit(analysis, ladder[i].1.clone(), &counted, base_search.k));
            if local.is_some() {
                if let Some(started) = fit_started {
                    fit_time += started.elapsed();
                }
            }
            let view = match &fitted {
                None => View {
                    colours: global.colours,
                    palette_f: global.palette_f,
                    shortlist: global.shortlist,
                    nearest_d2: global.nearest_d2,
                    k: global.k,
                },
                Some(table) => View {
                    colours: &table.palette.colours,
                    palette_f: &table.palette_f,
                    shortlist: &work.shortlist,
                    nearest_d2: &work.nearest_d2,
                    k: table.k,
                },
            };
            let mut params = params_for(&view);
            params.lambda = lam;
            let t_symbol = view.t_symbol();
            let tables = Tables {
                lab: &prepared.lab_f,
                shortlist: view.shortlist,
                palette: view.palette_f,
            };

            // The classes the table decides.
            let mut draw = Bounds::default();
            if let Some(a) = area.rect() {
                for y in a.rows() {
                    for x in a.left()..a.right() {
                        let p = y * width + x;
                        match base[p] {
                            NO_SCREEN => draw.add(x, y),
                            SHOWN => {
                                let id = ids[p] as usize;
                                let near = view.nearest_d2[id];
                                let weight = weff[p];
                                // A local table is coarser than the global one, so what it
                                // shows is judged against what it could do instead.
                                let ruined = ruin_rgb[p]
                                    && (local.is_none()
                                        || error_raw[p] > RUIN_RATIO * near + RUIN_FLOOR);
                                if ruined || lam * weight * (error_raw[p] - near) > DRAW_BITS {
                                    // So wrong that it is repaired: a long run of T would hide
                                    // the pixel's error in its average (the parse prices a
                                    // code per pixel).
                                    class_full[p] = NO_T;
                                    draw.add(x, y);
                                } else if lam * screen_error_full[p] <= KEEP_BITS {
                                    class_full[p] = MUST_T;
                                } else {
                                    class_full[p] = FREE;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            // The rectangle: what must or clearly should be drawn, grown to cover the pixels
            // the next frame needs transparent that this one has opaque.
            let rect = match (draw.rect(), clears) {
                (Some(a), Some(b)) => a.union(b),
                (Some(a), None) | (None, Some(a)) => a,
                // Nothing to draw: one pixel that can be T, at the corner.
                (None, None) => Rect {
                    x: 0,
                    y: 0,
                    w: 1,
                    h: 1,
                },
            };
            let (rw, rh) = (usize::from(rect.w), usize::from(rect.h));
            local_ids.clear();
            local_class.clear();
            local_weight.clear();
            local_error.clear();
            for y in rect.rows() {
                let row = y * width;
                let span = row + rect.left()..row + rect.right();
                local_ids.extend_from_slice(&ids[span.clone()]);
                local_class.extend_from_slice(&class_full[span.clone()]);
                local_error.extend_from_slice(&screen_error_full[span.clone()]);
                local_weight.extend_from_slice(&weff[span]);
            }
            let mut indices = vec![0u8; rw * rh];
            let field = Field {
                width: rw,
                ids: &local_ids,
                class: &local_class,
                weight: &local_weight,
                screen_error: &local_error,
            };
            let parse_started = trace_rd.then(crate::clock::Instant::now);
            let codes = if row_bands(pixels, analysis.frames(), job.effort, analysis.quiet, rect) {
                if trace_rd {
                    eprintln!(
                        "rd row bands frame={} lambda={} rect={},{},{}x{} seam={}",
                        t,
                        lambda.0,
                        rect.x,
                        rect.y,
                        rect.w,
                        rect.h,
                        usize::from(rect.y) + rh / 2
                    );
                }
                #[cfg(feature = "parallel")]
                let other = Some(other_scratch.get_or_insert_with(Scratch::new));
                #[cfg(not(feature = "parallel"))]
                let other = None;
                rd_parse::parse_two_bands(
                    &mut scratch,
                    other,
                    &field,
                    &tables,
                    &params,
                    job.stop,
                    &mut indices,
                )
            } else {
                rd_parse::parse_frame(
                    &mut scratch,
                    &field,
                    &tables,
                    &params,
                    job.stop,
                    &mut indices,
                )
            }
            .map_err(|_| Failure::Stopped)?;
            if let Some(started) = parse_started {
                parse_time += started.elapsed();
                parse_calls += 1;
            }
            let data = lzw::pack(&codes, params.min_code_size);

            // Cost against showing the screen: the bytes (and the table), and the error of
            // every colour drawn over a screen that was shown.
            let mut distortion = 0f32;
            // No competing table means this cost cannot affect the chosen frame. The total
            // displayed distortion, when needed for a global-table trial, is measured below.
            if several {
                for (line, y) in rect.rows().enumerate() {
                    for x in 0..rw {
                        let symbol = indices[line * rw + x];
                        if symbol == t_symbol {
                            continue;
                        }
                        let p = y * width + rect.left() + x;
                        let i = line * rw + x;
                        let target = prepared.lab_f[local_ids[i] as usize];
                        let shown = view.palette_f[usize::from(symbol)];
                        let e = [
                            target[0] - shown[0],
                            target[1] - shown[1],
                            target[2] - shown[2],
                        ];
                        distortion += local_weight[i] * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                        if base[p] != NO_SCREEN {
                            distortion -= screen_error_full[p];
                        }
                    }
                }
            }
            let mut bits = data.len() as f32 * 8.0;
            if local.is_some() {
                bits += write::table_bytes(view.colours.len() + 1) as f32 * 8.0;
            }
            let rate_weight = if analysis.quiet && local.is_some() {
                QUIET_LOCAL_RATE_WEIGHT
            } else {
                1.0
            };
            let cost = rate_weight * bits + lam * distortion;
            if trace_tables {
                eprintln!(
                    "frame {} lambda {} table {} colours {} lzw {} distortion {:.2} cost {:.2}",
                    t + 1,
                    lambda.0,
                    if local.is_some() { "local" } else { "global" },
                    view.colours.len(),
                    data.len(),
                    distortion,
                    cost
                );
            }
            if choice == 0 && several {
                // A table of fewer colours can save at most the narrower codes (and costs its
                // fit error and its own table): skip those that cannot win by a wide margin.
                let n_codes = codes.len() as u32;
                let width_sum =
                    |m: u8| -> f32 { (0..n_codes).map(|i| f32::from(lzw::code_width(m, i))).sum() };
                let m_global = view.min_code_size();
                let d_global: f32 = counted
                    .iter()
                    .map(|&(id, n)| n as f32 * view.nearest_d2[id as usize])
                    .sum::<f32>()
                    * drawn_weight;
                for (i, (_, colours)) in ladder.iter().enumerate() {
                    let m_local = lzw::min_code_size(colours.len() + 1);
                    let saving = bits * (1.0 - width_sum(m_local) / width_sum(m_global).max(1.0))
                        - write::table_bytes(colours.len() + 1) as f32 * 8.0;
                    let d_local = palette::fit_error(analysis, colours, &counted) * drawn_weight;
                    if trace_tables {
                        eprintln!(
                            "frame {} local prefilter colours {} saving {:.2} fit_delta {:.2} allowed {}",
                            t + 1,
                            colours.len(),
                            saving,
                            lam * (d_local - d_global),
                            lam * (d_local - d_global) < saving * TABLE_SLACK
                        );
                    }
                    if lam * (d_local - d_global) < saving * TABLE_SLACK {
                        queue.push(i + 1);
                    }
                }
            }
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                best = Some(Coded {
                    rect,
                    data,
                    indices,
                    cost,
                    local,
                });
                best_table = fitted
                    .as_ref()
                    .map(|f| (f.palette.colours.clone(), f.palette_f.clone()));
            }
        }
        let mut coded = best.expect("the global table is always tried");
        let (colours_used, palette_used): (&[[u8; 3]], &[V3]) = match &best_table {
            None => (global.colours, global.palette_f),
            Some((colours, palette_f)) => (colours, palette_f),
        };
        let t_symbol = colours_used.len() as u8;
        // A quiet animation can spend much of a narrow palette's payload on
        // its opening canvas. Give that single frame the larger workspace bound.
        let reparse_limit = if t == 0
            && analysis.frames() > 1
            && analysis.quiet
            && job.effort != Effort::Fast
            && colours_used.len() < 16
        {
            FOUR_TRIAL_CANVAS
        } else {
            FIXED_REPARSE_AREA
        };
        if coded.indices.len() <= reparse_limit && coded.data.len() >= FIXED_REPARSE_MIN_BYTES {
            let reparse_started = trace_rd.then(crate::clock::Instant::now);
            let repacked = reparse.get_or_insert_with(lzw::FixedReparse::new).pack(
                &coded.indices,
                t_symbol,
                lzw::min_code_size(colours_used.len() + 1),
                if job.compat == Compat::Conservative {
                    lzw::ClearPolicy::Eager
                } else {
                    lzw::ClearPolicy::Retroactive
                },
            );
            if let Some(started) = reparse_started {
                reparse_time += started.elapsed();
            }
            if repacked.len() < coded.data.len() {
                if trace_tables {
                    eprintln!(
                        "frame {} fixed reparse {} -> {}",
                        t + 1,
                        coded.data.len(),
                        repacked.len()
                    );
                }
                coded.data = repacked;
            }
        }
        let rect = coded.rect;
        let (rw, _) = (usize::from(rect.w), usize::from(rect.h));
        let disposal = if clears.is_some() {
            Disposal::Background
        } else {
            Disposal::Keep
        };
        let min_code_size = lzw::min_code_size(colours_used.len() + 1);
        let frame = OutFrame {
            rect,
            delay,
            disposal,
            transparent: Some(t_symbol),
            local: coded.local.map(|_| {
                let mut table = colours_used.to_vec();
                table.push([0, 0, 0]);
                table
            }),
            min_code_size,
            data: coded.data,
        };

        let unchanged = JOIN_HOLDS
            && frames
                .last()
                .is_some_and(|last| last.disposal == Disposal::Keep)
            && drawing_unchanged(rect, &coded.indices, t_symbol, colours_used, &screen, width);
        // Retain all ordinary RGB/Lab/error updates, even when the RGB words are equal.
        // The displayed picture is the same, but later classification consumes this state.
        for (line, y) in rect.rows().enumerate() {
            let row = y * width + rect.left();
            for (x, &symbol) in coded.indices[line * rw..(line + 1) * rw].iter().enumerate() {
                if symbol != t_symbol {
                    let colour = Px::rgb(colours_used[usize::from(symbol)]).bits();
                    screen[row + x] = colour;
                    let target = prepared.lab_f[ids[row + x] as usize];
                    let shown = palette_used[usize::from(symbol)];
                    let e = [
                        target[0] - shown[0],
                        target[1] - shown[1],
                        target[2] - shown[2],
                    ];
                    drawn_error[row + x] = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
                    screen_lab[row + x] = palette_used[usize::from(symbol)];
                }
            }
        }
        // Keep leaves the previously checked display outside the next drawing.
        // Fast never reprices disposal or redraws a previously stored frame.
        let hash_region = (job.effort == Effort::Fast
            && pixels >= 8192
            && rect.area() <= pixels / 2
            && frames
                .last()
                .is_some_and(|last| last.disposal == Disposal::Keep))
        .then_some(rect);
        // It is opaque exactly where the source is. For an entirely opaque
        // source, the preceding Keep proves this outside the changed area.
        let broken = if let Some(region) = hash_region.filter(|_| analysis.counts[0] == 0) {
            rect_pixels(&screen, width, region).any(|&word| word == 0)
        } else {
            let mut broken = false;
            for p in 0..pixels {
                broken |= (screen[p] == 0) != (ids[p] == 0);
            }
            broken
        };
        if broken {
            return Err(Failure::Internal(
                "a frame's transparency differs from the source",
            ));
        }
        if t == 0 && (analysis.dirty_tiles.is_some() || static_spans.is_some()) {
            // Fully opaque opening, no clears. When the next source matches, its
            // error against the screen is exactly the error we just recorded.
            base.fill(KEPT);
            class_full.fill(MUST_T);
            for p in 0..pixels {
                screen_error_full[p] = weff[p] * drawn_error[p];
            }
        }
        if measure {
            for p in 0..pixels {
                if ids[p] != 0 {
                    let target = prepared.lab_f[ids[p] as usize];
                    let shown = screen_lab[p];
                    let e = [
                        target[0] - shown[0],
                        target[1] - shown[1],
                        target[2] - shown[2],
                    ];
                    total_distortion += weff[p] * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                }
            }
        }
        let joined = unchanged
            && frames
                .last_mut()
                .zip(moments.last_mut())
                .is_some_and(|(last, moment)| {
                    hold_delay_fits(job, t, last.delay)
                        && merge_display_hold(last, moment, &frame, t, &screen, width)
                });
        if !joined {
            frames.push(frame);
            moments.push(Moment {
                first: t,
                last: t,
                hash: match hash_region {
                    Some(region) => hash_pixels(rect_pixels(&screen, width, region).copied()),
                    None => hash_pixels(screen.iter().copied()),
                },
                hash_region,
            });
            if let Some(pricer) = &mut disposals {
                pricer.observe(&mut frames, &screen, job.compat, job.stop);
            }
        }
        if disposal == Disposal::Background {
            for y in rect.rows() {
                let row = y * width;
                screen[row + rect.left()..row + rect.right()].fill(0);
            }
        }
    }

    if let Some(pricer) = &mut disposals {
        pricer.finish(&mut frames, job.compat, job.stop);
    }
    let mut table = global
        .colours
        .iter()
        .copied()
        .chain([[0, 0, 0]])
        .collect::<Vec<_>>();
    // Disposal pricing must retain all its original choices. Only strip a
    // transparent slot after the final frame controls have been committed.
    for frame in &mut frames {
        remove_unused_transparency(frame, &table, job.source.canvas());
    }
    let last = table.len() - 1;
    if write::table_bytes(last) < write::table_bytes(table.len())
        && frames.iter().filter(|f| f.local.is_none()).all(|frame| {
            frame.transparent != Some(last as u8)
                && lzw::without_literal(
                    &frame.data,
                    frame.min_code_size,
                    frame.min_code_size,
                    last as u8,
                )
                .is_some()
        })
    {
        table.pop();
    }
    let all_local = frames.iter().all(|f| f.local.is_some());
    let layout = Layout {
        canvas: job.source.canvas(),
        repeat: job.source.repeat(),
        blocks: job.blocks,
        global: if all_local { None } else { Some(&table) },
    };
    let bytes = write::write(&layout, &frames);
    let cost = bytes.len() as f32 * 8.0 + lam * total_distortion;
    if trace_rd {
        eprintln!(
            "rd stages lambda {} colours {}: total={}us parse={}us calls={} fit={}us reparse={}us trial={}us frames={}",
            lambda.0,
            global.colours.len(),
            started.elapsed().as_micros(),
            parse_time.as_micros(),
            parse_calls,
            fit_time.as_micros(),
            reparse_time.as_micros(),
            trial_time.as_micros(),
            frames.len(),
        );
    }
    Ok(Some((Encoded { bytes, moments }, cost)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_full_canvas_encode_drops_the_unused_global_slot() {
        for colours in [4usize, 16, 64, 128] {
            let mut builder = Animation::builder(32, 16);
            let pixels: Vec<_> = (0..512)
                .map(|p| {
                    let i = p % colours;
                    Px::opaque(
                        ((i & 7) * 36) as u8,
                        (((i >> 3) & 7) * 36) as u8,
                        ((i >> 6) * 255) as u8,
                    )
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat: Compat::Default,
                effort: Effort::Normal,
                stop: None,
            };
            let encoded = encode(&job, LambdaIndex(160)).unwrap();
            crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();
            let mut reader = gif::DecodeOptions::new()
                .read_info(encoded.bytes.as_slice())
                .unwrap();
            assert_eq!(reader.global_palette().unwrap().len(), colours * 3);
            assert_eq!(reader.read_next_frame().unwrap().unwrap().transparent, None);
        }
    }

    #[test]
    fn unused_transparency_remaps_lzw_at_palette_boundaries_without_changing_indices() {
        for colours in [2usize, 4, 8, 16, 32, 64, 128] {
            let (w, h) = (250u16, 200u16);
            let mut random = 7u32;
            let indices: Vec<u8> = (0..usize::from(w) * usize::from(h))
                .map(|_| {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    (random as usize % colours) as u8
                })
                .collect();
            let mut table: Vec<_> = (0..colours)
                .map(|i| [i as u8, (i * 3) as u8, (i * 7) as u8])
                .collect();
            table.push([0, 0, 0]);
            let old_m = lzw::min_code_size(colours + 1);
            for clear in [
                lzw::ClearPolicy::Eager,
                lzw::ClearPolicy::Never,
                lzw::ClearPolicy::Retroactive,
            ] {
                let data = lzw::FixedReparse::new().pack(&indices, colours as u8, old_m, clear);
                let mut frame = OutFrame {
                    rect: Rect::full(w, h),
                    delay: PlayedDelay::from_centiseconds(5),
                    disposal: Disposal::Keep,
                    transparent: Some(colours as u8),
                    local: Some(table.clone()),
                    min_code_size: old_m,
                    data,
                };
                let old_wire = frame.wire_len();
                assert!(remove_unused_transparency(&mut frame, &[], (w, h)));
                assert_eq!(frame.transparent, None);
                assert_eq!(frame.min_code_size, lzw::min_code_size(colours));
                assert!(frame.wire_len() <= old_wire);
                let bytes = write::write(
                    &Layout {
                        canvas: (w, h),
                        repeat: crate::Repeat::Once,
                        blocks: &[],
                        global: None,
                    },
                    &[frame],
                );
                let mut reader = gif::DecodeOptions::new()
                    .read_info(bytes.as_slice())
                    .unwrap();
                assert_eq!(
                    reader.read_next_frame().unwrap().unwrap().buffer.as_ref(),
                    indices.as_slice()
                );
            }
        }
    }

    #[test]
    fn transparency_survives_used_literals_background_and_cropped_frames() {
        for (colours, used, disposal, canvas, transparent) in [
            (2usize, true, Disposal::Keep, (16u16, 16u16), 2u8),
            (4, true, Disposal::Keep, (16, 16), 4),
            (4, false, Disposal::Background, (16, 16), 4),
            (4, false, Disposal::Keep, (32, 32), 4),
            (4, false, Disposal::Keep, (16, 16), 0),
        ] {
            let mut indices: Vec<_> = (0..256).map(|i| (i % colours) as u8).collect();
            if used {
                indices[100] = colours as u8;
            }
            let m = lzw::min_code_size(colours + 1);
            let data =
                lzw::FixedReparse::new().pack(&indices, colours as u8, m, lzw::ClearPolicy::Eager);
            let mut frame = OutFrame {
                rect: Rect::full(16, 16),
                delay: PlayedDelay::from_centiseconds(5),
                disposal,
                transparent: Some(transparent),
                local: Some(vec![[0, 0, 0]; colours + 1]),
                min_code_size: m,
                data: data.clone(),
            };
            assert!(!remove_unused_transparency(&mut frame, &[], canvas));
            assert_eq!(frame.data, data);
            assert_eq!(frame.transparent, Some(transparent));
        }
    }

    #[test]
    fn picture_checksum_includes_the_last_unpaired_pixel() {
        let [even, odd] = hash_pixels([0, 1, 2, 3].into_iter());
        let [extra_even, same_odd] = hash_pixels([0, 1, 2, 3, 0].into_iter());
        assert_ne!(even, extra_even);
        assert_eq!(odd, same_odd);
        assert_ne!(
            hash_pixels([0, 1, 2, 3, 0].into_iter()),
            hash_pixels([0, 1, 2, 3, 4].into_iter())
        );
    }

    #[test]
    fn a_partial_picture_checksum_requires_its_exact_draw_rectangle() {
        let (width, height) = (128u16, 128u16);
        let original = vec![Px::opaque(15, 30, 45); usize::from(width) * usize::from(height)];
        let mut changed = original.clone();
        changed[0..8].fill(Px::opaque(230, 200, 30));
        let mut builder = Animation::builder(width, height);
        for frame in [original, changed] {
            builder
                .push_pixels(frame, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, search_for(Effort::Fast).k).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Fast,
            stop: None,
        };
        let (mut encoded, _) = encode_once(&job, &prepared, LambdaIndex(96), false).unwrap();
        assert!(encoded.moments[0].hash_region.is_none());
        assert!(encoded.moments[1].hash_region.is_some());
        crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();

        encoded.moments[1].hash_region.as_mut().unwrap().y += 1;
        assert_eq!(
            crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments),
            Err("a partial picture check has a different drawing or prior disposal")
        );
    }

    #[test]
    fn hold_disposals_compare_actual_cleared_pixels_exhaustively() {
        let rects: Vec<_> = (0..2u16)
            .flat_map(|y| {
                (y + 1..=2).flat_map(move |bottom| {
                    (0..4u16).flat_map(move |x| {
                        (x + 1..=4).map(move |right| Rect {
                            x,
                            y,
                            w: right - x,
                            h: bottom - y,
                        })
                    })
                })
            })
            .collect();
        for mask in 0..256 {
            let screen: [u32; 8] = std::array::from_fn(|p| {
                if mask & (1 << p) == 0 {
                    0
                } else {
                    p as u32 + 1
                }
            });
            for &a in &rects {
                for &b in &rects {
                    let clear = |rect: Rect| {
                        let mut after = screen;
                        for y in rect.rows() {
                            after[y * 4 + rect.left()..y * 4 + rect.right()].fill(0);
                        }
                        after
                    };
                    assert_eq!(
                        same_cleared_pixels(a, b, &screen, 4),
                        clear(a) == clear(b),
                        "mask={mask}, a={a:?}, b={b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn hold_merge_rejects_overflow_and_changed_endings_without_partial_mutation() {
        let full = Rect::full(3, 2);
        let one = Rect {
            x: 1,
            y: 0,
            w: 1,
            h: 1,
        };
        let frame = |rect, delay, disposal, transparent| OutFrame {
            rect,
            delay: PlayedDelay::from_centiseconds(delay),
            disposal,
            transparent,
            local: None,
            min_code_size: 2,
            data: vec![],
        };
        for (before, after, delay, transparent) in [
            (Disposal::Keep, Disposal::Background, 10, Some(1)),
            (Disposal::Background, Disposal::Keep, 10, Some(1)),
            (Disposal::Previous, Disposal::Keep, 10, Some(1)),
            (Disposal::Keep, Disposal::Previous, 10, Some(1)),
            (Disposal::Keep, Disposal::Keep, u16::MAX, Some(1)),
            (Disposal::Keep, Disposal::Background, 10, None),
        ] {
            let mut previous = frame(full, delay, before, transparent);
            let current = frame(one, 10, after, Some(1));
            let mut moment = Moment {
                first: 0,
                last: 2,
                hash: [17, 0],
                hash_region: None,
            };
            assert!(!merge_display_hold(
                &mut previous,
                &mut moment,
                &current,
                3,
                &[1; 6],
                3
            ));
            assert_eq!(previous.delay.centiseconds(), delay);
            assert_eq!(previous.disposal, before);
            assert_eq!((moment.first, moment.last, moment.hash), (0, 2, [17, 0]));
        }
        // Different bounds are safe when every extra pixel is already transparent.
        let mut previous = frame(full, 1, Disposal::Keep, Some(1));
        let current = frame(one, 0, Disposal::Background, Some(1));
        let mut moment = Moment {
            first: 0,
            last: 2,
            hash: [17, 0],
            hash_region: None,
        };
        assert!(merge_display_hold(
            &mut previous,
            &mut moment,
            &current,
            3,
            &[0, 7, 0, 0, 0, 0],
            3
        ));
        assert_eq!(previous.delay.centiseconds(), 20);
        assert_eq!(previous.disposal, Disposal::Background);
        assert_eq!((moment.first, moment.last, moment.hash), (0, 3, [17, 0]));
    }

    #[test]
    fn a_hold_cannot_shift_a_later_identical_run_across_delay_overflow() {
        let mut pixels: Vec<_> = (0..16 * 16)
            .map(|p| {
                if p % 2 == 0 {
                    Px::opaque(0, 0, 0)
                } else {
                    Px::opaque(255, 255, 255)
                }
            })
            .collect();
        let mut builder = Animation::builder(16, 16);
        builder
            .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(10))
            .unwrap();
        pixels[8 * 16 + 8] = Px::opaque(255, 0, 0);
        builder
            .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(65_520))
            .unwrap();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(10))
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, 1);
        let prepared = Prepared::with_cut(&analysis, &tree, 1, 1).unwrap();
        assert!(!analysis.identical[1] && analysis.identical[2]);
        for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
            for compat in [Compat::Default, Compat::Conservative] {
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                let (reference, reference_cost) =
                    encode_once_inner::<true, false>(&job, &prepared, LambdaIndex(64), true, false)
                        .unwrap()
                        .unwrap();
                let (actual, actual_cost) =
                    encode_once_inner::<true, true>(&job, &prepared, LambdaIndex(64), true, false)
                        .unwrap()
                        .unwrap();
                // Joining the first two delays alone fits. Joining the identical tail would
                // overflow and unnecessarily reparse/reprice what the reference skips.
                assert_eq!(actual.bytes, reference.bytes);
                assert_eq!(actual_cost.to_bits(), reference_cost.to_bits());
                assert_eq!(actual.moments.len(), 2);
                assert_eq!((actual.moments[1].first, actual.moments[1].last), (1, 2));
                crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments).unwrap();
            }
        }
    }

    #[test]
    fn displayed_holds_preserve_unmerged_rgba_time_clears_and_delay_overflow() {
        let mut builder = Animation::builder(19, 13).repeat(crate::Repeat::Infinite);
        let delays = [
            10,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            u16::MAX,
            2,
            10,
        ];
        for (t, delay) in delays.into_iter().enumerate() {
            builder
                .push_pixels(
                    (0..19 * 13)
                        .map(|p| {
                            let x = p % 19;
                            let y = p / 19;
                            if (6..10).contains(&t)
                                && (!(3..16).contains(&x) || !(2..11).contains(&y))
                                || (10..14).contains(&t)
                            {
                                return Px::TRANSPARENT;
                            }
                            let r = if p % 5 < 2 { 90 } else { 30 };
                            Px::opaque(r + (t % 2) as u8, 120, 150)
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(delay),
                )
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        assert!(!analysis.identical[1] && !analysis.identical[2]);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let canonical = |bytes: &[u8]| {
            let mut decoder = zengif::Decoder::new(
                std::io::Cursor::new(bytes),
                zengif::Limits::none(),
                &zengif::Unstoppable,
            )
            .unwrap();
            let mut spans: Vec<(Vec<[u8; 4]>, u64)> = Vec::new();
            for frame in decoder.decode_all().unwrap() {
                let rgba: Vec<_> = frame
                    .pixels
                    .iter()
                    .map(|p| {
                        if p.a == 0 {
                            [0; 4]
                        } else {
                            [p.r, p.g, p.b, p.a]
                        }
                    })
                    .collect();
                let delay = u64::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
                if let Some((last, held)) = spans.last_mut().filter(|(last, _)| *last == rgba) {
                    assert_eq!(*last, rgba);
                    *held += delay;
                } else {
                    spans.push((rgba, delay));
                }
            }
            spans
        };
        let mut joins = 0;
        let mut background_joins = 0;
        for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
            for compat in [Compat::Default, Compat::Conservative] {
                for cut in [3, palette::MAX_PALETTE] {
                    let prepared =
                        Prepared::with_cut(&analysis, &tree, search_for(effort).k, cut).unwrap();
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    for index in [0, 64, 160] {
                        let (reference, _) = encode_once_inner::<true, false>(
                            &job,
                            &prepared,
                            LambdaIndex(index),
                            true,
                            false,
                        )
                        .unwrap()
                        .unwrap();
                        let (actual, _) = encode_once_inner::<true, true>(
                            &job,
                            &prepared,
                            LambdaIndex(index),
                            true,
                            false,
                        )
                        .unwrap()
                        .unwrap();
                        assert!(
                            actual.bytes.len() <= reference.bytes.len(),
                            "{effort:?}, {compat:?}, cut={cut}, index={index}"
                        );
                        assert_eq!(
                            canonical(&actual.bytes),
                            canonical(&reference.bytes),
                            "{effort:?}, {compat:?}, cut={cut}, index={index}"
                        );
                        crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments)
                            .unwrap();
                        assert_eq!(actual.moments.first().unwrap().first, 0);
                        assert_eq!(
                            actual.moments.last().unwrap().last,
                            source.frame_count() - 1
                        );
                        joins += reference.moments.len() - actual.moments.len();
                        background_joins += actual
                            .moments
                            .iter()
                            .filter(|m| m.first < 5 && m.last >= 5)
                            .count();
                    }
                }
            }
        }
        assert!(joins > 0);
        assert!(background_joins > 0);
    }

    fn zen_frames(bytes: &[u8]) -> Vec<(Vec<[u8; 4]>, u16)> {
        let mut decoder = zengif::Decoder::new(
            std::io::Cursor::new(bytes),
            zengif::Limits::none(),
            &zengif::Unstoppable,
        )
        .unwrap();
        decoder
            .decode_all()
            .unwrap()
            .into_iter()
            .map(|f| {
                let rgba: Vec<_> = f
                    .pixels
                    .iter()
                    .map(|p| {
                        if p.a == 0 {
                            [0; 4]
                        } else {
                            [p.r, p.g, p.b, p.a]
                        }
                    })
                    .collect();
                (rgba, f.delay)
            })
            .collect::<Vec<_>>()
    }

    fn repeated_gif(bytes: &[u8]) -> Vec<u8> {
        let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
        let global = reader
            .global_palette()
            .map(|p| p.to_vec())
            .unwrap_or_default();
        let mut frames = Vec::new();
        while let Some(frame) = reader.read_next_frame().unwrap() {
            frames.push(frame.clone());
        }
        let mut output = Vec::new();
        {
            let mut writer =
                gif::Encoder::new(&mut output, reader.width(), reader.height(), &global).unwrap();
            for _ in 0..2 {
                for frame in &frames {
                    writer.write_frame(frame).unwrap();
                }
            }
        }
        output
    }

    #[test]
    fn priced_disposals_preserve_popups_alpha_and_actual_previous_canvases() {
        let endings = |bytes: &[u8]| {
            let mut reader = gif::DecodeOptions::new().read_info(bytes).unwrap();
            let mut result = Vec::new();
            while let Some(frame) = reader.read_next_frame().unwrap() {
                result.push(frame.dispose);
            }
            result
        };
        let mut previous_wins = 0;
        for (alpha, opaque_last) in [(false, false), (true, false), (true, true)] {
            let base: Vec<_> = (0..64 * 40)
                .map(|p| {
                    let (x, y) = (p % 64, p / 64);
                    if alpha && !(12..52).contains(&x) {
                        Px::TRANSPARENT
                    } else if (x * 13 + y * 7) % 11 < 5 {
                        Px::opaque(20, 65, 120)
                    } else {
                        Px::opaque(180, 215, 240)
                    }
                })
                .collect();
            let mut builder = Animation::builder(64, 40).repeat(crate::Repeat::Infinite);
            for (t, delay) in [10, 2, 10, 3, 65_535].into_iter().enumerate() {
                let mut picture = base.clone();
                if opaque_last && t == 4 {
                    for px in &mut picture {
                        if px.is_transparent() {
                            *px = Px::opaque(70, 80, 90);
                        }
                    }
                }
                if t == 1 || t == 3 {
                    for y in 5..27 {
                        for x in if t == 1 { 3..35 } else { 27..61 } {
                            picture[y * 64 + x] = if t == 1 {
                                Px::opaque(230, 20, 30)
                            } else {
                                Px::opaque(30, 200, 40)
                            };
                        }
                    }
                }
                builder
                    .push_pixels(picture, PlayedDelay::from_centiseconds(delay))
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    let (reference, _) = encode_once_priced::<true, true, false>(
                        &job,
                        &prepared,
                        LambdaIndex(160),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    let (actual, _) = encode_once_priced::<true, true, true>(
                        &job,
                        &prepared,
                        LambdaIndex(160),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    assert!(actual.bytes.len() <= reference.bytes.len());
                    assert_eq!(
                        zen_frames(&actual.bytes),
                        zen_frames(&reference.bytes),
                        "alpha={alpha}, {effort:?}, {compat:?}"
                    );
                    crate::verify::check_lossy(&actual.bytes, &source, &[], &actual.moments)
                        .unwrap();
                    assert!(zen_frames(&repeated_gif(&actual.bytes)) == zen_frames(&repeated_gif(&reference.bytes)),
                        "continuous repeats differ: alpha={alpha}, opaque_last={opaque_last}, {effort:?}, {compat:?}");
                    let disposal = endings(&actual.bytes);
                    if compat == Compat::Conservative {
                        assert!(!disposal.contains(&gif::DisposalMethod::Previous));
                    }
                    if effort == Effort::Fast {
                        assert_eq!(actual.bytes, reference.bytes);
                    }
                    if compat == Compat::Default && effort != Effort::Fast && !opaque_last {
                        previous_wins +=
                            usize::from(disposal.contains(&gif::DisposalMethod::Previous));
                        assert!(actual.bytes.len() < reference.bytes.len());
                    }
                }
            }
        }
        assert_eq!(previous_wins, 4);
    }

    #[test]
    fn disposal_pairs_preserve_random_masks_holds_and_repeated_state() {
        fn next(seed: &mut u64) -> usize {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed as usize
        }
        let mut seed = 0x8BAD_F00D_7135u64;
        let palette = [
            Px::opaque(15, 30, 65),
            Px::opaque(220, 235, 245),
            Px::opaque(235, 20, 35),
            Px::opaque(35, 200, 60),
        ];
        for case in 0..48 {
            let width = 1 + next(&mut seed) % 13;
            let height = 1 + next(&mut seed) % 9;
            let repeat = match case % 3 {
                0 => crate::Repeat::Once,
                1 => crate::Repeat::Times(2),
                _ => crate::Repeat::Infinite,
            };
            let mut builder = Animation::builder(width as u16, height as u16).repeat(repeat);
            let mut pixels = vec![Px::TRANSPARENT; width * height];
            for t in 0..4 + next(&mut seed) % 6 {
                if t == 0 || !next(&mut seed).is_multiple_of(4) {
                    for px in &mut pixels {
                        if next(&mut seed).is_multiple_of(3) {
                            *px = Px::TRANSPARENT;
                        } else {
                            *px = palette[next(&mut seed) % palette.len()];
                        }
                    }
                }
                if t == 0 {
                    pixels[0] = palette[0];
                }
                let delay = [0, 1, 2, 3, 10, u16::MAX][next(&mut seed) % 6];
                builder
                    .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(delay))
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            for effort in [Effort::Normal, Effort::Max] {
                let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    let (before, _) = encode_once_priced::<true, true, false>(
                        &job,
                        &prepared,
                        LambdaIndex(160),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    let (after, _) = encode_once_priced::<true, true, true>(
                        &job,
                        &prepared,
                        LambdaIndex(160),
                        true,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                    assert!(
                        after.bytes.len() <= before.bytes.len(),
                        "case={case}, {effort:?}, {compat:?}"
                    );
                    assert!(
                        zen_frames(&before.bytes) == zen_frames(&after.bytes),
                        "case={case}, {effort:?}, {compat:?}"
                    );
                    if repeat != crate::Repeat::Once {
                        assert!(
                            zen_frames(&repeated_gif(&before.bytes))
                                == zen_frames(&repeated_gif(&after.bytes)),
                            "repeated case={case}, {effort:?}, {compat:?}"
                        );
                    }
                    crate::verify::check_lossy(&after.bytes, &source, &[], &after.moments).unwrap();
                }
            }
        }
    }

    fn one_colour_masks(width: u16, height: u16, colour: Px) -> Animation {
        let mut builder = Animation::builder(width, height);
        for (frame, delay) in [1, 2, u16::MAX, 3, 100, 5].into_iter().enumerate() {
            let pixels = (0..usize::from(width) * usize::from(height))
                .map(|p| {
                    let opaque = match frame {
                        0 | 5 => true,
                        1 | 2 => (p * 137 + p / 7 * 31) % 11 < 6,
                        3 => false,
                        _ => p % usize::from(width) >= usize::from(width) / 2,
                    };
                    if opaque {
                        colour
                    } else {
                        Px::TRANSPARENT
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(delay))
                .unwrap();
        }
        builder.finish().unwrap()
    }

    #[test]
    fn one_exact_colour_preserves_every_lambda_and_both_parser_regimes() {
        for (width, height, colours, indices) in [
            (
                17,
                13,
                vec![
                    [0, 0, 0],
                    [255, 255, 255],
                    [25, 70, 110],
                    [13, 200, 41],
                    [254, 1, 128],
                ],
                (0..=LambdaIndex::MAX.0).collect::<Vec<_>>(),
            ),
            (
                201,
                201,
                vec![[0, 0, 0], [25, 70, 110]],
                vec![0, 64, 88, 112, 160],
            ),
        ] {
            for rgb in colours {
                let source = one_colour_masks(width, height, Px::rgb(rgb));
                let analysis = Analysis::new(&source);
                let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
                for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                    let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                    for compat in [Compat::Default, Compat::Conservative] {
                        let job = Job {
                            selected_error: false,
                            source: &source,
                            analysis: &analysis,
                            tree: Some(&tree),
                            prepared: &prepared,
                            blocks: &[],
                            compat,
                            effort,
                            stop: None,
                        };
                        assert!(lambda_independent(&job), "{rgb:?}");
                        let first = encode(&job, LambdaIndex(0)).unwrap();
                        crate::verify::check_lossy(&first.bytes, &source, &[], &first.moments)
                            .unwrap();
                        for &index in &indices {
                            let actual = encode(&job, LambdaIndex(index)).unwrap();
                            assert_eq!(
                                actual.bytes, first.bytes,
                                "{width}x{height}, {rgb:?}, {effort:?}, {compat:?}, lambda={index}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_single_colour_updates_preserve_the_greedy_parse() {
        let width = 401;
        let height = 401;
        let pixels = width * height;
        let red = Px::opaque(255, 0, 0);
        let yellow = Px::opaque(255, 255, 0);
        let first: Vec<_> = (0..pixels)
            .map(|at| {
                if at % width == width - 1 {
                    Px::TRANSPARENT
                } else {
                    red
                }
            })
            .collect();
        for (paint, corner, reusable) in [
            (yellow, yellow, true),
            (Px::opaque(254, 0, 0), Px::opaque(254, 0, 0), false),
            (yellow, Px::TRANSPARENT, false),
            (yellow, Px::opaque(0, 255, 0), false),
        ] {
            let mut second: Vec<_> = (0..pixels)
                .map(|at| if at % width == 0 { red } else { paint })
                .collect();
            second[1] = corner;
            let mut builder = Animation::builder(width as u16, height as u16);
            let delay = PlayedDelay::from_centiseconds(10);
            builder.push_pixels(first.clone(), delay).unwrap();
            builder.push_pixels(second, delay).unwrap();
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            let effort = Effort::Normal;
            let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
            for compat in [Compat::Default, Compat::Conservative] {
                let job = Job {
                    selected_error: false,
                    source: &source,
                    analysis: &analysis,
                    tree: Some(&tree),
                    prepared: &prepared,
                    blocks: &[],
                    compat,
                    effort,
                    stop: None,
                };
                assert_eq!(lambda_independent(&job), reusable);
                if reusable {
                    let baseline = encode(&job, LambdaIndex(0)).unwrap();
                    crate::verify::check_lossy(&baseline.bytes, &source, &[], &baseline.moments)
                        .unwrap();
                    for index in [40, 64, 84, 104, 128, 160] {
                        let actual = encode(&job, LambdaIndex(index)).unwrap();
                        assert_eq!(actual.bytes, baseline.bytes, "lambda={index}");
                    }
                }
            }
        }
    }

    #[test]
    fn flat_opaque_frames_preserve_every_lambda_with_small_exact_palettes() {
        for rgb in [
            vec![[255, 0, 0], [255, 255, 0]],
            vec![[255, 0, 0], [0, 0, 255], [0, 255, 0]],
            vec![
                [255, 0, 0],
                [255, 255, 0],
                [0, 0, 255],
                [0, 0, 0],
                [255, 255, 255],
                [0, 255, 255],
                [255, 0, 255],
            ],
        ] {
            for (width, height, indices) in [
                (17, 13, (0..=160).collect::<Vec<_>>()),
                (201, 201, vec![0, 64, 88, 112, 160]),
            ] {
                let mut builder = Animation::builder(width, height);
                for colour in rgb.iter().chain(rgb.iter().take(2)) {
                    builder
                        .push_pixels(
                            vec![Px::rgb(*colour); usize::from(width) * usize::from(height)],
                            PlayedDelay::from_centiseconds(10),
                        )
                        .unwrap();
                }
                let source = builder.finish().unwrap();
                let analysis = Analysis::new(&source);
                let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
                for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                    let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                    for compat in [Compat::Default, Compat::Conservative] {
                        let job = Job {
                            selected_error: false,
                            source: &source,
                            analysis: &analysis,
                            tree: Some(&tree),
                            prepared: &prepared,
                            blocks: &[],
                            compat,
                            effort,
                            stop: None,
                        };
                        assert!(lambda_independent(&job));
                        let first = encode(&job, LambdaIndex(0)).unwrap();
                        crate::verify::check_lossy(&first.bytes, &source, &[], &first.moments)
                            .unwrap();
                        for &index in &indices {
                            assert_eq!(encode(&job, LambdaIndex(index)).unwrap().bytes,first.bytes,"{width}x{height}, palette={}, {effort:?}, {compat:?}, lambda={index}",rgb.len());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_certificate_rejects_soft_changes_mixed_frames_and_large_palettes() {
        for (colours, mixed) in [
            (vec![[100, 100, 100], [101, 101, 101]], false),
            (vec![[255, 0, 0], [255, 255, 0]], true),
            (
                vec![
                    [255, 0, 0],
                    [255, 255, 0],
                    [0, 0, 255],
                    [0, 0, 0],
                    [255, 255, 255],
                    [0, 255, 255],
                    [255, 0, 255],
                    [128, 128, 128],
                ],
                false,
            ),
        ] {
            let mut builder = Animation::builder(16, 16);
            for rgb in &colours {
                builder
                    .push_pixels(
                        (0..256)
                            .map(|p| {
                                Px::rgb(if mixed && p % 2 == 0 {
                                    colours[0]
                                } else {
                                    *rgb
                                })
                            })
                            .collect(),
                        PlayedDelay::from_centiseconds(10),
                    )
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
            assert_eq!(prepared.palette.colours.len(), colours.len());
            assert!(prepared.nearest_d2.iter().all(|&d| d == 0.0));
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat: Compat::Default,
                effort: Effort::Normal,
                stop: None,
            };
            assert!(!lambda_independent(&job));
        }
    }

    #[test]
    fn lambda_independence_requires_exact_palette_and_original_pixels() {
        let source = one_colour_masks(17, 13, Px::opaque(25, 70, 110));
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
        let mut prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        let eligible = |prepared: &Prepared| {
            lambda_independent(&Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared,
                blocks: &[],
                compat: Compat::Default,
                effort: Effort::Normal,
                stop: None,
            })
        };
        assert!(eligible(&prepared));
        prepared.palette.colours[0][0] += 1;
        assert!(!eligible(&prepared));
        prepared.palette.colours[0][0] -= 1;
        prepared.palette_f[0][0] += 0.0625;
        assert!(!eligible(&prepared));
        prepared.palette_f[0][0] -= 0.0625;
        let different = one_colour_masks(17, 13, Px::opaque(26, 70, 110));
        assert!(!lambda_independent(&Job {
            selected_error: false,
            source: &different,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Normal,
            stop: None,
        }));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn four_way_local_trials_preserve_serial_output_for_short_and_full_ladders() {
        // Fifteen colours give three choices for four workers; 64 colours give six.
        for colours in [15, 64, 255] {
            let mut builder = Animation::builder(480, 360);
            for frame in 0..3 {
                let pixels = (0..360)
                    .flat_map(|y| {
                        (0..480).map(move |x| {
                            let moving =
                                frame > 0 && (20..280).contains(&x) && (30..230).contains(&y);
                            let id = ((x / 5 + y / 5 * 13 + if moving { frame * 17 } else { 0 })
                                % colours) as u8;
                            Px::opaque(
                                id.wrapping_mul(67),
                                id.wrapping_mul(137),
                                id.wrapping_mul(197),
                            )
                        })
                    })
                    .collect();
                builder
                    .push_pixels(pixels, PlayedDelay::from_centiseconds(10))
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let options = crate::Options::new(crate::Fidelity::Exact).effort(Effort::Normal);
            let encode = |threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        crate::tooling::Session::new(&source, &options)
                            .unwrap()
                            .encode_at(88)
                            .unwrap()
                    })
            };
            let serial = encode(1);
            for threads in [2, 8, 12] {
                assert_eq!(
                    serial,
                    encode(threads),
                    "colours={colours}, threads={threads}"
                );
            }
            let decoded = Animation::decode(&serial, crate::DecodeLimits::default()).unwrap();
            assert_eq!(decoded.canvas(), source.canvas());
            assert_eq!(decoded.frame_count(), source.frame_count());
        }
    }

    #[test]
    fn trial_buffers_reset_fields_keep_owned_results_and_bound_retention() {
        let resident = |b: &TrialBuffers| {
            b.classes.capacity()
                + 4 * b.ids.capacity()
                + b.class.capacity()
                + 4 * b.weight.capacity()
                + 4 * b.error.capacity()
                + b.indices.capacity()
        };
        for (width, height) in [(257u16, 193u16), (501, 401)] {
            let n = usize::from(width) * usize::from(height);
            let mut builder = Animation::builder(width, height);
            builder
                .push_pixels(
                    vec![Px::opaque(37, 82, 121); n],
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            let prepared = Prepared::new(&analysis, &tree, 4).unwrap();
            let global = View {
                colours: &prepared.palette.colours,
                palette_f: &prepared.palette_f,
                shortlist: &prepared.shortlist,
                nearest_d2: &prepared.nearest_d2,
                k: prepared.k,
            };
            let counted = [(1, n as u64)];
            let zero = vec![0.0; n];
            let weight = vec![1.0; n];
            let ruin = vec![false; n];
            let mut base = vec![NO_SCREEN; n];
            let mut classes = vec![NO_T; n];
            let full = Rect {
                x: 0,
                y: 0,
                w: width,
                h: height,
            };
            let mut buffers = TrialBuffers::default();
            let mut scratch = Scratch::new();
            let mut work = LocalWork::default();
            let mut owned: Option<Coded> = None;
            let mut saved: Option<(Vec<u8>, Vec<u8>)> = None;
            for step in 0..3 {
                if step > 0 {
                    base.fill(SHOWN);
                    classes.fill(MUST_T);
                    for y in 20..30 {
                        for x in 10..20 {
                            let p = y * usize::from(width) + x;
                            base[p] = NO_SCREEN;
                            classes[p] = NO_T;
                        }
                    }
                }
                let input = TrialInput {
                    analysis: &analysis,
                    prepared: &prepared,
                    global: &global,
                    ladder: &[],
                    counted: &counted,
                    ids: &analysis.ids[0],
                    base: &base,
                    classes: &classes,
                    screen_error: &zero,
                    error_raw: &zero,
                    ruin_rgb: &ruin,
                    weight: &weight,
                    area: Some(full),
                    clears: (step == 2).then_some(full),
                    width: usize::from(width),
                    lambda: 0.8,
                    k: prepared.k,
                    compat: Compat::Default,
                    stop: None,
                    retain: step > 0,
                };
                let reused = trial_cost(&input, 0, &mut scratch, &mut work, &mut buffers).unwrap();
                let cold = trial_cost(
                    &input,
                    0,
                    &mut Scratch::new(),
                    &mut LocalWork::default(),
                    &mut TrialBuffers::default(),
                )
                .unwrap();
                assert_eq!(reused.cost.to_bits(), cold.cost.to_bits());
                if let (Some(a), Some(b)) = (&reused.encoded, &cold.encoded) {
                    assert_eq!(a.coded.rect, b.coded.rect);
                    assert_eq!(a.coded.data, b.coded.data);
                    assert_eq!(a.coded.indices, b.coded.indices);
                }
                if let (Some(previous), Some((data, indices))) = (&owned, &saved) {
                    assert_eq!(&previous.data, data);
                    assert_eq!(&previous.indices, indices);
                }
                owned = reused.encoded.map(|encoded| encoded.coded);
                saved = owned
                    .as_ref()
                    .map(|coded| (coded.data.clone(), coded.indices.clone()));
                if n > FOUR_TRIAL_CANVAS {
                    assert_eq!(resident(&buffers), 0);
                } else {
                    assert!(resident(&buffers) <= 15 * n);
                }
            }
        }
    }

    #[test]
    fn table_trials_match_reencoding_with_clears_and_both_compatibility_modes() {
        for colours in [15, 64, 255] {
            let mut builder = Animation::builder(480, 360);
            for frame in 0..3 {
                builder
                    .push_pixels(
                        (0..360)
                            .flat_map(|y| {
                                (0..480).map(move |x| {
                                    if frame == 2 && !(20..440).contains(&x) {
                                        return Px::TRANSPARENT;
                                    }
                                    let moving = frame > 0
                                        && (20..280).contains(&x)
                                        && (30..230).contains(&y);
                                    let id =
                                        ((x / 5 + y / 5 * 13 + if moving { frame * 17 } else { 0 })
                                            % colours)
                                            as u8;
                                    Px::opaque(
                                        id.wrapping_mul(67),
                                        id.wrapping_mul(137),
                                        id.wrapping_mul(197),
                                    )
                                })
                            })
                            .collect(),
                        PlayedDelay::from_centiseconds(10),
                    )
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, palette::MAX_PALETTE);
            for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
                let prepared = Prepared::new(&analysis, &tree, search_for(effort).k).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let job = Job {
                        selected_error: false,
                        source: &source,
                        analysis: &analysis,
                        tree: Some(&tree),
                        prepared: &prepared,
                        blocks: &[],
                        compat,
                        effort,
                        stop: None,
                    };
                    for index in [0, 64, 112, 160] {
                        let (reference, cost) = encode_once_with_local::<false>(
                            &job,
                            &prepared,
                            LambdaIndex(index),
                            true,
                            false,
                        )
                        .unwrap()
                        .unwrap();
                        let (reused, reused_cost) = encode_once_with_local::<true>(
                            &job,
                            &prepared,
                            LambdaIndex(index),
                            true,
                            false,
                        )
                        .unwrap()
                        .unwrap();
                        assert_eq!(
                            reused.bytes, reference.bytes,
                            "colours={colours},compat={compat:?},index={index}"
                        );
                        assert_eq!(reused_cost.to_bits(), cost.to_bits());
                        crate::verify::check_lossy(&reused.bytes, &source, &[], &reused.moments)
                            .unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn opening_boost_applies_to_reusable_medium_indexed_canvases_not_tiny_icons() {
        assert_eq!(opening_multiplier(false, 64, 60 * 132, 12), 10.0);
        assert_eq!(opening_multiplier(false, 65, 60 * 132, 12), 1.0);
        assert_eq!(opening_multiplier(false, 64, 48 * 68, 12), 1.0);
        assert_eq!(opening_multiplier(false, 64, 60 * 132, 1), 1.0);
        assert_eq!(opening_multiplier(true, 64, 60 * 132, 12), 5.0);
    }

    #[test]
    fn local_trials_sample_only_large_nearly_full_small_canvases() {
        let sizes = [3, 7, 15, 31, 63, 75];
        assert_eq!(local_trial_sizes(&sizes, 65_536, 65_536), [15, 31, 75]);
        assert_eq!(
            local_trial_sizes(&sizes, 39_999, 65_536),
            [7, 15, 31, 63, 75]
        );
        assert_eq!(
            local_trial_sizes(&sizes, 50_000, 921_600),
            [7, 15, 31, 63, 75]
        );
        assert_eq!(
            local_trial_sizes(&sizes, 50_000, 120_000),
            [7, 15, 31, 63, 75]
        );
        assert_eq!(local_trial_sizes(&sizes[..3], 65_536, 65_536), [3, 7, 15]);
    }

    #[test]
    fn rich_local_books_are_bounded_to_tiny_rectangles_with_large_global_tables() {
        assert_eq!(local_colour_limit(1_440, 255), palette::MAX_PALETTE);
        assert_eq!(
            local_colour_limit(RICH_LOCAL_AREA, 129),
            palette::MAX_PALETTE
        );
        assert_eq!(
            local_colour_limit(RICH_LOCAL_AREA + 1, 255),
            LOCAL_MAX_COLOURS
        );
        assert_eq!(local_colour_limit(1_440, 128), LOCAL_MAX_COLOURS);
    }

    #[test]
    fn tile_planning_matches_dense_probes_with_holds_and_unsettled_pixels() {
        let (w, h) = (385, 217);
        let mut builder = Animation::builder(w as u16, h as u16);
        let mut pixels = vec![Px::opaque(64, 75, 86); w * h];
        for t in 0..15 {
            // Alternating distant edits, a delay merge, a weak change and a partial tile.
            if t != 3 {
                let x = [15, 16, w - 1, 65, 120][t % 5];
                let y = [16, h - 1, 31][t % 3];
                pixels[y * w + x] = Px::opaque(65 + (t * 13) as u8, 75, 86);
            }
            builder
                .push_pixels(pixels.clone(), PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        check_sparse_probes(&source);
    }

    #[test]
    fn fast_frame_rectangles_match_full_scan_after_previous_disposal() {
        let (w, h) = (385, 217);
        let mut bytes = Vec::new();
        {
            let palette = [64, 75, 86, 65, 75, 86, 100, 75, 86, 210, 75, 86];
            let mut encoder = gif::Encoder::new(&mut bytes, w, h, &palette).unwrap();
            for t in 0..15 {
                let (left, top, width, height) = match t {
                    0 => (0, 0, w, h),
                    4 | 5 => (16, 16, 8, 9),
                    _ if t % 2 == 0 => (w - 5, h - 7, 5, 7),
                    _ => (t, 0, 9, 4),
                };
                let index = if t == 5 { 0 } else { (t % 4) as u8 };
                encoder
                    .write_frame(&gif::Frame {
                        left,
                        top,
                        width,
                        height,
                        delay: 5,
                        dispose: if t == 2 {
                            gif::DisposalMethod::Previous
                        } else {
                            gif::DisposalMethod::Keep
                        },
                        buffer: std::borrow::Cow::Owned(vec![
                            index;
                            usize::from(width)
                                * usize::from(height)
                        ]),
                        ..gif::Frame::default()
                    })
                    .unwrap();
            }
        }
        let source = Animation::decode(&bytes, crate::DecodeLimits::default()).unwrap();
        assert!(source.structure().is_some());
        check_sparse_probes(&source);
    }

    fn check_sparse_probes(source: &Animation) {
        let mut analysis = Analysis::new(source);
        assert!(analysis.dirty_tiles.is_some());
        let fast = Analysis::for_effort(source, Effort::Fast);
        assert!(fast.weight_spans.is_some() && fast.dirty_tiles.is_none());
        let probe = |a: &Analysis, effort| {
            let tree = PaletteTree::new(a, 4);
            let prepared = Prepared::with_cut(a, &tree, 4, 2).unwrap();
            let job = Job {
                selected_error: false,
                source,
                analysis: a,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat: Compat::Default,
                effort,
                stop: None,
            };
            let (encoded, cost) = encode_once(&job, &prepared, LambdaIndex(64), true).unwrap();
            crate::verify::check_lossy(&encoded.bytes, source, &[], &encoded.moments).unwrap();
            (encoded.bytes, cost.to_bits())
        };
        assert_eq!(probe(&fast, Effort::Fast), probe(&analysis, Effort::Fast));
        for effort in [Effort::Normal, Effort::Fast] {
            let sparse = probe(&analysis, effort);
            let tiles = analysis.dirty_tiles.take();
            let spans = analysis.weight_spans.take();
            assert_eq!(sparse, probe(&analysis, effort));
            analysis.weight_spans = spans;
            analysis.dirty_tiles = tiles;
        }
    }

    #[test]
    fn unchanged_pixels_near_motion_do_not_expand_the_repair_rectangle() {
        let mut first: Vec<_> = (0..256)
            .map(|p| {
                if p % 2 == 0 {
                    Px::opaque(0, 0, 0)
                } else {
                    Px::opaque(255, 255, 255)
                }
            })
            .collect();
        let mut builder = Animation::builder(16, 16);
        builder
            .push_pixels(first.clone(), PlayedDelay::from_centiseconds(10))
            .unwrap();
        first[8 * 16 + 8] = Px::opaque(255, 0, 0);
        builder
            .push_pixels(first, PlayedDelay::from_centiseconds(10))
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        assert!(analysis.quiet && analysis.moving[1][8 * 16 + 7]);
        // Force an inadequate palette so unchanged pixels have an observable repair cost.
        // This tests the rectangle decision, not admission by a perceptual judge.
        let tree = PaletteTree::new(&analysis, 1);
        let prepared = Prepared::with_cut(&analysis, &tree, 1, 1).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: Compat::Default,
            effort: Effort::Normal,
            stop: None,
        };
        // Inspect the repair rectangle before the separate display-hold compaction.
        let (encoded, _) =
            encode_once_inner::<true, false>(&job, &prepared, LambdaIndex(64), false, false)
                .unwrap()
                .unwrap();
        let shown = Animation::decode(&encoded.bytes, crate::DecodeLimits::default()).unwrap();
        assert_eq!(shown.frame_count(), 2);
        assert_eq!(
            shown.structure().unwrap().frames[1].rect,
            Rect {
                x: 8,
                y: 8,
                w: 1,
                h: 1
            }
        );
        crate::verify::check_lossy(&encoded.bytes, &source, &[], &encoded.moments).unwrap();
        // The one-colour palette draws the same colour even at the changed source pixel.
        let compact = encode(&job, LambdaIndex(64)).unwrap();
        assert_eq!(compact.moments.len(), 1);
        assert_eq!((compact.moments[0].first, compact.moments[0].last), (0, 1));
        assert_eq!(compact.moments[0].hash, encoded.moments[0].hash);
        assert_eq!(encoded.moments[0].hash, encoded.moments[1].hash);
        crate::verify::check_lossy(&compact.bytes, &source, &[], &compact.moments).unwrap();
    }

    #[test]
    fn lambda_grid() {
        assert_eq!(LambdaIndex(64).value(), 1.0);
        assert!((LambdaIndex(80).value() - 2.0).abs() < 1e-5);
        assert!((LambdaIndex(48).value() - 0.5).abs() < 1e-6);
        assert!((LambdaIndex(0).value() - 1.0 / 16.0).abs() < 1e-6);
        let mut last = 0.0;
        for k in 0..=160u16 {
            let v = LambdaIndex(k).value();
            assert!(v > last);
            last = v;
        }
        assert_eq!(LambdaIndex::clamped(-5), LambdaIndex(0));
        assert_eq!(LambdaIndex::clamped(1000), LambdaIndex::MAX);
    }
}
