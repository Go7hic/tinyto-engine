//! Exact mode: the smallest GIF whose playback is the source's, pixel for pixel and delay for
//! delay.
//!
//! The plan, per frame (what `gif_lossless.rs` did, now measured in real bytes where it guessed):
//!
//! 1. Neighbouring frames with the same picture become one frame with the delays added, when the
//!    sum fits a delay. Raw delays below 2 cs are normalized to 10 cs before merging, so the sum
//!    plays as long as the two did.
//! 2. The frame is stored in the rectangle of what differs from the screen the frames before
//!    leave. The first frame differs from the blank canvas, so it is cropped to its opaque
//!    pixels.
//! 3. The disposal is chosen by the bytes it takes (`plan`): every legal disposal is priced as the
//!    frame itself plus the next frame on the screen it leaves, by a one-parse estimate, and the
//!    best that beats `gif_lossless.rs`'s pick (`geometry::rule_of_thumb`: Keep unless something
//!    has to be cleared or another ending leaves the next frame clearly cheaper by a proxy) is
//!    encoded for real beside it. Where the two leave different screens they are followed side
//!    by side until they agree, and the shorter stretch is kept, so the result is never larger
//!    than the rule of thumb's alone.
//! 4. `frame::encode_frame` finds the smallest storage for that rectangle: table, transparent
//!    index, symbol mode and clear policy are all measured.
//! 5. When no table holds what the planned frame must draw (more than 256 colours), the source
//!    frame is replayed from `SourceStructure`. If even that fails for some frame, every source
//!    frame is replayed (`Mode::Transcode`), folding equal Keep holds while retaining other
//!    control boundaries. Decoded inputs also try this replay when planning succeeds, and keep
//!    the smaller file. This cannot fail for a decoded animation in the default tier.
//!
//! The screen is advanced with the target the frame was proven to draw, not with the stream the
//! frame was written as; `verify` decodes the finished bytes and compares.

mod frame;
mod geometry;
mod plan;
mod replay;
pub(crate) mod table;

use crate::animation::{Animation, Block, PlayedDelay, Px};
use crate::screen::Screen;
use crate::source::{Disposal, Rect};
use crate::write::{self, Layout, OutFrame};
use crate::{Compat, Stop};

use frame::Scratch;
use plan::{choose, Memory};
use replay::{replay, ReplayRequest};
use table::{GlobalTable, Usage, WordMap};

/// Lossless repair of an already-rendered lossy frame. The fixed global table keeps
/// its original slots; a reserved final slot is never entered as an opaque colour.
pub(crate) struct FrameRepair {
    global: GlobalTable,
    scratch: Scratch,
}

pub(crate) struct RepairRequest<'a> {
    pub target: &'a [Px],
    pub screen: &'a [Px],
    pub width: usize,
    pub rect: Rect,
    pub original: &'a OutFrame,
    pub allow_global: bool,
    pub compat: Compat,
    pub stop: Option<&'a dyn Stop>,
}

impl FrameRepair {
    pub(crate) fn new(colours: &[[u8; 3]]) -> Self {
        let mut index = WordMap::default();
        for (slot, &rgb) in colours.iter().enumerate() {
            index.entry(Px::rgb(rgb).bits()).or_insert(slot as u8);
        }
        let mut table = colours.to_vec();
        table.push([0, 0, 0]);
        Self {
            global: GlobalTable {
                colours: table,
                index,
            },
            scratch: Scratch::new(),
        }
    }

    pub(crate) fn encode(&mut self, request: RepairRequest<'_>) -> Option<OutFrame> {
        if request.stop.is_some_and(|stop| stop.should_stop()) {
            return None;
        }
        let result = frame::encode_frame(
            &frame::FrameRequest {
                target: request.target,
                screen: request.screen,
                width: request.width,
                rect: request.rect,
                delay: request.original.delay,
                disposal: request.original.disposal,
                force_t: true,
                global: request.allow_global.then_some(&self.global),
                compat: request.compat,
            },
            &mut self.scratch,
        )
        .ok()?;
        if request.stop.is_some_and(|stop| stop.should_stop()) {
            return None;
        }
        debug_assert_eq!(result.wire, result.frame.wire_len());
        Some(result.frame)
    }
}

/// A transparent target pixel cannot erase an opaque incoming pixel.
pub(crate) fn repair_bounds(target: &[Px], screen: &[Px], width: usize) -> Option<(Rect, usize)> {
    let change = geometry::difference(target, screen, width);
    change.drawable.then(|| {
        (
            change.bounds.rect().unwrap_or(Rect {
                x: 0,
                y: 0,
                w: 1,
                h: 1,
            }),
            change.changed,
        )
    })
}

pub(crate) struct Settings<'a> {
    pub compat: Compat,
    pub stop: Option<&'a dyn Stop>,
    pub(crate) compact_palette: bool,
    /// Tests: treat the planned storage of this step as impossible.
    #[cfg(test)]
    pub fail_plan_at: Option<usize>,
    /// Tests: go straight to replaying every source frame.
    #[cfg(test)]
    pub force_transcode: bool,
    /// Tests: isolate disposal planning from source replay when comparing planners.
    #[cfg(test)]
    pub plan_only: bool,
    #[cfg(test)]
    pub no_shared_replay: bool,
    #[cfg(test)]
    pub no_grouped_replay: bool,
    /// Tests: end every frame as `gif_lossless.rs` did (the rule of thumb, no byte pricing).
    #[cfg(test)]
    pub rule_of_thumb_only: bool,
    /// Tests: do not follow the rule of thumb's lineage beside a priced pick.
    #[cfg(test)]
    pub no_rival: bool,
    /// Tests: compare a reused real next-frame price with a fresh encoding.
    #[cfg(test)]
    pub no_real_reuse: bool,
    #[cfg(test)]
    pub real_reuses: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub pending_stops: std::sync::atomic::AtomicUsize,
}

impl<'a> Settings<'a> {
    pub(crate) fn new(compat: Compat, stop: Option<&'a dyn Stop>) -> Self {
        Settings {
            compat,
            stop,
            compact_palette: false,
            #[cfg(test)]
            fail_plan_at: None,
            #[cfg(test)]
            force_transcode: false,
            #[cfg(test)]
            plan_only: false,
            #[cfg(test)]
            no_shared_replay: false,
            #[cfg(test)]
            no_grouped_replay: false,
            #[cfg(test)]
            rule_of_thumb_only: false,
            #[cfg(test)]
            no_rival: false,
            #[cfg(test)]
            no_real_reuse: false,
            #[cfg(test)]
            real_reuses: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            pending_stops: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

/// Why `encode` produced no bytes.
#[derive(Debug)]
pub(crate) enum Failure {
    Stopped,
    Unrepresentable { frame: u32, colours: u32 },
    Internal(&'static str),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Plan,
    /// Replay source controls, folding equal Keep holds within the delay limit.
    Transcode,
}

/// A frame of the output: the source frames it shows (all with the same picture) and for how
/// long.
struct Step {
    first: usize,
    last: usize,
    delay: PlayedDelay,
}

/// Why a run did not finish.
enum Halt {
    Stopped,
    /// Irrevocable frame prefixes cannot fit below the caller's strict ceiling.
    TooLarge,
    /// Source frame `frame` has no storage: the colours it needs.
    Stuck {
        frame: usize,
        colours: u32,
    },
}

pub(crate) fn encode(
    source: &Animation,
    blocks: &[Block],
    settings: &Settings<'_>,
) -> Result<Vec<u8>, Failure> {
    encode_inner(source, blocks, settings, None)?
        .ok_or(Failure::Internal("an unbounded Exact run was capped"))
}

/// A feasible judged winner may bound Exact after its bytes have become irrevocable.
pub(crate) fn encode_competing(
    source: &Animation,
    blocks: &[Block],
    settings: &Settings<'_>,
    ceiling: &std::sync::atomic::AtomicUsize,
) -> Result<Option<Vec<u8>>, Failure> {
    encode_inner(source, blocks, settings, Some(ceiling))
}

fn encode_inner(
    source: &Animation,
    blocks: &[Block],
    settings: &Settings<'_>,
    ceiling: Option<&std::sync::atomic::AtomicUsize>,
) -> Result<Option<Vec<u8>>, Failure> {
    #[cfg(test)]
    if settings.force_transcode {
        return match run(source, blocks, settings, Mode::Transcode, None) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(Halt::Stopped) => Err(Failure::Stopped),
            Err(Halt::TooLarge) => Err(Failure::Internal("an unbounded Exact run was capped")),
            Err(Halt::Stuck { .. }) => Err(Failure::Internal("replay of the source failed")),
        };
    }
    let has_replay = source.structure().is_some();
    #[cfg(test)]
    let has_replay = has_replay && !settings.plan_only;
    let (planned, transcoded) = if has_replay {
        #[cfg(feature = "parallel")]
        {
            let (p, t) = rayon::join(
                || {
                    run(
                        source,
                        blocks,
                        settings,
                        Mode::Plan,
                        ceiling.map(Ceiling::Winner),
                    )
                },
                || run(source, blocks, settings, Mode::Transcode, None),
            );
            (p, Some(t))
        }
        #[cfg(not(feature = "parallel"))]
        {
            let p = run(
                source,
                blocks,
                settings,
                Mode::Plan,
                ceiling.map(Ceiling::Winner),
            );
            let t = if matches!(&p, Err(Halt::Stopped)) {
                None
            } else {
                Some(run(source, blocks, settings, Mode::Transcode, None))
            };
            (p, t)
        }
    } else {
        (
            run(
                source,
                blocks,
                settings,
                Mode::Plan,
                ceiling.map(Ceiling::Winner),
            ),
            None,
        )
    };
    let plan_capped = matches!(&planned, Err(Halt::TooLarge));
    let mut best = match planned {
        Ok(bytes) => Some(bytes),
        Err(Halt::Stopped) => return Err(Failure::Stopped),
        Err(Halt::TooLarge) => None,
        Err(Halt::Stuck { frame, colours }) if !has_replay => {
            return Err(Failure::Unrepresentable {
                frame: frame as u32,
                colours,
            });
        }
        Err(Halt::Stuck { .. }) => None,
    };
    if let Some(transcode_result) = transcoded {
        // Replaying source controls can preserve transparent matches that a new
        // rectangle plan loses. Table sharing at the end can shrink earlier
        // frames, so an intermediate replay prefix is not a safe byte bound.
        match transcode_result {
            Ok(bytes) => {
                if best.as_ref().is_none_or(|plan| bytes.len() < plan.len()) {
                    best = Some(bytes);
                }
            }
            Err(Halt::Stopped) => return Err(Failure::Stopped),
            Err(Halt::TooLarge) => {
                return Err(Failure::Internal("an unbounded Exact run was capped"));
            }
            Err(Halt::Stuck { frame, colours }) if best.is_none() => {
                if plan_capped {
                    return Ok(None);
                }
                // Conservative may reject source Previous controls even when
                // the independently planned representation is valid.
                let previous = source.structure().is_some_and(|structure| {
                    structure
                        .frames
                        .iter()
                        .any(|f| f.disposal == Disposal::Previous)
                });
                if settings.compat == Compat::Conservative && previous {
                    return Err(Failure::Unrepresentable {
                        frame: frame as u32,
                        colours,
                    });
                }
                return Err(Failure::Internal("replay of the source failed"));
            }
            Err(Halt::Stuck { .. }) => {}
        }
        if settings.compat == Compat::Default {
            if settings.stop.is_some_and(|stop| stop.should_stop()) {
                return Err(Failure::Stopped);
            }
            if let Some(original) = source.structure().and_then(|s| s.original.as_deref()) {
                if let Some(bytes) = write::source_packets(original, source.repeat(), blocks) {
                    if best.as_ref().is_none_or(|old| bytes.len() < old.len())
                        && (!plan_capped
                            || ceiling.is_none_or(|bound| {
                                bytes.len() < bound.load(std::sync::atomic::Ordering::Relaxed)
                            }))
                        && crate::verify::check(&bytes, source, blocks).is_ok()
                    {
                        best = Some(bytes);
                    }
                }
            }
            if settings.stop.is_some_and(|stop| stop.should_stop()) {
                return Err(Failure::Stopped);
            }
        }
    }
    // Only a capped plan is missing a completed candidate. A replay at or
    // above that cap cannot prove which unbounded candidate would have won.
    if plan_capped {
        best = best.filter(|bytes| {
            ceiling
                .is_none_or(|bound| bytes.len() < bound.load(std::sync::atomic::Ordering::Relaxed))
        });
    }
    Ok(best)
}

/// Palette-mapped builder input has no source structure to replay. Stop its Exact plan once
/// committed frame bytes alone prove it cannot beat `smaller_than`.
pub(crate) fn encode_smaller_than(
    source: &Animation,
    blocks: &[Block],
    settings: &Settings<'_>,
    smaller_than: usize,
) -> Result<Option<Vec<u8>>, Failure> {
    debug_assert!(source.structure().is_none());
    match run(
        source,
        blocks,
        settings,
        Mode::Plan,
        Some(Ceiling::Fixed(smaller_than)),
    ) {
        Ok(bytes) => Ok((bytes.len() < smaller_than).then_some(bytes)),
        Err(Halt::TooLarge) => Ok(None),
        Err(Halt::Stopped) => Err(Failure::Stopped),
        Err(Halt::Stuck { .. }) => Err(Failure::Internal("palette candidate could not be encoded")),
    }
}

/// Identical displayed frames, as far as delays allow. Source replay only folds
/// Keep holds: Background and Previous retain their original control boundaries.
fn merge_identical(source: &Animation, mode: Mode) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    for index in 0..source.frame_count() {
        let (pixels, delay) = source.frame(index).expect("index is in range");
        if let Some(last) = steps.last_mut() {
            // Keep cannot clear or restore incoming state. Equal opaque pixels
            // are already defined in this cycle; transparent pixels stay untouched.
            let may_hold = mode == Mode::Plan
                || source.structure().is_some_and(|s| {
                    s.frames[last.first].disposal == Disposal::Keep
                        && s.frames[index].disposal == Disposal::Keep
                });
            if may_hold && frame_of(source, last.first) == pixels {
                if let Some(merged) = last.delay.merged(delay) {
                    last.delay = merged;
                    last.last = index;
                    continue;
                }
            }
        }
        steps.push(Step {
            first: index,
            last: index,
            delay,
        });
    }
    steps
}

fn frame_of(source: &Animation, index: usize) -> &[Px] {
    source.frame(index).expect("index is in range").0
}

/// Whether any frame has a transparent pixel; without one Background is never worth it.
fn has_transparency(source: &Animation) -> bool {
    // For repeating animations the cycle state exists exactly when a source
    // picture exposes transparency. A one-shot source has no such state.
    if source.repeat() != crate::Repeat::Once {
        return source.cycle().is_some();
    }
    (0..source.frame_count()).any(|i| frame_of(source, i).iter().any(|p| p.is_transparent()))
}

struct Planner<'a> {
    source: &'a Animation,
    settings: &'a Settings<'a>,
    steps: &'a [Step],
    width: usize,
    allow_background: bool,
    trace: bool,
}

impl Planner<'_> {
    fn target(&self, step: usize) -> &[Px] {
        frame_of(self.source, self.steps[step].first)
    }

    fn next(&self, step: usize) -> Option<&[Px]> {
        self.steps
            .get(step + 1)
            .map(|s| frame_of(self.source, s.first))
    }

    fn legal(&self, step: usize, screen: &Screen) -> Vec<geometry::Ending> {
        if step + 1 == self.steps.len() {
            if let Some(cycle) = self.source.cycle().filter(|c| c.closed) {
                if let Some(clear) = cycle.clear {
                    let mut endings = geometry::legal_endings(
                        screen,
                        self.target(step),
                        None,
                        self.width,
                        self.allow_background,
                        false,
                    );
                    let ending = &mut endings[0];
                    ending.rect = ending.rect.union(clear);
                    ending.disposal = Disposal::Background;
                    let rect = ending.rect;
                    if step > 0
                        && self.settings.compat == Compat::Default
                        && cycle.transparent_end(screen.canvas())
                    {
                        endings.push(geometry::Ending {
                            disposal: Disposal::Previous,
                            rect,
                            next_cost: Some(0),
                        });
                    }
                    return endings;
                }
            }
        }
        geometry::legal_endings(
            screen,
            self.target(step),
            self.next(step),
            self.width,
            self.allow_background,
            step > 0 && self.settings.compat == Compat::Default,
        )
    }

    fn endings(&self, step: usize, screen: &Screen) -> Vec<geometry::Ending> {
        geometry::rule_of_thumb(&self.legal(step, screen))
    }

    fn cropped_first(&self, step: usize, rect: Rect) -> bool {
        let (w, h) = self.source.canvas();
        step == 0 && rect != Rect::full(w, h)
    }
}

/// What the frames of the first pass draw, per colour: the input of the global table.
fn collect_usage(
    planner: &Planner<'_>,
    mut palette_steps: Option<&mut WordMap<u16>>,
) -> WordMap<Usage> {
    let (w, h) = planner.source.canvas();
    let mut screen = Screen::new(w, h);
    let mut usage: WordMap<Usage> = WordMap::default();
    for step in 0..planner.steps.len() {
        let step_bit = if palette_steps.is_some() {
            1u16 << step
        } else {
            0
        };
        let target = planner.target(step);
        let endings = planner.endings(step, &screen);
        let ending = &endings[0];
        let mut drawn: WordMap<u64> = WordMap::default();
        for y in ending.rect.rows() {
            let row = y * planner.width;
            for x in ending.rect.left()..ending.rect.right() {
                let (pixel, before) = (target[row + x], screen.canvas()[row + x]);
                if !pixel.is_transparent() && pixel != before {
                    *drawn.entry(pixel.bits()).or_insert(0) += 1;
                }
            }
        }
        for (colour, pixels) in drawn {
            if let Some(palette_steps) = palette_steps.as_deref_mut() {
                *palette_steps.entry(colour).or_default() |= step_bit;
            }
            let entry = usage.entry(colour).or_default();
            entry.frames += 1;
            entry.pixels += pixels;
        }
        screen.apply_ending(ending.rect, target, ending.disposal);
    }
    usage
}

#[derive(Clone, Copy)]
enum Ceiling<'a> {
    Fixed(usize),
    Winner(&'a std::sync::atomic::AtomicUsize),
}

impl Ceiling<'_> {
    fn bytes(self) -> usize {
        match self {
            Self::Fixed(n) => n,
            Self::Winner(n) => n.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

fn run(
    source: &Animation,
    blocks: &[Block],
    settings: &Settings<'_>,
    mode: Mode,
    smaller_than: Option<Ceiling<'_>>,
) -> Result<Vec<u8>, Halt> {
    let (w, h) = source.canvas();
    let steps = merge_identical(source, mode);
    let planner = Planner {
        source,
        settings,
        steps: &steps,
        width: usize::from(w),
        allow_background: has_transparency(source),
        trace: std::env::var_os("TINYGIF_TRACE").is_some(),
    };
    let (global, full_palette) = match mode {
        Mode::Plan => {
            let mut palette_steps = (settings.compact_palette
                && !planner.allow_background
                && (2..=16).contains(&steps.len())
                && u64::from(w) * u64::from(h) * steps.len() as u64 <= 500_000)
                .then(WordMap::default);
            let usage = collect_usage(&planner, palette_steps.as_mut());
            let complete = usage.len() <= 255 || (usage.len() == 256 && !planner.allow_background);
            let mut global = GlobalTable::new(&usage);
            if let (Some(global), Some(palette_steps)) = (&mut global, &palette_steps) {
                global.prioritize_endpoint_colours(palette_steps, steps.len());
            }
            (global, complete && self::cycle_can_bound(source))
        }
        Mode::Transcode => (None, false),
    };
    // 255 colours leave a transparent slot; a fully opaque 256-colour canvas needs none.
    // Both always have planned storage, so cannot restart with a smaller source replay.
    // Richer books and cropped 256-colour patches retain the unbounded path.
    #[cfg(test)]
    let full_palette = full_palette && settings.fail_plan_at.is_none();
    let smaller_than =
        smaller_than.filter(|bound| matches!(bound, Ceiling::Fixed(_)) || full_palette);

    let run = Run {
        planner: &planner,
        global: global.as_ref(),
        mode,
    };
    // Tests can ask for the rule of thumb's endings only.
    #[cfg(test)]
    let priced = !settings.rule_of_thumb_only;
    #[cfg(not(test))]
    let priced = true;

    let mut scratch = Scratch::new();
    let mut frames: Vec<OutFrame> = Vec::with_capacity(steps.len());
    let mut lineage = Lineage::new(w, h, priced);
    // Where the byte-priced pick left the rule of thumb's, the lineage that kept to the rule of
    // thumb from there. The two are followed side by side until they leave the same screen; the
    // frames in between that took fewer bytes are kept. So the output is never larger than the
    // rule of thumb's alone would have made it, however a priced pick affected later frames
    // (a Previous frame restores whatever the frame before left).
    let mut rival: Option<Lineage> = None;
    let mut committed_bytes = 0usize;
    for index in 0..steps.len() {
        if settings.stop.is_some_and(|stop| stop.should_stop()) {
            return Err(Halt::Stopped);
        }
        if let Some(following) = rival.as_mut() {
            match run.advance(following, index, &mut scratch, false) {
                Ok(_) => {}
                Err(Halt::Stopped) => return Err(Halt::Stopped),
                Err(Halt::TooLarge) => return Err(Halt::TooLarge),
                Err(Halt::Stuck { .. }) => rival = None,
            }
        }
        #[cfg(test)]
        let may_fork = rival.is_none() && !settings.no_rival;
        #[cfg(not(test))]
        let may_fork = rival.is_none();
        match run.advance(&mut lineage, index, &mut scratch, may_fork) {
            Ok(forked) => {
                if forked.is_some() {
                    rival = forked;
                }
            }
            Err(Halt::Stopped) => return Err(Halt::Stopped),
            Err(Halt::TooLarge) => return Err(Halt::TooLarge),
            Err(stuck) => match rival.take() {
                // The pick cannot go on from here; the rule of thumb's lineage can.
                Some(following) => lineage = following,
                None => return Err(stuck),
            },
        }
        let committed_before = frames.len();
        match rival.take() {
            None => frames.append(&mut lineage.frames),
            Some(mut following) => {
                if following.screen.canvas() == lineage.screen.canvas() {
                    // Both leave the same screen: the future is the same, so keep the cheaper
                    // way of getting here.
                    if frames_len(&following.frames) < frames_len(&lineage.frames) {
                        lineage.frames = std::mem::take(&mut following.frames);
                        lineage.memory = Memory::default();
                    }
                    frames.append(&mut lineage.frames);
                } else {
                    rival = Some(following);
                }
            }
        }
        if let Some(ceiling) = smaller_than {
            // `frames` contains only lineages whose screen has converged. They can never be
            // replaced by a later fork. The minimum file header and trailer cost
            // more than the eight bytes the writer can omit on a single frame.
            committed_bytes =
                committed_bytes.saturating_add(frames_len(&frames[committed_before..]));
            let ceiling_bytes = ceiling.bytes();
            // A decoded, complete small colour book cannot require a source replay. Both
            // live lineages retain their existing prefixes. Count only their cheaper prefix;
            // cap each scan so a long divergence does not cause quadratic bookkeeping.
            let pending = if matches!(ceiling, Ceiling::Winner(_)) && ceiling_bytes != usize::MAX {
                const PREFIX_FRAMES: usize = 64;
                let prefix = |line: &Lineage| {
                    frames_len(&line.frames[..line.frames.len().min(PREFIX_FRAMES)])
                };
                let own = prefix(&lineage);
                rival.as_ref().map_or(own, |other| own.min(prefix(other)))
            } else {
                0
            };
            if committed_bytes.saturating_add(pending) >= ceiling_bytes {
                #[cfg(test)]
                if committed_bytes < ceiling_bytes {
                    settings
                        .pending_stops
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if planner.trace {
                    eprintln!(
                        "Exact byte bound at step {}/{}: committed={} pending={} ceiling={}",
                        index + 1,
                        steps.len(),
                        committed_bytes,
                        pending,
                        ceiling_bytes
                    );
                }
                return Err(Halt::TooLarge);
            }
        }
    }
    if let Some(mut following) = rival {
        if frames_len(&following.frames) < frames_len(&lineage.frames) {
            lineage.frames = std::mem::take(&mut following.frames);
        }
        frames.append(&mut lineage.frames);
    }

    let share = mode == Mode::Transcode;
    #[cfg(test)]
    let share = share && !settings.no_shared_replay;
    let shared = if share {
        replay::share_tables(source, &steps, &mut frames, settings, &mut scratch)?
    } else {
        None
    };
    let uses_global = frames.iter().any(|f| f.local.is_none());
    let layout = Layout {
        canvas: (w, h),
        repeat: source.repeat(),
        blocks,
        global: if uses_global {
            shared
                .as_ref()
                .or(global.as_ref())
                .map(|g| g.colours.as_slice())
        } else {
            None
        },
    };
    let mut bytes = write::write(&layout, &frames);
    if !crate::cycle::repair_last(&mut bytes, source, settings.compat).map_err(|_| Halt::Stuck {
        frame: source.frame_count() - 1,
        colours: 0,
    })? {
        return Err(Halt::Stuck {
            frame: source.frame_count() - 1,
            colours: 0,
        });
    }
    Ok(bytes)
}

fn cycle_can_bound(source: &Animation) -> bool {
    source.cycle().is_none_or(|c| c.closed)
}

/// Bytes the frames take in the file, apart from the part of the header every frame shares.
fn frames_len(frames: &[OutFrame]) -> usize {
    frames
        .iter()
        .map(|f| {
            let data = f.data.len();
            // Graphic control extension, image descriptor, minimum code size, sub-block lengths
            // and terminator, then the local table if there is one.
            8 + 10
                + f.local.as_ref().map_or(0, |t| write::table_bytes(t.len()))
                + 1
                + data
                + data.div_ceil(255)
                + 1
        })
        .sum()
}

/// One way the frames so far were planned: the screen they leave and the frames since the
/// lineages last agreed.
struct Lineage {
    screen: Screen,
    memory: Memory,
    frames: Vec<OutFrame>,
    /// Frames are ended by the bytes they take; otherwise by the rule of thumb alone.
    priced: bool,
}

impl Lineage {
    fn new(width: u16, height: u16, priced: bool) -> Self {
        Lineage {
            screen: Screen::new(width, height),
            memory: Memory::default(),
            frames: Vec::new(),
            priced,
        }
    }
}

/// What a run needs to advance a lineage by one step.
struct Run<'a> {
    planner: &'a Planner<'a>,
    global: Option<&'a GlobalTable>,
    mode: Mode,
}

impl Run<'_> {
    /// Stores step `index` on `lineage`. When the pick replaced the rule of thumb's and
    /// `may_fork` is set, returns the lineage that took the rule of thumb's instead.
    fn advance(
        &self,
        lineage: &mut Lineage,
        index: usize,
        scratch: &mut Scratch,
        may_fork: bool,
    ) -> Result<Option<Lineage>, Halt> {
        let planner = self.planner;
        let source = planner.source;
        let (w, h) = source.canvas();
        let step = &planner.steps[index];
        let target = planner.target(index);
        // The most colours any ending of this frame needed and no table could hold.
        let mut stuck = 0u32;

        if self.mode == Mode::Plan {
            #[cfg(test)]
            let skip = planner.settings.fail_plan_at == Some(index);
            #[cfg(not(test))]
            let skip = false;
            if !skip {
                if let Some(chosen) = choose(
                    planner,
                    index,
                    &lineage.screen,
                    self.global,
                    scratch,
                    &mut lineage.memory,
                    lineage.priced,
                    &mut stuck,
                ) {
                    let rival =
                        chosen
                            .rule_of_thumb
                            .filter(|_| may_fork)
                            .map(|(encoded, ending)| {
                                let mut screen = lineage.screen.clone();
                                screen.apply_ending(ending.rect, target, ending.disposal);
                                Lineage {
                                    screen,
                                    memory: Memory::default(),
                                    frames: vec![encoded.frame],
                                    priced: false,
                                }
                            });
                    lineage.frames.push(chosen.encoded.frame);
                    lineage
                        .screen
                        .apply_ending(chosen.ending.rect, target, chosen.ending.disposal);
                    return Ok(rival);
                }
            }
        }

        let Some(structure) = source.structure() else {
            return Err(Halt::Stuck {
                frame: step.first,
                colours: stuck,
            });
        };
        let mut state = lineage.screen.clone();
        let replay_last = if self.mode == Mode::Transcode {
            step.first
        } else {
            step.last
        };
        let mut replayed = Vec::with_capacity(replay_last - step.first + 1);
        for k in step.first..=replay_last {
            let next = if k < replay_last {
                Some(frame_of(source, k + 1))
            } else {
                planner.next(index)
            };
            let (pixels, delay) = source.frame(k).expect("index is in range");
            let delay = if self.mode == Mode::Transcode {
                step.delay
            } else {
                delay
            };
            let request = ReplayRequest {
                structure,
                index: k,
                screen: &state,
                target: pixels,
                next,
                delay,
                width: planner.width,
                cropped_first: k == 0 && structure.frames[0].rect != Rect::full(w, h),
                compat: planner.settings.compat,
            };
            match replay(&request, scratch) {
                Some(done) => {
                    state = done.after;
                    replayed.push(done.frame);
                }
                None => {
                    return Err(Halt::Stuck {
                        frame: k,
                        colours: stuck,
                    })
                }
            }
        }
        lineage.frames.append(&mut replayed);
        lineage.screen = state;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_packets_compete_with_successful_plans_and_survive_their_ceiling() {
        use std::sync::atomic::AtomicUsize;

        let input = include_bytes!("../../tests/fixtures/scene-timeline-coalesced-low.gif");
        let source = Animation::decode(input, crate::DecodeLimits::default()).unwrap();
        let settings = Settings::new(Compat::Default, None);
        let planned = run(&source, &[], &settings, Mode::Plan, None).ok().unwrap();
        let replayed = run(&source, &[], &settings, Mode::Transcode, None)
            .ok()
            .unwrap();
        assert!(planned.len() > input.len());
        assert!(replayed.len() > input.len());
        let selected = encode(&source, &[], &settings).unwrap();
        assert!(selected.len() <= input.len());
        crate::verify::check(&selected, &source, &[]).unwrap();
        // A competing lossy file can cancel planning while source packets can
        // still beat that file. Cancellation of one path must not discard both.
        let ceiling = AtomicUsize::new(selected.len() + 1);
        assert_eq!(
            encode_competing(&source, &[], &settings, &ceiling).unwrap(),
            Some(selected.clone())
        );
        let ceiling = AtomicUsize::new(selected.len());
        assert!(encode_competing(&source, &[], &settings, &ceiling)
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_published_winner_only_excludes_a_strictly_larger_exact_plan() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Publish<'a> {
            ceiling: &'a AtomicUsize,
            polls: AtomicUsize,
            after: usize,
            bytes: usize,
        }
        impl Stop for Publish<'_> {
            fn should_stop(&self) -> bool {
                if self.polls.fetch_add(1, Ordering::Relaxed) == self.after {
                    self.ceiling.fetch_min(self.bytes, Ordering::Relaxed);
                }
                false
            }
        }
        let mut builder = Animation::builder(17, 13);
        for frame in 0..8usize {
            let pixels = (0..17 * 13)
                .map(|p| {
                    if frame > 0 && (p + frame) % 7 < 2 {
                        Px::TRANSPARENT
                    } else {
                        let v = ((p * 13 + frame * 23) % 63) as u8;
                        Px::opaque(v * 3, 255 - v * 3, v * 2)
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let built = builder.finish().unwrap();
        let bytes = encode(&built, &[], &Settings::new(Compat::Default, None)).unwrap();
        let decoded = Animation::decode(&bytes, crate::DecodeLimits::default()).unwrap();
        for source in [&built, &decoded] {
            for compat in [Compat::Default, Compat::Conservative] {
                let full = encode(source, &[], &Settings::new(compat, None)).unwrap();
                for limit in [1, full.len() / 2, full.len(), full.len() + 1, usize::MAX] {
                    for after in [0, 1, 3, usize::MAX] {
                        let ceiling = AtomicUsize::new(usize::MAX);
                        let publish = Publish {
                            ceiling: &ceiling,
                            polls: AtomicUsize::new(0),
                            after,
                            bytes: limit,
                        };
                        let actual = encode_competing(
                            source,
                            &[],
                            &Settings::new(compat, Some(&publish)),
                            &ceiling,
                        )
                        .unwrap();
                        if let Some(actual) = &actual {
                            assert_eq!(actual, &full);
                        } else {
                            assert!(full.len() >= limit);
                        }
                        if limit > full.len() || after == usize::MAX {
                            assert_eq!(actual, Some(full.clone()));
                        }
                        if limit == 1 && after == 0 {
                            assert!(actual.is_none());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn committed_frame_length_is_the_writers_exact_increment() {
        let frames = vec![
            OutFrame {
                rect: Rect {
                    x: 0,
                    y: 0,
                    w: 2,
                    h: 1,
                },
                delay: PlayedDelay::from_centiseconds(5),
                disposal: Disposal::Keep,
                transparent: None,
                local: Some(vec![[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                min_code_size: 2,
                data: vec![0; 256],
            },
            OutFrame {
                rect: Rect {
                    x: 0,
                    y: 0,
                    w: 1,
                    h: 1,
                },
                delay: PlayedDelay::from_centiseconds(5),
                disposal: Disposal::Background,
                transparent: Some(1),
                local: None,
                min_code_size: 2,
                data: vec![0; 3],
            },
        ];
        let global = [[0, 0, 0], [255, 255, 255]];
        let layout = Layout {
            canvas: (2, 1),
            repeat: crate::Repeat::Infinite,
            blocks: &[],
            global: Some(&global),
        };
        assert_eq!(
            write::write(&layout, &frames).len() - write::write(&layout, &[]).len(),
            frames_len(&frames)
        );
    }

    #[test]
    fn a_strict_byte_ceiling_keeps_every_smaller_exact_plan() {
        let mut builder = Animation::builder(16, 16);
        let first = vec![Px::opaque(40, 80, 120); 16 * 16];
        let mut second = first.clone();
        for y in 4..12 {
            for x in 4..12 {
                second[y * 16 + x] = Px::TRANSPARENT;
            }
        }
        for frame in [first.clone(), second, first] {
            builder
                .push_pixels(frame, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let settings = Settings::new(Compat::Default, None);
        let full = encode(&source, &[], &settings).unwrap();
        for ceiling in [1, full.len() / 2, full.len()] {
            assert!(
                encode_smaller_than(&source, &[], &settings, ceiling)
                    .unwrap()
                    .is_none(),
                "ceiling {ceiling} did not exclude {} bytes",
                full.len()
            );
        }
        assert_eq!(
            encode_smaller_than(&source, &[], &settings, full.len() + 1).unwrap(),
            Some(full)
        );
    }
}
